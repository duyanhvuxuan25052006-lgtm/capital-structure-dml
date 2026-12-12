import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "binary_treatment_irm", ROOT / "extensions" / "binary_treatment_irm.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class BinaryExtensionTest(unittest.TestCase):
    def _frame(self):
        rows = []
        for firm in range(10):
            for quarter in range(4):
                rows.append(
                    {
                        "ticker": f"F{firm:02d}",
                        "period": f"202{quarter + 1}-Q1",
                        "sector": "A" if firm < 5 else "B",
                        "log_market_cap_l1": 20 + firm + quarter / 10,
                        "gross_margin_l1": 0.1 + firm / 100 + quarter / 1000,
                        "liabilities_to_assets_l1": 0.2 + firm / 100 + quarter / 1000,
                    }
                )
        frame = pd.DataFrame(rows)
        for col in ["quarter_2022-Q1", "quarter_2023-Q1", "quarter_2024-Q1"]:
            frame[col] = (frame["period"] == col.removeprefix("quarter_")).astype(float)
        return frame

    def test_grouped_ols_first_stage_returns_aligned_residuals(self):
        frame = self._frame()
        residual, r2 = MODULE.build_excess_leverage_ols(frame)
        self.assertEqual(len(residual), len(frame))
        self.assertTrue(np.isfinite(residual).all())
        self.assertTrue(np.isfinite(r2))

    def test_binary_cutoffs_keep_middle_tercile_as_missing(self):
        frame = self._frame()
        out = MODULE.make_binary_treatments(frame, np.arange(len(frame), dtype=float), "x")
        self.assertEqual(out["x_median_bin"].isna().sum(), 0)
        self.assertGreater(out["x_tercile_bin"].isna().sum(), 0)
        self.assertGreater(out["x_quartile_bin"].isna().sum(), 0)


if __name__ == "__main__":
    unittest.main()
