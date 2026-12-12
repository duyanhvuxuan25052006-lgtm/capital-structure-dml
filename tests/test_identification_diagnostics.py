import importlib.util
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

SPEC = importlib.util.spec_from_file_location("identification_diagnostics", ROOT / "scripts" / "identification_diagnostics.py")
DIAG = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DIAG)
V2 = DIAG.v2


class FixtureCoefficientTest(unittest.TestCase):
    """The within estimator must recover a known effect despite firm confounding."""

    def test_custom_learner_recovers_theta_with_firm_effects(self):
        from sklearn.linear_model import LinearRegression

        rng = np.random.default_rng(7)
        firms, quarters, theta = 60, 16, -0.3
        rows = []
        for f in range(firms):
            firm_effect = rng.normal()
            for q in range(quarters):
                x = rng.normal()
                d = 0.5 * x + firm_effect + rng.normal()
                y = theta * d + x + 2.0 * firm_effect + rng.normal(scale=0.5)
                year, quarter = 2019 + q // 4, q % 4 + 1
                rows.append({"ticker": f"F{f:02d}", "period": f"{year}-Q{quarter}", "y": y, "d": d, "x": x})
        panel = pd.DataFrame(rows)
        panel["period_index"] = panel["period"].map(V2.period_index)

        fit = V2.fit_panel_dml(panel, "fixture", "y", "d", ["x"], winsor=None, min_quarters=8,
                               n_folds=5, n_rep=1, learner=LinearRegression())
        self.assertAlmostEqual(fit.row["coef"], theta, delta=0.06)
        # Pooled OLS without the within transformation is biased upward by the firm effect.
        pooled = np.polyfit(panel["d"], panel["y"], 1)[0]
        self.assertGreater(pooled, theta + 0.3)


class DerivedVariableTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.panel = DIAG.build_panel()

    def test_lagged_denominator_ratio_uses_exact_lags(self):
        # total_assets_l4 ships precomputed from the master panel, so t-4 may be a
        # burn-in quarter absent here; check a row whose source quarters are present.
        candidates = self.panel.dropna(subset=["liabilities_l1_over_assets_l4"])
        keys = set(zip(self.panel["ticker"], self.panel["period_index"]))
        row = next(r for _, r in candidates.iterrows()
                   if (r["ticker"], r["period_index"] - 1) in keys and (r["ticker"], r["period_index"] - 4) in keys)
        firm = self.panel[self.panel["ticker"].eq(row["ticker"])].set_index("period_index")
        t = row["period_index"]
        expected = firm.loc[t - 1, "total_liabilities"] / firm.loc[t - 4, "total_assets"]
        self.assertAlmostEqual(row["liabilities_l1_over_assets_l4"], expected, places=10)
        growth = firm.loc[t - 1, "total_assets"] / firm.loc[t - 4, "total_assets"] - 1.0
        self.assertAlmostEqual(row["asset_growth_l4_to_l1"], growth, places=10)
        # The rescaled ratio factors into the primary ratio times asset growth.
        self.assertAlmostEqual(row["liabilities_l1_over_assets_l4"],
                               row["liabilities_to_assets_l1"] * (1.0 + growth), places=6)

    def test_restrict_gives_identical_samples_for_paired_specs(self):
        cols = ["roa", "liabilities_to_assets_l1", "liabilities_to_assets_lead1"]
        sample = DIAG.restrict(self.panel, cols)
        self.assertFalse(sample[cols].isna().any().any())
        self.assertLess(len(sample), len(self.panel))


if __name__ == "__main__":
    unittest.main()
