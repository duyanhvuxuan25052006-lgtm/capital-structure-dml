"""Run timing and predetermined-control robustness checks.

These specifications are deliberately separate from the preregistered/main
table: they ask whether the association survives longer treatment lags and a
small set of controls dated before the treatment.  They do not identify a
causal effect without an instrument or a credible policy shock.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import vci_panel_dml_v2 as v2  # noqa: E402


OUT = ROOT / "results" / "vci_panel_dml_v2" / "additional_robustness.csv"


def main() -> None:
    panel = pd.read_csv(v2.ANALYSIS_FILE)
    panel["period_index"] = panel["period"].map(v2.period_index)

    # Exact shifts prevent a lag from silently jumping across missing quarters.
    for col in ["liabilities_to_assets", *v2.BASE_CONTROLS, "total_assets", "ebit_margin"]:
        for lag in [1, 2, 4, 5]:
            panel[f"{col}_l{lag}"] = v2.exact_shift(panel, col, lag)
    panel["asset_growth_l1"] = panel["total_assets_l1"] / panel["total_assets_l5"] - 1.0
    panel["firm_age_years"] = (
        pd.to_datetime(panel["quarter_end"], errors="coerce")
        - pd.to_datetime(panel["listing_start"], errors="coerce")
    ).dt.days / 365.25
    panel["firm_age_years_l1"] = v2.exact_shift(panel, "firm_age_years", 1)

    specs = [
        (
            "lag2_treatment_roa",
            "roa",
            "liabilities_to_assets_l2",
            [f"{c}_l2" for c in v2.BASE_CONTROLS],
        ),
        (
            "lag4_treatment_roa",
            "roa",
            "liabilities_to_assets_l4",
            [f"{c}_l4" for c in v2.BASE_CONTROLS],
        ),
        (
            "predetermined_controls_l1",
            "roa",
            "liabilities_to_assets_l1",
            [*v2.LAG_CONTROLS, "asset_growth_l1", "firm_age_years_l1", "ebit_margin_l1"],
        ),
        (
            "lagged_treatment_next_year_roa",
            "roa_f4",
            "liabilities_to_assets_l1",
            v2.LAG_CONTROLS,
        ),
    ]

    rows = []
    for name, y_col, d_col, x_cols in specs:
        print(f"Running {name}...", flush=True)
        fit = v2.fit_panel_dml(
            panel,
            name,
            y_col,
            d_col,
            x_cols,
            min_quarters=12,
            n_folds=5,
            n_rep=2,
            random_state=2026,
            n_estimators=100,
        )
        rows.append(fit.row)

    pd.DataFrame(rows).to_csv(OUT, index=False, encoding="utf-8-sig")
    print(f"Wrote {OUT} ({len(rows)} specifications)")


if __name__ == "__main__":
    main()
