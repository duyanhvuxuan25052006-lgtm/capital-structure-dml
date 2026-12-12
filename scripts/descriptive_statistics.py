"""Descriptive statistics and correlations for the primary estimation sample.

The sample reproduces the filters of the primary specification in
``vci_panel_dml_v2.fit_panel_dml``: complete outcome/treatment/controls,
firms with at least 12 usable quarters, then 1st/99th percentile
winsorization. Within-firm standard deviations are reported because the
estimator uses within-firm variation only.
"""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import vci_panel_dml_v2 as v2  # noqa: E402

OUT_DIR = ROOT / "results" / "vci_panel_dml_v2"
OUT_DESC = OUT_DIR / "descriptive_statistics.csv"
OUT_CORR = OUT_DIR / "correlation_matrix.csv"

VARIABLES = [
    "roa",
    "liabilities_to_assets_l1",
    "interest_bearing_debt_to_assets_l1",
    *v2.LAG_CONTROLS,
]


def primary_sample(panel: pd.DataFrame) -> pd.DataFrame:
    model_cols = ["roa", "liabilities_to_assets_l1", *v2.LAG_CONTROLS]
    clean = panel.dropna(subset=model_cols).copy()
    counts = clean.groupby("ticker").size()
    clean = clean[clean["ticker"].isin(counts[counts >= v2.DEFAULT_MIN_QUARTERS].index)].copy()
    cols = [c for c in VARIABLES if c in clean.columns]
    clean, _ = v2.winsorize_frame(clean, cols, (0.01, 0.99), "descriptive")
    return clean


def main() -> None:
    panel = pd.read_csv(v2.ANALYSIS_FILE)
    sample = primary_sample(panel)
    rows = []
    for col in VARIABLES:
        series = sample[col].astype(float)
        within = series - sample.groupby("ticker")[col].transform("mean")
        rows.append(
            {
                "variable": col,
                "n": int(series.notna().sum()),
                "mean": series.mean(),
                "sd": series.std(),
                "within_firm_sd": within.std(),
                "p1": series.quantile(0.01),
                "p25": series.quantile(0.25),
                "median": series.median(),
                "p75": series.quantile(0.75),
                "p99": series.quantile(0.99),
            }
        )
    desc = pd.DataFrame(rows)
    desc.attrs["firms"] = sample["ticker"].nunique()
    desc.to_csv(OUT_DESC, index=False, encoding="utf-8-sig")
    sample[VARIABLES].corr().to_csv(OUT_CORR, encoding="utf-8-sig")
    print(f"rows={len(sample)} firms={sample['ticker'].nunique()} periods={sample['period'].nunique()}")
    print(desc.round(4).to_string(index=False))
    print(sample[VARIABLES].corr().round(2).to_string())


if __name__ == "__main__":
    main()
