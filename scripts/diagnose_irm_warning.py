"""Diagnose the warning-producing quartile OLS IRM specification."""

from pathlib import Path
import importlib.util
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "binary_treatment_irm", ROOT / "extensions" / "binary_treatment_irm.py"
)
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def main() -> None:
    primary = MODULE.load_primary_sample()
    clean = primary.clean.copy()
    quarter_dummies = pd.get_dummies(clean["period"], prefix="quarter", drop_first=True, dtype=float)
    for col in quarter_dummies.columns:
        clean[col] = quarter_dummies[col].to_numpy(float)
    controls = list(MODULE.V2.LAG_CONTROLS) + list(quarter_dummies.columns)
    excess, _ = MODULE.build_excess_leverage_ols(clean)
    classified = MODULE.make_binary_treatments(clean, excess, "excess_lev")
    col = "excess_lev_quartile_bin"

    untrimmed, propensity = MODULE.fit_irm(classified, col, controls, MODULE.SEED, 5, 2, "quartile_OLS_diagnostic")
    sub = classified.dropna(subset=[col, "roa"] + controls).reset_index(drop=True)
    keep = (propensity >= 0.05) & (propensity <= 0.95)
    trimmed, _ = MODULE.fit_irm(sub[keep], col, controls, MODULE.SEED, 5, 2, "quartile_OLS_diagnostic", trim=True)
    pd.DataFrame([untrimmed, trimmed]).to_csv(
        Path(MODULE.OUT_DIR) / "irm_warning_diagnostic.csv", index=False
    )
    print("saved irm_warning_diagnostic.csv")


if __name__ == "__main__":
    main()
