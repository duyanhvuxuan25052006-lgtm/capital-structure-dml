"""Fast integrity checks for the shipped panel and result artifacts.

This is not a substitute for identification diagnostics. It catches the
common packaging errors that can make a paper and its CSV tables disagree.
"""

from pathlib import Path
import sys

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "vci_panel_dml_v2"


def require(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def main() -> int:
    master = pd.read_csv(PROCESSED / "master_panel_vci_historical_hose_hnx.csv")
    analysis = pd.read_csv(PROCESSED / "analysis_panel_vci_dynamic.csv")
    main = pd.read_csv(RESULTS / "main_models.csv")
    robustness = pd.read_csv(RESULTS / "robustness_checks.csv")
    additional = pd.read_csv(RESULTS / "additional_robustness.csv")
    first_stage = pd.read_csv(RESULTS / "first_stage_r2_comparison.csv")
    irm = pd.read_csv(RESULTS / "irm_binary_results_final.csv")

    for path in [
        PROCESSED / "master_panel_vci_historical_hose_hnx.csv",
        PROCESSED / "analysis_panel_vci_dynamic.csv",
        RESULTS / "main_models.csv",
        RESULTS / "robustness_checks.csv",
        RESULTS / "additional_robustness.csv",
        RESULTS / "sensitivity_analysis.csv",
        RESULTS / "first_stage_r2_comparison.csv",
        RESULTS / "irm_binary_results_final.csv",
        RESULTS / "irm_warning_diagnostic.csv",
        RESULTS / "missingness_by_period.csv",
        RESULTS / "missingness_baseline_comparison.csv",
        ROOT / "reports" / "missingness_analysis_en.md",
    ]:
        require(path)

    for name, frame in [("master", master), ("analysis", analysis)]:
        duplicates = int(frame.duplicated(["ticker", "period"]).sum())
        if duplicates:
            raise AssertionError(f"{name}: {duplicates} duplicate ticker-period keys")

    required_main = {
        "primary_lagged_liabilities_roa",
        "interest_bearing_debt_lagged_roa",
    }
    missing = required_main - set(main["specification"])
    if missing:
        raise AssertionError(f"missing main specifications: {sorted(missing)}")

    placebo = robustness.loc[
        robustness["specification"].eq("placebo_future_leverage_on_current_roa")
    ]
    if placebo.empty:
        raise AssertionError("future-leverage placebo is missing")
    if set(first_stage["r2_type"]) != {"grouped_oof"}:
        raise AssertionError("first-stage R2 is not labeled grouped_oof")
    if "warnings" not in irm.columns:
        raise AssertionError("IRM warning column is missing")
    required_additional = {
        "lag2_treatment_roa",
        "lag4_treatment_roa",
        "predetermined_controls_l1",
        "lagged_treatment_next_year_roa",
    }
    if not required_additional.issubset(set(additional["specification"])):
        raise AssertionError("additional timing robustness is incomplete")

    print(f"master_rows={len(master)} master_firms={master.ticker.nunique()}")
    print(f"analysis_rows={len(analysis)} analysis_firms={analysis.ticker.nunique()}")
    print(f"main_specs={len(main)} robustness_specs={len(robustness)}")
    print(f"additional_robustness_specs={len(additional)}")
    print("integrity_checks=PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
