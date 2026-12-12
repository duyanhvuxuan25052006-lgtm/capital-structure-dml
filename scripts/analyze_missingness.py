"""Summarize coverage and baseline differences around excluded quarters."""

from pathlib import Path
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results" / "vci_panel_dml_v2"
REPORTS = ROOT / "reports"


def main() -> None:
    master = pd.read_csv(PROCESSED / "master_panel_vci_historical_hose_hnx.csv")
    coverage = pd.read_csv(RESULTS / "period_coverage.csv")
    primary_cols = [
        "roa",
        "liabilities_to_assets_l1",
        "current_ratio_l1",
        "quick_ratio_l1",
        "asset_turnover_l1",
        "gross_margin_l1",
        "log_market_cap_l1",
    ]
    valid_flag = master["valid_accounting_row"].astype(str).str.lower().isin(["true", "1"])
    master["primary_complete"] = valid_flag & master[primary_cols].notna().all(axis=1)
    row_counts = master.groupby("period").agg(
        observed_firms=("ticker", "nunique"),
        computed_complete_firms=("primary_complete", "sum"),
    ).reset_index()
    summary = coverage.merge(row_counts, on="period", how="left")
    summary["missing_share_of_eligible"] = 1 - summary["complete_firms"].fillna(0) / summary["eligible_firms"].replace(0, pd.NA)
    summary.to_csv(RESULTS / "missingness_by_period.csv", index=False)

    baseline = master.loc[master["period"].eq("2021-Q1")].copy()
    q2 = master.loc[master["period"].eq("2021-Q2"), ["ticker", "primary_complete"]].rename(columns={"primary_complete": "complete_q2"})
    q3 = master.loc[master["period"].eq("2021-Q3"), ["ticker", "primary_complete"]].rename(columns={"primary_complete": "complete_q3"})
    baseline = baseline.merge(q2, on="ticker", how="left").merge(q3, on="ticker", how="left")
    for col in ["complete_q2", "complete_q3"]:
        baseline[col] = baseline[col].astype("boolean").fillna(False).astype(bool)

    rows = []
    for label, col in [("2021-Q2 complete", "complete_q2"), ("2021-Q2 incomplete", None), ("2021-Q3 complete", "complete_q3"), ("2021-Q3 incomplete", None)]:
        if col is None:
            source_col = "complete_q2" if "Q2" in label else "complete_q3"
            subset = baseline.loc[~baseline[source_col]]
        else:
            subset = baseline.loc[baseline[col]]
        rows.append({
            "group": label,
            "n_firms": int(len(subset)),
            "mean_log_market_cap": float(subset["log_market_cap"].mean()),
            "mean_total_assets": float(subset["total_assets"].mean()),
            "mean_roa": float(subset["roa"].mean()),
            "median_liabilities_to_assets": float(subset["liabilities_to_assets"].median()),
        })
    comparison = pd.DataFrame(rows)
    comparison.to_csv(RESULTS / "missingness_baseline_comparison.csv", index=False)

    excluded = summary.loc[summary["excluded_low_coverage"]]
    report = [
        "# Missingness and selection analysis",
        "",
        "This appendix describes coverage loss; it does not prove that missingness is random.",
        "",
        "## Excluded periods",
        "",
        excluded[["period", "eligible_firms", "complete_firms", "coverage_share", "exclusion_reason"]].to_markdown(index=False),
        "",
        "## Baseline comparison",
        "",
        "The following table compares firms complete/incomplete in the outage periods using their 2021-Q1 baseline characteristics.",
        "",
        comparison.to_markdown(index=False),
        "",
        "## Interpretation",
        "",
        "The outage and lag cascade are transparent and rule-based, but the baseline comparison is descriptive. If complete and incomplete firms differ materially, period deletion may induce selection. A final paper should report these differences and avoid assuming missingness is innocuous.",
    ]
    (REPORTS / "missingness_analysis_en.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("saved missingness_by_period.csv, missingness_baseline_comparison.csv, missingness_analysis_en.md")


if __name__ == "__main__":
    main()
