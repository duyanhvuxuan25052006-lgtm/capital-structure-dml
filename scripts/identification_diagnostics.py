"""Identification diagnostics requested by the methods review.

Each block answers one reviewer objection to the primary specification
(roa ~ liabilities_to_assets_l1 with lagged controls, panel DML, wg_approx).
Every comparison is run on an identical firm-quarter sample so that a change
in the coefficient cannot be attributed to sample composition.

A. Conditional placebo: the original placebo regresses current ROA on
   next-quarter leverage without holding lagged leverage fixed. Because
   leverage is persistent, lead leverage then proxies for lagged leverage.
   Here the placebo is re-estimated with liabilities_to_assets_l1 as a control.
B. Mechanical accounting channel: retained earnings raise assets, which lowers
   liabilities/assets. TTM ROA at t covers quarters t-3..t, so earnings in
   t-3..t-1 already lower L(t-1). Two checks avoid that overlap: (i) scale
   lagged liabilities by assets at t-4, dated before the ROA window, and
   (ii) relate L(t) to TTM ROA at t+4, which covers t+1..t+4 only. Check (i)
   is also run holding asset growth t-4..t-1 fixed, because the rescaled
   ratio otherwise rises mechanically for expanding firms.
C. Window-matched first difference: the shipped FD estimate uses 2022-2025
   only. Both transformations are re-estimated on the same windows.
D. Control sets: same-sample comparison for the predetermined-controls model,
   without ebit_margin (a near-outcome control), plus a parsimonious set that
   drops ratios sharing components with the treatment.
E. Learner sensitivity: Lasso and gradient boosting versus random forest.
F. Sensitivity benchmarks: how strong each observed control is as a
   confounder, to calibrate the 1-10% scenarios; and rho below 1.

None of these checks creates exogenous variation. They separate design
artefacts from the association itself.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import vci_panel_dml_v2 as v2  # noqa: E402

OUT_DIR = ROOT / "results" / "vci_panel_dml_v2"
OUT_MODELS = OUT_DIR / "identification_diagnostics.csv"
OUT_BENCH = OUT_DIR / "sensitivity_benchmark.csv"

TREAT = "liabilities_to_assets_l1"
SEED = 2026


def build_panel() -> pd.DataFrame:
    """Load the analysis panel and add exact-shift variables used below."""
    panel = pd.read_csv(v2.ANALYSIS_FILE)
    panel["period_index"] = panel["period"].map(v2.period_index)

    shift_cols = ["liabilities_to_assets", "total_liabilities", "total_assets", "roa", "ebit_margin", *v2.BASE_CONTROLS]
    for col in shift_cols:
        for lag in [1, 4, 5]:
            name = f"{col}_l{lag}"
            if name not in panel.columns:
                panel[name] = v2.exact_shift(panel, col, lag)
    if "liabilities_to_assets_lead1" not in panel.columns:
        panel["liabilities_to_assets_lead1"] = v2.exact_shift(panel, "liabilities_to_assets", -1)

    # Liabilities at t-1 over assets at t-4: the denominator predates every
    # quarter in the TTM ROA window (t-3..t), so retained earnings in that
    # window cannot mechanically shrink the ratio.
    panel["liabilities_l1_over_assets_l4"] = panel["total_liabilities_l1"] / panel["total_assets_l4"]
    panel.loc[panel["total_assets_l4"] <= 0, "liabilities_l1_over_assets_l4"] = np.nan

    panel["asset_growth_l1"] = panel["total_assets_l1"] / panel["total_assets_l5"] - 1.0
    # Asset growth over exactly the gap between the B2 numerator (t-1) and
    # denominator (t-4). Without it, L(t-1)/A(t-4) also rises for expanding
    # firms, which may be more profitable, biasing B2 upward.
    panel["asset_growth_l4_to_l1"] = panel["total_assets_l1"] / panel["total_assets_l4"] - 1.0
    panel.loc[panel["total_assets_l4"] <= 0, "asset_growth_l4_to_l1"] = np.nan
    panel["firm_age_years"] = (
        pd.to_datetime(panel["quarter_end"], errors="coerce")
        - pd.to_datetime(panel["listing_start"], errors="coerce")
    ).dt.days / 365.25
    panel["firm_age_years_l1"] = v2.exact_shift(panel, "firm_age_years", 1)
    return panel


def restrict(panel: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Keep rows where every column is finite, so paired specs share a sample."""
    frame = panel.copy()
    for col in cols:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    frame = frame.replace([np.inf, -np.inf], np.nan)
    return frame.dropna(subset=cols)


def lasso() -> Any:
    from sklearn.linear_model import LassoCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LassoCV(cv=3, n_alphas=30, max_iter=5000, random_state=SEED))


def boosting() -> Any:
    from sklearn.ensemble import HistGradientBoostingRegressor

    return HistGradientBoostingRegressor(max_depth=4, learning_rate=0.05, max_iter=300, random_state=SEED)


def run(args: argparse.Namespace) -> None:
    panel = build_panel()
    lag_controls = list(v2.LAG_CONTROLS)
    rows: list[dict[str, Any]] = []

    def fit(block: str, name: str, frame: pd.DataFrame, y: str, d: str, x: list[str], note: str, **kw: Any) -> Any:
        print(f"[{block}] {name}...", flush=True)
        start = time.time()
        out = v2.fit_panel_dml(
            frame, name, y, d, x,
            min_quarters=kw.pop("min_quarters", 12),
            n_folds=5, n_rep=args.n_rep, random_state=SEED, n_estimators=args.n_estimators, **kw,
        )
        out.row.update({"block": block, "note": note, "elapsed_s": round(time.time() - start, 1)})
        rows.append(out.row)
        return out

    blocks = set(args.blocks.upper())
    full = restrict(panel, ["roa", TREAT, *lag_controls])

    # A. Conditional placebo on one shared sample.
    if "A" in blocks:
        a_cols = ["roa", TREAT, "liabilities_to_assets_lead1", *lag_controls]
        a_panel = restrict(panel, a_cols)
        fit("A", "A1_primary_on_placebo_sample", a_panel, "roa", TREAT, lag_controls, "Reference for A2/A3")
        fit("A", "A2_placebo_unconditional", a_panel, "roa", "liabilities_to_assets_lead1", lag_controls,
            "Shipped placebo design, same sample")
        fit("A", "A3_placebo_conditional_on_l1", a_panel, "roa", "liabilities_to_assets_lead1",
            [*lag_controls, TREAT], "Lead leverage holding lagged leverage fixed; nonzero => feedback from ROA to leverage")

    # B. Mechanical retained-earnings channel.
    if "B" in blocks:
        b_cols = ["roa", TREAT, "liabilities_l1_over_assets_l4", "asset_growth_l4_to_l1", *lag_controls]
        b_panel = restrict(panel, b_cols)
        growth = [*lag_controls, "asset_growth_l4_to_l1"]
        fit("B", "B1_primary_on_l4_denominator_sample", b_panel, "roa", TREAT, lag_controls, "Reference for B2")
        fit("B", "B2_liabilities_l1_over_assets_l4", b_panel, "roa", "liabilities_l1_over_assets_l4", lag_controls,
            "Denominator dated before the TTM ROA window")
        fit("B", "B1g_primary_with_growth_control", b_panel, "roa", TREAT, growth,
            "Reference for B2g: primary plus asset growth t-4..t-1")
        fit("B", "B2g_l4_denominator_with_growth_control", b_panel, "roa", "liabilities_l1_over_assets_l4", growth,
            "B2 holding asset growth t-4..t-1 fixed; separates expansion from the denominator channel")
        nonoverlap_cols = ["roa_f4", "liabilities_to_assets", *v2.BASE_CONTROLS, "roa", TREAT, *lag_controls]
        c_panel = restrict(panel, nonoverlap_cols)
        fit("B", "B3_primary_on_nonoverlap_sample", c_panel, "roa", TREAT, lag_controls, "Reference for B4")
        fit("B", "B4_current_liabilities_on_roa_t_plus_4", c_panel, "roa_f4", "liabilities_to_assets",
            list(v2.BASE_CONTROLS), "TTM ROA at t+4 covers t+1..t+4: no overlap with L(t)")

    # C. Window-matched transformations.
    if "C" in blocks:
        post = full[full["period_index"].ge(v2.period_index("2022-Q1"))].copy()
        fit("C", "C1_within_2022_2025", post, "roa", TREAT, lag_controls, "Matches shipped FD window",
            min_quarters=8)
        fit("C", "C2_first_difference_2022_2025", post, "roa", TREAT, lag_controls, "Shipped FD design, rerun",
            min_quarters=8, approach="fd_exact")
        fit("C", "C3_first_difference_full_window", full, "roa", TREAT, lag_controls,
            "FD on the primary window; exact differences skip the 2021 gap", approach="fd_exact")

    # D. Control sets on one shared sample.
    if "D" in blocks:
        pre_controls = [*lag_controls, "asset_growth_l1", "firm_age_years_l1", "ebit_margin_l1"]
        parsimonious = ["log_market_cap_l1", "asset_growth_l1", "roa_l4"]
        d_panel = restrict(panel, ["roa", TREAT, *pre_controls, "roa_l4"])
        fit("D", "D1_primary_on_predetermined_sample", d_panel, "roa", TREAT, lag_controls, "Reference for D2-D4")
        fit("D", "D2_predetermined_with_ebit_margin", d_panel, "roa", TREAT, pre_controls,
            "Shipped spec, same sample")
        fit("D", "D3_predetermined_without_ebit_margin", d_panel, "roa", TREAT,
            [c for c in pre_controls if c != "ebit_margin_l1"], "Drops near-outcome control")
        fit("D", "D4_parsimonious_predetermined", d_panel, "roa", TREAT, parsimonious,
            "No ratios sharing components with treatment; firm age omitted (collinear with firm + quarter effects)")

    # E. Learner sensitivity on the primary sample.
    if "E" in blocks:
        fit("E", "E1_learner_random_forest", full, "roa", TREAT, lag_controls, "Default learner")
        fit("E", "E2_learner_lasso", full, "roa", TREAT, lag_controls, "Standardised LassoCV", learner=lasso())
        fit("E", "E3_learner_gradient_boosting", full, "roa", TREAT, lag_controls, "HistGradientBoosting",
            learner=boosting())

    if rows:
        result = pd.DataFrame(rows)
        # A partial rerun replaces only its own blocks in the shipped table.
        if OUT_MODELS.exists() and blocks != set("ABCDEF"):
            previous = pd.read_csv(OUT_MODELS)
            previous = previous[~previous["block"].isin(set(result["block"]))]
            result = pd.concat([previous, result], ignore_index=True).sort_values("block", kind="stable")
        front = ["block", "specification", "outcome", "treatment", "coef", "se_cluster_firm", "p_value",
                 "ci_lower", "ci_upper", "n_transformed", "firms", "periods", "approach", "note"]
        result = result[[c for c in front if c in result.columns] + [c for c in result.columns if c not in front]]
        result.to_csv(OUT_MODELS, index=False, encoding="utf-8-sig")
        print(f"Wrote {OUT_MODELS} ({len(result)} specifications)", flush=True)

    if "F" in blocks:
        run_benchmark(full, lag_controls, args).to_csv(OUT_BENCH, index=False, encoding="utf-8-sig")
        print(f"Wrote {OUT_BENCH}", flush=True)


def run_benchmark(full: pd.DataFrame, lag_controls: list[str], args: argparse.Namespace) -> pd.DataFrame:
    """Calibrate omitted-confounder strength against observed controls.

    sensitivity_benchmark drops one control, refits, and reports the cf_y,
    cf_d and rho a confounder as strong as that control would imply. A 3%
    scenario is only "modest" if observed controls are stronger than 3%.
    """
    import doubleml as dml
    from sklearn.ensemble import RandomForestRegressor

    primary = v2.fit_panel_dml(full, "primary", "roa", TREAT, lag_controls, min_quarters=12, n_folds=5,
                               n_rep=args.n_rep, random_state=SEED, n_estimators=args.n_estimators)
    data = primary.model.data_transform
    learner = RandomForestRegressor(n_estimators=args.n_estimators, max_depth=7, min_samples_leaf=6,
                                    max_features=0.8, random_state=SEED, n_jobs=-1)
    np.random.seed(SEED)
    plr = dml.DoubleMLPLR(data, ml_l=learner, ml_m=learner, n_folds=5, n_rep=args.n_rep)
    plr.fit(store_predictions=True)

    rows: list[dict[str, Any]] = []
    x_names = list(data.x_cols)
    for control in lag_controls:
        matches = [c for c in x_names if c == control or c.startswith(control)]
        if not matches:
            print(f"  benchmark: {control} not found in transformed data", flush=True)
            continue
        print(f"[F] benchmark {control}...", flush=True)
        np.random.seed(SEED)
        bench = plr.sensitivity_benchmark(benchmarking_set=matches)
        rec = bench.iloc[0].to_dict() if isinstance(bench, pd.DataFrame) else dict(bench)
        rec = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in rec.items()}
        rows.append({"type": "benchmark", "control": control, **rec})

    for rho in [1.0, 0.5, 0.25]:
        for strength in [0.01, 0.03, 0.05]:
            plr.sensitivity_analysis(cf_y=strength, cf_d=strength, rho=rho, level=0.95, null_hypothesis=0.0)
            ci = plr.sensitivity_params["ci"]
            rv = plr.sensitivity_params.get("rv", np.nan)
            rva = plr.sensitivity_params.get("rva", np.nan)
            rows.append({
                "type": "scenario", "cf_y": strength, "cf_d": strength, "rho": rho,
                "coef": float(plr.coef[0]),
                "ci_lower": float(np.asarray(ci["lower"]).reshape(-1)[0]),
                "ci_upper": float(np.asarray(ci["upper"]).reshape(-1)[0]),
                "robustness_value": float(np.asarray(rv).reshape(-1)[0]),
                "robustness_value_alpha": float(np.asarray(rva).reshape(-1)[0]),
            })
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n-rep", type=int, default=2)
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--blocks", default="ABCDEF",
                        help="Blocks to run, e.g. B; a partial run replaces only those blocks' rows")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
