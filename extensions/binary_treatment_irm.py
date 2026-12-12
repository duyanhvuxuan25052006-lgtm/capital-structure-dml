"""Exploratory residualized-leverage and binary-treatment DML extension.

This module is deliberately separate from the primary panel-DML estimand.
The first stage now uses identical firm-grouped out-of-fold splits for OLS and
Random Forest, and the IRM includes quarter indicators.  DoubleMLIRM still
does not provide the panel-native within transformation used by the primary
model, so these estimates remain exploratory and must not be interpreted as a
fixed-effects robustness check.

Run after the analysis panel exists:
    python extensions/binary_treatment_irm.py
"""
import sys, os, time, warnings
import numpy as np
import pandas as pd
import doubleml as dml
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
import importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("v2mod", os.path.join(ROOT, "scripts", "vci_panel_dml_v2.py"))
V2 = importlib.util.module_from_spec(spec)
sys.modules["v2mod"] = V2
spec.loader.exec_module(V2)

SEED = 2026
OUT_DIR = os.path.join(ROOT, "results", "vci_panel_dml_v2")


def load_primary_sample():
    """Chay dac ta chinh de lay dung mau 16,808 quan sat lam moc — moi buoc sau
    deu loc theo dung mau nay de dam bao N khop tuyet doi, tranh loi da phat
    hien o vong audit truoc (excess leverage tinh tren panel rong hon mau chinh)."""
    panel = pd.read_csv(V2.ANALYSIS_FILE)
    panel["period_index"] = panel["period"].map(V2.period_index)
    primary = V2.fit_panel_dml(
        panel, "primary_lagged_liabilities_roa", "roa", "liabilities_to_assets_l1",
        V2.LAG_CONTROLS, min_quarters=12, n_folds=5, n_rep=2, random_state=SEED,
    )
    return primary


def first_stage_design(clean):
    quarter_cols = [c for c in clean.columns if c.startswith("quarter_20")]
    sector_dummies = pd.get_dummies(clean["sector"].fillna("unknown"), prefix="sector", drop_first=True, dtype=float)
    X = pd.concat([
        clean[["log_market_cap_l1", "gross_margin_l1"]].reset_index(drop=True),
        clean[quarter_cols].reset_index(drop=True).astype(float),
        sector_dummies.reset_index(drop=True),
    ], axis=1).to_numpy(float)
    y = clean["liabilities_to_assets_l1"].to_numpy(float)
    groups = clean["ticker"].to_numpy()
    return X, y, groups


def build_excess_leverage_ols(clean, seed=SEED):
    """Create leakage-resistant residuals with grouped out-of-fold OLS.

    OLS and RF now use the same firm-level folds, so their R2 values are
    comparable.  The residualized treatment remains an exploratory diagnostic;
    it is not a structural target-leverage estimate.
    """
    X, y, groups = first_stage_design(clean)
    cv = GroupKFold(n_splits=5)
    model = LinearRegression()
    pred_oof = cross_val_predict(model, X, y, cv=cv, groups=groups, n_jobs=-1)
    residual = y - pred_oof
    r2 = 1 - np.sum(residual**2) / np.sum((y - y.mean())**2)
    return residual, r2


def build_excess_leverage_rf(clean, seed=SEED):
    """Create leakage-resistant residuals with grouped out-of-fold RF."""
    X, y, groups = first_stage_design(clean)
    np.random.seed(seed)
    rf = RandomForestRegressor(n_estimators=200, max_depth=6, min_samples_leaf=10,
                                max_features=0.8, random_state=seed, n_jobs=-1)
    cv = GroupKFold(n_splits=5)
    pred_oof = cross_val_predict(rf, X, y, cv=cv, groups=groups, n_jobs=-1)
    residual = y - pred_oof
    r2 = 1 - np.sum(residual**2) / np.sum((y - y.mean())**2)
    return residual, r2


def make_binary_treatments(clean, excess_leverage, prefix):
    clean = clean.copy()
    median = np.median(excess_leverage)
    clean[f"{prefix}_median_bin"] = (excess_leverage > median).astype(float)
    q33, q67 = np.quantile(excess_leverage, [1/3, 2/3])
    clean[f"{prefix}_tercile_bin"] = np.select(
        [excess_leverage <= q33, excess_leverage >= q67], [0.0, 1.0], default=np.nan)
    q25, q75 = np.quantile(excess_leverage, [0.25, 0.75])
    clean[f"{prefix}_quartile_bin"] = np.select(
        [excess_leverage <= q25, excess_leverage >= q75], [0.0, 1.0], default=np.nan)
    return clean


def fit_irm(df, treatment_col, controls, seed, n_folds, n_rep, label, trim=False):
    """QUAN TRONG: np.random.seed(seed) phai goi NGAY TRUOC moi lan .fit() —
    DoubleMLIRM dung random state toan cuc cho viec chia fold, KHONG chi dua
    vao random_state truyen cho Random Forest. Da xac nhan bang thu nghiem:
    cung seed cho RF nhung khac random state toan cuc -> ra ATE/p-value khac nhau."""
    np.random.seed(seed)
    sub = df.dropna(subset=[treatment_col, "roa"] + controls).copy()
    y = sub["roa"].to_numpy(float)
    d = sub[treatment_col].to_numpy(float)
    x = sub[controls].to_numpy(float)
    groups = sub["ticker"].astype("category").cat.codes.to_numpy()

    data = dml.DoubleMLData.from_arrays(x=x, y=y, d=d, cluster_vars=groups)
    ml_g = RandomForestRegressor(n_estimators=120, max_depth=7, min_samples_leaf=6,
                                  max_features=0.8, random_state=seed, n_jobs=-1)
    ml_m = RandomForestClassifier(n_estimators=120, max_depth=7, min_samples_leaf=6,
                                   max_features=0.8, random_state=seed, n_jobs=-1)
    model = dml.DoubleMLIRM(data, ml_g=ml_g, ml_m=ml_m, n_folds=n_folds, n_rep=n_rep)
    t0 = time.time()
    with warnings.catch_warnings(record=True) as caught_warnings:
        warnings.simplefilter("always")
        model.fit(store_predictions=True)
    ci = model.confint().iloc[0]
    warning_text = "; ".join(str(item.message) for item in caught_warnings)

    propensity = np.asarray(model.predictions["ml_m"]).reshape(len(d), -1)[:, 0]
    trim_share = float(((propensity < 0.05) | (propensity > 0.95)).mean())

    row = {
        "treatment_name": label, "trimmed": trim, "n_obs": len(sub),
        "n_treated": int(d.sum()), "n_control": int((1 - d).sum()),
        "ate": float(model.coef[0]), "se": float(model.se[0]), "p_value": float(model.pval[0]),
        "ci_lower": float(ci.iloc[0]), "ci_upper": float(ci.iloc[1]),
        "trim_share": trim_share, "elapsed_s": round(time.time() - t0, 1),
        "quarter_effects": True,
        "panel_fixed_effects": False,
        "interpretation": "exploratory IRM; not panel-FE equivalent",
        "warnings": warning_text,
    }
    print(f"[{label}{' TRIMMED' if trim else ''}] ATE={row['ate']:.5f} SE={row['se']:.5f} "
          f"p={row['p_value']:.4f} N={row['n_obs']} trim_share={trim_share:.1%} ({row['elapsed_s']:.0f}s)")
    return row, propensity


def main():
    primary = load_primary_sample()
    clean = primary.clean.copy()
    quarter_dummies = pd.get_dummies(clean["period"], prefix="quarter", drop_first=True, dtype=float)
    for col in quarter_dummies.columns:
        clean[col] = quarter_dummies[col].to_numpy(float)
    controls = list(V2.LAG_CONTROLS) + list(quarter_dummies.columns)

    excess_ols, r2_ols = build_excess_leverage_ols(clean)
    excess_rf, r2_rf = build_excess_leverage_rf(clean)
    print(f"First-stage grouped OOF R2: OLS={r2_ols:.4f}, RandomForest={r2_rf:.4f}")
    pd.DataFrame([
        {"method": "OLS", "r2": r2_ols, "r2_type": "grouped_oof", "n": len(clean)},
        {"method": "RandomForest", "r2": r2_rf, "r2_type": "grouped_oof", "n": len(clean)},
    ]).to_csv(os.path.join(OUT_DIR, "first_stage_r2_comparison.csv"), index=False)

    clean_ols = make_binary_treatments(clean, excess_ols, "excess_lev")
    clean_ols["high_leverage_50pct_bin"] = (clean_ols["liabilities_to_assets_l1"] > 0.50).astype(float)
    clean_rf = make_binary_treatments(clean, excess_rf, "rf_excess")

    results = []
    for col, label in [("excess_lev_median_bin", "median_OLS"),
                        ("excess_lev_tercile_bin", "tercile_OLS"),
                        ("excess_lev_quartile_bin", "quartile_OLS"),
                        ("high_leverage_50pct_bin", "high50")]:
        row, prop = fit_irm(clean_ols, col, controls, SEED, 5, 2, label)
        results.append(row)
        if row["trim_share"] < 0.30:  # chi trim khi overlap con chap nhan duoc
            keep = (prop >= 0.05) & (prop <= 0.95)
            sub_trim = clean_ols.dropna(subset=[col, "roa"] + controls).reset_index(drop=True)[keep]
            row_t, _ = fit_irm(sub_trim, col, controls, SEED, 5, 2, label, trim=True)
            results.append(row_t)

    for col, label in [("rf_excess_median_bin", "median_RF"),
                        ("rf_excess_tercile_bin", "tercile_RF"),
                        ("rf_excess_quartile_bin", "quartile_RF")]:
        row, prop = fit_irm(clean_rf, col, controls, SEED, 5, 2, label)
        results.append(row)
        if row["trim_share"] < 0.30:
            keep = (prop >= 0.05) & (prop <= 0.95)
            sub_trim = clean_rf.dropna(subset=[col, "roa"] + controls).reset_index(drop=True)[keep]
            row_t, _ = fit_irm(sub_trim, col, controls, SEED, 5, 2, label, trim=True)
            results.append(row_t)

    out_path = os.path.join(OUT_DIR, "irm_binary_results_final.csv")
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(out_path, index=False)
    result_frame.loc[~result_frame["trimmed"], ["treatment_name", "trim_share", "n_obs"]].rename(
        columns={"treatment_name": "treatment", "n_obs": "n_obs_before_trim"}
    ).to_csv(os.path.join(OUT_DIR, "overlap_diagnostics_final.csv"), index=False)
    print(f"SAVED {out_path}")


if __name__ == "__main__":
    main()
