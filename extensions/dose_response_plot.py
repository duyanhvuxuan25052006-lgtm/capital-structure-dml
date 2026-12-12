"""
Ve bieu do hinh dang quan he Leverage-ROA sau khi partial-out controls.
Muc dich: kiem tra truc quan tinh tuyen tinh/phi tuyen cua quan he, bo sung
cho cac kiem dinh gian tiep (z-test giua cac muc binary treatment).

Co che: lay phan du Y~ = ROA_wg - l_hat(X) va D~ = Leverage_wg - m_hat(X)
tu chinh dac ta DoubleMLPLPR da fit (voi store_predictions=True), trong do
_wg la bien da qua within-group transform theo doanh nghiep. Chia D~ thanh
15 bac theo quantile, ve ROA trung binh (da loc nhieu) tung bac.

Kiem chung: theta uoc luong lai bang OLS don gian tren (Y~, D~) phai khop
voi theta chinh thuc tu DoubleMLPLPR (sai so <0.001) -- neu khong khop,
co loi trong cach tinh phan du.

Chay: python extensions/dose_response_plot.py
"""
import sys, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import importlib.util

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
spec = importlib.util.spec_from_file_location("v2mod", os.path.join(ROOT, "scripts", "vci_panel_dml_v2.py"))
V2 = importlib.util.module_from_spec(spec)
sys.modules["v2mod"] = V2
spec.loader.exec_module(V2)


def within_group(series, ticker):
    df = pd.DataFrame({"v": series, "t": ticker})
    firm_mean = df.groupby("t")["v"].transform("mean")
    return series - firm_mean.to_numpy() + series.mean()


def main():
    panel = pd.read_csv(V2.ANALYSIS_FILE)
    panel["period_index"] = panel["period"].map(V2.period_index)
    primary = V2.fit_panel_dml(
        panel, "primary_lagged_liabilities_roa", "roa", "liabilities_to_assets_l1",
        V2.LAG_CONTROLS, min_quarters=12, n_folds=5, n_rep=2, random_state=2026,
    )
    clean = primary.clean
    m = primary.model
    pred_l = np.asarray(m.predictions["ml_l"])[:, :, 0].mean(axis=1)
    pred_m = np.asarray(m.predictions["ml_m"])[:, :, 0].mean(axis=1)

    roa_wg = within_group(clean["roa"].to_numpy(), clean["ticker"].to_numpy())
    lev_wg = within_group(clean["liabilities_to_assets_l1"].to_numpy(), clean["ticker"].to_numpy())
    y_tilde = roa_wg - pred_l
    d_tilde = lev_wg - pred_m

    theta_check = np.sum(d_tilde * y_tilde) / np.sum(d_tilde ** 2)
    theta_official = primary.row["coef"]
    assert abs(theta_check - theta_official) < 0.001, (
        f"KIEM CHUNG THAT BAI: theta tinh lai ({theta_check:.5f}) khong khop "
        f"theta chinh thuc ({theta_official:.5f}) — kiem tra lai cach tinh phan du."
    )
    print(f"Kiem chung OK: theta tinh lai={theta_check:.5f} khop theta chinh thuc={theta_official:.5f}")

    n_bins = 15
    bins = pd.qcut(d_tilde, n_bins, duplicates="drop")
    df_plot = pd.DataFrame({
        "d_tilde": d_tilde,
        "y_tilde": y_tilde,
        "ticker": clean["ticker"].to_numpy(),
        "bin": bins,
    })

    def clustered_se(group):
        firm_means = group.groupby("ticker")["y_tilde"].mean()
        if len(firm_means) < 2:
            return np.nan
        return float(firm_means.std(ddof=1) / np.sqrt(len(firm_means)))

    agg = df_plot.groupby("bin", observed=True).agg(
        d_mean=("d_tilde", "mean"), y_mean=("y_tilde", "mean"),
        n=("y_tilde", "size"), firms=("ticker", "nunique"),
    ).reset_index(drop=True)
    clustered = df_plot.groupby("bin", observed=True)[["y_tilde", "ticker"]].apply(clustered_se)
    agg["y_se"] = clustered.to_numpy()

    out_dir = os.path.join(ROOT, "results", "vci_panel_dml_v2")
    agg.to_csv(os.path.join(out_dir, "dose_response_bins.csv"), index=False)

    fig, ax = plt.subplots(figsize=(9, 6))
    ax.errorbar(agg["d_mean"], agg["y_mean"], yerr=1.96 * agg["y_se"], fmt="o",
                color="#1f77b4", capsize=3, label="ROA đã lọc nhiễu, trung bình theo bậc leverage")
    xs = np.linspace(d_tilde.min(), d_tilde.max(), 100)
    ax.plot(xs, theta_official * xs, "--", color="red",
            label=f"Đường thẳng theo θ={theta_official:.4f} (mô hình chính)")
    ax.axhline(0, color="gray", lw=0.5)
    ax.axvline(0, color="gray", lw=0.5)
    ax.set_xlabel("Leverage đã lọc nhiễu (D̃) — phần không giải thích được bởi controls")
    ax.set_ylabel("ROA đã lọc nhiễu (Ỹ) — phần không giải thích được bởi controls")
    ax.set_title("Hình dạng quan hệ Leverage–ROA sau khi partial-out controls\n"
                  "(15 bậc theo quantile, thanh sai số = 95% CI)")
    ax.legend()
    plt.tight_layout()

    for sub_dir in ["paper/figures", "reports/figures"]:
        out_path = os.path.join(ROOT, sub_dir, "dose_response_plot.png")
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        plt.savefig(out_path, dpi=150)
    print("SAVED dose_response_plot.png vao paper/figures/ va reports/figures/")


if __name__ == "__main__":
    main()
