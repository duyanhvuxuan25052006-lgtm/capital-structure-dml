"""Build reproducible three-exchange VCI v2 comparison artifacts."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TWO_DIR = ROOT / "results" / "vci_panel_dml_v2"
THREE_DIR = ROOT / "results" / "vci_panel_dml_v2_three_exchanges"
REPORTS_DIR = ROOT / "reports"
FIGURES_DIR = THREE_DIR / "figures"

COMPARISON_CSV = THREE_DIR / "scope_comparison.csv"
MODEL_COMPARISON_CSV = THREE_DIR / "model_comparison_hose_hnx_vs_three_exchanges.csv"
MARKDOWN_REPORT = REPORTS_DIR / "vci_panel_dml_v2_three_exchanges_report.md"
HTML_REPORT = REPORTS_DIR / "so_sanh_3_san_va_hose_hnx.html"
FIGURE_FILE = FIGURES_DIR / "v2_scope_primary_comparison.png"


def fmt(value: object, digits: int = 5) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    return f"{number:.{digits}f}"


def fmt_p(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "NA"
    if not np.isfinite(number):
        return "NA"
    return f"{number:.3e}" if number < 0.001 else f"{number:.4f}"


def pct(value: object, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%"


def row_for(frame: pd.DataFrame, specification: str) -> pd.Series:
    rows = frame[frame["specification"].eq(specification)]
    if rows.empty:
        raise KeyError(f"Missing specification: {specification}")
    return rows.iloc[0]


def quality_map(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path)
    return dict(zip(frame["metric"], frame["value"], strict=True))


def primary_scope_rows(
    two_main: pd.DataFrame,
    three_main: pd.DataFrame,
    three_robust: pd.DataFrame,
) -> pd.DataFrame:
    two = row_for(two_main, "primary_lagged_liabilities_roa")
    harmonized = row_for(
        three_robust,
        "harmonized_hose_hnx_from_three_exchange_universe",
    )
    pooled = row_for(three_main, "primary_lagged_liabilities_roa")
    upcom = row_for(three_robust, "exchange_UPCOM")
    records = [
        ("HOSE-HNX v2 hiện tại", "hose_hnx_original", two),
        ("HOSE-HNX hài hòa", "hose_hnx_harmonized", harmonized),
        ("HOSE-HNX-UPCOM gộp", "three_exchanges_pooled", pooled),
        ("UPCOM riêng, không chuyển sàn", "upcom_exclusive", upcom),
    ]
    rows = []
    for label, sample, row in records:
        rows.append(
            {
                "sample": sample,
                "label": label,
                "coef": float(row["coef"]),
                "se_cluster_firm": float(row["se_cluster_firm"]),
                "p_value": float(row["p_value"]),
                "ci_lower": float(row["ci_lower"]),
                "ci_upper": float(row["ci_upper"]),
                "n_input": int(row["n_input"]),
                "firms": int(row["firms"]),
                "periods": int(row["periods"]),
                "min_quarters": int(row["min_quarters"]),
                "winsor": row["winsor"],
            }
        )
    return pd.DataFrame(rows)


def build_model_comparison(two_main: pd.DataFrame, three_main: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "specification",
        "coef",
        "se_cluster_firm",
        "p_value",
        "ci_lower",
        "ci_upper",
        "n_input",
        "firms",
    ]
    left = two_main[columns].rename(
        columns={column: f"{column}_hose_hnx" for column in columns if column != "specification"}
    )
    right = three_main[columns].rename(
        columns={
            column: f"{column}_three_exchanges"
            for column in columns
            if column != "specification"
        }
    )
    output = left.merge(right, on="specification", how="outer")
    output["coef_difference_three_minus_hose_hnx"] = (
        output["coef_three_exchanges"] - output["coef_hose_hnx"]
    )
    return output


def write_figure(scope: pd.DataFrame) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    plot = scope.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(plot))
    xerr = np.vstack(
        [
            plot["coef"] - plot["ci_lower"],
            plot["ci_upper"] - plot["coef"],
        ]
    )
    colors = ["#8b5e00", "#087b7f", "#2469a0", "#5b6570"][::-1]
    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    ax.errorbar(
        plot["coef"],
        y,
        xerr=xerr,
        fmt="none",
        ecolor="#7c8791",
        elinewidth=2,
        capsize=5,
        zorder=1,
    )
    ax.scatter(plot["coef"], y, s=78, c=colors, edgecolor="white", linewidth=1.2, zorder=2)
    ax.axvline(0, color="#b34836", linestyle="--", linewidth=1.3)
    ax.set_yticks(y, plot["label"])
    ax.set_xlabel("Theta và khoảng tin cậy 95%")
    ax.set_title("Leverage trễ một quý → ROA hiện tại")
    ax.grid(axis="x", color="#d9e0e4", linewidth=0.8)
    ax.spines[["top", "right", "left"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIGURE_FILE, dpi=180, bbox_inches="tight")
    plt.close(fig)


def markdown_table(frame: pd.DataFrame, columns: list[str], labels: list[str]) -> str:
    lines = [
        "| " + " | ".join(labels) + " |",
        "|" + "|".join(["---"] * len(columns)) + "|",
    ]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            if column == "p_value":
                values.append(fmt_p(value))
            elif column in {"coef", "se_cluster_firm", "ci_lower", "ci_upper"}:
                values.append(fmt(value))
            else:
                values.append(str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def html_table(
    frame: pd.DataFrame,
    columns: list[str],
    labels: list[str],
    formatters: dict[str, object] | None = None,
) -> str:
    formatters = formatters or {}
    head = "".join(f"<th>{html.escape(label)}</th>" for label in labels)
    body = []
    for _, row in frame.iterrows():
        cells = []
        for column in columns:
            value = row[column]
            formatter = formatters.get(column)
            display = formatter(value) if callable(formatter) else value
            cells.append(f"<td>{html.escape(str(display))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<div class='table-wrap'><table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    two_main = pd.read_csv(TWO_DIR / "main_models.csv")
    two_robust = pd.read_csv(TWO_DIR / "robustness_checks.csv")
    two_nuisance = pd.read_csv(TWO_DIR / "nuisance_oof_metrics.csv")
    two_coverage = pd.read_csv(TWO_DIR / "period_coverage.csv")
    two_quality = quality_map(TWO_DIR / "data_quality_summary.csv")

    three_main = pd.read_csv(THREE_DIR / "main_models.csv")
    three_robust = pd.read_csv(THREE_DIR / "robustness_checks.csv")
    three_nuisance = pd.read_csv(THREE_DIR / "nuisance_oof_metrics.csv")
    three_coverage = pd.read_csv(THREE_DIR / "period_coverage.csv")
    three_quality = quality_map(THREE_DIR / "data_quality_summary.csv")
    three_sensitivity = pd.read_csv(THREE_DIR / "sensitivity_analysis.csv")
    exchange_tests = pd.read_csv(THREE_DIR / "exchange_coefficient_test.csv")

    scope = primary_scope_rows(two_main, three_main, three_robust)
    scope.to_csv(COMPARISON_CSV, index=False, encoding="utf-8-sig")
    models = build_model_comparison(two_main, three_main)
    models.to_csv(MODEL_COMPARISON_CSV, index=False, encoding="utf-8-sig")
    write_figure(scope)

    two_primary = row_for(two_main, "primary_lagged_liabilities_roa")
    pooled = row_for(three_main, "primary_lagged_liabilities_roa")
    harmonized = row_for(
        three_robust,
        "harmonized_hose_hnx_from_three_exchange_universe",
    )
    upcom = row_for(three_robust, "exchange_UPCOM")
    two_placebo = row_for(two_robust, "placebo_future_leverage_on_current_roa")
    three_placebo = row_for(three_robust, "placebo_future_leverage_on_current_roa")
    three_fd = row_for(three_robust, "panel_first_difference_exact_2022_2025")

    added_obs = int(pooled["n_input"] - harmonized["n_input"])
    added_firms = int(pooled["firms"] - harmonized["firms"])
    magnitude_change = abs(float(pooled["coef"])) / abs(float(harmonized["coef"])) - 1
    se_change = float(pooled["se_cluster_firm"]) / float(harmonized["se_cluster_firm"]) - 1
    two_coverage_valid = two_coverage[~two_coverage["excluded_low_coverage"]]
    three_coverage_valid = three_coverage[~three_coverage["excluded_low_coverage"]]
    two_coverage_mean = float(two_coverage_valid["coverage_share"].mean())
    three_coverage_mean = float(three_coverage_valid["coverage_share"].mean())

    def nuisance_mean(frame: pd.DataFrame, learner: str) -> float:
        selected = frame[
            frame["specification"].eq("primary_lagged_liabilities_roa")
            & frame["learner"].eq(learner)
        ]
        return float(selected["oof_r2"].mean())

    two_r2_y = nuisance_mean(two_nuisance, "ml_l")
    two_r2_d = nuisance_mean(two_nuisance, "ml_m")
    three_r2_y = nuisance_mean(three_nuisance, "ml_l")
    three_r2_d = nuisance_mean(three_nuisance, "ml_m")
    sensitivity_cross = three_sensitivity[three_sensitivity["ci_upper"].ge(0)]
    first_cross = (
        float(sensitivity_cross.iloc[0]["cf_y"]) if not sensitivity_cross.empty else np.nan
    )

    scope_md = markdown_table(
        scope,
        ["label", "coef", "se_cluster_firm", "p_value", "ci_lower", "ci_upper", "n_input", "firms"],
        ["Mẫu", "Theta", "Cluster SE", "p", "CI thấp", "CI cao", "N", "Doanh nghiệp"],
    )
    selected_specs = [
        "primary_lagged_liabilities_roa",
        "interest_bearing_debt_lagged_roa",
        "liabilities_lagged_operating_roa",
        "interest_bearing_debt_lagged_operating_roa",
        "liabilities_current_roa_next_year",
        "legacy_contemporaneous_dml_clustered",
    ]
    model_display = models[models["specification"].isin(selected_specs)].copy()

    markdown = f"""# So sánh Panel DML v2: HOSE-HNX và HOSE-HNX-UPCOM

Ngày tạo: {datetime.now().strftime("%Y-%m-%d %H:%M")}

## 1. Thiết kế so sánh

Pipeline ba sàn dùng cùng cấu hình với bản HOSE-HNX v2: giai đoạn 2018-Q1 đến 2025-Q4, historical listing windows, loại doanh nghiệp tài chính, leverage và controls trễ một quý, `DoubleMLPLPR` với `approach='wg_approx'`, 5 group folds theo doanh nghiệp, 2 lần lặp, firm-clustered SE, winsor 1%-99% và tối thiểu 12 quý.

Để tránh so sánh hai universe không đồng nhất, báo cáo dùng thêm mẫu **HOSE-HNX hài hòa** được lọc từ chính historical master ba sàn. Mẫu này giữ các mã hiện ở UPCOM nhưng từng giao dịch trên HOSE/HNX, rồi chỉ loại các quan sát tại UPCOM.

Mô hình chính:

```text
ROA_it = theta * Leverage_i,t-1 + g(X_i,t-1, quarter_t) + alpha_i + epsilon_it
```

## 2. Kết quả chính

{scope_md}

Mẫu ba sàn gộp cho theta = **{fmt(pooled['coef'])}**, cluster SE = **{fmt(pooled['se_cluster_firm'])}**, p = **{fmt_p(pooled['p_value'])}**. So với mẫu HOSE-HNX hài hòa, thêm UPCOM tăng **{added_obs:,}** quan sát và **{added_firms:,}** doanh nghiệp; độ lớn tuyệt đối của theta giảm **{abs(magnitude_change):.1%}**, còn cluster SE giảm **{abs(se_change):.1%}**.

Theo quy đổi, tăng leverage 10 điểm phần trăm tương ứng với ROA thấp hơn khoảng **{abs(float(pooled['coef'])) * 10:.3f} điểm phần trăm** trong mẫu ba sàn, so với **{abs(float(harmonized['coef'])) * 10:.3f} điểm phần trăm** trong mẫu HOSE-HNX hài hòa.

UPCOM riêng trên nhóm doanh nghiệp không chuyển sàn có theta = **{fmt(upcom['coef'])}**, p = **{fmt_p(upcom['p_value'])}**. Dấu vẫn âm nhưng khoảng tin cậy rộng, nên chưa thể kết luận riêng UPCOM có hệ số khác 0.

## 3. Chất lượng dữ liệu

- Security master ba sàn: **{three_quality['historical_security_master']}** mã; có cửa sổ xác minh: **{three_quality['verified_exchange_securities']}** mã.
- Panel sau kiểm tra kế toán và loại quý coverage thấp: **{int(three_quality['analysis_rows']):,}** dòng, **{int(three_quality['analysis_firms']):,}** doanh nghiệp.
- Ba quý bị loại giống bản HOSE-HNX: **{three_quality['low_coverage_periods']}**.
- Coverage trung bình ở các quý được giữ: HOSE-HNX **{pct(two_coverage_mean)}**, ba sàn **{pct(three_coverage_mean)}**. Chênh lệch chủ yếu đến từ thiếu balance sheet ở UPCOM.
- OOF R2 mô hình chính: outcome nuisance tăng từ **{two_r2_y:.3f}** lên **{three_r2_y:.3f}**; treatment nuisance gần như không đổi, từ **{two_r2_d:.3f}** xuống **{three_r2_d:.3f}**.

## 4. Robustness và giới hạn nhận dạng

- Placebo future leverage của ba sàn: theta = **{fmt(three_placebo['coef'])}**, p = **{fmt_p(three_placebo['p_value'])}**; mạnh hơn hệ số chính và vẫn có ý nghĩa. Placebo vì vậy **không vượt qua kiểm định**.
- First-difference exact giai đoạn 2022-2025: theta = **{fmt(three_fd['coef'])}**, p = **{fmt_p(three_fd['p_value'])}**; không có ý nghĩa.
- Sensitivity companion bắt đầu có adverse CI chứa 0 tại mức confounding residual **{pct(first_cross, 0)}**.
- Kiểm định chênh lệch cặp HOSE-HNX, HOSE-UPCOM và HNX-UPCOM đều có p lớn hơn 0,05. Chưa có bằng chứng thống kê rằng theta khác nhau giữa các thị trường.

Kết luận phù hợp là: dữ liệu ba sàn củng cố **mối liên hệ âm có điều kiện** giữa leverage trễ và ROA, đồng thời tăng độ bao phủ doanh nghiệp. Tuy nhiên placebo thất bại, sensitivity còn nhạy và outcome dài hạn không xác nhận kết quả, nên chưa đủ cơ sở gọi theta là tác động nhân quả.

## 5. Artifact

- `{COMPARISON_CSV.relative_to(ROOT)}`
- `{MODEL_COMPARISON_CSV.relative_to(ROOT)}`
- `{FIGURE_FILE.relative_to(ROOT)}`
- `{HTML_REPORT.relative_to(ROOT)}`
"""
    MARKDOWN_REPORT.write_text(markdown, encoding="utf-8")

    scope_html = html_table(
        scope,
        ["label", "coef", "se_cluster_firm", "p_value", "ci_lower", "ci_upper", "n_input", "firms"],
        ["Mẫu", "Theta", "Cluster SE", "p", "CI thấp", "CI cao", "N", "DN"],
        {
            "coef": fmt,
            "se_cluster_firm": fmt,
            "p_value": fmt_p,
            "ci_lower": fmt,
            "ci_upper": fmt,
            "n_input": lambda value: f"{int(value):,}",
            "firms": lambda value: f"{int(value):,}",
        },
    )
    model_html = html_table(
        model_display,
        [
            "specification",
            "coef_hose_hnx",
            "p_value_hose_hnx",
            "coef_three_exchanges",
            "p_value_three_exchanges",
            "coef_difference_three_minus_hose_hnx",
        ],
        ["Đặc tả", "Theta 2 sàn", "p 2 sàn", "Theta 3 sàn", "p 3 sàn", "Chênh lệch"],
        {
            "coef_hose_hnx": fmt,
            "p_value_hose_hnx": fmt_p,
            "coef_three_exchanges": fmt,
            "p_value_three_exchanges": fmt_p,
            "coef_difference_three_minus_hose_hnx": fmt,
        },
    )
    exchange_html = html_table(
        exchange_tests,
        [
            "comparison",
            "difference_a_minus_b",
            "difference_se",
            "z_stat",
            "p_value_two_sided",
        ],
        ["So sánh", "Chênh lệch theta", "SE chênh lệch", "z", "p hai phía"],
        {
            "difference_a_minus_b": fmt,
            "difference_se": fmt,
            "z_stat": lambda value: fmt(value, 3),
            "p_value_two_sided": fmt_p,
        },
    )
    coverage_rows = pd.DataFrame(
        [
            {
                "sample": "HOSE-HNX v2",
                "security_master": two_quality["historical_security_master"],
                "analysis_rows": two_quality["analysis_rows"],
                "analysis_firms": two_quality["analysis_firms"],
                "mean_coverage": two_coverage_mean,
            },
            {
                "sample": "Ba sàn v2",
                "security_master": three_quality["historical_security_master"],
                "analysis_rows": three_quality["analysis_rows"],
                "analysis_firms": three_quality["analysis_firms"],
                "mean_coverage": three_coverage_mean,
            },
        ]
    )
    coverage_html = html_table(
        coverage_rows,
        ["sample", "security_master", "analysis_rows", "analysis_firms", "mean_coverage"],
        ["Mẫu", "Security master", "Panel rows", "Panel firms", "Coverage TB"],
        {
            "security_master": lambda value: f"{int(value):,}",
            "analysis_rows": lambda value: f"{int(value):,}",
            "analysis_firms": lambda value: f"{int(value):,}",
            "mean_coverage": pct,
        },
    )

    report_html = f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>So sánh Panel DML v2: ba sàn và HOSE-HNX</title>
  <style>
    :root {{
      --ink: #18232d;
      --muted: #5d6872;
      --line: #d7dfe4;
      --paper: #ffffff;
      --bg: #f4f7f8;
      --teal: #087b7f;
      --teal-soft: #e9f5f4;
      --blue: #2469a0;
      --blue-soft: #edf4fb;
      --amber: #8b5e00;
      --amber-soft: #fff5d8;
      --red: #a94435;
      --red-soft: #faece9;
    }}
    * {{ box-sizing: border-box; }}
    html {{ scroll-behavior: smooth; }}
    body {{
      margin: 0;
      color: var(--ink);
      background: var(--bg);
      font-family: Inter, "Segoe UI", Arial, sans-serif;
      font-size: 16px;
      line-height: 1.58;
      letter-spacing: 0;
    }}
    h1, h2, h3, p, td, th, code {{ overflow-wrap: anywhere; }}
    h1, h2, h3 {{ letter-spacing: 0; }}
    h1 {{ max-width: 900px; margin: 0 0 14px; font-size: 46px; line-height: 1.08; }}
    h2 {{ margin: 0 0 18px; font-size: 27px; }}
    h3 {{ margin: 0 0 8px; font-size: 17px; }}
    p {{ margin: 0 0 14px; }}
    .page {{ width: min(1160px, calc(100% - 32px)); margin: 0 auto; }}
    header {{ padding: 44px 0 34px; background: var(--paper); border-bottom: 1px solid var(--line); }}
    .eyebrow {{ color: var(--teal); font-size: 13px; font-weight: 750; text-transform: uppercase; }}
    .lead {{ max-width: 900px; color: var(--muted); font-size: 18px; }}
    .meta {{ margin-top: 18px; color: var(--muted); font-size: 13px; }}
    nav {{ position: sticky; top: 0; z-index: 5; background: rgba(255,255,255,.97); border-bottom: 1px solid var(--line); }}
    nav .page {{ display: flex; gap: 4px; overflow-x: auto; padding: 8px 0; }}
    nav a {{ padding: 7px 10px; color: var(--ink); border-radius: 4px; font-size: 13px; font-weight: 650; text-decoration: none; white-space: nowrap; }}
    nav a:hover {{ background: var(--teal-soft); color: #075b5e; }}
    main {{ padding-bottom: 54px; }}
    section {{ padding: 32px 0; border-bottom: 1px solid var(--line); }}
    .summary {{ padding: 24px 0 4px; }}
    .callout {{ padding: 20px 22px; background: var(--paper); border: 1px solid #acd2d1; border-left: 5px solid var(--teal); border-radius: 6px; }}
    .warning {{ border-color: #e6b9b0; border-left-color: var(--red); background: var(--red-soft); }}
    .stats {{ display: grid; grid-template-columns: repeat(4, minmax(0,1fr)); gap: 12px; margin: 22px 0 4px; }}
    .stat {{ min-width: 0; padding: 16px; background: var(--paper); border: 1px solid var(--line); border-radius: 6px; }}
    .stat span {{ display: block; color: var(--muted); font-size: 12px; font-weight: 700; text-transform: uppercase; }}
    .stat strong {{ display: block; margin-top: 5px; font-size: 24px; line-height: 1.15; }}
    .grid {{ display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 24px; }}
    .panel {{ min-width: 0; padding: 20px; background: var(--paper); border: 1px solid var(--line); border-radius: 6px; }}
    .formula {{ padding: 17px 20px; overflow-x: auto; color: #123d4c; background: var(--blue-soft); border-left: 4px solid var(--blue); font-family: "Cascadia Code", Consolas, monospace; }}
    .table-wrap {{ width: 100%; overflow-x: auto; background: var(--paper); border: 1px solid var(--line); border-radius: 6px; }}
    table {{ width: 100%; border-collapse: collapse; min-width: 760px; font-size: 13px; }}
    th, td {{ padding: 11px 12px; text-align: right; border-bottom: 1px solid var(--line); }}
    th {{ color: #34414c; background: #eef2f4; font-weight: 750; }}
    th:first-child, td:first-child {{ text-align: left; }}
    tbody tr:last-child td {{ border-bottom: 0; }}
    tbody tr:hover {{ background: #f8fbfb; }}
    figure {{ margin: 24px 0 0; }}
    figure img {{ display: block; width: 100%; height: auto; background: var(--paper); border: 1px solid var(--line); border-radius: 6px; }}
    figcaption {{ margin-top: 8px; color: var(--muted); font-size: 13px; }}
    .muted {{ color: var(--muted); }}
    .good {{ color: var(--teal); }}
    .caution {{ color: var(--red); }}
    footer {{ padding: 28px 0 42px; color: var(--muted); font-size: 13px; }}
    @media (max-width: 820px) {{
      h1 {{ font-size: 36px; }}
      .stats, .grid {{ grid-template-columns: 1fr 1fr; }}
    }}
    @media (max-width: 560px) {{
      .page {{ width: min(100% - 22px, 1160px); }}
      header {{ padding-top: 32px; }}
      h1 {{ font-size: 31px; }}
      .stats, .grid {{ grid-template-columns: 1fr; }}
      section {{ padding: 26px 0; }}
    }}
    @media print {{
      nav {{ display: none; }}
      body {{ background: white; }}
      section {{ break-inside: avoid; }}
    }}
  </style>
</head>
<body>
  <header>
    <div class="page">
      <p class="eyebrow">VCI historical panel · Research specification v2</p>
      <h1>So sánh ba sàn với HOSE-HNX</h1>
      <p class="lead">Cùng một pipeline panel-specific DML, cùng biến trễ và firm-clustered inference. Báo cáo tách riêng ảnh hưởng của việc bổ sung UPCOM khỏi ảnh hưởng do thay đổi universe lịch sử.</p>
      <p class="meta">Giai đoạn 2018-Q1 đến 2025-Q4 · Tạo lúc {datetime.now().strftime("%Y-%m-%d %H:%M")}</p>
    </div>
  </header>
  <nav>
    <div class="page">
      <a href="#ket-luan">Kết luận</a>
      <a href="#phuong-phap">Phương pháp</a>
      <a href="#ket-qua">Kết quả</a>
      <a href="#du-lieu">Dữ liệu</a>
      <a href="#mo-hinh">Mô hình khác</a>
      <a href="#kiem-dinh">Kiểm định</a>
    </div>
  </nav>
  <main class="page">
    <section id="ket-luan" class="summary">
      <div class="callout">
        <h2>Kết luận ngắn</h2>
        <p>Mẫu ba sàn vẫn cho hệ số âm và có ý nghĩa: <strong>theta = {fmt(pooled['coef'])}</strong>, cluster SE = {fmt(pooled['se_cluster_firm'])}, p = {fmt_p(pooled['p_value'])}. So với mẫu HOSE-HNX hài hòa, độ lớn hệ số giảm {abs(magnitude_change):.1%}; dấu và kết luận thống kê chính không đổi.</p>
        <p class="caution"><strong>Chưa được diễn giải nhân quả:</strong> placebo future leverage vẫn âm mạnh hơn hệ số chính và có ý nghĩa rất cao.</p>
      </div>
      <div class="stats">
        <div class="stat"><span>Doanh nghiệp mô hình</span><strong>{int(pooled['firms']):,}</strong></div>
        <div class="stat"><span>Quan sát mô hình</span><strong>{int(pooled['n_input']):,}</strong></div>
        <div class="stat"><span>Theta ba sàn</span><strong class="good">{fmt(pooled['coef'])}</strong></div>
        <div class="stat"><span>Coverage trung bình</span><strong>{pct(three_coverage_mean)}</strong></div>
      </div>
    </section>

    <section id="phuong-phap">
      <h2>Thiết kế so sánh</h2>
      <div class="grid">
        <div>
          <p>Hai mẫu dùng cùng treatment, controls, learner, seed, group folds, cluster SE, winsorization và ngưỡng tối thiểu 12 quý. Các quý coverage dưới 50% được xác định trước khi ước lượng.</p>
          <p>Mẫu <strong>HOSE-HNX hài hòa</strong> được lấy từ historical master ba sàn rồi chỉ giữ các quý giao dịch trên HOSE hoặc HNX. Đây là đối chứng phù hợp nhất để đo ảnh hưởng của việc thêm UPCOM.</p>
        </div>
        <div class="formula">ROA_it = θ Leverage_i,t-1 + g(X_i,t-1, quarter_t) + α_i + ε_it</div>
      </div>
    </section>

    <section id="ket-qua">
      <h2>Kết quả mô hình chính</h2>
      {scope_html}
      <figure>
        <img src="../results/vci_panel_dml_v2_three_exchanges/figures/v2_scope_primary_comparison.png" alt="Biểu đồ theta và khoảng tin cậy 95% theo phạm vi sàn">
        <figcaption>UPCOM riêng có dấu âm nhưng khoảng tin cậy rộng. Mô hình gộp ba sàn chính xác hơn nhờ số firm clusters lớn hơn.</figcaption>
      </figure>
    </section>

    <section id="du-lieu">
      <h2>Quy mô và coverage</h2>
      {coverage_html}
      <div class="grid" style="margin-top:20px">
        <div class="panel">
          <h3>Phần tăng thêm</h3>
          <p><strong>{added_obs:,}</strong> quan sát và <strong>{added_firms:,}</strong> doanh nghiệp so với HOSE-HNX hài hòa.</p>
          <p class="muted">Historical master ba sàn gồm {int(three_quality['historical_security_master']):,} mã, trong đó {int(three_quality['verified_exchange_securities']):,} mã có cửa sổ giao dịch xác minh được.</p>
        </div>
        <div class="panel">
          <h3>Điểm yếu UPCOM</h3>
          <p>Coverage trung bình của mẫu ba sàn là {pct(three_coverage_mean)}, thấp hơn HOSE-HNX ở mức {pct(two_coverage_mean)}.</p>
          <p class="muted">Nguyên nhân chính là nhiều mã UPCOM có ratios nhưng thiếu balance sheet đủ để dựng leverage và kiểm tra đẳng thức kế toán.</p>
        </div>
      </div>
    </section>

    <section id="mo-hinh">
      <h2>Outcome và treatment thay thế</h2>
      {model_html}
      <p class="muted" style="margin-top:12px">Interest-bearing debt vẫn âm mạnh trong cả hai phạm vi. Operating ROA và ROA năm tiếp theo không cho một câu chuyện nhất quán với outcome ROA chính.</p>
    </section>

    <section id="kiem-dinh">
      <h2>Placebo, sensitivity và khác biệt giữa sàn</h2>
      <div class="grid">
        <div class="panel">
          <h3>Placebo lead</h3>
          <p>Hai sàn: theta = {fmt(two_placebo['coef'])}, p = {fmt_p(two_placebo['p_value'])}.</p>
          <p>Ba sàn: theta = {fmt(three_placebo['coef'])}, p = {fmt_p(three_placebo['p_value'])}.</p>
          <p class="caution">Cả hai đều thất bại. Future leverage vẫn dự báo current ROA, gợi ý reverse causality hoặc động lực chuỗi thời gian chưa kiểm soát hết.</p>
        </div>
        <div class="panel">
          <h3>Độ nhạy</h3>
          <p>Adverse CI bắt đầu chứa 0 từ mức confounding residual {pct(first_cross, 0)}.</p>
          <p>First-difference 2022-2025: theta = {fmt(three_fd['coef'])}, p = {fmt_p(three_fd['p_value'])}.</p>
          <p class="muted">Kết quả vì vậy nhạy với giả định nhận dạng và phép biến đổi panel.</p>
        </div>
      </div>
      <div style="margin-top:20px">{exchange_html}</div>
      <p class="muted" style="margin-top:12px">Các phép kiểm định cặp dùng nhóm doanh nghiệp chỉ xuất hiện trên đúng một thị trường trong giai đoạn nghiên cứu, nhờ đó firm clusters giữa hai nhóm rời nhau.</p>
    </section>

    <section>
      <div class="callout warning">
        <h2>Cách trình bày với giảng viên</h2>
        <p>Việc thêm UPCOM làm mẫu lớn hơn và vẫn giữ dấu âm, nên tăng tính khái quát. Tuy nhiên chất lượng coverage thấp hơn, UPCOM riêng không có ý nghĩa, placebo thất bại và sensitivity khá nhạy. Vì vậy HOSE-HNX có thể tiếp tục là mẫu chính; ba sàn là robustness mở rộng, không phải bằng chứng nhân quả mạnh hơn.</p>
      </div>
    </section>
  </main>
  <footer>
    <div class="page">Nguồn: VCI/Vietcap API cache và historical listing events. Pipeline: scripts/vci_panel_dml_v2.py.</div>
  </footer>
</body>
</html>
"""
    HTML_REPORT.write_text(report_html, encoding="utf-8")
    print(f"Saved: {COMPARISON_CSV}")
    print(f"Saved: {MODEL_COMPARISON_CSV}")
    print(f"Saved: {FIGURE_FILE}")
    print(f"Saved: {MARKDOWN_REPORT}")
    print(f"Saved: {HTML_REPORT}")


if __name__ == "__main__":
    main()
