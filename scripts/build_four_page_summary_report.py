"""Build a concise four-page report for the two- and three-exchange DML results."""

from __future__ import annotations

import html
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
TWO_DIR = ROOT / "results" / "vci_panel_dml_v2"
THREE_DIR = ROOT / "results" / "vci_panel_dml_v2_three_exchanges"
OUTPUT_FILE = ROOT / "reports" / "bao_cao_tom_tat_dml_2_san_va_3_san_4_trang.html"


def row_for(frame: pd.DataFrame, specification: str) -> pd.Series:
    rows = frame[frame["specification"].eq(specification)]
    if rows.empty:
        raise KeyError(f"Missing specification: {specification}")
    return rows.iloc[0]


def quality_map(path: Path) -> dict[str, str]:
    frame = pd.read_csv(path)
    return dict(zip(frame["metric"], frame["value"], strict=True))


def fmt(value: object, digits: int = 4) -> str:
    number = float(value)
    return "NA" if not np.isfinite(number) else f"{number:.{digits}f}"


def fmt_p(value: object) -> str:
    number = float(value)
    return f"{number:.2e}" if number < 0.001 else f"{number:.4f}"


def integer(value: object) -> str:
    return f"{int(float(value)):,}".replace(",", ".")


def percent(value: object, digits: int = 1) -> str:
    return f"{float(value) * 100:.{digits}f}%".replace(".", ",")


def table(headers: list[str], rows: list[list[object]], numeric_from: int = 1) -> str:
    head = "".join(f"<th>{html.escape(header)}</th>" for header in headers)
    body = []
    for row in rows:
        cells = []
        for index, value in enumerate(row):
            class_name = " class='num'" if index >= numeric_from else ""
            cells.append(f"<td{class_name}>{html.escape(str(value))}</td>")
        body.append("<tr>" + "".join(cells) + "</tr>")
    return f"<table><thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table>"


def main() -> None:
    two_main = pd.read_csv(TWO_DIR / "main_models.csv")
    two_robust = pd.read_csv(TWO_DIR / "robustness_checks.csv")
    two_quality = quality_map(TWO_DIR / "data_quality_summary.csv")
    two_coverage = pd.read_csv(TWO_DIR / "period_coverage.csv")
    two_nuisance = pd.read_csv(TWO_DIR / "nuisance_oof_metrics.csv")
    two_sensitivity = pd.read_csv(TWO_DIR / "sensitivity_analysis.csv")

    three_main = pd.read_csv(THREE_DIR / "main_models.csv")
    three_robust = pd.read_csv(THREE_DIR / "robustness_checks.csv")
    three_quality = quality_map(THREE_DIR / "data_quality_summary.csv")
    three_coverage = pd.read_csv(THREE_DIR / "period_coverage.csv")
    three_nuisance = pd.read_csv(THREE_DIR / "nuisance_oof_metrics.csv")
    three_sensitivity = pd.read_csv(THREE_DIR / "sensitivity_analysis.csv")
    exchange_tests = pd.read_csv(THREE_DIR / "exchange_coefficient_test.csv")

    two_primary = row_for(two_main, "primary_lagged_liabilities_roa")
    two_interest = row_for(two_main, "interest_bearing_debt_lagged_roa")
    two_operating = row_for(two_main, "liabilities_lagged_operating_roa")
    two_next_year = row_for(two_main, "liabilities_current_roa_next_year")
    two_placebo = row_for(two_robust, "placebo_future_leverage_on_current_roa")
    two_covid = row_for(two_robust, "exclude_covid_2020_2021")
    two_continuous = row_for(two_robust, "continuously_listed")
    two_min20 = row_for(two_robust, "minimum_20_quarters")
    two_fd = row_for(two_robust, "panel_first_difference_exact_2022_2025")

    three_primary = row_for(three_main, "primary_lagged_liabilities_roa")
    three_interest = row_for(three_main, "interest_bearing_debt_lagged_roa")
    three_operating = row_for(three_main, "liabilities_lagged_operating_roa")
    three_next_year = row_for(three_main, "liabilities_current_roa_next_year")
    three_placebo = row_for(three_robust, "placebo_future_leverage_on_current_roa")
    three_covid = row_for(three_robust, "exclude_covid_2020_2021")
    three_continuous = row_for(three_robust, "continuously_listed")
    three_min20 = row_for(three_robust, "minimum_20_quarters")
    three_fd = row_for(three_robust, "panel_first_difference_exact_2022_2025")
    harmonized = row_for(
        three_robust,
        "harmonized_hose_hnx_from_three_exchange_universe",
    )
    exchange_hose = row_for(three_robust, "exchange_HOSE")
    exchange_hnx = row_for(three_robust, "exchange_HNX")
    exchange_upcom = row_for(three_robust, "exchange_UPCOM")

    two_valid_coverage = two_coverage[~two_coverage["excluded_low_coverage"]]
    three_valid_coverage = three_coverage[~three_coverage["excluded_low_coverage"]]
    two_coverage_mean = float(two_valid_coverage["coverage_share"].mean())
    three_coverage_mean = float(three_valid_coverage["coverage_share"].mean())

    def nuisance_r2(frame: pd.DataFrame, learner: str) -> float:
        rows = frame[
            frame["specification"].eq("primary_lagged_liabilities_roa")
            & frame["learner"].eq(learner)
        ]
        return float(rows["oof_r2"].mean())

    two_r2_y = nuisance_r2(two_nuisance, "ml_l")
    two_r2_d = nuisance_r2(two_nuisance, "ml_m")
    three_r2_y = nuisance_r2(three_nuisance, "ml_l")
    three_r2_d = nuisance_r2(three_nuisance, "ml_m")

    two_sensitive_at = float(two_sensitivity.loc[two_sensitivity["ci_upper"].ge(0), "cf_y"].iloc[0])
    three_sensitive_at = float(
        three_sensitivity.loc[three_sensitivity["ci_upper"].ge(0), "cf_y"].iloc[0]
    )
    coefficient_reduction = 1 - abs(float(three_primary["coef"])) / abs(float(harmonized["coef"]))
    observations_added = int(three_primary["n_input"] - harmonized["n_input"])
    firms_added = int(three_primary["firms"] - harmonized["firms"])

    two_main_table = table(
        ["Đặc tả", "Theta", "Cluster SE", "p", "N"],
        [
            [
                "Nợ phải trả trễ → ROA",
                fmt(two_primary["coef"], 5),
                fmt(two_primary["se_cluster_firm"], 5),
                fmt_p(two_primary["p_value"]),
                integer(two_primary["n_input"]),
            ],
            [
                "Nợ vay trễ → ROA",
                fmt(two_interest["coef"], 5),
                fmt(two_interest["se_cluster_firm"], 5),
                fmt_p(two_interest["p_value"]),
                integer(two_interest["n_input"]),
            ],
            [
                "Nợ phải trả trễ → Operating ROA",
                fmt(two_operating["coef"], 5),
                fmt(two_operating["se_cluster_firm"], 5),
                fmt_p(two_operating["p_value"]),
                integer(two_operating["n_input"]),
            ],
            [
                "Nợ hiện tại → ROA năm sau",
                fmt(two_next_year["coef"], 5),
                fmt(two_next_year["se_cluster_firm"], 5),
                fmt_p(two_next_year["p_value"]),
                integer(two_next_year["n_input"]),
            ],
        ],
    )
    two_robust_table = table(
        ["Kiểm định", "Theta", "p"],
        [
            ["Loại COVID 2020–2021", fmt(two_covid["coef"], 5), fmt_p(two_covid["p_value"])],
            ["Liên tục niêm yết", fmt(two_continuous["coef"], 5), fmt_p(two_continuous["p_value"])],
            ["Tối thiểu 20 quý", fmt(two_min20["coef"], 5), fmt_p(two_min20["p_value"])],
            ["First difference 2022–2025", fmt(two_fd["coef"], 5), fmt_p(two_fd["p_value"])],
            ["Placebo: leverage tương lai", fmt(two_placebo["coef"], 5), fmt_p(two_placebo["p_value"])],
        ],
    )
    three_main_table = table(
        ["Đặc tả", "Theta", "Cluster SE", "p", "N"],
        [
            [
                "Nợ phải trả trễ → ROA",
                fmt(three_primary["coef"], 5),
                fmt(three_primary["se_cluster_firm"], 5),
                fmt_p(three_primary["p_value"]),
                integer(three_primary["n_input"]),
            ],
            [
                "Nợ vay trễ → ROA",
                fmt(three_interest["coef"], 5),
                fmt(three_interest["se_cluster_firm"], 5),
                fmt_p(three_interest["p_value"]),
                integer(three_interest["n_input"]),
            ],
            [
                "Nợ phải trả trễ → Operating ROA",
                fmt(three_operating["coef"], 5),
                fmt(three_operating["se_cluster_firm"], 5),
                fmt_p(three_operating["p_value"]),
                integer(three_operating["n_input"]),
            ],
            [
                "Nợ hiện tại → ROA năm sau",
                fmt(three_next_year["coef"], 5),
                fmt(three_next_year["se_cluster_firm"], 5),
                fmt_p(three_next_year["p_value"]),
                integer(three_next_year["n_input"]),
            ],
        ],
    )
    scope_table = table(
        ["Mẫu", "Theta", "SE", "p", "Doanh nghiệp"],
        [
            [
                "HOSE–HNX hài hòa",
                fmt(harmonized["coef"], 5),
                fmt(harmonized["se_cluster_firm"], 5),
                fmt_p(harmonized["p_value"]),
                integer(harmonized["firms"]),
            ],
            [
                "Ba sàn gộp",
                fmt(three_primary["coef"], 5),
                fmt(three_primary["se_cluster_firm"], 5),
                fmt_p(three_primary["p_value"]),
                integer(three_primary["firms"]),
            ],
            [
                "HOSE riêng",
                fmt(exchange_hose["coef"], 5),
                fmt(exchange_hose["se_cluster_firm"], 5),
                fmt_p(exchange_hose["p_value"]),
                integer(exchange_hose["firms"]),
            ],
            [
                "HNX riêng",
                fmt(exchange_hnx["coef"], 5),
                fmt(exchange_hnx["se_cluster_firm"], 5),
                fmt_p(exchange_hnx["p_value"]),
                integer(exchange_hnx["firms"]),
            ],
            [
                "UPCOM riêng",
                fmt(exchange_upcom["coef"], 5),
                fmt(exchange_upcom["se_cluster_firm"], 5),
                fmt_p(exchange_upcom["p_value"]),
                integer(exchange_upcom["firms"]),
            ],
        ],
    )
    exchange_test_table = table(
        ["Chênh lệch", "Delta theta", "p hai phía"],
        [
            [
                row["comparison"],
                fmt(row["difference_a_minus_b"], 5),
                fmt_p(row["p_value_two_sided"]),
            ]
            for _, row in exchange_tests.iterrows()
        ],
    )
    final_comparison_table = table(
        ["Tiêu chí", "HOSE–HNX", "Ba sàn"],
        [
            ["Doanh nghiệp trong mô hình", integer(two_primary["firms"]), integer(three_primary["firms"])],
            ["Quan sát trong mô hình", integer(two_primary["n_input"]), integer(three_primary["n_input"])],
            ["Theta chính", fmt(two_primary["coef"], 5), fmt(three_primary["coef"], 5)],
            ["Cluster SE", fmt(two_primary["se_cluster_firm"], 5), fmt(three_primary["se_cluster_firm"], 5)],
            ["Coverage trung bình", percent(two_coverage_mean), percent(three_coverage_mean)],
            ["OOF R² outcome", fmt(two_r2_y, 3), fmt(three_r2_y, 3)],
            ["OOF R² treatment", fmt(two_r2_d, 3), fmt(three_r2_d, 3)],
            ["Placebo theta", fmt(two_placebo["coef"], 5), fmt(three_placebo["coef"], 5)],
            ["Sensitivity CI chứa 0 từ", percent(two_sensitive_at, 0), percent(three_sensitive_at, 0)],
        ],
    )

    created = datetime.now().strftime("%d/%m/%Y %H:%M")
    report = f"""<!doctype html>
<html lang="vi">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Báo cáo tóm tắt DML: HOSE–HNX và ba sàn</title>
  <style>
    :root {{
      --ink: #17232d;
      --muted: #5c6872;
      --line: #ccd6dc;
      --paper: #fff;
      --bg: #e9eef1;
      --teal: #087b7f;
      --teal-soft: #e8f4f3;
      --blue: #28699e;
      --blue-soft: #edf4fa;
      --amber: #946600;
      --amber-soft: #fff5d8;
      --red: #a53f33;
      --red-soft: #faece9;
    }}
    * {{ box-sizing: border-box; }}
    html {{ background: var(--bg); }}
    body {{
      margin: 0;
      color: var(--ink);
      background: var(--bg);
      font-family: "Segoe UI", Arial, sans-serif;
      font-size: 9.5pt;
      line-height: 1.38;
      letter-spacing: 0;
    }}
    .sheet {{
      position: relative;
      width: 210mm;
      height: 297mm;
      margin: 8mm auto;
      padding: 12mm 14mm 13mm;
      overflow: hidden;
      background: var(--paper);
      box-shadow: 0 6px 22px rgba(23, 35, 45, .12);
      break-after: page;
      page-break-after: always;
    }}
    .sheet:last-child {{ break-after: auto; page-break-after: auto; }}
    h1, h2, h3, p, li, td, th {{ overflow-wrap: anywhere; }}
    h1 {{
      margin: 0 0 4mm;
      font-size: 24pt;
      line-height: 1.08;
      letter-spacing: 0;
    }}
    h2 {{
      margin: 0 0 3mm;
      padding-bottom: 1.8mm;
      font-size: 16pt;
      line-height: 1.15;
      border-bottom: 1px solid var(--line);
      letter-spacing: 0;
    }}
    h3 {{ margin: 0 0 1.5mm; font-size: 11pt; letter-spacing: 0; }}
    p {{ margin: 0 0 2.2mm; }}
    ul, ol {{ margin: 1.2mm 0 2mm; padding-left: 5mm; }}
    li {{ margin-bottom: 1mm; }}
    strong {{ font-weight: 750; }}
    .eyebrow {{
      margin-bottom: 2mm;
      color: var(--teal);
      font-size: 8.5pt;
      font-weight: 750;
      text-transform: uppercase;
    }}
    .lead {{ max-width: 168mm; color: var(--muted); font-size: 11.5pt; }}
    .meta {{ margin-top: 4mm; color: var(--muted); font-size: 8.5pt; }}
    .rule {{ width: 25mm; height: 1.2mm; margin: 7mm 0; background: var(--teal); }}
    .grid-2 {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 4mm; }}
    .grid-3 {{ display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 3mm; }}
    .metrics {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 2.5mm; margin: 3mm 0; }}
    .metric {{
      min-width: 0;
      padding: 2.7mm;
      border: 1px solid var(--line);
      border-top: 1.2mm solid var(--teal);
      background: var(--paper);
    }}
    .metric span {{ display: block; color: var(--muted); font-size: 7.5pt; font-weight: 700; text-transform: uppercase; }}
    .metric strong {{ display: block; margin-top: 1mm; font-size: 14pt; line-height: 1.05; }}
    .panel {{
      min-width: 0;
      padding: 3.2mm;
      border: 1px solid var(--line);
      background: #fff;
    }}
    .soft {{ background: var(--teal-soft); border-color: #afd2d1; }}
    .blue {{ background: var(--blue-soft); border-color: #b8cee0; }}
    .amber {{ background: var(--amber-soft); border-color: #e6cf94; }}
    .warning {{ background: var(--red-soft); border-color: #e1b5ae; }}
    .takeaway {{
      margin: 3mm 0;
      padding: 3.2mm 4mm;
      border-left: 1.4mm solid var(--teal);
      background: var(--teal-soft);
      font-size: 10pt;
    }}
    .takeaway.warning {{ border-left-color: var(--red); }}
    .equation {{
      margin: 3mm 0;
      padding: 3mm 4mm;
      overflow: hidden;
      border-left: 1.2mm solid var(--blue);
      background: var(--blue-soft);
      font-family: "Cascadia Mono", Consolas, monospace;
      font-size: 9pt;
      white-space: nowrap;
    }}
    .pipeline {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 2.5mm;
      margin-top: 2mm;
      counter-reset: step;
    }}
    .step {{
      position: relative;
      min-height: 22mm;
      padding: 3mm 3mm 2.5mm 10mm;
      border: 1px solid var(--line);
    }}
    .step::before {{
      counter-increment: step;
      content: counter(step);
      position: absolute;
      top: 3mm;
      left: 3mm;
      width: 5mm;
      height: 5mm;
      color: white;
      background: var(--teal);
      font-size: 7.5pt;
      font-weight: 800;
      line-height: 5mm;
      text-align: center;
    }}
    .step b {{ display: block; margin-bottom: .8mm; font-size: 8.8pt; }}
    .step span {{ color: var(--muted); font-size: 8pt; }}
    table {{
      width: 100%;
      margin: 2mm 0 3mm;
      border-collapse: collapse;
      table-layout: fixed;
      font-size: 8.2pt;
    }}
    th, td {{
      padding: 1.8mm 2mm;
      border: 1px solid var(--line);
      vertical-align: middle;
    }}
    th {{ color: #33414c; background: #edf1f3; font-weight: 750; text-align: left; }}
    td.num, th:not(:first-child) {{ text-align: right; font-variant-numeric: tabular-nums; }}
    tr {{ break-inside: avoid; page-break-inside: avoid; }}
    .compact {{ font-size: 8pt; }}
    .compact th, .compact td {{ padding: 1.5mm 1.8mm; }}
    .two-col-list {{ columns: 2; column-gap: 6mm; }}
    .two-col-list li {{ break-inside: avoid; }}
    .good {{ color: var(--teal); }}
    .bad {{ color: var(--red); }}
    .muted {{ color: var(--muted); }}
    .small {{ font-size: 8pt; }}
    .footer {{
      position: absolute;
      left: 14mm;
      right: 14mm;
      bottom: 5mm;
      display: flex;
      justify-content: space-between;
      padding-top: 1.5mm;
      color: var(--muted);
      border-top: 1px solid var(--line);
      font-size: 7.5pt;
    }}
    @page {{ size: A4; margin: 0; }}
    @media print {{
      html, body {{ background: white; }}
      .sheet {{ margin: 0; box-shadow: none; }}
    }}
    @media screen and (max-width: 900px) {{
      .sheet {{ transform-origin: top left; }}
    }}
  </style>
</head>
<body>
  <section class="sheet">
    <p class="eyebrow">Báo cáo tóm tắt nghiên cứu · VCI Panel DML v2</p>
    <h1>Cấu trúc vốn và hiệu quả hoạt động doanh nghiệp</h1>
    <p class="lead">So sánh kết quả trên doanh nghiệp phi tài chính thuộc HOSE–HNX và mẫu mở rộng HOSE–HNX–UPCOM, giai đoạn 2018-Q1 đến 2025-Q4.</p>
    <div class="rule"></div>

    <div class="grid-2">
      <div class="panel soft">
        <h3>Câu hỏi nghiên cứu</h3>
        <p>Đòn bẩy tài chính của quý trước có liên hệ như thế nào với ROA hiện tại, sau khi kiểm soát đặc điểm doanh nghiệp và hiệu ứng thời gian?</p>
      </div>
      <div class="panel blue">
        <h3>Thông điệp chính</h3>
        <p>Cả hai phạm vi đều cho <strong>theta âm và có ý nghĩa</strong>. Thêm UPCOM làm mẫu lớn hơn nhưng coverage thấp hơn; các kiểm định nhận dạng chưa cho phép kết luận nhân quả.</p>
      </div>
    </div>

    <h2 style="margin-top:5mm">Pipeline và đặc tả chung</h2>
    <div class="pipeline">
      <div class="step"><b>Historical universe</b><span>Dựng cửa sổ niêm yết/giao dịch thực tế, gồm mã chuyển sàn và hủy niêm yết.</span></div>
      <div class="step"><b>Thu thập VCI</b><span>Ratios TTM, balance sheet, company details và events; lưu cache và manifest.</span></div>
      <div class="step"><b>Làm sạch</b><span>Loại tài chính; kiểm tra Assets = Liabilities + Equity; loại pre-IPO/post-delisting.</span></div>
      <div class="step"><b>Tạo biến động</b><span>Leverage và controls trễ một quý; ROA hiện tại, operating ROA và ROA t+4.</span></div>
      <div class="step"><b>Panel DML</b><span>DoubleMLPLPR, within-group, 5 group folds × 2 lần lặp, Random Forest.</span></div>
      <div class="step"><b>Suy luận</b><span>Firm-clustered SE, OOF R², placebo lead, sensitivity và robustness.</span></div>
    </div>

    <div class="equation">ROA_it = θ Leverage_i,t−1 + g(X_i,t−1, Quarter_t) + α_i + ε_it</div>

    <div class="grid-3">
      <div class="panel">
        <h3>Treatment chính</h3>
        <p class="small">Tổng nợ phải trả / tổng tài sản, trễ một quý.</p>
      </div>
      <div class="panel">
        <h3>Controls</h3>
        <p class="small">Current ratio, quick ratio, asset turnover, gross margin, log market cap; đều trễ.</p>
      </div>
      <div class="panel">
        <h3>Quy tắc mẫu</h3>
        <p class="small">Tối thiểu 12 quý; winsor 1%–99%; loại 2018-Q1, 2021-Q2 và 2021-Q3 do burn-in/coverage.</p>
      </div>
    </div>

    <div class="takeaway warning">
      <strong>Cách hiểu theta:</strong> đây là quan hệ within-firm sau partial-out, không tự động là tác động nhân quả. DML giảm sai lệch do mô hình hóa nuisance nhưng không loại bỏ confounding không quan sát thay đổi theo thời gian.
    </div>
    <div class="footer"><span>Nguồn: VCI/Vietcap API và historical events</span><span>Trang 1/4</span></div>
  </section>

  <section class="sheet">
    <p class="eyebrow">Phần I</p>
    <h2>HOSE–HNX: kết quả nghiên cứu chính</h2>
    <div class="metrics">
      <div class="metric"><span>Security master</span><strong>{integer(two_quality['historical_security_master'])}</strong></div>
      <div class="metric"><span>Analysis firms</span><strong>{integer(two_quality['analysis_firms'])}</strong></div>
      <div class="metric"><span>DML firms</span><strong>{integer(two_primary['firms'])}</strong></div>
      <div class="metric"><span>Coverage TB</span><strong>{percent(two_coverage_mean)}</strong></div>
    </div>

    <div class="takeaway">
      Mô hình chính cho <strong>theta = {fmt(two_primary['coef'], 5)}</strong>, cluster SE = {fmt(two_primary['se_cluster_firm'], 5)}, p = {fmt_p(two_primary['p_value'])}, CI 95% = [{fmt(two_primary['ci_lower'], 5)}; {fmt(two_primary['ci_upper'], 5)}]. Tăng leverage 10 điểm phần trăm tương ứng ROA thấp hơn khoảng <strong>{abs(float(two_primary['coef'])) * 10:.3f} điểm phần trăm</strong>.
    </div>

    <h3>Kết quả chính và biến thay thế</h3>
    {two_main_table}

    <div class="grid-2">
      <div>
        <h3>Robustness trọng tâm</h3>
        {two_robust_table}
      </div>
      <div>
        <h3>Diễn giải</h3>
        <ul>
          <li>Dấu âm giữ khi loại COVID, chỉ giữ doanh nghiệp liên tục niêm yết và yêu cầu tối thiểu 20 quý.</li>
          <li>Nợ vay chịu lãi có hệ số âm mạnh hơn, phù hợp với kênh chi phí tài trợ.</li>
          <li>Operating ROA và ROA năm tiếp theo không có ý nghĩa, nên bằng chứng chưa nhất quán giữa các outcome.</li>
          <li>First difference giai đoạn 2022–2025 không có ý nghĩa.</li>
        </ul>
      </div>
    </div>

    <div class="grid-2" style="margin-top:3mm">
      <div class="panel blue">
        <h3>Chẩn đoán learner</h3>
        <p>OOF R² outcome = <strong>{fmt(two_r2_y, 3)}</strong>; OOF R² treatment = <strong>{fmt(two_r2_d, 3)}</strong>. Learner có tín hiệu dự báo ngoài fold, nhưng đây không phải kiểm định nhân quả.</p>
      </div>
      <div class="panel warning">
        <h3>Giới hạn nhận dạng</h3>
        <p>Placebo dùng leverage tương lai vẫn âm mạnh: theta = <strong>{fmt(two_placebo['coef'], 5)}</strong>, p = {fmt_p(two_placebo['p_value'])}. Sensitivity CI chứa 0 từ mức confounding residual {percent(two_sensitive_at, 0)}.</p>
      </div>
    </div>

    <div class="takeaway warning">
      <strong>Kết luận phần I:</strong> HOSE–HNX cho bằng chứng khá ổn định về mối liên hệ âm có điều kiện giữa leverage trễ và ROA. Tuy nhiên placebo thất bại và outcome dài hạn không xác nhận, nên không dùng từ “tác động nhân quả”.
    </div>
    <div class="footer"><span>Phạm vi chính: doanh nghiệp phi tài chính HOSE–HNX</span><span>Trang 2/4</span></div>
  </section>

  <section class="sheet">
    <p class="eyebrow">Phần II</p>
    <h2>Mở rộng HOSE–HNX–UPCOM</h2>
    <div class="metrics">
      <div class="metric"><span>Security master</span><strong>{integer(three_quality['historical_security_master'])}</strong></div>
      <div class="metric"><span>Analysis firms</span><strong>{integer(three_quality['analysis_firms'])}</strong></div>
      <div class="metric"><span>DML firms</span><strong>{integer(three_primary['firms'])}</strong></div>
      <div class="metric"><span>Coverage TB</span><strong>{percent(three_coverage_mean)}</strong></div>
    </div>

    <div class="takeaway">
      Ba sàn gộp cho <strong>theta = {fmt(three_primary['coef'], 5)}</strong>, cluster SE = {fmt(three_primary['se_cluster_firm'], 5)}, p = {fmt_p(three_primary['p_value'])}. So với HOSE–HNX hài hòa, thêm UPCOM tăng <strong>{integer(observations_added)} quan sát</strong> và <strong>{integer(firms_added)} doanh nghiệp</strong>; độ lớn theta giảm {percent(coefficient_reduction)}.
    </div>

    <h3>Kết quả chính và biến thay thế</h3>
    {three_main_table}

    <div class="grid-2">
      <div>
        <h3>So sánh theo phạm vi/sàn</h3>
        {scope_table}
      </div>
      <div>
        <h3>Kiểm định chênh lệch hệ số</h3>
        {exchange_test_table}
        <p class="small muted">Các mô hình riêng sàn loại doanh nghiệp chuyển sàn để các tập firm clusters rời nhau. Không phép kiểm định cặp nào có p &lt; 0,05.</p>
      </div>
    </div>

    <div class="grid-2" style="margin-top:3mm">
      <div class="panel amber">
        <h3>Lợi ích khi thêm UPCOM</h3>
        <ul class="small">
          <li>Tăng mạnh số doanh nghiệp và quan sát.</li>
          <li>Dấu âm và ý nghĩa của hệ số gộp không đổi.</li>
          <li>Tăng tính khái quát cho thị trường công ty đại chúng.</li>
        </ul>
      </div>
      <div class="panel warning">
        <h3>Chi phí dữ liệu</h3>
        <ul class="small">
          <li>Coverage trung bình giảm từ {percent(two_coverage_mean)} xuống {percent(three_coverage_mean)}.</li>
          <li>Nhiều mã UPCOM thiếu balance sheet đủ để dựng treatment.</li>
          <li>UPCOM riêng có CI rộng và p = {fmt_p(exchange_upcom['p_value'])}.</li>
        </ul>
      </div>
    </div>

    <div class="takeaway warning">
      <strong>Kết luận phần II:</strong> UPCOM giúp mở rộng mẫu nhưng không tạo bằng chứng nhận dạng mạnh hơn. Placebo ba sàn vẫn thất bại: theta = {fmt(three_placebo['coef'], 5)}, p = {fmt_p(three_placebo['p_value'])}; first difference có p = {fmt_p(three_fd['p_value'])}.
    </div>
    <div class="footer"><span>Mẫu mở rộng dùng cùng pipeline và tham số với HOSE–HNX</span><span>Trang 3/4</span></div>
  </section>

  <section class="sheet">
    <p class="eyebrow">Tổng hợp</p>
    <h2>So sánh, kết luận và khuyến nghị báo cáo</h2>
    {final_comparison_table}

    <div class="grid-2">
      <div class="panel soft">
        <h3>Điểm nhất quán</h3>
        <ul>
          <li>Theta chính đều âm, có ý nghĩa ở mức 1%.</li>
          <li>Interest-bearing debt cho hệ số âm mạnh ở cả hai mẫu.</li>
          <li>Dấu âm giữ qua nhiều ngưỡng winsor, số quý tối thiểu, loại COVID và continuously listed.</li>
          <li>Không có bằng chứng rõ rằng hệ số khác nhau giữa HOSE, HNX và UPCOM.</li>
        </ul>
      </div>
      <div class="panel warning">
        <h3>Giới hạn phải nêu</h3>
        <ul>
          <li>Placebo lead thất bại ở cả hai phạm vi.</li>
          <li>Sensitivity trở nên không chắc chắn từ confounding residual {percent(three_sensitive_at, 0)}.</li>
          <li>Operating ROA và ROA năm tiếp theo không xác nhận nhất quán.</li>
          <li>Coverage UPCOM thấp, có thể gây selection theo khả năng công bố dữ liệu.</li>
        </ul>
      </div>
    </div>

    <h3 style="margin-top:4mm">Khuyến nghị lựa chọn mẫu</h3>
    <div class="grid-2">
      <div class="panel blue">
        <h3>Mẫu chính: HOSE–HNX</h3>
        <p>Phạm vi kinh tế rõ ràng, coverage cao và dữ liệu đồng nhất hơn. Phù hợp để trình bày kết quả trung tâm và diễn giải chính.</p>
      </div>
      <div class="panel amber">
        <h3>Robustness mở rộng: ba sàn</h3>
        <p>Chứng minh dấu âm vẫn tồn tại khi mở rộng sang UPCOM và tăng số firm clusters. Không dùng để che đi vấn đề coverage hoặc placebo.</p>
      </div>
    </div>

    <div class="takeaway" style="margin-top:4mm">
      <strong>Câu kết luận đề xuất:</strong> “Sau khi mở rộng universe, sử dụng biến trễ, group cross-fitting và sai số chuẩn cluster theo doanh nghiệp, nghiên cứu ghi nhận mối liên hệ âm có ý nghĩa giữa đòn bẩy quý trước và ROA hiện tại. Kết quả giữ dấu trên cả HOSE–HNX và mẫu ba sàn, nhưng các kiểm định placebo và sensitivity cho thấy chưa đủ cơ sở khẳng định quan hệ nhân quả.”
    </div>

    <div class="grid-2" style="margin-top:3mm">
      <div>
        <h3>Con số nên nhấn mạnh</h3>
        <ul class="small">
          <li>HOSE–HNX: theta {fmt(two_primary['coef'], 5)}, p = {fmt_p(two_primary['p_value'])}, {integer(two_primary['firms'])} doanh nghiệp.</li>
          <li>Ba sàn: theta {fmt(three_primary['coef'], 5)}, p = {fmt_p(three_primary['p_value'])}, {integer(three_primary['firms'])} doanh nghiệp.</li>
          <li>Thêm UPCOM làm độ lớn hệ số giảm {percent(coefficient_reduction)} nhưng không đổi dấu.</li>
        </ul>
      </div>
      <div>
        <h3>Artifact tái lập</h3>
        <p class="small"><code>scripts/vci_panel_dml_v2.py</code><br>
        <code>results/vci_panel_dml_v2/</code><br>
        <code>results/vci_panel_dml_v2_three_exchanges/</code></p>
        <p class="small muted">Báo cáo tạo lúc {created}.</p>
      </div>
    </div>
    <div class="footer"><span>Kết luận: bằng chứng liên hệ có điều kiện, chưa phải nhân quả</span><span>Trang 4/4</span></div>
  </section>
</body>
</html>
"""
    OUTPUT_FILE.write_text(report, encoding="utf-8")
    print(f"Saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
