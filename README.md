# VCI Panel DML v2: Cấu trúc vốn và hiệu quả doanh nghiệp HOSE-HNX

Repository này chứa duy nhất pipeline nghiên cứu **VCI Panel DML v2** cho doanh nghiệp phi tài chính có cửa sổ niêm yết được xác minh trên HOSE hoặc HNX. Pipeline dựng universe lịch sử, xử lý dữ liệu bảng theo quý và ước lượng mối liên hệ giữa đòn bẩy tài chính trễ một quý với ROA TTM bằng panel-specific Double Machine Learning.

## Câu hỏi nghiên cứu

> Đòn bẩy tài chính tại quý trước liên hệ như thế nào với ROA TTM hiện tại, sau khi kiểm soát đặc điểm tài chính quan sát được, hiệu ứng quý và đặc điểm bất biến của doanh nghiệp?

Đặc tả chính:

\[
ROA^{TTM}_{i,t}
=\theta Leverage_{i,t-1}
+g(X_{i,t-1},Quarter_t)
+\alpha_i+\varepsilon_{i,t}
\]

- Outcome: ROA TTM tại quý \(t\).
- Treatment: tổng nợ phải trả/tổng tài sản tại \(t-1\).
- Treatment thay thế: nợ vay có lãi/tổng tài sản tại \(t-1\).
- Controls trễ: current ratio, quick ratio, asset turnover, gross margin và log market cap.
- Phạm vi: HOSE-HNX, 2018-Q1 đến 2025-Q4.

## Pipeline

1. Tải company details, listing events, ratios TTM và balance sheet từ VCI.
2. Lưu cache request và manifest có status, timestamp, SHA-256.
3. Dựng historical security master và cửa sổ niêm yết thực tế.
4. Chỉ giữ doanh nghiệp phi tài chính trong cửa sổ HOSE-HNX hợp lệ.
5. Ghép dữ liệu, kiểm tra phương trình kế toán và tạo biến trễ chính xác theo quý.
6. Loại toàn bộ quý có coverage dưới 50%; yêu cầu tối thiểu 12 quý/doanh nghiệp.
7. Winsorize 1%-99% và ước lượng `DoubleMLPLPR` với Random Forest.
8. Chạy robustness, placebo, OOF diagnostics, sensitivity và kiểm định hai sàn.

Mô hình dùng `DoubleMLPanelData(static_panel=True)`, biến đổi `wg_approx`, 5 folds theo doanh nghiệp, 2 lần repeated cross-fitting và sai số chuẩn cluster theo doanh nghiệp.

## Dữ liệu và kết quả hiện tại

| Chỉ số | Giá trị |
|---|---:|
| Historical security master | 924 mã |
| Mã có cửa sổ HOSE-HNX xác minh | 750 |
| Master panel | 18.618 quan sát, 677 doanh nghiệp |
| Analysis panel | 17.362 quan sát, 673 doanh nghiệp |
| Mẫu mô hình chính | 16.808 quan sát, 622 doanh nghiệp |
| Quý bị loại | 2018-Q1, 2021-Q2, 2021-Q3 |

Kết quả chính hiện tại: \(\theta=-0.02571\), firm-clustered SE = 0.00889, p = 0.00382, CI 95% = [-0.04313; -0.00829]. Tăng leverage 10 điểm phần trăm gắn với ROA thấp hơn khoảng 0,257 điểm phần trăm, giữ các điều kiện của mô hình không đổi.

Placebo dùng leverage tương lai vẫn có ý nghĩa và sensitivity cho thấy kết quả nhạy với omitted confounding. Vì vậy, kết quả chỉ được diễn giải là **mối liên hệ có điều kiện**, không phải bằng chứng nhân quả tuyệt đối.

## Cấu trúc repository

```text
├── data/
│   ├── raw/                         # Security master, listing windows, ratios, balance sheet, manifest
│   └── processed/                   # Master panel và analysis panel HOSE-HNX
├── reports/
│   ├── methodology.md               # Câu hỏi, nguồn dữ liệu, sơ đồ và phương pháp
│   ├── vci_panel_dml_v2_report.md    # Báo cáo kỹ thuật tự sinh
│   └── vci_panel_dml_v2_ket_qua_nghien_cuu.md
├── results/vci_panel_dml_v2/        # Kết quả, coverage, robustness và diagnostics
├── scripts/vci_panel_dml_v2.py      # Pipeline duy nhất
├── tests/test_vci_panel_dml_v2.py   # Unit tests
└── requirements.txt
```

## Cài đặt và chạy lại

```powershell
python -m venv .venv
& ".\.venv\Scripts\Activate.ps1"
python -m pip install -r requirements.txt
```

Chạy toàn bộ pipeline:

```powershell
python scripts/vci_panel_dml_v2.py --stage all --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026
```

Có thể chạy riêng các stage `download`, `panel`, `models` hoặc `report`. Stage `download` cần truy cập VCI và có thể dùng cache trong `data/raw/vci_v2_cache/`; cache không được commit, còn các CSV tổng hợp và request manifest được lưu để kiểm toán.

Chạy unit tests:

```powershell
python -m unittest discover -s tests -v
```

## Tài liệu

Đọc [phương pháp nghiên cứu](reports/methodology.md) trước để xem sơ đồ pipeline, định nghĩa biến, quy tắc coverage và giới hạn nhận dạng. Báo cáo kết quả đầy đủ nằm tại [vci_panel_dml_v2_ket_qua_nghien_cuu.md](reports/vci_panel_dml_v2_ket_qua_nghien_cuu.md).
