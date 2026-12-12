# Tổng nợ phải trả và ROA của doanh nghiệp niêm yết Việt Nam: Chẩn đoán bằng Panel Double Machine Learning

Đề tài NCKH sinh viên (Đại học Kinh tế Quốc dân) về mối liên hệ trong nội bộ doanh nghiệp giữa nợ phải trả và ROA của doanh nghiệp phi tài chính niêm yết trên HOSE và HNX, giai đoạn 2018–2025. English version: [`README.md`](README.md).

**Bài nghiên cứu:** [`paper/capital_structure_dml_paper_en.md`](paper/capital_structure_dml_paper_en.md)

## Kết quả chính

| | Hệ số | p |
|---|---:|---:|
| Tổng nợ/tài sản (t−1) → ROA TTM, đặc tả chính | −0,0257 | 0,004 |
| Nợ vay chịu lãi/tài sản (t−1) → ROA TTM | −0,0613 | <0,001 |
| First difference, toàn giai đoạn | −0,0174 | 0,010 |
| Nợ(t−1)/Tài sản(t−4), kiểm soát tăng trưởng tài sản | −0,0491 | <0,001 |
| Nợ quý sau → ROA quý này, kiểm soát Nợ(t−1) | −0,0381 | <0,001 |

16.808 quan sát doanh nghiệp-quý, 622 doanh nghiệp, 29 quý. Sai số chuẩn cluster theo doanh nghiệp.

- Tỷ lệ nợ cao hơn 10 điểm % đi kèm ROA thấp hơn 0,26 điểm %. Một độ lệch chuẩn trong nội bộ doanh nghiệp tương ứng khoảng 4% ROA trung bình.
- Dấu âm giữ nguyên qua các phép ước lượng, thuật toán (random forest, boosting, Lasso), bộ biến kiểm soát và mẫu.
- Quan hệ âm **không** chủ yếu do lợi nhuận giữ lại làm phình mẫu số: dùng tài sản đo trước cửa sổ ROA và kiểm soát tăng trưởng, hệ số vẫn âm.
- ROA tác động ngược lên tỷ lệ nợ, nên đây là mối liên hệ có điều kiện vững, **không phải tác động nhân quả của nợ**.
- Một biến bị bỏ sót phải giải thích 5,2% phương sai còn lại của cả ROA lẫn nợ mới xóa được kết quả; không biến quan sát nào mạnh như vậy ở cả hai phía.

## Cấu trúc repo

```text
paper/
  capital_structure_dml_paper_en.md    # Bài nghiên cứu hiện hành (tiếng Anh)
  figures/                             # Hình dùng trong bài
scripts/
  vci_panel_dml_v2.py                  # Tải dữ liệu, dựng panel, mô hình chính và robustness
  identification_diagnostics.py        # Chẩn đoán nhận diện A-F trên cùng mẫu
  descriptive_statistics.py            # Bảng 1 và ma trận tương quan
  additional_robustness.py             # Độ trễ dài hơn và control xác định trước
  analyze_missingness.py               # Độ phủ và chọn mẫu quanh 2021Q2/Q3
  verify_listing_windows.py            # Đối chiếu cửa sổ niêm yết với dữ liệu chính thức
  diagnose_irm_warning.py              # Chẩn đoán cảnh báo của phần mở rộng nhị phân
  audit_outputs.py                     # Kiểm tra toàn vẹn các file kết quả
extensions/
  binary_treatment_irm.py              # Phần mở rộng binary treatment (thăm dò)
  dose_response_plot.py                # Biểu đồ hình dạng quan hệ
tests/                                 # Unit test, gồm test tìm lại hệ số trên dữ liệu giả lập
data/raw/, data/processed/             # Dữ liệu VCI và panel đã dựng
results/vci_panel_dml_v2/              # Toàn bộ bảng kết quả được trích trong bài
reports/                               # Audit, missingness, kiểm tra nguồn, checklist, báo cáo tự sinh
docs/data_dictionary_en.md             # Định nghĩa biến và đơn vị
archive/                               # Bản thảo và báo cáo cũ, giữ để truy vết
```

## Cách chạy lại

Xem các lệnh trong [`README.md`](README.md#reproduce). Cài môi trường bằng `python -m pip install -r requirements-lock.txt`; `vnstock` chỉ cần khi tải lại dữ liệu thô (`requirements-data.txt`).

## Ghi chú kỹ thuật

1. `DoubleMLIRM` dùng random state toàn cục khi chia fold, nên phải gọi `np.random.seed(seed)` ngay trước mỗi lần `.fit()` để tái lập.
2. Phần binary treatment không loại bỏ fixed effect doanh nghiệp như đặc tả chính, và overlap kém ở các ngưỡng tercile/quartile; chỉ dùng để đối chiếu dấu.
3. Mọi so sánh trong `identification_diagnostics.py` chạy trên cùng một mẫu, nên chênh lệch hệ số không đến từ thay đổi mẫu.
