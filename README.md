# Capital Structure & ROA — Panel Double Machine Learning

Nghiên cứu mối liên hệ có điều kiện giữa tổng nghĩa vụ nợ, nợ vay chịu lãi và ROA của doanh nghiệp phi tài chính niêm yết trên HOSE/HNX, dùng Panel Double Machine Learning (DML). Bản tiếng Anh đã audit nằm ở [`README_EN.md`](README_EN.md) và paper hoàn chỉnh ở [`paper/capital_structure_dml_paper_en.md`](paper/capital_structure_dml_paper_en.md).

## Kết quả chính

| Đặc tả | θ / ATE | p | N |
|---|---:|---:|---:|
| **Leverage liên tục → ROA** (đặc tả chính) | −0,02571 | 0,0038 | 16.808 |
| Residualized leverage > median (binary, OLS, trimmed) | −0,01458 | <0,0001 | 14.201 |
| Residualized leverage > median (binary, Random Forest, trimmed) | −0,01156 | 0,0002 | 14.100 |
| Total liabilities/assets > 50% (binary, trimmed) | −0,01346 | <0,0001 | 12.872 |

Tỷ lệ nghĩa vụ nợ cao hơn gắn với ROA thấp hơn trong đặc tả chính. **Đây là mối liên hệ có điều kiện, chưa phải bằng chứng nhân quả** — placebo dùng treatment tương lai vẫn có ý nghĩa, first difference không có ý nghĩa và sensitivity analysis chứa 0 từ mức confounding giả định 3%. Binary IRM là exploratory, không tương đương panel fixed effects. Xem audit đầy đủ trong [`reports/technical_economic_audit_en.md`](reports/technical_economic_audit_en.md) và checklist trong [`reports/completion_checklist_en.md`](reports/completion_checklist_en.md).

![Hình dạng quan hệ Leverage-ROA](paper/figures/dose_response_plot.png)

## Cấu trúc repo

```
├── paper/
│   ├── ban_thao_v2_hoan_chinh.md   # Bài nghiên cứu đầy đủ (bản mới nhất)
│   └── figures/                     # Hình minh họa dùng trong paper
├── scripts/
│   └── vci_panel_dml_v2.py         # Pipeline chính: thu thập dữ liệu, dựng panel, ước lượng DML
├── extensions/
│   ├── binary_treatment_irm.py     # Phần mở rộng: excess leverage + DoubleMLIRM
│   └── dose_response_plot.py       # Vẽ biểu đồ hình dạng quan hệ sau khi partial-out
├── data/
│   ├── raw/                        # Dữ liệu thô tải từ VCI (đã cache)
│   └── processed/                  # Panel đã dựng (master + analysis)
├── results/vci_panel_dml_v2/       # Toàn bộ CSV kết quả (main, robustness, sensitivity, binary treatment...)
├── reports/                        # Báo cáo tự sinh từ pipeline
├── tests/                          # Unit tests
└── requirements.txt
```

## Cách chạy lại

```bash
pip install -r requirements.txt

# 1. Dựng panel từ dữ liệu thô đã có sẵn trong data/raw/
python scripts/vci_panel_dml_v2.py --stage panel --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50

# 2. Ước lượng toàn bộ đặc tả chính + robustness (mất nhiều thời gian trên máy yếu — có thể chạy qua đêm)
python scripts/vci_panel_dml_v2.py --stage models --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026

# 3. Sinh báo cáo markdown từ kết quả
python scripts/vci_panel_dml_v2.py --stage report

# 4. Phần mở rộng: excess leverage + binary treatment IRM
python extensions/binary_treatment_irm.py

# 5. Biểu đồ hình dạng quan hệ (dose-response)
python extensions/dose_response_plot.py

# Chạy unit tests
python -m unittest discover -s tests -v
```

## Ghi chú kỹ thuật quan trọng (đọc trước khi mở rộng thêm)

1. **`DoubleMLIRM` dùng random state toàn cục cho việc chia fold**, không chỉ dựa vào `random_state` truyền cho Random Forest learners. Phải gọi `np.random.seed(seed)` ngay trước mỗi lần `.fit()` để đảm bảo tái lập — đã xác nhận bằng thực nghiệm (xem docstring trong `extensions/binary_treatment_irm.py`).
2. **Residualized leverage** (dùng cho binary treatment) dùng OLS và Random Forest với cùng firm-grouped out-of-fold folds. R² OOF lần lượt là 12,98% và 13,65%; đây là chẩn đoán dự báo, không phải bằng chứng causal. Một IRM fit ghi nhận warning về treatment-nuisance variance và được lưu trong result CSV.
3. **Overlap/positivity**: đặc tả tercile/quartile của excess leverage có tỷ lệ vi phạm overlap cao (42–57%) — chỉ dùng làm kiểm tra hướng tác động, không dùng làm bằng chứng chính. Chỉ median và ngưỡng cố định 50% có overlap chấp nhận được (15–24%).
4. **`DoubleMLIRM` chưa có phiên bản panel-native** tương đương `wg_approx` trong thư viện `DoubleML` — phần binary treatment không loại bỏ được đặc điểm bất biến của từng doanh nghiệp như đặc tả chính. Đây là giới hạn đã biết, không phải lỗi.

## Môi trường

Python ≥ 3.10, xem `requirements.txt` và `requirements-lock.txt`. Môi trường rerun được khóa ở `doubleml==0.11.3`, `scikit-learn==1.8.0`, `pandas==2.3.3`, `numpy==2.2.6`.
