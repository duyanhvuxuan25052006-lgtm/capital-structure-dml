# ARCHIVED VIETNAMESE README — ORIGINAL DRAFT

This file preserves the original Vietnamese README for provenance. Some binary-extension figures in this archived text predate the grouped-OOF correction. Use `README.md`, `README_EN.md`, and `reports/completion_checklist_en.md` for the GitHub-ready package.

# Capital Structure & ROA — Panel Double Machine Learning

Nghiên cứu mối liên hệ có điều kiện giữa đòn bẩy tài chính và ROA của doanh nghiệp phi tài chính niêm yết trên HOSE/HNX, dùng Panel Double Machine Learning (DML). Đề tài NCKH, National Economics University.

## Kết quả chính

| Đặc tả | θ / ATE | p | N |
|---|---:|---:|---:|
| **Leverage liên tục → ROA** (đặc tả chính) | −0,02571 | 0,0038 | 16.808 |
| Excess leverage > median (binary, OLS first-stage, trimmed) | −0,01432 | <0,0001 | 14.224 |
| Excess leverage > median (binary, Random Forest first-stage, trimmed) | −0,01057 | 0,0007 | 14.076 |
| Leverage thô > 50% (binary, trimmed) | −0,01562 | <0,0001 | 12.843 |

Leverage cao hơn gắn liền với ROA thấp hơn — nhất quán qua 9 đặc tả độc lập (1 liên tục + 8 nhị phân). **Đây là mối liên hệ có điều kiện, chưa phải bằng chứng nhân quả chắc chắn** — placebo test dùng leverage tương lai vẫn có ý nghĩa, và sensitivity analysis mất độ bền từ mức confounding giả định 3%. Xem đầy đủ trong [`paper/ban_thao_v2_hoan_chinh.md`](paper/ban_thao_v2_hoan_chinh.md).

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
2. **Excess leverage** (dùng cho binary treatment) được tính bằng cả OLS lẫn Random Forest cho bước first-stage, để kiểm tra độ nhạy với giả định tuyến tính — Random Forest giải thích nhiều hơn đáng kể ngay cả khi đánh giá ngoài mẫu (OOF R²=24,8% so với OLS in-sample R²=16,3%), cho thấy quan hệ có thành phần phi tuyến.
3. **Overlap/positivity**: đặc tả tercile/quartile của excess leverage có tỷ lệ vi phạm overlap cao (42–57%) — chỉ dùng làm kiểm tra hướng tác động, không dùng làm bằng chứng chính. Chỉ median và ngưỡng cố định 50% có overlap chấp nhận được (15–24%).
4. **`DoubleMLIRM` chưa có phiên bản panel-native** tương đương `wg_approx` trong thư viện `DoubleML` — phần binary treatment không loại bỏ được đặc điểm bất biến của từng doanh nghiệp như đặc tả chính. Đây là giới hạn đã biết, không phải lỗi.

## Môi trường

Python ≥ 3.10, xem `requirements.txt`. Đã kiểm tra hoạt động với `doubleml==0.11.4`, `scikit-learn==1.8.0`, `pandas==3.0.2`.
