# Báo cáo VCI HOSE-HNX Panel DML v2

Ngày tạo: 2026-07-16 13:06

## 1. Mục tiêu và thay đổi so với phiên bản cũ

Phiên bản này giữ kết quả VCI cũ làm mốc đối chiếu nhưng thay đổi mô hình chính từ quan hệ cùng kỳ sang mô hình động: `leverage_(t-1) -> ROA_t`, dùng controls trễ, historical listing universe và `DoubleMLPLPR` dành cho panel. Sai số chuẩn được cluster theo doanh nghiệp tự động qua `DoubleMLPanelData(static_panel=True)`.

Mô hình cũ cùng kỳ: theta = -0.04085, SE i.i.d. = 0.00411, N = 18873, firms = 619.

Kết quả chính mới: **theta = -0.02571**, cluster SE = **0.00889**, p = **0.00382**, CI 95% = **[-0.04313, -0.00829]**. Đây là hệ số của biến tổng nợ phải trả/tổng tài sản trễ một quý trong đặc tả within-group panel DML. Tăng leverage 10 điểm phần trăm tương ứng với ROA thấp hơn khoảng **-0.257 điểm phần trăm**, giữ các điều kiện của mô hình không đổi.

## 2. Historical listing universe

- Security master VCI: **924** mã cổ phiếu hiện tại hoặc đã hủy niêm yết.
- Có cửa sổ HOSE/HNX kiểm chứng được: **750** mã, **785** cửa sổ.
- Cửa sổ kết thúc bởi sự kiện chuyển/hủy niêm yết: **90**.
- Mã `DELISTED` chưa xác định được cửa sổ HOSE/HNX từ event feed: **165**; các mã này được lưu trong security master nhưng không tự động đưa vào mẫu chính.
- Nguồn cửa sổ: VCI `details`, `MOVE`, `NLIS`, `SUSP` và snapshot listing. Một mã chuyển HNX sang HOSE có nhiều cửa sổ; mỗi quý chỉ được gắn với sàn mà mã đang giao dịch tại cuối quý.
- Quý trước ngày niêm yết và sau ngày giao dịch cuối cùng trên HOSE/HNX bị loại. Cách này giảm survivorship bias và loại pre-IPO observations.

## 3. Thu thập và kiểm định dữ liệu

Mỗi mã được tải bốn endpoint: company details, listing events, TTM financial ratios và balance sheet. Cache JSON có thể chạy tiếp; manifest lưu HTTP status, thời điểm tải và SHA-256. Aggregate source artifacts được lưu tại `data/raw/vci_v2_*.csv`.

Các dòng BCTC phải thỏa: tài sản dương; nợ, vay ngắn hạn và vay dài hạn không âm; sai lệch `Assets - Liabilities - Equity` không quá 5% tài sản. Có **19** dòng không đạt và bị loại trước winsorization.

Coverage dùng số doanh nghiệp đủ biến chia cho số doanh nghiệp phi tài chính thực sự đủ điều kiện niêm yết trong từng quý. Quý bị loại dưới ngưỡng 50%: **2018-Q1 (0.0%), 2021-Q2 (14.3%), 2021-Q3 (14.1%)**. `2018-Q1` là burn-in bắt buộc để tạo biến trễ; `2021-Q2` là thiếu dữ liệu nguồn; `2021-Q3` bị lan truyền thiếu do treatment và controls lấy trễ từ quý trước. Các quý này bị loại theo quy tắc định trước cho toàn mẫu, không chọn theo dấu hay p-value của kết quả.

## 4. Định nghĩa biến

- Kết quả chính: `roa_t` do VCI công bố theo TTM.
- Treatment chính: `liabilities_to_assets_(t-1) = total liabilities / total assets` trễ một quý.
- Treatment thay thế: `(short-term borrowings + long-term borrowings) / total assets` trễ một quý.
- Operating ROA: `VCI TTM EBIT / average(total assets_t, total assets_(t-4))`.
- ROA năm tiếp theo: `ROA_(t+4)`, với leverage và controls tại t.
- Controls: current ratio, quick ratio, asset turnover, gross margin và log market cap, đều trễ một quý trong mô hình chính.
- Primary winsorization: 1%-99%; dòng sai kế toán bị loại trước, không dùng winsor để che lỗi dữ liệu.

## 5. Phương pháp ước lượng

Mô hình chính dùng `DoubleMLPLPR` với `approach='wg_approx'`, tức biến đổi within-group xấp xỉ để xử lý dị biệt bất biến theo doanh nghiệp. Lựa chọn này tránh coi hai quý nằm hai phía của khoảng trống 2021-Q2/Q3 là hai thời điểm liền nhau. Random Forest học hai nuisance functions, 5 folds theo cụm doanh nghiệp và 2 lần repeated cross-fitting. `DoubleMLPanelData(static_panel=True)` đặt `ticker` vừa là đơn vị panel, vừa là cluster cho suy luận; toàn bộ quan sát của một doanh nghiệp nằm cùng phía train/test trong từng fold.

Hệ số vì vậy phản ánh quan hệ **within-firm đã được centered** giữa leverage trễ và ROA, sau khi partial-out controls trễ và quarter effects. DML không tự loại bỏ confounding không quan sát thay đổi theo thời gian; báo cáo không diễn giải theta như nhân quả vô điều kiện.

## 6. Kết quả chính và biến thay thế

| Đặc tả | Theta | Cluster SE | p | CI thấp | CI cao | N | DN |
|---|---|---|---|---|---|---|---|
| primary_lagged_liabilities_roa | -0.02571 | 0.00889 | 0.00382 | -0.04313 | -0.00829 | 16808 | 622 |
| interest_bearing_debt_lagged_roa | -0.06128 | 0.00768 | 0.00000 | -0.07634 | -0.04622 | 16808 | 622 |
| liabilities_lagged_operating_roa | 0.01306 | 0.00946 | 0.16711 | -0.00547 | 0.03160 | 13200 | 603 |
| interest_bearing_debt_lagged_operating_roa | -0.00809 | 0.00778 | 0.29843 | -0.02335 | 0.00716 | 13200 | 603 |
| liabilities_current_roa_next_year | -0.01476 | 0.01020 | 0.14787 | -0.03475 | 0.00523 | 12189 | 601 |
| legacy_contemporaneous_dml_clustered | -0.03911 | 0.00875 | 0.00001 | -0.05626 | -0.02196 | 17100 | 627 |

Mô hình `legacy_contemporaneous_dml_clustered` giữ logic phiên bản cũ nhưng sửa cluster SE, giúp tách ảnh hưởng của việc sửa inference khỏi ảnh hưởng của lag và panel-specific DML.

Benchmark cùng kỳ sau khi sửa cluster cho theta = **-0.03911**, SE = **0.00875**. Treatment gần cấu trúc vốn hơn là interest-bearing debt cho theta = **-0.06128**; tăng 10 điểm phần trăm nợ vay/tài sản tương ứng ROA thấp hơn khoảng **-0.613 điểm phần trăm**. Tuy nhiên, hai outcome operating ROA có p lần lượt là 0.1671 và 0.2984, còn ROA năm tiếp theo có p = 0.1479; các biến outcome thay thế này chưa xác nhận một hiệu ứng vận hành hoặc dài hạn rõ ràng.

## 7. Robustness và placebo

| Kiểm định | Theta | Cluster SE | p | N | DN |
|---|---|---|---|---|---|
| placebo_future_leverage_on_current_roa | -0.04013 | 0.00746 | 0.00000 | 15536 | 614 |
| exchange_HOSE | -0.03200 | 0.01228 | 0.00915 | 8666 | 321 |
| exchange_HNX | -0.01484 | 0.01191 | 0.21281 | 7666 | 284 |
| exclude_covid_2020_2021 | -0.02628 | 0.00944 | 0.00539 | 13324 | 614 |
| continuously_listed | -0.02646 | 0.00930 | 0.00444 | 14515 | 511 |
| minimum_16_quarters | -0.02622 | 0.00890 | 0.00322 | 16535 | 602 |
| minimum_20_quarters | -0.02685 | 0.00922 | 0.00358 | 15932 | 567 |
| winsor_none | -0.02712 | 0.01171 | 0.02058 | 16808 | 622 |
| winsor_0_5_99_5 | -0.02798 | 0.00944 | 0.00305 | 16808 | 622 |
| winsor_2_5_97_5 | -0.02459 | 0.00814 | 0.00252 | 16808 | 622 |
| winsor_5_95 | -0.02280 | 0.00761 | 0.00274 | 16808 | 622 |
| panel_first_difference_exact_2022_2025 | -0.00464 | 0.00790 | 0.55691 | 9630 | 618 |

Placebo dùng leverage tương lai để giải thích ROA hiện tại: theta = **-0.04013**, p = **0.00000**. Placebo không vượt qua kiểm định: độ lớn còn âm mạnh hơn hệ số chính và có ý nghĩa thống kê rất cao. Kết quả này phù hợp với reverse causality, anticipation hoặc động lực chuỗi thời gian chưa được kiểm soát hết. Vì vậy, bằng chứng hiện tại chỉ nên gọi là **mối liên hệ có điều kiện**, chưa đủ để khẳng định tác động nhân quả.

Robustness theo ngưỡng winsor, loại COVID, continuously listed và tối thiểu 16/20 quý đều giữ dấu âm. Ngược lại, first-difference exact chỉ trên 2022-2025 cho theta = **-0.00464**, p = **0.55691**, cho thấy kết quả không bền với mọi phép biến đổi và cửa sổ thời gian.

Kiểm định khác biệt hai sàn: `theta_HOSE - theta_HNX = -0.01716`, z = -1.003, p = 0.31582. Riêng phép so sánh này loại các doanh nghiệp từng chuyển sàn trong giai đoạn nghiên cứu, nhờ đó hai tập firm clusters HOSE/HNX rời nhau; các doanh nghiệp chuyển sàn vẫn được giữ trong mô hình chính.

## 8. Kết quả theo ngành

| Ngành | Theta | Cluster SE | p | DN |
|---|---|---|---|---|
| Construction & Materials | -0.05173 | 0.02239 | 0.02086 | 124 |
| Industrial Goods & Services | -0.00915 | 0.01729 | 0.59642 | 97 |
| Real Estate | 0.00899 | 0.01723 | 0.60185 | 74 |
| Food & Beverage | -0.04581 | 0.02117 | 0.03043 | 50 |
| Basic Resources | -0.07436 | 0.03885 | 0.05558 | 48 |
| Utilities | -0.07837 | 0.01972 | 0.00007 | 51 |
| Chemicals | 0.01127 | 0.02655 | 0.67126 | 38 |

Phân tích ngành là heterogeneity analysis. Không kết luận hai ngành khác nhau chỉ vì một p-value nhỏ và một p-value lớn; cần kiểm định chênh lệch trực tiếp nếu dùng làm kết luận trọng tâm.

## 9. Nuisance OOF R2

| Nuisance | R2 TB | R2 min | R2 max |
|---|---|---|---|
| ml_l | 0.28562 | 0.28317 | 0.28807 |
| ml_m | 0.33343 | 0.33293 | 0.33394 |

Bảng trên chỉ tóm tắt mô hình chính. OOF R2 trung bình khoảng 0.286 cho outcome nuisance và 0.333 cho treatment nuisance. OOF R2 đo khả năng dự báo ngoài fold; mức dương cho thấy learner có tín hiệu dự báo, nhưng không tự chứng minh điều kiện nhận dạng nhân quả.

## 10. Sensitivity analysis

Vì `DoubleMLPLPR` hiện chưa triển khai sensitivity API trực tiếp, companion `DoubleMLPLR` được fit trên chính panel đã biến đổi within-group bởi PLPR, giữ cluster theo ticker. `cf_y` và `cf_d` lần lượt giả định tỷ lệ residual variation của outcome và treatment mà confounder ẩn giải thích; rho=1 là hướng bất lợi nhất.

| cf_y | cf_d | Theta thấp | Theta cao | CI thấp | CI cao |
|---|---|---|---|---|---|
| 0.01000 | 0.01000 | -0.03055 | -0.02087 | -0.04517 | -0.00625 |
| 0.03000 | 0.03000 | -0.04038 | -0.01105 | -0.05503 | 0.00360 |
| 0.05000 | 0.05000 | -0.05041 | -0.00101 | -0.06512 | 0.01369 |
| 0.10000 | 0.10000 | -0.07646 | 0.02504 | -0.09146 | 0.04003 |

Với confounder ẩn cùng giải thích 1% residual variation của outcome và treatment, CI bất lợi vẫn âm. Từ mức 3%, CI đã chứa 0. Đây là dấu hiệu kết luận thống kê khá nhạy với omitted confounding dù hệ số chính có p-value nhỏ.

## 11. Diễn giải khoa học và giới hạn

1. Dùng HOSE và HNX là phạm vi kinh tế rõ ràng hơn chọn tùy ý 50 doanh nghiệp; kết luận chỉ áp dụng cho doanh nghiệp phi tài chính niêm yết trên hai sàn.
2. Lag và next-year outcome cải thiện thứ tự thời gian nhưng không chứng minh hoàn toàn nhân quả. Leverage vẫn có thể phản ứng với kỳ vọng lợi nhuận tương lai.
3. ROA TTM và leverage trễ một quý còn chồng lấn cửa sổ kế toán; mô hình `ROA_(t+4)` là kiểm định quan trọng hơn về thời gian.
4. Total liabilities gồm cả công nợ hoạt động; interest-bearing debt là treatment gần khái niệm cấu trúc vốn hơn.
5. Operating ROA giúp phân biệt suy giảm vận hành với kênh chi phí lãi vay.
6. Mã delisted không có event HOSE/HNX xác định được được giữ trong audit master nhưng loại khỏi main sample, tránh gán nhầm UPCOM. Đây vẫn là giới hạn coverage lịch sử cần nêu.
7. Continuously-listed sample chỉ là robustness vì bản thân nó có thể tạo survivorship selection.
8. Kết quả theo nhiều ngành/winsor thresholds là kiểm định độ bền, không dùng để chọn đặc tả có p-value thuận lợi.
9. Placebo lead thất bại và sensitivity từ 3% đã chứa 0 là hai giới hạn nhận dạng trung tâm; cần nêu ngay trong kết luận và abstract, không chỉ để ở phụ lục.
10. Listing windows được dựng từ VCI details/event feed chứ chưa phải bộ lịch sử niêm yết chính thức hoàn chỉnh của HOSE/HNX. Security master và 165 mã delisted chưa xác minh phải được giữ như audit trail; nghiên cứu tiếp theo nên đối chiếu các mã này với quyết định niêm yết/hủy niêm yết chính thức.

## 12. Artifact tái lập

Môi trường cần `doubleml>=0.11.3`. Lệnh chạy toàn bộ từ dữ liệu nguồn đến báo cáo, với cấu hình chính, là:

```bash
python scripts/vci_panel_dml_v2.py --stage all --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026
```

Có thể chạy riêng các stage `download`, `panel`, `models`, `report`. Cache request nằm trong `data/raw/vci_v2_cache/` và không commit; các CSV aggregate cùng request manifest là artifact kiểm toán có thể lưu phiên bản.

- Pipeline: `scripts/vci_panel_dml_v2.py`
- Historical security master: `data/raw/vci_v2_historical_security_master.csv`
- Listing windows: `data/raw/vci_v2_listing_windows.csv`
- Master/analysis panels: `data/processed/master_panel_vci_historical_hose_hnx.csv`, `data/processed/analysis_panel_vci_dynamic.csv`
- Main results: `results/vci_panel_dml_v2/main_models.csv`
- Robustness: `results/vci_panel_dml_v2/robustness_checks.csv`
- OOF diagnostics: `results/vci_panel_dml_v2/nuisance_oof_metrics.csv`
- Sensitivity: `results/vci_panel_dml_v2/sensitivity_analysis.csv`
- Exchange test: `results/vci_panel_dml_v2/exchange_coefficient_test.csv`
