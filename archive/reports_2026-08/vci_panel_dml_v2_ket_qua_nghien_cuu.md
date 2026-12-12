# Kết quả nghiên cứu cấu trúc vốn và hiệu quả hoạt động

## 1. Mục tiêu nghiên cứu

Nghiên cứu đánh giá mối quan hệ giữa cấu trúc vốn và hiệu quả hoạt động của các doanh nghiệp phi tài chính niêm yết trên HOSE và HNX trong giai đoạn 2018-Q1 đến 2025-Q4.

So với phiên bản ban đầu chỉ sử dụng 50 doanh nghiệp lớn, phiên bản này mở rộng phạm vi mẫu, bổ sung doanh nghiệp đã hủy hoặc chuyển niêm yết và sử dụng cửa sổ niêm yết thực tế của từng mã. Mô hình chính được chuyển sang panel-specific Double Machine Learning (DML), sử dụng leverage và các biến kiểm soát trễ một quý.

## 2. Dữ liệu nghiên cứu

Nguồn dữ liệu chính là VCI, bao gồm:

- Thông tin doanh nghiệp và ngành.
- Lịch sử sự kiện niêm yết, chuyển sàn và hủy niêm yết.
- Các chỉ số tài chính theo quý dạng TTM.
- Các thành phần bảng cân đối kế toán.

Historical security master ban đầu có 924 mã. Trong đó, pipeline xác minh được cửa sổ niêm yết HOSE/HNX cho 750 mã và xây dựng 785 cửa sổ niêm yết. Mẫu panel sau khi ghép dữ liệu có 18.618 quan sát của 677 doanh nghiệp.

Mẫu dùng cho mô hình chính gồm:

| Chỉ tiêu | Kết quả |
|---|---:|
| Số quan sát | 16.808 |
| Số doanh nghiệp | 622 |
| Số quý được sử dụng | 29 |
| Sàn giao dịch | HOSE và HNX |
| Ngưỡng số quý tối thiểu | 12 quý |
| Winsorization chính | 1%-99% |

Các doanh nghiệp tài chính, ngân hàng, chứng khoán và bảo hiểm được loại do cấu trúc bảng cân đối và ý nghĩa leverage khác biệt đáng kể so với doanh nghiệp phi tài chính.

## 3. Kiểm tra chất lượng dữ liệu

Pipeline thực hiện các kiểm tra:

- Tổng tài sản phải lớn hơn 0.
- Tổng nợ, vay ngắn hạn và vay dài hạn không được âm.
- Sai lệch của phương trình `Assets = Liabilities + Equity` không vượt quá 5% tổng tài sản.
- Dữ liệu trước IPO và sau ngày giao dịch cuối cùng trên HOSE/HNX bị loại.
- Biến trễ chỉ được tạo giữa hai quý thực sự liên tiếp, không nối qua quý bị thiếu.

Có 19 dòng dữ liệu không đạt điều kiện kế toán và bị loại trước winsorization.

Ba quý không được đưa vào mô hình chính:

| Quý | Coverage | Nguyên nhân |
|---|---:|---|
| 2018-Q1 | 0,0% | Burn-in để tạo biến trễ |
| 2021-Q2 | 14,3% | Thiếu dữ liệu từ nguồn VCI |
| 2021-Q3 | 14,1% | Thiếu lan truyền do các biến lấy trễ từ 2021-Q2 |

Việc loại quý áp dụng theo ngưỡng coverage 50% cho toàn bộ mẫu, không dựa trên dấu hoặc mức ý nghĩa của hệ số.

## 4. Thiết kế mô hình

Mô hình chính có dạng:

```text
ROA(i,t) = theta * Leverage(i,t-1) + g(Controls(i,t-1))
           + Firm effects + Quarter effects + Error(i,t)
```

Trong đó:

- Outcome chính: ROA TTM tại quý `t`.
- Treatment chính: tổng nợ phải trả trên tổng tài sản tại quý `t-1`.
- Treatment thay thế: nợ vay chịu lãi trên tổng tài sản tại quý `t-1`.
- Controls trễ: current ratio, quick ratio, asset turnover, gross margin và log market capitalization.
- Firm effects xử lý đặc điểm bất biến theo thời gian của doanh nghiệp.
- Quarter effects kiểm soát cú sốc chung theo từng quý.

Mô hình sử dụng `DoubleMLPLPR` với phương pháp `wg_approx`, Random Forest cho các nuisance functions, 5 group folds và 2 lần repeated cross-fitting. Toàn bộ quan sát của một doanh nghiệp chỉ thuộc train hoặc test trong mỗi fold.

Sai số chuẩn được cluster theo doanh nghiệp nhằm xử lý tương quan giữa các quan sát theo quý của cùng một công ty.

## 5. Kết quả chính

| Đặc tả | Theta | Cluster SE | p-value | Khoảng tin cậy 95% | DN |
|---|---:|---:|---:|---:|---:|
| Tổng nợ trễ → ROA | -0,02571 | 0,00889 | 0,00382 | [-0,04313; -0,00829] | 622 |
| Nợ vay chịu lãi trễ → ROA | -0,06128 | 0,00768 | <0,001 | [-0,07634; -0,04622] | 622 |
| Tổng nợ trễ → Operating ROA | 0,01306 | 0,00946 | 0,16711 | [-0,00547; 0,03160] | 603 |
| Nợ vay chịu lãi trễ → Operating ROA | -0,00809 | 0,00778 | 0,29843 | [-0,02335; 0,00716] | 603 |
| Tổng nợ hiện tại → ROA năm tiếp theo | -0,01476 | 0,01020 | 0,14787 | [-0,03475; 0,00523] | 601 |
| Mô hình cùng kỳ cũ, đã sửa cluster SE | -0,03911 | 0,00875 | <0,001 | [-0,05626; -0,02196] | 627 |

### Diễn giải

Hệ số chính `-0,02571` cho thấy khi tỷ lệ tổng nợ trên tổng tài sản tăng 10 điểm phần trăm, ROA kỳ sau thấp hơn khoảng 0,257 điểm phần trăm, sau khi đã kiểm soát các biến tài chính, quarter effects và đặc điểm bất biến của doanh nghiệp.

Hệ số của nợ vay chịu lãi có độ lớn lớn hơn. Khi tỷ lệ nợ vay chịu lãi trên tổng tài sản tăng 10 điểm phần trăm, ROA tương ứng thấp hơn khoảng 0,613 điểm phần trăm.

Tuy nhiên, operating ROA và ROA năm tiếp theo không có ý nghĩa thống kê. Vì vậy, bằng chứng về sự suy giảm hiệu quả vận hành hoặc tác động kéo dài sang năm tiếp theo chưa rõ ràng.

## 6. Kiểm định độ bền

| Kiểm định | Theta | Cluster SE | p-value |
|---|---:|---:|---:|
| Loại giai đoạn COVID 2020-2021 | -0,02628 | 0,00944 | 0,00539 |
| Chỉ doanh nghiệp niêm yết liên tục | -0,02646 | 0,00930 | 0,00444 |
| Tối thiểu 16 quý | -0,02622 | 0,00890 | 0,00322 |
| Tối thiểu 20 quý | -0,02685 | 0,00922 | 0,00358 |
| Không winsorization | -0,02712 | 0,01171 | 0,02058 |
| Winsorization 0,5%-99,5% | -0,02798 | 0,00944 | 0,00305 |
| Winsorization 2,5%-97,5% | -0,02459 | 0,00814 | 0,00252 |
| Winsorization 5%-95% | -0,02280 | 0,00761 | 0,00274 |
| First-difference exact, 2022-2025 | -0,00464 | 0,00790 | 0,55691 |

Dấu âm được duy trì khi thay đổi ngưỡng winsorization, loại giai đoạn COVID và tăng yêu cầu số quý tối thiểu. Tuy nhiên, kết quả không có ý nghĩa trong đặc tả first-difference exact chỉ sử dụng giai đoạn 2022-2025. Điều này cho thấy kết quả chưa bền với mọi phương pháp biến đổi panel và mọi cửa sổ thời gian.

## 7. Kết quả theo sàn

Để kiểm định khác biệt HOSE và HNX, các doanh nghiệp từng chuyển sàn được loại riêng khỏi phép so sánh nhằm bảo đảm hai tập doanh nghiệp không giao nhau.

| Sàn | Theta | Cluster SE | p-value | DN |
|---|---:|---:|---:|---:|
| HOSE | -0,03200 | 0,01228 | 0,00915 | 321 |
| HNX | -0,01484 | 0,01191 | 0,21281 | 284 |

Chênh lệch `theta_HOSE - theta_HNX` bằng `-0,01716`, với p-value `0,31582`. Do đó, chưa có bằng chứng thống kê cho thấy hệ số của HOSE khác hệ số của HNX.

## 8. Kết quả theo ngành

| Ngành | Theta | Cluster SE | p-value | DN |
|---|---:|---:|---:|---:|
| Construction & Materials | -0,05173 | 0,02239 | 0,02086 | 124 |
| Industrial Goods & Services | -0,00915 | 0,01729 | 0,59642 | 97 |
| Real Estate | 0,00899 | 0,01723 | 0,60185 | 74 |
| Food & Beverage | -0,04581 | 0,02117 | 0,03043 | 50 |
| Basic Resources | -0,07436 | 0,03885 | 0,05558 | 48 |
| Utilities | -0,07837 | 0,01972 | <0,001 | 51 |
| Chemicals | 0,01127 | 0,02655 | 0,67126 | 38 |

Kết quả có sự khác biệt về dấu và độ lớn giữa các ngành. Tuy nhiên, không thể kết luận hai ngành khác nhau chỉ vì một ngành có p-value nhỏ còn ngành khác có p-value lớn. Các kết quả ngành hiện chỉ nên được xem là phân tích heterogeneity bổ sung.

## 9. Chất lượng nuisance models

| Nuisance model | OOF R2 trung bình |
|---|---:|
| Outcome nuisance, `ml_l` | 0,286 |
| Treatment nuisance, `ml_m` | 0,333 |

Các OOF R2 đều dương, cho thấy Random Forest có khả năng dự báo ngoài fold tốt hơn mô hình chỉ sử dụng giá trị trung bình. Tuy nhiên, chất lượng dự báo nuisance không tự chứng minh điều kiện nhận dạng nhân quả.

## 10. Placebo và sensitivity analysis

### Placebo lead

Placebo sử dụng leverage tại quý tương lai để giải thích ROA hiện tại:

| Theta | Cluster SE | p-value |
|---:|---:|---:|
| -0,04013 | 0,00746 | <0,001 |

Placebo có ý nghĩa thống kê mạnh và độ lớn còn lớn hơn hệ số chính. Đây là cảnh báo quan trọng về:

- Reverse causality.
- Doanh nghiệp điều chỉnh leverage dựa trên kỳ vọng lợi nhuận.
- Động lực chuỗi thời gian chưa được mô hình kiểm soát đầy đủ.
- Các yếu tố không quan sát thay đổi theo thời gian.

### Sensitivity với confounder không quan sát

| Mức confounding giả định | Khoảng theta | Khoảng tin cậy bất lợi 95% |
|---|---:|---:|
| 1% | [-0,03055; -0,02087] | [-0,04517; -0,00625] |
| 3% | [-0,04038; -0,01105] | [-0,05503; 0,00360] |
| 5% | [-0,05041; -0,00101] | [-0,06512; 0,01369] |
| 10% | [-0,07646; 0,02504] | [-0,09146; 0,04003] |

Ở mức confounding 1%, khoảng tin cậy vẫn âm. Từ mức 3%, khoảng tin cậy đã chứa 0. Kết quả do đó tương đối nhạy với omitted confounding dù p-value của mô hình chính nhỏ.

## 11. Kết luận nghiên cứu

Kết quả thực nghiệm cho thấy leverage trễ có mối liên hệ âm với ROA của doanh nghiệp phi tài chính niêm yết trên HOSE và HNX. Dấu âm được duy trì qua nhiều ngưỡng winsorization, yêu cầu số quý tối thiểu và khi loại giai đoạn COVID.

Tuy nhiên, nghiên cứu chưa có đủ bằng chứng để khẳng định đây là tác động nhân quả vì:

1. Placebo leverage tương lai vẫn có ý nghĩa thống kê mạnh.
2. Operating ROA và ROA năm tiếp theo không có ý nghĩa.
3. First-difference exact giai đoạn 2022-2025 không xác nhận kết quả.
4. Sensitivity analysis cho thấy kết luận mất ý nghĩa từ mức confounding giả định 3%.

Kết luận phù hợp nhất ở thời điểm hiện tại là:

> Trong mẫu doanh nghiệp phi tài chính niêm yết trên HOSE và HNX, leverage cao hơn có mối liên hệ với ROA thấp hơn. Mối liên hệ này khá ổn định trong nhiều đặc tả, nhưng các kiểm định placebo và sensitivity cho thấy chưa đủ điều kiện để diễn giải theta như một tác động nhân quả chắc chắn.

## 12. Hạn chế và hướng cải thiện

- Historical listing universe được dựng từ VCI event feed, chưa phải dữ liệu lịch sử niêm yết chính thức hoàn chỉnh của hai sở giao dịch.
- Còn 165 mã delisted chưa xác minh được cửa sổ niêm yết HOSE/HNX.
- ROA TTM và leverage trễ một quý vẫn có phần chồng lấn về cửa sổ kế toán.
- Bộ controls chưa bao gồm đầy đủ tăng trưởng doanh thu, tài sản hữu hình, quy mô tài sản, tuổi doanh nghiệp và cơ hội tăng trưởng.
- Cần thử thêm các learner như Lasso, Elastic Net và Gradient Boosting để kiểm tra learner sensitivity.
- Để tiến gần hơn đến kết luận nhân quả, cần một nguồn biến thiên ngoại sinh như thay đổi chính sách, cú sốc tín dụng, instrumental variable hoặc thiết kế Difference-in-Differences phù hợp.

## 13. Artifact tái lập

- Pipeline: `scripts/vci_panel_dml_v2.py`
- Historical security master: `data/raw/vci_v2_historical_security_master.csv`
- Listing windows: `data/raw/vci_v2_listing_windows.csv`
- Panel phân tích: `data/processed/analysis_panel_vci_dynamic.csv`
- Kết quả chính: `results/vci_panel_dml_v2/main_models.csv`
- Robustness: `results/vci_panel_dml_v2/robustness_checks.csv`
- Nuisance OOF: `results/vci_panel_dml_v2/nuisance_oof_metrics.csv`
- Sensitivity: `results/vci_panel_dml_v2/sensitivity_analysis.csv`
- Kiểm định hai sàn: `results/vci_panel_dml_v2/exchange_coefficient_test.csv`

Lệnh tái lập toàn bộ pipeline:

```bash
python scripts/vci_panel_dml_v2.py --stage all --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026
```
