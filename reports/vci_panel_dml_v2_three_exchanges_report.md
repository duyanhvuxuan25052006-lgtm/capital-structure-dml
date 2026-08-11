# So sánh Panel DML v2: HOSE-HNX và HOSE-HNX-UPCOM

Ngày tạo: 2026-07-16 18:03

## 1. Thiết kế so sánh

Pipeline ba sàn dùng cùng cấu hình với bản HOSE-HNX v2: giai đoạn 2018-Q1 đến 2025-Q4, historical listing windows, loại doanh nghiệp tài chính, leverage và controls trễ một quý, `DoubleMLPLPR` với `approach='wg_approx'`, 5 group folds theo doanh nghiệp, 2 lần lặp, firm-clustered SE, winsor 1%-99% và tối thiểu 12 quý.

Để tránh so sánh hai universe không đồng nhất, báo cáo dùng thêm mẫu **HOSE-HNX hài hòa** được lọc từ chính historical master ba sàn. Mẫu này giữ các mã hiện ở UPCOM nhưng từng giao dịch trên HOSE/HNX, rồi chỉ loại các quan sát tại UPCOM.

Mô hình chính:

```text
ROA_it = theta * Leverage_i,t-1 + g(X_i,t-1, quarter_t) + alpha_i + epsilon_it
```

## 2. Kết quả chính

| Mẫu | Theta | Cluster SE | p | CI thấp | CI cao | N | Doanh nghiệp |
|---|---|---|---|---|---|---|---|
| HOSE-HNX v2 hiện tại | -0.02571 | 0.00889 | 0.0038 | -0.04313 | -0.00829 | 16808 | 622 |
| HOSE-HNX hài hòa | -0.02665 | 0.00899 | 0.0030 | -0.04428 | -0.00902 | 18139 | 691 |
| HOSE-HNX-UPCOM gộp | -0.02280 | 0.00817 | 0.0052 | -0.03881 | -0.00680 | 27240 | 1054 |
| UPCOM riêng, không chuyển sàn | -0.02579 | 0.02392 | 0.2809 | -0.07266 | 0.02108 | 7562 | 316 |

Mẫu ba sàn gộp cho theta = **-0.02280**, cluster SE = **0.00817**, p = **0.0052**. So với mẫu HOSE-HNX hài hòa, thêm UPCOM tăng **9,101** quan sát và **363** doanh nghiệp; độ lớn tuyệt đối của theta giảm **14.4%**, còn cluster SE giảm **9.2%**.

Theo quy đổi, tăng leverage 10 điểm phần trăm tương ứng với ROA thấp hơn khoảng **0.228 điểm phần trăm** trong mẫu ba sàn, so với **0.267 điểm phần trăm** trong mẫu HOSE-HNX hài hòa.

UPCOM riêng trên nhóm doanh nghiệp không chuyển sàn có theta = **-0.02579**, p = **0.2809**. Dấu vẫn âm nhưng khoảng tin cậy rộng, nên chưa thể kết luận riêng UPCOM có hệ số khác 0.

## 3. Chất lượng dữ liệu

- Security master ba sàn: **1745** mã; có cửa sổ xác minh: **1718** mã.
- Panel sau kiểm tra kế toán và loại quý coverage thấp: **28,755** dòng, **1,209** doanh nghiệp.
- Ba quý bị loại giống bản HOSE-HNX: **2018-Q1,2021-Q2,2021-Q3**.
- Coverage trung bình ở các quý được giữ: HOSE-HNX **96.1%**, ba sàn **65.1%**. Chênh lệch chủ yếu đến từ thiếu balance sheet ở UPCOM.
- OOF R2 mô hình chính: outcome nuisance tăng từ **0.286** lên **0.309**; treatment nuisance gần như không đổi, từ **0.333** xuống **0.333**.

## 4. Robustness và giới hạn nhận dạng

- Placebo future leverage của ba sàn: theta = **-0.04421**, p = **1.507e-10**; mạnh hơn hệ số chính và vẫn có ý nghĩa. Placebo vì vậy **không vượt qua kiểm định**.
- First-difference exact giai đoạn 2022-2025: theta = **-0.00497**, p = **0.4603**; không có ý nghĩa.
- Sensitivity companion bắt đầu có adverse CI chứa 0 tại mức confounding residual **3%**.
- Kiểm định chênh lệch cặp HOSE-HNX, HOSE-UPCOM và HNX-UPCOM đều có p lớn hơn 0,05. Chưa có bằng chứng thống kê rằng theta khác nhau giữa các thị trường.

Kết luận phù hợp là: dữ liệu ba sàn củng cố **mối liên hệ âm có điều kiện** giữa leverage trễ và ROA, đồng thời tăng độ bao phủ doanh nghiệp. Tuy nhiên placebo thất bại, sensitivity còn nhạy và outcome dài hạn không xác nhận kết quả, nên chưa đủ cơ sở gọi theta là tác động nhân quả.

## 5. Artifact

- `results\vci_panel_dml_v2_three_exchanges\scope_comparison.csv`
- `results\vci_panel_dml_v2_three_exchanges\model_comparison_hose_hnx_vs_three_exchanges.csv`
- `results\vci_panel_dml_v2_three_exchanges\figures\v2_scope_primary_comparison.png`
- `reports\so_sanh_3_san_va_hose_hnx.html`
