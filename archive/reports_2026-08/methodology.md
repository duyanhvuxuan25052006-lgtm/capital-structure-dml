# Phương pháp nghiên cứu: Đòn bẩy tài chính và hiệu quả doanh nghiệp HOSE-HNX

## 1. Phạm vi và câu hỏi nghiên cứu

Nghiên cứu xem xét các doanh nghiệp phi tài chính có cửa sổ niêm yết được xác minh trên HOSE hoặc HNX trong giai đoạn 2018-Q1 đến 2025-Q4. Đơn vị quan sát là một doanh nghiệp trong một quý. Dữ liệu năm 2017 chỉ được tải làm lịch sử đệm để tạo biến trễ và tính các đại lượng cần bốn quý trước đó.

### Câu hỏi trung tâm

> Sau khi kiểm soát đặc điểm tài chính quan sát được, hiệu ứng thời gian và đặc điểm bất biến của doanh nghiệp, đòn bẩy tài chính tại quý trước có liên hệ như thế nào với ROA TTM tại quý hiện tại?

### Câu hỏi bổ sung

1. Kết quả có thay đổi khi thay tổng nợ phải trả bằng nợ vay có lãi hay không?
2. Mối liên hệ có khác nhau giữa HOSE và HNX hoặc giữa các ngành hay không?
3. Kết quả có bền khi thay outcome, cửa sổ mẫu, điều kiện niêm yết và ngưỡng xử lý ngoại lệ hay không?
4. Placebo lead, first difference và sensitivity analysis có cho thấy rủi ro nhân quả ngược hoặc nhiễu ẩn hay không?

Nghiên cứu không mặc định hệ số DML là tác động nhân quả tuyệt đối. Cách diễn giải chính xác là **mối liên hệ có điều kiện** trong phạm vi mẫu và giả định nhận dạng của mô hình.

## 2. Nguồn dữ liệu

Pipeline sử dụng dữ liệu VCI (Vietcap IQ) và lưu lại dữ liệu tổng hợp cùng dấu vết request để có thể kiểm tra nguồn gốc.

| Nhóm dữ liệu | Nội dung sử dụng | Vai trò trong nghiên cứu |
|---|---|---|
| Snapshot chứng khoán | Mã, tên doanh nghiệp, sàn hiện tại và phân ngành | Điểm khởi đầu để thu thập danh sách mã |
| Company details | Hồ sơ doanh nghiệp, sàn, ngày niêm yết và cờ ngân hàng | Phân loại doanh nghiệp và hỗ trợ dựng security master |
| Listing events | Sự kiện `MOVE`, `NLIS`, `SUSP` | Dựng cửa sổ niêm yết lịch sử, gồm chuyển sàn và hủy niêm yết |
| Financial ratios | ROA, EBIT, thanh khoản, hiệu suất, biên lợi nhuận và vốn hóa | Outcome và controls; pipeline chỉ nhận bản ghi `RATIO_TTM` |
| Balance sheet theo quý | Tài sản, nợ phải trả, vốn chủ sở hữu, vay ngắn hạn và vay dài hạn | Tự tính hai biến đòn bẩy và kiểm tra phương trình kế toán |
| Request cache và manifest | HTTP status, thời điểm tải và SHA-256 của response | Cho phép tiếp tục tải, phát hiện thay đổi và kiểm toán dữ liệu |

### Phân biệt biến tại từng quý và biến TTM

Một biến có một giá trị ở mỗi quý không có nghĩa biến đó chỉ sử dụng hoạt động riêng của quý đó.

| Kiểu đo lường | Biến trong pipeline | Ý nghĩa thời gian |
|---|---|---|
| TTM | `roa`, `ebit`, `asset_turnover`, `gross_margin` | Tổng hợp hoặc tỷ lệ dựa trên bốn quý gần nhất, kết thúc tại quý đang xét |
| Số dư cuối quý | Tổng tài sản, tổng nợ, vay ngắn hạn, vay dài hạn, `current_ratio`, `quick_ratio` | Phản ánh trạng thái tại cuối quý |
| Giá trị thị trường theo kỳ | `market_cap` | Vốn hóa gắn với kỳ dữ liệu, sau đó lấy log |

ROA chính trong nghiên cứu là ROA TTM do VCI công bố, không phải ROA được tính từ lợi nhuận riêng của một quý.

## 3. Sơ đồ pipeline

```mermaid
flowchart TB
    RQ["Câu hỏi nghiên cứu<br/>Leverage t-1 và ROA TTM t"]

    subgraph S1["1. Thu thập và lưu dấu vết"]
        A1["VCI snapshot chứng khoán"]
        A2["Company details"]
        A3["Listing events<br/>MOVE, NLIS, SUSP"]
        A4["Financial ratios<br/>RATIO_TTM"]
        A5["Balance sheet theo quý"]
        A6["Cache JSON và request manifest<br/>status, timestamp, SHA-256"]
        A1 --> A6
        A2 --> A6
        A3 --> A6
        A4 --> A6
        A5 --> A6
    end

    subgraph S2["2. Dựng universe lịch sử"]
        B1["Historical security master"]
        B2["Cửa sổ niêm yết theo mã và sàn"]
        B3["Chỉ giữ HOSE-HNX<br/>và doanh nghiệp phi tài chính"]
        B4["Loại quý trước niêm yết<br/>hoặc sau ngừng giao dịch"]
        B1 --> B2 --> B3 --> B4
    end

    subgraph S3["3. Dựng panel và kiểm tra chất lượng"]
        C1["Ghép ratios, balance sheet,<br/>listing windows và profile"]
        C2["Kiểm tra tài sản, nợ, khoản vay<br/>và phương trình kế toán"]
        C3["Tạo leverage, controls,<br/>lag t-1 và outcome t+4"]
        C4{"Coverage biến chính<br/>đạt ít nhất 50%?"}
        CX["Loại toàn bộ quý<br/>và ghi rõ nguyên nhân"]
        C5["Loại missing, inf và doanh nghiệp<br/>có dưới 12 quý"]
        C6["Winsorize 1%-99%<br/>trong mẫu mô hình"]
        C1 --> C2 --> C3 --> C4
        C4 -- "Không" --> CX
        C4 -- "Có" --> C5 --> C6
    end

    subgraph S4["4. Ước lượng Panel DML"]
        D1["Quarter fixed effects"]
        D2["DoubleMLPanelData<br/>id = ticker"]
        D3["DoubleMLPLPR<br/>within-group wg_approx"]
        D4["Random Forest nuisance models<br/>5 firm-group folds, 2 lần lặp"]
        D5["Hệ số theta, firm-clustered SE,<br/>p-value và CI 95%"]
        D1 --> D2 --> D3 --> D4 --> D5
    end

    subgraph S5["5. Kiểm định và báo cáo"]
        E1["Treatment và outcome thay thế"]
        E2["HOSE-HNX, ngành, COVID,<br/>listing và winsor robustness"]
        E3["Placebo lead, first difference,<br/>OOF R2 và sensitivity"]
        E4["CSV kết quả và báo cáo Markdown"]
        E1 --> E4
        E2 --> E4
        E3 --> E4
    end

    RQ --> A1
    A6 --> B1
    A6 --> C1
    B4 --> C1
    C6 --> D1
    D5 --> E1
    D5 --> E2
    D5 --> E3
```

## 4. Dựng universe và mẫu nghiên cứu

### 4.1. Historical listing universe

Pipeline không chỉ dùng danh sách doanh nghiệp đang niêm yết tại ngày tải. Company details, listing events và snapshot hiện tại được kết hợp để dựng từng cửa sổ giao dịch trên HOSE hoặc HNX. Một mã chuyển sàn có thể có nhiều cửa sổ; mỗi quý chỉ được gắn với sàn đang giao dịch tại cuối quý đó.

Các nguyên tắc chính gồm:

- Loại quan sát trước ngày bắt đầu niêm yết và sau ngày kết thúc giao dịch.
- Giữ doanh nghiệp chuyển sàn hoặc hủy niêm yết nếu cửa sổ lịch sử được xác minh.
- Loại ngân hàng, bảo hiểm, chứng khoán, dịch vụ tài chính và quỹ theo hồ sơ/phân ngành.
- Không tự động đưa mã `DELISTED` vào mẫu nếu không xác định được cửa sổ HOSE-HNX từ dữ liệu sự kiện.

Security master hiện có 924 mã, trong đó 750 mã có cửa sổ HOSE-HNX được xác minh, tạo thành 785 cửa sổ niêm yết. Có 90 cửa sổ kết thúc do chuyển sàn hoặc hủy niêm yết.

### 4.2. Kiểm tra dữ liệu kế toán

Một dòng balance sheet chỉ hợp lệ khi đồng thời thỏa mãn:

\[
TotalAssets_{i,t}>0
\]

\[
TotalLiabilities_{i,t}\geq 0,\quad
ShortTermBorrowings_{i,t}\geq 0,\quad
LongTermBorrowings_{i,t}\geq 0
\]

và sai lệch phương trình kế toán không quá 5% tổng tài sản:

\[
\frac{|Assets-Liabilities-Equity|}{|Assets|}\leq 0.05
\]

Các dòng không hợp lệ bị đặt thiếu đối với biến đòn bẩy trước khi winsorization. Pipeline không dùng winsorization để che lỗi kế toán.

### 4.3. Coverage theo quý

Coverage của mô hình chính được tính bằng:

\[
Coverage_t=
\frac{\text{Số doanh nghiệp đủ outcome, treatment trễ và controls trễ tại }t}
{\text{Số doanh nghiệp phi tài chính đủ điều kiện niêm yết tại }t}
\]

Toàn bộ một quý bị loại nếu coverage dưới 50%. Quy tắc này được xác định trước, không phụ thuộc dấu hệ số hoặc p-value.

| Quý bị loại | Source coverage | Coverage mô hình | Nguyên nhân |
|---|---:|---:|---|
| 2018-Q1 | 94,9% | 0,0% | `lag_burn_in`: chưa có quý trước trong cửa sổ nghiên cứu |
| 2021-Q2 | 14,5% | 14,3% | `source_outage`: thiếu ratios từ nguồn |
| 2021-Q3 | 97,4% | 14,1% | `lag_cascade`: biến trễ phụ thuộc dữ liệu thiếu của 2021-Q2 |

### 4.4. Dòng chảy kích thước mẫu

| Cấp dữ liệu | Quan sát | Doanh nghiệp | Diễn giải |
|---|---:|---:|---|
| Master panel lịch sử | 18.618 | 677 | Sau khi ghép nguồn, lọc cửa sổ và phạm vi nghiên cứu |
| Analysis panel | 17.362 | 673 | Sau khi loại các quý coverage thấp |
| Mẫu mô hình chính | 16.808 | 622 | Đủ toàn bộ biến, tối thiểu 12 quý và dùng trong đặc tả chính |

## 5. Định nghĩa biến và đặc tả mô hình

### 5.1. Outcome

Outcome chính là `roa_t`, ROA TTM do VCI công bố tại quý \(t\). Outcome thay thế gồm:

- `operating_roa`: EBIT TTM chia cho trung bình tổng tài sản tại \(t\) và \(t-4\).
- `roa_f4`: ROA TTM tại \(t+4\), dùng để kiểm tra kết quả ở chân trời một năm sau.

### 5.2. Treatment

Treatment chính là tổng nợ phải trả trên tổng tài sản, trễ một quý:

\[
Leverage_{i,t-1}=
\frac{TotalLiabilities_{i,t-1}}{TotalAssets_{i,t-1}}
\]

Treatment thay thế chỉ giữ nợ vay có lãi:

\[
IBD_{i,t-1}=
\frac{ShortTermBorrowings_{i,t-1}+LongTermBorrowings_{i,t-1}}
{TotalAssets_{i,t-1}}
\]

### 5.3. Controls

Năm controls đều được trễ một quý trong mô hình chính:

1. `current_ratio_l1`.
2. `quick_ratio_l1`.
3. `asset_turnover_l1`.
4. `gross_margin_l1`.
5. `log_market_cap_l1`.

Biến giả quý được thêm để kiểm soát cú sốc thời gian chung. Việc tạo lag dùng khoảng cách quý chính xác; dữ liệu ở hai phía của một khoảng trống không bị coi là hai quý liên tiếp.

### 5.4. Phương trình nghiên cứu

Đặc tả chính là:

\[
ROA^{TTM}_{i,t}
=\theta Leverage_{i,t-1}
+g(X_{i,t-1},Quarter_t)
+\alpha_i+\varepsilon_{i,t}
\]

Trong đó:

- \(\theta\) là hệ số mục tiêu.
- \(g(\cdot)\) là quan hệ phi tuyến được học bởi Random Forest.
- \(\alpha_i\) đại diện cho dị biệt bất biến theo doanh nghiệp.
- \(Quarter_t\) kiểm soát các cú sốc chung theo quý.

Hai nuisance functions của mô hình partially linear được biểu diễn khái quát như sau:

\[
Y=\theta D+g(X)+\varepsilon,\qquad D=m(X)+v
\]

DML dùng cross-fitting để học \(g(X)\) và \(m(X)\) ngoài fold, sau đó ước lượng \(\theta\) từ phần dư đã được orthogonalize.

## 6. Ước lượng Panel DML

Mô hình sử dụng:

- `DoubleMLPanelData(static_panel=True)` với `ticker` là đơn vị panel.
- `DoubleMLPLPR` với `approach='wg_approx'` để thực hiện biến đổi within-group xấp xỉ.
- Random Forest cho cả outcome nuisance model và treatment nuisance model.
- 120 cây, `max_depth=7`, `min_samples_leaf=6`, `max_features=0.8` trong đặc tả chính.
- 5 folds chia theo cụm doanh nghiệp và 2 lần repeated cross-fitting.
- Sai số chuẩn cluster theo doanh nghiệp và khoảng tin cậy 95%.
- Winsorization chính ở ngưỡng 1%-99% sau khi loại lỗi kế toán và missing.

Toàn bộ quan sát của cùng một doanh nghiệp được giữ cùng phía train hoặc test trong một fold. Cách chia này ngăn thông tin của một doanh nghiệp xuất hiện đồng thời trong tập huấn luyện và tập đánh giá nuisance model.

## 7. Robustness và diagnostics

| Nhóm kiểm định | Cách thực hiện | Mục đích |
|---|---|---|
| Treatment thay thế | Nợ vay có lãi trên tổng tài sản | Tách nợ tài trợ khỏi công nợ hoạt động |
| Outcome thay thế | Operating ROA và ROA TTM tại `t+4` | Kiểm tra hiệu quả vận hành và chân trời dài hơn |
| Placebo lead | Leverage tại `t+1` giải thích ROA tại `t` | Phát hiện nhân quả ngược hoặc động lực thời gian còn sót |
| Theo sàn | Ước lượng riêng HOSE và HNX; loại doanh nghiệp chuyển sàn khi kiểm định chênh lệch | Đánh giá dị biệt giữa hai thị trường |
| Theo ngành | Chỉ chạy ngành có ít nhất 35 doanh nghiệp | Khảo sát heterogeneity có đủ số cụm tối thiểu |
| COVID | Loại toàn bộ năm 2020 và 2021 | Kiểm tra ảnh hưởng của giai đoạn bất thường |
| Listing | Chỉ giữ doanh nghiệp niêm yết liên tục | Kiểm tra độ nhạy với thay đổi thành phần mẫu |
| Độ dài panel | Tối thiểu 16 hoặc 20 quý | Kiểm tra độ bền trên doanh nghiệp có lịch sử dài hơn |
| Ngoại lệ | Không winsor; 0,5%-99,5%; 2,5%-97,5%; 5%-95% | Kiểm tra độ nhạy với xử lý phân phối đuôi |
| First difference | `fd_exact` trên giai đoạn 2022-2025 | So sánh với phép biến đổi panel khác và tránh khoảng trống 2021 |
| OOF \(R^2\) | Đo dự báo ngoài fold của `ml_l` và `ml_m` | Đánh giá chất lượng nuisance learners |
| Sensitivity | Confounder ẩn giải thích 1%, 3%, 5% hoặc 10% residual variation | Đánh giá mức độ dễ đảo ngược kết luận do omitted confounding |

Placebo đạt yêu cầu khi leverage tương lai không còn giải thích ROA hiện tại sau khi kiểm soát. Nếu placebo vẫn có ý nghĩa, kết quả chính không được diễn giải như bằng chứng nhân quả hoàn chỉnh.

## 8. Đầu ra và khả năng tái lập

Pipeline gồm bốn stage độc lập:

1. `download`: tải và lưu các nguồn VCI cùng manifest.
2. `panel`: dựng universe, ghép dữ liệu, tạo biến và tính coverage.
3. `models`: chạy mô hình chính, robustness và diagnostics.
4. `report`: tổng hợp kết quả thành báo cáo Markdown.

Lệnh tái lập toàn bộ pipeline HOSE-HNX:

```bash
python scripts/vci_panel_dml_v2.py --stage all --start 2018-Q1 --end 2025-Q4 --min-coverage 0.50 --min-quarters 12 --n-folds 5 --n-rep 2 --seed 2026
```

Các nhóm artifact chính gồm security master và listing windows, dữ liệu ratios và balance sheet tổng hợp, master/analysis panel, bảng kết quả mô hình, coverage, robustness, OOF metrics, sensitivity và kiểm định chênh lệch hai sàn.

## 9. Giới hạn diễn giải

1. ROA TTM tại \(t\) chứa kết quả của bốn quý gần nhất, nên còn chồng lấn thời gian với leverage tại \(t-1\). Lag một quý cải thiện thứ tự thời gian nhưng chưa tạo ra thiết kế hoàn toàn "nợ trước, hiệu quả sau".
2. DML xử lý linh hoạt quan hệ phi tuyến và regularization bias, nhưng không tự loại bỏ confounder không quan sát thay đổi theo thời gian.
3. Dữ liệu được gắn theo kỳ báo cáo. Pipeline lưu `public_date` nhưng chưa xây information set theo ngày công bố thực tế.
4. Listing windows được dựng từ VCI details, event feed và snapshot, chưa phải bộ lịch sử niêm yết chính thức hoàn chỉnh của HOSE/HNX.
5. Các mã hủy niêm yết không xác minh được cửa sổ giao dịch vẫn là một giới hạn coverage lịch sử.
6. Kết quả theo ngành và nhiều đặc tả robustness không được dùng để chọn p-value thuận lợi.

Vì các giới hạn trên, kết luận phù hợp là: nghiên cứu ước lượng mối liên hệ within-firm có điều kiện giữa đòn bẩy quý trước và ROA TTM hiện tại của doanh nghiệp phi tài chính trên HOSE-HNX; nghiên cứu chưa cung cấp bằng chứng đủ mạnh để khẳng định tác động nhân quả vô điều kiện.
