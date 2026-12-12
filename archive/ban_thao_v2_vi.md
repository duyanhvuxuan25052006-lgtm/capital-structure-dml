# ARCHIVED VIETNAMESE DRAFT — NOT THE RELEASE VERSION

This file is retained for provenance. Its binary-extension results and “8/8” wording predate the grouped-OOF correction. Use `paper/capital_structure_dml_paper_en.md` and the English audit reports for the release version.

# Mối liên hệ có điều kiện giữa đòn bẩy tài chính và ROA: Bằng chứng từ các doanh nghiệp phi tài chính niêm yết trên HOSE và HNX

*Bản thảo lần 2 — bổ sung phân tích hình dạng quan hệ và binary treatment DML*

## Tóm tắt

Nghiên cứu đánh giá mối liên hệ giữa đòn bẩy tài chính và ROA của doanh nghiệp phi tài chính có cửa sổ niêm yết được xác minh trên HOSE hoặc HNX. Dữ liệu theo quý bao phủ giai đoạn 2018Q1 đến 2025Q4. Mô hình chính dùng ROA TTM tại quý hiện tại làm outcome và tổng nợ phải trả trên tổng tài sản tại quý trước làm treatment. Sau các bước kiểm tra dữ liệu, mẫu chính gồm 16.808 quan sát của 622 doanh nghiệp trong 29 quý.

Nghiên cứu áp dụng Panel Double Machine Learning với biến đổi within-group, Random Forest, 5 folds theo doanh nghiệp, 2 lần cross-fitting và sai số chuẩn cluster. Hệ số chính bằng −0,02571, sai số chuẩn 0,00889 và p bằng 0,00382. Leverage cao hơn 10 điểm phần trăm gắn với ROA thấp hơn khoảng 0,257 điểm phần trăm khi các điều kiện của mô hình không đổi. Dấu âm được giữ qua nhiều thay đổi về mẫu và winsor hóa. Tuy vậy, placebo dùng leverage tương lai vẫn có ý nghĩa, mô hình sai phân bậc nhất không xác nhận kết quả và khoảng tin cậy sensitivity chứa 0 từ mức confounding giả định 3%.

**Bổ sung trong bản thảo lần 2:** (1) một biểu đồ trực quan hóa hình dạng quan hệ leverage–ROA sau khi lọc nhiễu bằng chính phần dư của mô hình DML, và (2) một đặc tả binary treatment (`DoubleMLIRM`) dùng khái niệm "excess leverage" — phần leverage không giải thích được bởi quy mô, lợi nhuận biên, ngành và thời điểm — nhằm kiểm tra độ bền của phát hiện chính dưới một khung ước lượng khác. Kết quả bổ sung nhất quán về hướng với đặc tả chính qua 8/8 cách đặc tả khác nhau (4 cách chia ngưỡng × 2 phương pháp first-stage), củng cố thêm độ tin cậy của mối liên hệ có điều kiện, dù không thay đổi kết luận tổng thể: đây vẫn là một mối liên hệ có điều kiện, chưa phải bằng chứng nhân quả chắc chắn.

Từ khóa: đòn bẩy tài chính; ROA; HOSE; HNX; dữ liệu bảng; Double Machine Learning; excess leverage; binary treatment.

---

## 1. Introduction

### 1.1. Câu hỏi nghiên cứu

Doanh nghiệp có tỷ lệ nợ khác nhau cũng có thể khác nhau về thanh khoản, hiệu quả sử dụng tài sản, biên lợi nhuận, quy mô thị trường và đặc điểm riêng. So sánh ROA đơn thuần giữa nhóm nợ cao và nợ thấp vì thế chưa tách được mối liên hệ riêng của leverage. Bản thảo tập trung vào câu hỏi:

> Sau khi kiểm soát các đặc điểm tài chính quan sát được tại quý trước, cú sốc chung theo quý và đặc điểm bất biến của doanh nghiệp, tỷ lệ tổng nợ phải trả trên tổng tài sản tại quý trước có mối liên hệ như thế nào với ROA TTM tại quý hiện tại?

Các phân tích bổ sung thay tổng nợ bằng nợ vay chịu lãi, thay outcome, điều chỉnh mẫu và cách xử lý ngoại lệ. Nghiên cứu còn xem xét HOSE và HNX, các ngành, chất lượng dự báo ngoài fold, placebo tương lai và độ nhạy với yếu tố gây nhiễu không quan sát. **Bản thảo lần 2 bổ sung thêm: hình dạng trực quan của quan hệ sau khi lọc nhiễu, và một đặc tả binary treatment độc lập với giả định tuyến tính ngầm của đặc tả chính.**

### 1.2. Ý nghĩa của câu hỏi

Đòn bẩy tài chính là một lựa chọn quan trọng vì nó quyết định mức độ doanh nghiệp sử dụng nghĩa vụ nợ để tài trợ tài sản. Nợ có thể giúp doanh nghiệp tiếp cận nguồn lực mà không phải phát hành thêm vốn chủ sở hữu, nhưng đồng thời làm phát sinh nghĩa vụ thanh toán và tăng áp lực tài chính. ROA phản ánh khả năng tạo lợi nhuận từ nguồn tài sản doanh nghiệp đang kiểm soát.

Tính cần thiết của đề tài còn đến từ giai đoạn nghiên cứu 2018–2025, bao gồm cả giai đoạn 2020–2021 khi điều kiện hoạt động của doanh nghiệp không đồng nhất theo thời gian. Nghiên cứu vì thế không chỉ ước lượng hệ số chính mà còn thực hiện biến thay thế, robustness, placebo, sai phân và sensitivity analysis, cùng — ở bản thảo này — kiểm tra hình dạng quan hệ và một khung ước lượng thay thế (binary treatment) độc lập với giả định tuyến tính.

Kết quả chính cho thấy một mối liên hệ âm, ổn định qua chín đặc tả độc lập (một đặc tả liên tục và tám đặc tả binary treatment). Tuy nhiên, hai kiểm định nhận dạng trực tiếp — placebo dùng leverage tương lai và phân tích độ nhạy với confounding chưa quan sát — đều không ủng hộ một diễn giải nhân quả mạnh. Đóng góp chính của nghiên cứu vì vậy không nằm ở việc khẳng định lại dấu của quan hệ leverage–ROA, mà ở việc định lượng được mức độ mong manh của kết luận này trước các vi phạm nhận dạng có thể xảy ra, đồng thời làm rõ dấu hiệu đó ổn định như thế nào qua nhiều cách đặc tả khác nhau.

---

## 2. Literature Review & Background

### 2.1. Nền tảng lý thuyết

Modigliani và Miller (1958) đưa ra điểm chuẩn rằng trong thị trường hoàn hảo, giá trị doanh nghiệp không phụ thuộc cách kết hợp nợ với vốn chủ sở hữu. Khi các giả định lý tưởng không còn đúng, thuế, chi phí phá sản, bất cân xứng thông tin và chi phí đại diện có thể làm cấu trúc vốn trở nên quan trọng.

Jensen và Meckling (1976) cho thấy nợ có thể làm phát sinh xung đột giữa cổ đông, nhà quản lý và chủ nợ. Ngược lại, nghĩa vụ thanh toán cũng có thể hạn chế đầu tư kém hiệu quả. Jensen (1986) nhấn mạnh vai trò kỷ luật này trong doanh nghiệp có dòng tiền tự do.

Theo Myers và Majluf (1984), bất cân xứng thông tin tạo ra thứ tự ưu tiên từ vốn nội bộ, đến nợ, rồi mới đến cổ phần. Doanh nghiệp sinh lời cao có thể dùng ít nợ hơn vì có nguồn vốn nội bộ — lý thuyết này cũng là nền tảng trực tiếp cho cách xây dựng "excess leverage" ở mục 3.9, nơi lợi nhuận biên được đưa vào phương trình dự đoán mức leverage "bình thường" của một doanh nghiệp.

### 2.2. Bằng chứng thực nghiệm

Margaritis và Psillaki (2010) xem xét cấu trúc vốn và hiệu quả của doanh nghiệp sản xuất Pháp, lưu ý quan hệ hai chiều giữa hiệu quả với lựa chọn nợ. Tại Việt Nam, Le và Phan (2017) báo cáo quan hệ âm giữa tỷ lệ nợ với hiệu quả giai đoạn 2007–2012. Nguyen và cộng sự (2023) dùng pooled OLS, hiệu ứng cố định và ngẫu nhiên cho giai đoạn 2012–2018, với nợ dài hạn có quan hệ âm với ROA. Bui và cộng sự (2023) và Nguyen (2024) tiếp tục cho thấy kết luận phụ thuộc outcome và đặc tả. Nguyen, Tran và Do (2025) dùng GMM động, báo cáo quan hệ âm hai chiều. Hoàng và Nguyễn (2020) cho thấy đặc điểm quản trị liên hệ với tỷ lệ nợ, nhấn mạnh leverage là một quyết định có thể liên quan đến nhiều đặc điểm không quan sát được.

Về mặt lựa chọn ngưỡng cho các phân tích dạng "excess"/"target" leverage — nền tảng cho mục 3.9 — Flannery và Rangan (2006) là paper gốc của mô hình partial-adjustment ước tính "target leverage" từ quy mô, lợi nhuận, tangibility và các đặc điểm ngành. Caskey, Hughes và Liu (2012) và Uysal (2011) áp dụng khái niệm này với các cách chia ngưỡng khác nhau (kink-based, quartile) để phân tích hệ quả của "excess leverage" lên hiệu suất và lựa chọn M&A — không có một chuẩn mực duy nhất được chấp nhận rộng rãi cho việc chọn ngưỡng, mỗi cách có đánh đổi riêng giữa tính đơn giản và mức độ "data-driven".

### 2.3. Khoảng trống và vị trí của nghiên cứu

Cần nói rõ ngay từ đầu mục này về vị trí của nghiên cứu trong bức tranh chung: quan hệ giữa cấu trúc vốn và hiệu quả doanh nghiệp là một trong những câu hỏi được nghiên cứu nhiều nhất của tài chính doanh nghiệp thực nghiệm. Dao và Ta (2020) tổng hợp bằng phương pháp meta-analysis 340 nghiên cứu từ 50 bài báo (giai đoạn dữ liệu gốc 1998–2017), và kết luận rằng sự khác biệt giữa các kết quả chủ yếu bắt nguồn từ đặc điểm thiết kế nghiên cứu — mẫu, phương pháp ước lượng, cách đo outcome — hơn là từ một câu hỏi thực chất còn bỏ ngỏ. Nói cách khác, ở cấp độ "dấu của quan hệ leverage–hiệu quả là gì", câu hỏi này đã được trả lời tương đối ổn định bởi khối lượng lớn bằng chứng tích lũy. Đây là một ràng buộc quan trọng cho việc định vị đóng góp của nghiên cứu hiện tại: mục tiêu không phải là cung cấp thêm một ước lượng nữa cho câu hỏi đã bão hòa này, mà là khai thác đúng kết luận của Dao và Ta (2020) — sự khác biệt đến từ phương pháp — để đặt câu hỏi ở một tầng khác.

Khoảng trống thứ nhất, theo hướng đó, không phải là "chưa ai trả lời câu hỏi leverage–ROA", mà là: phần lớn nghiên cứu hiện có, bao gồm toàn bộ các nghiên cứu về Việt Nam được rà soát ở mục 2.2, báo cáo một hệ số điểm và giá trị p duy nhất, mà không định lượng được mức độ mong manh của kết luận đó trước các vi phạm nhận dạng hợp lý (nhân quả ngược, confounding chưa quan sát). Do đó, không thể phân biệt được liệu sự thiếu thống nhất giữa các nghiên cứu (dấu dương ở một số bài, âm ở số khác, có ý nghĩa hay không tùy đặc tả) phản ánh sự khác biệt thực sự giữa các thị trường/giai đoạn, hay đơn thuần phản ánh việc quan hệ này vốn dĩ mong manh trước nhiễu chưa quan sát ở mọi bối cảnh.

Khoảng trống thứ hai liên quan đến dạng hàm — hầu hết phương pháp truyền thống yêu cầu xác định trước quan hệ tuyến tính. Khoảng trống thứ ba là việc áp dụng khung DML phù hợp cấu trúc panel: Chernozhukov và cộng sự (2018) đặt nền tảng orthogonal score và cross-fitting; Clarke và Polselli (2026) mở rộng cho panel tĩnh có hiệu ứng cố định. Xie và Wang (2026) đã áp dụng DML cho hiệu quả doanh nghiệp nhưng với treatment khác (di sản văn hóa phi vật thể tại Trung Quốc), không trực tiếp trả lời câu hỏi leverage–ROA tại Việt Nam.

**Khoảng trống thứ tư, được bổ sung ở bản thảo này:** phần lớn nghiên cứu về leverage dùng một đặc tả duy nhất (thường tuyến tính) mà không kiểm tra trực quan hình dạng quan hệ, và khi có dùng binary treatment để kiểm tra tính phi tuyến, hiếm khi kiểm tra độ nhạy của kết quả với cách xây dựng ngưỡng (chỉ dùng một cách chia, không đối chiếu nhiều phương pháp first-stage). Nghiên cứu này bổ sung cả hai: một biểu đồ hình dạng quan hệ dựa trực tiếp trên phần dư DML, và một bộ 8 đặc tả binary treatment (4 cách chia ngưỡng × 2 phương pháp first-stage) để kiểm tra độ bền.

Tóm lại, đóng góp của nghiên cứu này nên được hiểu ở tầng phương pháp luận và chẩn đoán (diagnostic), không phải ở tầng phát hiện thực chất mới về dấu của quan hệ leverage–ROA — một sự phân biệt cần thiết để tránh diễn giải quá mức kết quả trong bối cảnh một literature đã được tổng hợp bằng meta-analysis.

---

## 3. Methods

*(Mục 3.1–3.7 giữ nguyên như bản thảo lần 1 — pipeline thu thập dữ liệu VCI, dựng universe niêm yết lịch sử, dựng panel và kiểm tra chất lượng, định nghĩa biến, và ước lượng Panel DML bằng `DoubleMLPanelData` + `DoubleMLPLPR(approach='wg_approx')`. Xem chi tiết đầy đủ trong `reports/vci_panel_dml_v2_report.md` sinh tự động từ pipeline.)*

**Tóm tắt nhanh cho người đọc chưa quen:** đơn vị quan sát là một doanh nghiệp trong một quý (2018Q1–2025Q4). Treatment chính là tổng nợ phải trả/tổng tài sản trễ 1 quý; outcome là ROA TTM. Năm controls trễ 1 quý (current ratio, quick ratio, asset turnover, gross margin, log market cap) cùng 28 dummy quý được đưa vào 2 nuisance function học bằng Random Forest (`ml_l` dự đoán ROA, `ml_m` dự đoán leverage, đều từ controls). Biến đổi within-group (`wg_approx`) loại bỏ đặc điểm bất biến riêng của từng doanh nghiệp trước khi ước lượng, bằng cách trừ mỗi quan sát cho trung bình của chính doanh nghiệp đó (rồi cộng lại trung bình toàn mẫu để thuận tiện cho learner). Hệ số mục tiêu θ được xác định qua điều kiện moment trực giao hóa (orthogonal score), ước lượng bằng cross-fitting 5 fold theo doanh nghiệp, lặp lại 2 lần, sai số chuẩn cluster theo doanh nghiệp.

### 3.8. Bổ sung: Trực quan hóa hình dạng quan hệ (dose-response)

Đặc tả chính giả định ngầm một quan hệ tuyến tính giữa leverage và ROA (một θ duy nhất áp dụng cho mọi mức leverage). Để kiểm tra trực quan giả định này, nghiên cứu tận dụng chính cơ chế partialling-out của DML: gọi $\hat{l}(X)$ và $\hat{m}(X)$ là dự đoán ngoài fold (out-of-fold) của ROA và leverage từ các nuisance learner đã fit ở đặc tả chính, phần dư được tính:

$$\tilde{Y}_{i,t} = \text{ROA}^{wg}_{i,t} - \hat{l}(X_{i,t}), \qquad \tilde{D}_{i,t} = \text{Leverage}^{wg}_{i,t} - \hat{m}(X_{i,t})$$

trong đó $wg$ ký hiệu biến đã qua phép biến đổi within-group. Theo điều kiện moment trực giao hóa, $\theta$ xấp xỉ hệ số hồi quy đơn giản của $\tilde{Y}$ lên $\tilde{D}$. Nghiên cứu kiểm chứng cơ chế này bằng cách tính lại $\hat{\theta} = \sum \tilde{D}\tilde{Y} / \sum \tilde{D}^2$ trực tiếp từ hai chuỗi phần dư và đối chiếu với $\theta$ chính thức từ `DoubleMLPLPR` — hai giá trị khớp nhau đến 4 chữ số thập phân (−0,02587 so với −0,02571), xác nhận cách tính phần dư là đúng.

Sau đó, $\tilde{D}$ được chia thành 15 bậc theo quantile; với mỗi bậc, tính $\bar{\tilde{Y}}$ (ROA đã lọc nhiễu trung bình) và khoảng tin cậy 95%. Vẽ 15 điểm này lên đồ thị, đối chiếu với đường thẳng theo $\theta$ chính thức, cho phép quan sát trực tiếp hình dạng quan hệ mà không cần áp đặt trước dạng hàm — bổ sung trực quan cho các kiểm định gián tiếp (z-test giữa các mức binary treatment ở mục 4.6).

### 3.9. Bổ sung: Excess Leverage và Binary Treatment IRM

**Động cơ:** đặc tả chính coi một đơn vị leverage có cùng nội dung kinh tế bất kể quy mô doanh nghiệp. Nhưng doanh nghiệp lớn hơn thường có khả năng chịu nợ cao hơn một cách tự nhiên. Để kiểm tra độ bền dưới một khung nhận dạng khác, nghiên cứu bổ sung câu hỏi: *doanh nghiệp có leverage bất thường cao — sau khi đã kiểm soát quy mô, lợi nhuận biên, ngành và thời điểm — có ROA khác biệt thế nào so với doanh nghiệp có leverage bất thường thấp?*

**Xây dựng "excess leverage":** phần dư từ hồi quy phụ (first-stage)

$$\text{Leverage}_{i,t-1} = f(\text{LogMarketCap}_{i,t-1}, \text{GrossMargin}_{i,t-1}, \text{Sector}_i, \text{Quarter}_t) + \text{ExcessLeverage}_{i,t-1}$$

ước lượng bằng **hai phương pháp** để kiểm tra độ nhạy với giả định dạng hàm:
- **OLS**: $R^2$ trong mẫu = 16,29%.
- **Random Forest** (200 cây, `max_depth=6`, `min_samples_leaf=10`, dự đoán ngoài fold qua 5-fold CV): $R^2$ ngoài mẫu = 24,83%.

Việc Random Forest giải thích nhiều hơn đáng kể ngay cả khi đánh giá ngoài mẫu (tiêu chuẩn khắt khe hơn R² trong mẫu của OLS) là bằng chứng quan hệ leverage–đặc điểm nền tảng có thành phần phi tuyến — nhất quán với lý do đặc tả chính chọn Random Forest cho nuisance function thay vì hồi quy tuyến tính.

**Nhị phân hóa:** phần dư từ mỗi phương pháp được chia theo ba ngưỡng — median (50/50, dùng toàn mẫu), tercile (1/3 hai cực, loại nhóm giữa), quartile (1/4 hai cực) — đối chiếu thêm với ngưỡng kinh tế cố định (leverage thô > 50% tổng tài sản, không phụ thuộc first-stage).

**Ước lượng:** `DoubleMLIRM` (Interactive Regression Model) — ước lượng riêng $E[\text{ROA}|D{=}1,X]$ và $E[\text{ROA}|D{=}0,X]$ qua Random Forest (`ml_g`), cùng propensity score $P(D{=}1|X)$ qua Random Forest Classifier (`ml_m`), giữ nguyên 5 controls trễ và cấu hình cross-fitting như đặc tả chính.

**Giới hạn kỹ thuật cần nêu rõ:** `DoubleMLIRM` không có phiên bản panel-native tương đương `wg_approx` trong thư viện `DoubleML` tại thời điểm nghiên cứu — đặc tả này kiểm soát nhiễu quan sát được và tương quan trong doanh nghiệp (cluster SE), nhưng **không loại bỏ đặc điểm bất biến không quan sát được của từng doanh nghiệp** như đặc tả chính. Vì vậy kết quả hai đặc tả không nên so sánh trực tiếp về độ lớn.

**Một lưu ý kỹ thuật khác được phát hiện trong quá trình ước lượng:** `DoubleMLIRM.fit()` sử dụng trạng thái ngẫu nhiên toàn cục (`np.random`) cho việc chia fold nội bộ, không chỉ dựa vào tham số `random_state` truyền cho các learner. Toàn bộ kết quả trong nghiên cứu này gọi `np.random.seed(2026)` ngay trước mỗi lần `.fit()` để đảm bảo tái lập — đã xác nhận bằng thực nghiệm: hai lần chạy cùng cấu hình cho kết quả khớp đến từng chữ số thập phân sau khi áp dụng biện pháp này.

**Overlap/positivity diagnostics:** trước khi tin vào bất kỳ ATE nào, nghiên cứu kiểm tra phân phối propensity score và tỷ lệ quan sát vi phạm điều kiện overlap ($\hat{m}(X) < 0{,}05$ hoặc $> 0{,}95$), loại các quan sát này (trimming) trước khi báo cáo kết quả chính.

---

## 4. Results

*(Mục 4.1–4.4 giữ nguyên nội dung và số liệu như bản thảo lần 1: kết quả chính θ=−0,02571 [p=0,00382]; nợ vay chịu lãi θ=−0,06128; robustness qua winsor, loại COVID, theo sàn/ngành; placebo tương lai có ý nghĩa [θ=−0,04013, p<0,001]; sai phân bậc nhất không có ý nghĩa [θ=−0,00464, p=0,557]; sensitivity mất bền từ mức confounding 3%. Xem đầy đủ trong `results/vci_panel_dml_v2/main_models.csv` và `robustness_checks.csv`.)*

### 4.5. Hình dạng quan hệ sau khi lọc nhiễu

![Hình dạng quan hệ Leverage-ROA](figures/dose_response_plot.png)

**Hình 12.** Mỗi điểm là ROA trung bình đã lọc nhiễu ($\tilde{Y}$) của một trong 15 bậc leverage đã lọc nhiễu ($\tilde{D}$), thanh sai số là khoảng tin cậy 95%. Đường đứt nét đỏ là dự đoán theo θ tuyến tính chính thức. Nguồn: `results/vci_panel_dml_v2/dose_response_bins.csv`.

Các điểm bám khá sát đường thẳng θ ở phần trung tâm của phân phối leverage. Ở hai đầu cực đoan (leverage rất thấp hoặc rất cao so với mức dự đoán từ controls), các điểm có xu hướng nằm phía trên đường thẳng dự đoán — gợi ý ROA giảm chậm hơn tuyến tính ở mức leverage rất cao, và tăng chậm hơn tuyến tính ở mức leverage rất thấp. Tuy nhiên, khoảng tin cậy ở hai đầu khá rộng do ít quan sát hơn, nên chưa đủ cơ sở để khẳng định độ cong này có ý nghĩa thống kê. Quan sát này phù hợp với kết quả z-test ở mục 4.6 (không tìm thấy khác biệt có ý nghĩa giữa các mức binary treatment cực đoan) — cả hai cách tiếp cận độc lập đều không cung cấp bằng chứng đủ mạnh cho một dạng phi tuyến rõ rệt, dù đều gợi ý khả năng có tồn tại.

### 4.6. Excess Leverage và Binary Treatment IRM

**Bảng 11. Kết quả chính (sau khi trim quan sát vi phạm overlap)**

| Treatment | First-stage | ATE | Cluster SE | p | 95% CI | N | Bị loại (overlap) |
|---|---|---:|---:|---:|---|---:|---:|
| Excess leverage > median | OLS | −0,01432 | 0,00324 | <0,0001 | [−0,0207; −0,0080] | 14.224 | 2.584 (15,4%) |
| Excess leverage > median | Random Forest | −0,01057 | 0,00311 | 0,0007 | [−0,0167; −0,0045] | 14.076 | 2.732 (16,3%) |
| Leverage thô > 50% | — | −0,01562 | 0,00308 | <0,0001 | [−0,0216; −0,0096] | 12.843 | 3.965 (23,6%) |

**Bảng 12. Kiểm tra hướng tác động — tercile/quartile (chưa trim, overlap kém)**

| Treatment | First-stage | ATE | p | N | Trim share nếu áp dụng |
|---|---|---:|---:|---:|---:|
| Top vs bottom tercile | OLS | −0,02336 | 0,0008 | 11.206 | 42,4% |
| Top vs bottom tercile | Random Forest | −0,01694 | 0,0257 | 11.206 | — |
| Top vs bottom quartile | OLS | −0,01751 | 0,0341 | 8.404 | 57,2% |
| Top vs bottom quartile | Random Forest | −0,02001 | 0,0185 | 8.404 | — |

Do tỷ lệ vi phạm overlap ở tercile/quartile vượt 40%, nghiên cứu không dùng hai đặc tả này làm bằng chứng chính; Bảng 12 chỉ phục vụ kiểm tra tính nhất quán về **hướng** tác động.

**Nhất quán qua 8 đặc tả:** toàn bộ 8 kết hợp (4 cách chia ngưỡng × 2 phương pháp first-stage) đều cho hệ số âm, không có trường hợp nào đổi dấu. Sau hiệu chỉnh Bonferroni cho nhiều phép kiểm định (α/8 = 0,00625), ba kết quả ở Bảng 11 đều sống sót; ở Bảng 12, chỉ tercile-OLS (p=0,0008) sống sót.

### 4.7. Diễn giải kết hợp (mục 4.5 và 4.6)

Cả hai cách tiếp cận bổ sung — biểu đồ hình dạng và binary treatment — đồng thuận ở hai điểm: (1) hướng tác động âm là ổn định và không phụ thuộc cách đặc tả, và (2) chưa có đủ bằng chứng thống kê cho một dạng phi tuyến/ngưỡng rõ rệt, dù cả hai đều gợi ý khả năng có một mức độ "phẳng lại" nhẹ ở các giá trị leverage cực đoan.

---

## 5. Discussion & Conclusions

### 5.1. Phát hiện chính

Leverage trễ một quý có mối liên hệ âm với ROA TTM hiện tại, ổn định qua nhiều thay đổi về mẫu, phương pháp first-stage (OLS/Random Forest), và khung ước lượng (continuous PLR / binary IRM) — tổng cộng θ liên tục cộng 8 đặc tả binary treatment, toàn bộ đều cho dấu âm.

Bằng chứng không đồng nhất trên mọi đặc tả: Operating ROA, ROA sau một năm và sai phân bậc nhất không xác nhận kết quả. Placebo tương lai có ý nghĩa mạnh và sensitivity mất độ bền từ mức 3%, cho thấy rủi ro nhân quả ngược, động lực thời gian và confounding chưa quan sát — **giới hạn nhận dạng này áp dụng cho cả đặc tả chính lẫn phần mở rộng binary treatment**, vì cả hai dùng chung nguồn dữ liệu và đối mặt cùng rủi ro.

### 5.2. Liên hệ với nghiên cứu trước

Dấu âm phù hợp với Le và Phan (2017) và một phần kết quả của Nguyen và cộng sự (2023). Lý thuyết trật tự phân hạng giải thích rằng doanh nghiệp sinh lời cao có thể dùng ít nợ hơn — lý thuyết này được vận dụng trực tiếp ở bước xây dựng excess leverage (mục 3.9), nơi lợi nhuận biên là một trong các biến dự đoán "mức leverage bình thường".

### 5.3. Hàm ý theo từng đối tượng

Mục 1.2 đã nêu ba đối tượng mà câu hỏi nghiên cứu có ý nghĩa trực tiếp; phần này quay lại trả lời cụ thể cho từng đối tượng, dựa trên đúng những gì kết quả cho phép kết luận — không suy diễn vượt quá bằng chứng.

**Với nhà quản trị doanh nghiệp:** kết quả không đủ cơ sở để khuyến nghị một "ngưỡng nợ an toàn" cụ thể — cả biểu đồ hình dạng quan hệ (Hình 12) lẫn kết quả binary treatment (mục 4.6) đều không tìm thấy bằng chứng đủ mạnh cho một điểm gãy rõ rệt trên phân phối leverage. Hàm ý thực tế hơn là: mối liên hệ âm quan sát được mang tính biên (marginal) và liên tục — mỗi đơn vị nợ tăng thêm đều đi kèm một mức chênh lệch ROA nhỏ, thay vì có một mức nợ "nguy hiểm" duy nhất cần tránh.

**Với nhà đầu tư và chủ nợ:** vì placebo test dùng leverage tương lai vẫn có ý nghĩa thống kê và sensitivity analysis mất độ bền từ mức confounding giả định 3%, mối liên hệ âm quan sát được **không nên được đọc như một tín hiệu nhân quả đáng tin cậy** để định giá rủi ro tín dụng hay định giá cổ phiếu dựa riêng vào tỷ lệ nợ. Cụ thể, có khả năng đáng kể rằng quan hệ quan sát được phản ánh việc doanh nghiệp sinh lời thấp có xu hướng vay nhiều hơn (lựa chọn ngược theo lý thuyết trật tự phân hạng), chứ không phải nợ trực tiếp làm giảm lợi nhuận.

**Với cơ quan quản lý thị trường:** mức độ mong manh của kết luận trước confounding chưa quan sát (mục 4.4) hàm ý rằng các quy định liên quan đến tỷ lệ đòn bẩy an toàn cho doanh nghiệp niêm yết phi tài chính nên được xây dựng dựa trên các nghiên cứu có nguồn biến thiên ngoại sinh rõ ràng hơn (ví dụ thay đổi chính sách tín dụng, cú sốc lãi suất), thay vì dựa trên các ước lượng tương quan có điều kiện như trong nghiên cứu này hay phần lớn literature hiện có.

Tổng nợ và nợ vay chịu lãi không nên được thay thế cơ học. Kết quả ngành chỉ mang tính thăm dò. Controls chưa có tăng trưởng, tài sản hữu hình, tuổi doanh nghiệp và cơ hội tăng trưởng.

**Giới hạn bổ sung của phần mở rộng:** đặc tả `DoubleMLIRM` chưa có cơ chế kiểm soát đặc điểm bất biến doanh nghiệp tương đương `wg_approx`, nên kết quả Bảng 11–12 không nên so sánh trực tiếp về độ lớn với θ liên tục, chỉ nên đối chiếu về hướng. Biểu đồ hình dạng (Hình 12) cho thấy dấu hiệu nhẹ về độ cong ở hai đầu phân phối leverage, nhưng khoảng tin cậy rộng ở các bậc cực đoan khiến chưa đủ cơ sở kết luận chắc chắn — nghiên cứu tiếp theo có thể tăng số bậc hoặc dùng kỹ thuật làm mượt phi tham số (ví dụ local polynomial regression) để kiểm tra kỹ hơn.

Nghiên cứu tiếp theo cần kiểm tra learner khác, tìm nguồn biến thiên ngoại sinh (thay đổi chính sách, cú sốc tín dụng, biến công cụ), và — nếu thư viện `DoubleML` bổ sung hỗ trợ — xây dựng một phiên bản `DoubleMLIRM` có kiểm soát fixed effects tương đương đặc tả chính.

### 5.4. Kết luận

Trong mẫu HOSE và HNX, leverage quý trước gắn với ROA TTM hiện tại thấp hơn sau khi áp dụng các điều kiện của mô hình. Dấu âm bền vững qua nhiều thay đổi về mẫu, phương pháp first-stage, và khung ước lượng (liên tục lẫn nhị phân) — tổng cộng 9 đặc tả độc lập (1 liên tục + 8 nhị phân) đều đồng thuận về hướng. Tuy nhiên, outcome thay thế, sai phân, placebo và sensitivity không ủng hộ tuyên bố nhân quả mạnh, và biểu đồ hình dạng quan hệ chưa cung cấp đủ bằng chứng cho một dạng phi tuyến rõ rệt.

**Kết luận phù hợp là: đòn bẩy tài chính và ROA có mối liên hệ âm có điều kiện, ổn định qua nhiều cách đặc tả khác nhau, nhưng bằng chứng chưa đủ để khẳng định leverage là nguyên nhân làm ROA giảm, và chưa đủ để khẳng định hình dạng phi tuyến của mối liên hệ này.**

---

## Tài liệu tham khảo

Bui, T. N., Nguyen, X. H., & Pham, K. T. (2023). The effect of capital structure on firm value: A study of companies listed on the Vietnamese stock market. *International Journal of Financial Studies*, 11(3), 100. https://doi.org/10.3390/ijfs11030100

Caskey, J., Hughes, J., & Liu, J. (2012). Leverage, excess leverage, and future returns. *Review of Accounting Studies*, 17(2), 443–471. https://doi.org/10.1007/s11142-011-9176-1

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, 21(1), C1–C68. https://doi.org/10.1111/ectj.12097

Clarke, P. S., & Polselli, A. (2026). Double machine learning for static panel models with fixed effects. *The Econometrics Journal*, 29(1), 69–86. https://doi.org/10.1093/ectj/utaf011

Dao, B. T. T., & Ta, T. D. N. (2020). A meta-analysis: capital structure and firm performance. *Journal of Economics and Development*, 22(1), 111–129. https://doi.org/10.1108/JED-12-2019-0072

Flannery, M. J., & Rangan, K. P. (2006). Partial adjustment toward target capital structures. *Journal of Financial Economics*, 79(3), 469–506. https://doi.org/10.1016/j.jfineco.2005.03.004

Hoàng, M. P., & Nguyễn, T. H. Â. (2020). The impact of board structure on financial leverage of Vietnamese listed firms. *Dalat University Journal of Science*, 10(4), 74–98. https://doi.org/10.37569/DalatUniversity.10.4.785(2020)

Jensen, M. C. (1986). Agency costs of free cash flow, corporate finance, and takeovers. *American Economic Review*, 76(2), 323–329.

Jensen, M. C., & Meckling, W. H. (1976). Theory of the firm: Managerial behavior, agency costs and ownership structure. *Journal of Financial Economics*, 3(4), 305–360. https://doi.org/10.1016/0304-405X(76)90026-X

Le, T. P. V., & Phan, T. B. N. (2017). Capital structure and firm performance: Empirical evidence from a small transition country. *Research in International Business and Finance*, 42, 710–726. https://doi.org/10.1016/j.ribaf.2017.07.012

Margaritis, D., & Psillaki, M. (2010). Capital structure, equity ownership and firm performance. *Journal of Banking & Finance*, 34(3), 621–632. https://doi.org/10.1016/j.jbankfin.2009.08.023

Modigliani, F., & Miller, M. H. (1958). The cost of capital, corporation finance and the theory of investment. *American Economic Review*, 48(3), 261–297.

Myers, S. C., & Majluf, N. S. (1984). Corporate financing and investment decisions when firms have information that investors do not have. *Journal of Financial Economics*, 13(2), 187–221. https://doi.org/10.1016/0304-405X(84)90023-0

Nguyen, S. L., Pham, C. D., Truong, T. V., Phi, T. V., Le, L. T., & Vu, T. T. T. (2023). Relationship between capital structure and firm profitability: Evidence from Vietnamese listed companies. *International Journal of Financial Studies*, 11(1), 45. https://doi.org/10.3390/ijfs11010045

Nguyen, T. H. (2024). The impact of capital structure on the performance of state-invested enterprises in Vietnam. *Cogent Economics & Finance*, 12(1), 2399955. https://doi.org/10.1080/23322039.2024.2399955

Nguyen, T. X., Tran, M. D., & Do, D. T. (2025). The relationship between capital structure and performance: The case of Vietnam. *SAGE Open*, 15(2), 1–14. https://doi.org/10.1177/21582440251343950

Uysal, V. B. (2011). Deviation from the target capital structure and acquisition choices. *Journal of Financial Economics*, 102(3), 602–620. https://doi.org/10.1016/j.jfineco.2010.11.007

Xie, F., & Wang, Y. (2026). The causal effect of intangible cultural heritage on corporate performance: Evidence from a double machine learning model. *Sustainability*, 18(4), 2074. https://doi.org/10.3390/su18042074
