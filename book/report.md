# Báo cáo: Phân tích so sánh và thảo luận

Các chương 1–7 đã phân tích từng kỹ thuật một. Chương này làm ba việc mà từng chương riêng lẻ chưa làm: **gom số liệu thành bảng so sánh** theo nhóm kỹ thuật, **thảo luận những bài học lặp lại** ở nhiều chương, và **nêu hạn chế** của kết quả. Mọi con số trong chương lấy từ output đã lưu của các notebook; lý thuyết và công thức nằm ở chương tương ứng, không nhắc lại ở đây.

## 1. Tổng quan và quy trình đánh giá

**Hai bài toán.** Phần (a): phân loại nhị phân thu nhập `<=50K` / `>50K` trên Adult Census Income (48 842 dòng, 14 thuộc tính). Phần (b): phân loại cảm xúc `neg` / `pos` trên IMDB (sau khi bỏ trùng: train 24 904, test 24 678 review).

**Cách chia dữ liệu.**

- Adult: gộp rồi chia 80/20 có phân tầng (train 39 073, test 9 769), `RANDOM_STATE = 42`. Tỉ lệ `>50K` là 23,93% ở cả hai tập. Việc chia được làm **trước** khi làm EDA.
- IMDB: dùng split gốc, nhưng bỏ review trùng: 96 trùng trong train, 199 trùng trong test, và 123 review của test có trong train (bị bỏ khỏi test). Không có review trùng nào mang hai nhãn khác nhau.

**Thước đo dùng ở đâu.**

| Thước đo | Dùng cho | Vì sao chọn |
|---|---|---|
| F1 lớp `>50K` | Adult, so sánh các lựa chọn tiền xử lý | Lớp `>50K` chỉ 23,93%, accuracy bị lớp đông chi phối; F1 gộp precision và recall của lớp quan tâm |
| F1-macro, AUC-ROC, precision, recall | Adult, mục mất cân bằng lớp | F1 một lớp không đủ để thấy đánh đổi precision/recall; AUC không phụ thuộc ngưỡng |
| F1-macro | IMDB | Hai lớp cân bằng (`pos` 50,08%), nên F1-macro gần bằng accuracy |
| CV 5-fold, **cùng fold** khi so sánh | Mọi so sánh bằng mô hình | Chênh lệch giữa hai phương án chỉ đọc được khi chúng chấm trên cùng các fold; độ lệch chuẩn giữa fold là thước để biết chênh lệch có đáng kể |
| RMSE trên mặt nạ MCAR nhân tạo | Điền khuyết cột số | Adult thật không thiếu ô số nào, nên phải tự tạo ô thiếu để có đáp án so sánh |
| Tỉ lệ phát hiện, Jaccard, KS | Ngoại lai | Không có nhãn "ngoại lai thật"; so các phương pháp với nhau và so phân phối trước/sau |
| Levene, VIF, Spearman giữa các thứ hạng | Chuẩn hóa, mã hóa, chọn đặc trưng | Kiểm tra tính chất của đặc trưng trước khi đưa vào mô hình |
| Collision rate, OOV, MI | Văn bản | Đo tác động của stemming, tokenization và stop words lên từ vựng |
| Cosine gap, silhouette, t-SNE | Vector hóa văn bản | Cùng một thước đo trên cùng mẫu 2 000 review để so 5 biểu diễn |

**Nguyên tắc chống rò rỉ dữ liệu** (xuyên suốt, xem thêm mục 4): chia trước khi EDA; mọi thứ học từ dữ liệu (bộ điền khuyết, ngưỡng chặn, scaler, encoder, từ vựng, IDF, Word2Vec) chỉ fit trên train; tái cân bằng lớp chỉ trong fold huấn luyện; tập test chỉ dùng ở các ô báo cáo cuối của từng mục.

## 2. Phần (a): Adult Census Income

### 2.1. Phân tích khám phá

Chi tiết: [Chương 1](01_EDA_tabular.ipynb).

| Phát hiện (train, 39 073 dòng) | Số liệu | Hệ quả cho tiền xử lý |
|---|---|---|
| Phân phối cột số | D'Agostino-Pearson bác bỏ chuẩn ở 6/6 cột; skewness từ −0,327 (`education-num`) đến 12,233 (`capital-gain`) | Không giả định phân phối chuẩn; chọn chuẩn hóa theo hình dạng |
| Cột zero-inflated | `capital-gain` 91,84% và `capital-loss` 95,36% bằng 0 | Cần xử lý riêng ở bước ngoại lai và chuẩn hóa |
| Tương quan giữa cột số | 0 cặp có $\lvert r \rvert > 0{,}9$; lớn nhất 0,147 (Pearson), 0,168 (Spearman) | Không bỏ cột số nào vì đa cộng tuyến |
| Cột trùng thông tin | `education` ↔ `education-num`: 16 nhãn ↔ 16 mã | Bỏ `education` |
| Cơ chế thiếu | `workclass` 5,71%, `occupation` 5,74%, `native-country` 1,76%; không cột nào là MCAR theo Little | Giả định MAR (không loại trừ MNAR) |
| Thiếu cấu trúc | 8 dòng `Never-worked` không có `occupation` | Nhãn riêng `Not-applicable` |
| Mất cân bằng lớp | 76,07% `<=50K`, 23,93% `>50K` | Không dùng accuracy làm thước đo chính |

**Nhận xét.** Ở đây p-value không phân biệt được gì (n lớn nên mọi kiểm định đều p ≈ 0), nên kết luận dựa vào skewness, độ lớn tương quan và tỉ lệ thiếu. Điểm đáng chú ý nhất là việc thiếu `workclass` mang thông tin về nhãn: chỉ 9,45% dòng thiếu là `>50K` so với 24,80% ở dòng còn lại. Vì vậy "thiếu" không nên bị xóa hay điền bằng giá trị phổ biến.

### 2.2. Điền khuyết

Chi tiết: [Chương 2, mục 1](02_preprocessing_tabular.ipynb).

Cột số (RMSE trên 10% ô bị che nhân tạo, càng thấp càng tốt):

| Chiến lược | RMSE |
|---|---|
| **MICE** | **0,9890** |
| Trung bình | 0,9994 |
| Trung vị | 1,0063 |
| Mode | 1,0242 |
| k-NN, k = 10 | 1,0625 |
| k-NN, k = 5 | 1,1396 |
| k-NN, k = 3 | 1,2354 |

**Chọn:** MICE cho cột số, `"Unknown"` cho `workclass` và `occupation` (8 dòng `Never-worked` thành `"Not-applicable"`), mode `United-States` cho `native-country` (đúng 91,52% dòng).

**Nhận xét.** Mọi RMSE gần 1 vì sau chuẩn hóa mỗi cột có độ lệch chuẩn 1, và các cột số của Adult gần như độc lập nhau (tương quan lớn nhất 0,168) nên không có thông tin để khai thác. MICE hơn trung bình đúng 0,01 nhưng hơn ở 10/10 lần lặp (hiệu trung bình −0,0100, độ lệch chuẩn 0,0012), nên khác biệt có thật nhưng rất nhỏ. k-NN kém hơn cả trung bình, và kém hơn khi k nhỏ. Cần nói rõ: Adult thật **không có ô số nào thiếu**, nên MICE là phương án dự phòng chứ không phải bước biến đổi áp lên dữ liệu hiện tại. Thiếu thật nằm ở ba cột phân loại, nơi RMSE không tính được; ở đó quyết định dựa vào cơ chế thiếu (mục 2.1) chứ không dựa vào một thước đo.

### 2.3. Ngoại lai

Chi tiết: [Chương 2, mục 2](02_preprocessing_tabular.ipynb).

| Phương pháp | % dòng train bị gắn cờ | % `>50K` trong tập bị gắn cờ (chung: 23,93%) |
|---|---|---|
| IQR | 7,57% | 19,38% |
| Z-score | 3,97% | 30,43% |
| Isolation Forest, 1% | 1,00% | 78,77% |
| Isolation Forest, 5% | 5,00% | 58,34% |
| Isolation Forest, 10% | 10,00% | 48,46% |
| LOF (10 / 20 / 50 láng giềng) | 4,46% / 4,13% / 3,79% | 20,21% / 19,23% / 22,43% |
| DBSCAN | 3,11% | 52,42% |

**Chọn:** không xóa dòng; **chặn giá trị** (capping) ở phân vị 1% và 99% học trên train. 2 555 dòng train (6,54%) có ít nhất một giá trị bị chặn; không dòng nào bị bỏ.

**Nhận xét.** Chín cấu hình cho từ 1% đến 10% dòng bị gắn cờ, nên không có "tỉ lệ ngoại lai thật". Độ chồng chéo (Jaccard) rất thấp: cặp giống nhau nhất chỉ 0,50 và đó là cặp Isolation Forest 5% và 10%, vốn lồng nhau theo cấu trúc; IQR và Z-score chỉ 0,31; LOF so với mọi phương pháp khác chỉ 0,02 đến 0,13, vì LOF gắn cờ các dòng ở vùng thưa cục bộ dù từng cột trông bình thường (81,1% dòng LOF-10 gắn cờ không có cột nào lệch quá 2 độ lệch chuẩn). Căn cứ quyết định là **nhãn**: các tập do Isolation Forest và DBSCAN tìm ra giàu `>50K` gấp 2 đến 3,3 lần mức chung, và trong 296 dòng có `capital-gain` vượt ngưỡng chặn, 97,64% là `>50K`. Xóa chúng là xóa đúng nhóm mà mô hình cần học. KS cho thấy xóa dòng cũng ít đổi phân phối: trong 54 phép so sánh, D lớn nhất chỉ 0,0449. Cái giá của capping: mọi `capital-gain` trên 15 024 (kể cả 99 999) thành cùng một giá trị, mất khác biệt giữa "lãi rất cao" và "lãi cực cao".

### 2.4. Chuẩn hóa

Chi tiết: [Chương 2, mục 3](02_preprocessing_tabular.ipynb).

Levene giữa 6 cột và F1 5-fold (hồi quy logistic, cùng fold):

| Phương pháp | Statistic Levene | Tỉ số phương sai max/min | F1 5-fold |
|---|---|---|---|
| Không chuẩn hóa | 52 144 | $1{,}53 \times 10^{9}$ | 0,5049 ± 0,0090 |
| Min-Max | 6 793 | 2,074 | 0,5038 ± 0,0095 |
| Z-score | 4 286 | 1,000 | 0,5046 ± 0,0094 |
| Robust | 2 271 | $1{,}34 \times 10^{7}$ | 0,5046 ± 0,0094 |
| Quantile uniform | 9 322 | 1,994 | 0,5090 ± 0,0076 |
| Quantile normal | 835,3 | 3,258 | 0,4621 ± 0,0065 |

Cấu hình đã chọn và hai cấu hình đối chứng:

| Cấu hình | F1 5-fold | Hiệu so với không chuẩn hóa | Số fold hơn |
|---|---|---|---|
| **Quantile uniform (4 cột) + Min-Max (`capital-*`)** | **0,5211 ± 0,0083** | +0,0162 | 5/5 |
| Z-score, Robust, Min-Max (cấu hình tuyến tính) | 0,5043 ± 0,0096 | −0,0007 | 2/5 |
| Gợi ý chương 1 (Quantile cho cả `capital-*`) | 0,4907 ± 0,0089 | −0,0142 | 0/5 |

**Nhận xét.** Ba phép tuyến tính không khác "không chuẩn hóa" (chênh tối đa 0,0012 so với độ lệch chuẩn giữa fold 0,009), đúng lý thuyết: hồi quy logistic gần như không phụ thuộc thang của biến. Z-score làm phương sai bằng nhau tuyệt đối (tỉ số 1,000) nhưng Levene vẫn bác bỏ (statistic 4 286), vì Levene đo độ lệch quanh median, phản ánh phần thân; với `capital-*` hơn 90% giá trị bằng median nên phần thân gần như bằng 0. Chuẩn hóa đưa các cột về cùng thang, chứ không cho chúng cùng hình dạng. Phát hiện quan trọng: gợi ý hợp lý từ hình dạng phân phối ở chương 1 (Quantile cho `capital-*`) khi đem thử lại **làm F1 thấp hơn** không chuẩn hóa ở cả 5 fold, vì 91,84% giá trị 0 chiếm một bậc rồi nén phần còn lại vào khoảng hẹp. Số 0,5211 được chọn sau khi so nhiều cấu hình trên cùng các fold nên hơi lạc quan.

### 2.5. Mã hóa biến phân loại

Chi tiết: [Chương 3, mục 1](03_encoding_selection_tabular.ipynb).

| Cách mã hóa | Số cột | VIF lớn nhất | F1 5-fold |
|---|---|---|---|
| One-Hot đủ cột | 92 | ∞ (suy biến) | 0,6652 ± 0,0031 |
| One-Hot `drop="first"` | 85 | ∞ | 0,6658 ± 0,0041 |
| Binary (`native-country`) + One-Hot | 51 | ∞ | 0,6645 ± 0,0043 |
| Target (cv = 5) | 13 | 16,57 | 0,6549 ± 0,0075 |
| Frequency | 13 | 2,22 | 0,6228 ± 0,0045 |
| Ordinal | 13 | 1,68 | 0,5687 ± 0,0101 |

**Chọn:** One-Hot `drop="first"` cho cột có không quá 20 nhãn, Binary cho `native-country` (41 nhãn), bỏ thêm hai cột `occupation_*` trùng khít với hai cột `workclass_*`. Kết quả: 49 cột, VIF hữu hạn (lớn nhất 34,4), F1 5-fold 0,6645 ± 0,0048.

**Nhận xét.** Ba cách đứng đầu không phân biệt được (lệch nhau tối đa 0,0013, nhỏ hơn độ lệch chuẩn 0,003 đến 0,004); Binary đạt F1 tương đương One-Hot `drop="first"` với ít hơn 34 cột. Ordinal tệ nhất vì thứ tự chữ cái là thứ tự giả mà mô hình tuyến tính không thể diễn giải lại. VIF thấp không đồng nghĩa mô hình tốt: Ordinal có VIF thấp nhất (1,68) nhưng F1 thấp nhất. Hai cặp cột VIF = ∞ còn lại là do **dữ liệu**, không do bộ mã hóa: bước điền khuyết gán nhãn cho `workclass` và `occupation` trên cùng các dòng thiếu. Còn 5 cột VIF > 10 là quan hệ thật giữa `marital-status` và `relationship`, nên được giữ. One-Hot đủ cột suy biến nhưng F1 không kém, vì hồi quy logistic mặc định có phạt L2; bẫy biến giả ảnh hưởng độ ổn định hệ số nhiều hơn dự đoán.

### 2.6. Lựa chọn đặc trưng

Chi tiết: [Chương 3, mục 2](03_encoding_selection_tabular.ipynb).

F1 5-fold theo số thuộc tính giữ lại $k$ (cùng một mô hình đánh giá cho mọi phương pháp):

| $k$ | Thống kê | MI | RF impurity | Gradient Boosting | RFE |
|---|---|---|---|---|---|
| 3 | 0,585 | 0,322 | 0,395 | 0,625 | 0,625 |
| 5 | 0,639 | 0,631 | 0,629 | 0,634 | 0,631 |
| 7 | 0,654 | 0,654 | 0,635 | 0,642 | 0,642 |
| 9 | 0,659 | 0,660 | 0,656 | 0,662 | 0,660 |
| 11 | 0,663 | 0,663 | 0,664 | 0,663 | 0,664 |
| 13 (đủ) | 0,6645 | 0,6645 | 0,6645 | 0,6645 | 0,6645 |
| $k$ nhỏ nhất trong 1 độ lệch chuẩn | 10 | 11 | 10 | **9** | 10 |

**Chọn:** top 9 của Gradient Boosting, bỏ `fnlwgt`, `race`, `sex`, `native-country`. Trên test (dùng đúng một lần): F1 0,6654 với 9 thuộc tính so với 0,6676 với cả 13.

**Nhận xét.** Không thuộc tính nào bỏ đi làm F1 tăng: F1 tốt nhất của mọi phương pháp nằm ở $k = 13$. Chọn đặc trưng ở đây chỉ đổi 0,0022 F1 lấy một mô hình gọn hơn, mức mất nhỏ hơn độ lệch chuẩn giữa fold (0,0048). Khác biệt giữa các phương pháp chỉ lộ ra ở $k$ nhỏ: ở $k = 3$, MI chỉ đạt 0,322 vì top 3 của nó có hai thuộc tính trùng thông tin (`relationship`, `marital-status`), còn Gradient Boosting và RFE chọn ba thuộc tính bổ sung nhau. `fnlwgt` là ví dụ về thiên lệch của impurity importance: Random Forest xếp hạng 1 (0,180) nhưng xáo trộn cột này chỉ làm F1 giảm 0,0046 (hạng 10), và ANOVA cho p = 0,286. Độ đồng thuận giữa các thứ hạng (Spearman) từ 0,27 (thống kê với Random Forest) đến 0,90 (Gradient Boosting với RFE). Không phương pháp nào loại được một trong hai thuộc tính `marital-status` / `relationship`, vì chúng xếp hạng từng thuộc tính riêng lẻ (hoặc, với cây, không bị ảnh hưởng bởi đa cộng tuyến).

### 2.7. Giảm chiều

Chi tiết: [Chương 3, mục 3](03_encoding_selection_tabular.ipynb).

PCA trên 49 cột đã mã hóa và chuẩn hóa:

| Số thành phần $n$ | Phương sai tích lũy | F1 5-fold |
|---|---|---|
| 2 | 15,3% | 0,5243 ± 0,0052 |
| 10 | 41,3% | 0,6358 ± 0,0030 |
| 20 | 63,2% | 0,6463 ± 0,0029 |
| 35 (mốc 90%) | 91,5% | 0,6633 ± 0,0065 |
| 38 (mốc 95%) | 95,2% | 0,6617 ± 0,0058 |
| 44 (mốc 99%) | 99,2% | 0,6626 ± 0,0057 |
| 49 (tất cả) | 100% | 0,6644 ± 0,0043 |

Silhouette theo nhãn `income` trên hình 2D (5 000 dòng): PCA 0,1265; t-SNE perplexity 5 / 30 / 50: 0,0476 / 0,0466 / 0,0515.

**Chọn:** không dùng PCA hay t-SNE làm đầu vào cho mô hình; chỉ để trực quan hóa.

**Nhận xét.** PC1 chỉ giải thích 8,60% phương sai và cần 35 thành phần cho 90%: PCA nén kém vì các cột One-Hot gần như độc lập nhau. PCA đủ 49 thành phần cho F1 0,6644, trùng 0,6645 của 49 cột gốc, vì chỉ xoay trục. Cùng "số chiều", chọn đặc trưng thắng rõ: 9 thuộc tính đã đạt 0,6620, tương đương PCA 35 thành phần, vì PCA không giám sát nên xếp thành phần theo phương sai chứ không theo mức liên quan với nhãn. Silhouette mọi hình 2D đều dưới 0,13: hai lớp chồng lấn mạnh, khớp với F1 chỉ khoảng 0,66. PCA có silhouette cao hơn t-SNE không có nghĩa PCA "tốt hơn", vì t-SNE gom cụm theo tổ hợp nhãn phân loại chứ không theo `income`.

### 2.8. Mất cân bằng lớp

Chi tiết: [Chương 3, mục 4](03_encoding_selection_tabular.ipynb). Số trên test; lớp dương là `>50K`.

| Cấu hình | Precision | Recall | F1 (`>50K`) | F1-macro | AUC-ROC |
|---|---|---|---|---|---|
| Baseline | 0,7320 | 0,6099 | 0,6654 | **0,7857** | **0,9075** |
| `class_weight="balanced"` | 0,5737 | 0,8242 | 0,6765 | 0,7717 | 0,9071 |
| RUS | 0,5727 | 0,8208 | 0,6746 | 0,7705 | 0,9072 |
| SMOTENC | 0,5747 | 0,8225 | **0,6766** | 0,7720 | 0,9054 |
| SMOTE (ma trận mã hóa) | 0,5702 | 0,8255 | 0,6745 | 0,7698 | 0,9068 |
| ADASYN (ma trận mã hóa) | 0,5366 | 0,8687 | 0,6634 | 0,7549 | 0,9055 |

**Chọn (quyết định của người dùng ở bước 10):** mô hình cuối là `LogisticRegression(max_iter=1000, class_weight="balanced")`, theo thước đo F1 lớp `>50K`.

**Nhận xét.** Mọi cách tái cân bằng làm cùng một việc: đổi precision lấy recall (recall từ 0,61 lên 0,82; precision từ 0,73 xuống khoảng 0,57). Bốn cách (`class_weight`, RUS, SMOTENC, SMOTE) chênh nhau khoảng 0,002, ngang độ lệch chuẩn giữa fold (0,001 đến 0,002), nên không phân biệt được; cách rẻ nhất (`class_weight`, 4,8 s) ngang SMOTENC (15,5 s). ADASYN kém nhất. AUC gần như không đổi (0,9054 đến 0,9075): tái cân bằng chỉ dịch điểm hoạt động trên cùng một khả năng xếp hạng. Cần nói thẳng: **baseline thắng ở F1-macro, precision và AUC**; `class_weight` thắng ở F1 lớp dương và recall. Chọn `class_weight` là chọn theo mục tiêu (tìm ra càng nhiều người `>50K`), không phải vì mô hình "giỏi hơn". Đổi ngưỡng quyết định của baseline có thể cho đánh đổi tương tự, nhưng chưa được thử.

### 2.9. Pipeline cuối

Chi tiết: [Chương 3, mục 5](03_encoding_selection_tabular.ipynb).

| Chỉ số trên test (9 769 dòng) | Giá trị |
|---|---|
| Precision (`>50K`) | 0,5737 |
| Recall (`>50K`) | 0,8242 |
| F1 (`>50K`) | 0,6765 |
| F1-macro | 0,7717 |
| AUC-ROC | 0,9071 |
| Số cột: thô → sau tiền xử lý | 14 → 37 |
| Thời gian fit | khoảng 0,9 s |

Pipeline 5 bước (điền khuyết, chặn ngoại lai, chọn 9 thuộc tính, chuẩn hóa và mã hóa, hồi quy logistic) nhận dữ liệu thô còn `NaN`. Xác suất dự đoán khớp **đúng** (sai khác 0) với cách làm từng bước ở mục 2.8, nên việc đóng gói không đổi kết quả, và khi đặt trong cross-validation mỗi fold tự học lại mọi tham số.

## 3. Phần (b): IMDB Movie Reviews

### 3.1. Phân tích khám phá

Chi tiết: [Chương 4](04_EDA_text.ipynb).

| Phát hiện (train, 24 904 review) | Số liệu | Hệ quả |
|---|---|---|
| Độ dài hai lớp | Trung vị 175 so với 174 từ; Mann-Whitney p = 0,683, rank-biserial $r = -0{,}003$ (số từ); p = 0,832, $r = 0{,}002$ (số ký tự) | Độ dài không phải đặc trưng phân biệt cảm xúc |
| Hình dạng độ dài | Skewness 2,13 (`neg`) và 2,17 (`pos`); từ 10 đến 2 470 từ | Dùng kiểm định phi tham số; chú ý đuôi dài khi cắt độ dài |
| HTML | `<br` có trong 58,69% review; thẻ HTML khác 0,03% | Bước bỏ HTML là cần thiết |
| URL / mention / hashtag | 0,39% / 0,04% / 0,49% review | Gần như vô tác dụng với review phim |
| Chữ số | 56,65% review | Phải quyết định giữ hay bỏ |
| Độ phong phú từ vựng (TTR) | Giảm từ khoảng 0,50 ($N = 10^3$) xuống 0,036 ($N = 10^6$); hai lớp ngang nhau ở cùng $N$ | So TTR chỉ có nghĩa ở cùng $N$ |
| Zipf | Độ dốc $s$ = 1,22 trên hạng 10 đến 10 000 ($R^2$ ≈ 0,996); lệch hơn trên toàn hạng ($s$ = 1,62) | Định luật chỉ khớp ở khoảng giữa |
| Đuôi dài | 30 511 / 79 718 từ chỉ xuất hiện một lần (38,3%); 100 từ phổ biến nhất chiếm khoảng 51% token | Ma trận đặc trưng sẽ rất thưa; OOV ở test là điều chắc chắn |

**Nhận xét.** Đây là chỗ p-value và độ lớn hiệu ứng đồng thuận: với n ≈ 12 500 mỗi lớp, kiểm định rất nhạy mà vẫn không thấy khác biệt độ dài, nên kết luận "không khác" đáng tin. Hai nhận xét EDA quan trọng nhất cho phần sau là đuôi dài Zipf (quyết định mọi chuyện về từ vựng, OOV và độ thưa) và hai lớp cân bằng (không cần xử lý mất cân bằng như ở phần bảng).

### 3.2. Chuẩn hóa văn bản

Chi tiết: [Chương 5, mục 1](05_preprocessing_text.ipynb). Tác động cộng dồn của 6 bước lên train (từ vựng đo khi tách theo khoảng trắng):

| Sau bước | Từ vựng | Giảm so với bước trước | % review bị đổi |
|---|---|---|---|
| Văn bản gốc | 280 617 | | |
| 1. Chữ thường | 251 637 | 10,33% | 99,59% |
| 2. Bỏ HTML | 236 053 | 6,19% | 58,69% |
| 3. Bỏ URL, e-mail | 235 942 | 0,05% | 0,47% |
| 4. Bỏ mention, hashtag | 235 937 | 0,00% (5 token) | 0,02% |
| 5. Bỏ ký tự đặc biệt và chữ số | 79 646 | 66,24% | 100% (làm tròn) |
| 6. Chuẩn hóa khoảng trắng | 79 646 | 0% | 99,99% |

Toàn pipeline giảm từ vựng 71,62%, và chỉ đổi số từ rất ít (KS D < 0,01 ở mọi bước).

**Nhận xét.** Gần hai phần ba mức thu gọn đến từ một bước (bước 5): khi tách theo khoảng trắng, `film.`, `film,`, `film!` và `film` là bốn token khác nhau. Bước 4 viết cho dữ liệu mạng xã hội, đổi 0,02% review của IMDB: vẫn cài vì đề yêu cầu, và số liệu là bằng chứng nó không có tác dụng ở đây. Hai quyết định đi ngược cách làm mặc định: **giữ điểm `x/10`** thành ba token `ratinglow` / `ratingmid` / `ratinghigh` (5,96% review có điểm; `ratinglow` gồm 605 `neg` và 4 `pos`, `ratinghigh` gồm 24 `neg` và 794 `pos`, gần như tách hẳn hai lớp), và **giữ dấu nháy** trong từ (`don't`). Đánh đổi chấp nhận: bước 5 xóa cả `!` và `?`. Dấu `!` gần bằng nhau giữa hai lớp (35,30% `neg` so với 33,47% `pos`) nên mất ít; dấu `?` thì khác rõ (37,71% `neg` so với 21,40% `pos`). Người dùng đã quyết định giữ việc xóa `?` để văn bản được xử lý đồng nhất ở các bước sau, và đây là một mất mát tín hiệu có chủ đích (xem mục 6).

### 3.3. Tokenization

Chi tiết: [Chương 5, mục 2](05_preprocessing_text.ipynb). Từ vựng xây từ train, OOV và độ dài đo trên test.

| Chiến lược | Từ vựng | OOV theo token | OOV theo type | Độ dài trung bình |
|---|---|---|---|---|
| Word-level (NLTK) | 73 461 | 0,89% | 36,34% | 231,7 |
| Sentence-level (Punkt) | 298 610 | 97,22% | 99,14% | 12,0 |
| Character-level | 28 | 0% | 0% | 1 234,7 |
| BPE (vocab 10 000) | 10 000 | 0% | 0% | 259,8 |
| Word-level, giới hạn top 10 000 | 10 000 | 5,61% | 86,26% | 231,7 |

Quét `vocab_size` của BPE: độ dài trung bình 369,8 (1 000), 279,5 (5 000), 259,8 (10 000), 243,3 (30 000); OOV luôn bằng 0.

**Chọn:** word-level trên văn bản đã chuẩn hóa cho các bước sau.

**Nhận xét.** Không chiến lược nào thắng cả ba tiêu chí (từ vựng nhỏ, OOV thấp, chuỗi ngắn). OOV theo token và theo type chênh nhau rất xa ở word-level: 0,89% so với 36,34%. Cả hai đúng: từ lạ có nhiều loại nhưng mỗi loại hiếm, đây chính là đuôi dài của chương 4 nhìn từ phía test. Sentence-level không dùng được làm đơn vị từ vựng (gần như mọi câu là duy nhất). Ở cùng ngân sách 10 000 token, BPE có OOV 0% đổi lấy chuỗi dài hơn word-level khoảng 12%, còn word-level giới hạn mất 5,61% lượt từ. BPE ở đây chỉ để minh họa; bước này không có mô hình chấm điểm nên chưa thể nói `vocab_size` = 10 000 là tối ưu cho phân loại.

### 3.4. Stop words

Chi tiết: [Chương 5, mục 3](05_preprocessing_text.ipynb).

| Biến thể | Từ vựng | Token mỗi review | F1-macro CV (Naive Bayes) | F1-macro test |
|---|---|---|---|---|
| Giữ tất cả (`none`) | 73 461 | 237,2 | 0,8456 ± 0,0036 | 0,8114 |
| NLTK (198 từ) | 73 312 | 124,5 | 0,8615 ± 0,0032 | 0,8265 |
| **NLTK, giữ phủ định** (159 từ) | 73 328 | 126,3 | **0,8620 ± 0,0037** | 0,8273 |

**Chọn:** bỏ stop words của NLTK nhưng giữ các từ phủ định (39 từ như `no`, `not`, `nor`).

**Nhận xét.** Bỏ stop words gần như không đổi số *loại* từ (giảm 0,20%) nhưng giảm gần một nửa số *lượt* từ (47,52%): hiệu ứng Zipf. Với Naive Bayes, mức cải thiện F1-macro khoảng 0,016 gấp 4 đến 5 lần độ lệch chuẩn giữa fold và dương ở cả 5 fold. Nhưng stop words **không vô nghĩa**: thông tin tương hỗ (MI) trung bình của 144 stop words trong từ vựng df ≥ 5 là 0,000985, gấp khoảng 7,6 lần nhóm còn lại (0,000130); `no` có MI 0,01138. Hai biến thể bỏ stop words không phân biệt được (chênh +0,0005 ở CV, hiệu số theo fold đổi dấu), vì `word_tokenize` tách `don't` thành `do` + `n't`, mà `n't` không nằm trong danh sách NLTK nên vốn được giữ ở cả hai biến thể (có ở 59,5% review). Bài học: danh sách stop words phải khớp với tokenizer. Chọn biến thể giữ phủ định vì an toàn hơn khi các bước sau dùng bigram, chứ không phải vì nó hơn rõ rệt trong phép đo này.

### 3.5. Stemming và lemmatization

Chi tiết: [Chương 5, mục 4](05_preprocessing_text.ipynb). Trên từ vựng 73 328 từ sau khi bỏ stop words, và F1-macro 5-fold của hồi quy logistic:

| Biến thể | Collision rate | Từ vựng sau khi gộp | F1-macro CV | $\Delta$F1 so với `none` (khoảng theo fold) |
|---|---|---|---|---|
| **Không gộp (`none`)** | 0% | 73 328 | **0,8818 ± 0,0027** | mốc |
| Porter | 48,43% | 49 875 | 0,8733 ± 0,0031 | −0,0085 (−0,0102 đến −0,0070) |
| Snowball | 49,47% | 49 189 | 0,8725 ± 0,0031 | −0,0092 (−0,0112 đến −0,0076) |
| WordNet, coi mọi từ là danh từ | 20,51% | 65 767 | 0,8798 ± 0,0041 | −0,0020 (−0,0042 đến 0,0000) |
| WordNet, có từ loại (POS) | 33,04% | 63 287 | 0,8760 ± 0,0033 | −0,0058 (−0,0101 đến −0,0022) |

**Chọn:** không dùng stemming hay lemmatization.

**Nhận xét.** Không biến thể nào hơn `none` ở bất kỳ fold nào. Stemming gộp mạnh nhất (từ vựng co khoảng một phần ba) và kém đi rõ nhất, ổn định ở mọi fold. Collision rate cao không đồng nghĩa tốt: nó chỉ đếm số từ bị gộp, không phân biệt gộp đúng hay sai (Porter đưa `general`, `generous` về cùng `gener`). Kết quả thú vị nhất là `wordnet_pos`: đúng hơn về ngôn ngữ (`was` → `be`, `better` → `good`) nhưng F1 thấp hơn `wordnet_noun` (0,8760 so với 0,8798) và tốn thêm khoảng 95 giây gán nhãn từ loại. Có đủ dữ liệu (khoảng 12 000 review mỗi lớp) để mô hình tự học hệ số riêng cho `movie` và `movies`, nên lợi ích gom tín hiệu nhỏ hơn cái giá mất sắc thái. Kết quả này đúng cho phân loại cảm xúc trên IMDB; với truy hồi thông tin hay dữ liệu nhỏ, stemming có thể vẫn có ích.

### 3.6. Vector hóa

Chi tiết: [Chương 6](06_vectorization_text.ipynb). Mẫu đánh giá 2 000 review test (1 000 mỗi lớp), cùng một mẫu cho cả 5 biểu diễn.

| Biểu diễn | Số chiều | Sparsity | Cosine gap (cùng lớp − khác lớp) | Silhouette |
|---|---|---|---|---|
| BoW | 73 328 | 99,862% | 0,0050 | 0,0058 |
| TF-IDF, n = 1 | 73 328 | 99,862% | 0,0024 | 0,0024 |
| TF-IDF, n ≤ 2 | 1 824 884 | 99,988% | 0,0011 | 0,0011 |
| TF-IDF, n ≤ 3 | 4 712 119 | 99,993% | 0,0010 | 0,0010 |
| Word2Vec (trung bình từ) | 100 | 0% | 0,0095 | 0,0776 |

**Nhận xét.** Số chiều bùng nổ theo $n$ (gấp 24,9 lần với bigram, 64,3 lần với trigram) trong khi mỗi review chỉ có vài trăm n-gram. Với `min_df = 2`, số chiều còn 44 049 ($n = 1$), 353 075 ($n \le 2$) và 449 090 ($n \le 3$): tức 80,7% đặc trưng của $n \le 2$ và 90,5% của $n \le 3$ chỉ xuất hiện ở một review. Silhouette gần 0 ở mọi biểu diễn (cao nhất 0,0776 ở Word2Vec): hai lớp `neg` / `pos` không tạo thành hai cụm, vì hướng biến thiên lớn nhất giữa các review là chủ đề, thể loại, phim, chứ không phải cảm xúc. Điều đó **không** mâu thuẫn với việc phân loại tốt (mục 4, bài học 4). Cosine tuyệt đối không so được giữa các biểu diễn: vector Word2Vec trung bình có cosine khoảng 0,89 cho mọi cặp, vì các từ chung như `really` có mặt ở mọi review. Word2Vec nhóm đúng từ cùng nghĩa (`boring` gần `dull`, `tedious`) nhưng cũng đặt `good` và `bad` gần nhau ($\cos = 0{,}651$, so với $\cos(\text{good}, \text{great}) = 0{,}700$), vì chỉ nhìn ngữ cảnh. Chương 6 so các biểu diễn bằng hình học của không gian, **không** so F1 giữa các n-gram, nên báo cáo không kết luận n-gram nào tốt nhất cho phân loại.

### 3.7. Sentence Transformer so với TF-IDF

Chi tiết: [Chương 7](07_sentence_transformer_text.ipynb). Tập con phân tầng: 8 000 review train, 4 000 review test (silhouette trên mẫu 2 000 review của chương 6).

| Tiêu chí | TF-IDF n ≤ 2 | Sentence Transformer (`all-MiniLM-L6-v2`) |
|---|---|---|
| Số chiều | 120 456 | 384 |
| Thời gian tạo (12 000 review) | 1,2 s | 192,9 s (CPU) |
| Silhouette theo cụm K-Means (k = 2) | 0,0031 | **0,0588** |
| Silhouette theo nhãn thật | 0,0017 | **0,0165** |
| Mức khớp cụm với nhãn | 0,5815 | 0,5735 |
| F1-macro CV 5-fold | **0,8862 ± 0,0070** | 0,8062 ± 0,0055 |
| F1-macro test | **0,8757** | 0,7995 |
| Review bị cắt ở 256 token | không | 41,4% |

Ví dụ định tính: cặp câu cùng nghĩa khác từ có cosine 0,0000 với TF-IDF và 0,3535 với Sentence Transformer; nhưng cặp câu cùng từ, nghĩa ngược nhau ("not good at all, boring" và "good, not boring at all") cho cosine 0,9071 với Sentence Transformer.

**Chọn:** TF-IDF n ≤ 2 cho bài toán phân loại này.

**Nhận xét.** Sentence Transformer cho cụm gọn hơn nhiều (silhouette 0,0588 so với 0,0031) nhưng đó là cụm **chủ đề**: mức khớp với nhãn chỉ 0,57, hơn đoán ngẫu nhiên (0,50) chút ít. Ở phân loại, TF-IDF + Linear SVM hơn khoảng 8 điểm F1-macro (0,8757 so với 0,7995), hơn ở mọi fold, và rẻ hơn khoảng 160 lần để tạo biểu diễn. Kết quả trái với trực giác "hiểu ngữ nghĩa thì phân loại tốt hơn", với ba lý do hợp lý: mô hình được huấn luyện để đo độ giống về nội dung chứ không riêng về cảm xúc (khớp với ví dụ đảo nghĩa), 41,4% review bị cắt mất phần cuối, và TF-IDF chứa trực tiếp các từ và cụm mang cảm xúc (`worst`, `not good`) rất hợp với SVM tuyến tính trên không gian chiều cao. Đây là kết quả trên tập con 8 000 / 4 000 và một cấu hình duy nhất, không phải kết luận chung cho mọi bài toán.

## 4. Thảo luận xuyên suốt

Tám bài học dưới đây lặp lại ở nhiều chương. Mỗi bài học dẫn chứng từ ít nhất hai chương.

### Bài học 1. Khi n lớn, p-value gần như luôn nhỏ; phải đọc độ lớn hiệu ứng

- [Chương 1](01_EDA_tabular.ipynb): D'Agostino-Pearson bác bỏ chuẩn ở cả 6 cột (n = 39 073), kể cả `hours-per-week` vốn gần đối xứng (skewness 0,231). p-value không phân biệt được cột lệch ít với cột lệch nhiều (skewness 0,231 đến 12,233); phải đọc skewness và Q-Q plot.
- [Chương 2](02_preprocessing_tabular.ipynb): KS trước/sau khi loại ngoại lai cho 19 trong 54 phép so sánh có p < 0,05, nhưng D lớn nhất chỉ 0,0449. Levene bác bỏ đồng nhất phương sai ở mọi cách chuẩn hóa, kể cả Z-score (tỉ số phương sai 1,000).
- [Chương 3](03_encoding_selection_tabular.ipynb): 11 trong 12 kiểm định ANOVA / Chi-square có p ≈ 0, kể cả `native-country` với $V = 0{,}097$; thứ hạng phải dựa vào $\eta$ và $V$. Chỉ `fnlwgt` có p = 0,286 ($\eta = 0{,}005$).
- [Chương 4](04_EDA_text.ipynb): Mann-Whitney U cho độ dài văn bản p = 0,683, $r = -0{,}003$. Ở đây cả p-value lẫn độ lớn hiệu ứng đều nói "không khác", nên là kết luận chắc nhất trong cả đồ án.

Hệ quả: kiểm định thống kê trên tập lớn chủ yếu trả lời "có khác không", không trả lời "khác bao nhiêu". Đồ án luôn đi kèm một số đo độ lớn (skewness, $D$, $\eta$, $V$, rank-biserial $r$, tỉ số phương sai).

### Bài học 2. Xử lý nhiều hơn chưa chắc tốt hơn

- [Chương 5](05_preprocessing_text.ipynb): mọi biến thể stemming và lemmatization đều thấp hơn không gộp ở cả 5 fold (kém nhất: Snowball, −0,0092). Bước loại mention và hashtag chỉ đổi 0,02% review.
- [Chương 7](07_sentence_transformer_text.ipynb): biểu diễn "hiểu ngữ nghĩa" (Sentence Transformer, F1-macro 0,7995) thua TF-IDF (0,8757).
- [Chương 2](02_preprocessing_tabular.ipynb): chuẩn hóa Quantile normal làm F1 thấp hơn không chuẩn hóa 0,0428; chuẩn hóa tuyến tính không đổi gì (chênh tối đa 0,0012).
- [Chương 3](03_encoding_selection_tabular.ipynb): PCA cần 35 thành phần mới ngang 9 thuộc tính chọn lọc; SMOTE, SMOTENC, RUS không hơn `class_weight` (rẻ nhất), còn ADASYN kém hơn (F1 0,6634).

Mỗi kỹ thuật chỉ đáng giữ nếu số liệu chứng minh nó giúp ích, nên đồ án cài đầy đủ các kỹ thuật đề yêu cầu nhưng chỉ đưa vào pipeline cuối những kỹ thuật có căn cứ.

### Bài học 3. Đúng về ngôn ngữ hay hình dạng dữ liệu không đồng nghĩa với tốt cho mô hình

- [Chương 5](05_preprocessing_text.ipynb): lemmatization có từ loại (`was` → `be`, `better` → `good`) đúng hơn về ngôn ngữ nhưng F1 thấp hơn lemmatization coi mọi từ là danh từ (0,8760 so với 0,8798).
- [Chương 2](02_preprocessing_tabular.ipynb): gợi ý chuẩn hóa từ hình dạng phân phối ở chương 1 (Quantile cho `capital-*`) khi đem thử lại cho F1 0,4907, thấp hơn cả không chuẩn hóa (0,5049); Min-Max cho hai cột này cho kết quả tốt hơn.
- [Chương 6](06_vectorization_text.ipynb): Word2Vec nhóm đúng các từ cùng nghĩa nhưng đặt `good` và `bad` gần nhau ($\cos = 0{,}651$).
- [Chương 7](07_sentence_transformer_text.ipynb): hai câu nghĩa ngược nhau có cosine 0,9071.

Phân tích hình dạng dữ liệu (EDA) cho **giả thuyết**; mô hình mới là nơi kiểm chứng giả thuyết đó.

### Bài học 4. Cấu trúc lớn nhất của dữ liệu thường không phải là nhãn

- [Chương 6](06_vectorization_text.ipynb): silhouette theo nhãn chỉ 0,0010 đến 0,0776 ở 5 biểu diễn, nhưng hồi quy logistic trên BoW đạt F1-macro khoảng 0,88. Mô hình tuyến tính chỉ cần *một hướng* phân tách, còn silhouette đòi hai cụm gọn trong toàn không gian.
- [Chương 7](07_sentence_transformer_text.ipynb): K-Means khớp nhãn chỉ 0,5815 (TF-IDF) và 0,5735 (Sentence Transformer), vì cụm theo chủ đề; cụm gọn hơn (silhouette 0,0588) không có nghĩa là cụm đúng nhãn.
- [Chương 3](03_encoding_selection_tabular.ipynb): PCA không giám sát cần 35 thành phần cho 90% phương sai mới đạt F1 ngang chọn đặc trưng 9 thuộc tính, vì nó xếp theo phương sai chứ không theo nhãn; t-SNE tách cụm theo tổ hợp nhãn phân loại chứ không theo `income`.

Đo "tách lớp" bằng silhouette và đo bằng độ chính xác phân loại là hai câu hỏi khác nhau; phương pháp không giám sát bám vào cấu trúc nào lớn nhất, không phải cấu trúc ta quan tâm.

### Bài học 5. Kiểm soát rò rỉ dữ liệu ở mọi bước

- [Chương 1](01_EDA_tabular.ipynb) và [Chương 4](04_EDA_text.ipynb): chia train/test trước EDA; ở IMDB còn bỏ 123 review của test trùng với train.
- [Chương 2](02_preprocessing_tabular.ipynb): ngưỡng chặn, mode và tham số chuẩn hóa chỉ học trên train; không bao giờ xóa dòng của test. Chương này cũng nêu thẳng một rò rỉ nhỏ: hai hàm điền khuyết và chặn ngoại lai chạy trước khi chia fold (vài con số học từ cả train).
- [Chương 3](03_encoding_selection_tabular.ipynb): rò rỉ nhỏ đó được xóa bằng cách gom mọi bước vào một `Pipeline`; tái cân bằng chỉ nằm trong fold huấn luyện. Thí nghiệm làm sai có chủ đích (SMOTE trước khi cross-validate) báo F1-macro CV 0,8204 trong khi test thật là 0,7698: lệch 0,0506, so với 0,0037 ở cách đúng. Các lựa chọn được chốt bằng CV trên train; test chỉ xuất hiện ở các ô báo cáo cuối của từng mục (ví dụ bước chọn đặc trưng dùng test đúng một lần, sau khi đã chốt thứ hạng và $k$).
- [Chương 5](05_preprocessing_text.ipynb), [6](06_vectorization_text.ipynb) và [7](07_sentence_transformer_text.ipynb): từ vựng, IDF, Word2Vec, K-Means và SVM chỉ fit trên train; mọi bước chuẩn hóa văn bản là hàm thuần không học gì từ dữ liệu.

### Bài học 6. Đánh đổi giữa chất lượng đo và chi phí tính toán

- [Chương 7](07_sentence_transformer_text.ipynb): mã hóa 12 000 review bằng Sentence Transformer mất 192,9 s trên CPU (TF-IDF: 1,2 s), nên chương dùng tập con 8 000 / 4 000. Mã hóa toàn bộ 49 582 review mất khoảng 13 phút.
- [Chương 6](06_vectorization_text.ipynb): cosine, silhouette và t-SNE cần khoảng cách mọi cặp, nên chỉ tính trên mẫu 2 000 review. Word2Vec tự cài bằng PyTorch vì `gensim` không nằm trong danh sách thư viện của đề; 3 epoch mất 115 s và loss (2,754 → 2,482) vẫn đang giảm.
- [Chương 5](05_preprocessing_text.ipynb): gán nhãn từ loại cho lemmatization mất khoảng 95 giây mà không đem lại F1 cao hơn.
- [Chương 3](03_encoding_selection_tabular.ipynb): SMOTENC chậm hơn `class_weight` khoảng ba lần (15,5 s so với 4,8 s) mà kết quả ngang nhau.

### Bài học 7. Các quyết định có chủ đích đi ngược mặc định

| Quyết định | Căn cứ | Chương |
|---|---|---|
| Giữ điểm `x/10` thành token thay vì xóa số | 605 / 4 và 24 / 794 review ở hai đầu thang điểm | [5](05_preprocessing_text.ipynb) |
| Giữ từ phủ định khi bỏ stop words | `no` có MI 0,01138, `n't` có MI 0,010034 | [5](05_preprocessing_text.ipynb) |
| Không stemming, không lemmatization | Không biến thể nào hơn `none` ở bất kỳ fold nào | [5](05_preprocessing_text.ipynb) |
| Chặn giá trị thay vì xóa ngoại lai | 97,64% dòng `capital-gain` vượt ngưỡng là `>50K` | [2](02_preprocessing_tabular.ipynb) |
| Min-Max thay vì Quantile cho `capital-*` (ngược gợi ý chương 1) | F1 0,5211 so với 0,4907 | [2](02_preprocessing_tabular.ipynb) |
| Điền `"Unknown"` thay vì mode cho `workclass`, `occupation` | 9,45% so với 24,80% dòng `>50K` | [2](02_preprocessing_tabular.ipynb) |
| `class_weight="balanced"` dù baseline có F1-macro cao hơn | Mục tiêu là F1 lớp `>50K` (0,6765 so với 0,6654) | [3](03_encoding_selection_tabular.ipynb) |

### Bài học 8. Đọc chênh lệch so với độ lệch chuẩn giữa các fold

Nhiều "khác biệt" trong đồ án nằm trong nhiễu và được báo cáo như vậy: Binary so với One-Hot `drop="first"` (0,0013, độ lệch chuẩn 0,003 đến 0,004); 9 so với 13 thuộc tính (0,0022, độ lệch chuẩn 0,0048); `nltk` so với `nltk_keep_negation` (+0,0005); bốn cách tái cân bằng (khoảng 0,002). Ngược lại, khi hiệu số lớn hơn nhiều lần độ lệch chuẩn và cùng dấu ở mọi fold (bỏ stop words cho Naive Bayes: +0,016, dương ở cả 5 fold; stemming: âm ở cả 5 fold), kết luận mới được phát biểu mạnh. Số F1 chọn được sau khi thử nhiều cấu hình trên cùng các fold (0,5211) cũng được ghi là hơi lạc quan.

## 5. So sánh hai loại dữ liệu

| Khía cạnh | Dữ liệu bảng (Adult) | Dữ liệu văn bản (IMDB) |
|---|---|---|
| Nguồn "nhiễu" chính | Giá trị thiếu (5,71% ở `workclass`), ngoại lai (6,54% dòng bị chặn), thang đo khác nhau ($10^{9}$ lần chênh phương sai) | HTML và dấu câu dính vào từ (từ vựng giảm 71,62% sau chuẩn hóa), đuôi dài từ hiếm (38,3% hapax) |
| Việc tiền xử lý đầu tiên | EDA để biết cơ chế thiếu và hình dạng phân phối | Chuẩn hóa chuỗi rồi tách từ |
| Biến thành số | Mã hóa biến phân loại: One-Hot, Binary, Target... (13 → 49 cột) | Vector hóa: BoW, TF-IDF, Word2Vec (100 đến 4,7 triệu chiều) |
| Độ thưa | Thấp (ma trận mã hóa 49 cột) | Gần tuyệt đối (99,862% đến 99,993%) |
| Giảm số đặc trưng | Chọn đặc trưng, PCA (9 thuộc tính đủ; PCA cần 35 thành phần) | Stop words (bỏ 47,52% lượt từ), `min_df` (bỏ hapax), stemming (không giúp ích) |
| Quyết định bằng số | F1 5-fold, RMSE, VIF | F1-macro 5-fold, collision rate, MI, OOV |
| Mất cân bằng lớp | Có (76,07% / 23,93%), cần chọn thước đo và cách xử lý | Không (50,08% `pos`) |
| Lớp biến đổi "không học gì từ dữ liệu" | Ít: gần như mọi bước (điền khuyết, chặn, chuẩn hóa, mã hóa) có tham số học từ train | Nhiều: pipeline chuẩn hóa 6 bước là hàm thuần; chỉ từ vựng, IDF, Word2Vec cần fit |
| Rủi ro rò rỉ lớn nhất | Tái cân bằng và chọn đặc trưng trước khi chia fold | Review trùng giữa train và test; fit từ vựng hoặc IDF trên cả test |
| Hệ quả của việc "cắt bớt" | Mất cột là mất thông tin có tên gọi, nên giải thích được | Mất từ là mất tín hiệu ẩn (`no`, `?`, điểm `x/10`), khó thấy hơn |

Điểm chung: cả hai đều chịu phân phối đuôi dài (`capital-gain` lệch 12,233; Zipf ở văn bản) và cả hai đều có cấu trúc lớn nhất không trùng với nhãn (bài học 4). Điểm khác chính: ở dữ liệu bảng mỗi cột có tên và ý nghĩa nên quyết định có thể dựa vào lập luận về dữ liệu (ví dụ "thiếu `workclass` là thông tin"); ở văn bản, đơn vị là từ nên mọi quyết định phải dựa vào đo đạc trên số lượng lớn.

## 6. Hạn chế và hướng phát triển

**Hạn chế về phương pháp đánh giá.**

- Phần bảng đánh giá bằng **một** mô hình (hồi quy logistic) và **một** lần chia train/test. Chênh lệch dưới độ lệch chuẩn giữa fold (khoảng 0,005) không nên được đọc như khác biệt thật. Với mô hình khác (ví dụ cây), thứ hạng đặc trưng (nhất là `fnlwgt`) có thể khác, và chuẩn hóa gần như không ảnh hưởng.
- Siêu tham số của mô hình chưa được tinh chỉnh; mỗi bước của pipeline cố định theo lựa chọn ở các chương trước, chưa tìm lại bằng tìm kiếm siêu tham số. Đổi ngưỡng quyết định thay vì tái cân bằng cũng chưa được thử.
- Chương 6 so 5 biểu diễn bằng cosine, silhouette và t-SNE chứ không bằng F1, nên chưa có chương nào so F1 giữa BoW và các mức n-gram.
- Số F1 của chuẩn hóa (0,5211) chọn sau khi so nhiều cấu hình trên cùng các fold nên hơi lạc quan.

**Hạn chế về dữ liệu và tính toán.**

- Chương 7 chạy trên tập con (8 000 train, 4 000 test), một mô hình pretrained, một cấu hình (`C = 1,0`, `k = 2`), và Sentence Transformer chỉ đọc 256 token đầu (41,4% review bị cắt). Fine-tune trên IMDB có thể thu hẹp khoảng cách F1 nhưng nằm ngoài phạm vi.
- Test của IMDB là các phim khác với train, nên điểm test thấp hơn điểm CV khoảng 0,035 ở mọi biến thể Naive Bayes (ví dụ 0,8456 so với 0,8114). Khoảng cách này không đến từ tiền xử lý (nó giống nhau ở cả ba biến thể) nhưng nghĩa là số CV là lạc quan so với dữ liệu mới.
- Word2Vec chỉ huấn luyện 3 epoch và loss vẫn đang giảm; vector của từ hiếm còn nhiễu (`actor` có láng giềng `acquits`, `chameleon`).
- Các kết luận ở mục 3 đúng cho phân loại cảm xúc trên IMDB; kết luận về stemming hay stop words có thể khác với tác vụ khác (truy hồi thông tin, nhận diện tác giả).

**Hạn chế do lựa chọn có chủ đích.**

- Bước chuẩn hóa văn bản xóa dấu `?` và `!`. Dấu `?` mang tín hiệu: 37,71% review `neg` có `?` so với 21,40% `pos`. Quyết định này giữ để mọi bước sau xử lý văn bản đồng nhất; một pipeline thay thế có thể giữ `?` thành token riêng.
- Capping `capital-gain` ở 15 024 làm mất khác biệt giữa lãi vốn rất cao và cực cao (chấp nhận được vì 97,64% dòng trên ngưỡng là `>50K`).
- `class_weight="balanced"` là lựa chọn theo mục tiêu F1 lớp `>50K`; nếu mục tiêu là precision hoặc F1-macro, baseline tốt hơn (0,7320 so với 0,5737 và 0,7857 so với 0,7717).
- Cơ chế thiếu của `workclass` và `occupation` được giả định là MAR; dữ liệu quan sát không phân biệt được MAR với MNAR.

**Hướng phát triển.** Thử thêm mô hình cây và mô hình khác cho phần bảng để kiểm tra độ bền của lựa chọn chuẩn hóa và đặc trưng; so F1 giữa các mức n-gram và `min_df`; đổi ngưỡng quyết định thay vì tái cân bằng; giữ `?` thành token; chạy Sentence Transformer trên toàn bộ dữ liệu hoặc fine-tune.

## 7. Kết luận

Đồ án khảo sát tiền xử lý trên hai dạng dữ liệu bằng cùng một cách làm: mỗi kỹ thuật được chạy thật, đo bằng số liệu trên cùng điều kiện, rồi mới chọn. Ở dữ liệu bảng, các lựa chọn có tác động lớn nhất là xử lý đúng cơ chế thiếu (`"Unknown"` thay cho mode), chặn thay vì xóa ngoại lai, mã hóa phân loại bằng One-Hot kết hợp Binary (49 cột), và chọn thước đo phù hợp với mất cân bằng lớp. Pipeline cuối đạt F1 0,6765 (recall 0,8242) với `class_weight="balanced"`, và baseline vẫn thắng ở F1-macro và precision. Ở dữ liệu văn bản, chuẩn hóa là bước thu gọn từ vựng lớn nhất (71,62%), trong khi stemming và lemmatization không giúp ích và biểu diễn "hiểu ngữ nghĩa" thua TF-IDF (0,7995 so với 0,8757). Bài học chung là xử lý nhiều hơn chưa chắc tốt hơn, p-value trên tập lớn gần như vô nghĩa nếu thiếu độ lớn hiệu ứng, và mọi bước học từ dữ liệu phải nằm sau ranh giới train/test. Các kết luận bị giới hạn bởi việc đánh giá bằng ít mô hình, chưa tinh chỉnh siêu tham số, chương 7 chạy trên tập con, và quyết định xóa `?` có chủ đích.

## 8. Tài liệu tham khảo

Chỉ liệt kê những tài liệu có thật được dùng trong đồ án; ở các mục không chắc chi tiết xuất bản, thông tin đã được rút gọn.

**Dữ liệu và công cụ**

1. Kohavi, R. (1996). *Scaling up the accuracy of Naive-Bayes classifiers: a decision-tree hybrid.* KDD-96. (Nguồn gốc tập Adult trên UCI Machine Learning Repository.)
2. Adult Census Income, bản dùng trong đồ án: Hugging Face, `cestwc/census-income`.
3. Maas, A. L., Daly, R. E., Pham, P. T., Huang, D., Ng, A. Y., Potts, C. (2011). *Learning Word Vectors for Sentiment Analysis.* ACL 2011. (Tập IMDB; bản dùng trong đồ án: Hugging Face, `stanfordnlp/imdb`.)
4. Pedregosa, F. và cộng sự (2011). *Scikit-learn: Machine Learning in Python.* Journal of Machine Learning Research 12, 2825–2830.
5. Lemaître, G., Nogueira, F., Aridas, C. K. (2017). *Imbalanced-learn: A Python Toolbox to Tackle the Curse of Imbalanced Datasets in Machine Learning.* Journal of Machine Learning Research 18(17).
6. Bird, S., Klein, E., Loper, E. (2009). *Natural Language Processing with Python.* O'Reilly Media. (NLTK.)

**Phương pháp**

7. Little, R. J. A. (1988). *A test of missing completely at random for multivariate data with missing values.* Journal of the American Statistical Association 83(404), 1198–1202.
8. van Buuren, S., Groothuis-Oudshoorn, K. (2011). *mice: Multivariate Imputation by Chained Equations in R.* Journal of Statistical Software 45(3).
9. Liu, F. T., Ting, K. M., Zhou, Z.-H. (2008). *Isolation Forest.* IEEE International Conference on Data Mining (ICDM) 2008.
10. Breunig, M. M., Kriegel, H.-P., Ng, R. T., Sander, J. (2000). *LOF: Identifying Density-Based Local Outliers.* ACM SIGMOD 2000.
11. Ester, M., Kriegel, H.-P., Sander, J., Xu, X. (1996). *A density-based algorithm for discovering clusters in large spatial databases with noise.* KDD-96.
12. Chawla, N. V., Bowyer, K. W., Hall, L. O., Kegelmeyer, W. P. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* Journal of Artificial Intelligence Research 16, 321–357.
13. He, H., Bai, Y., Garcia, E. A., Li, S. (2008). *ADASYN: Adaptive Synthetic Sampling Approach for Imbalanced Learning.* IEEE International Joint Conference on Neural Networks (IJCNN) 2008.
14. van der Maaten, L., Hinton, G. (2008). *Visualizing Data using t-SNE.* Journal of Machine Learning Research 9, 2579–2605.
15. Porter, M. F. (1980). *An algorithm for suffix stripping.* Program 14(3).
16. Mikolov, T., Chen, K., Corrado, G., Dean, J. (2013). *Efficient Estimation of Word Representations in Vector Space.* arXiv:1301.3781.
17. Sennrich, R., Haddow, B., Birch, A. (2016). *Neural Machine Translation of Rare Words with Subword Units.* ACL 2016.
18. Reimers, N., Gurevych, I. (2019). *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks.* EMNLP-IJCNLP 2019.
