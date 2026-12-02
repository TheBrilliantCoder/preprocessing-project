# 12. Mất cân bằng lớp

Tài liệu cho [bước 09](../plans/09_mat-can-bang.md). Phần cài đặt nằm trong `book/03_encoding_selection_tabular.ipynb` (mục "4. [Nâng cao] Mất cân bằng lớp").

Câu hỏi của file: **Adult có 76% người thu nhập `<=50K` và 24% người `>50K`. Mô hình có bị lệch về lớp đông không, các cách "tái cân bằng" làm gì với dữ liệu, và vì sao chỉ được làm trên tập huấn luyện?**

Kiến thức nền (không giải thích lại):

- Chia phân tầng (stratified), rò rỉ dữ liệu (data leakage), `fit` chỉ trên train: [file 01](01_chia-du-lieu.md).
- k-NN, k láng giềng, khoảng cách Euclid: [file 06](06_dien-khuyet.md).
- Cross-validation k-fold, `StratifiedKFold`, `Pipeline`, confusion matrix (TP/FP/FN/TN), precision, recall, F1, accuracy: [file 08](08_chuan-hoa.md).
- One-Hot, ma trận thưa: [file 09](09_ma-hoa.md). Mô hình đang dùng (9 thuộc tính chọn ở bước 07): [file 10](10_lua-chon-dac-trung.md).

Thứ tự đọc: mất cân bằng và bẫy accuracy → các chỉ số (precision/recall/F1-macro, ROC/AUC, ngưỡng) → Random Under-sampling → SMOTE và SMOTENC → ADASYN → `class_weight` → vì sao chỉ resample trong fold huấn luyện → bảng so sánh.

**Về số liệu.** Mỗi mục có **ví dụ nhỏ tính tay** (ghi rõ là giả định) để hiểu công thức, và mục "**Trên Adult**" lấy số thật từ `book/03_encoding_selection_tabular.ipynb` (mục "4. [Nâng cao] Mất cân bằng lớp") và nhật ký trong [plan 09](../plans/09_mat-can-bang.md). Mô hình: `LogisticRegression` trên 9 thuộc tính của bước 07 (5 cột số, 4 cột phân loại). Các biến tương ứng: `imbalance_results`, `smote_fractional_share`, `leaky_resampling_check`, `imbalance_recommendation`. Mục 8 có bảng kết quả đầy đủ của 6 cấu hình. Mọi chỉ số "test" tính trên tập test **chưa tái cân bằng** (9 769 dòng).

---

## 1. Mất cân bằng lớp và bẫy accuracy

### Vấn đề đặt ra

Nhãn `income` của Adult không chia đều: cứ 100 người thì khoảng 76 người `<=50K` và 24 người `>50K`. Đó là **mất cân bằng lớp** (class imbalance, nhắc ở [file 01](01_chia-du-lieu.md)). Gọi lớp đông là **lớp đa số** (majority, `<=50K`) và lớp ít là **lớp thiểu số** (minority, `>50K`). **Tỉ số mất cân bằng** = số dòng lớp đa số / số dòng lớp thiểu số, ở đây $76.07 / 23.93 \approx 3.2$.

Hậu quả: mô hình học để giảm sai số **trung bình trên mọi dòng**, nên lớp đa số chiếm phần lớn sai số và "được ưu tiên". Mô hình có thể đạt điểm cao mà gần như bỏ qua lớp thiểu số.

### Ví dụ tính tay: accuracy đánh lừa

1000 người theo đúng tỉ lệ Adult: 760 người `<=50K`, 240 người `>50K`. Một "mô hình ngốc" luôn đoán `<=50K`:

- Đoán đúng 760 người, accuracy = 760/1000 = **76%**. Nghe không tệ.
- Với lớp `>50K`: TP = 0, FN = 240, recall = 0/240 = **0**, F1 = **0**. Mô hình không tìm ra ai cả.

Accuracy bằng đúng tỉ lệ lớp đa số, nên nó không cho biết mô hình có thực sự phân biệt được hai lớp hay không. Vì vậy với dữ liệu lệch lớp phải nhìn **precision, recall, F1 của lớp thiểu số**, không chỉ accuracy.

### Trên Adult

| | Train | Test |
|---|---|---|
| `<=50K` (đa số) | 29 724 | 7 431 |
| `>50K` (thiểu số) | 9 349 | 2 338 |
| Tỉ số mất cân bằng | 3.179 : 1 | 3.178 : 1 |

Nhờ chia phân tầng ([file 01](01_chia-du-lieu.md)), tỉ lệ train và test gần như y hệt. "Mô hình ngốc" luôn đoán `<=50K` đạt **accuracy 0.7607 trên test** với recall của `>50K` bằng 0: ví dụ thật cho bẫy accuracy.

### Mất cân bằng 3.2 : 1 là nặng hay nhẹ?

**Vừa phải**, không cực đoan (bài toán gian lận thẻ có thể 1000 : 1). Đừng mặc định là phải tái cân bằng: ở mức này mô hình thường vẫn học được lớp thiểu số, và có thể tái cân bằng chỉ đổi cán cân precision/recall chứ không giúp mô hình "giỏi hơn" (xem mục 2.3).

### Câu hỏi vấn đáp

**Vì sao không dùng accuracy khi dữ liệu lệch lớp?**
Mô hình luôn đoán lớp đa số đã đạt accuracy bằng tỉ lệ lớp đó (76% ở Adult) mà recall của lớp thiểu số bằng 0. Accuracy che mất lỗi trên lớp mình quan tâm.

**Adult mất cân bằng bao nhiêu?**
Khoảng 76/24, tức 3.2 : 1. Vừa phải, nên kết quả tái cân bằng được diễn giải theo mức này.

---

## 2. Các chỉ số đánh giá khi lệch lớp

Precision, recall, F1 đã định nghĩa ở [file 08](08_chuan-hoa.md) mục 9.4. Ở đây bổ sung ba thứ: **bản macro**, **ROC/AUC**, và **ngưỡng quyết định**.

### 2.1. Precision, recall, F1 cho từng lớp và F1-macro

Công thức (gọi lớp đang xét là "dương", lớp còn lại là "âm"):

$$\text{Precision} = \frac{TP}{TP+FP},\qquad \text{Recall} = \frac{TP}{TP+FN},\qquad F_1 = \frac{2\cdot \text{Precision}\cdot \text{Recall}}{\text{Precision}+\text{Recall}}$$

Có thể tính các chỉ số này cho **lớp `>50K`** (coi `>50K` là dương) và cho **lớp `<=50K`** (coi `<=50K` là dương, đổi vai). **F1-macro** là trung bình cộng hai F1 đó, mỗi lớp **nặng bằng nhau** bất kể đông hay ít:

$$F_1^{\text{macro}} = \frac{F_1^{(\le 50K)} + F_1^{(>50K)}}{2}$$

(Ngược lại, "micro" gộp mọi dòng rồi tính một lần, nên lớp đông lấn át. Với phân loại hai lớp, micro-F1 bằng accuracy, vì thế đề dùng macro.) Precision macro và recall macro cũng là trung bình cộng của hai lớp.

**Ví dụ tính tay (giả định).** 100 người: 75 `<=50K`, 25 `>50K`. Mô hình cho: TP = 15, FN = 10, FP = 5, TN = 70 (dương = `>50K`).

| | Precision | Recall | F1 |
|---|---|---|---|
| Lớp `>50K` (dương) | 15/20 = 0.750 | 15/25 = 0.600 | 2·0.75·0.6/1.35 = **0.667** |
| Lớp `<=50K` (đổi vai: TP = 70, FP = 10, FN = 5) | 70/80 = 0.875 | 70/75 = 0.933 | 2·0.875·0.933/1.808 = **0.903** |

F1-macro = (0.903 + 0.667)/2 = **0.785**, trong khi accuracy = 85/100 = **0.85**. F1-macro thấp hơn vì lớp thiểu số yếu hơn kéo nó xuống: đó chính là thông tin accuracy giấu đi.

**Kiểm lại với số Adult đã biết:** precision 0.7320 và recall 0.6099 cho F1 = 2·0.7320·0.6099 / (0.7320+0.6099) = **0.6654**, khớp con số F1 test ở bước 07. Lưu ý đó là F1 của **riêng lớp `>50K`**, **không phải** F1-macro. F1-macro của baseline là **0.7857**, cao hơn 0.6654 vì F1 của lớp `<=50K` rất cao. Khi so sánh nhớ nhìn đúng cột.

### 2.2. ROC và AUC

Hầu hết mô hình phân loại không trả thẳng nhãn mà trả một **xác suất** (hay điểm) $p$ = "khả năng người này là `>50K`". Nhãn có được bằng cách so $p$ với một **ngưỡng** (threshold), mặc định 0.5: $p \ge 0.5$ thì đoán `>50K`.

- **True Positive Rate (TPR)** = recall = $TP/(TP+FN)$: tỉ lệ người `>50K` thật được bắt.
- **False Positive Rate (FPR)** = $FP/(FP+TN)$: tỉ lệ người `<=50K` thật bị đoán nhầm là `>50K`.

**Đường ROC** (Receiver Operating Characteristic) vẽ TPR theo FPR khi **quét ngưỡng** từ 1 xuống 0. Hạ ngưỡng thì bắt thêm người dương (TPR tăng) nhưng cũng báo nhầm thêm (FPR tăng), nên đường đi từ góc (0,0) đến (1,1). Đường chéo là đoán bừa; càng cong về góc trên-trái càng tốt.

**AUC** (Area Under the Curve) là diện tích dưới đường ROC, từ 0 đến 1; 0.5 là đoán bừa. Cách hiểu dễ nhớ: **AUC = xác suất một người `>50K` được chấm điểm cao hơn một người `<=50K`**, khi bốc ngẫu nhiên một người mỗi lớp. AUC đo khả năng **xếp hạng**, không nói gì về một ngưỡng cụ thể.

**Ví dụ tính tay (giả định).** 3 người `>50K` có điểm 0.9, 0.6, 0.4; 3 người `<=50K` có điểm 0.7, 0.3, 0.2. Có 3×3 = 9 cặp (dương, âm). Đếm cặp mà dương có điểm cao hơn: 0.9 thắng cả 3; 0.6 thắng 0.3 và 0.2 (thua 0.7); 0.4 thắng 0.3 và 0.2. Tổng 3+2+2 = 7 cặp, **AUC = 7/9 ≈ 0.78**.

### 2.3. Ngưỡng quyết định và điều cốt lõi: AUC không đổi theo ngưỡng

Với cùng 6 người ở trên, đổi ngưỡng:

| Ngưỡng | Đoán `>50K` | TP | FP | Precision | Recall |
|---|---|---|---|---|---|
| 0.5 | 0.9, 0.7, 0.6 | 2 | 1 | 2/3 = 0.67 | 2/3 = 0.67 |
| 0.35 | 0.9, 0.7, 0.6, 0.4 | 3 | 1 | 3/4 = 0.75 | 3/3 = 1.00 |

Hạ ngưỡng làm recall tăng (0.67 → 1.00), còn precision có thể giảm (ở ví dụ nhỏ này nó còn tăng, nhưng với dữ liệu thật, hạ ngưỡng thường kéo precision xuống). **Điểm số của mô hình không đổi, nên AUC (7/9) vẫn y nguyên.**

Đây là ý quan trọng nhất của bước này: **các cách tái cân bằng (RUS, SMOTE, ADASYN, `class_weight`) phần lớn là dịch chuyển điểm hoạt động trên đường ROC, không làm đường ROC cao lên nhiều.** Chúng làm mô hình "dễ tính hơn" với lớp thiểu số, tức tương tự hạ ngưỡng. Vì vậy:

- **Precision và recall thường đổi nhiều** (recall `>50K` tăng, precision giảm).
- **AUC-ROC thường đổi rất ít**, vì AUC không phụ thuộc ngưỡng.

**Trên Adult** (test, từ `imbalance_results`): AUC-ROC của 6 cấu hình nằm trong khoảng **0.9054 đến 0.9075**, chênh nhau chưa tới 0.003. Trong khi đó recall lớp `>50K` đi từ **0.610 (baseline)** lên **0.82 đến 0.87**, và precision rơi từ **0.732** xuống **0.54 đến 0.57**. Vậy: tái cân bằng đổi cán cân precision/recall, **không làm mô hình phân biệt hai lớp tốt hơn**. Mô hình đã xếp hạng gần như như cũ; các cách tái cân bằng chỉ làm nó đoán `>50K` dễ dãi hơn, giống hạ ngưỡng. (Notebook chưa chạy thí nghiệm đổi ngưỡng; nhận định này là suy luận từ AUC gần như không đổi.)

### 2.4. Đường precision-recall

Đường **precision-recall** (PR) cũng quét ngưỡng nhưng vẽ precision theo recall, chỉ nhìn vào lớp dương. Khi lớp dương hiếm, PR nhạy hơn ROC: ROC dùng FPR có mẫu số là cả lớp đa số rất đông nên FPR nhỏ trông "đẹp" dù có nhiều báo nhầm. Mốc đoán bừa của PR là một đường ngang ở **tỉ lệ lớp dương** (≈ 0.24 ở Adult), không phải 0.5. Đồ án vẽ cả hai để thấy các cấu hình nằm gần như chồng lên nhau, dịch dọc theo đường chứ không nhảy sang đường cao hơn.

### Câu hỏi vấn đáp

**F1-macro khác F1 của lớp `>50K` thế nào?**
F1 lớp `>50K` chỉ xét lớp thiểu số. F1-macro lấy trung bình F1 của cả hai lớp với trọng số bằng nhau, nên phản ánh mô hình cả hai phía (nhưng lớp đa số thường có F1 cao nên F1-macro thường cao hơn F1 lớp thiểu số).

**AUC-ROC nghĩa là gì, vì sao nó không phụ thuộc ngưỡng?**
AUC là xác suất một người dương được chấm điểm cao hơn một người âm, chỉ phụ thuộc thứ tự điểm. Nó tính trên mọi ngưỡng cùng lúc nên không gắn với ngưỡng nào.

**Vì sao tái cân bằng đổi precision/recall nhiều mà đổi AUC ít?**
Tái cân bằng chủ yếu làm mô hình nghiêng về đoán lớp thiểu số nhiều hơn, giống hạ ngưỡng: đổi điểm hoạt động trên đường ROC. Thứ tự xếp hạng người dương/âm thay đổi ít, nên AUC gần như giữ nguyên.

---

## 3. Random Under-sampling (RUS)

### Vấn đề đặt ra

Muốn hai lớp có số dòng bằng nhau để mô hình không bị lớp đông lấn át khi huấn luyện.

### Nó làm gì

**Bỏ ngẫu nhiên** dòng của lớp đa số cho đến khi số dòng bằng lớp thiểu số (hoặc theo tỉ lệ đặt trước). Lớp thiểu số giữ nguyên. Trong `imblearn`: `RandomUnderSampler(random_state=...)`.

**Ví dụ tính tay.** Tập huấn luyện 1000 dòng: 760 `<=50K`, 240 `>50K`. RUS giữ ngẫu nhiên 240 trong 760 dòng `<=50K`, còn 480 dòng, tỉ lệ 50/50. Đã **vứt 520 dòng** (hơn nửa dữ liệu).

### Ưu điểm và nhược điểm

- Ưu: đơn giản, **nhanh nhất** (còn ít dòng nên huấn luyện cũng nhanh hơn), không tạo dòng giả, dữ liệu còn nguyên là dữ liệu thật, hợp mọi kiểu cột (số, phân loại).
- Nhược: **mất thông tin** của lớp đa số (520 dòng ở ví dụ). Kết quả hơi **phụ thuộc may rủi** dòng nào bị bỏ, nên `random_state` cố định. Với dữ liệu nhỏ, bỏ nhiều có thể làm mô hình kém đi.
- Với Adult (khoảng 31 nghìn dòng train mỗi fold), bỏ đi vẫn còn hàng chục nghìn dòng nên mất mát vừa phải.

### Trên Adult

RUS: precision `>50K` **0.573** (baseline 0.732), recall **0.821** (baseline 0.610), F1 `>50K` 0.675, F1-macro 0.771, AUC 0.9072. Đúng như dự đoán: mô hình thấy hai lớp bằng nhau nên đoán `>50K` dễ dàng hơn. Chạy nhanh (4.8 s cho 5-fold CV + fit cuối, gần baseline 5.1 s).

### Câu hỏi vấn đáp

**RUS có tạo dữ liệu mới không?**
Không. Nó chỉ bỏ bớt dòng lớp đa số. Điều này khác SMOTE và ADASYN, vốn tạo dòng tổng hợp.

---

## 4. SMOTE và SMOTENC

### Vấn đề đặt ra

Với lớp thiểu số, thay vì bỏ dòng lớp đa số (mất thông tin), có thể **bổ sung** dòng lớp thiểu số. Nhân bản y nguyên (random over-sampling) làm mô hình học thuộc đúng các dòng đó (overfit). SMOTE tạo dòng **mới, gần giống** thay vì sao chép.

### SMOTE: nó làm gì

**SMOTE** (Synthetic Minority Over-sampling Technique) sinh dòng giả của lớp thiểu số bằng **nội suy** (lấy điểm nằm giữa hai điểm thật). Với mỗi dòng thiểu số cần dùng làm gốc:

1. Chọn $x_i$ là một dòng thiểu số.
2. Tìm $k$ láng giềng gần nhất của $x_i$ **trong lớp thiểu số** (k-NN, [file 06](06_dien-khuyet.md); mặc định $k=5$), chọn ngẫu nhiên một láng giềng $x_{nn}$.
3. Tạo điểm mới:

$$x_{\text{new}} = x_i + \lambda\,(x_{nn} - x_i),\qquad \lambda \sim U(0,1)$$

Ký hiệu: $x_i$ là điểm gốc, $x_{nn}$ là láng giềng được chọn, $\lambda$ là số ngẫu nhiên trong $(0,1)$ cho biết điểm mới nằm cách $x_i$ bao xa dọc đoạn thẳng nối hai điểm. Lặp đến khi số dòng thiểu số bằng đa số.

**Ví dụ tính tay.** Hai người `>50K` đã chuẩn hóa về cùng thang: $x_i = (\text{age}=30,\ \text{hours}=40)$ và $x_{nn} = (50,\ 50)$. Với $\lambda = 0.3$: $x_{\text{new}} = (30 + 0.3\cdot 20,\ 40 + 0.3\cdot 10) = (36,\ 43)$: một người "30–50 tuổi, làm 40–50 giờ/tuần" mới, nằm trên đoạn nối hai người thật.

### Vì sao SMOTE thường không hợp với Adult

SMOTE nội suy **số thực**. Adult có nhiều cột phân loại. Sau One-Hot ([file 09](09_ma-hoa.md)), mỗi cột phân loại thành các cột 0/1. Nội suy trên cột 0/1 cho giá trị **lẻ** vô nghĩa.

**Ví dụ.** $x_i$ có `marital-status_Married-civ-spouse = 1`, $x_{nn}$ có giá trị 0. Với $\lambda = 0.3$: $1 + 0.3\,(0-1) = 0.7$. Người mới "đã kết hôn 0.7": không có nghĩa. Đồ án đếm tỉ lệ ô không phải 0/1 trong các cột One-Hot của dữ liệu sinh ra (biến `smote_fractional_share`).

**Trên Adult:** SMOTE sinh 20 375 dòng, 32 cột One-Hot. Chỉ **0.19%** ô không phải 0/1, nhưng **4.76%** dòng sinh ra có ít nhất một ô lẻ (ví dụ một dòng có `marital-status_Never-married = 0.019`). Con số **nhỏ hơn dự đoán ban đầu**, vì láng giềng của một dòng thiểu số thường **cùng giá trị** ở cột phân loại (cùng 1 hoặc cùng 0), nên nội suy giữ nguyên 0/1. Vấn đề có thật nhưng không lớn trên tập này. SMOTENC vẫn đúng hơn **về nguyên tắc** vì không bao giờ sinh giá trị lẻ.

Ngoài ra, khi tính khoảng cách tìm láng giềng, các cột One-Hot (0/1) và cột số (đã chuẩn hóa) bị trộn lẫn mà không có nguyên tắc.

### SMOTENC: SMOTE cho dữ liệu hỗn hợp

**SMOTENC** (SMOTE for Nominal and Continuous) xử lý cột số và cột phân loại **khác nhau**, và chạy trên dữ liệu **trước One-Hot** (cột phân loại còn là nhãn chữ hoặc mã nguyên):

- **Cột số**: nội suy như SMOTE.
- **Cột phân loại**: lấy **giá trị xuất hiện nhiều nhất** (đa số phiếu) trong $k$ láng giềng của điểm gốc, nên luôn là một giá trị có thật, không bao giờ "0.7".
- **Khoảng cách** khi tìm láng giềng: khoảng cách Euclid trên các cột số, cộng thêm một hình phạt cố định cho **mỗi cột phân loại khác nhau** (hình phạt = trung vị độ lệch chuẩn của các cột số). Hai điểm khác nhiều cột phân loại thì bị coi là xa nhau.

**Ví dụ tính tay.** Điểm gốc có `occupation = Sales`. 5 láng giềng thiểu số có `occupation` lần lượt: Sales, Sales, Exec-managerial, Sales, Prof-specialty. "Sales" xuất hiện 3/5, nên dòng sinh ra có `occupation = Sales`. Cột `age` nội suy như ví dụ trên.

**Vì sao chuẩn hóa cột số trước SMOTENC?** Vì SMOTENC tìm láng giềng bằng khoảng cách. Không chuẩn hóa thì `capital-gain` (đến 99999) át hẳn `age` (17–90) khi tính khoảng cách ([file 08](08_chuan-hoa.md)). Sau SMOTENC mới One-Hot, để mô hình nhận được ma trận toàn số.

### Ưu điểm và nhược điểm

- Ưu: không vứt dữ liệu; điểm mới đa dạng hơn bản sao; SMOTENC tạo dòng hợp lệ cho dữ liệu hỗn hợp.
- Nhược: tốn hơn RUS (tìm láng giềng trên cả ~31 nghìn dòng mỗi fold); nội suy giả định không gian giữa hai điểm thiểu số cũng là vùng thiểu số, nên có thể sinh điểm **ở vùng lẫn** với lớp đa số hoặc khuếch đại nhiễu; SMOTE thường cho giá trị lẻ trên One-Hot.

### Trên Adult

SMOTENC: precision `>50K` **0.575**, recall **0.823**, F1 `>50K` 0.677, F1-macro 0.772, AUC 0.9054 (thấp nhất trong 6 cấu hình nhưng chỉ kém baseline 0.002). SMOTE thường trên ma trận One-Hot cho kết quả rất gần: precision 0.570, recall 0.826, F1-macro 0.770, AUC 0.9068. Hai cách **không khác nhau đáng kể** về chỉ số. Chi phí: SMOTENC chạy **14.6 s**, chậm nhất (SMOTE thường 6.7 s).

### So sánh với RUS (mục 3)

Cùng giải quyết mất cân bằng bằng cách **thay đổi dữ liệu huấn luyện**: RUS **bỏ** dòng đa số, SMOTE(NC) **thêm** dòng thiểu số tổng hợp. RUS không đưa dữ liệu giả vào nhưng mất thông tin; SMOTE(NC) giữ hết thông tin nhưng thêm dữ liệu giả và chậm hơn.

### Câu hỏi vấn đáp

**SMOTE khác nhân bản dòng thiểu số ở đâu?**
Nhân bản sao chép y nguyên (dễ overfit vào đúng các dòng ấy). SMOTE tạo điểm mới nằm trên đoạn thẳng giữa một dòng thiểu số và một láng giềng của nó, nên điểm mới gần giống nhưng không trùng.

**Vì sao dùng SMOTENC chứ không SMOTE thường cho Adult?**
Adult có cột phân loại. Sau One-Hot, SMOTE thường nội suy ra giá trị lẻ như 0.7 cho cột 0/1, vô nghĩa. SMOTENC chạy trước One-Hot và chọn giá trị phân loại theo đa số phiếu của láng giềng, nên luôn hợp lệ.

---

## 5. ADASYN

### Vấn đề đặt ra

SMOTE sinh số điểm giả **như nhau** quanh mỗi dòng thiểu số, kể cả những dòng nằm sâu trong vùng thiểu số (dễ phân loại). Nhưng phần khó học nằm ở **ranh giới** giữa hai lớp, nơi dòng thiểu số bị vây quanh bởi dòng đa số.

### Nó làm gì

**ADASYN** (Adaptive Synthetic sampling) sinh điểm theo kiểu SMOTE nhưng **dồn nhiều điểm hơn cho những dòng thiểu số khó học**:

1. Số điểm cần sinh tổng cộng: $G = (n_{\text{đa số}} - n_{\text{thiểu số}})\cdot\beta$, với $\beta=1$ nghĩa là cân bằng hoàn toàn.
2. Với mỗi dòng thiểu số $x_i$, lấy $k$ láng giềng (tìm trong **toàn bộ** dữ liệu, cả hai lớp) và đếm $\Delta_i$ là số láng giềng thuộc lớp đa số. Tính $r_i = \Delta_i / k$ (độ "khó").
3. Chuẩn hóa $\hat r_i = r_i / \sum_j r_j$. Dòng $x_i$ được sinh $g_i = \hat r_i \cdot G$ điểm mới, bằng công thức nội suy như SMOTE.

**Ví dụ tính tay.** Giả sử chỉ có hai dòng thiểu số, $k=5$, cần sinh $G = 100$ điểm. Dòng A có 4/5 láng giềng là đa số, $r_A = 0.8$. Dòng B có 1/5, $r_B = 0.2$. Tổng $r = 1.0$, nên $\hat r_A = 0.8$, $\hat r_B = 0.2$: A sinh **80** điểm, B sinh **20** điểm. A nằm ở vùng khó nên được "bù" nhiều hơn.

### Hạn chế với dữ liệu hỗn hợp

`imblearn.ADASYN` chỉ làm việc với **dữ liệu số**, không có phiên bản "NC" cho cột phân loại. Nên đồ án chạy nó trên **ma trận đã One-Hot** và chịu cùng vấn đề giá trị lẻ như SMOTE thường (mục 4).

### Ưu điểm và nhược điểm

- Ưu: tập trung vào vùng khó, có thể giúp mô hình ở ranh giới.
- Nhược: dồn điểm giả vào ranh giới, tức đúng chỗ **nhiễu và nhãn lẫn lộn** nhiều nhất, nên có thể khuếch đại nhiễu; không hợp dữ liệu có cột phân loại; có thể khó chạy nếu dòng thiểu số không có láng giềng đa số nào.

### So sánh với SMOTE (mục 4)

Cùng nội suy giữa dòng thiểu số và láng giềng. SMOTE phân bổ điểm giả **đều**; ADASYN phân bổ **theo độ khó** (số láng giềng đa số). SMOTE có bản NC cho cột phân loại, ADASYN thì không.

### Trên Adult

ADASYN (trên ma trận One-Hot): precision `>50K` **0.537** (thấp nhất), recall **0.869** (cao nhất), F1 `>50K` 0.663 (thấp hơn baseline 0.665), F1-macro **0.755** (thấp nhất), AUC 0.9055. Nhất quán với lý thuyết: dồn điểm giả vào vùng ranh giới làm mô hình đoán `>50K` hăng nhất, đánh đổi bằng nhiều báo nhầm nhất.

### Câu hỏi vấn đáp

**ADASYN khác SMOTE ở điểm nào?**
Cả hai nội suy giữa dòng thiểu số và láng giềng. SMOTE sinh số điểm bằng nhau quanh mỗi dòng; ADASYN sinh nhiều hơn quanh dòng có nhiều láng giềng thuộc lớp đa số (khó học).

---

## 6. `class_weight`

### Vấn đề đặt ra

Cả RUS lẫn SMOTE đều **sửa dữ liệu**. Có cách không đụng tới dữ liệu: sửa **cách mô hình tính sai số**.

### Nó làm gì

Đặt `class_weight="balanced"`. Khi huấn luyện, mỗi dòng của lớp $c$ được nhân với trọng số:

$$w_c = \frac{n}{K\cdot n_c}$$

Ký hiệu: $n$ là tổng số dòng, $K$ là số lớp (ở đây 2), $n_c$ là số dòng của lớp $c$. Lớp ít dòng có trọng số lớn, nên **sai sót trên lớp ít bị phạt nặng hơn** trong hàm mất mát.

**Ví dụ tính tay.** $n = 1000$ gồm 760 `<=50K` và 240 `>50K`:

- $w_{\le 50K} = 1000/(2\cdot 760) \approx 0.658$.
- $w_{>50K} = 1000/(2\cdot 240) \approx 2.083$.

Tỉ lệ $2.083/0.658 \approx 3.17$: đoán sai một người `>50K` bị phạt nặng gấp ~3.2 lần đoán sai một người `<=50K`, đúng bằng tỉ số mất cân bằng. Tổng "trọng lượng" hai lớp trở nên bằng nhau (760 × 0.658 = 240 × 2.083 = 500).

### Ưu điểm và nhược điểm

- Ưu: **không thêm, không bớt dòng**, chi phí gần bằng baseline, không có dòng giả nên không có vấn đề One-Hot, hợp mọi kiểu dữ liệu. Chỉ cần một tham số.
- Nhược: chỉ dùng được với mô hình hỗ trợ trọng số lớp (Logistic Regression thì có); không cho thông tin mới (không "học thêm" về lớp thiểu số, chỉ phạt nặng hơn). Tác dụng chủ yếu cũng là **dịch điểm hoạt động**, như hạ ngưỡng.

### So sánh với các cách trên

`class_weight` đạt hiệu ứng "coi trọng lớp thiểu số" **mà không biến đổi tập huấn luyện**, nên là mốc so sánh rẻ và an toàn nhất: nếu RUS hay SMOTE không hơn hẳn `class_weight`, chưa cần dùng chúng.

### Trên Adult

`class_weight="balanced"`: precision `>50K` **0.574**, recall **0.824**, F1 `>50K` 0.677, F1-macro 0.772, AUC 0.9071, tức **gần như trùng** RUS, SMOTENC, SMOTE về mọi chỉ số, nhưng chỉ tốn **3.6 s** (nhanh nhất) và không đụng tới dữ liệu.

### Câu hỏi vấn đáp

**`class_weight="balanced"` làm gì?**
Gán cho mỗi dòng trọng số tỉ lệ nghịch với số dòng của lớp nó, nên sai ở lớp thiểu số bị phạt nặng hơn. Dữ liệu không đổi.

---

## 7. Vì sao chỉ được resample trong fold huấn luyện

Đề bài hỏi: **vì sao không áp dụng resampling trước khi chia train/test?** Đây là một dạng **rò rỉ dữ liệu** ([file 01](01_chia-du-lieu.md)), với hai tác hại riêng.

### Tác hại 1: điểm giả sinh từ cùng một điểm gốc nằm ở cả hai phía

SMOTE tạo $x_{\text{new}}$ nằm giữa $x_i$ và $x_{nn}$. Nếu resample **trước khi chia**, chia ngẫu nhiên sẽ khiến $x_i$ rơi vào train còn $x_{\text{new}}$ (hoặc $x_{nn}$) rơi vào test, hoặc ngược lại. Mô hình đã thấy $x_i$ khi huấn luyện, rồi bị "kiểm tra" trên một điểm nằm ngay sát nó: gần như kiểm tra bằng đáp án, nên điểm cao ảo. Với RUS không có điểm giả, nhưng tác hại 2 vẫn còn.

### Tác hại 2: tập test không còn phản ánh thực tế

Ngoài đời, mô hình sẽ gặp dữ liệu **vẫn lệch 76/24**. Nếu resample cả tập test, nó thành 50/50 và các số precision, F1 trên đó **không còn là số mô hình sẽ đạt khi triển khai**. Precision đặc biệt bị ảnh hưởng, vì nó phụ thuộc trực tiếp vào tỉ lệ lớp.

### Quy tắc đúng

1. Chia train/test **trước** ([file 01](01_chia-du-lieu.md)), test giữ nguyên phân phối thật.
2. Resample chỉ trên **dữ liệu huấn luyện**. Khi cross-validation, resample chỉ trên **các fold huấn luyện**, còn fold kiểm tra vẫn nguyên. Cách làm tự nhiên: đặt bước resample vào `imblearn.pipeline.Pipeline` ([file 08](08_chuan-hoa.md) về `Pipeline`). Pipeline của `imblearn` chỉ áp bước resample khi `fit`, không áp khi `predict`/`transform`, nên đúng quy tắc tự động. (Pipeline của `sklearn` thường không cho phép bước resample, đó là lý do dùng bản của `imblearn`.)
3. Đánh giá cuối cùng trên **test chưa tái cân bằng**.

### Thí nghiệm cố tình sai trong bước 09

Notebook chạy một cấu hình **sai có chủ đích**: SMOTE trên toàn train **trước** CV (biến `leaky_resampling_check`). Khi đó mỗi fold kiểm tra chứa điểm giả sinh từ điểm gốc nằm trong fold huấn luyện, nên F1-macro CV là số quá lạc quan. Rồi so với F1-macro của **cùng mô hình** trên test thật.

**Trên Adult** (`leaky_resampling_check`):

| | F1-macro CV | F1-macro test (cùng mô hình) | Lệch |
|---|---|---|---|
| Sai: SMOTE trên toàn train **trước** CV | **0.8204** | 0.7698 | **0.0506** |
| Đúng: SMOTE trong Pipeline | 0.7735 | 0.7698 | 0.0037 |

Cấu hình đúng có CV gần như khớp test (0.7735 so với 0.7698), nên CV là ước lượng đáng tin. Cấu hình sai báo 0.8204, lạc quan hơn thực tế khoảng 0.05. **Lưu ý khi giải thích:** độ lệch 0.05 gồm **hai nguồn trộn lẫn**: (1) rò rỉ do điểm giả và điểm gốc ở hai phía; (2) fold kiểm tra của cấu hình sai cũng bị cân bằng 50/50, nên chỉ số trên đó không đại diện cho dữ liệu thật (tác hại 2). Notebook không tách riêng hai nguồn, nên đừng quy toàn bộ 0.05 cho rò rỉ.

### Câu hỏi vấn đáp

**Vì sao không SMOTE rồi mới chia train/test?**
Vì điểm giả sinh từ một điểm gốc có thể rơi vào test trong khi điểm gốc ở train: mô hình được kiểm tra trên thứ nó gần như đã thấy, điểm cao ảo. Thêm nữa, test bị đổi thành 50/50 nên không còn đại diện cho dữ liệu thực.

**Đặt SMOTE trong Pipeline giúp gì?**
Pipeline của `imblearn` chỉ áp SMOTE lên dữ liệu đang `fit` (fold huấn luyện), không áp lên fold kiểm tra hay test, nên không rò rỉ.

---

## 8. So sánh 5 cách (kèm baseline)

Mốc là **baseline** (không tái cân bằng). Bốn cách còn lại và `class_weight` so với nhau ở bảng dưới.

| | RUS | SMOTENC | ADASYN | `class_weight` |
|---|---|---|---|---|
| **Dữ liệu bị thay đổi thế nào** | Bỏ dòng đa số (thật) | Thêm dòng thiểu số tổng hợp | Thêm dòng thiểu số tổng hợp, dồn vào vùng khó | Không đổi, chỉ đổi trọng số sai số |
| **Rủi ro overfit / nhiễu** | Mất thông tin, kết quả phụ thuộc dòng bị bỏ | Điểm giả có thể rơi vào vùng lẫn lớp; nhẹ hơn nhân bản | Cao hơn SMOTE: khuếch đại nhiễu ở ranh giới | Thấp nhất (không có dòng giả) |
| **Chi phí** | Thấp nhất (ít dòng hơn, chạy nhanh) | Cao (tìm láng giềng, chậm nhất) | Cao (tương tự SMOTE) | Gần như bằng baseline |
| **Hợp dữ liệu hỗn hợp (số + phân loại)?** | Có | **Có** (SMOTENC trước One-Hot) | **Không** (chỉ số; chạy trên One-Hot sinh giá trị lẻ) | Có |

Hai cấu hình còn lại của bước 09 là **SMOTE thường trên ma trận One-Hot** (để minh họa giá trị lẻ, mục 4) và **cấu hình rò rỉ** (mục 7); chúng là bài học, không phải lựa chọn nên dùng.

Lưu ý thứ tự trong file này: RUS → SMOTE/SMOTENC → ADASYN → `class_weight`. Mỗi cách được so với cách trước đó **đã giới thiệu** (SMOTE với RUS, ADASYN với SMOTE, `class_weight` với tất cả).

### Kết quả thật của 6 cấu hình (test chưa tái cân bằng)

Prec, Recall, F1 là của lớp `>50K`.

| Cấu hình | Prec | Recall | F1 | F1-macro | AUC | Thời gian |
|---|---|---|---|---|---|---|
| baseline | 0.732 | 0.610 | 0.665 | **0.786** | **0.9075** | 5.1 s |
| `class_weight` | 0.574 | 0.824 | 0.677 | 0.772 | 0.9071 | 3.6 s |
| RUS | 0.573 | 0.821 | 0.675 | 0.771 | 0.9072 | 4.8 s |
| SMOTENC | 0.575 | 0.823 | 0.677 | 0.772 | 0.9054 | 14.6 s |
| SMOTE (đã One-Hot) | 0.570 | 0.826 | 0.675 | 0.770 | 0.9068 | 6.7 s |
| ADASYN (đã One-Hot) | 0.537 | 0.869 | 0.663 | 0.755 | 0.9055 | 10.1 s |

Đọc bảng:

- **AUC gần như không đổi** (0.905 đến 0.908): tái cân bằng chủ yếu dịch ngưỡng quyết định, không cải thiện khả năng phân biệt.
- **Precision và recall đổi mạnh**, theo đúng đánh đổi: recall tăng từ 0.61 lên 0.82 đến 0.87, precision giảm từ 0.73 xuống 0.54 đến 0.57.
- Bốn cách đầu (`class_weight`, RUS, SMOTENC, SMOTE) cho kết quả **gần như giống nhau**; ADASYN cực đoan nhất (recall cao nhất, precision và F1-macro thấp nhất).
- **F1-macro tốt nhất lại là baseline** (0.786), vì F1-macro đánh giá cả hai lớp và baseline đoán lớp đa số rất chính xác. F1 riêng của `>50K` thì tái cân bằng chỉ nhỉnh hơn một chút (0.675 đến 0.677 so với 0.665).

**Chọn cách nào?** Không có cách tốt tuyệt đối; phụ thuộc mục tiêu:

- Cần **bắt được nhiều người `>50K`** (recall cao, chấp nhận báo nhầm): chọn một cách tái cân bằng. Vì bốn cách đầu cho kết quả gần như nhau, chọn cách **rẻ và an toàn nhất**.
- Cần **precision cao hoặc F1-macro cao**: để nguyên **baseline**.
- **Khuyến nghị của notebook** (`imbalance_recommendation`): **`class_weight`**, vì recall và F1 ngang các cách resample, nhanh nhất (3.6 s), không đổi dữ liệu, không thể rò rỉ. Chọn baseline nếu ưu tiên F1-macro/precision.

### Câu hỏi vấn đáp tổng hợp

**Mất cân bằng 3 : 1 có nhất thiết phải tái cân bằng không?**
Không. Đây là mức vừa phải. Tái cân bằng chỉ đổi cán cân precision/recall (AUC gần như không đổi). Có cần hay không phụ thuộc bạn coi bỏ sót người `>50K` hay báo nhầm tệ hơn, và ngưỡng quyết định cũng làm được điều tương tự.

**Cách nào hợp nhất với dữ liệu hỗn hợp như Adult?**
Nếu muốn tạo dòng tổng hợp thì SMOTENC (xử lý riêng cột phân loại). Nếu không muốn đụng dữ liệu thì `class_weight`; RUS cũng hợp vì không tạo dòng giả. ADASYN và SMOTE thường không hợp vì sinh giá trị lẻ trên One-Hot.

**Vì sao đánh giá trên test chưa tái cân bằng?**
Test phải giống dữ liệu mô hình sẽ gặp ngoài đời (vẫn lệch 76/24). Resample test làm các chỉ số (nhất là precision) không còn đại diện cho thực tế, và có thể gây rò rỉ.

**Nếu tái cân bằng làm AUC gần như không đổi thì nó đã làm gì?**
Nó đổi điểm hoạt động trên đường ROC chứ không đổi đường ROC. Mô hình vẫn xếp hạng người `>50K` và `<=50K` gần như cũ, nhưng nghiêng về đoán `>50K` nhiều hơn (giống hạ ngưỡng): recall tăng từ 0.61 lên khoảng 0.82, precision giảm từ 0.73 xuống khoảng 0.57, AUC vẫn khoảng 0.907.

**Theo F1-macro thì baseline tốt nhất, sao lại khuyến nghị `class_weight`?**
Tùy mục tiêu. F1-macro ưu ái baseline (0.786 so với 0.772). Nhưng nếu bỏ sót người thu nhập cao là điều đắt giá, thì recall quan trọng hơn, và `class_weight` nâng recall từ 0.61 lên 0.82. Trong các cách nâng recall, `class_weight` rẻ nhất, không đổi dữ liệu, không thể rò rỉ. Nếu ưu tiên precision hay F1-macro thì chọn baseline.
