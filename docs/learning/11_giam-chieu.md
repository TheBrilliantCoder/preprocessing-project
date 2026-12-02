# 11. Giảm chiều: PCA, t-SNE

Tài liệu cho [bước 08](../plans/08_giam-chieu.md). Phần cài đặt nằm trong `book/03_encoding_selection_tabular.ipynb` (chương 3, mục "3. Giảm chiều").

Câu hỏi của file: **ma trận mã hóa có 49 cột; làm sao nén xuống vài cột (để vẽ lên mặt phẳng, hoặc để mô hình gọn hơn) mà vẫn giữ phần lớn thông tin, và nén như vậy khác "chọn đặc trưng" ở bước trước chỗ nào?**

Kiến thức nền (không giải thích lại):

- Phương sai, hiệp phương sai, ma trận hiệp phương sai: [file 05](05_kiem-dinh-co-che-thieu.md).
- Tương quan Pearson, đa cộng tuyến: [file 03](03_tuong-quan.md).
- Chuẩn hóa (Min-Max, Z-score, Quantile), vì sao mô hình dựa trên khoảng cách/phương sai cần chuẩn hóa; cross-validation, `Pipeline`, F1: [file 08](08_chuan-hoa.md).
- One-Hot, ma trận 49 cột: [file 09](09_ma-hoa.md).
- Chọn đặc trưng (filter/embedded/wrapper), đường F1 theo số đặc trưng: [file 10](10_lua-chon-dac-trung.md).
- Khoảng cách Euclid: [file 06](06_dien-khuyet.md). `fit` chỉ trên train: [file 01](01_chia-du-lieu.md).

Thứ tự đọc: vì sao giảm chiều → PCA (ý tưởng, công thức, vì sao phải chuẩn hóa) → t-SNE → silhouette → PCA so với t-SNE → PCA so với chọn đặc trưng → vì sao không làm UMAP → câu hỏi vấn đáp.

**Về số liệu.** Các ví dụ nhỏ dưới đây **tính tay** (số giả định, có ghi rõ). Số đã biết từ các bước trước: ma trận 49 cột từ 13 thuộc tính; F1 5-fold của 13 thuộc tính là **0.6645**; tập 9 thuộc tính chọn bằng Gradient Boosting có F1 **0.6620** ([file 10](10_lua-chon-dac-trung.md)). Các mục "**Trên Adult**" lấy số thật từ `book/03_encoding_selection_tabular.ipynb` (mục "3. Giảm chiều", train n = 39073) và nhật ký trong [plan 08](../plans/08_giam-chieu.md). Biến tương ứng: `pca_explained`, `pca_components_needed`, `pca_top_loadings`, `pca_curve`, `tsne_seconds`, `dimred_silhouette`.
---

## 1. Vì sao giảm chiều

### Vấn đề đặt ra

Ma trận của ta có **49 cột**. Hai rắc rối:

- **Không nhìn được.** Mắt người chỉ vẽ được 2–3 chiều. Muốn biết "hai nhóm thu nhập `<=50K` và `>50K` có tách nhau không" thì phải ép 49 chiều xuống 2.
- **Cột chồng chéo.** Nhiều cột mang thông tin lặp (VIF tới 34.4 ở [file 09](09_ma-hoa.md)). Mô hình phải xử lý nhiều cột hơn mức cần, và dễ học theo nhiễu.
- **Lời nguyền chiều cao** (*curse of dimensionality*): khi số chiều tăng, dữ liệu trải ra thưa thớt; khoảng cách giữa các điểm ngày càng giống nhau (điểm gần nhất và điểm xa nhất chênh không nhiều). Các phương pháp dựa trên khoảng cách (k-NN, [file 06](06_dien-khuyet.md)) kém hiệu quả dần.

**Giảm chiều** (*dimensionality reduction*) là biến mỗi bản ghi từ $d$ cột thành $k$ cột ($k < d$) sao cho giữ được phần "quan trọng" của cấu trúc dữ liệu. Có hai mục đích khác nhau, đừng lẫn:

| Mục đích | Cần | Phương pháp trong đồ án |
|---|---|---|
| Trực quan hóa (vẽ 2D) | Bức tranh dễ nhìn | PCA, t-SNE |
| Làm đầu vào cho mô hình | Phép biến đổi áp dụng được cho dữ liệu mới | PCA (t-SNE **không** dùng được, xem mục 3) |

---

## 2. PCA (Principal Component Analysis, phân tích thành phần chính)

### Vấn đề đặt ra

Nhiều cột di chuyển cùng nhau (ví dụ `marital-status_Married-civ-spouse` và `relationship_Husband`). Thông tin của hai cột ấy gần như chỉ là một. Nếu tìm được vài "trục mới" gom đúng hướng mà dữ liệu biến thiên nhiều nhất, ta bỏ được các trục ít biến thiên mà mất rất ít thông tin.

### Nó làm gì

**Ý tưởng:** tìm một hệ trục mới (xoay các trục cũ) sao cho:

1. Trục đầu tiên (**PC1**, principal component 1) là hướng mà dữ liệu có **phương sai lớn nhất**.
2. Trục thứ hai (**PC2**) là hướng phương sai lớn nhất trong số các hướng **vuông góc** với PC1. Cứ thế cho PC3, PC4...
3. Giữ $k$ trục đầu, bỏ các trục còn lại.

Vì sao "phương sai lớn" nghĩa là "nhiều thông tin"? Một cột mà mọi bản ghi gần như bằng nhau (phương sai ~ 0) không giúp phân biệt bản ghi nào. Hướng mà các điểm trải rộng nhất là hướng phân biệt chúng tốt nhất.

**Các bước:**

1. **Chuẩn hóa/căn giữa**: trừ trung bình từng cột (và, như mục 2.3, thường chia cho độ lệch chuẩn).
2. Tính **ma trận hiệp phương sai** $C$ ($d \times d$) của các cột ([file 05](05_kiem-dinh-co-che-thieu.md)).
3. Tìm **trị riêng** (*eigenvalue*) $\lambda_1 \ge \lambda_2 \ge \dots \ge \lambda_d$ và **vector riêng** (*eigenvector*) tương ứng $v_1, \dots, v_d$ của $C$.
4. Mỗi vector riêng $v_j$ là một **thành phần chính** (hướng của trục mới). Trị riêng $\lambda_j$ **chính là phương sai** của dữ liệu dọc theo trục đó.
5. **Điểm** (score) của bản ghi $x$ trên PC$j$ là tích vô hướng $z_j = v_j^\top (x - \bar{x})$. Ma trận điểm $Z$ là dữ liệu mới, $k$ cột.

**Trực giác về trị riêng/vector riêng** (đủ cho vấn đáp): nhân ma trận $C$ với một vector thì thường vừa xoay vừa kéo giãn nó. Vector riêng là hướng đặc biệt mà $C$ **chỉ kéo giãn, không xoay**; trị riêng là hệ số kéo giãn. Với ma trận hiệp phương sai, hướng bị kéo giãn nhiều nhất chính là hướng dữ liệu trải rộng nhất.

**Tỉ lệ phương sai giải thích** (*explained variance ratio*):

$$\text{EVR}_j = \frac{\lambda_j}{\lambda_1 + \lambda_2 + \dots + \lambda_d}$$

- $\lambda_j$: phương sai dọc trục PC$j$.
- Mẫu số: tổng phương sai của mọi trục = tổng phương sai của mọi cột gốc (PCA chỉ xoay, không làm mất tổng).
- $\text{EVR}_j$: PC$j$ giữ được bao nhiêu phần trăm tổng phương sai. Tích lũy $\text{EVR}_1 + \dots + \text{EVR}_k$ cho biết giữ $k$ thành phần thì còn bao nhiêu phần trăm.

**Scree plot**: biểu đồ cột $\text{EVR}_j$ theo $j$ (thường giảm nhanh rồi phẳng dần), kèm đường **phương sai tích lũy**. Cách đọc: chọn $k$ nhỏ nhất để tích lũy đạt ngưỡng (90%, 95%, 99%), hoặc tìm "khuỷu" nơi đồ thị chuyển từ dốc sang phẳng. Notebook lưu số thành phần cần cho từng ngưỡng trong `pca_components_needed`.

**Loadings** (trọng số): chính là các hệ số của vector riêng $v_j$. Mỗi thành phần là tổ hợp tuyến tính

$$\text{PC}_j = v_{j,1}\,x_1 + v_{j,2}\,x_2 + \dots + v_{j,d}\,x_d$$

Hệ số $v_{j,i}$ lớn (về giá trị tuyệt đối) nghĩa là cột $x_i$ đóng góp nhiều vào PC$j$. Nhìn top cột theo $|v_{j,i}|$ (biến `pca_top_loadings`) để đặt tên cho trục (kết quả thật trên Adult ở mục "Trên Adult" bên dưới).

### Ví dụ tính tay: 4 điểm 2D

Bốn người, hai cột (giá trị giả định, đã trừ trung bình nên tâm ở (0, 0)):

| Điểm | $x$ | $y$ |
|---|---|---|
| A | −3 | −2 |
| B | −1 | −1 |
| C | 1 | 1 |
| D | 3 | 2 |

Ma trận hiệp phương sai (chia $n-1 = 3$):

- $\text{Var}(x) = (9+1+1+9)/3 = 20/3 \approx 6.67$
- $\text{Var}(y) = (4+1+1+4)/3 = 10/3 \approx 3.33$
- $\text{Cov}(x,y) = (6+1+1+6)/3 = 14/3 \approx 4.67$

Trị riêng của $\frac{1}{3}\begin{pmatrix}20 & 14\\ 14 & 10\end{pmatrix}$: tổng (vết) $= 30/3 = 10$, định thức $= (200-196)/9 = 4/9$. Giải $\lambda^2 - 10\lambda + 4/9 = 0$: $\lambda_1 \approx 9.955$, $\lambda_2 \approx 0.045$.

- $\text{EVR}_1 = 9.955 / 10 \approx 99.55\%$. Chỉ PC1 đã giữ 99.55% phương sai.
- Vector riêng của $\lambda_1$ xấp xỉ $v_1 \approx (0.817,\ 0.576)$ (chuẩn hóa độ dài 1): PC1 là hướng chéo, đóng góp của $x$ nhiều hơn $y$ một chút.
- Điểm trên PC1: $z_A = -3(0.817) - 2(0.576) \approx -3.60$; $z_B \approx -1.39$; $z_C \approx 1.39$; $z_D \approx 3.60$.

Bốn điểm 2D thành bốn số 1D (−3.60, −1.39, 1.39, 3.60), thứ tự và khoảng cách tương đối gần như nguyên vẹn, vì A, B, C, D vốn gần nằm trên một đường thẳng. Nếu dữ liệu tròn đều (không có hướng nào trải rộng hơn), PCA không nén được gì: hai $\text{EVR}$ xấp xỉ 50%/50%.

### Vì sao phải `StandardScaler` trước PCA trên ma trận này

PCA **tìm hướng phương sai lớn nhất**, nên cột nào có phương sai lớn sẽ **kéo** PC1 về phía nó, bất kể cột đó có quan trọng với bài toán hay không. Phương sai phụ thuộc đơn vị và thang đo ([file 08](08_chuan-hoa.md)). Ma trận 49 cột của đồ án đã qua chuẩn hóa của bước 05/06 nhưng **phương sai các cột vẫn rất khác nhau**:

| Nhóm cột | Phương sai xấp xỉ | Lý do |
|---|---|---|
| 4 cột số qua Quantile uniform | $1/12 \approx 0.083$ | Phân phối đều trên [0, 1] có phương sai $\frac{(1-0)^2}{12}$ |
| Cột One-Hot (0/1) | $p(1-p) \le 0.25$ | Cột 0/1 có tỉ lệ số 1 là $p$; tối đa 0.25 khi $p = 0.5$. Cột hiếm ($p = 0.01$) chỉ ~0.0099 |
| `capital-gain`, `capital-loss` sau Min-Max | rất nhỏ | Đa số bản ghi bằng 0, vài giá trị lớn bị nén về gần 0 sau Min-Max (zero-inflated, [file 02](02_kiem-dinh-phan-phoi-chuan.md)) |

Hậu quả nếu **không** chuẩn hóa: cột One-Hot phổ biến (phương sai tới 0.25) và cột Quantile (0.083) chiếm phần lớn tổng phương sai, còn `capital-gain` có phương sai gần 0 nên **gần như bị PCA bỏ qua**, dù đây là một trong những cột dự báo `income` mạnh nhất. PCA không biết "quan trọng với nhãn", nó chỉ biết "phương sai lớn".

**`StandardScaler`** đưa mọi cột về trung bình 0 và phương sai 1 ([file 08](08_chuan-hoa.md), Z-score). Khi đó mọi cột "bình đẳng" lúc PCA đánh giá, và PCA chạy trên **ma trận tương quan** thay vì hiệp phương sai.

**Đánh đổi.** Chuẩn hóa không miễn phí:

- Cột One-Hot **hiếm** (ví dụ `native-country_Holand-Netherlands`, chỉ vài bản ghi) bị **thổi phồng** lên phương sai 1, ngang cột `age`. PCA phải "để ý" tới các cột gần như toàn số 0 này, dù chúng chỉ mô tả vài người. Một số PC cuối có thể bị chiếm bởi các cột hiếm.
- Ngược lại, không chuẩn hóa thì cột có thang đo lớn lấn át. Không có lựa chọn "không thiên vị"; ta chọn thiên về bình đẳng giữa các cột và ghi rõ đánh đổi này trong notebook.

Ví dụ tính tay từ bảng 4 điểm: nếu nhân cột $x$ lên 100 lần (đổi đơn vị), $\text{Var}(x)$ thành 66 667 và PC1 gần như trùng hẳn trục $x$, $\text{EVR}_1 \approx 99.99\%$ chỉ vì đơn vị, không phải vì cấu trúc dữ liệu. Sau `StandardScaler`, hai cột đều có phương sai 1, ma trận hiệp phương sai thành ma trận tương quan $\begin{pmatrix}1 & 0.99\\0.99 & 1\end{pmatrix}$ ($r = 14/\sqrt{20\cdot 10} \approx 0.990$), trị riêng $1 \pm 0.99$, $\text{EVR}_1 \approx 99.5\%$. Kết quả không còn phụ thuộc đơn vị.

**Fit trên train.** `StandardScaler` và PCA là hai bước học từ dữ liệu: `fit` chỉ trên train, `transform` test ([file 01](01_chia-du-lieu.md)). Khi chạy cross-validation, đặt cả chuỗi encoder → `StandardScaler` → PCA → mô hình trong `Pipeline` để mỗi fold tự fit lại, tránh rò rỉ.

### Trên Adult (số thật)

**Phương sai cột trước `StandardScaler`.** Trong 49 cột: nhỏ nhất **0.0002** (`workclass_Never-worked`, cột hiếm), lớn nhất **0.248** (`marital-status_Married-civ-spouse`, tỉ lệ gần 50% nên $p(1-p) \approx 0.25$). `capital-gain` chỉ **0.027**, chiếm **0.80%** tổng phương sai; sau `StandardScaler` tăng lên **2.04%** (1/49). Đây là lý do cần chuẩn hóa.

**Phương sai giải thích.** PC1 chỉ **8.60%**, PC2 **6.67%**. Cần **35 / 38 / 44** thành phần (trên 49) để đạt 90% / 95% / 99% (`pca_components_needed`). Nghĩa là **dữ liệu này không nén được nhiều**: ma trận 49 cột không có vài hướng thống trị. Nén xuống 2 chiều giữ chưa tới 16% phương sai (8.60% + 6.67% = 15.27%).

**Loadings.**

- **PC1 gần như toàn là 6 bit Binary của `native-country`** (loading lớn nhất: bit5 +0.438, bit3 −0.419, bit0 +0.407, bit4 −0.391, bit2 +0.389; 6 bit gánh 0.891 độ dài vector). Tương quan PC1 với `income` chỉ **0.126**.
- **PC2 là trục "đã kết hôn / tuổi"**: `Married-civ-spouse` +0.45, `Never-married` −0.41, `age` +0.33, `Own-child` −0.31, `sex_Male` +0.26. Tương quan PC2 với `income` là **0.499**.

**Vì sao PC1 là `native-country`?** Đây là ví dụ thật cho đánh đổi của `StandardScaler`. Cột `native-country` được mã hóa Binary thành 6 bit; US chiếm 91.5% bản ghi nên các bit gần như là hằng số, phương sai thô nhỏ. Sau `StandardScaler`, mỗi bit bị đẩy lên phương sai 1, ngang `age`. Sáu bit này lại **tương quan với nhau** (cùng mã hóa một thuộc tính) nên cộng hưởng thành một hướng phương sai lớn, và chiếm PC1, dù gần như không liên quan đến nhãn. **PCA tìm hướng phương sai lớn, không phải hướng dự đoán tốt.** PC2 mới là trục mang tín hiệu (0.499).

### Ưu điểm và nhược điểm

**Ưu điểm.**

- Nhanh, **tất định** (cùng dữ liệu, cùng kết quả), không cần siêu tham số khó chọn (chỉ chọn $k$).
- Là phép biến đổi **tuyến tính** có công thức rõ: áp dụng được cho dữ liệu mới bằng `transform`.
- Các thành phần **không tương quan** nhau, nên xử lý được đa cộng tuyến ([file 09](09_ma-hoa.md)).
- Có thước đo rõ: tỉ lệ phương sai giữ lại.

**Nhược điểm.**

- Chỉ thấy cấu trúc **tuyến tính**: nếu các nhóm phân tách theo đường cong phức tạp, PCA 2D không phát hiện.
- Nhạy với thang đo (đã nói ở trên) và với ngoại lai (ngoại lai kéo phương sai).
- **Phương sai lớn không đồng nghĩa với hữu ích cho dự báo**: hướng ít biến thiên đôi khi lại phân biệt nhãn. PCA không nhìn nhãn `income`.
- Thành phần mới là tổ hợp của nhiều cột, **khó diễn giải** hơn cột gốc.

---

## 3. t-SNE (t-distributed Stochastic Neighbor Embedding)

### Vấn đề đặt ra

PCA 2D chỉ giữ hướng phương sai lớn, thường đè nhiều nhóm lên nhau. Nếu dữ liệu có nhóm "cong", "lồng" nhau, ta muốn một bức tranh 2D giữ được ai là **láng giềng gần** của ai.

### Nó làm gì

**Ý tưởng:** đặt mỗi bản ghi thành một điểm trong 2D sao cho **những bản ghi vốn là láng giềng gần trong không gian 49 chiều vẫn là láng giềng gần trong 2D**.

Các bước (mức trực giác, đủ cho vấn đáp):

1. Trong không gian gốc, với mỗi điểm $i$, tính "xác suất $i$ coi $j$ là láng giềng" $p_{j|i}$: điểm $j$ càng gần $i$ thì xác suất càng lớn (dùng phân phối chuẩn tâm tại $i$). Độ rộng của phân phối chuẩn được chỉnh để mỗi điểm có số láng giềng hiệu dụng bằng **perplexity**.
2. Đặt các điểm ngẫu nhiên (hoặc khởi tạo từ PCA, `init="pca"`, ổn định hơn) trong 2D, rồi tính xác suất láng giềng $q_{ij}$ tương tự, nhưng dùng **phân phối t** (đuôi dày) để các cụm tách nhau rõ, không bị chen chúc.
3. Dịch chuyển các điểm 2D (**gradient descent**, cập nhật lặp) sao cho $q$ giống $p$ nhất, đo bằng độ chênh phân phối **KL divergence**.

**Perplexity**: xấp xỉ "số láng giềng mỗi điểm xét đến". Perplexity nhỏ (5) tập trung vào cấu trúc rất cục bộ, bức tranh vỡ thành nhiều mảnh nhỏ; perplexity lớn (50) nhìn rộng hơn, cụm lớn rõ hơn nhưng chi tiết nhỏ mờ. Vì thế plan chạy 3 giá trị {5, 30, 50} để xem kết luận có phụ thuộc perplexity không.

**Vì sao chỉ dùng mẫu con 5000 dòng:** bản chính xác tính $p_{ij}$ cho mọi cặp điểm nên tốn bộ nhớ và thời gian cỡ $n^2$; với 39k dòng sẽ rất chậm. Mẫu con **phân tầng theo `income`** để giữ tỉ lệ hai lớp ([file 01](01_chia-du-lieu.md)).

### Các hiểu lầm hay gặp (rất hay bị hỏi)

- **Khoảng cách giữa các cụm không có ý nghĩa định lượng.** Hai cụm xa nhau trong ảnh t-SNE chưa chắc "khác nhau nhiều hơn" hai cụm gần nhau. t-SNE chỉ bảo toàn **láng giềng cục bộ**, không bảo toàn khoảng cách toàn cục.
- **Kích thước và mật độ cụm cũng không đáng tin.** t-SNE tự giãn cụm thưa và co cụm dày.
- **Cụm trong t-SNE có thể là ảo ảnh**, nhất là khi perplexity chưa phù hợp. Phải thử nhiều perplexity.
- **Không dùng để biến đổi dữ liệu mới.** t-SNE không học ra hàm $f(x)$, chỉ tối ưu vị trí cho đúng tập điểm đang có. Điểm test mới không có `transform`. Vì vậy t-SNE **chỉ để trực quan hóa**, không đưa vào Pipeline mô hình.
- **Kết quả phụ thuộc `random_state`.** Cố định seed để tái lập ([file 01](01_chia-du-lieu.md)).

### Ưu điểm và nhược điểm

**Ưu điểm.** Bắt được cấu trúc **phi tuyến**; thường cho ảnh cụm rõ hơn PCA 2D.

**Nhược điểm.** Chậm; không có `transform`; khoảng cách và kích thước cụm không diễn giải được; nhạy với perplexity và seed; không có thước đo "giữ lại bao nhiêu thông tin" như EVR.

### Trên Adult (số thật)

Mẫu phân tầng 5000 dòng của train (tỉ lệ `>50K` = 0.2392). Mỗi lần t-SNE mất khoảng **7–9 giây** (perplexity 5/30/50: 7.2/9.2/9.1 s), nên không cần giảm xuống 3000 dòng. Ảnh t-SNE và PCA 2D đều cho thấy hai lớp **chồng lấn nhiều**; không có ảnh nào tách hai màu thành hai đám rõ ràng. Số đo xem mục 4.

---

## 4. Silhouette score

### Vấn đề đặt ra

Nhìn ảnh 2D rồi nói "hai màu tách khá rõ" là **cảm tính**. Cần một con số đo mức tách nhóm theo nhãn, để so PCA 2D với t-SNE 2D.

### Nó làm gì

Với mỗi điểm $i$ (trong ảnh 2D, nhóm = nhãn `income`):

- $a(i)$: **khoảng cách trung bình** từ $i$ tới các điểm **cùng nhóm** (nhỏ là gọn).
- $b(i)$: khoảng cách trung bình từ $i$ tới các điểm của **nhóm gần nhất khác** (lớn là cách xa).

$$s(i) = \frac{b(i) - a(i)}{\max\{a(i),\ b(i)\}}$$

- $s(i) \approx +1$: $i$ nằm sâu trong nhóm của nó, xa nhóm khác.
- $s(i) \approx 0$: $i$ nằm ở ranh giới hai nhóm.
- $s(i) < 0$: $i$ gần nhóm khác hơn nhóm của chính nó (có khả năng bị xếp "sai nhóm").

**Silhouette score** của cả tập là trung bình $s(i)$ trên mọi điểm, nằm trong $[-1, 1]$.

### Ví dụ tính tay (1D)

Nhóm 1 = {1, 2}, nhóm 2 = {6, 7} (giá trị giả định):

- Điểm 1: $a = |1-2| = 1$; $b = (|1-6| + |1-7|)/2 = 5.5$. $s = (5.5-1)/5.5 \approx 0.818$.
- Điểm 2: $a = 1$; $b = (4+5)/2 = 4.5$. $s = 3.5/4.5 \approx 0.778$.
- Theo đối xứng: điểm 6 có $s \approx 0.778$, điểm 7 có $s \approx 0.818$.
- Silhouette score $= (0.818 + 0.778 + 0.778 + 0.818)/4 \approx 0.80$: tách rất rõ.

Nếu nhãn lẫn lộn: nhóm 1 = {1, 6}, nhóm 2 = {2, 7}. Điểm 1: $a = 5$, $b = (1+6)/2 = 3.5$, $s = (3.5-5)/5 = -0.3$: âm vì điểm 1 gần nhóm 2 hơn nhóm của nó.

### Ưu điểm, nhược điểm và lưu ý trong đồ án

**Ưu điểm.** Một con số, so được giữa hai cách giảm chiều trên cùng mẫu con.

**Nhược điểm.**

- Đo theo **khoảng cách**, nên chỉ có nghĩa nếu khoảng cách trong ảnh có nghĩa. Với t-SNE, khoảng cách toàn cục **không đáng tin** (mục 3), nên silhouette trên t-SNE cần đọc thận trọng.
- Silhouette **theo nhãn `income`** hỏi "hai lớp có thành hai đám tách rời không". Hai lớp có thể tách bằng ranh giới phức tạp mà mô hình vẫn học được dù silhouette thấp. Với dữ liệu có nhãn lẫn như Adult, mong đợi silhouette thấp (gần 0) là bình thường.
- Chỉ là **số đo phụ**, bổ sung cho nhận xét bằng mắt; không thay thế F1 của mô hình thật.

### Trên Adult (số thật)

`dimred_silhouette` theo `income` trên mẫu con 5000 dòng:

| Biểu diễn 2D | Silhouette |
|---|---|
| PCA | **0.127** |
| t-SNE, perplexity 5 | 0.048 |
| t-SNE, perplexity 30 | 0.047 |
| t-SNE, perplexity 50 | 0.052 |

Tất cả đều thấp: hai lớp chồng lấn nhiều. t-SNE thấp hơn PCA **không** có nghĩa t-SNE tệ hơn: nó giữ cấu trúc láng giềng cục bộ (người giống nhau về mọi thuộc tính ở gần nhau), không được thiết kế để tách theo nhãn; hơn nữa khoảng cách của t-SNE không đáng tin (mục 3). Số thấp ở cả hai cho thấy chỉ 2 chiều không đủ để tách `income`, chứ không phải lỗi của phương pháp nào.

---

## 5. So sánh PCA và t-SNE

| Tiêu chí | PCA | t-SNE |
|---|---|---|
| Loại phép biến đổi | Tuyến tính (xoay trục) | Phi tuyến |
| Giữ cái gì | Phương sai toàn cục | Láng giềng cục bộ |
| Có `transform` cho dữ liệu mới | Có | Không |
| Dùng làm đầu vào mô hình | Được (trong Pipeline) | Không |
| Tốc độ | Rất nhanh | Chậm (cỡ $n^2$ ở bản chính xác) |
| Tất định | Có | Phụ thuộc seed và perplexity |
| Khoảng cách trong ảnh | Có ý nghĩa (khoảng cách chiếu) | Khoảng cách giữa cụm **không** có ý nghĩa |
| Thước đo giữ thông tin | EVR | Không có tương đương đơn giản |
| Siêu tham số | $k$ | perplexity, learning rate, số lần lặp |
| Thích hợp nhất | Nén, tiền xử lý, ảnh sơ bộ | Chỉ trực quan hóa cấu trúc cục bộ |

Quy tắc dùng chung: **PCA trước** (nhanh, đọc được loadings), **t-SNE sau** để xem thêm cấu trúc phi tuyến mà PCA bỏ lỡ. Đồ án so hai phương pháp trên **cùng mẫu con 5000 dòng** để so công bằng.

---

## 6. So sánh PCA và chọn đặc trưng ([file 10](10_lua-chon-dac-trung.md))

Cả hai đều làm "ít cột hơn", nhưng bản chất khác:

| Tiêu chí | Chọn đặc trưng (file 10) | PCA |
|---|---|---|
| Cột đầu ra | **Một tập con các cột gốc** | **Cột mới**, là tổ hợp tuyến tính của mọi cột gốc |
| Diễn giải | Dễ: "giữ `age`, `capital-gain`...", người dùng hiểu từng cột | Khó: PC1 là trộn của nhiều cột, phải xem loadings |
| Dùng nhãn `income`? | Có (filter, embedded, wrapper đều dùng nhãn) | **Không** (không giám sát, chỉ nhìn phương sai) |
| Tiết kiệm khi triển khai | Bỏ hẳn cột gốc không cần thu thập | Vẫn phải thu **đủ** mọi cột gốc để tính thành phần |
| Xử lý đa cộng tuyến | Chỉ gián tiếp (loại cột dư) | Trực tiếp: các PC không tương quan |
| Chi phí tính | Từ nhanh (filter) tới chậm (wrapper) | Nhanh |
| Chọn mức nén | Đường F1 theo số đặc trưng, quy tắc 1 độ lệch chuẩn | Đường F1 theo số thành phần, hoặc ngưỡng phương sai tích lũy |

Vì `capital-gain` có phương sai nhỏ nhưng dự báo mạnh, chọn đặc trưng (có dùng nhãn) giữ nó, còn PCA không chuẩn hóa sẽ bỏ qua nó (mục 2).

**So trên cùng thước đo F1.** Notebook vẽ chung hai đường: F1 5-fold theo số đặc trưng (Gradient Boosting ở file 10) và F1 theo số thành phần PCA (qua `LogisticRegression`). Mốc để so: 13 thuộc tính gốc có F1 **0.6645**, 9 thuộc tính chọn được có F1 **0.6620** (gần như không mất gì khi bỏ 4 thuộc tính). Chú ý: hai đường dùng **đơn vị khác nhau** ("số thuộc tính gốc" so với "số thành phần mới") và thường **mô hình khác nhau**, nên trục hoành không hoàn toàn cùng nghĩa; chỉ đọc "mức nén tối thiểu mà F1 vẫn gần 0.66". **Trên Adult (số thật, `pca_curve`, F1 5-fold của PCA + Logistic Regression):**

| Số thành phần | 2 | 5 | 10 | 20 | 30 | 35 | 49 |
|---|---|---|---|---|---|---|---|
| F1 | 0.524 | 0.547 | 0.636 | 0.646 | 0.657 | 0.663 | 0.664 |

Cần **35** thành phần mới vào trong 1 độ lệch chuẩn của 0.6645 (0.0048). Trong khi đó chọn đặc trưng bằng Gradient Boosting chỉ cần **9 thuộc tính gốc** (F1 0.6620) và còn **diễn giải được**. Kết luận trên Adult: **chọn đặc trưng thắng PCA** cho mục đích nén đầu vào mô hình; PCA hữu ích hơn cho trực quan hóa và xem cấu trúc (như PC2 ở trên).

---

## 7. Vì sao không làm UMAP

Đề bài ghi "UMAP nếu tập dữ liệu lớn". Adult có 39k dòng (khá lớn). Tuy nhiên UMAP nằm trong gói `umap-learn`, **không có trong danh sách thư viện được phép** của đề. Vì vậy đồ án không làm UMAP và ghi lý do trong notebook. Chỉ cần nhớ UMAP cùng họ với t-SNE (giảm chiều phi tuyến để trực quan hóa, thường nhanh hơn t-SNE); không cần giải thích chi tiết hơn.

---

## 8. Câu hỏi vấn đáp có thể gặp

**PCA tìm cái gì? Thành phần chính đầu tiên có ý nghĩa gì?**
PCA tìm hệ trục mới, vuông góc nhau, sắp theo phương sai giảm dần. PC1 là hướng mà dữ liệu trải rộng nhất; nó là tổ hợp tuyến tính các cột gốc, hệ số là loadings.

**Vì sao phải chuẩn hóa trước PCA? Có đánh đổi gì không?**
PCA chạy theo phương sai nên cột có phương sai lớn (One-Hot phổ biến: tới 0.25; Quantile uniform: ~0.083) lấn át cột phương sai nhỏ như `capital-gain` sau Min-Max, dù cột đó dự báo mạnh. `StandardScaler` đưa mọi cột về phương sai 1. Đánh đổi: cột One-Hot rất hiếm bị thổi phồng lên ngang cột khác.

**Explained variance ratio là gì? Chọn số thành phần như thế nào?**
Là $\lambda_j / \sum \lambda$: phần tổng phương sai mà thành phần $j$ giữ. Chọn $k$ nhỏ nhất để tích lũy đạt ngưỡng (90/95/99%) hoặc theo khuỷu của scree plot; hoặc chọn theo F1 của mô hình bằng cross-validation.

**t-SNE khác PCA thế nào? Vì sao không dùng t-SNE làm đầu vào mô hình?**
PCA tuyến tính, giữ phương sai toàn cục, có `transform`. t-SNE phi tuyến, giữ láng giềng cục bộ, không có `transform` cho điểm mới và khoảng cách giữa cụm không có ý nghĩa, nên chỉ để vẽ.

**Perplexity là gì?**
Xấp xỉ số láng giềng mà mỗi điểm xét tới. Nhỏ thì tập trung cấu trúc rất cục bộ, lớn thì nhìn rộng hơn. Nên thử vài giá trị (5, 30, 50) xem kết luận có ổn định.

**Silhouette âm nghĩa là gì? Vì sao silhouette theo nhãn thấp vẫn có thể là bình thường?**
$s(i) < 0$: điểm gần nhóm khác hơn nhóm mình. Silhouette hỏi "hai lớp có thành đám tách rời không"; với dữ liệu nhãn lẫn như Adult và ảnh 2D chỉ giữ một phần thông tin, giá trị thấp là bình thường; chỉ là số đo phụ.

**Khác biệt giữa chọn đặc trưng và PCA?**
Chọn đặc trưng giữ **một số cột gốc** (còn diễn giải được, dùng nhãn, có thể bỏ hẳn việc thu thập cột bị loại). PCA tạo **cột mới** là tổ hợp của mọi cột gốc (khó diễn giải, không dùng nhãn, vẫn phải thu đủ cột gốc).

**Vì sao không làm UMAP?**
`umap-learn` không nằm trong danh sách thư viện được phép của đề.

**Vì sao PC1 lại là `native-country` mà không phải thuộc tính dự đoán tốt?**
PCA chỉ nhìn phương sai, không nhìn nhãn. `StandardScaler` đẩy 6 bit Binary của `native-country` (US chiếm 91.5%) lên phương sai 1 và chúng tương quan nhau nên tạo hướng phương sai lớn; PC1 tương quan với `income` chỉ 0.126, còn PC2 ("đã kết hôn / tuổi") là 0.499.

**Trên Adult nên dùng chọn đặc trưng hay PCA?**
Chọn đặc trưng: 9 thuộc tính gốc đạt F1 0.6620 và còn diễn giải được, trong khi PCA cần 35 thành phần mới vào trong 1 độ lệch chuẩn của 0.6645 (dữ liệu không nén được nhiều: 35 thành phần mới đủ 90% phương sai). PCA dùng cho trực quan hóa.

**Silhouette của t-SNE thấp hơn PCA có nghĩa t-SNE tệ hơn không?**
Không. PCA 0.127, t-SNE 0.047–0.052, nhưng t-SNE giữ láng giềng cục bộ chứ không tách theo nhãn, và khoảng cách trong t-SNE không đáng tin. Cả hai đều thấp vì hai lớp chồng lấn.

**Vì sao `fit` PCA chỉ trên train?**
Hướng các thành phần học từ phương sai của dữ liệu; nếu fit cả test thì thông tin test lọt vào phép biến đổi (rò rỉ dữ liệu, [file 01](01_chia-du-lieu.md)). Khi cross-validation, đặt PCA trong `Pipeline`.
