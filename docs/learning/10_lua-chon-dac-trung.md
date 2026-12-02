# 10. Lựa chọn đặc trưng

Tài liệu cho [bước 07](../plans/07_lua-chon-dac-trung.md). Phần cài đặt nằm trong `book/03_encoding_selection_tabular.ipynb` (chương 3, mục "2. Lựa chọn đặc trưng").

Câu hỏi của file: **Adult có 13 thuộc tính gốc; thuộc tính nào thực sự giúp đoán `income`, thuộc tính nào chỉ là nhiễu hoặc trùng lặp, và làm sao biết giữ bao nhiêu thuộc tính là đủ?**

Kiến thức nền (không giải thích lại):

- p-value, kiểm định giả thuyết, vấn đề n lớn làm p-value luôn nhỏ: [file 02](02_kiem-dinh-phan-phoi-chuan.md).
- Tương quan Pearson, đa cộng tuyến: [file 03](03_tuong-quan.md).
- Bảng chéo, tần số kỳ vọng, Chi-square độc lập, bậc tự do, hiệu chỉnh Yates: [file 05](05_kiem-dinh-co-che-thieu.md).
- Cross-validation k-fold, `StratifiedKFold`, `Pipeline`, F1, ANOVA (mới nêu), phân phối F: [file 08](08_chuan-hoa.md).
- Mã hóa One-Hot, VIF: [file 09](09_ma-hoa.md). Rò rỉ dữ liệu, `fit` chỉ trên train: [file 01](01_chia-du-lieu.md).

Thứ tự đọc: vì sao chọn đặc trưng → ANOVA và η → Chi-square và Cramér's V → vì sao không xếp bằng p-value → Mutual Information → feature importance của Random Forest và Gradient Boosting → RFE/RFECV → đọc đường F1 theo số đặc trưng → selection bias → so sánh các phương pháp.

**Về số liệu.** Mỗi phương pháp có hai phần: **ví dụ nhỏ tính tay** (6 người, bảng 100 người, số F1 giả định; có ghi rõ) để hiểu công thức, và mục "**Trên Adult**" lấy số thật từ `book/03_encoding_selection_tabular.ipynb` (mục "2. Lựa chọn đặc trưng", train n = 39073) và nhật ký trong [plan 07](../plans/07_lua-chon-dac-trung.md). Các biến tương ứng trong notebook: `anova_scores`, `chi2_scores`, `mi_scores`, `rankings`, `ranking_table`, `selection_curve`, `selected_features`, `selection_test_results`. Mục 9 tổng hợp tập đặc trưng cuối và kết quả trên test. Các số từ bước 06: 13 thuộc tính gốc (6 số, 7 phân loại), F1 5-fold dùng cả 13 thuộc tính là **0.6645 ± 0.0048**, ma trận One-Hot 49 cột, VIF lớn nhất **34.4** (cột `marital-status_Married-civ-spouse`).

**Đơn vị chọn trong đồ án này là 13 thuộc tính gốc**, không phải 49 cột sau One-Hot. Lý do: các kiểm định tính theo từng thuộc tính; "giữ một nửa số cột One-Hot của `occupation`" thì khó giải thích; và đường F1 theo k = 1…13 dễ đọc.

---

## 1. Vì sao chọn đặc trưng; ba nhóm phương pháp

### Vấn đề đặt ra

Không phải thuộc tính nào cũng hữu ích. Giữ thuộc tính thừa gây ra:

- **Nhiễu**: cột không liên quan nhãn cho mô hình thêm chỗ để "học thuộc" (overfit) những chi tiết ngẫu nhiên của tập train.
- **Trùng lặp**: hai cột mang cùng thông tin (đa cộng tuyến, [file 09](09_ma-hoa.md)) làm hệ số mô hình khó diễn giải.
- **Tốn công**: nhiều cột thì huấn luyện chậm, và khó giải thích mô hình khi vấn đáp.

**Lựa chọn đặc trưng** (feature selection) là giữ lại một tập con thuộc tính, bỏ phần còn lại. Khác **giảm chiều** (PCA, t-SNE, làm ở bước sau): chọn đặc trưng **giữ nguyên** các cột gốc nên vẫn đọc được "cột `age` quan trọng"; giảm chiều tạo ra cột mới là tổ hợp của nhiều cột.

### Ba nhóm phương pháp

| Nhóm | Ý tưởng | Trong đồ án |
|---|---|---|
| **Filter** (lọc) | Chấm điểm từng thuộc tính **độc lập với mô hình**, bằng thống kê giữa thuộc tính và nhãn. Rồi lấy top-k | ANOVA F, Chi-square, Mutual Information |
| **Embedded / model-based** (dựa trên mô hình) | Huấn luyện một mô hình, mô hình **tự cho điểm** mỗi thuộc tính khi học | Feature importance của Random Forest và Gradient Boosting |
| **Wrapper** (bao) | **Thử** các tập thuộc tính bằng cách huấn luyện mô hình nhiều lần, giữ tập cho điểm CV cao nhất | RFE, RFECV |

Đề bài gọi cả embedded lẫn wrapper là "lọc dựa trên mô hình". Phân biệt: embedded huấn luyện **một lần** rồi đọc điểm; wrapper huấn luyện **nhiều lần** trên nhiều tập con.

### Quy trình chung trong đồ án

1. Mỗi phương pháp cho một **thứ hạng** 13 thuộc tính, từ tốt đến kém.
2. Với mỗi thứ hạng và mỗi k = 1…13, lấy top-k thuộc tính, huấn luyện `Pipeline(biến đổi → LogisticRegression)`, tính **F1 5-fold CV** ([file 08](08_chuan-hoa.md)).
3. Vẽ đường F1 theo k cho cả 5 phương pháp, cùng một đường ngang ở F1 dùng cả 13 thuộc tính (0.6645). Mọi phương pháp được đánh giá bằng **cùng mô hình, cùng fold**, nên các đường so sánh được với nhau.

### Câu hỏi vấn đáp

**Chọn đặc trưng khác giảm chiều (PCA) ở đâu?**
Chọn đặc trưng giữ nguyên một số cột gốc và bỏ các cột còn lại, nên còn diễn giải được. PCA tạo cột mới là tổ hợp tuyến tính của nhiều cột gốc.

**Ba nhóm filter, wrapper, embedded khác nhau thế nào?**
Filter chấm điểm bằng thống kê, không cần mô hình. Embedded lấy điểm từ chính mô hình khi học. Wrapper thử nhiều tập con bằng cách huấn luyện mô hình lặp lại.

---

## 2. ANOVA F-test và hệ số η

### Vấn đề đặt ra

Với một cột **số** (ví dụ `age`), nó có liên quan đến `income` không? Nếu người thu nhập cao và người thu nhập thấp có `age` trung bình khác nhau nhiều, cột đó giúp phân biệt hai nhóm.

### Nó làm gì

**ANOVA** (phân tích phương sai, analysis of variance; đã nêu ở [file 08](08_chuan-hoa.md)) so sánh trung bình của một cột số giữa các nhóm. Ở đây hai nhóm là `income` ≤50K và >50K. Ý tưởng: tách tổng biến thiên của cột thành hai phần.

$$SST = SSB + SSW$$

- $SST = \sum (x_i - \bar{x})^2$: **tổng** biến thiên quanh trung bình chung $\bar{x}$.
- $SSB = \sum_g n_g (\bar{x}_g - \bar{x})^2$: biến thiên **giữa các nhóm** (between), $n_g$ là số dòng nhóm $g$, $\bar{x}_g$ là trung bình nhóm. Lớn nghĩa là hai nhóm lệch nhau xa.
- $SSW = \sum_g \sum_{i \in g} (x_i - \bar{x}_g)^2$: biến thiên **trong từng nhóm** (within).

Thống kê **F** (so sánh hai phần sau khi chia cho bậc tự do):

$$F = \frac{SSB / (k-1)}{SSW / (n-k)}$$

với $k$ là số nhóm (ở đây 2), $n$ là tổng số dòng. F lớn thì khác biệt giữa nhóm lớn so với dao động trong nhóm. p-value lấy từ phân phối F ([file 08](08_chuan-hoa.md)).

**Hệ số η** (eta) đo **độ lớn hiệu ứng**, nằm trong [0, 1]:

$$\eta^2 = \frac{SSB}{SST}, \qquad \eta = \sqrt{\eta^2}$$

$\eta^2$ là **tỉ lệ biến thiên của cột được giải thích bởi nhãn**. Với nhãn hai lớp, η bằng |hệ số tương quan Pearson giữa cột và nhãn 0/1| (hệ số này gọi là point-biserial; Pearson ở [file 03](03_tuong-quan.md)).

### Ví dụ tính tay

6 người, `age` và nhãn: nhóm ≤50K có tuổi 20, 30, 40; nhóm >50K có 40, 50, 60.

- Trung bình chung $\bar{x} = 40$. Trung bình nhóm: 30 và 50.
- $SSB = 3(30-40)^2 + 3(50-40)^2 = 600$.
- $SSW = (100+0+100) + (100+0+100) = 400$.
- $SST = 1000$, kiểm tra $600 + 400 = 1000$ ✓.
- $\eta^2 = 600/1000 = 0.6$, $\eta \approx 0.775$.
- $F = \dfrac{600/1}{400/4} = 6$.

Kiểm tra bằng Pearson: tương quan giữa `age` và nhãn 0/1 cũng ra 0.775, đúng bằng η.

### Ưu điểm và nhược điểm

- **Ưu**: nhanh (tính một lần, không cần huấn luyện mô hình); η dễ đọc (0 là không liên quan, 1 là nhãn quyết định hoàn toàn).
- **Nhược**:
  - Chỉ thấy khác biệt về **trung bình**. Nếu hai nhóm có cùng trung bình nhưng một nhóm dàn rộng, một nhóm hẹp, ANOVA không thấy (η ≈ 0).
  - Chỉ chấm **từng cột riêng lẻ**, bỏ qua tương tác giữa các cột.
  - Giả định gần chuẩn và phương sai gần bằng nhau ([file 02](02_kiem-dinh-phan-phoi-chuan.md), [file 08](08_chuan-hoa.md)). Cột kiểu `capital-gain` (đa số bằng 0) vi phạm các giả định này. Với n lớn thì F-test vẫn thường dùng được, nhưng nên xem F như điểm xếp hạng hơn là kết luận thống kê chặt.

### Trên Adult

η của 6 cột số (nhãn `income`, train):

| Cột | η |
|---|---|
| `capital-gain` | 0.343 |
| `education-num` | 0.337 |
| `hours-per-week` | 0.237 |
| `age` | 0.233 |
| `capital-loss` | 0.146 |
| `fnlwgt` | **0.0054** |

`fnlwgt` (trọng số lấy mẫu của khảo sát, không phải đặc điểm của người) có F = 1.14 và p-value = **0.286**: là p-value **duy nhất không ≈ 0** (mọi kiểm định còn lại có p làm tròn thành 0.0000). ANOVA không bác bỏ được giả thuyết "trung bình `fnlwgt` của hai nhóm thu nhập bằng nhau". Đây là thuộc tính vô ích rõ nhất.

### Câu hỏi vấn đáp

**η cho biết điều gì?**
Tỉ lệ độ biến thiên của cột được giải thích bởi nhãn ($\eta^2$), hoặc căn của nó. Cho nhãn hai lớp, η là |tương quan| giữa cột và nhãn. Ví dụ ở trên η = 0.775 nghĩa là `age` giải thích 60% biến thiên của chính nó.

**Vì sao đồ án tính η mà không chỉ dùng F?**
F phụ thuộc cỡ mẫu n, còn η nằm trong [0, 1] và so sánh được với thang đo của cột phân loại (Cramér's V ở mục 3).

---

## 3. Chi-square cho chọn đặc trưng và Cramér's V

### Vấn đề đặt ra

ANOVA cần cột số. Với cột **phân loại** (`occupation`, `sex`...), ta hỏi: phân bố nhãn `income` có phụ thuộc vào giá trị của cột không?

### Nó làm gì

Dùng lại kiểm định **Chi-square độc lập** ở [file 05](05_kiem-dinh-co-che-thieu.md): lập bảng chéo thuộc tính × `income`, so tần số quan sát $O$ với tần số kỳ vọng $E$ nếu hai cột độc lập:

$$\chi^2 = \sum \frac{(O - E)^2}{E}, \qquad E_{ij} = \frac{(\text{tổng hàng } i)(\text{tổng cột } j)}{n}$$

χ² lớn thì thuộc tính và nhãn càng **phụ thuộc**. Đồ án dùng `scipy.stats.chi2_contingency`.

Như F, χ² tăng theo n. Để có thang [0, 1] không phụ thuộc n, dùng **hệ số Cramér's V**:

$$V = \sqrt{\frac{\chi^2}{n \cdot (\min(r, c) - 1)}}$$

- $n$: số dòng; $r$, $c$: số hàng và số cột của bảng chéo.
- Nhãn `income` có hai lớp nên $\min(r,c) - 1 = 1$ và $V = \sqrt{\chi^2 / n}$.
- V = 0: độc lập. V = 1: biết thuộc tính là biết nhãn.

### Ví dụ tính tay

100 người, chia theo `sex` và `income`:

| | >50K | ≤50K | Tổng |
|---|---|---|---|
| Male | 30 | 40 | 70 |
| Female | 5 | 25 | 30 |
| Tổng | 35 | 65 | 100 |

Tần số kỳ vọng: Male/>50K: $70 \cdot 35 / 100 = 24.5$; Male/≤50K: 45.5; Female/>50K: 10.5; Female/≤50K: 19.5. Mỗi ô lệch 5.5 so với kỳ vọng.

$$\chi^2 = 5.5^2\left(\tfrac{1}{24.5} + \tfrac{1}{45.5} + \tfrac{1}{10.5} + \tfrac{1}{19.5}\right) \approx 6.33$$

$$V = \sqrt{6.33 / 100} \approx 0.25$$

Lưu ý: `chi2_contingency` mặc định áp **hiệu chỉnh Yates** ([file 05](05_kiem-dinh-co-che-thieu.md)) cho bảng 2×2 nên ra χ² nhỏ hơn một chút (khoảng 5.23 ở ví dụ này). Với n lớn như Adult, chênh lệch không đáng kể.

### Ưu điểm và nhược điểm

- **Ưu**: nhanh; dùng được cho cột phân loại; V nằm trong [0, 1] như η nên có thể xếp chung 13 thuộc tính (cột số theo η, cột phân loại theo V).
- **Nhược**:
  - Chỉ đo **có phụ thuộc**, không nói theo chiều nào.
  - Cột có nhiều nhãn (như `native-country`, 41 nhãn) có nhiều ô thưa, tần số kỳ vọng nhỏ làm χ² kém tin cậy.
  - **η và V không cùng bản chất**: η đo phần biến thiên giải thích được của một cột số, V đo mức phụ thuộc trên một bảng chéo. Xếp chung chỉ là **xấp xỉ hợp lý**: hai con số đều trong [0, 1] và 0 là độc lập, nhưng không nên đọc "η = 0.3 hơn V = 0.28" là chênh lệch có ý nghĩa.

### Trên Adult

Notebook dùng `correction=False` (không hiệu chỉnh Yates) để cột `sex` hai nhãn cùng công thức với các cột khác. Cramér's V của 7 cột phân loại:

| Cột | χ² | bậc tự do | V |
|---|---|---|---|
| `relationship` | 8016.3 | 5 | 0.453 |
| `marital-status` | 7781.9 | 6 | 0.446 |
| `occupation` | 4827.7 | 15 | 0.352 |
| `sex` | 1805.6 | 1 | 0.215 |
| `workclass` | 1286.2 | 8 | 0.181 |
| `race` | 399.0 | 4 | 0.101 |
| `native-country` | 364.8 | 40 | 0.097 |

Hai cột về gia đình (`relationship`, `marital-status`) dẫn đầu với V ≈ 0.45. Xếp chung η và V theo thang [0, 1], thứ hạng `statistical` là: `relationship`, `marital-status`, `occupation`, `capital-gain`, `education-num`, `hours-per-week`, `age`, `sex`, `workclass`, `capital-loss`, `race`, `native-country`, `fnlwgt`. Minh họa cho lưu ý "η và V không cùng bản chất": `capital-loss` có η = 0.146 nhưng tụt xuống hạng 10 chỉ vì V của `sex` (0.215) và `workclass` (0.181) cao hơn.

### Câu hỏi vấn đáp

**Vì sao dùng Cramér's V, không dùng χ² trực tiếp?**
χ² tăng theo n và theo số nhãn, nên không so sánh được giữa các thuộc tính. V chia cho $n(\min(r,c)-1)$ nên nằm trong [0, 1].

**Chi-square dùng cho cột số được không?**
Không trực tiếp: nó cần bảng chéo của các nhãn. Cột số phải chia khoảng (bin) trước, mất thông tin. Vì vậy cột số dùng ANOVA, cột phân loại dùng Chi-square.

---

## 4. Vì sao không xếp hạng bằng p-value khi n lớn

### Vấn đề đặt ra

Cả ANOVA và Chi-square đều cho p-value. Nghe có vẻ tự nhiên là xếp thuộc tính theo p-value nhỏ nhất. Nhưng đây là bẫy của n lớn ([file 02](02_kiem-dinh-phan-phoi-chuan.md)): p-value đo **có bằng chứng khác 0 hay không**, không đo **mạnh bao nhiêu**.

### Ví dụ

Với nhãn hai lớp, $\chi^2 = n V^2$ (từ công thức ở mục 3).

- Tập train Adult có n = 39073. Một thuộc tính **rất yếu**, V = 0.02: $\chi^2 = 39073 \times 0.02^2 \approx 15.6$, bậc tự do 1, p ≈ $7.7 \times 10^{-5}$. Rất nhỏ, kết luận "có ý nghĩa thống kê".
- Bảng 100 người ở mục 3 có V = 0.25 (hiệu ứng **mạnh hơn 12 lần**) nhưng p ≈ 0.012 với n = 100 (không hiệu chỉnh Yates), lớn hơn nhiều.

Với n lớn, hầu như **mọi** thuộc tính (kể cả yếu) có p-value ≈ 0, và thứ hạng theo p-value chỉ phản ánh sự khác biệt về bậc của số rất nhỏ. Vì vậy đồ án:

- **vẫn in** F, χ², p-value (đề bài và người đọc muốn thấy);
- **xếp hạng** bằng η và V, là độ lớn hiệu ứng.

### Trên Adult

Mọi kiểm định (ANOVA và Chi-square) trừ một có p-value làm tròn thành 0.0000. Ngay cả `native-country` với V chỉ **0.097** (hiệu ứng rất yếu) cũng "có ý nghĩa thống kê". Chỉ `fnlwgt` có p = 0.286. Vì vậy p-value gần như chỉ tách được đúng một cột (`fnlwgt`), còn thứ tự giữa các cột còn lại phải dựa vào η và V.

### Câu hỏi vấn đáp

**Tập train có hàng chục nghìn dòng, p-value của mọi thuộc tính đều gần 0. Vậy xếp hạng bằng gì?**
Bằng độ lớn hiệu ứng: η cho cột số, Cramér's V cho cột phân loại. p-value chỉ trả lời "có khác 0 không", mà với n lớn câu trả lời gần như luôn là có.

---

## 5. Mutual Information

### Vấn đề đặt ra

ANOVA chỉ thấy khác biệt trung bình; Chi-square cần bảng chéo. Có thước đo nào bắt được **mọi dạng** phụ thuộc, kể cả phi tuyến, cho cả cột số lẫn cột phân loại?

### Nó làm gì

**Mutual Information** (MI, thông tin tương hỗ) đo: biết thuộc tính $X$ thì **bớt bất định về nhãn $Y$ bao nhiêu**.

$$MI(X;Y) = \sum_{x,y} p(x,y)\,\log_2 \frac{p(x,y)}{p(x)\,p(y)}$$

- $p(x,y)$: xác suất đồng thời của cặp $(x, y)$; $p(x)$, $p(y)$: xác suất riêng.
- Nếu $X$ và $Y$ độc lập thì $p(x,y) = p(x)p(y)$, tỉ số bằng 1, $\log = 0$, nên MI = 0.
- MI ≥ 0 luôn. Đơn vị là bit (khi dùng log cơ số 2; `scikit-learn` dùng log tự nhiên nên đơn vị khác, thứ hạng không đổi).
- Chặn trên là độ bất định của chính nhãn, gọi là **entropy** $H(Y) = -\sum p(y)\log_2 p(y)$.

### Ví dụ tính tay

Dùng lại bảng 100 người ở mục 3 (chia mỗi ô cho 100 để có xác suất): $p(\text{Male}, {>}50K) = 0.30$, $p(\text{Male}, {\le}50K) = 0.40$, $p(\text{Female}, {>}50K) = 0.05$, $p(\text{Female}, {\le}50K) = 0.25$; $p(\text{Male}) = 0.7$, $p({>}50K) = 0.35$.

| Ô | $p(x,y)$ | $p(x)p(y)$ | số hạng |
|---|---|---|---|
| Male, >50K | 0.30 | 0.245 | $0.30 \log_2(1.224) \approx +0.088$ |
| Male, ≤50K | 0.40 | 0.455 | $0.40 \log_2(0.879) \approx -0.074$ |
| Female, >50K | 0.05 | 0.105 | $0.05 \log_2(0.476) \approx -0.054$ |
| Female, ≤50K | 0.25 | 0.195 | $0.25 \log_2(1.282) \approx +0.090$ |

MI ≈ 0.049 bit. Entropy của nhãn $H(Y) \approx 0.934$ bit, nên `sex` giảm khoảng 5% độ bất định về `income` trong mẫu nhỏ này.

**Ví dụ phi tuyến.** $x = -2, -1, 0, 1, 2$ và $y = x^2$. Tương quan Pearson bằng 0 (đối xứng), nhưng biết $x$ là biết chính xác $y$, MI rất lớn. ANOVA/Pearson sẽ bỏ sót, MI thì bắt được.

### Trong đồ án

`mutual_info_classif` của scikit-learn:

- Với cột **số liên tục**, MI được **ước lượng** bằng khoảng cách tới các điểm láng giềng gần nhất (ý tưởng như k-NN ở [file 06](06_dien-khuyet.md)). Kết quả có chút ngẫu nhiên, nên cố định `random_state`.
- Với cột **phân loại**, đánh dấu `discrete_features` để dùng công thức đếm tần số như ví dụ trên. Cột phân loại được mã hóa Ordinal chỉ để đưa vào hàm; MI không dùng thứ tự của mã nên không chịu "thứ tự giả" ([file 09](09_ma-hoa.md)).

### Ưu điểm và nhược điểm

- **Ưu**: bắt được phụ thuộc phi tuyến; một thước đo dùng chung cho cột số và cột phân loại.
- **Nhược**: với cột số, giá trị là **ước lượng**, nhiễu hơn ANOVA; không bị chặn trong [0, 1] nên khó nói "bao nhiêu là nhiều"; vẫn chấm từng cột riêng lẻ, bỏ qua tương tác.

### So sánh với ANOVA và Chi-square (cùng nhóm filter)

| | ANOVA (η) | Chi-square (V) | Mutual Information |
|---|---|---|---|
| Dùng cho | cột số | cột phân loại | cả hai |
| Loại quan hệ thấy được | khác biệt về trung bình | mọi dạng phụ thuộc trên bảng chéo | mọi dạng, kể cả phi tuyến |
| Thang đo | [0, 1] | [0, 1] | ≥ 0, không chặn trên cố định |
| Tính toán | công thức đóng | công thức đóng | ước lượng (cột số) |

### Trên Adult

Notebook dùng log tự nhiên nên MI tính bằng **nat** (không phải bit như ví dụ tay); thứ hạng không đổi. Top: `relationship` 0.114, `marital-status` 0.108, `capital-gain` 0.078, `age` 0.068, `education-num` 0.067, `occupation` 0.065; cuối: `race` 0.006, `native-country` 0.006. Thứ hạng MI giống thứ hạng thống kê ở đầu và cuối (Spearman giữa hai thứ hạng 0.85). Khác biệt đáng chú ý:

- MI xếp `age` hạng 4 (thống kê: hạng 7). `age` tăng rồi giảm theo thu nhập (người trẻ và người già đều ít lương cao), kiểu quan hệ không tuyến tính mà MI bắt tốt hơn ANOVA.
- MI xếp `fnlwgt` hạng 8 với MI = 0.031, dù η chỉ 0.005 và p = 0.286. Notebook không tách riêng nguyên nhân; có khả năng là sai số của ước lượng k láng giềng với cột số có rất nhiều giá trị khác nhau: ước lượng thường ra dương nhỏ ngay cả khi không có quan hệ. Đây là ví dụ cho nhược điểm "với cột số, MI là ước lượng nhiễu".

### Câu hỏi vấn đáp

**MI = 0 nghĩa là gì?**
Thuộc tính và nhãn độc lập: biết thuộc tính không giúp đoán nhãn tốt hơn. MI > 0 là có phụ thuộc, dù tuyến tính hay không.

**Khi nào MI hơn ANOVA?**
Khi quan hệ giữa cột số và nhãn không chỉ là chênh lệch trung bình, ví dụ nhãn cao ở cả tuổi rất trẻ và rất già. MI vẫn thấy được, ANOVA có thể ra η ≈ 0.

---

## 6. Feature importance của Random Forest và Gradient Boosting

### Vấn đề đặt ra

Filter chấm từng cột riêng lẻ. Ta muốn điểm được tính **trong lúc mô hình đang học trên mọi cột cùng lúc**, nên tính cả tương tác giữa các cột.

### Cây quyết định và hai mô hình rừng (mức trực giác)

**Cây quyết định** (decision tree): một chuỗi câu hỏi có/không về thuộc tính ("`age` > 35?", "`marital-status` là Married?") chia dữ liệu dần thành các nhóm thuần nhất về nhãn. Cây không cần chuẩn hóa hay One-Hot ([file 08](08_chuan-hoa.md)), nên trong bước này ta cho cây ăn ma trận **một cột mỗi thuộc tính**.

- **Random Forest**: huấn luyện **nhiều cây độc lập**, mỗi cây trên một mẫu lấy lại ngẫu nhiên của dữ liệu và mỗi lần chia chỉ xét một tập con thuộc tính; kết quả là **bỏ phiếu**. Đồ án dùng `RandomForestClassifier(n_estimators=200)`.
- **Gradient Boosting**: huấn luyện các cây **nối tiếp**; cây sau tập trung sửa lỗi mà các cây trước còn mắc. Đồ án dùng `GradientBoostingClassifier` (100 cây), vì lớp này có `feature_importances_`.

### Impurity importance

**Độ tạp** (impurity) của một nút đo mức lẫn lộn nhãn. Phổ biến là Gini: $G = 1 - \sum_c p_c^2$ với $p_c$ là tỉ lệ lớp $c$ trong nút. Nút thuần (toàn một lớp) có $G = 0$; nút 50/50 có $G = 0.5$.

Mỗi lần cây chia nút theo một thuộc tính, độ tạp giảm. **Impurity importance** của thuộc tính = tổng độ giảm tạp mà thuộc tính đó tạo ra, qua mọi cây, chuẩn hóa để cả 13 thuộc tính cộng lại bằng 1. Đây chính là `feature_importances_`.

**Ví dụ tính tay.** Nút có 10 người, 5 thu nhập cao và 5 thấp: $G = 1 - (0.5^2 + 0.5^2) = 0.5$. Chia theo một thuộc tính thành nhóm trái (4 cao, 1 thấp) và nhóm phải (1 cao, 4 thấp): mỗi nhóm có $G = 1 - (0.8^2 + 0.2^2) = 0.32$. Độ tạp sau chia (trung bình có trọng số) là 0.32, nên thuộc tính này ghi được $0.5 - 0.32 = 0.18$ điểm cho nút này.

### Thiên vị của impurity importance

Cây có thể chia ở **bất kỳ ngưỡng nào**. Cột có rất nhiều giá trị khác nhau (nhiều **ứng viên chia**) gần như luôn tìm được một chỗ chia may mắn làm độ tạp giảm trên tập train, dù cột chỉ chứa nhiễu. Cột `fnlwgt` (trọng số lấy mẫu của khảo sát, có rất nhiều giá trị khác nhau) là ví dụ điển hình. Hậu quả: impurity importance có thể **đánh giá quá cao** `fnlwgt`. Thiên vị này cũng nặng hơn với cột phân loại nhiều nhãn.

Ngoài ra, impurity importance tính trên **tập train**: mô hình đã thấy nhãn, nên cột giúp "học thuộc" cũng được thưởng điểm.

### Permutation importance (kiểm tra chéo cho thiên vị)

**Permutation importance** hỏi trực tiếp: nếu phá thông tin của cột này thì mô hình tệ đi bao nhiêu?

1. Huấn luyện mô hình, đo điểm trên **tập chưa từng thấy** (ở đồ án: fit trên 4/5 train, đo trên 1/5 còn lại).
2. Với mỗi cột: **xáo trộn ngẫu nhiên** các giá trị của cột đó trong tập đo (giữ nguyên các cột khác), đo điểm lại.
3. Importance = điểm gốc − điểm sau khi xáo. Lặp `n_repeats = 5` lần lấy trung bình.

Cột nhiễu như `fnlwgt`: xáo trộn nó không làm điểm tụt trên dữ liệu chưa thấy, vì mô hình chưa học được gì thật từ nó, nên importance ≈ 0. Cột thật sự hữu ích: xáo trộn làm điểm tụt rõ.

Đồ án đặt hai biểu đồ cạnh nhau (impurity và permutation cho RF) để xem `fnlwgt` có bị impurity importance đẩy lên không.

### Trên Adult: `fnlwgt`, ví dụ thật của thiên vị

| Thuộc tính | RF impurity | GB impurity | RF permutation (F1 giảm) |
|---|---|---|---|
| `fnlwgt` | **0.180 (hạng 1)** | 0.0025 (hạng 11) | **0.0046 (hạng 10)** |
| `age` | 0.151 | 0.059 | 0.062 |
| `education-num` | 0.122 | 0.215 | 0.093 |
| `capital-gain` | 0.115 | 0.220 | 0.095 |
| `relationship` | 0.095 | 0.351 | 0.100 |
| `marital-status` | 0.077 | 0.024 | 0.053 |

- Random Forest cho `fnlwgt` impurity importance **cao nhất trong 13 thuộc tính** (0.180). Nhưng khi xáo trộn cột này trên dữ liệu chưa thấy thì F1 chỉ giảm 0.0046 (hạng 10). Gradient Boosting cũng xếp nó hạng 11. Kết hợp với ANOVA (p = 0.286), kết luận: `fnlwgt` hầu như không mang thông tin về thu nhập; điểm cao của RF là do cột có hàng chục nghìn giá trị khác nhau, cây có vô số ngưỡng cắt để thử trên train.
- Thứ hạng `random_forest` trong đồ án lấy theo impurity (đúng plan) nên vẫn đặt `fnlwgt` hạng 1. Vì thế thứ hạng RF là "lạc loài" nhất (xem mục 10).
- Hai mô hình cây đồng ý về nhóm đầu (`education-num`, `capital-gain`, `age`, `relationship`) và nhóm cuối (`race`, `native-country`, `sex`). Permutation đặt `marital-status` (0.053) cao hơn GB (0.024): `relationship` và `marital-status` mang thông tin gần nhau, nên điểm bị chia giữa hai cột theo cách khác nhau tùy phương pháp.

Hạn chế của permutation importance: chỉ chạy một fold nên hơi nhiễu; và nếu hai cột trùng thông tin, xáo một cột thì cột kia vẫn bù nên cả hai đều có điểm thấp (xem mục 9).

### Ưu điểm và nhược điểm

- **Ưu**: xét tất cả thuộc tính cùng lúc nên tính được tương tác; không cần chuẩn hóa; bắt được quan hệ phi tuyến.
- **Nhược**: impurity importance thiên vị cột nhiều giá trị (như `fnlwgt`); khi hai cột trùng thông tin, điểm bị **chia** giữa chúng; thứ hạng phụ thuộc loại mô hình (RF và GB có thể ra thứ hạng khác nhau).

### So sánh với filter (đã giới thiệu ở mục 2 đến 5)

| | Filter (ANOVA/Chi-square/MI) | Importance của RF/GB |
|---|---|---|
| Tính tương tác giữa cột | Không (từng cột riêng) | Có, một phần |
| Cần huấn luyện mô hình | Không | Có, một lần |
| Tốc độ | Rất nhanh | Chậm hơn (200 cây RF, 100 cây GB) |
| Thiên vị chính | Chỉ thấy dạng quan hệ mà thước đo bắt được | Cột nhiều giá trị (impurity) |

### Câu hỏi vấn đáp

**Vì sao RF xếp `fnlwgt` cao nhất mà ta vẫn bỏ nó?**
Vì điểm đó là thiên vị, không phải tín hiệu thật. Trên dữ liệu chưa thấy, xáo trộn `fnlwgt` chỉ làm F1 giảm 0.0046 (hạng 10), GB xếp nó hạng 11, ANOVA cho p = 0.286 và η = 0.005. Mọi bằng chứng độc lập đều cho thấy cột này không giúp đoán thu nhập; chỉ impurity importance trên train bị lừa vì cột có quá nhiều giá trị.

**Vì sao `fnlwgt` có thể có impurity importance cao dù vô dụng?**
Vì nó có rất nhiều giá trị khác nhau, cây có vô số ngưỡng để thử và luôn tìm được chỗ chia làm độ tạp giảm trên train, kể cả khi chỉ là nhiễu. Permutation importance đo trên dữ liệu chưa thấy nên không bị lừa theo cách này.

**Permutation importance làm gì?**
Xáo trộn một cột, xem điểm mô hình tụt bao nhiêu. Tụt nhiều thì cột quan trọng; không tụt thì cột không giúp ích.

**Random Forest và Gradient Boosting khác nhau ở điểm nào?**
Random Forest huấn luyện nhiều cây độc lập rồi bỏ phiếu. Gradient Boosting huấn luyện các cây nối tiếp, cây sau sửa lỗi của cây trước.

---

## 7. RFE và RFECV

### Vấn đề đặt ra

Cách chọn top-k theo thứ hạng một lần có điểm yếu: mỗi thuộc tính được chấm khi **cả 13 cột cùng có mặt**. Khi một cột bị bỏ, điểm của cột khác có thể đổi (cột kia từng "chia sẻ" thông tin với nó). Có cách nào chấm lại sau mỗi lần loại không?

### Nó làm gì

**RFE** (Recursive Feature Elimination, loại đệ quy):

1. Huấn luyện mô hình trên tất cả thuộc tính còn lại.
2. Lấy importance của từng thuộc tính; **loại thuộc tính yếu nhất** (với `step=1`).
3. Lặp lại bước 1 và 2 trên tập còn lại, đến khi chỉ còn k thuộc tính mong muốn.

Mỗi thuộc tính ghi nhận **thời điểm bị loại** (`ranking_`): bị loại cuối cùng thì hạng 1. Vì sau mỗi lần loại ta huấn luyện lại, RFE **thấy được tác động khi một cột đã biến mất**, khác với việc đọc `feature_importances_` một lần.

**RFECV** = RFE + cross-validation để **tự chọn số thuộc tính**: với mỗi số thuộc tính còn lại (13, 12, …, 1) tính F1 qua 5-fold CV, rồi chọn số có điểm cao nhất. Đồ án dùng Random Forest nhỏ (50 cây, `max_depth=12`) làm estimator để giữ thời gian, và `scoring="f1"`.

Các thuộc tính cùng hạng 1 (tất cả những cột còn lại ở số tối ưu) được sắp tiếp theo importance của estimator cuối, để có thứ hạng đủ 13.

### Ví dụ tính tay (mô phỏng)

Bốn thuộc tính A, B, C, D; A và B trùng thông tin. Vòng 1: importance chia đôi cho A và B nên cả hai trông trung bình; C là yếu nhất, bị loại. Vòng 2 (còn A, B, D): vẫn chia đôi giữa A và B. Vòng 3 buộc phải loại một trong ba; giả sử loại A. Vòng 4: B không còn đối tác nên importance của B **tăng vọt**, B ở lại. Kết quả: RFE giữ B, bỏ A. Đây là điều mà chấm điểm một lần không làm được.

### Ưu điểm và nhược điểm

- **Ưu**: chấm lại sau mỗi lần loại nên về lý thuyết xử lý được cột trùng thông tin (ở Adult, RFE dùng RF không loại được cặp `marital-status`/`relationship`); RFECV chọn luôn số đặc trưng tối ưu bằng CV.
- **Nhược**: **chậm** (huấn luyện hàng chục lần, mỗi lần 5 fold); phụ thuộc estimator được chọn (RFECV tối ưu cho Random Forest nhỏ, chưa chắc tối ưu cho `LogisticRegression` dùng ở bước đánh giá cuối); chọn số đặc trưng bằng điểm CV cao nhất nên có thể giữ nhiều hơn mức cần.

### So sánh với importance một lần (mục 6)

| | Importance RF/GB một lần | RFE/RFECV |
|---|---|---|
| Số lần huấn luyện | 1 | nhiều (mỗi bước loại + CV) |
| Xử lý cột trùng thông tin | điểm chia đôi, cả hai trông trung bình | về lý thuyết một cột "lên" khi cột kia mất; thực tế ở Adult vẫn giữ cả hai |
| Chọn số đặc trưng | không (phải thử k) | có (RFECV) |
| Rủi ro overfit | thấp | cao hơn: thử nhiều tập con trên cùng dữ liệu |

### Trên Adult

- `rfecv_n_features` = **10**: RFECV loại 3 thuộc tính `race` (bị loại đầu tiên), `sex`, `native-country`. F1 5-fold của Random Forest nhỏ ở 10 thuộc tính là **0.6661 ± 0.0105** (cao nhất). Từ k = 9 đến 13 các điểm chênh nhau chưa tới 0.005, nhỏ hơn độ lệch chuẩn 0.010 đến 0.013, nên "10 là tối ưu" không có nghĩa 10 tốt hơn hẳn 9 hay 13. Thời gian khoảng 23 đến 25 giây.
- Thứ hạng `rfe`: `capital-gain`, `education-num`, `relationship`, `marital-status`, `age`, `hours-per-week`, `capital-loss`, `fnlwgt`, `occupation`, `workclass`, `native-country`, `sex`, `race`.
- **RFE giữ `fnlwgt`** (hạng 8) vì estimator bên trong cũng là Random Forest, chịu cùng thiên vị impurity: một cột vô ích nhưng nhiều giá trị vẫn có thể sống sót qua các vòng loại. Nghĩa là RFE chỉ tốt bằng estimator mà nó dùng.
- **RFE không loại được cặp `marital-status`/`relationship`**: cả hai đều giữ (hạng 3 và 4). Ví dụ 4 thuộc tính A, B, C, D ở trên chỉ là kịch bản minh họa cơ chế; RF không bị đa cộng tuyến làm hỏng như hồi quy, nên không có lý do để RFE chủ động bỏ một trong hai (xem mục 10).

### Câu hỏi vấn đáp

**RFE khác lấy top-k importance ở đâu?**
RFE loại từng thuộc tính rồi huấn luyện lại, nên importance được tính lại khi tập thuộc tính đã đổi. Top-k importance lấy một lần từ mô hình trên toàn bộ thuộc tính.

**RFECV khác RFE ở điểm nào?**
RFE cần bạn nói trước giữ bao nhiêu thuộc tính. RFECV thử mọi số và dùng CV để chọn số cho điểm cao nhất.

---

## 8. Đọc đường F1 theo số đặc trưng

### Vấn đề đặt ra

Mỗi phương pháp cho thứ hạng, nhưng **giữ bao nhiêu thuộc tính** là đủ? Và phương pháp nào cho thứ hạng tốt hơn?

### Nó làm gì

Với mỗi phương pháp và mỗi k = 1…13: lấy top-k thuộc tính, tính F1 5-fold CV bằng **cùng** `Pipeline` (chuẩn hóa/mã hóa các cột được chọn → `LogisticRegression`) và **cùng** fold. Kết quả là một đường F1 theo k cho mỗi phương pháp, kèm dải ±1 độ lệch chuẩn (qua 5 fold). Đường ngang tại 0.6645 là F1 khi dùng cả 13 thuộc tính.

Cách đọc:

- F1 tăng mạnh khi thêm thuộc tính đầu tiên (thêm tín hiệu). Rồi **chững lại**: thêm thuộc tính không cải thiện thêm trong phạm vi nhiễu.
- Đường có thể **giảm nhẹ** hoặc dao động khi thêm cột yếu hoặc cột trùng thông tin.
- Nếu đường tiến sát hoặc vượt đường ngang ở k nhỏ thì bỏ các thuộc tính còn lại gần như **miễn phí**.

### Quy tắc chọn k "trong 1 độ lệch chuẩn"

Chọn k có F1 **cao nhất** thì thường lấy nhiều thuộc tính, trong khi chênh lệch so với k nhỏ hơn có thể chỉ là nhiễu của CV. Quy tắc đồ án: lấy **k nhỏ nhất** có F1 trung bình không kém F1 tốt nhất quá **1 độ lệch chuẩn**.

**Ví dụ (số giả định, chỉ để minh họa cách tính):** F1 trung bình ± độ lệch chuẩn theo k:

| k | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| F1 | 0.50 ± 0.01 | 0.60 ± 0.01 | 0.66 ± 0.01 | 0.668 ± 0.01 | 0.667 ± 0.01 |

Tốt nhất ở k = 4 (0.668, độ lệch 0.01). Ngưỡng $0.668 - 0.01 = 0.658$. k nhỏ nhất có F1 ≥ 0.658 là **k = 3** (0.66). Chọn 3 thuộc tính, đơn giản hơn mà không kém đáng kể.

Đây là quy tắc kinh nghiệm (heuristic). Nó ưu tiên **mô hình gọn** khi hiệu năng không phân biệt được. Lưu ý độ lệch chuẩn này là qua 5 fold, nên bản thân nó cũng là ước lượng thô.

### Trên Adult

F1 5-fold (`LogisticRegression`, train) theo k, một số giá trị:

| k | thống kê | MI | RF impurity | Gradient Boosting | RFE |
|---|---|---|---|---|---|
| 1 | 0.000 | 0.000 | 0.000 | 0.000 | 0.322 |
| 3 | 0.585 | 0.322 | 0.395 | **0.625** | **0.625** |
| 5 | 0.639 | 0.631 | 0.629 | 0.634 | 0.631 |
| 7 | 0.654 | 0.654 | 0.635 | 0.642 | 0.642 |
| 9 | 0.659 | 0.660 | 0.656 | **0.662** | 0.660 |
| 11 | 0.663 | 0.663 | 0.664 | 0.663 | 0.664 |
| 13 | 0.6645 | 0.6645 | 0.6645 | 0.6645 | 0.6645 |

Các điểm cần đọc:

- **Đường tăng gần như đơn điệu**: F1 tốt nhất của **mọi** phương pháp nằm ở k = 13 (0.6645 ± 0.0048). Không thuộc tính nào bỏ đi làm F1 tăng; chọn đặc trưng ở Adult chỉ đổi lấy **mô hình gọn**, không tăng F1.
- **k nhỏ nhất trong 1 độ lệch chuẩn** của F1 tốt nhất mỗi phương pháp: thống kê 10, MI 11, Random Forest 10, **Gradient Boosting 9**, RFE 10. GB đạt sớm nhất.
- **Khác biệt lớn nhất ở k nhỏ.** Ở k = 3, GB và RFE đạt 0.625, MI chỉ 0.322, RF 0.395. Giải thích từ thứ hạng: top 3 của MI là `relationship`, `marital-status`, `capital-gain`; hai thuộc tính đầu **trùng thông tin** (cặp VIF 34) nên một chỗ bị lãng phí, và thiếu `education-num`. Top 3 của RF có `fnlwgt` (vô ích) chiếm một chỗ. Top 3 của GB và RFE (`capital-gain`, `education-num`, `relationship`) bổ sung cho nhau.
- **k = 1, 2: F1 bằng 0** với hầu hết phương pháp. Mô hình chỉ có 1 đến 2 thuộc tính không đủ để đẩy xác suất dự đoán của dòng nào vượt ngưỡng 0.5, nên không đoán dòng nào là `>50K` và F1 của lớp thiểu số bằng 0. Đây không phải lỗi tính toán; chỉ cho thấy F1 nhạy với ngưỡng và lệch lớp ([file 01](01_chia-du-lieu.md)).
- Từ k ≥ 9 các phương pháp chênh nhau chưa tới 0.007 (nhỏ hơn độ lệch chuẩn giữa các fold), từ k = 11 chưa tới 0.002. Sự khác biệt giữa các phương pháp chỉ có ý nghĩa ở k nhỏ.

### Câu hỏi vấn đáp

**Vì sao chọn k nhỏ nhất trong 1 độ lệch chuẩn thay vì k cho F1 cao nhất?**
Chênh lệch nhỏ hơn độ lệch chuẩn của CV không phân biệt được với nhiễu. Khi đó chọn mô hình ít thuộc tính hơn: dễ giải thích, ít nguy cơ overfit, rẻ hơn.

**Đường ngang ở 0.6645 để làm gì?**
Là mốc "không chọn gì cả" (dùng cả 13 thuộc tính). Đường nào chạm mốc ở k nhỏ nghĩa là các thuộc tính còn lại không thêm giá trị.

---

## 9. Selection bias và vai trò của tập test

### Vấn đề đặt ra

Thứ hạng thuộc tính được tính từ **nhãn của tập train**, rồi F1 5-fold lại đo trên chính tập train đó. Các fold kiểm tra trong CV đã góp phần vào việc **chọn** thuộc tính, tức là có một dạng rò rỉ nhẹ ([file 01](01_chia-du-lieu.md)). Hệ quả là F1 CV của tập đã chọn hơi **lạc quan** so với dữ liệu mới. Đây là **selection bias**.

Ví dụ cực đoan để thấy cơ chế: có 1000 cột toàn nhiễu ngẫu nhiên, 100 dòng. Chọn 10 cột có tương quan cao nhất với nhãn trên cả 100 dòng, rồi CV trên các cột đó: điểm CV đẹp, nhưng trên dữ liệu mới là 50%. Cột được chọn vì nó **tình cờ** khớp nhãn của chính những dòng ta dùng để kiểm tra. Với Adult chỉ có 13 cột và n = 39073, bias rất nhỏ, nhưng nguyên tắc vẫn đúng và là điều giám khảo có thể hỏi.

### Cách phòng

- Tập **test** chưa từng được dùng để xếp hạng, chọn k hay chọn phương pháp. Nó được dùng **một lần** cho tập đặc trưng cuối: huấn luyện `Pipeline` trên toàn train, đo F1, precision, recall trên test; so với dùng cả 13 thuộc tính, cũng trên test.
- Nếu bạn chỉnh tập đặc trưng sau khi nhìn kết quả test, test không còn là test: nó trở thành một phần của tập huấn luyện, và con số mất ý nghĩa.
- Cách phòng chặt hơn, không làm trong đồ án này: đặt cả bước chọn đặc trưng **bên trong** `Pipeline` để mỗi fold tự chọn lại. Đồ án chấp nhận bias nhỏ và nêu rõ nó.

### Trên Adult: tập cuối và kết quả test

**Quy tắc chốt.** Trên toàn bảng 5 phương pháp × 13 giá trị k, F1 tốt nhất là 0.6645 ± 0.0048 (k = 13), nên ngưỡng là $0.6645 - 0.0048 = 0.6597$. Chọn cặp (phương pháp, k) có k nhỏ nhất vượt ngưỡng. Ở k = 9 chỉ **Gradient Boosting** (0.6620) vượt; thống kê (0.6594), MI (0.6595), RFE (0.6595) và RF (0.6560) đều thấp hơn một chút. Tập chọn (top 9 của GB): `relationship`, `capital-gain`, `education-num`, `age`, `capital-loss`, `hours-per-week`, `marital-status`, `occupation`, `workclass`. **Bỏ 4 thuộc tính: `fnlwgt`, `race`, `sex`, `native-country`**, đều là những cột xếp thấp hoặc bị tranh cãi ở mục 10.

**Test, dùng một lần** (9769 dòng):

| Tập | Số thuộc tính | F1 CV (train) | F1 test | Precision test | Recall test |
|---|---|---|---|---|---|
| Chọn lọc | 9 | 0.6620 | 0.6654 | 0.7320 | 0.6099 |
| Cả 13 thuộc tính | 13 | 0.6645 | 0.6676 | 0.7342 | 0.6121 |

- Bỏ 4 thuộc tính làm F1 test giảm **0.0022**, nhỏ hơn độ lệch chuẩn giữa các fold (0.0048). Mô hình 9 thuộc tính không kém đáng kể mô hình 13 thuộc tính, nhưng cũng **không tốt hơn**: lợi ích là mô hình gọn.
- Về selection bias: F1 CV của tập chọn (0.6620) không cao hơn F1 test (0.6654). Với chỉ 13 thuộc tính và hàng chục nghìn dòng, bias nhỏ nên không thấy dấu hiệu lạc quan rõ trong thí nghiệm này, dù lý thuyết cho rằng số trên train hơi lạc quan.
- Giới hạn: mọi quyết định đều dựa trên một mô hình đánh giá là hồi quy logistic; với mô hình khác (ví dụ cây), `fnlwgt` có thể có giá trị khác.

### Câu hỏi vấn đáp

**Chọn đặc trưng không tăng F1 thì làm để làm gì?**
Để có mô hình gọn hơn: ít cột (bỏ `native-country` loại luôn các cột mã hóa của nó), bớt cột nhiễu như `fnlwgt`, dễ giải thích hơn, huấn luyện nhanh hơn. Cái giá là F1 test giảm 0.0022 (0.6676 → 0.6654), nhỏ hơn nhiễu của CV (độ lệch chuẩn 0.0048).

**Bỏ `sex` có vấn đề gì không?**
Về độ chính xác thì không đáng kể: F1 test chỉ chênh 0.0022 khi bỏ cả 4 thuộc tính. `sex` là thuộc tính nhạy cảm; việc nên hay không nên dùng nó là chủ đề công bằng (fairness) của mô hình, nằm ngoài phạm vi đồ án này.

**Selection bias là gì?**
Là thiên lệch lạc quan của điểm CV khi thuộc tính được chọn bằng chính dữ liệu dùng để đánh giá. Cột nhiễu có thể "tình cờ" khớp nhãn nên được chọn, và điểm CV đo trên cùng dữ liệu đó trông đẹp hơn thực tế.

**Vì sao tập test chỉ dùng một lần?**
Mỗi lần nhìn test rồi chỉnh lại lựa chọn là test bị lọt vào quá trình chọn, điểm test hết khách quan. Dùng một lần, ở cuối, cho con số trung thực nhất.

---

## 10. So sánh ba nhóm phương pháp; liên hệ VIF qua cặp `marital-status`/`relationship`

### Bảng so sánh

| Tiêu chí | Filter (ANOVA, Chi-square, MI) | Importance RF/GB | RFECV |
|---|---|---|---|
| Tốc độ | Nhanh nhất (giây) | Trung bình | Chậm nhất (có ngân sách thời gian trong plan) |
| Xét tương tác giữa cột | Không | Một phần (qua cây) | Có (huấn luyện lại sau mỗi lần loại) |
| Xử lý cột trùng thông tin | Kém: cả hai cột đều được chấm cao | Điểm bị chia, cả hai trông trung bình | Về lý thuyết tốt hơn (loại lần lượt); ở Adult vẫn giữ cả hai |
| Phụ thuộc mô hình | Không | Có (RF khác GB) | Có (estimator của RFE) |
| Rủi ro overfit | Thấp | Trung bình (impurity thiên vị cột nhiều giá trị) | Cao nhất: thử nhiều tập con |
| Chọn số đặc trưng | Không (phải thử k) | Không (phải thử k) | Có (RFECV) |

### Liên hệ VIF: cặp `marital-status` và `relationship`

Ở bước 06, VIF lớn nhất là **34.4**, thuộc cột `marital-status_Married-civ-spouse` ([file 09](09_ma-hoa.md)). Nguyên nhân là `marital-status` và `relationship` chồng lấn nhau: người có `relationship` là `Husband` hoặc `Wife` hầu như luôn có `marital-status` là đã kết hôn.

Hai thuộc tính này đều liên quan mạnh đến `income`. Kết quả thật:

| Phương pháp | Hạng của `relationship` | Hạng của `marital-status` |
|---|---|---|
| thống kê | 1 | 2 |
| MI | 1 | 2 |
| RFE | 3 | 4 |
| Random Forest | 5 | 7 |
| Gradient Boosting | 1 | 7 |

**Cả 5 phương pháp đều giữ cả hai trong top 7**; không phương pháp nào loại được cặp này, và cả hai có mặt trong tập cuối. Giải thích:

- **Filter** (thống kê, MI) chấm từng cột riêng, nên cả hai cùng được điểm cao. Đúng như dự đoán: filter không biết hai cột nói lại cùng một điều.
- **Cây (RF, GB, và RFE dùng RF bên trong)** không bị đa cộng tuyến làm hỏng như hồi quy tuyến tính, nên không có lý do để tránh cả hai. Thứ hạng của hai cột có dịch đi (GB: 1 và 7), nhưng không bị loại.
- Ví dụ A/B/C/D ở mục 7 là kịch bản minh họa cơ chế RFE; với Adult và RF bên trong, RFE **không** bỏ một trong hai.

Hệ quả: chọn đặc trưng **không chữa được** VIF 34.4. Hai cột trùng thông tin vẫn ảnh hưởng đến việc diễn giải hệ số của hồi quy logistic, nhưng ít ảnh hưởng đến F1. Đây cũng là lý do ở k nhỏ (k = 3), MI kém (0.322): top 3 của nó có cả hai cột trùng nhau, lãng phí một chỗ.

### Thứ hạng đồng thuận (Spearman)

Spearman giữa 5 thứ hạng: cao nhất **Gradient Boosting với RFE (0.90)**, MI với RFE (0.87), thống kê với MI (0.85); thấp nhất **thống kê với Random Forest (0.27)**, chủ yếu do `fnlwgt` (hạng 13 và hạng 1) và `occupation` (hạng 3 và hạng 8). Random Forest impurity là thứ hạng "lạc loài" nhất. Mọi phương pháp đều xếp `relationship`, `capital-gain`, `education-num` trong top 5 (hạng trung bình 2.2, 2.8, 3.6) và `race`, `native-country` trong 3 hạng cuối. `fnlwgt` bị tranh cãi nhất: hạng 1 (RF), 8 (MI, RFE), 11 (GB), 13 (thống kê).

### Câu hỏi vấn đáp

**Vì sao filter có thể giữ hai cột trùng thông tin?**
Vì nó chấm từng cột độc lập với nhãn, không so hai cột với nhau. Hai cột trùng thông tin cùng liên quan mạnh đến nhãn thì cùng được điểm cao. VIF ([file 09](09_ma-hoa.md)) mới là công cụ phát hiện trùng lặp giữa các cột.

**Trong ba nhóm, nhóm nào nên dùng khi cần nhanh, nhóm nào khi cần chính xác?**
Filter khi cần nhanh và làm bước sàng lọc đầu. RFECV khi chấp nhận chạy lâu để chọn luôn số đặc trưng (nhưng nó thừa hưởng thiên vị của estimator: RFE dùng RF vẫn giữ `fnlwgt`). Importance của RF/GB ở giữa. Dù phương pháp nào, nên kiểm chứng bằng đường F1 CV và tập test.

---

## Tóm tắt thuật ngữ

| Thuật ngữ | Nghĩa ngắn |
|---|---|
| Lựa chọn đặc trưng (feature selection) | Giữ một tập con thuộc tính, bỏ phần còn lại |
| Filter / Embedded / Wrapper | Chấm bằng thống kê / lấy điểm từ mô hình khi học / thử nhiều tập con bằng cách huấn luyện lặp lại |
| SST, SSB, SSW | Tổng biến thiên, giữa các nhóm, trong từng nhóm; SST = SSB + SSW |
| η (eta), $\eta^2$ | $\sqrt{SSB/SST}$ và $SSB/SST$; độ lớn hiệu ứng cho cột số |
| Cramér's V | Độ lớn hiệu ứng cho cột phân loại, trong [0, 1] |
| Mutual Information (MI) | Mức giảm bất định về nhãn khi biết thuộc tính; bắt được cả phụ thuộc phi tuyến |
| Entropy | Độ bất định của một biến |
| Cây quyết định, Random Forest, Gradient Boosting | Chuỗi câu hỏi có/không; rừng cây độc lập bỏ phiếu; các cây nối tiếp sửa lỗi nhau |
| Gini, độ tạp (impurity) | Mức lẫn lộn nhãn trong một nút của cây |
| Impurity importance | Tổng độ giảm tạp mà thuộc tính tạo ra; thiên vị cột nhiều giá trị |
| Permutation importance | Mức tụt điểm khi xáo trộn một cột, đo trên dữ liệu chưa thấy |
| RFE / RFECV | Loại đệ quy thuộc tính yếu nhất; thêm CV để chọn số thuộc tính |
| Quy tắc 1 độ lệch chuẩn | Chọn k nhỏ nhất có F1 không kém F1 tốt nhất quá 1 độ lệch chuẩn |
| Selection bias | Điểm CV lạc quan vì thuộc tính được chọn bằng chính dữ liệu đánh giá |
