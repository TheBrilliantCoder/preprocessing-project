# 02. Kiểm định giả thuyết và phân phối chuẩn

Tài liệu cho [bước 01](../plans/01_eda-phan-phoi-tuong-quan.md). Số liệu tính trên **train** (n = 39073, xem [file 01](01_chia-du-lieu.md)) trong [book/01_EDA_tabular.ipynb](../../book/01_EDA_tabular.ipynb).

Câu hỏi của cả file: **các cột số của Adult có theo phân phối chuẩn không, và nếu không thì lệch nhiều hay ít?** Đề bài yêu cầu trả lời để chọn phương pháp chuẩn hóa (scaling, tức đưa các cột về thang đo phù hợp) ở bước sau.

Thứ tự đọc: kiểm định giả thuyết → phân phối chuẩn → skewness, kurtosis → hai phép kiểm định → vấn đề n lớn → biểu đồ.

---

## 1. Kiểm định giả thuyết (hypothesis testing)

### Vấn đề đặt ra

Dữ liệu luôn có dao động ngẫu nhiên. Biểu đồ trông "hơi lệch" có thể do dữ liệu lệch thật, cũng có thể do may rủi. Ta cần một quy tắc khách quan để phân biệt.

### Nó làm gì

1. Đặt hai giả thuyết:
   - **H0** (giả thuyết không, null hypothesis): điều mặc định. Ở đây: "dữ liệu đến từ phân phối chuẩn".
   - **H1** (đối thuyết): "dữ liệu không đến từ phân phối chuẩn".
2. Tính một **thống kê kiểm định** (test statistic): một con số đo dữ liệu khác H0 bao nhiêu.
3. Tính **p-value**: **nếu H0 đúng**, xác suất thu được thống kê cực đoan bằng hoặc hơn con số vừa tính.
4. So với **mức ý nghĩa** (significance level) α = 0.05, chọn trước:

| Kết quả | Quyết định | Ý nghĩa |
|---|---|---|
| p < 0.05 | Bác bỏ H0 | Có bằng chứng dữ liệu không chuẩn |
| p ≥ 0.05 | Không bác bỏ H0 | Chưa đủ bằng chứng. **Không** chứng minh được dữ liệu chuẩn |

α là xác suất bác bỏ nhầm mà ta chấp nhận: H0 đúng nhưng vẫn bị bác bỏ trong khoảng 5% số lần.

### Ưu điểm và nhược điểm

- **Ưu:** có quy tắc rõ, lặp lại được. Ví dụ: tung đồng xu 100 lần ra 90 mặt ngửa, p rất nhỏ, kết luận đồng xu lệch.
- **Nhược:** chỉ nói **có bằng chứng khác biệt hay không**, không nói khác biệt **lớn cỡ nào** (xem mục 6). Ngưỡng 0.05 là quy ước.

### Câu hỏi vấn đáp

**p-value có phải xác suất H0 đúng không?**
Không. Nó là xác suất thấy dữ liệu cực đoan như vậy khi **giả sử** H0 đúng.

**p = 0.3 thì kết luận dữ liệu chuẩn được không?**
Chỉ nói được là không đủ bằng chứng để bác bỏ. Cỡ mẫu nhỏ thường cho p lớn dù dữ liệu không chuẩn.

---

## 2. Phân phối chuẩn (normal distribution)

### Vấn đề đặt ra

**Phân phối** (distribution) mô tả các giá trị của một cột xuất hiện dày hay thưa ở đâu. Nhiều công cụ thống kê và một số bước tiền xử lý hoạt động tốt nhất khi dữ liệu gần chuẩn, nên cần biết cột của mình có dạng đó không.

### Nó là gì

Đường cong hình chuông, đối xứng, xác định bởi trung bình μ (tâm) và độ lệch chuẩn σ (độ rộng):

$$f(x) = \frac{1}{\sigma\sqrt{2\pi}} \exp\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$$

Quy tắc dễ nhớ: khoảng 68% giá trị nằm trong μ ± σ, 95% trong μ ± 2σ, 99.7% trong μ ± 3σ.

### Ưu điểm và nhược điểm của giả định chuẩn

- **Ưu:** chỉ cần hai số là mô tả được cả cột. Ví dụ nếu chiều cao chuẩn với μ = 170, σ = 6 thì khoảng 95% người cao 158 đến 182.
- **Nhược:** dữ liệu thật thường không chuẩn. `capital-gain` có 91.84% giá trị bằng 0, phần còn lại trải đến gần 100000: không thể mô tả bằng hình chuông.

### Câu hỏi vấn đáp

**Dữ liệu không chuẩn có phải là dữ liệu xấu không?**
Không. Đó là đặc điểm tự nhiên (thu nhập từ đầu tư thường rất lệch). Nó chỉ ảnh hưởng đến việc chọn phương pháp.

---

## 3. Độ lệch (skewness) và độ nhọn (kurtosis)

### Vấn đề đặt ra

Biết "không chuẩn" chưa đủ. Cần con số cho biết khác **theo kiểu nào** và **bao nhiêu**.

### Nó làm gì

Đặt $m_k = \frac{1}{n}\sum_{i=1}^{n}(x_i-\bar{x})^k$, với $x_i$ là giá trị thứ i, $\bar{x}$ là trung bình, n là số giá trị.

**Skewness** đo độ bất đối xứng:

$$g_1 = \frac{m_3}{m_2^{3/2}}$$

| g1 | Hình dạng |
|---|---|
| ≈ 0 | Gần đối xứng |
| > 0 | Đuôi dài bên **phải** (lệch phải) |
| < 0 | Đuôi dài bên **trái** (lệch trái) |

Mốc tham khảo thường dùng (quy ước, không phải định luật): |g1| < 0.5 lệch nhẹ, 0.5 đến 1 lệch vừa, > 1 lệch mạnh.

**Kurtosis** đo độ nặng của đuôi (hay gặp giá trị rất xa trung bình đến mức nào):

$$g_2 = \frac{m_4}{m_2^{2}}, \qquad \text{excess kurtosis} = g_2 - 3$$

Phân phối chuẩn có g2 = 3. `scipy.stats.kurtosis` mặc định trả về **excess**, nên chuẩn = 0. Dương: đuôi nặng, thường kèm đỉnh nhọn. Âm: đuôi mỏng.

### Ví dụ tính tay

Skewness của `[1, 2, 3, 4, 10]`: trung bình 4, độ lệch `-3, -2, -1, 0, 6`.

- m2 = (9+4+1+0+36)/5 = 10
- m3 = (-27-8-1+0+216)/5 = 36
- g1 = 36 / 10^1.5 ≈ **1.14**: lệch phải do số 10.

Hai dãy cùng skewness bằng 0 nhưng khác hẳn kurtosis:

| Dãy | m2 | m4 | Excess kurtosis |
|---|---|---|---|
| `[-1, -1, 1, 1]` | 1 | 1 | **-2** (không có đuôi) |
| `[-5, 0, 0, 0, 0, 0, 0, 0, 0, 5]` | 5 | 125 | **+2** (đỉnh nhọn ở 0, có giá trị xa) |

Kết luận: đối xứng (skew = 0) **chưa** đủ để gọi là chuẩn.

Kết quả trên train (`normality_results`):

| Cột | Skewness | Excess kurtosis | Đọc |
|---|---|---|---|
| `capital-gain` | 12.23 | 162.51 | Lệch phải cực mạnh, đuôi cực nặng |
| `capital-loss` | 4.60 | 20.34 | Lệch phải rất mạnh, đuôi rất nặng |
| `fnlwgt` | 1.42 | 6.05 | Lệch phải mạnh, đuôi nặng |
| `age` | 0.56 | -0.18 | Lệch phải vừa, đuôi hơi mỏng hơn chuẩn |
| `education-num` | -0.33 | 0.64 | Lệch trái nhẹ, gần chuẩn về đuôi |
| `hours-per-week` | 0.23 | 2.92 | Gần đối xứng nhưng đuôi nặng, đỉnh nhọn |

### Ưu điểm và nhược điểm

- **Ưu:** đo **mức độ**, không phụ thuộc đơn vị đo nên so được giữa các cột.
- **Nhược:** dùng lũy thừa 3 và 4 nên rất nhạy với **ngoại lai** (outlier, giá trị xa bất thường). Một con số không mô tả hết hình dạng, ví dụ không cho biết có nhiều đỉnh.

### Câu hỏi vấn đáp

**Lệch phải thì trung bình và trung vị thế nào?**
Thường trung bình > trung vị, vì đuôi phải kéo trung bình lên. Với `capital-gain`, trung vị là 0 (hơn nửa dữ liệu bằng 0) còn trung bình lớn hơn 0.

**`hours-per-week` skew chỉ 0.23, vì sao vẫn không chuẩn?**
Vì còn hình dạng khác: excess kurtosis 2.92 (chuẩn là 0), và 46.50% giá trị đúng bằng 40 tạo đỉnh rất nhọn.

---

## 4. Kiểm định Shapiro-Wilk

Đồ án **không dùng** phép này trên train (n = 39073 > 5000), nhưng đề bài quy định dùng khi n ≤ 5000 và code chọn kiểm định theo n.

### Vấn đề đặt ra

Cần kiểm định H0 "dữ liệu chuẩn" với mẫu nhỏ hoặc vừa.

### Nó làm gì

1. Sắp dữ liệu tăng dần: $x_{(1)} \le \dots \le x_{(n)}$.
2. So các giá trị này với vị trí mà một mẫu chuẩn được kỳ vọng sẽ có.

$$W = \frac{\left(\sum_i a_i x_{(i)}\right)^2}{\sum_i (x_i-\bar{x})^2}$$

$a_i$ là các hệ số tính sẵn từ phân phối chuẩn. W nằm trong (0, 1]. W gần 1: dữ liệu khớp dạng chuẩn. W nhỏ cho p-value nhỏ, bác bỏ H0. Trong code: `stats.shapiro(values)`.

### Ưu điểm và nhược điểm

- **Ưu:** phát hiện sai khác tốt (độ mạnh kiểm định, power, cao), nhất là với mẫu nhỏ. Ví dụ với vài chục dòng, nó thường nhận ra phân phối lệch tốt hơn nhiều phép khác.
- **Nhược:** SciPy cảnh báo khi n > 5000 thì W vẫn tính đúng nhưng **p-value có thể không chính xác**. Chỉ cho một con số, không nói lệch kiểu gì.

### Câu hỏi vấn đáp

**Vì sao không dùng Shapiro-Wilk cho Adult?**
Train có 39073 > 5000 dòng. Đề quy định D'Agostino-Pearson, và p-value của Shapiro-Wilk trong SciPy không bảo đảm chính xác ở cỡ này.

---

## 5. Kiểm định D'Agostino-Pearson

### Vấn đề đặt ra

Cần kiểm định chuẩn cho mẫu lớn như Adult.

### Nó làm gì

Chuẩn thì skewness ≈ 0 và excess kurtosis ≈ 0. Phép này đo dữ liệu lệch khỏi **cả hai** mốc đó:

1. Tính skewness và kurtosis.
2. Đổi mỗi số thành **điểm z** (z-score): $Z(\text{skew})$ và $Z(\text{kurt})$, cho biết nó cách giá trị kỳ vọng dưới H0 bao nhiêu độ lệch chuẩn (công thức biến đổi do SciPy lo).
3. Gộp lại:

$$K^2 = Z(\text{skew})^2 + Z(\text{kurt})^2$$

4. Dưới H0, K² xấp xỉ phân phối **chi bình phương** (χ²) 2 bậc tự do. K² > 5.99 thì p < 0.05.

Trong code: `stats.normaltest(values)`. Cần n ≥ 20 để xấp xỉ đáng tin.

Mẹo tính: riêng với 2 bậc tự do, $p = e^{-K^2/2}$. Với `education-num`, K² = 1051.85 nên p = e^(-525.9) ≈ 3.9 × 10^(-229), đúng như notebook in ra. Các cột khác K² lớn hơn, p nhỏ đến mức máy tính làm tròn thành `0.000000e+00`. Đó **không phải** xác suất bằng 0 theo nghĩa toán học.

Kết quả trên train:

| Cột | K² | p-value | Kết luận |
|---|---|---|---|
| `age` | 1851.16 | ≈ 0 | Không chuẩn |
| `fnlwgt` | 12539.37 | ≈ 0 | Không chuẩn |
| `education-num` | 1051.85 | 3.9e-229 | Không chuẩn |
| `capital-gain` | 66917.96 | ≈ 0 | Không chuẩn |
| `capital-loss` | 35187.88 | ≈ 0 | Không chuẩn |
| `hours-per-week` | 3026.33 | ≈ 0 | Không chuẩn |

Phân tích thêm `hours-per-week`: từ n và skewness tính được Z(skew)² ≈ 340, vậy Z(kurt)² = 3026 − 340 ≈ 2686. Phần lớn bằng chứng đến từ **kurtosis**, không phải độ lệch.

### Ưu điểm và nhược điểm

- **Ưu:** phù hợp mẫu lớn, tính nhanh, tách được đóng góp của skewness và kurtosis. Ví dụ `hours-per-week` ở trên.
- **Nhược:** chỉ nhìn hai đặc trưng hình dạng, một phân phối không chuẩn mà skew và kurtosis đều giống chuẩn sẽ lọt qua. Kém tin cậy khi mẫu rất nhỏ. Quá nhạy khi n lớn (mục 6).

### So sánh với Shapiro-Wilk

| Tiêu chí | Shapiro-Wilk | D'Agostino-Pearson |
|---|---|---|
| Ý tưởng | So dữ liệu đã sắp xếp với vị trí kỳ vọng của mẫu chuẩn | Gộp skewness và kurtosis |
| Cỡ mẫu theo đề | n ≤ 5000 | n > 5000 |
| Mạnh ở | Mẫu nhỏ, nhiều kiểu sai khác | Mẫu lớn, sai khác về độ lệch và đuôi |
| Biết lệch kiểu gì | Không | Một phần (qua hai thành phần) |
| Hàm SciPy | `shapiro` | `normaltest` |
| Nhạy quá mức khi n lớn | Có | Có |

### Câu hỏi vấn đáp

**H0 của D'Agostino-Pearson là gì?**
Dữ liệu đến từ phân phối chuẩn. p < 0.05 thì bác bỏ.

**Vì sao gộp cả skewness và kurtosis?**
Vì phân phối có thể đối xứng mà vẫn không chuẩn do đuôi quá nặng hoặc quá mỏng.

**D'Agostino-Pearson có tránh được vấn đề n lớn không?**
Không. Mọi kiểm định chuẩn đều nhạy dần khi n tăng. Đề chọn nó cho n lớn vì cách tính p-value vẫn dùng được.

---

## 6. Vì sao n lớn làm kiểm định "quá nhạy"

### Vấn đề đặt ra

Cả 6 cột đều có p ≈ 0, kể cả `hours-per-week` (skew 0.23) lẫn `capital-gain` (skew 12.23). Nếu chỉ nhìn p-value thì không phân biệt được hai cột này.

### Cơ chế

Càng nhiều dữ liệu, ước lượng càng chính xác. **Sai số chuẩn** (standard error, mức dao động ngẫu nhiên của ước lượng) của skewness dưới H0 xấp xỉ $\sqrt{6/n}$. Điểm z ≈ skewness / sai số chuẩn.

Cùng skewness 0.231, chỉ xét thành phần độ lệch:

| n | Sai số chuẩn | z xấp xỉ | Kết luận về độ lệch |
|---|---|---|---|
| 100 | 0.245 | 0.9 | Không phân biệt được với 0 |
| 39073 | 0.0124 | 18.7 | Khác 0 rất rõ |

Độ lệch không đổi, chỉ độ chắc chắn tăng.

### Cách xử lý

Tách hai câu hỏi:

| Câu hỏi | Công cụ |
|---|---|
| Dữ liệu **có** khác chuẩn không? | p-value |
| Khác **nhiều hay ít**, kiểu nào? | Skewness, kurtosis, histogram, Q-Q plot |

### Ưu và nhược của việc kết hợp

- **Ưu:** quyết định xử lý dựa trên mức độ thật. Ví dụ `capital-gain` cần cách xử lý khác hẳn `hours-per-week`.
- **Nhược:** đọc biểu đồ có phần chủ quan.

### Câu hỏi vấn đáp

**p-value nhỏ hơn có nghĩa là lệch nhiều hơn không?**
p-value phụ thuộc cả mức lệch lẫn cỡ mẫu. Cùng một mức lệch, n lớn cho p nhỏ hơn. Muốn đo mức lệch thì dùng skewness, kurtosis.

**Đã biết kiểm định luôn bác bỏ, sao còn làm?**
Đề yêu cầu, và nó là kết luận chính thức "chuẩn hay không". Nhưng nó phải đi cùng thước đo mức độ.

---

## 7. Histogram và Q-Q plot

### Vấn đề đặt ra

Cần **nhìn thấy** hình dạng phân phối: đỉnh, đuôi, giá trị lặp, khoảng trống.

### Nó làm gì

**Histogram:** chia trục giá trị thành các khoảng bằng nhau (bin, notebook dùng 50), mỗi cột cao bằng số dòng rơi vào khoảng đó. So bằng mắt với hình chuông.

**Q-Q plot** (quantile-quantile): so **phân vị** (quantile, giá trị mà một tỉ lệ dữ liệu nhỏ hơn nó) của dữ liệu với phân vị của phân phối chuẩn.

1. Sắp dữ liệu tăng dần.
2. Với mỗi vị trí, tính giá trị mà phân phối chuẩn kỳ vọng ở đó. Ví dụ mẫu 5 điểm ứng với khoảng -1.28, -0.52, 0, 0.52, 1.28 (`stats.probplot` dùng vị trí hơi khác một chút).
3. Vẽ mỗi điểm: trục ngang là phân vị lý thuyết, trục dọc là giá trị thật. Đường đỏ là đường tham chiếu.

| Hình dạng điểm | Ý nghĩa |
|---|---|
| Bám đường thẳng | Gần chuẩn |
| Cong lõm lên (hai đầu đều nằm trên đường) | Lệch phải |
| Cong úp xuống (hai đầu đều nằm dưới đường) | Lệch trái |
| Đầu trái dưới đường, đầu phải trên đường | Đuôi nặng |
| Đầu trái trên đường, đầu phải dưới đường | Đuôi mỏng |
| Bậc thang | Dữ liệu rời rạc, nhiều giá trị lặp |
| Đoạn nằm ngang dài | Rất nhiều dòng cùng một giá trị |

### Đọc biểu đồ của Adult

| Cột | Histogram | Q-Q plot |
|---|---|---|
| `age` | Một khối rộng, đuôi phải, bắt đầu đột ngột ở 17. Các cột cao thấp xen kẽ chủ yếu do tuổi là số nguyên mà bin rộng khoảng 1.5 | Cong ở hai đầu, đầu trái bị chặn ở 17, đầu phải phẳng ở 90. Giữa khá sát đường |
| `fnlwgt` | Một đỉnh, đuôi phải rất dài | Đầu phải vọt lên xa đường: lệch phải |
| `education-num` | Vài vạch rời, cao nhất ở 9 (32.20%) | Bậc thang: chỉ có các mức nguyên 1 đến 16 |
| `capital-gain` | Gần như một cột tại 0 (91.84%) | Đoạn phẳng dài ở 0, rồi tăng vọt, có cụm sát 100000 |
| `capital-loss` | Gần như một cột tại 0 (95.36%), cụm nhỏ quanh 2000 | Phẳng ở 0 rồi nhảy bậc lên trên 1000 |
| `hours-per-week` | Đỉnh rất cao ở 40 (46.50%) | Đoạn ngang ở 40, hai đầu tách khỏi đường |

Cột kiểu `capital-gain`, `capital-loss` gọi là **dồn tại 0** (zero-inflated).

### Ưu điểm và nhược điểm

- **Histogram.** Ưu: trực quan, dễ giải thích. Nhược: hình đổi theo số bin; một giá trị cực lớn làm phần còn lại bị ép lại, ví dụ `capital-gain` gần như chỉ thấy một cột.
- **Q-Q plot.** Ưu: thấy rõ sai khác ở đuôi, không phải chọn bin. Nhược: khó đọc với người mới; không cho một con số kết luận.

### So sánh với kiểm định

| Tiêu chí | Shapiro-Wilk / D'Agostino-Pearson | Histogram | Q-Q plot |
|---|---|---|---|
| Đầu ra | Thống kê và p-value | Hình dạng tổng thể | Sai khác so với chuẩn |
| Khách quan | Cao | Thấp | Thấp |
| Cho biết mức độ, kiểu lệch | Hạn chế | Có | Có, rõ ở đuôi |
| Bị cỡ mẫu chi phối kết luận | Có | Ít | Ít |

### Liên hệ với bước chuẩn hóa

Cột lệch mạnh hoặc dồn tại 0 là lý do cân nhắc các cách chuẩn hóa ít bị giá trị cực đoan chi phối (như Robust hoặc Quantile). Đây mới là gợi ý sơ bộ, sẽ giải thích và kiểm chứng ở bước chuẩn hóa.

Một bẫy cần nhớ: Robust Scaling chia cho **IQR** (khoảng tứ phân vị: phân vị 75% trừ phân vị 25%). `capital-gain` và `capital-loss` có hơn 75% giá trị bằng 0 nên cả hai phân vị đều bằng 0, IQR = 0, và Robust không co giãn được hai cột này theo IQR.

### Câu hỏi vấn đáp

**Trong Q-Q plot, điểm nằm trên đường thẳng nghĩa là gì?**
Phân vị của dữ liệu khớp phân vị của phân phối chuẩn, tức dữ liệu gần chuẩn ở vùng đó.

**Đoạn nằm ngang trong Q-Q plot của `capital-gain` nói gì?**
Rất nhiều dòng có cùng giá trị 0 (91.84%).

**Vì sao cần cả histogram lẫn Q-Q plot?**
Histogram cho thấy hình dạng chung và các đỉnh. Q-Q plot cho thấy rõ đuôi lệch khỏi chuẩn thế nào.
