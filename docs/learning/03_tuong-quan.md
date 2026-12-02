# 03. Tương quan và đa cộng tuyến

Tài liệu cho [bước 01](../plans/01_eda-phan-phoi-tuong-quan.md). Số liệu tính trên **train** ([file 01](01_chia-du-lieu.md)) trong [book/01_EDA_tabular.ipynb](../../book/01_EDA_tabular.ipynb).

**Tương quan** (correlation) đo hai cột "đi cùng nhau" đến mức nào, bằng một số từ -1 đến 1:

- Gần **1**: cột này tăng thì cột kia tăng.
- Gần **-1**: cột này tăng thì cột kia giảm.
- Gần **0**: không thấy xu hướng theo kiểu mà hệ số đó đo.

**Heatmap** là bảng các hệ số cho mọi cặp cột, tô màu theo giá trị (notebook: đỏ là dương, xanh là âm). Đường chéo luôn bằng 1 vì là cột so với chính nó. Bảng đối xứng nên mỗi cặp chỉ cần đọc một lần.

---

## 1. Hệ số tương quan Pearson

### Vấn đề đặt ra

Nếu hai cột mang gần như cùng thông tin, ta đang giữ cột thừa và có thể gây hại cho mô hình (mục 4). Cần một con số để tìm các cặp như vậy.

### Nó làm gì

Đo mức độ hai cột có quan hệ **tuyến tính** (linear), tức các điểm (x, y) bám quanh một **đường thẳng**.

$$r = \frac{\sum_i (x_i-\bar{x})(y_i-\bar{y})}{\sqrt{\sum_i (x_i-\bar{x})^2}\,\sqrt{\sum_i (y_i-\bar{y})^2}}$$

- $x_i, y_i$: giá trị hai cột ở dòng i.
- $\bar{x}, \bar{y}$: trung bình hai cột.
- Tử số: dương nếu x và y thường cùng nằm trên (hoặc cùng dưới) trung bình.
- Mẫu số: đưa kết quả về khoảng [-1, 1], không phụ thuộc đơn vị.

Trong code: `X_train[numeric_columns].corr(method="pearson")`.

### Ví dụ tính tay

x = `[1, 2, 3, 4, 5]`, y = `[1, 2, 3, 4, 100]`. Trung bình: 3 và 22.

| x − 3 | y − 22 | Tích | (x − 3)² | (y − 22)² |
|---|---|---|---|---|
| -2 | -21 | 42 | 4 | 441 |
| -1 | -20 | 20 | 1 | 400 |
| 0 | -19 | 0 | 0 | 361 |
| 1 | -18 | -18 | 1 | 324 |
| 2 | 78 | 156 | 4 | 6084 |
| **Tổng** | | **200** | **10** | **7610** |

r = 200 / √(10 × 7610) ≈ **0.725**. y luôn tăng khi x tăng, nhưng r chưa đạt 1 vì các điểm không nằm trên đường thẳng.

### Ưu điểm và nhược điểm

- **Ưu:** đơn giản, phổ biến, giữ thông tin về khoảng cách giữa các giá trị. Gắn trực tiếp với quan hệ tuyến tính mà các mô hình tuyến tính khai thác.
- **Nhược:**
  - Nhạy với **ngoại lai**. x = `[1,2,3,4,5,100]`, y = `[5,4,3,2,1,100]`: năm điểm đầu giảm rõ rệt, nhưng một điểm (100, 100) kéo r lên **≈ 0.997**.
  - Bỏ sót quan hệ cong. x = `[-2,-1,0,1,2]`, y = x²: y phụ thuộc hoàn toàn vào x mà r = **0**.
  - Tương quan **không phải** nhân quả.

### Câu hỏi vấn đáp

**r = 0 có nghĩa hai biến độc lập không?**
Không. Chỉ là không có quan hệ tuyến tính. Ví dụ y = x² ở trên.

**Pearson có yêu cầu dữ liệu chuẩn không?**
Tính r thì không. Nhưng với dữ liệu lệch mạnh, nhiều ngoại lai, r dễ bị vài điểm chi phối, và các kiểm định p-value kèm theo r có giả định về phân phối. Vì vậy đồ án xem thêm Spearman.

---

## 2. Hệ số tương quan Spearman

### Vấn đề đặt ra

Quan hệ có thể một chiều nhưng không thẳng, và dữ liệu Adult có giá trị cực lớn (như ở `capital-gain`). Cần một thước đo ít bị chúng chi phối.

### Nó làm gì

Đo quan hệ **đơn điệu** (monotonic): x tăng thì y luôn có xu hướng tăng (hoặc luôn giảm), không cần theo đường thẳng.

1. Thay mỗi giá trị bằng **thứ hạng** (rank) trong cột: nhỏ nhất hạng 1.
2. Giá trị trùng nhau nhận hạng trung bình. `[20, 30, 30, 50]` thành `[1, 2.5, 2.5, 4]`.
3. Tính **Pearson trên các thứ hạng**.

$$\rho = r\big(\text{rank}(x), \text{rank}(y)\big)$$

Khi **không có** giá trị trùng, có công thức tắt, với $d_i$ là hiệu hai thứ hạng của dòng i:

$$\rho = 1 - \frac{6\sum_i d_i^2}{n(n^2-1)}$$

Adult có rất nhiều giá trị trùng nên không dùng công thức tắt. Trong code: `.corr(method="spearman")`.

### Ví dụ tính tay

- x = `[1,2,3,4,5]`, y = `[1,2,3,4,100]`: hạng hai cột giống hệt, mọi d = 0, **ρ = 1** (Pearson chỉ 0.725).
- Ví dụ có ngoại lai: hạng x = `1,2,3,4,5,6`, hạng y = `5,4,3,2,1,6`. d = `-4,-2,0,2,4,0`, Σd² = 40, ρ = 1 − 6×40 / (6×35) ≈ **-0.14** (Pearson 0.997). Điểm (100, 100) chỉ còn được tính là "hạng 6".

### Ưu điểm và nhược điểm

- **Ưu:** bắt được quan hệ đơn điệu cong, ít nhạy với ngoại lai, dùng được cho dữ liệu có thứ tự như `education-num`.
- **Nhược:**
  - Mất thông tin khoảng cách: 100 và 5.0001 đều chỉ là "hạng lớn hơn 4".
  - Vẫn bỏ sót quan hệ không đơn điệu: với y = x² ở trên, ρ = 0.
  - Cột có quá nhiều giá trị trùng (`capital-gain`: 91.84% bằng 0) làm phần lớn dòng chung một hạng, hệ số kém chi tiết.

### So sánh với Pearson

| Tiêu chí | Pearson | Spearman |
|---|---|---|
| Đo quan hệ | Tuyến tính | Đơn điệu |
| Tính trên | Giá trị gốc | Thứ hạng |
| Nhạy với ngoại lai | Cao | Thấp |
| Biến đổi tăng dần như log (với số dương) | Hệ số thay đổi | Không đổi |
| Giá trị tuyệt đối lớn nhất trên Adult (train) | 0.147 | 0.168 |

### Câu hỏi vấn đáp

**Khác nhau giữa Pearson và Spearman?**
Pearson đo quan hệ đường thẳng trên giá trị gốc. Spearman đo quan hệ một chiều trên thứ hạng nên chịu ngoại lai tốt hơn.

**Spearman = 1 nghĩa là gì?**
Thứ hạng hai cột trùng khớp: x tăng thì y tăng ở mọi cặp điểm, dù không nhất thiết theo đường thẳng.

---

## 3. Khi nào hai hệ số lệch nhau, và kết quả trên Adult

### Vấn đề đặt ra

So hai hệ số giúp phát hiện điều một hệ số không nói được.

### Cách đọc

| Tình huống | Gợi ý |
|---|---|
| Spearman lớn hơn rõ rệt | Quan hệ đơn điệu nhưng cong, hoặc đuôi/ngoại lai làm yếu Pearson |
| Pearson lớn hơn rõ rệt | Vài giá trị cực đoan có thể đang tạo ra tương quan |
| Hai số gần nhau | Không có dấu hiệu cong hay ngoại lai làm lệch (chưa chứng minh là không có) |

Đây là **gợi ý** để vẽ biểu đồ kiểm tra, không phải kết luận.

### Kết quả (các cặp lệch nhiều nhất)

| Cặp | Pearson | Spearman | Chênh |
|---|---|---|---|
| `age` vs `hours-per-week` | 0.066 | 0.142 | 0.076 |
| `age` vs `capital-gain` | 0.075 | 0.121 | 0.046 |
| `capital-gain` vs `capital-loss` | -0.031 | -0.066 | 0.035 |
| `age` vs `education-num` | 0.025 | 0.058 | 0.033 |
| `education-num` vs `hours-per-week` | 0.147 | **0.168** | 0.021 |

- **Không cặp nào** có |r| > 0.9. Giá trị lớn nhất là 0.168 (Spearman, `education-num` vs `hours-per-week`), rất yếu.
- `age` vs `hours-per-week` lệch nhiều nhất: theo thứ hạng, quan hệ rõ hơn khoảng hai lần so với theo đường thẳng. Điều này gợi ý quan hệ giữa hai cột **không được mô tả tốt bằng đường thẳng** (cong, hoặc bị đuôi phân phối làm yếu Pearson). Một giả thuyết hợp lý: giờ làm tăng khi mới đi làm rồi giảm khi về già. Notebook **chưa kiểm chứng** điều này (cần xem giờ làm trung bình theo nhóm tuổi).
- Cả hai số đều yếu. Chênh 0.076 không phải khác biệt lớn.

### Ưu điểm và nhược điểm của cách so sánh

- **Ưu:** rẻ, chỉ cần tính thêm một ma trận.
- **Nhược:** không cho biết **hình dạng** quan hệ. Nếu quan hệ hình chữ U ngược, cả hai hệ số đều có thể đánh giá thấp nó.

### Câu hỏi vấn đáp

**Không cặp nào tương quan mạnh, phân tích này có vô ích không?**
Không. Nó cho biết các cột số mang thông tin khá riêng biệt, không cần bỏ cột số nào vì lý do trùng lặp theo cặp.

**Tương quan giữa các cột thấp thì các cột vô dụng cho dự đoán?**
Không liên quan. Ở đây đo giữa các đặc trưng với nhau, không đo giữa đặc trưng với `income`.

---

## 4. Đa cộng tuyến (multicollinearity)

### Vấn đề đặt ra

**Đa cộng tuyến** là khi một đặc trưng đầu vào gần như suy ra được (theo tuyến tính) từ một hoặc nhiều đặc trưng khác. Các cột đó nói cùng một điều.

### Vì sao gây hại

Mô hình tuyến tính (như hồi quy logistic) gán cho mỗi cột một **hệ số** (coefficient, trọng số). Ví dụ quy luật thật là kết quả = 2·x1, và có thêm cột x2 **luôn bằng** x1. Các công thức sau cho kết quả giống hệt:

| Hệ số x1 | Hệ số x2 |
|---|---|
| 2 | 0 |
| 1 | 1 |
| 100 | -98 |

Dữ liệu không cho biết công thức nào đúng. Hậu quả:

- Hệ số không ổn định: dữ liệu đổi chút là hệ số đổi nhiều, có khi đổi dấu.
- Không giải thích được cột nào quan trọng.
- Thừa chiều dữ liệu, tốn tính toán.

Dự đoán trên dữ liệu cùng kiểu có thể vẫn tốt. Mô hình dạng cây ít bị ảnh hưởng về dự đoán, nhưng mức "quan trọng" bị chia giữa các cột trùng.

### Cách phát hiện trong bước này

Đề bài lấy ngưỡng |r| > 0.9. Notebook kiểm tra mọi cặp cột số, cả Pearson và Spearman: **0 cặp** vượt ngưỡng.

Hướng xử lý nếu có: bỏ một trong hai cột, gộp chúng, hoặc giảm chiều.

### Ưu và nhược của ngưỡng tương quan theo cặp

- **Ưu:** đơn giản, nhìn heatmap là thấy.
- **Nhược:**
  - Chỉ xét **từng cặp**. Ví dụ a, b, c độc lập và d = a + b + c: mỗi cặp với d chỉ khoảng 0.58 (khi ba cột có độ phân tán bằng nhau) nhưng d trùng lặp hoàn toàn. Bước mã hóa có thước đo khác (VIF).
  - Chỉ áp dụng cho cột số (mục 5).
  - 0.9 là quy ước.

### Câu hỏi vấn đáp

**Đa cộng tuyến làm hại gì?**
Hệ số của mô hình tuyến tính trở nên không ổn định và khó giải thích.

**Không cặp nào |r| > 0.9, vậy chắc chắn không có đa cộng tuyến?**
Không chắc. Mới kiểm tra theo cặp và trên cột số.

---

## 5. Trường hợp `education` và `education-num`

### Vấn đề đặt ra

`education` là **cột phân loại** (categorical, giá trị là nhãn chữ), `education-num` là cột số. Pearson và Spearman trong notebook chỉ tính trên cột số, nên cặp này **không xuất hiện** trên heatmap dù trùng lặp.

### Nó làm gì: kiểm tra ánh xạ một-một (one-to-one)

Hai cột mang cùng thông tin nếu biết cột này là biết chính xác cột kia. Phải kiểm tra **cả hai chiều**:

| Chiều | Câu hỏi | Nếu chỉ có chiều này |
|---|---|---|
| Nhãn → mã | Mỗi nhãn chỉ có một mã? | Hai nhãn vẫn có thể chung một mã (gộp mất thông tin) |
| Mã → nhãn | Mỗi mã chỉ có một nhãn? | Một nhãn vẫn có thể có nhiều mã |

Cách làm: `groupby` (gom các dòng theo giá trị của một cột) rồi đếm số giá trị khác nhau (`nunique`) ở cột kia. Mọi nhóm đều bằng 1 thì đạt.

Ví dụ từ dữ liệu:

| `education` | `education-num` |
|---|---|
| 11th | 7 |
| HS-grad | 9 |
| Bachelors | 13 |

Kết quả trên train: 16 nhãn và 16 mã; số mã nhiều nhất trên một nhãn là 1, số nhãn nhiều nhất trên một mã là 1. Vậy `education_is_one_to_one = True`.

### Đề xuất xử lý

Bỏ `education`, giữ `education-num`, thực hiện ở bước mã hóa. Lý do: `education-num` đã là số và **có thứ tự** sẵn (học vấn cao hơn thì số lớn hơn).

### Ưu điểm và nhược điểm

- **Ưu:** bớt một cột trùng mà không mất thông tin phân biệt giữa các mức học vấn.
- **Nhược:** dùng như số thì ngầm coi các bậc **cách đều nhau** (từ 9 lên 10 "bằng" từ 12 lên 13), điều này chưa chắc đúng. Tên các mức cũng kém dễ đọc hơn nên cần giữ bảng đối chiếu.

### So sánh hai cách tìm trùng lặp

| Tiêu chí | Hệ số tương quan | Kiểm tra ánh xạ một-một |
|---|---|---|
| Loại cột | Số | Bất kỳ, gồm phân loại |
| Phát hiện | Mức quan hệ tuyến tính / đơn điệu | Trùng thông tin hoàn toàn |
| Đầu ra | Số từ -1 đến 1 | Đúng / sai |
| Thấy trùng lặp một phần | Có | Không |

### Câu hỏi vấn đáp

**Sao heatmap không phát hiện `education` trùng `education-num`?**
Vì `education` là cột chữ, không nằm trong ma trận tương quan của các cột số.

**Sao giữ `education-num` mà không giữ `education`?**
Nó đã ở dạng số, đúng thứ tự học vấn. Giữ `education` thì phải mã hóa thêm, và nếu one-hot (mỗi nhãn thành một cột 0/1) sẽ tạo 16 cột.

**Có thể giữ cả hai không?**
Về kỹ thuật được, nhưng đưa cùng một thông tin vào hai lần gây đa cộng tuyến.
