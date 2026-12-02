# 05. Kiểm định cơ chế thiếu

Tài liệu cho [bước 02](../plans/02_eda-gia-tri-thieu-mcar.md). Số liệu tính trên **train** (n = 39073) trong [book/01_EDA_tabular.ipynb](../../book/01_EDA_tabular.ipynb).

Cần đọc trước: [MCAR, MAR, MNAR](04_gia-tri-thieu-co-che.md); [kiểm định giả thuyết, p-value](02_kiem-dinh-phan-phoi-chuan.md); [thứ hạng](03_tuong-quan.md).

**Ý chung của cả file.** Nếu dữ liệu thiếu hoàn toàn ngẫu nhiên (MCAR) thì nhóm "bị thiếu" và nhóm "không thiếu" phải **giống nhau** ở các cột nhìn thấy. Tìm được khác biệt rõ ràng nghĩa là có bằng chứng chống MCAR.

| Phép kiểm định | So cái gì giữa các nhóm |
|---|---|
| Mann-Whitney U | Một cột **số**, giữa 2 nhóm |
| Chi-square | Một cột **phân loại**, giữa các nhóm |
| Little's MCAR test | Trung bình của **nhiều cột số cùng lúc**, giữa nhiều nhóm |

---

## 1. Mann-Whitney U test

### Vấn đề đặt ra

Người thiếu `workclass` có làm ít giờ hơn người không thiếu không? Chênh trung vị 36 và 40 là thật hay do may rủi? Các cột của Adult [không theo phân phối chuẩn](02_kiem-dinh-phan-phoi-chuan.md), nên cần phép thử không đòi hỏi điều đó.

### Nó làm gì

H0: hai nhóm đến từ **cùng một phân phối**. H1: giá trị ở một nhóm có xu hướng lớn hơn nhóm kia.

1. Gộp hai nhóm, xếp tăng dần, gán [thứ hạng](03_tuong-quan.md) (giá trị trùng nhận hạng trung bình).
2. Cộng thứ hạng của nhóm 1, được R₁.
3. Tính, với n₁ và n₂ là số phần tử mỗi nhóm:

$$U_1 = R_1 - \frac{n_1(n_1+1)}{2}$$

4. U₁ chính là số cặp (một người nhóm 1, một người nhóm 2) mà người nhóm 1 **lớn hơn** (cặp bằng nhau tính 0.5). Nếu hai nhóm giống nhau, U₁ gần n₁n₂/2, tức một nửa số cặp.
5. U₁ càng xa n₁n₂/2 thì p-value càng nhỏ.

Trong code: `stats.mannwhitneyu(group_missing, group_present, alternative="two-sided")` (two-sided: xét cả hai phía, lớn hơn hoặc nhỏ hơn).

### Ví dụ tính tay

Giờ làm: nhóm thiếu `[20, 30, 36]`, nhóm có `[35, 40, 45, 50]` (số giả định).

| Giá trị | 20 | 30 | 35 | 36 | 40 | 45 | 50 |
|---|---|---|---|---|---|---|---|
| Nhóm | thiếu | thiếu | có | thiếu | có | có | có |
| Hạng | 1 | 2 | 3 | 4 | 5 | 6 | 7 |

- R₁ = 1 + 2 + 4 = 7, U₁ = 7 − 3×4/2 = **1**. Kiểm lại: trong 12 cặp chỉ có cặp (36, 35) là nhóm thiếu lớn hơn.
- Nếu H0 đúng, mọi cách chọn 3 trong 7 hạng đều như nhau: 35 cách. Chỉ 2 cách cho U₁ ≤ 1. Tính cả hai phía: p = 4/35 ≈ **0.114**.
- p > 0.05: chưa bác bỏ được H0, dù nhìn thì khác rõ. Mẫu quá nhỏ.

### Kết quả trên Adult: thiếu và không thiếu `workclass` (`mar_numeric_table`)

| Cột | Trung vị khi thiếu | Trung vị khi có | p-value | Ở mức 0.05 |
|---|---|---|---|---|
| `age` | 34 | 37 | 0.0104 | Khác |
| `fnlwgt` | 174995 | 178871 | 0.077 | Chưa đủ bằng chứng khác |
| `education-num` | 9 | 10 | 1.9e-43 | Khác |
| `capital-gain` | 0 | 0 | 1.4e-05 | Khác |
| `capital-loss` | 0 | 0 | 0.0124 | Khác |
| `hours-per-week` | 36 | 40 | 2.0e-226 | Khác |

Đọc: 5/6 cột khác nhau có ý nghĩa thống kê, trái với điều MCAR dự đoán.

### Kết quả: thiếu và không thiếu `native-country`

| Cột số | Trung vị khi thiếu | Trung vị khi có | p-value | Ở mức 0.05 |
|---|---|---|---|---|
| `age` | 37 | 37 | 0.364 | Chưa đủ bằng chứng |
| `fnlwgt` | 181565.5 | 178530 | 0.0488 | Khác, sát ngưỡng |
| `education-num` | 10 | 10 | 6.4e-13 | Khác |
| `capital-gain` | 0 | 0 | 0.961 | Chưa đủ bằng chứng |
| `capital-loss` | 0 | 0 | 0.594 | Chưa đủ bằng chứng |
| `hours-per-week` | 40 | 40 | 0.160 | Chưa đủ bằng chứng |

Chỉ 2/6 cột khác. `education-num` là bằng chứng rõ dù hai trung vị bằng nhau. `fnlwgt` (p = 0.0488) là bằng chứng yếu: chạy càng nhiều phép thử thì càng dễ có một p sát dưới 0.05 do may rủi.

### Ưu điểm và nhược điểm

- **Ưu:** không cần giả định chuẩn; ít bị giá trị cực lớn chi phối vì chỉ dùng thứ hạng. Ví dụ một người có `capital-gain` gần 100000 chỉ được tính là "hạng cao nhất".
- **Nhược:**
  - Mỗi lần chỉ xét **một cột** và **một cờ thiếu**.
  - p-value không cho biết khác **nhiều hay ít** (xem [n lớn](02_kiem-dinh-phan-phoi-chuan.md#6-vì-sao-n-lớn-làm-kiểm-định-quá-nhạy)).
  - Đây **không phải** phép so hai trung vị. `capital-gain` có trung vị hai nhóm đều bằng 0 mà p rất nhỏ, vì hai phân phối khác nhau ở phần nằm ngoài trung vị.
  - Hai nhóm cùng tâm nhưng độ phân tán khác nhau có thể không bị phát hiện.

### Câu hỏi vấn đáp

**Vì sao dùng Mann-Whitney thay vì so trung bình bằng t-test?**
Các cột số của Adult không chuẩn và có cột rất lệch. Mann-Whitney dựa trên thứ hạng nên không đòi hỏi giả định đó.

**Hai trung vị bằng nhau sao p vẫn nhỏ?**
Phép này so toàn bộ thứ hạng, không chỉ giá trị ở giữa.

**p = 2e-226 của `hours-per-week` nghĩa là khác rất nhiều?**
Nó nghĩa là bằng chứng rất mạnh. Mức khác phải đọc từ số liệu: trung vị 36 so với 40.

---

## 2. Chi-square test độc lập

### Vấn đề đặt ra

Việc thiếu `workclass` (có/không) và `income` (`<=50K`/`>50K`) đều là phân loại, không xếp hạng theo giá trị như ở mục 1. Cần hỏi: hai biến này có **liên quan** không?

### Nó làm gì

H0: hai biến **độc lập** (biết biến này không giúp đoán biến kia). H1: có liên quan.

1. Lập **bảng chéo** (contingency table): đếm số dòng ở mỗi tổ hợp. Số đếm được gọi là **tần số quan sát** O.
2. Tính **tần số kỳ vọng** E, tức số đếm mong đợi nếu H0 đúng:

$$E = \frac{\text{tổng hàng} \times \text{tổng cột}}{n}$$

3. Cộng độ lệch trên mọi ô:

$$\chi^2 = \sum \frac{(O-E)^2}{E}$$

4. So với phân phối [chi bình phương](02_kiem-dinh-phan-phoi-chuan.md) có **bậc tự do** (degrees of freedom, số ô được thay đổi tự do khi các tổng đã cố định) = (số hàng − 1)(số cột − 1). Bảng 2×2 có 1 bậc.

Trong code: `stats.chi2_contingency(counts_table)`.

### Ví dụ trên Adult

Tần số quan sát (notebook in tỉ lệ; số đếm dưới đây suy ngược từ các tỉ lệ đó và cho đúng lại χ², p của notebook):

| `workclass` | `<=50K` | `>50K` | Tổng | Tỉ lệ `>50K` |
|---|---|---|---|---|
| Có | 27702 | 9138 | 36840 | 24.8% |
| Thiếu | 2022 | 211 | 2233 | 9.4% |
| Tổng | 29724 | 9349 | 39073 | 23.9% |

Ô "thiếu và `>50K`": E = 2233 × 9349 / 39073 ≈ **534.3**, trong khi O = **211**.

| Ô | O | E | (O−E)²/E |
|---|---|---|---|
| Có, `<=50K` | 27702 | 28025.3 | 3.7 |
| Có, `>50K` | 9138 | 8814.7 | 11.9 |
| Thiếu, `<=50K` | 2022 | 1698.7 | 61.5 |
| Thiếu, `>50K` | 211 | 534.3 | 195.6 |
| **Tổng** | | | **≈ 272.7** |

Notebook in **271.89**, p ≈ 4.4e-61. Chênh với 272.7 vì với bảng 2×2, SciPy mặc định dùng **hiệu chỉnh Yates**: trừ 0.5 khỏi mỗi |O−E| trước khi bình phương. Kết luận không đổi: bác bỏ độc lập. Việc thiếu `workclass` có liên quan đến `income`.

Cùng phép thử cho `native-country` (`mar_income_table`): tỉ lệ `>50K` là 25.7% khi thiếu và 23.9% khi có, χ² = 1.15, p = 0.284. **Chưa đủ bằng chứng** rằng việc thiếu cột này liên quan đến `income`.

### Ưu điểm và nhược điểm

- **Ưu:** dùng cho dữ liệu phân loại, không cần giả định chuẩn, tính tay được, bảng O và E chỉ ra ô nào lệch nhất (ở đây là ô "thiếu, `>50K`").
- **Nhược:**
  - χ² không cho biết liên quan **mạnh đến đâu** hay **theo chiều nào**; phải đọc tỉ lệ (9.4% so với 24.8%).
  - Xấp xỉ kém khi tần số kỳ vọng quá nhỏ (quy ước thường dùng: dưới 5). Ở đây ô nhỏ nhất là 534.
  - [Quá nhạy khi n lớn](02_kiem-dinh-phan-phoi-chuan.md#6-vì-sao-n-lớn-làm-kiểm-định-quá-nhạy).
  - Có liên quan không có nghĩa là nguyên nhân.

### So sánh với Mann-Whitney U

| Tiêu chí | Mann-Whitney U | Chi-square độc lập |
|---|---|---|
| Cột được so | Số (hoặc có thứ tự) | Phân loại |
| Dựa trên | Thứ hạng | Số đếm trong bảng chéo |
| H0 | Hai nhóm cùng phân phối | Hai biến độc lập |
| Số nhóm | Đúng 2 | 2 trở lên |
| Cần giả định chuẩn | Không | Không |
| Dùng trong đồ án | Cờ thiếu và 6 cột số | Cờ thiếu và `income` |

### Câu hỏi vấn đáp

**Tần số kỳ vọng là gì?**
Số dòng mong đợi ở mỗi ô nếu hai biến độc lập: tổng hàng nhân tổng cột chia n.

**Chi-square có p rất nhỏ thì kết luận gì về cơ chế thiếu?**
Việc thiếu phụ thuộc vào một biến nhìn thấy, nên không phù hợp với MCAR. Chưa đủ để chọn giữa MAR và MNAR.

---

## 3. Little's MCAR test

### Vấn đề đặt ra

Hai phép trên kiểm tra từng cặp một: 6 cột số × nhiều cờ thiếu cho ra cả loạt p-value. Cần **một phép thử chung** cho H0: "dữ liệu thiếu hoàn toàn ngẫu nhiên". Đề bài bắt buộc phép này.

### Nó làm gì

**Mẫu thiếu** (missing pattern) là một tổ hợp "cột nào thiếu". Mọi dòng có cùng tổ hợp thuộc cùng một nhóm. Ba cờ cho tối đa 2³ = 8 mẫu, train thực tế có **5** (`missing_patterns`):

| `workclass` | `occupation` | `native-country` | Số dòng | Tỉ lệ |
|---|---|---|---|---|
| có | có | có | 36183 | 92.60% |
| thiếu | thiếu | có | 2194 | 5.62% |
| có | có | thiếu | 649 | 1.66% |
| thiếu | thiếu | thiếu | 39 | 0.10% |
| có | thiếu | có | 8 (`Never-worked`) | 0.02% |

Nếu MCAR, người thuộc mẫu nào cũng như một nhóm bốc ngẫu nhiên, nên **trung bình các cột số của mỗi mẫu phải gần trung bình chung**.

**Áp dụng cho Adult:** 6 cột số (đều đủ) làm **biến** để so; 3 cột phân loại chỉ dùng để **chia mẫu**. Không đổi nhãn chữ thành số để đưa vào test: cách đánh số là tùy ý (gán `Private` = 4 hay = 40 đều được), trung bình của chúng vô nghĩa và kết quả sẽ đổi theo cách đánh số.

### Ý tưởng đo khoảng cách: Mahalanobis

Cần đo trung bình của một mẫu cách trung bình chung bao xa, trong khi các cột có đơn vị khác nhau (tuổi tính bằng năm, `fnlwgt` hàng trăm nghìn) và có thể tương quan.

**Khoảng cách Mahalanobis** (bình phương) giữa vector trung bình $\bar{y}$ và $\mu$:

$$D^2 = (\bar{y}-\mu)^\top \Sigma^{-1} (\bar{y}-\mu)$$

- **Vector:** một danh sách số, ở đây mỗi số ứng với một cột.
- **Σ, ma trận hiệp phương sai** (covariance matrix): bảng ghi độ phân tán của từng cột (**phương sai** = bình phương độ lệch chuẩn, nằm trên đường chéo) và mức các cặp cột cùng thay đổi (**hiệp phương sai**).
- $\Sigma^{-1}$: ma trận nghịch đảo, đóng vai trò "chia cho độ phân tán". ⊤ là chuyển vector hàng thành cột.

Với **một cột** công thức chỉ còn (chênh lệch)² / phương sai: chênh 2 giờ là lớn nếu mọi người gần như làm giờ như nhau, là nhỏ nếu giờ làm rất phân tán.

Với **hai cột** tương quan, hướng lệch cũng quan trọng. Hai cột đã đưa về phương sai 1, tương quan 0.8:

| Chênh lệch (cột 1, cột 2) | D² | Đọc |
|---|---|---|
| (+1, +1) | 1.11 | Cùng chiều với xu hướng chung: bình thường |
| (+1, −1) | 10 | Ngược xu hướng chung: rất bất thường |

### Công thức thống kê

$$d^2 = \sum_{j=1}^{J} n_j \,(\bar{y}_j - \hat{\mu}_j)^\top \hat{\Sigma}_j^{-1} (\bar{y}_j - \hat{\mu}_j)$$

| Ký hiệu | Nghĩa |
|---|---|
| J | Số mẫu thiếu |
| n_j | Số dòng thuộc mẫu j |
| ȳ_j | Trung bình các cột số **quan sát được** của riêng mẫu j |
| μ̂_j, Σ̂_j | Trung bình và hiệp phương sai **chung** (ước lượng từ toàn bộ dữ liệu), chỉ lấy phần ứng với các cột quan sát được trong mẫu j. Dấu mũ nghĩa là "ước lượng" |
| n_j nhân ở đầu | Mẫu càng đông, trung bình càng chắc, cùng một độ lệch càng đáng ngờ |

Nếu H0 đúng, d² xấp xỉ phân phối χ² với bậc tự do:

$$df = \sum_{j} p_j - p$$

- p_j: số cột số quan sát được trong mẫu j.
- p: tổng số cột số.

d² lớn so với df thì p-value nhỏ, **bác bỏ MCAR**.

Với Adult, mọi mẫu đều thấy đủ 6 cột nên df = 6J − 6 = 6(J − 1). Chạy cả ba cờ (J = 5) thì df = **24**; chạy riêng một cờ (J = 2) thì df = **6**.

### Ví dụ tính tay (một cột, hai mẫu)

Số giả định, cột giờ làm:

| Mẫu | Giá trị | n_j | Trung bình |
|---|---|---|---|
| Có `workclass` | 40, 40, 42, 42, 42, 42, 44, 44 | 8 | 42 |
| Thiếu `workclass` | 30, 34 | 2 | 32 |

1. Trung bình chung: μ̂ = (8×42 + 2×32)/10 = **40**.
2. Phương sai chung (chia cho n = 10): tổng bình phương độ lệch so với 40 là 184, nên Σ̂ = **18.4**.
3. d² = 8×(42−40)²/18.4 + 2×(32−40)²/18.4 = (32 + 128)/18.4 = **8.70**.
4. df = (1 + 1) − 1 = **1**. Ngưỡng 5% của χ² 1 bậc là 3.84.
5. 8.70 > 3.84, p ≈ **0.003**: bác bỏ MCAR.

Hàm chỉ có một mẫu (không gì thiếu) thì ȳ = μ̂ nên d² = 0. Đây là một phép kiểm tra code trong plan.

### EM: ước lượng μ và Σ khi cột số cũng có ô trống

**Vấn đề:** nếu cột số có ô trống thì tính μ, Σ kiểu gì cho khỏi lệch và không bỏ phí dòng?

**Thuật toán EM** (Expectation-Maximization) lặp:

1. Đoán μ, Σ ban đầu.
2. **E-step:** dùng μ, Σ hiện tại và các cột nhìn thấy của dòng đó để tính **giá trị kỳ vọng** của ô trống (người nhiều tuổi thì giờ làm kỳ vọng khác người trẻ). Cộng thêm phần dao động còn lại (hiệp phương sai có điều kiện), vì giá trị điền vào "ngoan" hơn giá trị thật, không cộng thì độ phân tán bị đánh giá thấp.
3. **M-step:** tính lại μ, Σ từ kết quả bước 2.
4. Lặp đến khi hầu như không đổi.

Với 6 cột số của Adult không có ô trống, EM trả về đúng trung bình và hiệp phương sai mẫu (chia cho n). EM chỉ thật sự làm việc khi thử trên dữ liệu bị giấu dưới đây.

### Kiểm tra code bằng dữ liệu giả lập (sanity check)

Đồ án tự viết hàm Little bằng numpy/scipy (thư viện được phép không có sẵn), nên phải thử trên tình huống **biết trước đáp án**: giấu `hours-per-week` theo hai cách.

| Kịch bản | Cách giấu | Kỳ vọng | Vì sao |
|---|---|---|---|
| (a) MCAR | Ngẫu nhiên 10% | p lớn (không bác bỏ) | Hai nhóm là bốc thăm nên trung bình gần nhau |
| (b) MAR | Mọi dòng `age` > 60 | p ≈ 0 | Nhóm bị giấu có tuổi trung bình cao hơn hẳn |

Kết quả thật (`little_sanity_results`):

| Kịch bản | % bị giấu | d² | df | p-value | Bác bỏ MCAR |
|---|---|---|---|---|---|
| (a) MCAR | 10.00% | 3.69 | 5 | 0.594 | Không |
| (b) MAR | 7.41% | 13978 | 5 | in ra 0 | Có |

df = (6 + 5) − 6 = **5**, vì mẫu bị giấu chỉ còn thấy 5 cột. Cả hai đúng kỳ vọng. Đây là phép kiểm tra hợp lý, chưa chứng minh hàm đúng trong mọi trường hợp.

Giả sử (a) ra p < 0.05 thì cũng chưa chắc code sai: có thể rơi vào 5% bác bỏ nhầm vốn được chấp nhận, hoặc do giả định chuẩn bị vi phạm. Không đổi seed để chọn kết quả đẹp.

### Kết quả trên Adult

| Cờ dùng để chia mẫu (biến trong code) | d² | df | Số mẫu | p-value |
|---|---|---|---|---|
| Cả 3 cột (`little_result_all`) | 1456.95 | 24 | 5 | 3.3e-293 |
| `workclass` (`little_result_per_column`) | 1371.31 | 6 | 2 | 4.0e-293 |
| `occupation` | 1378.30 | 6 | 2 | 1.2e-294 |
| `native-country` | 49.68 | 6 | 2 | 5.4e-09 |

- Cả bốn lần đều **bác bỏ MCAR**.
- `native-country` có d² nhỏ hơn nhiều (cùng df = 6) nhưng vẫn vượt xa ngưỡng 12.59. Lưu ý d² còn phụ thuộc số dòng của nhóm thiếu (688 so với khoảng 2200), nên không phải thước đo thuần túy của mức khác biệt.
- `workclass` và `occupation` chỉ khác nhau 8 dòng nên kết quả gần như nhau. Không tính đó là hai bằng chứng độc lập.
- Mẫu chỉ thiếu `occupation` có 8 dòng, quá ít để xấp xỉ χ² đáng tin cho riêng nhóm này.

### Ưu điểm và nhược điểm

**Ưu:**

- Một thống kê, một p-value cho nhiều cột và nhiều mẫu thiếu.
- Xét cả tương quan giữa các cột qua Σ.
- Là phép thử chuẩn mực cho giả thuyết MCAR.

**Nhược (hay bị hỏi):**

| Hạn chế | Giải thích và ví dụ |
|---|---|
| Giả định **chuẩn đa biến** (multivariate normal: các cột cùng nhau có dạng chuông nhiều chiều) | [Không cột số nào của Adult chuẩn](02_kiem-dinh-phan-phoi-chuan.md); `capital-gain` có skewness 12.23. Phân phối χ² chỉ là xấp xỉ, kém tin cậy hơn khi dữ liệu rất lệch hoặc mẫu thiếu rất ít dòng |
| Chỉ phát hiện khác biệt về **trung bình** | Nhóm A `[39, 40, 41]`, nhóm B `[20, 40, 60]`: trung bình đều 40 nên d² = 0, dù hai nhóm rõ ràng khác nhau |
| Chỉ thấy các cột được đưa vào | Việc thiếu phụ thuộc `sex`, `marital-status` hay `income` mà không làm đổi trung bình cột số thì test không thấy |
| [Quá nhạy khi n lớn](02_kiem-dinh-phan-phoi-chuan.md#6-vì-sao-n-lớn-làm-kiểm-định-quá-nhạy) | Chép ví dụ tính tay lên 10 lần (cùng trung bình, cùng phương sai): d² từ 8.7 thành 87 trong khi mức khác nhau không đổi |
| Bác bỏ MCAR **không chứng minh MAR** | Test chỉ nói "không phải ngẫu nhiên hoàn toàn". MNAR vẫn [không loại được](04_gia-tri-thieu-co-che.md#6-vì-sao-không-kiểm-định-được-mnar) |
| Không bác bỏ **không chứng minh MCAR** | Có thể mẫu quá nhỏ, hoặc khác biệt nằm ngoài tầm phát hiện |
| Không chỉ ra cột nào gây khác biệt | Cần xem thêm từng cột bằng Mann-Whitney |

### So sánh ba kiểm định

| Tiêu chí | Mann-Whitney U | Chi-square độc lập | Little's MCAR |
|---|---|---|---|
| Câu hỏi | Một cột số có khác giữa 2 nhóm? | Hai biến phân loại có liên quan? | Dữ liệu có thiếu hoàn toàn ngẫu nhiên? |
| Dữ liệu so | 1 cột số | 1 cột phân loại | Nhiều cột số |
| Số nhóm | 2 | 2 trở lên | Mọi mẫu thiếu |
| Dựa trên | Thứ hạng | Số đếm | Trung bình và hiệp phương sai |
| Cần giả định chuẩn | Không | Không | Có |
| Chỉ ra khác ở đâu | Có (chạy từng cột) | Có (nhìn bảng O, E) | Không |
| Khác phương sai, cùng trung bình | Thường yếu | Không áp dụng cho giá trị số | Không thấy |
| Nhạy quá mức khi n lớn | Có | Có | Có |

Ba phép **bổ trợ** nhau: Little trả lời câu hỏi chung; Mann-Whitney và Chi-square không cần giả định chuẩn nên củng cố kết luận, và cho biết việc thiếu liên quan đến cột nào.

### Từ kết quả đến kết luận cơ chế

| Bằng chứng | Kết luận hợp lý |
|---|---|
| Có kiểm định bác bỏ rõ (và mức khác đáng kể) | Không phù hợp MCAR. Thường làm việc với giả định **MAR**, nêu khả năng MNAR |
| Không phép nào bác bỏ | Chưa có bằng chứng chống MCAR. Có thể **tạm coi** là MCAR |
| Các phép cho kết quả trái nhau | Xem phép nào hợp giả định hơn, mức khác lớn hay nhỏ, và nói rõ độ không chắc |
| Giá trị không tồn tại về logic | [Thiếu do cấu trúc](04_gia-tri-thieu-co-che.md#3-thiếu-do-cấu-trúc-structural-missing), không cần kiểm định |

Kết luận trong notebook (`missing_mechanism`):

| Cột | Little | Mann-Whitney (số cột khác) | Chi-square với `income` | Kết luận |
|---|---|---|---|---|
| `workclass` | Bác bỏ | 5/6 | p = 4.4e-61 | MAR (giả định làm việc) |
| `occupation` | Bác bỏ | Dùng lại của `workclass` | Dùng lại của `workclass` | MAR (giả định làm việc) |
| `native-country` | Bác bỏ | 2/6 | p = 0.28 | MAR, bằng chứng yếu hơn |
| 8 dòng `Never-worked` | | | | Thiếu do cấu trúc |

Điều chắc hơn cả là dữ liệu **không phù hợp MCAR** (trong phạm vi giả định của các phép thử). Chữ "MAR" là lựa chọn làm việc, MNAR không bị loại.

### Câu hỏi vấn đáp

**H0 của Little's test là gì, p < 0.05 nói gì?**
H0: dữ liệu thiếu MCAR. p < 0.05: các mẫu thiếu có trung bình khác nhau quá mức may rủi, bác bỏ MCAR.

**Cột thiếu của Adult là cột chữ, Little's test chạy trên cái gì?**
Trên 6 cột số. Ba cột chữ chỉ dùng cờ thiếu/không thiếu để chia nhóm.

**`native-country` không liên quan đến `income`, sao không kết luận MCAR?**
Little's test vẫn bác bỏ (p = 5.4e-09) và `education-num` khác rõ giữa hai nhóm. Không liên quan đến một biến không có nghĩa là không liên quan đến biến nào.

**Dữ liệu không chuẩn, sao vẫn dùng Little's test?**
Đề bài yêu cầu. Đồ án nêu rõ hạn chế này và đối chiếu với Mann-Whitney, Chi-square là các phép không cần giả định chuẩn.

**Bác bỏ MCAR thì đó là MAR?**
Không suy ra được. Đó có thể là MAR hoặc MNAR.
