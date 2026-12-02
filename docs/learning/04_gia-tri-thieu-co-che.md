# 04. Giá trị thiếu và cơ chế thiếu

Tài liệu cho [bước 02](../plans/02_eda-gia-tri-thieu-mcar.md). Số liệu tính trên **train** (n = 39073, xem [file 01](01_chia-du-lieu.md)) trong [book/01_EDA_tabular.ipynb](../../book/01_EDA_tabular.ipynb).

Câu hỏi của file: **Adult thiếu dữ liệu ở đâu, và vì sao thiếu?** Cách kiểm chứng bằng kiểm định nằm ở [file 05](05_kiem-dinh-co-che-thieu.md).

Thứ tự đọc: giá trị thiếu → MCAR, MAR, MNAR → thiếu do cấu trúc → hệ quả cho việc điền → biểu đồ missingno → vì sao không kiểm định được MNAR.

---

## 1. Giá trị thiếu (missing value)

### Vấn đề đặt ra

Một số ô trong bảng không có giá trị: người được hỏi không trả lời, nhập liệu sót, hoặc câu hỏi không áp dụng cho họ. Hậu quả nếu bỏ mặc:

- Nhiều thuật toán không chạy được khi gặp ô trống.
- Xóa mọi dòng có ô trống thì mất dữ liệu, và nếu những dòng đó khác phần còn lại thì dữ liệu giữ lại bị **lệch** (bias): không còn đại diện cho cả nhóm.

### Nó trông như thế nào

Bản gốc của Adult ghi ô thiếu bằng ký tự `?`. Notebook đổi `?` thành **NaN** (Not a Number, ký hiệu "thiếu" của pandas) để máy nhận ra. Nếu không đổi, `?` bị coi là một loại công việc bình thường.

Trên train chỉ có 3 cột thiếu, đều là cột phân loại:

| Cột | Số dòng thiếu | Tỉ lệ |
|---|---|---|
| `workclass` | 2233 | 5.71% |
| `occupation` | 2241 | 5.74% |
| `native-country` | 688 | 1.76% |

6 cột số không thiếu ô nào. Có 2890 dòng (39073 − 36183, khoảng 7.4%) thiếu ít nhất một trong ba cột.

### Ưu và nhược của cách xử lý đơn giản nhất: xóa dòng thiếu

- **Ưu:** dễ làm, không phải bịa giá trị.
- **Nhược:** mất 2890 dòng. Trong các dòng thiếu `workclass`, tỉ lệ thu nhập `>50K` là 9.4%, còn ở các dòng có là 24.8%. Xóa chúng là xóa một nhóm người khác hẳn phần còn lại.

### Câu hỏi vấn đáp

**Vì sao `df.isna()` trên dữ liệu gốc không thấy ô thiếu nào?**
Vì ô thiếu được ghi là `?` (một giá trị hợp lệ đối với máy). Phải đổi thành NaN trước.

**Thiếu khoảng 6% thì xóa luôn được không?**
Tỉ lệ nhỏ chưa đủ để quyết định. Phải xem **vì sao** thiếu: nếu nhóm thiếu khác nhóm còn lại thì xóa gây lệch.

---

## 2. Ba cơ chế thiếu: MCAR, MAR, MNAR

### Vấn đề đặt ra

Hai bảng cùng thiếu 6% có thể cần hai cách xử lý khác nhau. Điều quyết định là **cơ chế thiếu** (missing mechanism): quy luật khiến một ô bị trống.

### Chúng là gì

Ký hiệu:

- M: cờ thiếu (1 nếu ô bị trống, 0 nếu có giá trị).
- X_obs: những gì **nhìn thấy được** (các giá trị không thiếu).
- X_mis: những giá trị **bị che**, ta không biết.

| Cơ chế | Tên đầy đủ | Xác suất thiếu phụ thuộc vào | Viết bằng ký hiệu |
|---|---|---|---|
| **MCAR** | Missing Completely At Random (thiếu hoàn toàn ngẫu nhiên) | Không phụ thuộc gì cả | P(M \| X_obs, X_mis) = P(M) |
| **MAR** | Missing At Random (thiếu ngẫu nhiên có điều kiện) | Chỉ phụ thuộc phần **nhìn thấy** | P(M \| X_obs, X_mis) = P(M \| X_obs) |
| **MNAR** | Missing Not At Random (thiếu không ngẫu nhiên) | Phụ thuộc cả phần **bị che**, kể cả khi đã biết phần nhìn thấy | Không rút gọn được như hai dòng trên |

Đọc `P(A | B)` là "xác suất của A khi đã biết B".

Tên MAR dễ gây hiểu nhầm: **không** có nghĩa là thiếu bừa bãi. Nghĩa là: trong những người giống nhau về phần nhìn thấy (ví dụ cùng nhóm tuổi), ai bị thiếu là ngẫu nhiên.

### Ví dụ trên Adult

Đây là các **tình huống giả định** để hiểu định nghĩa, chưa phải kết luận về dữ liệu.

| Cơ chế | Ví dụ |
|---|---|
| MCAR | Phần mềm nhập liệu lỗi ngẫu nhiên, xóa `hours-per-week` của 10% số người, bất kể họ là ai |
| MAR | Người trên 60 tuổi không được ghi `hours-per-week`. Thiếu phụ thuộc `age`, mà `age` ta nhìn thấy |
| MNAR | Người làm rất ít giờ ngại khai nên bỏ trống `hours-per-week`. Thiếu phụ thuộc chính con số bị che |

Hai ví dụ đầu chính là cách plan giấu dữ liệu giả lập để kiểm tra code ở [file 05](05_kiem-dinh-co-che-thieu.md#kiểm-tra-code-bằng-dữ-liệu-giả-lập-sanity-check).

### Ví dụ tính tay: cơ chế nào làm lệch trung bình

6 người, giờ làm mỗi tuần thật:

| Nhóm | Giờ làm | Trung bình nhóm |
|---|---|---|
| Trẻ (3 người) | 40, 44, 48 | 44 |
| Già (3 người) | 18, 20, 22 | 20 |

Trung bình thật của cả 6 người: **32**. Mỗi tình huống che 2 người:

| Tình huống | Che | Còn thấy | Trung bình phần còn thấy | Tính riêng từng nhóm rồi gộp theo số người (3 và 3) |
|---|---|---|---|---|
| MCAR (bốc thăm) | 44, 22 | 40, 48, 18, 20 | 31.5 | không cần |
| MAR (người già hay thiếu hơn) | 18, 22 | 40, 44, 48, 20 | **38** (lệch +6) | (3×44 + 3×20)/6 = **32** (đúng) |
| MNAR (ai làm ít giờ nhất thì thiếu) | 18, 20 | 40, 44, 48, 22 | **38.5** (lệch +6.5) | (3×44 + 3×22)/6 = **33** (vẫn lệch) |

- **MCAR:** 31.5 khác 32 chỉ do may rủi của lần bốc này. Lặp lại việc bốc thăm rất nhiều lần thì trung bình các kết quả là 32.
- **MAR:** nhìn gộp thì lệch, nhưng dùng cột nhìn thấy (nhóm tuổi) sửa được. Ví dụ này được chọn số đẹp nên ra đúng 32; thực tế chỉ đúng **về trung bình**.
- **MNAR:** dùng nhóm tuổi vẫn lệch, vì trong nhóm già, người bị che cũng không phải ngẫu nhiên.

### Ưu và nhược của cách phân loại này

- **Ưu:** cho biết trước cách xử lý nào có nguy cơ gây lệch (mục 4).
- **Nhược:**
  - Đây là giả định về **nguyên nhân**, dữ liệu không tự dán nhãn. Chỉ MCAR bị kiểm định bác bỏ được; MAR và MNAR không phân biệt được bằng dữ liệu (mục 6).
  - Thực tế một cột có thể thiếu do nhiều cơ chế trộn lẫn.
  - Mỗi cột cần xét riêng: `native-country` có thể thiếu vì lý do khác `workclass`.

### So sánh ba cơ chế

| Tiêu chí | MCAR | MAR | MNAR |
|---|---|---|---|
| Nhóm thiếu so với nhóm có | Giống nhau (chỉ khác do may rủi) | Có thể khác, giải thích được bằng cột nhìn thấy | Khác theo cách cột nhìn thấy không giải thích hết |
| Xóa dòng thiếu | Không gây lệch, chỉ mất dữ liệu | Thường gây lệch | Thường gây lệch |
| Kiểm định được từ dữ liệu | Bác bỏ được | Không | Không |

### Câu hỏi vấn đáp

**MCAR và MAR khác nhau thế nào?**
MCAR: thiếu không liên quan gì đến dữ liệu. MAR: thiếu liên quan đến các giá trị nhìn thấy, nhưng khi đã biết chúng thì không còn liên quan đến giá trị bị che.

**Cho ví dụ MNAR.**
Người thu nhập cao không khai thu nhập: thiếu phụ thuộc chính giá trị bị thiếu.

**`workclass` thiếu có liên quan đến `hours-per-week`, vậy là MAR hay MNAR?**
Chỉ khẳng định được là có liên quan đến cột nhìn thấy, tức không phù hợp với MCAR. Nó **tương thích** với MAR, nhưng không loại được MNAR.

---

## 3. Thiếu do cấu trúc (structural missing)

### Vấn đề đặt ra

Có ô trống không phải vì "không biết", mà vì **không có gì để điền**.

### Nó là gì

Giá trị không tồn tại do logic của dữ liệu. Ví dụ câu "số lần mang thai" với một người nam.

Trên train:

| | `occupation` có | `occupation` thiếu |
|---|---|---|
| `workclass` có | 36832 | **8** |
| `workclass` thiếu | 0 | 2233 |

- Cả 2233 dòng thiếu `workclass` đều thiếu `occupation` (100%).
- 8 dòng còn lại thiếu `occupation` đều có `workclass` = `Never-worked` (chưa từng đi làm). Chưa đi làm thì không có nghề: **thiếu do cấu trúc**.
- Kiểm tra số: 2233 + 8 = 2241.

### Ưu và nhược của việc tách riêng loại này

- **Ưu:** tránh điền giá trị vô nghĩa. Ví dụ nếu điền nghề phổ biến nhất cho 8 người `Never-worked`, ta tạo ra người "chưa từng đi làm nhưng có nghề".
- **Nhược:** phải hiểu ý nghĩa cột mới nhận ra, không có phép tính tự động nào phát hiện. Với Adult chỉ 8 dòng nên ảnh hưởng đến mô hình rất nhỏ; ý nghĩa chính là sự cẩn thận về logic.

### So sánh với MCAR, MAR, MNAR

| Tiêu chí | MCAR / MAR / MNAR | Thiếu do cấu trúc |
|---|---|---|
| Có giá trị thật bị che không | Có | Không |
| Mục tiêu khi xử lý | Ước lượng hoặc đánh dấu giá trị bị che | Ghi nhận là "không áp dụng" |
| Ví dụ Adult | 2233 dòng không rõ khu vực làm việc và nghề | 8 dòng `Never-worked` không có nghề |

### Câu hỏi vấn đáp

**8 dòng `Never-worked` thuộc MCAR, MAR hay MNAR?**
Xếp riêng là thiếu do cấu trúc. Về hình thức, việc thiếu được quyết định hoàn toàn bởi cột nhìn thấy `workclass`, nhưng không có "nghề thật" nào để khôi phục.

**Vì sao `occupation` thiếu nhiều hơn `workclass` đúng 8 dòng?**
Vì 8 người `Never-worked` có `workclass` nhưng không có nghề.

---

## 4. Vì sao cơ chế thiếu quyết định cách điền khuyết

**Điền khuyết** (imputation) là thay ô trống bằng một giá trị ước lượng. Phương pháp cụ thể thuộc bước sau, ở đây chỉ nêu ý.

### Vấn đề đặt ra

Chọn cách điền không hợp cơ chế thì dữ liệu sau khi điền bị lệch mà không có dấu hiệu báo lỗi.

### Định hướng

| Cơ chế | Ý chính |
|---|---|
| MCAR | Phần còn lại đại diện được cho phần thiếu, cách đơn giản ít rủi ro lệch hơn |
| MAR | Nên dùng thông tin từ các cột khác để đoán (như dùng nhóm tuổi ở mục 2) |
| MNAR | Dữ liệu nhìn thấy không đủ. Cần hiểu cách thu thập, đặt giả định; có thể giữ lại dấu "ô này từng bị thiếu" |
| Cấu trúc | Không đoán giá trị; ghi thành trạng thái "không áp dụng" |

Với Adult, việc thiếu `workclass` đi kèm tỉ lệ `>50K` thấp hơn hẳn (9.4% so với 24.8%). Tức là **bản thân việc thiếu mang thông tin**, điền đè lên mà không đánh dấu có thể làm mất thông tin này. Riêng `native-country` không cho thấy liên hệ này (25.7% khi thiếu, 23.9% khi có; p = 0.28). Quyết định cụ thể để ở bước điền khuyết.

### Ưu và nhược của việc phân tích cơ chế trước

- **Ưu:** lựa chọn cách điền có lý do.
- **Nhược:** kết luận cơ chế không chắc chắn tuyệt đối, nên lựa chọn dựa trên nó cũng chỉ là hợp lý nhất theo bằng chứng.

### Câu hỏi vấn đáp

**Điền trung bình có lúc nào cũng ổn không?**
Không. Với MAR hoặc MNAR, trung bình phần nhìn thấy đã lệch (38 thay vì 32 ở ví dụ mục 2). Ngay với MCAR, điền một hằng số cũng làm dữ liệu bớt phân tán.

**Dùng được `income` để đoán ô thiếu không?**
Cần tránh. `income` là nhãn cần dự đoán; với dữ liệu mới ta không có nó. Quan hệ với `income` chỉ dùng để phân tích.

---

## 5. Đọc biểu đồ missingno

`missingno` là thư viện vẽ vị trí và số lượng ô thiếu.

### 5.1. Matrix (`msno.matrix`)

**Vấn đề đặt ra:** cần thấy ô thiếu nằm ở dòng nào, các cột có thiếu cùng dòng không.

**Nó làm gì:** mỗi cột của bảng là một dải dọc, mỗi dòng dữ liệu là một vạch ngang. Tô đậm là có giá trị, **trắng** là thiếu.

**Ưu và nhược:**

- Ưu: nhìn thấy ngay chỉ `workclass`, `occupation`, `native-country` có vạch trắng, và vạch của hai cột đầu nằm cùng hàng.
- Nhược:
  - 39073 dòng ép vào hình cao vài trăm điểm ảnh: mỗi điểm ảnh đại diện nhiều dòng, không đếm được.
  - Vạch trắng **rải đều không chứng minh MCAR**. Việc chia train/test đã xáo thứ tự dòng, và thiếu có thể phụ thuộc vào một cột không dùng để sắp thứ tự.

### 5.2. Bar (`msno.bar`)

**Vấn đề đặt ra:** cần so số lượng thiếu giữa các cột.

**Nó làm gì:** mỗi cột dữ liệu là một thanh, cao bằng số ô **có giá trị**. Thanh thấp hơn là thiếu nhiều hơn: `workclass` 36840, `occupation` 36832, `native-country` 38385, các cột đủ là 39073.

**Ưu và nhược:**

- Ưu: đơn giản, đọc được số.
- Nhược: không cho biết các cột có thiếu cùng dòng không. Tỉ lệ thiếu nhỏ (1.76%) gần như không thấy bằng mắt.

### 5.3. Heatmap tương quan thiếu (nullity correlation, `msno.heatmap`)

**Vấn đề đặt ra:** cần một con số cho biết hai cột có hay thiếu **cùng nhau** không.

**Nó làm gì:** đổi mỗi cột thành cờ thiếu (1 = thiếu, 0 = có), rồi tính [hệ số Pearson](03_tuong-quan.md) giữa các cờ.

| Giá trị | Nghĩa |
|---|---|
| Gần 1 | Cột này thiếu thì cột kia cũng thiếu |
| Gần 0 | Việc thiếu của hai cột không liên quan tuyến tính |
| Gần -1 | Cột này thiếu thì cột kia thường có |

Với hai cờ 0/1, Pearson rút gọn thành công thức dùng bảng đếm 2×2. Ký hiệu n₁₁ là số dòng cả hai thiếu, n₀₀ cả hai có, n₁₀ chỉ cột thứ nhất thiếu, n₀₁ chỉ cột thứ hai thiếu:

$$r = \frac{n_{11}n_{00} - n_{10}n_{01}}{\sqrt{(n_{11}+n_{10})(n_{01}+n_{00})(n_{11}+n_{01})(n_{10}+n_{00})}}$$

**Ví dụ tính tay.** 6 dòng, cờ A = `[1,1,0,0,0,0]`, cờ B = `[1,1,1,0,0,0]`. Ta có n₁₁ = 2, n₁₀ = 0, n₀₁ = 1, n₀₀ = 3:

r = (2×3 − 0) / √(2 × 4 × 3 × 3) = 6/√72 ≈ **0.71**.

**Trên Adult**, thay n₁₁ = 2233, n₁₀ = 0, n₀₁ = 8, n₀₀ = 36832 được r ≈ **0.998** cho cặp `workclass`/`occupation`.

**Cách missingno ghi nhãn** (cần biết để không đọc sai):

- Chỉ vẽ các cột có thiếu (và không thiếu toàn bộ), chỉ vẽ nửa dưới của bảng.
- Số được làm tròn. Với bản missingno của đồ án, giá trị 0.998 hiện thành `1` trên hình, dù không phải mọi dòng đều trùng (còn 8 dòng lệch).
- Ô có |r| < 0.05 bị để trống.

Đọc heatmap của Adult:

| Cặp | Giá trị chính xác | Hiện trên hình |
|---|---|---|
| `workclass` và `occupation` | 0.9981 | `1` |
| `native-country` và `workclass` | -0.0003 | để trống |
| `native-country` và `occupation` | -0.0004 | để trống |

Việc thiếu `native-country` gần như không liên hệ tuyến tính với việc thiếu hai cột kia.

**Ưu và nhược:**

- Ưu: một hình cho thấy ngay nhóm cột thiếu cùng nhau.
- Nhược: chỉ so **cờ thiếu với cờ thiếu**. Nó không cho biết việc thiếu có phụ thuộc `age` hay `hours-per-week` không, nên không dùng để kết luận MCAR/MAR/MNAR. Con số làm tròn cũng che các ngoại lệ, vì vậy cần xem thêm bảng chéo.

### So sánh ba biểu đồ (và với heatmap Pearson ở file 03)

| Biểu đồ | Trả lời câu hỏi | Điểm yếu |
|---|---|---|
| Matrix | Thiếu nằm ở đâu, rải rác hay theo khối | Khó đọc số |
| Bar | Mỗi cột thiếu bao nhiêu | Không thấy quan hệ giữa các cột |
| Nullity heatmap | Hai cột thiếu cùng nhau đến mức nào | Chỉ xét quan hệ giữa các cờ thiếu |
| [Heatmap Pearson](03_tuong-quan.md) | Hai cột số có **giá trị** đi cùng nhau không | Không nói gì về ô thiếu |

### Câu hỏi vấn đáp

**Nullity correlation 1 giữa `workclass` và `occupation` nói gì?**
Hai cột gần như luôn thiếu cùng nhau. Giá trị chính xác là khoảng 0.998: 8 dòng chỉ thiếu `occupation`.

**Nhìn matrix thấy vạch trắng rải đều, kết luận MCAR được không?**
Không. Mắt không thấy được quan hệ với các cột khác; cần so sánh các nhóm bằng số ([file 05](05_kiem-dinh-co-che-thieu.md)).

**Thanh trong bar chart biểu diễn số thiếu hay số có?**
Số ô có giá trị.

---

## 6. Vì sao không kiểm định được MNAR

### Vấn đề đặt ra

Muốn biết việc thiếu có phụ thuộc vào giá trị bị che hay không. Nhưng giá trị đó chính là thứ ta không có.

### Lập luận bằng ví dụ

Bảng thu được: 8 người có giờ làm đều quanh 40, 2 người bỏ trống. Hai "thế giới" sau đều khả dĩ:

| | 8 giá trị nhìn thấy | 2 giá trị thật bị che | Cơ chế |
|---|---|---|---|
| Thế giới A | quanh 40 | 40, 41 | Thiếu ngẫu nhiên |
| Thế giới B | quanh 40 | 5, 6 | MNAR: người làm ít giờ không khai |

Hai thế giới cho **cùng một bảng quan sát**. Mọi kiểm định chỉ đọc bảng đó nên cho cùng một kết quả, không thể biết ta đang ở thế giới nào.

### Làm gì được

- Dùng hiểu biết về cách thu thập dữ liệu và ý nghĩa cột.
- Nêu MNAR như một **giả thuyết**. Ví dụ: người đang không có việc làm có xu hướng không khai `workclass`, `occupation`. Dữ liệu cho thấy nhóm này làm ít giờ hơn (trung vị 36 so với 40), phù hợp với giả thuyết nhưng **không chứng minh** nó.
- Muốn kiểm chứng thật cần thông tin bên ngoài, ví dụ hỏi lại người bỏ trống.

### Ưu và nhược của việc ghi MNAR là giả thuyết

- **Ưu:** trung thực về giới hạn của bằng chứng.
- **Nhược:** không cho kết luận dứt khoát.

### Câu hỏi vấn đáp

**Vì sao không có "MNAR test" dựa trên dữ liệu quan sát?**
Vì MNAR nói về quan hệ giữa việc thiếu và giá trị không quan sát được. Các cơ chế MAR và MNAR khác nhau có thể sinh ra đúng cùng một dữ liệu quan sát.

**Chọn MAR trong đồ án có phải đã chứng minh MAR?**
Không. Đó là **giả định làm việc**: đã có bằng chứng chống MCAR, còn giữa MAR và MNAR thì chọn MAR để xử lý được, và ghi rõ giới hạn.
