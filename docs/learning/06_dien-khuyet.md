# 06. Điền khuyết (imputation)

Tài liệu cho [bước 03](../plans/03_dien-khuyet.md). Số liệu lấy từ [book/02_preprocessing_tabular.ipynb](../../book/02_preprocessing_tabular.ipynb), tính trên **train** (n = 39073, xem [file 01](01_chia-du-lieu.md)).

Câu hỏi của file: **khi có ô trống, điền cái gì vào, và làm sao biết cách điền nào tốt?**

Kiến thức nền cần có: giá trị thiếu và MCAR/MAR/MNAR ở [file 04](04_gia-tri-thieu-co-che.md), kiểm định cơ chế thiếu ở [file 05](05_kiem-dinh-co-che-thieu.md), tương quan ở [file 03](03_tuong-quan.md), trung bình / độ lệch chuẩn / z-score ở [file 02](02_kiem-dinh-phan-phoi-chuan.md), `fit`/`transform` ở [file 01](01_chia-du-lieu.md).

Thứ tự đọc: đo chất lượng điền (RMSE) → mean/median/mode → k-NN → MICE → vì sao trên Adult mọi cách gần như bằng nhau → cột phân loại và nhãn `"Unknown"` → fit trên train.

---

## 1. RMSE và vì sao phải tạo thiếu nhân tạo

### Vấn đề đặt ra

Ta muốn chọn cách điền tốt nhất. "Tốt" nghĩa là giá trị điền gần giá trị thật. Nhưng ô thiếu thật thì **không biết giá trị thật**, nên không chấm điểm được.

Trên Adult, 6 cột số (`age`, `fnlwgt`, `education-num`, `capital-gain`, `capital-loss`, `hours-per-week`) còn **không thiếu ô nào** ([file 04](04_gia-tri-thieu-co-che.md)). Chỉ 3 cột phân loại thiếu. Vậy muốn thử các cách điền cho cột số, ta phải tự làm thiếu.

### Nó làm gì

Ba bước:

1. **Giấu**: chọn ngẫu nhiên 10% ô của mỗi cột số, đặt thành NaN. Ta vẫn giữ bản đầy đủ để đối chiếu.
2. **Điền**: cho phương pháp cần thử điền lại các ô vừa giấu.
3. **Chấm điểm**: so giá trị điền với giá trị thật, chỉ trên các ô đã giấu.

Chọn ngẫu nhiên đều, không phụ thuộc gì, tức là ta cố ý tạo thiếu kiểu **MCAR** (xem [file 04](04_gia-tri-thieu-co-che.md)). Kiểm tra trong notebook: tỉ lệ giấu mỗi cột 0.0981 → 0.1008, gần 10%.

**RMSE** (Root Mean Squared Error, căn bậc hai của trung bình bình phương sai số):

```
RMSE = sqrt( (1/m) · Σ (x̂_i − x_i)² )
```

- m: số ô đã giấu.
- x_i: giá trị thật của ô thứ i.
- x̂_i: giá trị phương pháp điền vào ô đó.
- Bình phương để sai lệch âm và dương không triệt tiêu nhau, và để sai lớn bị phạt nặng hơn sai nhỏ. Căn bậc hai để đưa về lại đơn vị gốc.

RMSE càng nhỏ càng tốt. RMSE = 0 là điền đúng hoàn toàn.

### Vì sao chuẩn hóa trước khi giấu

Notebook chuẩn hóa 6 cột bằng z-score (trừ trung bình, chia độ lệch chuẩn, xem [file 02](02_kiem-dinh-phan-phoi-chuan.md)) trước khi giấu. Hai lý do:

- `fnlwgt` có giá trị cỡ hàng trăm nghìn, `age` cỡ vài chục. Nếu không chuẩn hóa, RMSE của `fnlwgt` lớn hơn hẳn và át RMSE của cột khác. Sau chuẩn hóa mọi cột có độ lệch chuẩn 1, RMSE các cột so sánh được.
- k-NN dùng khoảng cách, cần mọi cột cùng thang đo (mục 3).

Hệ quả cần nhớ: **RMSE = 1 nghĩa là sai số điển hình bằng đúng một độ lệch chuẩn của cột**, tức là điền không khá hơn việc đoán một hằng số quanh trung bình (chứng minh ở mục 5).

### Ví dụ tính tay

Ba ô bị giấu, giá trị thật `[2, 4, 6]`, phương pháp điền cả ba bằng 4.

- Sai số: `4−2 = 2`, `4−4 = 0`, `4−6 = −2`.
- Bình phương: 4, 0, 4. Trung bình: 8/3 ≈ 2.667.
- Căn bậc hai: RMSE ≈ **1.633**.

### Câu hỏi vấn đáp

**Vì sao không đo RMSE trên ô thiếu thật?**
Vì ô thiếu thật không có đáp án. Phải tạo thiếu nhân tạo ở nơi biết đáp án.

**Vì sao chỉ tính RMSE trên các ô đã giấu, không tính cả bảng?**
Các ô còn lại không bị đổi, sai số bằng 0. Tính cả chúng sẽ pha loãng RMSE và làm mọi phương pháp trông giỏi như nhau.

**Thiếu nhân tạo kiểu MCAR có đại diện cho thiếu thật không?**
Chỉ đại diện nếu thiếu thật cũng gần MCAR. Với cột phân loại của Adult, thiếu thật là MAR ([file 05](05_kiem-dinh-co-che-thieu.md)), nên kết luận từ thí nghiệm MCAR chỉ áp dụng cho cột số. Adult không có ô số nào thiếu thật, nên thí nghiệm RMSE chỉ trả lời "phương pháp nào đoán tốt nhất"; giá trị thiếu thật nằm ở cột phân loại và được xử lý riêng (mục 6).

---

## 2. Điền bằng mean, median, mode

### Vấn đề đặt ra

Cần một cách điền nhanh, không cần mô hình, làm mốc để so với cách phức tạp hơn.

### Nó làm gì

Tính **một con số** từ các ô còn quan sát được của cột, rồi điền con số đó vào mọi ô thiếu của cột:

- **Mean** (trung bình): tổng chia số lượng.
- **Median** (trung vị): giá trị ở giữa khi sắp xếp, tức phân vị 50% ([file 02](02_kiem-dinh-phan-phoi-chuan.md)).
- **Mode** (yếu vị): giá trị xuất hiện nhiều nhất. Dùng được cho cả cột phân loại, là điểm khác biệt chính với hai cái trước.

Vì mỗi cột chỉ dùng thông tin của chính nó, ba cách này **bỏ qua hoàn toàn các cột khác**.

### Ưu và nhược điểm, kèm ví dụ

| | Ưu | Nhược |
|---|---|---|
| Mean | Làm RMSE nhỏ nhất trong các hằng số (xem dưới) | Bị ngoại lai kéo lệch |
| Median | Không bị ngoại lai kéo | Có thể xa mean khi lệch mạnh |
| Mode | Dùng được cho cột phân loại, trả về giá trị có thật | Với cột số liên tục có thể là một giá trị ít đại diện |

**Vì sao mean thắng khi đo bằng RMSE.** Gọi c là hằng số điền. Nếu giá trị thật có trung bình μ và phương sai σ², thì (trung bình bình phương sai số) = σ² + (c − μ)². Số hạng sau nhỏ nhất (bằng 0) khi c = μ, tức mean. Cột đã chuẩn hóa có μ = 0 và σ² = 1, nên:

```
RMSE² ≈ 1 + c²
```

Điền hằng số 0 cho RMSE ≈ 1, điền hằng số khác thì tệ hơn. Đây là lý do cả bảng kết quả quanh 1. Lưu ý: mean thắng là do **chọn RMSE** làm thước đo. Nếu đo bằng sai số tuyệt đối trung bình thì median là hằng số tốt nhất.

**Ví dụ tính tay với ngoại lai.** Cột quan sát được `[1, 2, 2, 3, 12]`: mean = 4, median = 2, mode = 2. Giả sử ba ô bị giấu có giá trị thật `[1, 2, 3]`.

- Điền mean (4): sai số 3, 2, 1 → RMSE = √((9+4+1)/3) ≈ **2.16**.
- Điền median (2): sai số −1, 0, 1 → RMSE = √(2/3) ≈ **0.82**.

Giá trị 12 kéo mean lên 4, xa các giá trị điển hình. Median không bị kéo.

**Trên Adult** (10% MCAR, RMSE tổng):

| Mean | Median | Mode |
|---|---|---|
| 0.9994 | 1.0063 | 1.0242 |

Chênh nhau chỉ vài phần trăm. Vài chỗ đáng nhìn:

- `capital-gain`, `capital-loss`, `hours-per-week`: median và mode **trùng nhau** (ví dụ `capital-gain` cả hai là 1.0276). Lý do: phần lớn giá trị là 0 (zero-inflated, [file 02](02_kiem-dinh-phan-phoi-chuan.md)), hoặc tập trung ở một mốc (40 giờ/tuần), nên giá trị giữa và giá trị phổ biến nhất là một.
- `education-num`: mode kém hẳn (1.0953 so với 1.0076 của mean). Mode của cột này là 9, trong khi trung bình là 10.07; theo công thức RMSE² ≈ 1 + c², mode lệch khoảng 0.45 độ lệch chuẩn khỏi trung bình. Mode là giá trị phổ biến, không phải giá trị trung tâm.
- `capital-loss`: mean tốt nhất (0.9485).

### So sánh: mean vs median vs mode

| Tiêu chí | Mean | Median | Mode |
|---|---|---|---|
| Cột phân loại | Không | Không | **Có** |
| Nhạy với ngoại lai | Cao | Thấp | Thấp |
| RMSE tổng trên Adult | **0.9994** | 1.0063 | 1.0242 |
| Khi nào hợp | Phân phối gần đối xứng, không ngoại lai nặng | Lệch hoặc nhiều ngoại lai | Cột phân loại, hoặc cột số có một giá trị áp đảo |

### Câu hỏi vấn đáp

**Cột có ngoại lai nặng thì nên điền mean hay median?**
Thường là median, vì mean bị kéo lệch (ví dụ ở trên). Nhưng nếu thước đo là RMSE và ngoại lai là giá trị thật, mean vẫn có thể thắng. Chọn theo thước đo và theo dữ liệu.

**Điền mean có làm đổi phân phối của cột không?**
Có. Hàng loạt ô cùng một giá trị làm cột co lại quanh trung bình: độ lệch chuẩn giảm, tương quan với cột khác bị yếu đi. Cả ba cách đều có nhược điểm này.

**Vì sao RMSE của mọi cách đều gần 1?**
Xem mục 5.

---

## 3. k-NN imputation

### Vấn đề đặt ra

Mean điền **cùng một số** cho mọi dòng, dù dòng đó là người 20 tuổi hay 60 tuổi. Nếu các cột liên quan nhau, ta nên điền giá trị khác nhau cho từng dòng, dựa trên những dòng "giống" nó.

### Nó làm gì

**k-NN** (k-nearest neighbors, k láng giềng gần nhất). Với mỗi dòng có ô thiếu:

1. Tính **khoảng cách** từ dòng đó đến mọi dòng khác, dựa trên các cột mà cả hai dòng đều có giá trị.
2. Chọn k dòng gần nhất **có giá trị ở cột đang thiếu**.
3. Điền bằng **trung bình** giá trị của k dòng đó.

Khoảng cách dùng là khoảng cách Euclid: với hai dòng a và b,

```
d(a, b) = sqrt( Σ_j (a_j − b_j)² )
```

- j chạy trên các cột mà cả hai dòng đều quan sát.
- (a_j − b_j)²: chênh lệch ở cột j, bình phương.

(`KNNImputer` còn nhân thêm một hệ số để bù cho cột bị bỏ qua, ý chính không đổi.)

**Vì sao phải chuẩn hóa trước.** Khoảng cách cộng chênh lệch của các cột lại. Nếu `fnlwgt` (cỡ trăm nghìn) cùng `age` (cỡ chục), thì chênh lệch `fnlwgt` lấn át, khoảng cách gần như chỉ phụ thuộc `fnlwgt`. Sau z-score mọi cột cùng thang, mỗi cột đóng góp ngang nhau.

**k là gì.** k nhỏ: dựa vào ít láng giềng, giá trị điền dao động mạnh theo từng láng giềng cụ thể (**nhiễu**). k lớn: trung bình của nhiều dòng, mượt hơn, nhưng k = toàn bộ dòng thì thành **mean**.

### Ví dụ tính tay

Bốn dòng đầy đủ (đã chuẩn hóa), và dòng A có `age = 0.5`, thiếu `hours`:

| Dòng | age | hours | Khoảng cách đến A (chỉ theo age) |
|---|---|---|---|
| B | 0.4 | 1.0 | 0.1 |
| C | 0.6 | 0.2 | 0.1 |
| D | 2.0 | −1.0 | 1.5 |
| E | −1.5 | 0.0 | 2.0 |

- k = 2: láng giềng B, C → hours = (1.0 + 0.2)/2 = **0.6**.
- k = 3: thêm D → (1.0 + 0.2 − 1.0)/3 ≈ **0.07**.
- k = 4: thêm E → (1.0 + 0.2 − 1.0 + 0)/4 = **0.05**, đúng bằng trung bình cả cột.

Thấy rõ hai điều: k nhỏ thì kết quả phụ thuộc vài dòng cụ thể, k lớn thì tiến về mean.

### Kết quả trên Adult

| k=3 | k=5 | k=10 | (mean để so) |
|---|---|---|---|
| 1.2354 | 1.1396 | 1.0625 | 0.9994 |

**k-NN thua cả mean, và k càng nhỏ càng tệ.** Lý do (ý chi tiết ở mục 5): các cột số của Adult gần như không tương quan, nên "dòng giống mình về `age`, `education-num`..." không cho biết gì về `hours-per-week`. Các láng giềng thực chất là k dòng **ngẫu nhiên** đối với cột cần điền. Trung bình của k giá trị ngẫu nhiên có phương sai khoảng 1/k, cộng vào sai số:

```
RMSE² ≈ 1 + 1/k      (mô hình thô khi láng giềng không mang thông tin)
```

Dự đoán: k = 3 → 1.155, k = 5 → 1.095, k = 10 → 1.049. Số thật (1.2354, 1.1396, 1.0625) cùng chiều và cùng cỡ, hơi cao hơn. Công thức chỉ là ước lượng thô, nhưng nó giải thích vì sao k nhỏ nhiễu và k lớn tiến về mean.

### Ưu và nhược điểm

- **Ưu:** không giả định dạng quan hệ (không cần tuyến tính), bắt được quan hệ phi tuyến nếu có.
- **Nhược:** cần chuẩn hóa; phải chọn k; chậm (mỗi dòng thiếu phải so với mọi dòng, độ phức tạp cỡ n², với n = 39073): trong notebook mỗi lần chạy k-NN mất khoảng 30 giây; nhạy với cột nhiễu, vì cột không liên quan vẫn làm khoảng cách sai.

### Câu hỏi vấn đáp

**Vì sao k-NN imputation cần chuẩn hóa dữ liệu?**
Vì nó dựa trên khoảng cách. Cột có thang lớn (`fnlwgt`) sẽ quyết định gần như toàn bộ khoảng cách nếu không chuẩn hóa.

**k nhỏ thì sao, k lớn thì sao?**
k nhỏ: giá trị điền nhiễu, phụ thuộc vài dòng. k lớn: mượt hơn, nhưng k bằng cả bảng thì thành điền mean.

**Vì sao k-NN thua mean ở Adult?**
Các cột số hầu như không tương quan nên láng giềng không đem thêm thông tin, chỉ thêm nhiễu.

---

## 4. MICE

### Vấn đề đặt ra

k-NN dùng quan hệ giữa các cột một cách gián tiếp (qua khoảng cách). Nếu muốn khai thác trực tiếp "cột A phụ thuộc cột B, C như thế nào", ta cần một mô hình cho từng cột.

### Nó làm gì

**MICE** (Multivariate Imputation by Chained Equations, điền khuyết đa biến bằng chuỗi phương trình), còn gọi là hồi quy theo chuỗi. Ý chính: **mỗi cột có thiếu được dự đoán từ các cột còn lại bằng một mô hình hồi quy, và quá trình lặp lại nhiều vòng.**

Các bước:

1. **Vòng 0**: điền tạm mọi ô thiếu bằng mean của cột.
2. **Vòng 1**: lần lượt với từng cột có thiếu, ví dụ cột A:
   - đặt lại các ô thiếu của A thành "chưa biết";
   - huấn luyện hồi quy **A theo các cột còn lại** trên các dòng mà A có giá trị thật:
     `A ≈ β₀ + β₁·B + β₂·C + ...`;
   - dùng mô hình đó dự đoán các ô thiếu của A, thay giá trị tạm cũ.
3. Làm tiếp với cột B, rồi cột C... (hết một vòng).
4. **Lặp lại** nhiều vòng. Mỗi vòng dùng giá trị điền mới nhất của các cột khác, nên ước lượng được tinh chỉnh dần. Dừng khi giá trị gần như không đổi hoặc hết số vòng tối đa (notebook đặt `max_iter=10`).

Ý nghĩa của việc lặp: ở vòng 1, giá trị điền của B còn là mean thô nên dự đoán A chưa tốt. Sau khi B được cải thiện, A được dự đoán lại tốt hơn, rồi lại giúp B...

Mô hình hồi quy mặc định của `IterativeImputer` là `BayesianRidge`, một hồi quy tuyến tính có thêm điều chuẩn (phạt hệ số lớn) để ổn định.

**Một lưu ý về tên.** MICE "chuẩn" tạo **nhiều** bản điền khác nhau rồi gộp kết quả để phản ánh độ bất định. `IterativeImputer` mặc định chỉ tạo **một** bản điền (mỗi ô một giá trị dự đoán). Trong đồ án gọi là MICE theo tên thông dụng, nhưng đây là bản đơn.

### Ví dụ tính tay (rút gọn)

Ba dòng, cột A thiếu ở dòng 3:

| Dòng | A | B |
|---|---|---|
| 1 | 2 | 1 |
| 2 | 4 | 2 |
| 3 | ? | 3 |

Hồi quy A theo B trên dòng 1, 2: đường thẳng `A = 2·B` (qua (1, 2) và (2, 4)). Dòng 3 có B = 3 nên A điền = **6**. Điền mean (cột A quan sát được: 2 và 4) sẽ cho 3. MICE tận dụng được việc A tăng theo B, mean thì không.

### Kết quả trên Adult

MICE: RMSE tổng **0.9890**, tốt nhất trong 7 cấu hình (mean 0.9994), chạy khoảng 0.1 giây.

Notebook lặp lại 10 lần với 10 mặt nạ ngẫu nhiên khác nhau, **chỉ cho mean và MICE** (k-NN không lặp vì mỗi lần chạy mất khoảng 30 giây):

| | Mean | MICE | MICE − mean |
|---|---|---|---|
| Trung bình 10 lần | 0.9914 | 0.9814 | −0.0100 |
| Độ lệch chuẩn | 0.0145 | 0.0147 | 0.0012 |

MICE thắng mean cả **10/10** lần. Đọc bảng:

- RMSE của chính mean dao động giữa các lần (độ lệch chuẩn 0.0145) là do mặt nạ khác nhau, có lần dễ, có lần khó. Mức dao động này **lớn hơn** mức chênh 0.01.
- Nhưng mean và MICE cùng dùng **chung một mặt nạ** mỗi lần, nên hiệu của chúng (MICE − mean) rất ổn định: độ lệch chuẩn 0.0012, luôn âm. Vì vậy 10/10 là bằng chứng chắc rằng MICE hơn thật, dù chỉ khoảng 0.01.
- "Hơn thật" và "hơn nhiều" là hai chuyện khác nhau: 0.01 trên thang mà mọi số đều quanh 1 là cải thiện rất nhỏ.

### Ưu và nhược điểm

- **Ưu:** khai thác trực tiếp quan hệ giữa các cột; hơn mean khi có quan hệ; rất nhanh (khoảng 0.1 giây).
- **Nhược:** phức tạp, chậm hơn mean; mô hình mặc định là tuyến tính nên bỏ lỡ quan hệ phi tuyến; kết quả phụ thuộc vào cột nào được đưa vào; nếu các cột không liên quan nhau, lợi ích gần như bằng 0.

### So sánh: k-NN vs MICE

| Tiêu chí | k-NN | MICE |
|---|---|---|
| Cách dùng quan hệ giữa cột | Gián tiếp, qua khoảng cách | Trực tiếp, qua hồi quy từng cột |
| Giả định về quan hệ | Không giả định dạng hàm | Tuyến tính (mặc định) |
| Tham số chính | k | Số vòng lặp, mô hình hồi quy |
| Khi các cột không liên quan | Thêm nhiễu, **tệ hơn mean** (k = 3: 1.2354) | Hồi quy cho hệ số gần 0, **gần bằng mean** (0.9890) |
| Tốc độ trên n = 39073 | Chậm: khoảng 30 giây mỗi lần (k = 3, 5, 10 đều ~30 giây) | Nhanh: khoảng 0.1 giây |

Điểm đáng nhớ: khi không có quan hệ để học, MICE **tự co về mean** (hệ số hồi quy gần 0 nên dự đoán xấp xỉ trung bình), còn k-NN **không** có cơ chế co như vậy mà luôn lấy trung bình của k dòng cụ thể, nên có thêm nhiễu.

### Câu hỏi vấn đáp

**MICE hoạt động thế nào, và vì sao phải lặp?**
Mỗi cột thiếu được hồi quy theo các cột còn lại, lần lượt từng cột. Lặp vì giá trị điền của cột này làm đầu vào cho cột kia, nên mỗi vòng tinh chỉnh thêm.

**MICE có luôn tốt hơn mean không?**
Không. Nó chỉ hơn khi các cột có quan hệ để học. Trên Adult, hơn khoảng 0.01 RMSE, nhỏ nhưng ổn định (10/10 lần).

**Vì sao k-NN thua MICE ở đây?**
Không có quan hệ giữa các cột số để k-NN khai thác, nên láng giềng chỉ là nhiễu. MICE thì tự co về mean khi hệ số gần 0.

---

## 5. Vì sao trên Adult mọi phương pháp gần như bằng nhau

### Vấn đề đặt ra

Bảng kết quả cho mọi RMSE trong khoảng 0.99 → 1.24, và các phương pháp "xịn" (k-NN) còn thua cái thô nhất (mean). Có phải code sai không?

### Giải thích

Không sai. Đây là **kết quả cần phân tích**, và nguyên nhân là **tương quan thấp**:

- [File 03](03_tuong-quan.md): trong 6 cột số của Adult, tương quan lớn nhất chỉ |r| = 0.168. Với r đó, một cột chỉ giải thích được r² ≈ 0.028, khoảng 3% phương sai của cột kia.
- Muốn điền tốt hơn mean thì phải dùng cột khác để **đoán**. Nếu cột khác gần như không dự đoán được, thì dự đoán tốt nhất chính là mean.
- RMSE của mean ≈ độ lệch chuẩn = 1 (mục 2). MICE tận dụng được vài phần trăm thông tin còn lại: RMSE² giảm từ 0.9988 (0.9994²) xuống 0.9781 (0.9890²), khoảng 2%, cùng cỡ với trần ≈ 3% ở trên.

Tóm lại: dữ liệu chỉ có ~3% thông tin liên cột để chia sẻ, nên mọi phương pháp, dù phức tạp tới đâu, chỉ cải thiện được tối đa khoảng đó. Phương pháp dùng nhiễu (k-NN k nhỏ) thì còn tệ hơn.

### Ý nghĩa cho việc chọn phương pháp

- Phương pháp phức tạp hơn không tự động tốt hơn. Nó chỉ tốt khi dữ liệu có cấu trúc cho nó khai thác.
- Chọn phương pháp theo **kết quả thí nghiệm lặp lại**, không theo độ "xịn".
- Muốn điền tốt hơn mean thì cần thêm **biến dự báo có liên quan** đến cột bị thiếu. Với 6 cột số của Adult, không có biến như vậy, nên trần cải thiện rất thấp.

### Chiến lược chốt cho cột số: MICE

Lý do: RMSE tổng thấp nhất (0.9890), hơn mean ở cả 10/10 lần lặp, và nhanh (khoảng 0.1 giây, trong khi k-NN khoảng 30 giây mỗi lần mà lại kém mean). Mức hơn chỉ khoảng 0.01 nên nếu cần đơn giản thì mean cũng chấp nhận được.

**Chỗ nối cần nói được khi vấn đáp:** Adult **không có ô số nào thiếu thật**. Thí nghiệm RMSE chỉ chọn ra "phương pháp đoán tốt nhất" nếu cột số có thiếu. Giá trị thiếu thật của Adult nằm ở ba cột phân loại, RMSE không tính được trên chữ, nên chúng được quyết định riêng ở mục 6.

### Câu hỏi vấn đáp

**Vì sao RMSE của mọi phương pháp xấp xỉ 1?**
Cột đã chuẩn hóa có độ lệch chuẩn 1, và các cột số hầu như không tương quan, nên điền gì cũng không đoán tốt hơn trung bình bao nhiêu: sai số điển hình còn khoảng một độ lệch chuẩn.

**Vậy chốt chiến lược nào cho cột số, và nó có dùng thật không?**
Chốt MICE (RMSE thấp nhất, thắng mean 10/10 lần, nhanh). Nhưng Adult không có ô số thiếu thật, nên đây là kết luận về phương pháp tốt nhất, không phải bước biến đổi dữ liệu thật của đồ án. Phần điền thật chỉ ở cột phân loại.

**Nếu tương quan giữa các cột cao hơn thì sao?**
MICE và k-NN sẽ vượt mean rõ rệt, vì có thông tin để chia sẻ.

---

## 6. Cột phân loại: điền thống kê hay điền nhãn `"Unknown"`

### Vấn đề đặt ra

Ba cột phân loại thiếu thật: `workclass` (5.71%), `occupation` (5.74%), `native-country` (1.76%) ([file 04](04_gia-tri-thieu-co-che.md)). Mean và median không dùng được cho chữ. Có hai hướng: điền giá trị **phổ biến nhất** (mode), hoặc điền một **nhãn riêng** nói rằng "bị thiếu".

### Điền mode: đoán đúng bao nhiêu?

Muốn biết mode có hợp không, ta làm lại thí nghiệm giấu: giấu một phần ô đã biết, điền mode, đếm tỉ lệ đoán đúng.

| Cột | Mode | Đoán đúng trên ô giấu |
|---|---|---|
| `workclass` | Private | 75.2% |
| `occupation` | Prof-specialty | **13.2%** |
| `native-country` | United-States | **91.5%** |

- `occupation` có rất nhiều loại, không loại nào áp đảo: mode đoán sai 87%. Điền mode tức là gán nghề `Prof-specialty` cho hàng nghìn người, phần lớn sai.
- `native-country`: một giá trị chiếm áp đảo, mode đúng 91.5%, ít gây sai.

### Điền nhãn hằng `"Unknown"`

Thay NaN bằng chuỗi `"Unknown"`, coi "bị thiếu" như **một loại** của cột.

Khi nào hợp: khi việc **thiếu mang thông tin**. Các số đã có:

| Nhóm | Tỉ lệ thu nhập `>50K` |
|---|---|
| Có `workclass` | 24.80% |
| Thiếu `workclass` | 9.45% |
| Có `occupation` | 24.81% |
| Thiếu `occupation` | 9.42% |

Người thiếu nghề/nhóm việc có thu nhập cao ít hơn nhiều. Theo [file 05](05_kiem-dinh-co-che-thieu.md), thiếu `workclass`/`occupation` là **MAR** (liên quan đến `income` và cột khác đã quan sát). Điền mode làm biến mất tín hiệu này (người thiếu bị trộn vào nhóm `Private`). Giữ nhãn `"Unknown"` thì mô hình về sau **học được** rằng "Unknown" đi kèm thu nhập thấp.

Với `native-country`: tỉ lệ `>50K` ở nhóm thiếu là 25.73% so với 23.89% ở nhóm có, kiểm định cho p = 0.28 > α = 0.05 ([file 05](05_kiem-dinh-co-che-thieu.md)), không đủ bằng chứng thiếu liên quan đến thu nhập. Không có thông tin cần giữ, và mode đúng tới 91.5%, nên điền mode là hợp lý.

### Trường hợp đặc biệt: `Never-worked`

8 dòng có `workclass = Never-worked` thiếu `occupation`. Họ **chưa từng làm việc**, nên "không có nghề" là sự thật chứ không phải "chưa biết nghề". Đây là thiếu do cấu trúc (structural missing, [file 04](04_gia-tri-thieu-co-che.md)). Plan tách riêng bằng nhãn `"Not-applicable"`, không gộp vào `"Unknown"` (hai nghĩa khác nhau: "không áp dụng" khác "không biết").

### Ưu và nhược điểm

| | Điền mode | Điền `"Unknown"` |
|---|---|---|
| Giữ thông tin "bị thiếu" | Không | **Có** |
| Tạo thêm giá trị mới cho cột | Không | Có thêm 1 loại (khi mã hóa one-hot thêm 1 cột) |
| Nguy cơ | Gán sai cho nhiều người (đặc biệt `occupation`) | Nếu thiếu thật ra là MCAR thì nhãn `"Unknown"` chỉ trộn người ngẫu nhiên vào một nhóm vô nghĩa |
| Hợp khi | Thiếu ít, mode áp đảo, thiếu không liên quan thứ khác | Thiếu mang thông tin (MAR/MNAR) |

### So sánh: điền bằng thống kê vs điền nhãn riêng

| Tiêu chí | Điền thống kê (mean/median/mode, k-NN, MICE) | Điền nhãn riêng (`"Unknown"`) |
|---|---|---|
| Ý tưởng | Đoán giá trị thật bị mất | Thừa nhận không biết, ghi nhận sự thiếu |
| Cột áp dụng | Số, và phân loại (mode) | Phân loại |
| Giữ tín hiệu "bị thiếu" | Không | Có |
| Hợp với cơ chế | MCAR (thiếu không mang thông tin) | MAR/MNAR (thiếu mang thông tin) |
| Quyết định trên Adult | `native-country` → mode | `workclass`, `occupation` → `"Unknown"` (và `"Not-applicable"` cho 8 dòng `Never-worked`) |

Hai hướng không loại trừ nhau, chọn **theo từng cột** dựa trên cơ chế thiếu đã kiểm định ở bước 02.

### Câu hỏi vấn đáp

**Vì sao `occupation` không điền mode?**
Mode (`Prof-specialty`) chỉ đoán đúng 13.2%, tức là sai 87%. Thêm vào đó, thiếu `occupation` liên quan thu nhập (9.42% so với 24.81% `>50K`), nên gán nghề giả làm mất tín hiệu đó.

**Vì sao `native-country` lại điền mode?**
Thiếu không liên quan thu nhập (p = 0.28), và mode `United-States` đúng 91.5%.

**`"Unknown"` và `"Not-applicable"` khác nhau thế nào?**
`"Unknown"`: có nhưng chưa biết. `"Not-applicable"`: không tồn tại (người chưa từng làm thì không có nghề).

---

## 7. Fit trên train, chỉ transform test

### Vấn đề đặt ra

Mọi imputer đều **học** từ dữ liệu: mean, median, mode, hệ số hồi quy của MICE. Nếu học trên cả train lẫn test thì thông tin từ test lọt vào mô hình: đó là **rò rỉ dữ liệu** ([file 01](01_chia-du-lieu.md)), làm điểm đánh giá trên test lạc quan giả tạo.

### Cách làm

- `fit` (học các con số) **chỉ trên train**.
- `transform` (áp các con số đã học để điền) lên cả train và test, **không học lại** trên test.

Ví dụ trong bước này: mode của `native-country` (`United-States`) được tính trên train, rồi dùng nguyên giá trị đó điền cho cả test. Nhãn hằng `"Unknown"`/`"Not-applicable"` không học gì từ dữ liệu nên không có nguy cơ rò rỉ.

Hàm `impute_adult(X_train, X_test)` trong `book/tabular_prep.py` chỉ điền các cột phân loại, đóng gói đúng quy tắc này, và trả về cả các giá trị đã học (`learned_values`) để kiểm tra.

### Lưu ý riêng cho thí nghiệm RMSE

Thí nghiệm ở mục 1 → 5 chỉ nhằm **so sánh phương pháp** trên train, không phải bước biến đổi dữ liệu của pipeline. Thang chuẩn hóa dùng để so RMSE cho công bằng, không đi vào dữ liệu cuối. Việc chuẩn hóa dữ liệu cho mô hình là bước riêng (chương chuẩn hóa).

### Câu hỏi vấn đáp

**Vì sao điền mode `native-country` bằng mode của train mà không phải của test?**
Test đại diện cho dữ liệu chưa thấy. Tính mode trên test là dùng thông tin test để biến đổi, tức rò rỉ. Dữ liệu mới thật sự đến sau cũng chỉ có thể dùng mode đã học từ train.

**Điền khuyết nên làm trước hay sau khi chia train/test?**
Chia trước, rồi fit imputer trên train. Điền trước khi chia thì giá trị thống kê đã trộn cả test.

---

## Tóm tắt để ôn vấn đáp

- RMSE đo trên ô bị giấu nhân tạo (10% MCAR) vì ô thiếu thật không có đáp án. Chuẩn hóa để RMSE so được giữa các cột; RMSE ≈ 1 nghĩa là không hơn đoán trung bình.
- Mean 0.9994 < median 1.0063 < mode 1.0242. Mean thắng vì RMSE phạt bình phương và mean là hằng số tối ưu cho thước đo đó.
- k-NN thua mean (1.2354 / 1.1396 / 1.0625 cho k = 3 / 5 / 10): các cột số không tương quan nên láng giềng chỉ thêm nhiễu; k lớn tiến về mean.
- MICE 0.9890 (chạy ~0.1 giây, k-NN ~30 giây mỗi lần), thắng mean 10/10 lần nhưng chỉ khoảng 0.01: dữ liệu chỉ có ~3% thông tin liên cột (|r| lớn nhất 0.168).
- Cột phân loại chọn theo từng cột dựa trên cơ chế thiếu: `workclass`/`occupation` thiếu mang thông tin (MAR) → `"Unknown"`; 8 dòng `Never-worked` → `"Not-applicable"`; `native-country` thiếu không liên quan thu nhập (p = 0.28) và mode đúng 91.5% → mode.
- Chốt MICE cho cột số, nhưng Adult không có ô số thiếu thật: thí nghiệm RMSE chọn phương pháp tốt nhất, còn điền thật chỉ ở cột phân loại.
- Mọi giá trị học từ dữ liệu fit trên train rồi transform test.
