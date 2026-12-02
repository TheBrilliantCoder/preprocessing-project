# 09. Mã hóa biến phân loại và VIF

Tài liệu cho [bước 06](../plans/06_ma-hoa.md). Phần cài đặt nằm trong `book/03_encoding_selection_tabular.ipynb` (chương 3, mục "1. Mã hóa biến phân loại").

Câu hỏi của file: **mô hình chỉ ăn số, mà 7 cột phân loại của Adult là chữ; đổi chữ thành số bằng cách nào mà không tạo ra thông tin giả, không làm rò rỉ nhãn, không sinh đa cộng tuyến?**

Kiến thức nền: rò rỉ dữ liệu, `fit` chỉ trên train, encoder ở [file 01](01_chia-du-lieu.md); cột phân loại, đa cộng tuyến, one-to-one ở [file 03](03_tuong-quan.md); nhãn `"Unknown"`/`"Not-applicable"` ở [file 06](06_dien-khuyet.md); cross-validation, `Pipeline`, F1 ở [file 08](08_chuan-hoa.md).

Thứ tự đọc: vì sao cần mã hóa → One-Hot → Ordinal → Target Encoding → Binary → Frequency → high cardinality → VIF → so sánh 5 cách.

**Về số liệu.** Các ví dụ nhỏ (9 dòng `Exec/Sales/Armed`, 5 nhãn A–E, $x_3 = x_1 + x_2$...) là **tính tay** để hiểu công thức. Các mục "**Trên Adult**" lấy số thật từ `book/03_encoding_selection_tabular.ipynb` (train n = 39073, 13 cột đặc trưng; VIF tính trên mẫu con 10000 dòng, `random_state = 42`) và nhật ký trong [plan 06](../plans/06_ma-hoa.md). Mục 10 tổng hợp kết quả và lựa chọn cuối.

**Dữ liệu Adult** (sau khi bỏ `education`, vì đã có `education-num`): 7 cột phân loại.

| Cột | Số nhãn (khoảng) | Ghi chú |
|---|---|---|
| `workclass` | 9 | có thêm nhãn `"Unknown"` do bước điền khuyết |
| `marital-status` | 7 | |
| `occupation` | 16 | có thêm `"Unknown"` và `"Not-applicable"` |
| `relationship` | 6 | |
| `race` | 5 | |
| `sex` | 2 | |
| `native-country` | 41 | **duy nhất** hơn 20 nhãn |

---

## 1. Vì sao cần mã hóa

### Vấn đề đặt ra

Mô hình (hồi quy logistic, k-NN, mạng nơ-ron...) làm phép tính trên **số**: nhân với hệ số, tính khoảng cách. Chữ như `"Private"` hay `"Sales"` không cộng, trừ, so sánh được. **Mã hóa** (encoding) là đổi nhãn chữ thành số.

Vấn đề: đổi kiểu nào cũng **ngầm gán ý nghĩa** cho con số. Chọn sai thì mô hình học ra quan hệ không có thật.

### Hai loại biến phân loại

- **Danh nghĩa** (nominal): các nhãn **không có thứ tự**. `occupation`, `native-country`, `sex`, `race`. Nói "Sales > Tech-support" là vô nghĩa.
- **Thứ bậc** (ordinal): các nhãn **có thứ tự tự nhiên**. Ví dụ mức học vấn "tiểu học < THPT < đại học < thạc sĩ" (ở Adult, thông tin này đã nằm sẵn trong cột số `education-num`, nên bỏ `education`). Mã hóa thứ bậc thành số 1, 2, 3... là hợp lý.

Cả 7 cột phân loại còn lại của Adult đều là **danh nghĩa**. Điều này quyết định cách mã hóa nào hợp, cách nào gây hại.

### Câu hỏi vấn đáp

**Vì sao phải mã hóa biến phân loại?**
Vì mô hình tính toán trên số; chữ không đưa vào phép nhân hay khoảng cách được.

**Biến danh nghĩa khác biến thứ bậc ở đâu?**
Thứ bậc có thứ tự tự nhiên giữa các nhãn, danh nghĩa thì không.

---

## 2. One-Hot Encoding

### Vấn đề đặt ra

Muốn biểu diễn `sex` (2 nhãn) hoặc `occupation` (16 nhãn) bằng số mà **không** ngầm cho rằng nhãn này "lớn hơn" nhãn kia.

### Nó làm gì

Mỗi nhãn thành **một cột 0/1** (cột biến giả, dummy). Dòng thuộc nhãn nào thì cột của nhãn đó bằng 1, các cột còn lại bằng 0.

Ví dụ `sex` có 2 nhãn:

| `sex` | `sex_Male` | `sex_Female` |
|---|---|---|
| Male | 1 | 0 |
| Female | 0 | 1 |
| Male | 1 | 0 |

Cột `workclass` 9 nhãn thành 9 cột, `occupation` 16 nhãn thành 16 cột, v.v.

### Bẫy biến giả (dummy variable trap) và `drop="first"`

Với cột `sex`: **luôn** có `sex_Male + sex_Female = 1` trên mọi dòng. Cột thứ hai suy ra được hoàn toàn từ cột thứ nhất: `sex_Female = 1 - sex_Male`. Đây đúng là **đa cộng tuyến hoàn hảo** ([file 03](03_tuong-quan.md)).

Tổng quát: với một cột có $k$ nhãn, $k$ cột One-Hot cộng lại luôn bằng 1, và mô hình tuyến tính vốn đã có "cột hằng số" (hệ số chặn, intercept) bằng 1. Hệ quả: một cột bất kỳ suy ra được từ các cột còn lại cộng với hệ số chặn. Hệ số của mô hình không xác định duy nhất (đúng như bảng hệ số 2/0, 1/1, 100/-98 ở file 03).

**Cách chữa**: bỏ một cột mỗi nhóm (`drop="first"` trong scikit-learn). Còn $k-1$ cột. Nhãn bị bỏ là "mức tham chiếu": dòng nào có tất cả cột còn lại bằng 0 thì thuộc nhãn đó.

| `sex` | `sex_Female` (còn lại) |
|---|---|
| Male | 0 |
| Female | 1 |

### Ưu điểm và nhược điểm

| | |
|---|---|
| Ưu | Không tạo thứ tự giả. Dễ hiểu, dễ giải thích hệ số. |
| Nhược | Số cột tăng theo số nhãn: `native-country` một mình thêm khoảng 40 cột. Đa số giá trị bằng 0 (ma trận thưa). |
| Lưu ý | `drop=None` (đủ cột) cho mô hình tuyến tính sinh đa cộng tuyến hoàn hảo. `drop="first"` an toàn cho mô hình tuyến tính. Mô hình cây không bị ảnh hưởng nặng bởi cột thừa. |

**Trên Adult.** Số cột của ma trận (6 cột số đã chuẩn hóa + các cột phân loại đã mã hóa): One-Hot đủ cột **92**, One-Hot `drop="first"` **85** (bớt đúng 7 cột, mỗi cột phân loại một cột). Ordinal: **13** (6 số + 7 phân loại).

**Nhãn lạ ở test.** Nhãn chỉ xuất hiện ở test mà train chưa thấy: dùng `handle_unknown="ignore"` để mã hóa thành toàn 0 thay vì báo lỗi. (Đây là hệ quả của nguyên tắc `fit` chỉ trên train, [file 01](01_chia-du-lieu.md).)

### Câu hỏi vấn đáp

**Bẫy biến giả là gì? Cách tránh?**
Khi One-Hot đủ $k$ cột, tổng $k$ cột luôn bằng 1, trùng với hệ số chặn, gây đa cộng tuyến hoàn hảo. Bỏ một cột (`drop="first"`) để tránh.

**Vì sao không mã hóa `occupation` thành 0, 1, 2, ..., 14?**
Vì đó là cách Ordinal và sẽ tạo thứ tự giả, xem mục sau.

---

## 3. Ordinal Encoding

### Vấn đề đặt ra

One-Hot làm tăng số cột. Có cách nào chỉ dùng **một cột** cho mỗi biến phân loại?

### Nó làm gì

Mỗi nhãn nhận một **số nguyên**. Trong đồ án, số được gán theo thứ tự chữ cái. Ví dụ `occupation` sắp theo chữ cái: `Adm-clerical = 0`, `Armed-Forces = 1`, `Craft-repair = 2`, ... (đây là ví dụ minh họa cách gán, không phải bảng mã thật của notebook).

### Thứ tự giả

Với biến **danh nghĩa**, thứ tự chữ cái chẳng liên quan đến thu nhập. Nhưng mô hình tuyến tính thấy một cột số duy nhất và sẽ giả định:

- `Craft-repair (2)` "lớn gấp đôi" `Armed-Forces (1)`;
- khoảng cách từ 0 đến 1 bằng khoảng cách từ 1 đến 2;
- thu nhập thay đổi **tuyến tính** theo mã số.

Không điều nào đúng. Nếu đổi thứ tự bảng mã (ví dụ sắp ngược) thì kết quả mô hình tuyến tính đổi theo, dù thông tin thật không đổi. Đó là dấu hiệu mã hóa đang chứa thông tin giả.

### Ưu điểm và nhược điểm

| | |
|---|---|
| Ưu | Chỉ 1 cột mỗi biến, nhanh, gọn. Hợp lý với biến **thứ bậc** thật sự. |
| Nhược | Với biến danh nghĩa: tạo thứ tự và khoảng cách giả. Mô hình tuyến tính, k-NN bị lừa nặng. Mô hình cây ít bị hơn vì có thể cắt ở nhiều ngưỡng để tách từng nhãn. |

### So sánh với One-Hot

| | One-Hot | Ordinal |
|---|---|---|
| Số cột mỗi biến | $k$ hoặc $k-1$ | 1 |
| Thứ tự giả | Không | Có (với danh nghĩa) |
| Hợp với | Mô hình tuyến tính, k-NN | Biến thứ bậc thật; mô hình cây |

**Trên Adult.** Ordinal cho ma trận 13 cột, nhưng F1 5-fold chỉ **0.5687**, thấp nhất trong 5 cách (xem mục 9). Số này chưa tách riêng được hai nguyên nhân: thứ tự giả, và việc cột Ordinal không được chuẩn hóa (mã tới 40, lệch xa thang 0–1 của cột số khác, xem [file 08](08_chuan-hoa.md)).

### Câu hỏi vấn đáp

**Khi nào Ordinal đúng?**
Khi các nhãn thật sự có thứ tự (mức học vấn, cỡ S/M/L). Với `occupation` thì sai vì tạo thứ tự giả.

**Mô hình nào chịu được Ordinal cho biến danh nghĩa?**
Mô hình cây, vì nó chia theo ngưỡng và có thể tách từng nhãn. Mô hình tuyến tính thì không.

---

## 4. Target Encoding (mã hóa theo nhãn đích)

### Vấn đề đặt ra

`native-country` có 41 nhãn: One-Hot cần khoảng 40 cột. Có cách nào dùng **một cột số mang đúng thông tin hữu ích**, tức là liên quan tới việc kiếm hơn 50K?

### Nó làm gì

Thay mỗi nhãn bằng **trung bình của nhãn đích $y$** (với Adult: tỉ lệ người có thu nhập `>50K`, $y = 1$) trong nhóm đó. Còn gọi là mean encoding.

Ví dụ tính tay: 9 dòng, cột `occupation` và nhãn $y$ (1 là `>50K`):

| Nhãn | Các giá trị $y$ | Số dòng $n$ | Trung bình |
|---|---|---|---|
| Exec | 1, 1, 0, 1 | 4 | 3/4 = 0.75 |
| Sales | 0, 0, 1, 0 | 4 | 1/4 = 0.25 |
| Armed | 1 | 1 | 1/1 = 1.00 |

Mỗi dòng `Exec` được mã hóa thành 0.75, `Sales` thành 0.25, `Armed` thành 1.00.

### Rò rỉ nhãn (target leakage)

Cột mã hóa được tính **từ chính $y$**. Nếu dùng $y$ của dòng $i$ để tính giá trị mã hóa rồi gán lại cho chính dòng $i$, thông tin về đáp án đã lọt vào đặc trưng.

Ví dụ cực đoan: nhãn `Armed` chỉ có 1 dòng, $y = 1$. Giá trị mã hóa của dòng đó là 1.00 **đúng bằng đáp án**. Mô hình chỉ cần học "đặc trưng = 1 thì $y = 1$" là đúng 100% trên train, nhưng đây là học thuộc, không khái quát được. Điểm trên train đẹp, điểm trên dữ liệu mới tệ. Đây là cùng loại hậu quả với rò rỉ dữ liệu ở [file 01](01_chia-du-lieu.md), nhưng rò rỉ qua **nhãn** chứ không phải qua test set.

Nhãn càng hiếm (nhóm ít dòng), rò rỉ càng nặng. Với nhóm lớn (hàng nghìn dòng), một dòng chỉ góp 1/n vào trung bình nên rò rỉ nhỏ. Vì vậy với các cột Adult có ít nhãn so với 39 nghìn dòng, chênh lệch giữa cách ngây thơ và cách đúng có thể **nhỏ**; kết luận phải dựa vào số thật từ `target_leakage_check`, không đoán trước.

### Cross fitting: tính mã hóa mà không nhìn đáp án của chính dòng đó

Chia train thành $K$ fold (ở đây $K = 5$, xem cross-validation ở [file 08](08_chuan-hoa.md)). Với mỗi dòng ở fold $j$, giá trị mã hóa được tính **chỉ từ các fold khác**. Dòng đó không "thấy" $y$ của chính nó.

Ví dụ tính tay, chia 2 fold; nhãn `Armed` chỉ có 1 dòng, nằm ở fold 1. Khi mã hóa dòng này, ta chỉ dùng fold 2, mà fold 2 không có nhãn `Armed`. Khi nhóm không có dữ liệu thì dùng **trung bình toàn cục** (ở ví dụ 9 dòng: 5 dòng $y = 1$, nên 5/9 ≈ 0.556). Giá trị mã hóa của `Armed` là 0.556 chứ không phải 1.00: không còn chứa đáp án.

Trong scikit-learn, `TargetEncoder(cv=5)` làm đúng việc này khi gọi `fit_transform` trên train. Với test (chỉ `transform`), mã hóa dùng trung bình tính trên **toàn bộ train**, vì test không có $y$ lọt vào.

**Trên Adult** (`target_leakage_check`; "ngây thơ" là mean encoding tính trên toàn train rồi áp lại cho chính train):

| | F1 CV (encoder trong `Pipeline`, hoặc ngây thơ tính trước CV) | F1 trên chính train | Chênh lệch (train − CV) |
|---|---|---|---|
| Cross-fit (`TargetEncoder`, 5 fold) | 0.6549 | 0.6559 | 0.0010 |
| Ngây thơ | 0.6548 | 0.6563 | 0.0015 |

Chênh lệch **rất nhỏ** ở cả hai cách, vì mọi nhóm đều lớn so với 39073 dòng: một dòng chỉ đóng góp 1/n vào trung bình nhóm nên gần như không "chép lại" nhãn của chính nó. Rò rỉ lộ ra ở nhóm nhỏ: `native-country = Holand-Netherlands` chỉ có **1 dòng**; bản ngây thơ mã hóa nó thành **0.000** (đúng bằng $y$ của dòng đó, chép lại đáp án), bản cross-fit cho **0.239** (gần tỉ lệ `>50K` toàn cục 0.2393, vì khi dòng đó bị giữ lại ở fold kiểm tra thì nhóm của nó không có dữ liệu nào để tính, nên rơi về trung bình toàn cục).

Khi đánh giá bằng cross-validation, encoder còn phải nằm **bên trong** `Pipeline` ([file 08](08_chuan-hoa.md)). Nếu mã hóa cả train trước rồi mới chia fold để chấm điểm, $y$ của fold kiểm tra đã lọt vào encoder: lại rò rỉ.

### Smoothing (làm mượt)

Nhóm ít dòng cho trung bình rất nhiễu (một dòng thì trung bình chỉ có thể là 0 hoặc 1). Smoothing **kéo** trung bình nhóm về trung bình toàn cục, kéo mạnh khi nhóm nhỏ:

$$
\text{enc}(c) = \frac{n_c \cdot \bar{y}_c + m \cdot \bar{y}}{n_c + m}
$$

- $c$: một nhãn (ví dụ `Armed`).
- $n_c$: số dòng có nhãn $c$.
- $\bar{y}_c$: trung bình $y$ của nhóm $c$.
- $\bar{y}$: trung bình $y$ toàn bộ train.
- $m$: độ mượt (số "dòng ảo" của trung bình toàn cục). $m$ càng lớn, càng kéo về $\bar{y}$.

Ví dụ tính tay với $m = 2$, $\bar{y} = 5/9 \approx 0.556$:

| Nhãn | $n_c$ | $\bar{y}_c$ | enc |
|---|---|---|---|
| Exec | 4 | 0.75 | (4·0.75 + 2·0.556) / 6 ≈ 0.685 |
| Sales | 4 | 0.25 | (4·0.25 + 2·0.556) / 6 ≈ 0.352 |
| Armed | 1 | 1.00 | (1·1 + 2·0.556) / 3 ≈ 0.704 |

`Armed` từ 1.00 bị kéo xuống 0.704, kéo mạnh nhất vì chỉ có 1 dòng. `Exec` và `Sales` (4 dòng) chỉ nhích nhẹ. (`TargetEncoder` của scikit-learn có chế độ `smooth="auto"` tự chọn $m$ theo dữ liệu; ví dụ trên dùng $m$ cố định chỉ để tính tay.)

### Ưu điểm và nhược điểm

| | |
|---|---|
| Ưu | Chỉ 1 cột, kể cả nhãn rất nhiều. Mã hóa trực tiếp mối liên hệ với nhãn đích. |
| Nhược | Dễ rò rỉ nhãn nếu làm ngây thơ; phải cross fitting và đặt trong `Pipeline`. Nhóm hiếm cho giá trị nhiễu (cần smoothing). Giá trị mã hóa của train (cross fitted) và test (tính trên toàn train) hơi khác bản chất, nên khó giải thích. |

### Câu hỏi vấn đáp

**Target leakage trong Target Encoding là gì?**
Giá trị mã hóa của một dòng được tính bằng cả $y$ của chính dòng đó, nên đặc trưng chứa đáp án; mô hình học thuộc, điểm trên train đẹp nhưng không khái quát.

**Cross fitting giải quyết thế nào?**
Mã hóa mỗi dòng bằng trung bình tính từ các fold **không chứa** dòng đó.

**Vì sao rò rỉ của mean encoding ngây thơ gần như không thấy trên Adult?**
Mỗi nhãn có rất nhiều dòng (chỉ nhãn rất hiếm như `Holand-Netherlands`, 1 dòng, mới bị chép lại đáp án). Một dòng chỉ đóng góp 1/$n_c$ vào trung bình nhóm, nên chênh lệch F1 chỉ 0.0015 so với 0.0010. Rò rỉ vẫn có thật và nghiêm trọng với nhãn hiếm hoặc cột nhiều nhãn; cross fitting vẫn là cách làm đúng.

**Smoothing để làm gì?**
Nhóm ít dòng cho trung bình nhiễu và dễ cực đoan (0 hoặc 1); smoothing kéo nó về trung bình toàn cục, mạnh hơn khi nhóm nhỏ.

---

## 5. Binary Encoding

### Vấn đề đặt ra

One-Hot cho `native-country` cần khoảng 40 cột, nhiều cột gần như toàn 0 (nhãn hiếm). Ordinal chỉ 1 cột nhưng tạo thứ tự giả. Có cách trung gian?

### Nó làm gì

Ba bước:

1. Đánh số nhãn (học trên train): nhãn thứ nhất → 0, nhãn thứ hai → 1, ...
2. Viết số đó dưới dạng **nhị phân**.
3. Mỗi bit là một cột 0/1.

Ví dụ tính tay 5 nhãn: cần $\lceil \log_2 5 \rceil = 3$ bit.

| Nhãn | Mã | Nhị phân | bit 2 | bit 1 | bit 0 |
|---|---|---|---|---|---|
| A | 0 | 000 | 0 | 0 | 0 |
| B | 1 | 001 | 0 | 0 | 1 |
| C | 2 | 010 | 0 | 1 | 0 |
| D | 3 | 011 | 0 | 1 | 1 |
| E | 4 | 100 | 1 | 0 | 0 |

Với `native-country`: 41 nhãn, $2^5 = 32 < 41 \le 64 = 2^6$, nên cần $\lceil \log_2 41 \rceil = 6$ cột thay vì khoảng 40 của One-Hot.

**Nhãn lạ ở test**: trong đồ án, nhãn chưa thấy lúc `fit` được gán mã toàn 0 (assert trong notebook kiểm tra: 5 nhãn → 3 bit, nhãn lạ → `000`). Trên Adult test không có nhãn lạ nào.

**Trên Adult.** `native-country` được Binary (6 cột) thay cho One-Hot (khoảng 40 cột); 6 cột phân loại còn lại One-Hot `drop="first"`. Ma trận: **51 cột** (6 số + 6 bit + 39 cột One-Hot của 6 cột còn lại). F1 5-fold **0.6645 ± 0.0043**, gần ngang One-Hot `drop="first"` (0.6658) mà ít hơn 34 cột.

### Ưu điểm và nhược điểm

| | |
|---|---|
| Ưu | Rất ít cột: $\lceil \log_2 k \rceil$. Không cần $y$ nên không rò rỉ nhãn. |
| Nhược | Các bit không có ý nghĩa riêng. Hai nhãn không liên quan có thể chung nhiều bit (D = 011 và C = 010 chung 2 bit, chỉ vì được đánh số liền nhau), tạo "gần nhau" giả, dù yếu hơn Ordinal. Khó giải thích hệ số từng cột. |

Quy ước của đề: chỉ áp Binary cho cột **hơn 20 nhãn**, tức chỉ `native-country`. Sáu cột còn lại dùng One-Hot `drop="first"`.

### Câu hỏi vấn đáp

**Binary Encoding cần mấy cột cho 41 nhãn?**
$\lceil \log_2 41 \rceil = 6$ cột.

**Nhược điểm chính?**
Các bit không có nghĩa riêng; các nhãn có mã gần nhau chia sẻ bit một cách tình cờ.

---

## 6. Frequency Encoding (mã hóa theo tần suất)

### Vấn đề đặt ra

Muốn một cột duy nhất mà **không dùng $y$** (không sợ rò rỉ nhãn) và không có thứ tự chữ cái vô nghĩa.

### Nó làm gì

Thay mỗi nhãn bằng **tỉ lệ xuất hiện** của nó trên train:

$$
\text{freq}(c) = \frac{n_c}{n}
$$

với $n_c$ là số dòng có nhãn $c$, $n$ là tổng số dòng train.

Ví dụ tính tay, 10 dòng cột `race`: `White` 7 dòng, `Black` 2 dòng, `Other` 1 dòng.

| Nhãn | $n_c$ | freq |
|---|---|---|
| White | 7 | 0.7 |
| Black | 2 | 0.2 |
| Other | 1 | 0.1 |

Nhãn lạ ở test: gán 0 (chưa từng thấy trên train, tần suất 0).

### Ưu điểm và nhược điểm

| | |
|---|---|
| Ưu | 1 cột mỗi biến. Không dùng $y$ nên không rò rỉ nhãn. Đơn giản. |
| Nhược | **Hai nhãn cùng tần suất bị trộn làm một**: nếu `Black` và `Asian-Pac-Islander` cùng 2 dòng thì cùng nhận 0.2, mô hình không phân biệt được dù hai nhóm khác nhau. Giả định "nhãn phổ biến hơn thì có ảnh hưởng theo chiều nào đó" có thể không đúng. Tần suất tạo thứ tự (theo độ phổ biến), tuy có nghĩa hơn thứ tự chữ cái. |

**Trên Adult.** Frequency áp cho cả 7 cột phân loại: ma trận 13 cột, VIF max chỉ **2.22**, nhưng F1 5-fold **0.6228**, thấp hơn One-Hot/Binary khoảng 0.04. Tần suất của nhãn chỉ nói nhãn đó phổ biến, không nói nó liên quan tới thu nhập, và nhiều nhãn bị trộn lại khi tần suất gần nhau.

### Câu hỏi vấn đáp

**Frequency Encoding có gây rò rỉ nhãn không?**
Không, vì nó chỉ đếm số lần xuất hiện, không đụng đến $y$.

**Nhược điểm lớn nhất?**
Hai nhãn khác nhau nhưng cùng tần suất sẽ nhận cùng một giá trị, mất khả năng phân biệt.

---

## 7. High cardinality (số nhãn rất nhiều)

### Vấn đề đặt ra

**Cardinality** là số nhãn khác nhau của một cột. **High cardinality** là cột có rất nhiều nhãn; đề lấy ngưỡng **hơn 20**. Với Adult, chỉ `native-country` (41 nhãn) vượt ngưỡng.

Với One-Hot, mỗi nhãn một cột, nên cột high-cardinality làm ma trận rộng (thêm khoảng 40 cột), thưa (đa số 0), và nhiều nhãn hiếm (ví dụ quốc gia chỉ vài dòng) khiến mô hình học thuộc. Với dữ liệu có hàng nghìn nhãn (mã bưu điện, ID) thì One-Hot gần như không dùng được.

### Các hướng xử lý (đều là phương pháp ở trên)

| Hướng | Số cột cho 41 nhãn | Ghi chú |
|---|---|---|
| One-Hot | khoảng 40 | đầy đủ thông tin, rộng và thưa |
| Binary | 6 | gọn, không dùng $y$ |
| Frequency | 1 | không dùng $y$, nhãn cùng tần suất bị trộn |
| Target | 1 | dùng $y$, cần cross fitting |

Chọn bằng thực nghiệm: so F1 (cross-validation), số cột, và VIF (mục sau), như thiết kế của bước 06.

### Câu hỏi vấn đáp

**Vì sao One-Hot không hợp với cột nhiều nhãn?**
Số cột tăng bằng số nhãn, ma trận thưa, nhãn hiếm dễ gây học thuộc.

---

## 8. VIF (variance inflation factor, hệ số phóng đại phương sai)

### Vấn đề đặt ra

[File 03](03_tuong-quan.md) kiểm tra đa cộng tuyến bằng cách tìm cặp cột có $|r| > 0.9$. Cách đó **chỉ nhìn theo cặp**, và chỉ trên cột số. Sau khi mã hóa, ta có hàng chục cột 0/1, và đa cộng tuyến có thể ẩn trong **tổ hợp** nhiều cột (như bẫy biến giả: không cặp nào trùng nhau nhưng tổng cả nhóm bằng hằng số). Cần thước đo bắt được cả trường hợp này.

### Nó làm gì

Với cột thứ $j$, dùng **tất cả các cột còn lại** để dự đoán nó bằng hồi quy tuyến tính, đo hệ số xác định $R^2_j$ (tỉ lệ phương sai của cột $j$ được các cột khác giải thích). Rồi:

$$
\text{VIF}_j = \frac{1}{1 - R^2_j}
$$

- $R^2_j$: tỉ lệ phương sai của cột $j$ mà các cột khác giải thích được, từ 0 đến 1. (Đây chính là "tỉ lệ phương sai giải thích" mà đề bài nhắc đến.)
- $R^2_j = 0$: cột $j$ độc lập tuyến tính với các cột khác, VIF = 1.
- $R^2_j \to 1$: cột $j$ gần như suy ra được từ cột khác, VIF tiến ra vô cực. Tới đúng 1 thì VIF = vô cực (chia cho 0).

Mỗi cột có một VIF; ta xem **VIF lớn nhất** và **số cột VIF > 10**.

**Ngưỡng thường dùng:**

| VIF | $R^2_j$ tương ứng | Cách hiểu thông dụng |
|---|---|---|
| 1 | 0 | không đa cộng tuyến |
| 5 | 0.80 | bắt đầu đáng chú ý |
| 10 | 0.90 | đa cộng tuyến nặng |
| ∞ | 1 | cột suy ra hoàn toàn từ cột khác |

Ý nghĩa tên gọi: sai số chuẩn của hệ số cột $j$ bị phóng đại $\sqrt{\text{VIF}_j}$ lần so với khi không có đa cộng tuyến. VIF = 10 nghĩa là sai số chuẩn to gấp $\sqrt{10} \approx 3.2$ lần.

Cách tính trong đồ án: thêm một cột hằng số, rồi dùng `variance_inflation_factor` của statsmodels. Mỗi cột cần một hồi quy nên chậm; do đó tính trên mẫu con 10000 dòng của train với `random_state` cố định.

### Ví dụ tính tay: VIF thấy được cái tương quan theo cặp không thấy

Cho $x_1$, $x_2$ độc lập, cùng phương sai, và $x_3 = x_1 + x_2$.

- Tương quan theo cặp: $r(x_3, x_1) = r(x_3, x_2) = 1/\sqrt{2} \approx 0.71$, $r(x_1, x_2) = 0$. **Không cặp nào vượt 0.9.** Quy tắc cặp báo "ổn".
- Nhưng $x_3$ suy ra **hoàn toàn** từ $x_1, x_2$: $R^2_3 = 1$, VIF$_3 = \infty$.

Ví dụ khác, hai cột với $r = 0.9$: $R^2 = 0.81$, VIF $= 1/0.19 \approx 5.26$. Với $r = 0.95$: $R^2 = 0.9025$, VIF $\approx 10.3$. Tức ngưỡng $|r| > 0.9$ theo cặp tương ứng VIF khoảng 5, chưa tới ngưỡng 10; VIF cho cái nhìn thống nhất, và quan trọng hơn, phát hiện được tổ hợp nhiều cột.

### Trên Adult: VIF của từng cách mã hóa

Số thật từ `vif_summary` (mẫu con 10000 dòng của train). "Hạng khuyết" (rank deficit) = số cột thừa không suy ra được độc lập, tức số cột bị suy ra hoàn toàn từ cột khác.

| Cách mã hóa | Số cột | VIF max | Số cột VIF > 10 | Hạng khuyết |
|---|---|---|---|---|
| One-Hot đủ cột | 92 | ∞ | 85 | 9 |
| One-Hot `drop="first"` | 85 | ∞ | 12 | 2 |
| Ordinal | 13 | 1.68 | 0 | 0 |
| Target | 13 | 16.57 (`relationship`, `marital-status`) | xem notebook | 0 |
| Binary (51 cột) | 51 | ∞ | 9 | 2 |
| Frequency | 13 | 2.22 | 0 | 0 |

(Số cột VIF > 10 của Target: xem `vif_summary` trong notebook. Hạng khuyết của Target không được nhật ký ghi; VIF max hữu hạn nên coi là 0.)

Đọc bảng:

- **One-Hot đủ cột = ∞**: mỗi nhóm cột cộng lại bằng 1, trùng cột hằng số, đúng bẫy biến giả. VIF xác nhận bằng số: 9 cột thừa, tương ứng 7 ràng buộc "tổng bằng 1" (mỗi cột phân loại một) cộng thêm 2 cặp trùng khít bên dưới.
- **`drop="first"` vẫn = ∞**: bẫy biến giả đã hết, nhưng còn **hai cặp cột trùng khít do bước điền khuyết** ([file 06](06_dien-khuyet.md)): `impute_adult` gán nhãn cho `workclass` và `occupation` **trên cùng các dòng**, nên
  - `occupation_Unknown` ≡ `workclass_Unknown` (2233 dòng),
  - `occupation_Not-applicable` ≡ `workclass_Never-worked` (8 dòng).

  Hai cột đồng nhất 0/1 trên mọi dòng → $R^2 = 1$ → VIF = ∞. Đây là **đa cộng tuyến mới phát sinh** (đúng thứ đề yêu cầu tìm) do pipeline tiền xử lý tự tạo ra, không có sẵn trong dữ liệu gốc dạng số, và tương quan theo cặp trên cột số ở file 03 không thể thấy.
- **Ordinal (1.68) và Frequency (2.22)**: mỗi biến chỉ một cột nên không có bẫy biến giả; VIF thấp. (Không có nghĩa mã hóa tốt: F1 của hai cách này thấp.)
- **Target max 16.57**: `relationship` và `marital-status` mô tả gần cùng một điều (xem mục dưới).
- **Cột `native-country_United-States` VIF 141.5 ở One-Hot**: `drop="first"` bỏ nhãn đầu theo chữ cái (`Cambodia`, nhãn hiếm) làm mức tham chiếu; các cột còn lại gần như tổng bằng 1 bù cho `United-States` chiếm đa số nên cột này rất giống hằng số. Binary hết vấn đề này. `race_White` 13.0 cùng lý do (mức tham chiếu là nhãn hiếm `Amer-Indian-Eskimo`). Đây **không** phải đa cộng tuyến hoàn toàn.

### Cách chữa trong ma trận cuối

Bỏ hai cột `occupation_Unknown` và `occupation_Not-applicable` (hai cột `workclass` tương ứng đã mang đúng thông tin đó). Ma trận cuối: **49 cột**, hạng khuyết 0, VIF max **34.4** (`marital-status_Married-civ-spouse`), 5 cột VIF > 10 (các cột `relationship_*`, `marital-status_Married-civ-spouse` và `race_White` 13.0 giữ nguyên).

**VIF 34 của `marital-status`/`relationship`**: không phải lỗi, cũng không phải đa cộng tuyến hoàn toàn. `relationship = Husband` gần như trùng `marital-status = Married-civ-spouse` (cặp vợ chồng: `Husband` và `Wife` đều có `Married-civ-spouse`), nên hai biến mô tả gần cùng một điều. Bước chọn đặc trưng sẽ xem xét có nên giữ cả hai.

### So sánh VIF với ngưỡng $|r| > 0.9$ ở file 03

| | $\vert r \vert > 0.9$ theo cặp ([file 03](03_tuong-quan.md)) | VIF |
|---|---|---|
| Nhìn | từng cặp cột | một cột so với **tất cả** cột còn lại |
| Bắt được tổ hợp (ví dụ $x_3 = x_1 + x_2$, hoặc $k$ cột One-Hot cộng bằng 1) | Không | Có |
| Áp cho cột phân loại sau mã hóa | không tiện (cột 0/1 hàng chục cái) | dùng được trực tiếp |
| Tốc độ | nhanh (một ma trận tương quan) | chậm hơn (một hồi quy mỗi cột) |
| Ngưỡng | 0.9 | 5 hoặc 10 |

### Câu hỏi vấn đáp

**VIF là gì, công thức?**
$\text{VIF}_j = 1/(1 - R^2_j)$, với $R^2_j$ là tỉ lệ phương sai của cột $j$ được các cột còn lại giải thích. VIF càng lớn, đa cộng tuyến càng nặng; thường coi > 10 là nặng.

**Vì sao không chỉ dùng tương quan từng cặp?**
Đa cộng tuyến có thể nằm trong tổ hợp nhiều cột mà không cặp nào tương quan cao (như $x_3 = x_1 + x_2$). VIF hồi quy cột đó theo tất cả cột còn lại nên bắt được.

**Sao bỏ 2 cột `occupation` trùng mà không mất thông tin?**
`occupation_Unknown` luôn bằng `workclass_Unknown` trên mọi dòng (2233 dòng), `occupation_Not-applicable` luôn bằng `workclass_Never-worked` (8 dòng). Hai cột bị bỏ chỉ lặp lại thông tin còn nằm trong cột `workclass`, nên mô hình không mất gì.

**VIF 34 của `marital-status`/`relationship` có phải lỗi không?**
Không. Không phải đa cộng tuyến hoàn toàn (VIF hữu hạn) mà là hai biến mô tả gần cùng một điều, `Husband` ≈ `Married-civ-spouse`. Bước lựa chọn đặc trưng sẽ xem xét.

**Vì sao One-Hot đủ cột cho VIF vô cực?**
Các cột của một biến cộng lại bằng 1 ở mọi dòng, bằng đúng cột hằng số, nên mỗi cột suy ra hoàn toàn từ phần còn lại: $R^2 = 1$.

---

## 9. So sánh 5 cách mã hóa

Theo thứ tự xuất hiện. Ghi chú về cột "Số cột" lấy `native-country` (41 nhãn) làm ví dụ cho một biến.

| | One-Hot | Ordinal | Target | Binary | Frequency |
|---|---|---|---|---|---|
| Số cột cho 41 nhãn | 41 (đủ) hoặc 40 (`drop="first"`) | 1 | 1 | 6 | 1 |
| Dùng $y$ | Không | Không | **Có** | Không | Không |
| Nguy cơ rò rỉ nhãn | Không | Không | **Có** nếu không cross fitting | Không | Không |
| Thứ tự giả | Không | **Có** (chữ cái) | Có nghĩa (theo tỉ lệ `>50K`) | Yếu (bit chung ngẫu nhiên) | Có nghĩa yếu (theo độ phổ biến) |
| Mất thông tin | Không | Không mất nhưng bị bóp méo | Nhãn cùng trung bình bị trộn; nhóm hiếm nhiễu | Không | Nhãn cùng tần suất bị trộn |
| Đa cộng tuyến | Đủ cột: **hoàn hảo**; `drop="first"`: hết | Không có bẫy biến giả | Không có bẫy biến giả | Không có bẫy biến giả; bit có thể tương quan nhẹ | Không có bẫy biến giả |
| Dễ giải thích | Dễ nhất | Dễ nhưng sai ý nghĩa | Trung bình | Khó | Dễ |
| Hợp với | Tuyến tính, k-NN (ít nhãn) | Biến thứ bậc; cây | Nhiều nhãn, cần pipeline cẩn thận | Cột > 20 nhãn | Khi tần suất liên quan đến kết quả |

### Kết quả thật trên Adult

Pipeline + `LogisticRegression(max_iter=1000)`, F1 5-fold (`StratifiedKFold`, [file 08](08_chuan-hoa.md)), lớp dương là `>50K` (chiếm 0.2393):

| Cách mã hóa | Số cột | F1 5-fold (trung bình ± độ lệch chuẩn) |
|---|---|---|
| One-Hot `drop="first"` | 85 | 0.6658 ± 0.0041 |
| One-Hot đủ cột | 92 | 0.6652 ± 0.0031 |
| Binary (`native-country`) + One-Hot `drop="first"` | 51 | 0.6645 ± 0.0043 |
| Target (cross fitting) | 13 | 0.6549 ± 0.0075 |
| Frequency | 13 | 0.6228 ± 0.0045 |
| Ordinal | 13 | 0.5687 ± 0.0101 |

Nhận xét:

- Ba cách đầu cách nhau chưa tới 0.002, nhỏ hơn độ lệch chuẩn giữa các fold (khoảng 0.003–0.004), nên **không phân biệt được** về F1. Khác biệt nằm ở số cột và VIF.
- One-Hot đủ cột cho F1 gần ngang `drop="first"` dù đa cộng tuyến hoàn hảo: hồi quy logistic của scikit-learn có điều chuẩn L2 mặc định nên vẫn chọn được một nghiệm. Đa cộng tuyến hại chủ yếu ở **việc diễn giải hệ số**, ít hại điểm dự đoán.
- Ordinal thấp nhất, nhưng gồm cả thứ tự giả lẫn thang đo chưa chuẩn hóa; notebook ghi rõ không tách riêng được hai nguyên nhân.
- Target và Frequency dùng 1 cột mỗi biến nên mất thông tin so với One-Hot, F1 thấp hơn.

### Lựa chọn cuối trong notebook

**One-Hot `drop="first"` cho 6 cột ≤ 20 nhãn + Binary cho `native-country`**, rồi bỏ hai cột `occupation` trùng: **49 cột**, hạng khuyết 0, VIF max 34.4, F1 5-fold **0.6645 ± 0.0048**. Lý do: F1 ngang cách tốt nhất, nhưng ít cột hơn One-Hot (85) và không có cột nào phụ thuộc hoàn toàn.

Quy tắc gợi ý trong plan: nhãn ≤ 20 dùng One-Hot `drop="first"` (mô hình tuyến tính); nhãn > 20 chọn giữa Binary, Target, Frequency theo F1.

### Câu hỏi vấn đáp tổng hợp

**Cột có 41 nhãn, nên mã hóa thế nào?**
Cân nhắc Binary (6 cột), Frequency hoặc Target (1 cột); chọn theo F1 cross-validation và số cột. One-Hot cũng được nhưng thêm khoảng 40 cột thưa.

**Phương pháp nào cần đặc biệt cẩn thận về rò rỉ, vì sao?**
Target Encoding, vì dùng $y$ để tính đặc trưng. Phải cross fitting và đặt trong `Pipeline` khi chạy cross-validation.

**Mô hình tuyến tính dùng Ordinal cho `occupation` thì sao?**
Mô hình học ra quan hệ tuyến tính giả theo thứ tự chữ cái. Nên dùng One-Hot `drop="first"` cho cột ít nhãn.
