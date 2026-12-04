# 14. Dữ liệu văn bản và độ dài văn bản

Tài liệu cho [bước 11](../plans/11_eda-van-ban.md). Phần cài đặt nằm trong `book/04_EDA_text.ipynb` (mục 1 "Tải dữ liệu và kiểm tra điều kiện" và mục 2 "Độ dài văn bản") và `book/imdb_data.py`.

Câu hỏi của file: **Văn bản khác dữ liệu bảng ở đâu, vì sao phải bỏ review trùng và giữ nguyên cách chia train/test gốc của IMDB, và độ dài review có khác nhau giữa review khen (`pos`) và chê (`neg`) không?**

Kiến thức nền (không giải thích lại):

- Rò rỉ dữ liệu (data leakage), train/test, `random_state`: [file 01](01_chia-du-lieu.md).
- D'Agostino-Pearson, skewness, p-value, H0/H1, mức ý nghĩa α: [file 02](02_kiem-dinh-phan-phoi-chuan.md).
- Mann-Whitney U (ý tưởng xếp hạng, ví dụ tính tay, vì sao dùng khi dữ liệu không chuẩn): [file 05](05_kiem-dinh-co-che-thieu.md), mục 1.
- Độ lớn hiệu ứng (effect size) và vì sao n lớn thì p-value gần như luôn nhỏ: [file 10](10_lua-chon-dac-trung.md).

Thứ tự đọc: văn bản như dữ liệu → tập IMDB và cách chia → review trùng → tách từ tối giản → phân phối độ dài → Mann-Whitney U và rank-biserial.

---

## 1. Văn bản như dữ liệu

### Vấn đề đặt ra

Ở phần bảng, mỗi dòng có vài cột số hoặc nhãn rõ ràng. Một review phim chỉ là một chuỗi ký tự dài. Máy tính không so sánh, đếm hay lấy trung bình được chuỗi ký tự, nên trước hết ta phải **đo được** những gì có trong văn bản. EDA văn bản chính là bước đó: đếm độ dài, đếm từ, xem từ nào hay xuất hiện.

### Các thuật ngữ

| Thuật ngữ | Nghĩa | Trong đồ án |
|---|---|---|
| Corpus | Toàn bộ tập văn bản | 25 000 review của train (sau khi bỏ trùng thì ít hơn một chút) |
| Document (tài liệu) | Một đơn vị văn bản | Một review |
| Token | Một mẩu nhỏ sau khi cắt văn bản, thường là một từ | `great`, `movie`, `br` |
| Tokenization (tách từ) | Quá trình cắt văn bản thành token | Ở bước này chỉ dùng một quy tắc đơn giản (mục 4). Bước sau so sánh 4 chiến lược |
| Type | Một **từ khác nhau** (đếm mỗi từ một lần) | `the` là một type |
| Vocabulary (từ vựng) | Tập tất cả type, kích thước ký hiệu V | Số từ khác nhau trong train |
| N | Tổng số token (đếm cả lặp) | Tổng số từ trong train |

**Type so với token** là chỗ dễ nhầm nhất. Ví dụ câu `the cat saw the dog`: có **N = 5 token** (`the`, `cat`, `saw`, `the`, `dog`) nhưng chỉ **V = 4 type** (`the` lặp). Các chỉ số ở [file 15](15_tan-suat-tu.md) đều dựa trên cặp (V, N) này.

---

## 2. Tập IMDB và cách chia train/test

### Bài toán

Mỗi review có nhãn `neg` (chê) hoặc `pos` (khen). Dự đoán nhãn từ nội dung gọi là **phân loại cảm xúc** (sentiment analysis). Tập `stanfordnlp/imdb` có train 25 000 và test 25 000, mỗi phần 12 500 `neg` + 12 500 `pos`, nên **hai lớp cân bằng** (khác Adult).

### Vì sao giữ cách chia gốc, không chia lại 80/20

Ở phần bảng, ta chia ngẫu nhiên 80/20 vì các dòng độc lập. Với IMDB, người làm tập dữ liệu đã chọn train và test từ **hai nhóm phim khác nhau**. Lý do: review của cùng một phim thường nhắc lại cùng tên diễn viên, tên nhân vật, cốt truyện. Nếu trộn ngẫu nhiên, mô hình có thể "thuộc" tên phim thay vì học cảm xúc, rồi điểm test cao một cách giả tạo.

Giữ split gốc nghĩa là test mô phỏng đúng tình huống thực tế: **review của phim mô hình chưa từng thấy**. Điều này cũng cần cho phép đo OOV (từ không có trong từ vựng train) ở các bước sau.

### Vì sao phải bỏ review trùng

Trong dữ liệu có review giống hệt nhau về nội dung. Số đếm ở bước này: **96 review trùng trong train, 199 trong test, và 123 review xuất hiện ở cả train lẫn test**.

- **Trùng trong cùng một phần** (96 và 199): làm tần suất từ bị đếm lặp, thống kê lệch nhẹ. Bỏ bản sao, giữ bản đầu.
- **Có ở cả train và test** (123): đây là **rò rỉ dữ liệu** ([file 01](01_chia-du-lieu.md)). Mô hình học câu trả lời của một review ở train, rồi bị "hỏi" lại đúng review đó ở test. Giống học thuộc đề thi. Ta bỏ chúng khỏi **test** (giữ ở train).
- **Trùng nội dung nhưng khác nhãn**: cùng một văn bản mà vừa `neg` vừa `pos` là nhãn mâu thuẫn, không tin được nên bỏ hết các bản đó.

Sau khi bỏ trùng, train còn khoảng 24 900 dòng, vẫn thừa điều kiện đề bài (≥ 10 000 mẫu, ≥ 2 nhãn).

---

## 3. Tách từ tối giản cho EDA

### Vấn đề đặt ra

Muốn đếm từ thì phải cắt văn bản thành từ. Nhưng EDA phải nhìn dữ liệu **trước** khi tiền xử lý, nên không được dọn dẹp gì (không bỏ HTML, không bỏ stop words). Ta dùng quy tắc nhỏ nhất đủ để đếm, và **ghi rõ** quy tắc đó.

### Nó làm gì

1. Chuyển toàn bộ về chữ thường.
2. Lấy các chuỗi chữ cái bằng biểu thức chính quy (regex), ví dụ `[a-z]+(?:'[a-z]+)?`: một hay nhiều chữ cái, có thể kèm một phần sau dấu nháy đơn (để giữ `don't` là một từ).

Ví dụ tính tay với chuỗi `Don't miss it!<br /><br />Great`:

- chữ thường: `don't miss it!<br /><br />great`
- token: `don't`, `miss`, `it`, `br`, `br`, `great` (dấu `!`, `<`, `/`, `>` bị bỏ vì không phải chữ cái).

### Vì sao `br` lọt vào top-50

Thẻ HTML `<br />` (xuống dòng) có trong khoảng **59% review**, thường xuất hiện nhiều lần mỗi review. Quy tắc trên bỏ ký hiệu `<`, `/`, `>` nhưng giữ lại chữ `br`, nên `br` được đếm như một từ và leo lên top-50. Đây là **phát hiện có chủ đích**: nó là bằng chứng rằng dữ liệu còn rác HTML và bước tiền xử lý sau phải loại bỏ.

### Số từ và số ký tự (cách đo độ dài)

- **Số từ**: `len(text.split())`, tách theo khoảng trắng. Đây là "số từ thô", không dùng regex ở trên.
- **Số ký tự**: `len(text)`.

Hai cách đo hơi khác nhau (ví dụ `<br />` tính là một "từ" khi tách theo khoảng trắng, nhưng trong tokenizer regex thì thành `br`), nhưng đủ để so sánh độ dài giữa hai lớp.

---

## 4. Phân phối độ dài lệch phải và trục log

### Vấn đề đặt ra

Hầu hết review dài vài trăm từ, nhưng có review chỉ vài chục từ, và vài review dài hàng nghìn từ. Phân phối này **lệch phải** (skewness dương lớn, [file 02](02_kiem-dinh-phan-phoi-chuan.md)): đuôi bên phải kéo dài, trung bình bị kéo lên cao hơn trung vị.

### Hệ quả

- **Không chuẩn**: D'Agostino-Pearson (dùng vì n > 5000, theo luật của đề) sẽ bác bỏ giả thuyết chuẩn. Notebook in skewness và kết quả này để chứng minh, không chỉ nói bằng mắt.
- **Histogram trục thường** bị dồn vào góc trái, đuôi phải dẹt không thấy. Dùng **trục x thang log** để trải đều: khoảng cách 10 → 100 và 100 → 1000 chiếm chiều rộng bằng nhau, nên cả phần thân lẫn đuôi đều nhìn được.
- **Dùng trung vị và Mann-Whitney U thay vì trung bình và t-test**, vì trung bình bị vài review rất dài kéo lệch, còn t-test giả định gần chuẩn.

Ví dụ nhỏ: 5 review có số từ 100, 120, 130, 150, 2000. Trung bình = 500, nhưng trung vị = 130. Trung bình không đại diện cho review "điển hình".

---

## 5. Mann-Whitney U và hệ số rank-biserial áp cho độ dài

### Vấn đề đặt ra

Câu hỏi: review `pos` và `neg` có độ dài khác nhau không? (H0: hai lớp có cùng phân phối độ dài; H1: khác nhau.) Dùng Mann-Whitney U vì độ dài lệch phải. Cách tính U, ví dụ xếp hạng: xem [file 05](05_kiem-dinh-co-che-thieu.md).

### Cái bẫy: n lớn thì gần như luôn "có ý nghĩa"

Mỗi lớp khoảng 12 500 review. Với mẫu lớn như vậy, p-value rất nhạy: một chênh lệch chỉ vài từ cũng cho p < 0.05. Nhưng "khác biệt có ý nghĩa thống kê" không có nghĩa "khác biệt đủ lớn để dùng". Cần thêm một con số trả lời "**khác bao nhiêu**": độ lớn hiệu ứng ([file 10](10_lua-chon-dac-trung.md) đã giải thích ý này với η và Cramér's V).

### Hệ số rank-biserial

$$r = \frac{2U}{n_1 n_2} - 1$$

Ký hiệu:

- $U$: thống kê Mann-Whitney **của lớp `pos`**. Trong `scipy.stats.mannwhitneyu(x, y)`, giá trị U trả về là của mẫu `x`, nên phải truyền `pos` làm `x`. Đổi thứ tự thì dấu của r đảo ngược.
- $n_1, n_2$: số review của hai lớp (tích $n_1 n_2$ là tổng số cặp (pos, neg) có thể ghép).
- $r$ nằm trong $[-1, 1]$.

**Ý nghĩa**: U/(n₁n₂) chính là xác suất một review `pos` ngẫu nhiên **dài hơn** một review `neg` ngẫu nhiên (cặp bằng nhau tính nửa). Gọi xác suất đó là $P$. Khi đó

$$r = 2P - 1 = P - (1 - P)$$

tức là **xác suất `pos` dài hơn trừ xác suất `pos` ngắn hơn**.

**Cách đọc**:

| r | Ý nghĩa |
|---|---|
| r = 0 | Hai lớp ngang nhau (P = 0.5) |
| r > 0 | Review `pos` thường dài hơn |
| r < 0 | Review `neg` thường dài hơn |
| \|r\| = 1 | Mọi review của một lớp dài hơn mọi review của lớp kia |

Mốc thường dùng để đọc độ lớn (quy ước tham khảo, không phải luật): \|r\| < 0.1 hầu như không đáng kể, khoảng 0.1 đến 0.3 nhỏ, 0.3 đến 0.5 vừa, trên 0.5 lớn.

### Ví dụ tính tay (số giả định)

Độ dài (số từ): `neg` = {120, 200, 300}, `pos` = {150, 250, 400}. Có $n_1 n_2 = 9$ cặp (pos, neg). Đếm số cặp mà `pos` dài hơn:

- pos 150 > neg 120 → 1 cặp
- pos 250 > neg 120, 200 → 2 cặp
- pos 400 > cả 3 neg → 3 cặp

$U_{pos} = 6$ (không có cặp bằng nhau). Vậy $P = 6/9 = 0.667$ và

$$r = \frac{2 \cdot 6}{9} - 1 = 0.333$$

Đọc: một review `pos` ngẫu nhiên dài hơn một review `neg` ngẫu nhiên với xác suất 2/3, còn 1/3 là ngược lại, chênh nhau 1/3. Hiệu ứng "vừa", nghiêng về `pos`.

### Cách kết luận đúng (đề bài cần "nhận xét phê bình")

Đọc cả ba thứ: **p-value** (có khác không), **r** (khác bao nhiêu), **trung vị hai lớp** (khác theo đơn vị dễ hiểu). Ví dụ lập luận mẫu (số giả định, không phải kết quả thật): "p ≈ 1e-5 nên có khác biệt thống kê, nhưng r = 0.03 và trung vị chênh 4 từ trên ~170 từ, nên hiệu ứng rất nhỏ: độ dài gần như không giúp phân biệt `pos`/`neg`". Số thật xem trong `length_mwu` của notebook.

### Ưu điểm và nhược điểm

| | Mann-Whitney U + rank-biserial |
|---|---|
| Ưu | Không cần dữ liệu chuẩn; không bị vài review cực dài làm lệch (dựa trên thứ hạng); r có cách đọc trực quan (xác suất) |
| Nhược | Chỉ so thứ hạng, không cho biết chênh theo đơn vị gốc (cần kèm trung vị); chỉ nói về độ dài, không nói gì về nội dung |

### Câu hỏi vấn đáp có thể gặp

**1. Vì sao giữ nguyên split train/test gốc của IMDB thay vì chia lại 80/20 như bảng Adult?**
Train và test gốc lấy từ hai nhóm phim khác nhau. Chia lại ngẫu nhiên sẽ trộn review cùng một phim vào cả hai phía, làm test dễ hơn thực tế và điểm số bị thổi phồng.

**2. Vì sao phải bỏ 123 review có ở cả train lẫn test?**
Đó là rò rỉ dữ liệu: mô hình đã thấy đúng review đó lúc học, nên đánh giá trên test không còn phản ánh khả năng với dữ liệu chưa thấy. Ta bỏ chúng khỏi test.

**3. Vì sao dùng Mann-Whitney U mà không dùng t-test cho độ dài? Và p < 0.05 đã đủ kết luận chưa?**
Độ dài lệch phải mạnh (đã chứng minh bằng skewness và D'Agostino-Pearson), nên không hợp giả định của t-test. Chưa đủ: với n ≈ 12 500 mỗi lớp, p-value rất dễ nhỏ. Phải xem thêm rank-biserial r (độ lớn hiệu ứng) và trung vị để biết khác biệt có đáng kể trong thực tế không.

**4. Hệ số rank-biserial r = 0.2 nghĩa là gì?**
$r = 2P - 1$ nên $P = 0.6$: một review `pos` ngẫu nhiên dài hơn một review `neg` ngẫu nhiên với xác suất 60% (và ngắn hơn với xác suất 40%). Hiệu ứng nhỏ.

**5. Vì sao `br` xuất hiện trong top-50 từ? Điều đó cho ta biết gì?**
Vì quy tắc tách từ tối giản không bỏ HTML: thẻ `<br />` mất ký hiệu nhưng còn lại chữ `br`. Có khoảng 59% review chứa thẻ này, nên đây là bằng chứng cần loại bỏ HTML ở bước tiền xử lý.
