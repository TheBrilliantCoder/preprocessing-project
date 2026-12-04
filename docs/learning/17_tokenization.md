# 17. Tokenization và OOV

Đã có ở các file trước, không giải thích lại: token, type, từ vựng $V$, $N$ ([14](14_du-lieu-van-ban-va-do-dai.md)); `Counter`, định luật Zipf, hapax, đuôi dài, OOV (mới nêu ý) ([15](15_tan-suat-tu.md)); chuẩn hóa văn bản, regex, hàm thuần ([16](16_chuan-hoa-van-ban.md)). Mô hình, fit/transform, rò rỉ dữ liệu: [01](01_chia-du-lieu.md).

Số liệu trong file này là **số Opus chạy thử** (train 24 904, test 24 678 review, sau bỏ trùng). Số cuối cùng nằm trong `book/05_preprocessing_text.ipynb`, mục 2.

---

## 1. Tokenization là gì

### Vấn đề đặt ra
Máy tính không đếm, không so sánh, không đưa vào mô hình được một chuỗi chữ dài. Mọi bước sau (đếm tần suất, TF-IDF, Word2Vec) cần văn bản đã được **cắt thành các mảnh nhỏ có danh tính cố định**. Cắt kiểu nào quyết định từ vựng lớn hay nhỏ, và mô hình gặp chữ lạ thì xử lý ra sao.

### Nó làm gì
**Tokenization** (tách token) là cắt một chuỗi văn bản thành danh sách **token**. Token có thể là từ, câu, ký tự, hoặc mảnh từ (subword). Tập các token khác nhau tìm được trong dữ liệu huấn luyện là **từ vựng** $V$ (xem file 14 về token và type).

Ở file 14 ta đã tách từ bằng regex tối giản. Bước này so sánh **bốn cách cắt** có hệ thống.

---

## 2. OOV: từ ngoài từ vựng

### Vấn đề đặt ra
Từ vựng xây từ dữ liệu cũ. Review mới có thể chứa token chưa từng thấy. Đó là **OOV** (out-of-vocabulary, ngoài từ vựng). Mô hình không có chỗ cho token đó: hoặc bỏ đi (mất thông tin), hoặc gộp hết vào một ký hiệu chung `[UNK]` (unknown, mọi từ lạ thành "giống nhau").

### Vì sao từ vựng chỉ học trên train
Từ vựng là thứ **học từ dữ liệu**, giống scaler hay imputer ở file 01: nếu xây trên cả test thì test không còn token lạ nào và OOV bằng 0 một cách giả tạo (rò rỉ dữ liệu). Quy tắc: **xây $V$ chỉ từ train, test chỉ để đo**. Đây là mô phỏng "mô hình gặp review mới".

### Hai cách đo OOV
Gọi $V$ là từ vựng xây từ train.

$$\text{OOV}_{token} = \frac{\#\{\text{lượt token trong test} \notin V\}}{\#\{\text{lượt token trong test}\}} \qquad \text{OOV}_{type} = \frac{\#\{\text{token khác nhau trong test} \notin V\}}{\#\{\text{token khác nhau trong test}\}}$$

- $\text{OOV}_{token}$ đếm **theo lượt xuất hiện** (một từ lạ xuất hiện 5 lần tính 5).
- $\text{OOV}_{type}$ đếm **theo loại** (một từ lạ tính 1 lần dù xuất hiện bao nhiêu).

**Ví dụ tính tay.** Train: `[["a","b"], ["b","c"]]`, nên $V = \{a, b, c\}$. Test: `[["a","d","d"]]`.

- Lượt token trong test: `a, d, d` → 3 lượt, trong đó `d, d` ngoài $V$ → $\text{OOV}_{token} = 2/3$.
- Token khác nhau trong test: `{a, d}` → 2 loại, `d` ngoài $V$ → $\text{OOV}_{type} = 1/2$.

Hai số khác nhau vì `d` lặp lại.

### Vì sao hai số chênh nhau rất xa trên IMDB
Với word-level (số chạy thử): $\text{OOV}_{token} = 0.89\%$ nhưng $\text{OOV}_{type} = 36.3\%$.

Giải thích bằng đuôi dài Zipf và hapax (file 15): phần lớn **loại** từ rất hiếm (nhiều từ chỉ xuất hiện một lần), còn phần lớn **lượt** từ do một nhóm nhỏ từ phổ biến chiếm (`the`, `movie`...). Trong test, từ lạ phần lớn là từ hiếm, mỗi từ chỉ vài lần: nhiều loại nhưng ít lượt. Nên:

- $\text{OOV}_{token}$ nhỏ: mô hình **hiếm khi** gặp từ lạ khi đọc một review.
- $\text{OOV}_{type}$ lớn: nhưng **tập** các từ lạ trong test thì rất đa dạng.

Số chính để đánh giá mô hình là $\text{OOV}_{token}$ (đo ảnh hưởng lên văn bản thực tế). $\text{OOV}_{type}$ báo cáo kèm để thấy đuôi dài.

---

## 3. Bốn chiến lược

### 3.1 Word-level (NLTK `word_tokenize`)
**Làm gì.** Tách theo từ và dấu câu theo bộ quy tắc **Treebank** (kiểu gán nhãn của kho Penn Treebank). Quy tắc nổi tiếng: tách **dạng rút gọn** thành hai token, ví dụ `don't` → `do` + `n't`, `it's` → `it` + `'s`. Lý do: `n't` mang nghĩa phủ định giống `not`, và `do` giống `do` trong câu khẳng định, nên tách ra thì mô hình thấy được điểm chung.

**Ưu.** Token mang nghĩa trọn vẹn; chuỗi ngắn (số chạy thử: trung bình 231.7 token/review); phù hợp BoW, TF-IDF, Word2Vec.
**Nhược.** Từ vựng lớn (73 461); từ lạ ở test không có chỗ ($\text{OOV}_{token}$ 0.89%, $\text{OOV}_{type}$ 36.3%). `run`, `running`, `runs` là ba token khác nhau, chưa biết có liên quan.

### 3.2 Sentence-level (NLTK `sent_tokenize`)
**Làm gì.** Cắt văn bản thành **câu**, mỗi câu là một token. NLTK dùng **Punkt**: mô hình không giám sát, học từ dữ liệu xem dấu chấm nào là hết câu (ví dụ `Mr.` thì không), dựa vào dấu câu và chữ hoa đầu câu.

**Hệ quả quan trọng: cần dấu câu.** Bước chuẩn hóa ở file 16 đã xóa `.!?` nên `text_norm` không còn ranh giới câu: `sent_tokenize` sẽ trả về đúng 1 "câu" mỗi review (số chạy thử). Vì vậy sentence-level dùng `text_light`: chuẩn hóa nhẹ (chữ thường, bỏ HTML, URL, mention/hashtag) nhưng **giữ dấu câu**. Đây là điểm khác cần nhớ khi trình bày: cột đầu vào không giống ba chiến lược còn lại.

**Vì sao OOV gần 100%.** Hầu như mỗi câu viết ra là duy nhất, nên tập câu của train gần như không chứa câu nào của test: số chạy thử, từ vựng 298 610 "câu", $\text{OOV}_{token}$ 97.2%, $\text{OOV}_{type}$ 99.1%. Độ dài trung bình 12.0 câu/review.

**Dùng làm gì.** Câu **không** dùng làm đơn vị từ vựng. Nó là đơn vị để **cắt văn bản** (tóm tắt, mô hình xử lý theo câu, đếm số câu mỗi review).

### 3.3 Character-level
**Làm gì.** Mỗi ký tự là một token, **kể cả dấu cách** (dấu cách cho biết ranh giới từ). Sau chuẩn hóa chỉ còn a–z, dấu `'` và dấu cách: từ vựng 28 ký tự.

**Ưu.** Từ vựng tí hon; **không bao giờ OOV** (số chạy thử 0%), vì mọi từ ghép được từ ký tự đã thấy.
**Nhược.** Chuỗi **rất dài** (trung bình 1 234.7 ký tự/review, gấp hơn 5 lần word-level). Một ký tự riêng lẻ gần như không mang nghĩa; mô hình phải tự học ghép ký tự thành từ, tốn tính toán.

### 3.4 Subword BPE
**Vấn đề.** Word-level OOV; character-level quá dài. Cần cái ở giữa: từ phổ biến là một token, từ hiếm vỡ thành mảnh quen thuộc.

**BPE** (Byte Pair Encoding, mã hóa cặp byte) làm điều đó bằng cách **học các mảnh từ dữ liệu**:

1. Bắt đầu: mỗi từ là chuỗi ký tự riêng lẻ; từ vựng ban đầu là các ký tự.
2. Đếm mọi **cặp token đứng kề nhau** (trong các từ, theo số lần xuất hiện của từ).
3. Gộp cặp **phổ biến nhất** thành một token mới, thêm vào từ vựng. Thay cặp đó trong mọi từ.
4. Lặp bước 2–3 đến khi từ vựng đạt `vocab_size` (siêu tham số đặt trước).

Khi cắt văn bản mới: tách thành ký tự rồi áp lại các phép gộp **theo đúng thứ tự đã học**.

**Ví dụ tính tay.** Tập huấn luyện nhỏ (từ: số lần): `low`: 5, `lower`: 2, `newest`: 6, `widest`: 3.

Khởi đầu, mỗi từ là chuỗi ký tự: `l o w`, `l o w e r`, `n e w e s t`, `w i d e s t`. Từ vựng ban đầu có 10 ký tự: `l o w e r n s t i d`.

| Lượt | Cặp phổ biến nhất | Số lần | Token mới | Các từ sau khi gộp |
|---|---|---|---|---|
| 1 | `e`+`s` (6 từ newest + 3 từ widest) | 9 | `es` | `n e w es t`, `w i d es t` |
| 2 | `es`+`t` | 9 | `est` | `n e w est`, `w i d est` |
| 3 | `l`+`o` (5 + 2) | 7 | `lo` | `lo w`, `lo w e r` |
| 4 | `lo`+`w` | 7 | `low` | `low`, `low e r` |

(Lượt 1: `es` và `st` cùng 9 lần; khi hòa, ví dụ này chọn cặp đầu tiên gặp. Lượt 3 hòa tương tự với `ow`. Thư viện có quy tắc hòa riêng, không ảnh hưởng ý chính.)

Từ vựng cuối: 10 ký tự + `es`, `est`, `lo`, `low` = 14 token.

**Từ chưa từng thấy: `lowest`.** Tách ký tự `l o w e s t`, áp lần lượt các phép gộp: `es` → `l o w es t`; `est` → `l o w est`; `lo` → `lo w est`; `low` → `low est`. Kết quả: **`low` + `est`**, hai token trong từ vựng. Word-level sẽ coi `lowest` là OOV; BPE thì không.

**Vì sao BPE không có OOV.** Ký tự đơn luôn nằm trong từ vựng, nên mọi từ **ít nhất** cắt được thành ký tự. `[UNK]` chỉ xuất hiện khi gặp **ký tự chưa từng có** trong dữ liệu huấn luyện (ví dụ ký tự lạ ở test). Sau chuẩn hóa chỉ còn a–z và `'`, nên trên IMDB $\text{OOV} = 0$ (số chạy thử).

**`vocab_size` là siêu tham số đánh đổi.** Gộp càng nhiều thì từ vựng càng lớn, nhiều từ nguyên vẹn hơn, chuỗi ngắn hơn. Số chạy thử, độ dài trung bình trên test:

| `vocab_size` | 1 000 | 5 000 | 10 000 | 30 000 |
|---|---|---|---|---|
| Độ dài TB (token/review) | 369.8 | 279.5 | 259.8 | 243.3 |

`vocab_size` càng lớn, BPE càng tiến gần word-level (231.7). Từ 5 000 → 10 000 → 30 000, mức giảm nhỏ dần: lợi ích giảm, từ vựng thì cứ phình. Notebook chọn 10 000 làm cấu hình chính vì nằm giữa (chỉ để minh họa; bước này không có mô hình chấm điểm).

**Ưu.** Không OOV; từ vựng cỡ tùy chỉnh; từ hiếm vỡ thành mảnh có nghĩa (`lowest` → `low` + `est`).
**Nhược.** Mảnh không phải lúc nào cũng có nghĩa; cần huấn luyện (chỉ trên train); chuỗi dài hơn word-level.

Lưu ý cấu hình: notebook dùng pre-tokenizer `Whitespace` của thư viện `tokenizers`, tách theo `\w+|[^\w\s]+` (xem regex ở file 16), nên `don't` thành `don` + `'` + `t`, khác với kiểu Treebank của word-level.

---

## 4. So sánh bốn chiến lược

Số chạy thử (test, từ vựng xây từ train):

| Chiến lược | Từ vựng | OOV theo token | OOV theo type | Độ dài TB | Dùng khi nào |
|---|---|---|---|---|---|
| Word-level (NLTK) | 73 461 | 0.89% | 36.3% | 231.7 | BoW, TF-IDF, Word2Vec; cần token có nghĩa trọn vẹn |
| Sentence-level (Punkt) | 298 610 | 97.2% | 99.1% | 12.0 | Cắt văn bản thành câu (tóm tắt, mô hình theo câu); **không** làm từ vựng |
| Character-level | 28 | 0% | 0% | 1 234.7 | Từ vựng cực nhỏ; văn bản nhiều lỗi chính tả; chấp nhận chuỗi rất dài |
| BPE (10 000) | 10 000 | 0% | 0% | 259.8 | Cần từ vựng nhỏ mà không OOV (mô hình hiện đại) |

Cách đọc: không có chiến lược "tốt nhất", chỉ có **đánh đổi giữa kích thước từ vựng, OOV và độ dài chuỗi**. Từ vựng nhỏ và không OOV thì chuỗi dài; chuỗi ngắn thì từ vựng lớn hoặc OOV.

### So sánh có kiểm soát: cùng ngân sách 10 000 token
Bảng trên chưa công bằng: word-level dùng 73k từ, BPE chỉ 10k. Notebook thêm dòng **word-level giới hạn top-10 000 từ phổ biến nhất của train** (từ ngoài top-10 000 coi là OOV) để so với BPE 10 000 **cùng kích thước từ vựng**. Kỳ vọng: word-level giới hạn có $\text{OOV}_{token}$ **dương** (số cụ thể xem notebook), còn BPE vẫn 0. Đây là lợi thế thực sự của subword: cùng ngân sách, không mất từ nào.

---

## 5. Câu hỏi vấn đáp có thể gặp

**Q1. OOV theo token và theo type khác nhau thế nào? Vì sao ở word-level 0.89% so với 36.3%?**
Theo token đếm lượt xuất hiện, theo type đếm từ khác nhau. Từ lạ trong test phần lớn là từ hiếm (đuôi dài Zipf, hapax), mỗi từ chỉ vài lần: nhiều loại nhưng ít lượt. Nên OOV theo type lớn, theo token nhỏ.

**Q2. Vì sao xây từ vựng chỉ trên train?**
Từ vựng học từ dữ liệu, giống scaler. Xây trên test là rò rỉ: test hết token lạ, OOV thấp giả tạo, không mô phỏng đúng việc mô hình gặp review mới.

**Q3. Vì sao sentence-level OOV gần 100% và lại phải dùng `text_light`?**
Gần như mỗi câu là duy nhất, nên câu của test gần như không có trong từ vựng câu của train. Dùng `text_light` vì `text_norm` đã xóa dấu câu, `sent_tokenize` không tìm được ranh giới câu.

**Q4. BPE hoạt động thế nào và vì sao không có OOV?**
Bắt đầu từ ký tự, lặp lại việc gộp cặp token kề nhau phổ biến nhất đến khi đủ `vocab_size`. Khi cắt từ mới, tách ký tự rồi áp các phép gộp đã học. Ký tự luôn nằm trong từ vựng nên mọi từ cắt được; `[UNK]` chỉ khi gặp ký tự chưa từng thấy.

**Q5. Vì sao các bước sau dùng word-level trên `text_norm`?**
BoW, TF-IDF, Word2Vec làm việc ở mức từ, và $\text{OOV}_{token}$ chỉ khoảng 1%, chấp nhận được. Character-level và BPE cho chuỗi dài hơn mà ở đây không có lợi ích tương ứng.
