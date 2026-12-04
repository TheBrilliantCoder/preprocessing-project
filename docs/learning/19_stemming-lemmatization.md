# 19. Stemming, Lemmatization, collision rate, Logistic Regression

Đã có ở các file trước, không giải thích lại: token, type, từ vựng $V$ ([14](14_du-lieu-van-ban-va-do-dai.md)); đuôi dài, hapax, độ thưa ([15](15_tan-suat-tu.md)); tokenization ([17](17_tokenization.md)); stop words và thứ tự bỏ stop words, so sánh cặp theo fold, hiệu số $\Delta$ theo fold ([18](18_stop-words.md)); cross-validation k-fold, `StratifiedKFold`, `Pipeline`, F1, F1-macro, accuracy ([08](08_chuan-hoa.md), [12](12_mat-can-bang.md), [13](13_pipeline-tong-ket.md)); rò rỉ dữ liệu, fit/transform ([01](01_chia-du-lieu.md)); hệ số của mô hình ([03](03_tuong-quan.md)); điều chuẩn ([08](08_chuan-hoa.md)).

Số liệu trong file này là **số Opus chạy thử** (từ vựng train 73 328 từ sau khi bỏ stop words theo `nltk_keep_negation`). Số cuối cùng nằm trong `book/05_preprocessing_text.ipynb`, mục 4, có thể lệch chút.

Thứ tự đọc: vì sao cần đưa từ về gốc → Stemming (Porter, Snowball) → Lemmatization (WordNet, từ loại) → collision rate → Logistic Regression → vì sao gộp từ có thể làm kém đi → bảng so sánh 5 biến thể.

---

## 1. Vì sao cần đưa từ về dạng gốc

### Vấn đề đặt ra
Với đặc trưng "từ có xuất hiện hay không", mỗi từ là **một cột riêng**. `movie` và `movies` nghĩa gần như y hệt, nhưng máy coi là hai cột độc lập:

- tín hiệu bị **chia nhỏ**: "review nhắc `movie`" và "review nhắc `movies`" mỗi cái chỉ có một phần số mẫu;
- từ vựng **phình ra** và **thưa** (xem đuôi dài ở [file 15](15_tan-suat-tu.md)): `love`, `loved`, `loves`, `loving` là 4 cột, mỗi cột ít lượt hơn.

### Hướng giải quyết
Gộp các dạng của cùng một từ về **một dạng gốc** (root). Có hai họ:

| | Stemming (cắt gốc) | Lemmatization (về từ điển) |
|---|---|---|
| Cách làm | Cắt hậu tố theo **luật** | **Tra từ điển** (WordNet) |
| Kết quả | Gốc có thể **không phải từ thật** (`movi`, `gener`) | Gốc là **từ thật** (`movie`, `be`) |
| Cần biết từ loại? | Không | **Có** |

Cả hai đều là **luật hoặc từ điển cố định**, không học từ dữ liệu, nên không `fit` và không rò rỉ (như stop words ở [file 18](18_stop-words.md)).

---

## 2. Stemming: Porter và Snowball

### Nó làm gì
**Stemmer** cắt hậu tố bằng một chuỗi luật, không quan tâm nghĩa. Ví dụ:

| Từ | Gốc (Porter) |
|---|---|
| `movies` | `movi` |
| `movie` | `movi` |
| `running` | `run` |
| `generalization` | `gener` |

Gốc `movi` không phải từ thật. Điều đó **không sao** với mô hình: chỉ cần hai từ cùng dạng thì ra cùng một cột.

**Porter Stemmer** gồm nhiều **bước luật** chạy lần lượt. Mỗi bước có các luật dạng "nếu từ kết thúc bằng X và phần còn lại đủ dài thì thay X bằng Y". Ví dụ: bước đầu bỏ `-s`/`-es`/`-ed`/`-ing`, các bước sau rút gọn hậu tố dài như `-ization`, `-ational`. Việc "đủ dài" tính theo số cụm nguyên âm–phụ âm của phần còn lại, để tránh cắt từ ngắn quá.

**Snowball Stemmer** (còn gọi **Porter2**) là bản cải tiến của Porter: sửa một số luật hay sai, và có khung chung cho **nhiều ngôn ngữ**. Trong đồ án dùng bản `"english"`. Hai stemmer cho kết quả rất gần nhau (xem số bên dưới).

### Ưu điểm và nhược điểm
- **Nhanh**, không cần từ điển, không cần biết từ loại.
- **Gộp mạnh**: từ vựng co đáng kể (Opus chạy thử: giảm khoảng 32%).
- **Gốc không đọc được**: khó kiểm tra bằng mắt.
- **Gộp sai nghĩa (over-stemming)**, ví dụ bên dưới.
- **Chưa gộp đủ (under-stemming)**: `was` và `be` là cùng một động từ nhưng không có luật cắt nào đưa `was` thành `be`; stemmer thường chỉ bỏ `s` và ra `wa`.

### Ví dụ over-stemming (lấy từ chạy thử)
- `general`, `generalization`, `generous` → cùng `gener`
- `organ`, `organization`, `organism` → cùng `organ`
- `university`, `universe` → cùng `univers`

Hai từ ở mỗi nhóm không cùng nghĩa, nhưng mô hình chỉ còn thấy **một cột**.

### Câu hỏi vấn đáp
- **Stemming khác lemmatization ở đâu?** Stemming cắt hậu tố theo luật, gốc có thể không phải từ thật. Lemmatization tra từ điển, gốc là từ thật và cần từ loại.
- **Snowball khác Porter ra sao?** Snowball (Porter2) là bản Porter đã sửa luật, có khung dùng cho nhiều ngôn ngữ; kết quả trên tiếng Anh gần Porter (collision rate 49.5% so với 48.4%).
- **Gốc `movi` không phải từ thật, có sao không?** Không sao, mô hình chỉ cần các dạng cùng từ ra cùng một dạng.

---

## 3. Lemmatization với WordNet, và vai trò của từ loại

### Nó làm gì
**Lemma** là dạng từ điển của từ (`movies` → `movie`, `was` → `be`, `better` → `good`). **WordNet** là một từ điển tiếng Anh lớn (có sẵn trong NLTK). `WordNetLemmatizer` tra từ trong WordNet: nếu tìm ra thì trả lemma, nếu không thì giữ nguyên.

### Vì sao phải biết từ loại (POS)
Cùng một chữ có thể là lemma khác nhau tùy từ loại. **Từ loại** (part of speech, POS) là danh từ, động từ, tính từ, trạng từ...

| Từ | Coi là danh từ | Coi là động từ | Coi là tính từ |
|---|---|---|---|
| `was` | `wa` | `be` | |
| `running` | `running` | `run` | |
| `better` | `better` | `better` | `good` |
| `movies` | `movie` | `movies` | |

Hàm `lemmatize(w)` của NLTK **mặc định coi mọi từ là danh từ**. Với `was` (động từ) nó thử cắt `s` như số nhiều danh từ và ra `wa`, sai. Đây là lỗi hay gặp khi người mới dùng.

### Gán nhãn từ loại (POS tagging)
**POS tagger** (`nltk.pos_tag`) đọc cả câu và gán nhãn cho từng token, theo bộ nhãn **Penn Treebank** (`NN` danh từ, `VBD` động từ quá khứ, `JJ` tính từ, `RB` trạng từ...). WordNet dùng bộ nhãn khác, nên cần **đổi nhãn**:

| Nhãn Penn Treebank | Nhãn WordNet |
|---|---|
| bắt đầu bằng `J` | tính từ (`a`) |
| bắt đầu bằng `V` | động từ (`v`) |
| bắt đầu bằng `R` | trạng từ (`r`) |
| còn lại | danh từ (`n`) |

Lý do **gán nhãn trước khi bỏ stop words**: tagger cần **ngữ cảnh câu**. Trong "this movie was not good", nhãn của `was` suy ra từ các từ xung quanh. Nếu đã bỏ `this`, `was`, `not`, câu còn `movie good` và tagger dễ gán sai. Nên quy trình là: gán nhãn trên toàn câu → lemmatize → **rồi mới** bỏ stop words, theo từ **gốc ban đầu** (để tập token bị bỏ vẫn giống hệt các biến thể khác, nên so sánh vẫn có kiểm soát).

### Hai biến thể trong đồ án
- `wordnet_noun`: gọi `lemmatize(w)` mặc định, mọi từ là danh từ (cách "ngây thơ").
- `wordnet_pos`: gán nhãn rồi lemmatize đúng từ loại (cách dùng đúng).

`wordnet_noun` chỉ phụ thuộc từ, nên tính một lần trên từ vựng rồi tra bảng. `wordnet_pos` phụ thuộc **ngữ cảnh** (cùng chữ `running` có thể ra `run` hoặc `running` tùy câu), nên phải chạy trên từng token và chậm hơn (Opus đo khoảng 2.4 giây cho 1 000 review, khoảng 1 phút cho toàn train).

### Ưu điểm và nhược điểm
- Gốc là **từ thật**, đọc kiểm tra được.
- **Gộp thận trọng**, ít gộp sai nghĩa. Chạy thử: giảm từ vựng khoảng 10%, ít hơn nhiều so với stemming.
- **Chậm hơn** (nhất là khi gán nhãn), cần tải tài nguyên WordNet và tagger.
- **Gán nhãn có thể sai**, nhất là với văn bản review viết tắt, sai chính tả.
- Không gộp được những cặp không liên hệ qua từ điển.

### So sánh với stemming
| | Stemming | WordNet (đúng từ loại) |
|---|---|---|
| Gốc | có thể không là từ thật | từ thật |
| Tốc độ | rất nhanh | chậm (cần tagger) |
| Mức gộp | mạnh, hay gộp sai nghĩa | nhẹ, thận trọng |
| `was` | `wa` (under-stemming) | `be` |
| `university`/`universe` | cùng `univers` | giữ riêng |

### Câu hỏi vấn đáp
- **Vì sao `was` thành `wa` khi dùng WordNet mặc định?** Vì mặc định coi mọi từ là danh từ, và với danh từ thì `-s` là số nhiều nên bị cắt. Muốn ra `be` phải báo đó là động từ.
- **Vì sao gán nhãn từ loại trước khi bỏ stop words?** Tagger cần ngữ cảnh cả câu; bỏ stop words trước làm câu mất từ và tagger gán sai.
- **Lemmatization có học từ dữ liệu không?** Không, là từ điển cố định (và tagger đã huấn luyện sẵn), nên không rò rỉ.

---

## 4. Collision rate và tỉ lệ giảm từ vựng

### Vấn đề đặt ra
Làm sao **đo** một phương pháp gộp mạnh hay nhẹ? Đề bài yêu cầu số đo là **collision rate**: tỉ lệ các từ khác nhau bị map về cùng một dạng gốc.

### Công thức
Gọi $V$ là từ vựng train, $f$ là ánh xạ từ → gốc:

$$\text{collision rate} = \frac{|\{w \in V : \exists\, w' \in V,\ w' \neq w,\ f(w') = f(w)\}|}{|V|}$$

Đọc: đếm các từ $w$ mà **có ít nhất một từ khác** $w'$ cùng ra một gốc, rồi chia cho kích thước từ vựng. Ký hiệu $\exists$ là "tồn tại".

Hai số hay bị lẫn:

$$\text{tỉ lệ giảm từ vựng} = 1 - \frac{|f(V)|}{|V|}$$

với $|f(V)|$ là **số gốc khác nhau**. Collision rate đếm **bao nhiêu từ bị gộp**. Giảm từ vựng đo **từ vựng co lại bao nhiêu**.

### Ví dụ tính tay
Từ vựng $V = \{\text{movie, movies, film, general, generous}\}$, $|V| = 5$. Porter cho:

| Từ | Gốc |
|---|---|
| movie | movi |
| movies | movi |
| film | film |
| general | gener |
| generous | gener |

- Từ có "bạn cùng gốc": `movie`, `movies`, `general`, `generous` (4 từ). `film` đứng một mình.
- Collision rate $= 4/5 = 0.8$.
- Số gốc khác nhau: `movi`, `film`, `gener` $= 3$. Giảm từ vựng $= 1 - 3/5 = 0.4$.

Vì sao hai số khác nhau: nhóm gộp 100 từ về 1 gốc và nhóm gộp 2 từ về 1 gốc đều làm "mọi từ trong nhóm" tính vào collision rate, nhưng nhóm 100 từ làm từ vựng co nhiều hơn hẳn.

### Gộp đúng và gộp sai
Collision rate **không phân biệt gộp đúng hay sai**:
- gộp đúng: `movie`/`movies` (cùng nghĩa, nên là điều ta muốn);
- gộp sai nghĩa (over-stemming): `university`/`universe`.

Nên collision rate cao **không** có nghĩa tốt hơn. Nó chỉ cho biết phương pháp gộp mạnh bao nhiêu.

### Số chạy thử
| Phương pháp | Collision rate | Giảm từ vựng |
|---|---|---|
| Porter | 48.4% | 32.0% |
| Snowball | 49.5% | 32.9% |
| WordNet (mặc định) | 20.5% | 10.3% |

Gần một nửa từ vựng bị gộp bởi stemmer, so với một phần năm với WordNet.

Với `wordnet_pos`, một từ có thể ra gốc khác nhau tùy câu, nên $f(w)$ không xác định duy nhất. Đồ án quy ước lấy gốc **phổ biến nhất** của $w$ trong train, và đếm riêng số từ có hơn một gốc.

### Câu hỏi vấn đáp
- **Collision rate là gì?** Tỉ lệ các từ khác nhau trong từ vựng có chung dạng gốc với ít nhất một từ khác.
- **Collision rate khác tỉ lệ giảm từ vựng ra sao?** Collision rate đếm số từ bị gộp (có bạn cùng gốc); giảm từ vựng đo từ vựng co lại bao nhiêu (số gốc so với số từ).
- **Collision rate cao có tốt không?** Không nhất thiết. Nó không phân biệt gộp đúng (`movie`/`movies`) với gộp sai nghĩa (`general`/`generous`).

---

## 5. Logistic Regression (đủ để hiểu đồ án)

### Vấn đề đặt ra
Cần một mô hình phân loại (review tích cực hay tiêu cực) để **đo** xem bước tiền xử lý có giúp hay không. Logistic Regression đơn giản, nhanh, hợp với đặc trưng thưa kích thước lớn như bag-of-words.

### Nó làm gì
Với mỗi review, đặc trưng là vector $x$ trong đó $x_j = 1$ nếu từ $j$ có trong review, $0$ nếu không (đặc trưng nhị phân, `CountVectorizer(binary=True)`). Mô hình gán **một hệ số $w_j$ cho mỗi từ**, cộng lại:

$$z = b + \sum_j w_j\, x_j \qquad\qquad P(\text{tích cực}) = \sigma(z) = \frac{1}{1 + e^{-z}}$$

- $w_j$: hệ số của từ $j$. Dương thì từ đó kéo về "tích cực", âm thì kéo về "tiêu cực". Độ lớn là mức mạnh.
- $b$: hệ số chặn, điểm xuất phát khi chưa có từ nào.
- $\sigma$ (**sigmoid**): hàm ép số thực $z$ bất kỳ về khoảng $(0, 1)$ để đọc như xác suất. $z = 0$ cho $0.5$; $z$ lớn dương cho gần $1$; $z$ lớn âm cho gần $0$.
- Dự đoán "tích cực" nếu $P > 0.5$.

Huấn luyện là chọn $w_j, b$ sao cho dự đoán trên train khớp nhãn nhất (thủ tục tối ưu, không cần nhớ chi tiết). `max_iter=1000` là số vòng tối ưu tối đa.

### Ví dụ tính tay
Review chứa `good` ($w = +1.2$) và `boring` ($w = -0.5$), $b = -0.3$:

$$z = -0.3 + 1.2 - 0.5 = 0.4, \qquad P = \frac{1}{1 + e^{-0.4}} \approx 0.60$$

Kết quả 0.60 > 0.5, dự đoán tích cực.

### Vì sao hợp với văn bản
- Mỗi từ có hệ số riêng, **đọc được**: xem hệ số lớn nhất để biết từ nào mô hình tin nhất.
- Tính toán rẻ khi ma trận **thưa** (phần lớn $x_j = 0$).
- Có sẵn điều chuẩn (regularization, xem [file 08](08_chuan-hoa.md)) giữ hệ số không quá lớn.

### Câu hỏi vấn đáp
- **Sigmoid để làm gì?** Biến tổng có trọng số $z$ (số thực bất kỳ) thành một số trong $(0,1)$ để đọc như xác suất.
- **Hệ số của từ `bad` âm nghĩa là gì?** Có từ đó trong review thì mô hình nghiêng về lớp tiêu cực.
- **Vì sao dùng đặc trưng nhị phân thay vì TF-IDF?** Để tách tác động của bước gộp từ; TF-IDF là bước vector hóa sau, không trộn vào đây.

---

## 6. Vì sao gộp từ có thể làm mô hình kém đi

### Số chạy thử (F1-macro, 5-fold)
| Phương pháp | Collision rate | F1-macro |
|---|---|---|
| Không làm gì | 0 | 0.8818 ± 0.0024 |
| Porter | 48.4% | 0.8733 ± 0.0028 |
| Snowball | 49.5% | 0.8726 ± 0.0028 |
| WordNet mặc định | 20.5% | 0.8798 ± 0.0037 |

Stemming làm F1 giảm khoảng 0.009, lớn khoảng 3 lần độ lệch chuẩn giữa các fold, nên khó coi là nhiễu. Cách kiểm tra là **hiệu số theo từng fold** so với `none` (xem [file 18](18_stop-words.md)): nếu mọi fold đều âm thì kém đi thật. WordNet gần như không đổi: chênh 0.002, nhỏ hơn độ lệch chuẩn.

### Vì sao gộp lại có thể tệ hơn
1. **Gộp sai nghĩa làm mất phân biệt.** `general` và `generous` cùng thành `gener`: mô hình chỉ còn một cột lẫn hai ý khác nhau.
2. **Mất sắc thái giữa các dạng.** `bore`, `boring`, `bored` có thể mang cảm xúc khác nhau trong review. Gộp lại, hệ số phải là trung bình của cả nhóm.
3. **Dữ liệu đủ lớn nên mô hình tự học được.** Với hơn 24 000 review, `loved` và `loves` đều đủ lượt để có hệ số riêng; mô hình tuyến tính không cần ta gộp hộ. Gộp có ích khi dữ liệu **nhỏ**, tức nhiều dạng từ quá hiếm để học riêng.

Kết luận: collision rate cao **không đồng nghĩa** với kết quả tốt hơn. Gộp mạnh trả giá bằng thông tin; gộp nhẹ và đúng (WordNet đúng từ loại) ít mất mát hơn nhưng cũng ít lợi hơn.

Stemming vẫn hay dùng trong **truy hồi thông tin** (search): cần khớp `running` với `run` để không bỏ sót tài liệu, mất sắc thái là chấp nhận được. Mục tiêu khác với phân loại cảm xúc.

### Câu hỏi vấn đáp
- **Vì sao stemming làm Logistic Regression kém đi?** Gộp cả từ khác nghĩa (`general`/`generous`) và mất sắc thái giữa các dạng; trong khi dữ liệu đủ lớn để mô hình tự học từng dạng.
- **Khi nào stemming có ích?** Khi dữ liệu nhỏ (từ quá thưa), mô hình đơn giản, hoặc bài toán truy hồi cần khớp mọi dạng của một từ.
- **Làm sao biết chênh 0.009 là thật?** So với độ lệch chuẩn giữa các fold (khoảng 0.003) và xem hiệu số theo từng fold so với `none`.

---

## 7. Bảng so sánh 5 biến thể

Cùng token đầu vào (đã bỏ stop words theo `nltk_keep_negation`), cùng fold, cùng mô hình.

| Biến thể | Cách làm | Tốc độ | Gốc là từ thật? | Collision rate (chạy thử) | F1-macro (chạy thử) | Khi nào dùng |
|---|---|---|---|---|---|---|
| `none` | không gộp | tức thì | có | 0 | 0.8818 | mốc so sánh; dữ liệu đủ lớn, mô hình tuyến tính |
| `porter` | luật cắt hậu tố | rất nhanh | không | 48.4% | 0.8733 | truy hồi thông tin, dữ liệu nhỏ |
| `snowball` | Porter2 | rất nhanh | không | 49.5% | 0.8726 | như Porter, muốn luật được sửa và đa ngôn ngữ |
| `wordnet_noun` | tra WordNet, coi mọi từ là danh từ | nhanh (tra bảng) | có, nhưng `was` → `wa` | 20.5% | 0.8798 | không khuyến khích; chỉ là mốc "ngây thơ" |
| `wordnet_pos` | gán nhãn từ loại rồi tra WordNet | chậm (~1 phút cho train) | có, `was` → `be` | tính trong notebook | tính trong notebook | khi cần gốc đúng nghĩa, có tài nguyên |

Chốt: khi chênh lệch so với `none` nằm trong vùng nhiễu (cỡ độ lệch chuẩn fold) thì chọn cách **đơn giản hơn** (không làm gì). Việc chọn biến thể cho bước vector hóa dựa vào số thật trong notebook.

---

## Ghi chú cho người dùng

Plan nhất quán với dữ liệu, không có điểm đáng ngờ về kỹ thuật. Hai chỗ cần chú ý khi vấn đáp: (1) số `wordnet_pos` chưa có trong bảng căn cứ của plan, nên cột đó cần lấy từ notebook sau khi Sonnet 1 chạy xong; (2) vì stemming làm kém đi, đừng nói "stemming luôn cải thiện" mà nói "tùy dữ liệu, mô hình và mục tiêu".
