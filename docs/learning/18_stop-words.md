# 18. Stop words, MI giữa từ và nhãn, Naive Bayes

Đã có ở các file trước, không giải thích lại: token, type, từ vựng $V$ ([14](14_du-lieu-van-ban-va-do-dai.md)); định luật Zipf, đuôi dài, stop words (mới nêu ý), độ thưa ([15](15_tan-suat-tu.md)); tokenization, `don't` → `do` + `n't` ([17](17_tokenization.md)); Mutual Information, entropy ([10](10_lua-chon-dac-trung.md), mục 5); F1, F1-macro, cross-validation k-fold, `StratifiedKFold`, `Pipeline` ([08](08_chuan-hoa.md), [12](12_mat-can-bang.md), [13](13_pipeline-tong-ket.md)); rò rỉ dữ liệu, fit/transform ([01](01_chia-du-lieu.md)).

Số liệu trong file này là **số Opus chạy thử** (train 24 904 review, sau bỏ trùng). Số cuối cùng nằm trong `book/05_preprocessing_text.ipynb`, mục 3, có thể lệch chút.

Thứ tự đọc: stop words là gì → vì sao token giảm mà từ vựng không đổi → MI giữa từ và nhãn → phủ định và lệch tokenizer → Naive Bayes → so sánh cặp theo fold và câu hỏi "có luôn cải thiện không".

---

## 1. Stop words

### Vấn đề đặt ra
Trong review, những từ như `the`, `is`, `of`, `and` xuất hiện ở hầu như mọi câu. Chúng chiếm phần lớn số token nhưng thường được coi là **không nói gì về nội dung** (phim hay hay dở). Giữ chúng thì: chuỗi token dài gấp đôi (tốn bộ nhớ, tốn tính toán), và mô hình có thêm nhiều chiều "ồn".

### Nó làm gì
**Stop words** (từ dừng) là một **danh sách cố định** các từ chức năng phổ biến, bị bỏ đi khỏi chuỗi token. Trong đồ án dùng danh sách tiếng Anh của NLTK, `nltk.corpus.stopwords.words("english")`, khoảng 198 từ (`i`, `me`, `the`, `a`, `not`, `don't`, `very`...).

Điểm cần nhớ:
- Danh sách là **cố định, không học từ dữ liệu** (không phải "những từ phổ biến nhất trong train"). Nên bước này không `fit`, không rò rỉ.
- Cách làm: giữ token nào **không** nằm trong danh sách. Ví dụ `["this", "movie", "is", "not", "good"]` → `["movie", "good"]` nếu `not` cũng nằm trong danh sách.

### Ba biến thể trong đồ án
| Biến thể | Nội dung |
|---|---|
| `none` | không bỏ gì (mốc so sánh) |
| `nltk` | bỏ toàn bộ danh sách NLTK |
| `nltk_keep_negation` | danh sách NLTK **trừ** từ phủ định (`no`, `nor`, `not`, các từ `...n't` và mảnh `don`, `didn`, `isn`...; Opus đếm được 40 từ) |

So sánh **có kiểm soát**: cùng token đầu vào, cùng fold CV, cùng mô hình. Chỉ thay đổi duy nhất là danh sách bỏ.

### Câu hỏi vấn đáp
- **Stop words là gì? Danh sách lấy ở đâu?** Danh sách từ chức năng phổ biến, cố định, lấy từ NLTK, không học từ dữ liệu.
- **Vì sao bước này không gây rò rỉ dữ liệu?** Vì danh sách có sẵn, không tính gì từ train hay test.

---

## 2. Vì sao token giảm mạnh mà từ vựng gần như không đổi

### Vấn đề đặt ra
Bỏ 198 từ, người ta kỳ vọng mọi thứ "nhỏ đi". Nhưng số đo cho thấy hai thước đo phản ứng rất khác nhau.

### Số chạy thử
| | Từ vựng đầy đủ | Token mỗi review |
|---|---|---|
| Không bỏ | 73 461 | 237.2 |
| Bỏ NLTK | 73 312 | 124.5 |

- Từ vựng mất khoảng 150 loại (0.2%).
- Token mỗi review giảm gần một nửa (237.2 → 124.5).

### Giải thích bằng Zipf
Nhắc lại [file 15](15_tan-suat-tu.md): tần suất từ lệch cực mạnh. Một **nhóm rất nhỏ** từ phổ biến chiếm một **phần rất lớn** các lượt xuất hiện, trong khi **hàng chục nghìn** từ hiếm (đuôi dài, hapax) chiếm phần lớn số loại nhưng ít lượt.

Stop words nằm đúng ở đầu phân phối: ít loại (198), nhiều lượt (gần một nửa token). Bỏ chúng nên:
- **lượt** giảm mạnh (mất khoảng 48% token);
- **loại** gần như không đổi (73 461 → 73 312), vì 198 loại là con số nhỏ so với 73 000.

### Vì sao báo cáo thêm từ vựng df ≥ 5
Từ vựng đầy đủ bị đuôi dài thống trị. Với **df ≥ 5** (document frequency: từ xuất hiện trong **ít nhất 5 review**) từ vựng còn 26 958 (không bỏ) và 26 814 (bỏ NLTK). Đây là từ vựng "đủ phổ biến để mô hình học được gì đó". Ngưỡng này cũng chính là ngưỡng dùng khi tính MI (mục 3).

### Câu hỏi vấn đáp
- **Bỏ stop words giảm số token gần một nửa mà từ vựng gần như không đổi. Vì sao?** Stop words ít về số loại nhưng chiếm phần lớn lượt xuất hiện, đúng với định luật Zipf.
- **Df là gì?** Số review (tài liệu) có chứa từ đó, khác với tần suất (số lần xuất hiện, có thể lặp trong cùng review).

---

## 3. Mutual Information giữa một từ và nhãn

### Vấn đề đặt ra
Muốn biết **một từ mang bao nhiêu thông tin về nhãn** (`neg`/`pos`), để kiểm tra giả thuyết "stop words vô nghĩa". Công cụ: Mutual Information (MI) đã học ở [file 10](10_lua-chon-dac-trung.md). Ở đó $X$ là một cột; ở đây $X$ là **một từ**.

### Nó làm gì
Với từ $w$, định nghĩa biến nhị phân $X_w \in \{0, 1\}$: review **có chứa** $w$ ($X_w = 1$) hay không ($X_w = 0$). Gọi $Y$ là nhãn. Khi đó:

$$MI(X_w; Y) = \sum_{x \in \{0,1\}} \sum_{y \in \{neg, pos\}} p(x, y) \ln \frac{p(x, y)}{p(x)\,p(y)}$$

- $p(x, y)$: tỉ lệ review có $X_w = x$ **và** nhãn $y$ (lấy từ bảng 2 × 2 đếm review, chia cho tổng).
- $p(x)$, $p(y)$: tỉ lệ riêng.
- $\ln$ là log tự nhiên nên đơn vị là **nat** (file 10 dùng bit trong ví dụ tay; chỉ đổi đơn vị, thứ hạng không đổi).
- MI = 0 khi từ độc lập với nhãn ($p(x,y) = p(x)p(y)$ ở mọi ô). MI càng lớn: biết từ có mặt hay không càng giúp đoán nhãn.
- "Có mặt hay không", không đếm số lần: nên MI của một từ **không phụ thuộc** việc ta bỏ từ khác.

### Ví dụ tính tay
100 review, 50 `neg`, 50 `pos`. Từ `no` có mặt trong 20 review: 15 trong `neg`, 5 trong `pos`.

| | neg | pos | tổng |
|---|---|---|---|
| có `no` | 15 | 5 | 20 |
| không có | 35 | 45 | 80 |

Chia cho 100: $p(1) = 0.2$, $p(0) = 0.8$, $p(neg) = p(pos) = 0.5$.

| Ô | $p(x,y)$ | $p(x)p(y)$ | số hạng |
|---|---|---|---|
| có, neg | 0.15 | 0.10 | $0.15 \ln 1.5 \approx +0.0608$ |
| có, pos | 0.05 | 0.10 | $0.05 \ln 0.5 \approx -0.0347$ |
| không, neg | 0.35 | 0.40 | $0.35 \ln 0.875 \approx -0.0467$ |
| không, pos | 0.45 | 0.40 | $0.45 \ln 1.125 \approx +0.0530$ |

MI ≈ 0.0324 nat. Chặn trên là entropy của nhãn $H(Y) = \ln 2 \approx 0.693$ nat, nên từ `no` giảm khoảng 4.7% độ bất định về nhãn.

**Ví dụ độc lập.** Từ `the` có mặt trong 90% review của **cả hai** lớp thì mọi $p(x,y) = p(x)p(y)$, MI = 0: biết review có `the` hay không **không** giúp đoán nhãn.

### Đọc giá trị trên IMDB
MI từng từ rất nhỏ (cỡ $10^{-4}$ đến $10^{-2}$ nat), vì một từ đơn lẻ chỉ nói được rất ít về nhãn. Cái cần so là **thứ hạng và quy mô tương đối**, không phải giá trị tuyệt đối. Notebook có bảng top-15 từ MI cao nhất nói chung để đối chiếu. Trong nhóm stop words (số chạy thử), cao nhất là `no` (0.0114), rồi `do`, `just`, `why`, `very`.

### Vì sao chỉ tính cho từ có df ≥ 5, và vì sao trung bình toàn từ vựng bị kéo về gần 0
- **Từ rất hiếm có MI gần 0 một cách tầm thường.** Từ chỉ có mặt trong 1 review trên 25 000 thì dù review đó là `neg`, MI cũng chỉ cỡ $\ln 2 / N \approx 3 \times 10^{-5}$ (không đủ bằng chứng).
- **Ước lượng không ổn định ở đếm nhỏ.** Từ có mặt trong 1 hay 2 review dễ "tình cờ" rơi hết vào một lớp. Với df nhỏ, MI không phản ánh quan hệ thật. Ngưỡng **df ≥ 5** loại bỏ phần ồn nhất. (Đây là quy ước của đồ án; chọn 5 không có công thức đúng sai.)
- **Hậu quả cho phép trung bình.** Hàng chục nghìn từ hiếm có MI gần 0 kéo trung bình về gần 0 (số chạy thử: MI trung bình trên từ vựng df ≥ 5 chỉ 0.000135). Vì vậy đồ án báo cáo thêm:
  - trung bình trên **top-1000 từ phổ biến nhất** (0.00125 khi không bỏ);
  - **so sánh MI trung bình của nhóm stop words và nhóm còn lại**.

### Nhận xét quan trọng: "MI trung bình sau khi bỏ" không phải kết quả của một phép thử
Vì MI của từng từ không đổi khi bỏ từ khác, "MI trung bình sau khi bỏ stop words" thực chất chỉ là **trung bình trên một tập con** của cùng danh sách MI. Nó thay đổi chỉ vì **ta bỏ bớt từ khỏi phép lấy trung bình**, không vì thông tin của từ còn lại thay đổi. Số chạy thử:

| Biến thể | MI TB (df ≥ 5) | MI TB (top-1000) |
|---|---|---|
| Không bỏ | 0.000135 | 0.00125 |
| Bỏ NLTK | 0.000130 | 0.00117 |
| Giữ phủ định | 0.000131 | 0.00118 |

Gần như không đổi. Số có ý nghĩa hơn: MI trung bình của nhóm **stop words** là 0.00099, **cao hơn** nhóm còn lại (0.00013). Nghĩa là stop words trung bình **mang nhiều thông tin về nhãn hơn** một từ ngẫu nhiên. Lý do: nhóm "còn lại" có rất nhiều từ hiếm với MI gần 0; stop words thì đều phổ biến nên ước lượng ổn định và không tầm thường.

### So sánh với Chi-square và ANOVA ở file 10
Cùng là thước đo filter giữa một thuộc tính và nhãn. Ở đây MI hợp vì $X_w$ là biến nhị phân (có/không), tính trực tiếp từ bảng 2 × 2 bằng công thức đếm, không cần ước lượng k láng giềng như với cột số liên tục. Chi-square cũng dùng được trên cùng bảng 2 × 2, nhưng đồ án chọn MI theo đề bài.

### Cài đặt trong notebook
Tính vector hóa bằng numpy cho mọi từ cùng lúc (ma trận có/không từ `CountVectorizer(binary=True)` trên **train**), rồi **kiểm tra chéo** vài từ với `sklearn.metrics.mutual_info_score`: hai cách phải khớp (sai khác < $10^{-9}$). Việc kiểm tra chéo là cách phát hiện nếu công thức tự viết sai.

### Câu hỏi vấn đáp
- **MI giữa một từ và nhãn bằng 0 nghĩa là gì?** Từ độc lập với nhãn: biết review có từ đó hay không không giúp đoán nhãn.
- **Vì sao chỉ tính MI cho từ df ≥ 5?** Từ quá hiếm cho ước lượng MI không ổn định (dễ rơi tình cờ vào một lớp) và gần 0 tầm thường; còn kéo trung bình về 0.
- **"MI trung bình sau khi bỏ stop words" gần như không đổi. Có nghĩa là bỏ stop words không mất thông tin?** Không chắc. MI từng từ không đổi, nên đó chỉ là trung bình trên tập con. Điều đáng chú ý là MI trung bình của nhóm stop words lại **cao hơn** nhóm còn lại, tức bỏ chúng là bỏ đi một phần thông tin thật.

---

## 4. Stop words không vô nghĩa: phủ định và lệch tokenizer

### Vấn đề đặt ra
Với phân tích cảm xúc, một số "stop words" mang nghĩa quyết định. "good" và "not good" ngược nhau, nhưng nếu bỏ `not` thì cả hai chỉ còn `good`.

### Số chạy thử (từ stop words có MI cao nhất)
`no` (0.0114), `do`, `just`, `why`, `very`. Đây là những từ có MI cao hơn hẳn trung bình. `no` và `very` làm rõ cảm xúc ("no good", "very bad").

### Biến thể `nltk_keep_negation`
Danh sách NLTK **trừ** các từ phủ định. Mục đích: kiểm tra giả thuyết "phủ định giúp ích" khi bỏ các stop words khác.

### Lệch giữa tokenizer và danh sách stop words
Ở [file 17](17_tokenization.md), `word_tokenize` tách `don't` → `do` + `n't`. Nhưng danh sách NLTK chứa nguyên cụm **`don't`**, `isn't`, `wasn't`... (và cả các mảnh `don`, `didn`, `isn`...), **không** chứa mảnh `n't`. Hệ quả:

- `don't` **không bao giờ xuất hiện** như một token sau khi tokenize, nên mục đó trong danh sách vô dụng.
- `do` bị bỏ (có trong danh sách), nhưng `n't` thì **sống sót** (không có trong danh sách) và có MI rất cao (0.010).
- Vậy phủ định phần lớn vẫn còn lại trong biến thể `nltk` **một cách tình cờ**. Đây là lý do biến thể `nltk_keep_negation` chỉ hơn `nltk` chút ít (F1 0.8620 so với 0.8615, nằm trong độ lệch chuẩn).

**Bài học:** danh sách stop words phải **khớp với tokenizer**. Đổi tokenizer (ví dụ tách `don't` thành `don` + `'t`) thì kết quả của cùng một danh sách thay đổi.

### Câu hỏi vấn đáp
- **Vì sao phải kiểm tra `"n't" in nltk_stopwords`?** Để thấy danh sách và tokenizer không khớp: `n't` là mảnh do tokenizer sinh ra, danh sách không chứa nó.
- **Vì sao có biến thể giữ phủ định?** Phủ định mang thông tin cảm xúc (MI cao, "good" khác "not good"); bỏ chúng có thể hại.

---

## 5. Multinomial Naive Bayes

### Vấn đề đặt ra
Cần một mô hình phân loại **đơn giản, nhanh, hợp với dữ liệu đếm từ** để đo "bỏ stop words có làm kết quả tốt hơn không". Một review có hàng nghìn từ vựng khác nhau là hàng nghìn đặc trưng; mô hình phức tạp sẽ chậm và khó diễn giải.

### Nó làm gì
**Naive Bayes** là họ mô hình phân loại dựa trên **định lý Bayes**. Cho review $d$ gồm các từ, chọn lớp $y$ có xác suất lớn nhất:

$$P(y \mid d) \propto P(y) \prod_{w \in V} P(w \mid y)^{n_w}$$

- $P(y)$: **xác suất tiên nghiệm** của lớp (tỉ lệ review lớp $y$ trong train; ở đây khoảng 0.5 mỗi lớp).
- $P(w \mid y)$: xác suất "một lượt từ được rút ra từ các review lớp $y$ là từ $w$".
- $n_w$: số lần từ $w$ xuất hiện trong review $d$ (đó là chỗ "Multinomial": dùng **đếm**, không chỉ có/không).
- Dấu $\propto$ (tỉ lệ với): bỏ mẫu số chung, vì chỉ cần so sánh giữa các lớp.

**Ước lượng $P(w \mid y)$** (trong train), có làm trơn Laplace:

$$P(w \mid y) = \frac{\text{count}(w, y) + \alpha}{\sum_{w'} \text{count}(w', y) + \alpha |V|}$$

- $\text{count}(w, y)$: tổng số lần $w$ xuất hiện trong mọi review lớp $y$.
- $\alpha$ (`alpha` trong scikit-learn, mặc định 1): hằng số làm trơn; $|V|$: kích thước từ vựng.

**Giả định "naive" (ngây thơ).** Tích $\prod$ tồn tại vì mô hình **giả định các từ độc lập có điều kiện với nhau khi đã biết nhãn**: biết review là `neg`, việc có `terrible` không liên quan tới việc có `waste` hay không. Giả định này sai (từ đi cùng nhau), nhưng mô hình vẫn hay hoạt động tốt, vì ta chỉ cần **xếp hạng** hai lớp đúng, không cần xác suất chính xác.

Khi tính, lấy log để tránh số quá nhỏ: $\ln P(y\mid d) = \ln P(y) + \sum_w n_w \ln P(w \mid y)$. Mỗi từ góp một số hạng; số hạng dương lớn nếu từ hay gặp ở lớp $y$ hơn lớp kia.

### Vì sao cần làm trơn Laplace
Nếu từ $w$ chưa từng xuất hiện ở lớp $y$ trong train thì $P(w \mid y) = 0$, cả tích về 0 bất kể các từ khác nói gì. Cộng $\alpha$ vào mọi đếm đảm bảo xác suất luôn dương.

### Ví dụ tính tay
Từ vựng $\{good, bad, movie\}$, hai lớp có $P(pos) = P(neg) = 0.5$, $\alpha = 1$, $|V| = 3$. Đếm trong train:

| | good | bad | movie | tổng |
|---|---|---|---|---|
| pos | 3 | 0 | 2 | 5 |
| neg | 1 | 3 | 2 | 6 |

$P(w \mid pos)$: good $= (3+1)/(5+3) = 0.5$; bad $= 1/8 = 0.125$; movie $= 3/8 = 0.375$.
$P(w \mid neg)$: good $= 2/9 \approx 0.222$; bad $= 4/9 \approx 0.444$; movie $= 3/9 \approx 0.333$.

Review "bad movie":
- pos: $0.5 \times 0.125 \times 0.375 \approx 0.0234$
- neg: $0.5 \times 0.444 \times 0.333 \approx 0.0741$

Dự đoán `neg`. Nếu **không** làm trơn thì $P(bad \mid pos) = 0$, nhưng trường hợp ngược (từ chưa gặp ở lớp nào) thì cả hai lớp đều về 0 và không quyết định được.

Chú ý `movie`: tỉ lệ $0.375 / 0.333 = 1.125$, gần 1, gần như không phân biệt hai lớp, trong khi `bad` có tỉ lệ $0.444/0.125 = 3.6$. Từ phổ biến ở cả hai lớp **đóng góp gần như bằng nhau** vào hai phía của so sánh.

### Vì sao hợp với đếm từ, và vì sao stop words có thể làm nhiễu
- **Nhanh:** huấn luyện chỉ là đếm, không có vòng lặp tối ưu.
- **Hợp với đếm từ:** dùng thẳng $n_w$, không cần chuẩn hóa thêm.
- **Stop words và tích:** stop words xuất hiện ở cả hai lớp với tần suất gần bằng nhau, nên $P(w \mid pos) \approx P(w \mid neg)$ và mỗi số hạng $\ln$ tỉ số gần 0. Nhưng:
  - chúng chiếm khoảng một nửa số lượt token, mỗi lượt cộng một chút lệch ngẫu nhiên (do đếm hữu hạn trong train) vào tổng;
  - do giả định độc lập, các số hạng này được **cộng dồn** như thể độc lập, còn thực tế chúng tương quan với văn phong, độ dài review;
  - hai điều đó có thể làm tổng log "ồn" và lấn át từ thật sự mang cảm xúc.
  
  Đây là **giải thích hợp lý**, không phải điều notebook đã chứng minh riêng; chứng cứ thật là F1 tăng khi bỏ stop words (mục 6).

### Ưu điểm và nhược điểm
- **Ưu:** rất nhanh, ít tham số, chạy tốt ngay cả khi có nhiều đặc trưng hơn số mẫu, dễ diễn giải (xem $P(w \mid y)$).
- **Nhược:** giả định độc lập sai thực tế; xác suất đầu ra thường quá tự tin; không hiểu thứ tự từ ("not good" bị coi như hai từ rời nếu chỉ dùng đếm từ).

### Câu hỏi vấn đáp
- **Naive Bayes "naive" ở đâu?** Giả định các từ độc lập với nhau khi đã biết nhãn, nên xác suất của review bằng tích xác suất từng từ.
- **Laplace smoothing để làm gì?** Tránh xác suất bằng 0 khi một từ chưa từng xuất hiện trong một lớp ở train, vì một số 0 sẽ làm cả tích về 0.
- **Vì sao dùng Multinomial?** Dữ liệu là đếm số lần xuất hiện từ trong review; Multinomial NB mô hình đúng loại dữ liệu đó.

---

## 6. So sánh cặp theo fold và kết luận "có luôn cải thiện không"

### Thiết kế đo
- `Pipeline(CountVectorizer(...), MultinomialNB())`. `CountVectorizer` nằm **trong** pipeline nên từ vựng học lại trong mỗi fold huấn luyện, không rò rỉ (xem [file 13](13_pipeline-tong-ket.md)).
- `StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)` **dùng chung** cho cả 3 biến thể.
- Thước đo chính: F1-macro; báo cáo thêm accuracy.
- Điểm test chỉ đo **một lần** (fit trên toàn train) để tham khảo.

### So sánh cặp
Vì cả ba biến thể chạy trên **cùng các fold**, ta có thể trừ điểm **từng fold** một: $\Delta_k = F1_k(\text{biến thể}) - F1_k(\text{none})$. So cặp loại bỏ độ khó khác nhau giữa các fold (fold dễ thì mọi biến thể đều cao). Báo cáo trung bình và **min** của $\Delta$: nếu min dương, biến thể thắng ở **mọi** fold.

### Số chạy thử
| Biến thể | F1-macro CV (mean ± std) | F1-macro test |
|---|---|---|
| Không bỏ | 0.8456 ± 0.0032 | 0.8114 |
| Bỏ NLTK | 0.8615 ± 0.0028 | 0.8265 |
| Giữ phủ định | 0.8620 ± 0.0033 | 0.8273 |

- Cải thiện khi bỏ stop words: **+0.016** F1, lớn gấp khoảng 5 lần độ lệch chuẩn giữa các fold, nên khó là ngẫu nhiên.
- `nltk` và `nltk_keep_negation` chênh 0.0005, **nhỏ hơn độ lệch chuẩn** (0.003), không kết luận được biến thể nào tốt hơn.
- F1 trên test thấp hơn CV khoảng 0.035 ở **mọi** biến thể. Test gồm phim khác ([file 14](14_du-lieu-van-ban-va-do-dai.md)), nên đó là lệch phân phối, không do stop words.

### Bỏ stop words có luôn cải thiện không? Không "luôn luôn"
1. **Với Naive Bayes trên IMDB, có**, và mức cải thiện lớn hơn nhiều so với biến động giữa các fold.
2. **Nhưng stop words vẫn mang thông tin:** MI trung bình của nhóm stop words cao hơn nhóm còn lại (mục 3). Bỏ chúng được lợi (bớt nhiễu) nhưng cũng mất một phần tín hiệu thật.
3. **Phủ định và lệch tokenizer:** phủ định có MI cao, nhưng nhờ `n't` sống sót, biến thể `nltk` không mất nhiều phủ định (mục 4).
4. **Kết luận chỉ đúng cho (mô hình, tác vụ, danh sách) này.** Có thể hại khi:
   - mô hình dùng **n-gram hoặc thứ tự từ** ("not good", "no doubt"): bỏ `not` phá cụm;
   - tác vụ phụ thuộc **văn phong** (nhận diện tác giả dựa vào cách dùng `the`, `of`);
   - **câu rất ngắn**, bỏ stop words có thể gần như xóa hết nội dung.
5. Mô hình mạnh hơn (ví dụ có trọng số TF-IDF, hoặc mô hình tự học trọng số) có thể tự giảm tác động của stop words, nên lợi ích bỏ chúng thường nhỏ hơn.

### Lựa chọn cho bước sau
Dùng `nltk_keep_negation` nếu số thật không ngược lại: nó không kém `nltk` (F1 bằng hoặc hơn chút ít) và có lý do ngôn ngữ rõ ràng (giữ tín hiệu phủ định). Lý do chọn phải nói được cả hai vế: **số liệu** (không thua) và **lý lẽ** (phủ định mang nghĩa).

### Câu hỏi vấn đáp
- **Bỏ stop words có luôn cải thiện kết quả không?** Không. Với Naive Bayes trên IMDB thì có (+0.016 F1, lớn hơn nhiều so với độ lệch giữa các fold), nhưng stop words vẫn mang thông tin (MI), và kết luận phụ thuộc mô hình, tác vụ, danh sách và tokenizer. Với n-gram hay nhận diện văn phong, bỏ có thể hại.
- **Vì sao so sánh theo từng fold thay vì chỉ so trung bình?** Cùng fold nên so cặp được, loại bỏ độ khó khác nhau giữa các fold; min của hiệu số cho biết biến thể có thắng ở mọi fold không.
- **Vì sao CountVectorizer đặt trong Pipeline?** Để từ vựng chỉ học từ phần huấn luyện của mỗi fold, nếu không thì fold kiểm tra đã "lộ" từ vựng, đó là rò rỉ dữ liệu.
- **Vì sao F1 test thấp hơn CV?** Test gồm những phim khác train (chia theo phim), nên phân phối từ lệch đi; hiện tượng xảy ra ở cả ba biến thể nên không do stop words.
