# 20. Vector hóa văn bản: BoW, TF-IDF n-gram, Word2Vec, cosine

Đã học trước: tokenization, OOV ([17](17_tokenization.md)); Zipf, hapax, độ thưa ([15](15_tan-suat-tu.md)); stop words ([18](18_stop-words.md)); Logistic Regression ([19](19_stemming-lemmatization.md)); PCA, t-SNE, silhouette ([11](11_giam-chieu.md)). File này không giải thích lại các thuật ngữ đó.

Các con số gọi là "số chạy thử" lấy từ lần chạy thử của Opus khi lên plan (bước 16), chưa phải kết quả cuối của notebook. Số cuối xem trong `book/06_vectorization_text.ipynb`.

---

## 1. Vì sao phải biến văn bản thành vector

**Vấn đề.** Mô hình học máy (Logistic Regression, k-NN, t-SNE...) chỉ tính toán trên **số**. Một review là chuỗi ký tự, không cộng trừ hay đo khoảng cách được. Cần một quy tắc biến mỗi review thành một **vector** số, và quy tắc đó phải giữ lại phần thông tin ta quan tâm (ở đây: review khen hay chê).

**Không gian đặc trưng (feature space).** Mỗi chiều của vector là một đặc trưng. Mỗi review là một điểm trong không gian đó. Hai review "giống nhau" nếu hai điểm gần nhau.

**Ma trận tài liệu–từ (document-term matrix).** Xếp các vector review thành hàng của một ma trận $X$:

- mỗi **hàng** là một review (document);
- mỗi **cột** là một đặc trưng (với BoW/TF-IDF: một từ hoặc n-gram);
- ô $X_{d,t}$ là "độ quan trọng" của đặc trưng $t$ trong review $d$.

Ba cách vector hóa trong bước này khác nhau ở **cách điền ô** và **cách chọn cột**:

| | Cột là gì | Ô là gì |
|---|---|---|
| BoW | mỗi từ trong từ vựng | số lần từ xuất hiện |
| TF-IDF | mỗi từ / n-gram | số lần, nhân trọng số hiếm, chuẩn hóa độ dài |
| Word2Vec | 100 chiều "ẩn" | trung bình vector các từ của review |

---

## 2. Bag of Words (BoW) và độ thưa

### Vấn đề
Cần cách biến review thành vector đơn giản nhất.

### Nó làm gì
1. Từ vựng $V$ = tập mọi từ trong **train** (fit chỉ trên train, để không rò rỉ; từ chỉ có ở test là OOV, bị bỏ qua, xem [17](17_tokenization.md)).
2. Đánh số các từ: cột $j$ ứng với từ thứ $j$.
3. Review $d$ → vector độ dài $|V|$, ô $j$ = số lần từ $j$ xuất hiện trong $d$.

"Túi từ" (bag of words) vì **thứ tự từ bị bỏ**: "not good, really bad" và "bad, really not good" cho cùng một vector.

Ví dụ tính tay, 3 review đã tách từ:

- d1: `phim hay lam`
- d2: `phim do lam`
- d3: `phim hay`

Từ vựng theo thứ tự chữ cái: `do, hay, lam, phim`.

| | do | hay | lam | phim |
|---|---|---|---|---|
| d1 | 0 | 1 | 1 | 1 |
| d2 | 1 | 0 | 1 | 1 |
| d3 | 0 | 1 | 0 | 1 |

### Độ thưa (sparsity)

$$\text{sparsity} = 1 - \frac{\text{số ô khác 0}}{\text{số review} \times \text{số chiều}}$$

Ví dụ trên: 8 ô khác 0 trên $3 \times 4 = 12$ ô, sparsity $= 1 - 8/12 \approx 33\%$. Ma trận nhỏ nên chưa thưa. Với IMDB thì khác hẳn.

**Số chạy thử trên IMDB (train, unigram):** 73 328 chiều, sparsity 99.862%. Suy ra mỗi review chỉ có khoảng $(1 - 0.99862) \times 73\,328 \approx 101$ từ khác nhau khác 0, còn hơn 73 000 ô còn lại là 0. Lý do: mỗi review ngắn (vài trăm từ), mà từ vựng lớn do đuôi dài Zipf ([15](15_tan-suat-tu.md)).

**Vì sao lưu dạng sparse.** Nếu lưu đủ ô: 25 000 review × 73 328 chiều × 8 byte ≈ 14.7 GB. Lưu dạng thưa (`scipy.sparse`) chỉ lưu vị trí và giá trị của ô khác 0, khoảng 2.5 triệu số, vài chục MB.

### Ưu / nhược điểm

- Ưu: đơn giản, nhanh, mỗi chiều **đọc được** (chiều `boring` là từ "boring"). Hệ số của Logistic Regression trên BoW giải thích được ([19](19_stemming-lemmatization.md)).
- Nhược: mất thứ tự từ; từ phổ biến có số đếm lớn nên lấn át từ hiếm mang nhiều thông tin; review dài có số đếm lớn hơn review ngắn dù cùng ý.

---

## 3. TF-IDF và n-gram

### Vấn đề
Trong BoW, từ như `movie`, `film` xuất hiện ở hầu hết review, đếm bao nhiêu cũng không giúp phân biệt review này với review khác. Từ hiếm hơn (`tedious`) mới mang tín hiệu. Cần **giảm trọng số từ quá phổ biến**.

### Nó làm gì

Ba đại lượng, với từ $t$ và review $d$ trong tập $N$ review:

- $tf(t, d)$ = số lần $t$ xuất hiện trong $d$ (term frequency).
- $df(t)$ = số review chứa $t$ (document frequency, đã gặp ở [18](18_stop-words.md)).
- $idf(t)$ = độ "hiếm" của $t$ (inverse document frequency). Công thức mặc định của scikit-learn (`smooth_idf=True`):

$$idf(t) = \ln\frac{1 + N}{1 + df(t)} + 1$$

Từ xuất hiện ở mọi review ($df = N$) có $idf = \ln 1 + 1 = 1$ (thấp nhất). Từ càng hiếm thì $idf$ càng lớn. Số $1$ cộng thêm để từ phổ biến không bị về 0 hẳn. Số $1 + $ ở tử và mẫu là làm trơn, tránh chia cho 0.

$$\text{tfidf}(t, d) = tf(t, d) \cdot idf(t)$$

Sau đó **chuẩn hóa L2** từng review (hàng): chia vector cho độ dài Euclid $\sqrt{\sum_t \text{tfidf}(t,d)^2}$, để mọi review có độ dài 1. Nhờ vậy review dài không có vector "to hơn" review ngắn.

**Ví dụ tính tay**, dùng lại 3 review ở mục 2, $N = 3$.

Bước 1, $df$ và $idf$:

| từ | $df$ | $idf = \ln\frac{4}{1+df} + 1$ |
|---|---|---|
| phim | 3 | $\ln(4/4) + 1 = 1$ |
| hay | 2 | $\ln(4/3) + 1 = 1.2877$ |
| lam | 2 | $1.2877$ |
| do | 1 | $\ln(4/2) + 1 = 1.6931$ |

Bước 2, d1 (mỗi từ $tf = 1$): trước chuẩn hóa `phim` = 1, `hay` = 1.2877, `lam` = 1.2877. Độ dài $= \sqrt{1 + 1.6582 + 1.6582} = \sqrt{4.3164} = 2.0776$. Sau chuẩn hóa: `phim` 0.4813, `hay` 0.6198, `lam` 0.6198.

Tương tự d3 (`phim`, `hay`): độ dài $\sqrt{1 + 1.6582} = 1.6309$; sau chuẩn hóa `phim` 0.6132, `hay` 0.7896.

Nhận xét: trong d1, `hay` và `lam` có trọng số cao hơn `phim` vì hiếm hơn. Trong BoW cả ba đều bằng 1.

### N-gram

**N-gram** là chuỗi $n$ token liên tiếp. Bigram của `["a", "b", "c"]` là `a b`, `b c`. Trong bước này "$n \in \{1, 2, 3\}$" được hiểu là `ngram_range = (1, n)`: lấy **mọi** n-gram độ dài từ 1 đến $n$. Ví dụ `n = 2` trên `["a", "b", "c"]` cho 5 đặc trưng: `a`, `b`, `c`, `a b`, `b c`.

**Vì sao dùng.** Bigram giữ lại một phần thứ tự cục bộ. Unigram thấy `good` và `not` riêng rẽ nên "not good" trông giống "good". Bigram `not good` (trong tokenizer Treebank là `n't good`) là một đặc trưng riêng, mang nghĩa ngược lại.

**Cái giá: số chiều bùng nổ.** Số chạy thử trên train:

| Biểu diễn | Số chiều | Sparsity | Số chiều nếu `min_df = 2` |
|---|---|---|---|
| BoW / TF-IDF $n=1$ | 73 328 | 99.862% | |
| TF-IDF $n \le 2$ | 1 824 884 | 99.988% | 353 075 |
| TF-IDF $n \le 3$ | 4 712 119 | 99.993% | 449 090 |

Đọc bảng: số chiều tăng gấp 25 lần khi thêm bigram và gấp 64 lần khi thêm trigram, trong khi số từ trong mỗi review không đổi, nên độ thưa tăng. Chỉ cần đặt `min_df = 2` (chỉ giữ n-gram xuất hiện ở ít nhất 2 review) thì số chiều bigram giảm từ 1.8 triệu xuống 353 nghìn: **phần lớn n-gram chỉ xuất hiện đúng một review** (hapax ở mức cụm từ, cùng cơ chế với [15](15_tan-suat-tu.md)). Những n-gram đó không giúp tổng quát hóa sang review mới.

### Ưu / nhược điểm

- Ưu: giảm ảnh hưởng từ phổ biến; chuẩn hóa độ dài; n-gram bắt được cụm ngắn như phủ định. Vẫn đọc được từng chiều.
- Nhược: số chiều rất lớn khi $n \ge 2$; vẫn không hiểu nghĩa ("great" và "excellent" là hai chiều không liên quan); từ lạ với tập train bị bỏ.

### So với BoW

| | BoW | TF-IDF |
|---|---|---|
| Giá trị ô | số lần | số lần × độ hiếm, chuẩn hóa L2 |
| Từ phổ biến (`movie`) | trọng số cao | bị hạ trọng số |
| Review dài/ngắn | vector độ dài khác nhau | cùng độ dài 1 |
| Số chiều | như nhau (cùng từ vựng) | như nhau |

---

## 4. Word2Vec (skip-gram, negative sampling)

### Vấn đề
BoW/TF-IDF coi `excellent` và `great` là hai chiều hoàn toàn khác nhau, dù nghĩa gần. Vector dài hàng chục nghìn chiều, chủ yếu là 0. Cần biểu diễn **ngắn, đặc, và các từ gần nghĩa nằm gần nhau**.

### Giả thuyết phân bố (distributional hypothesis)
"Những từ xuất hiện trong ngữ cảnh giống nhau thì có nghĩa gần nhau." `boring` và `dull` thường đứng cạnh những từ như `plot`, `very`, `story`, nên ta cho chúng vector gần nhau.

### Skip-gram
Với mỗi từ trung tâm $c$ trong văn bản, lấy các từ ngữ cảnh $o$ trong cửa sổ `window = 5` (5 từ trước, 5 từ sau). Mỗi cặp $(c, o)$ là một mẫu huấn luyện. Ví dụ câu `the plot was boring` với cửa sổ 1: từ trung tâm `plot` cho cặp (`plot`, `the`), (`plot`, `was`).

Mỗi từ có **hai** vector 100 chiều: $\mathbf{v}_w$ khi là từ trung tâm, $\mathbf{u}_w$ khi là từ ngữ cảnh. Mô hình cho điểm "cặp này có thật không" bằng tích vô hướng $\mathbf{u}_o^\top \mathbf{v}_c$ (lớn nếu hai vector cùng hướng). Sau huấn luyện, vector dùng làm biểu diễn từ là ma trận embedding (xem bước cài đặt).

### Negative sampling
Cách "chính tắc" là dự đoán từ ngữ cảnh trong toàn bộ 28 605 từ (softmax), quá tốn. Negative sampling đổi bài toán thành phân loại nhị phân: với mỗi cặp **thật** $(c, o)$, bốc thêm $K = 5$ từ **ngẫu nhiên** $n_1, \dots, n_5$ làm cặp **giả**. Hàm mất mát:

$$L = -\log\sigma(\mathbf{u}_o^\top \mathbf{v}_c) - \sum_{k=1}^{5} \log\sigma(-\mathbf{u}_{n_k}^\top \mathbf{v}_c)$$

- $\sigma(z) = \frac{1}{1 + e^{-z}}$ là hàm sigmoid (đã gặp ở [19](19_stemming-lemmatization.md)), cho số trong $(0, 1)$, đọc như "xác suất cặp là thật".
- Số hạng đầu nhỏ khi $\mathbf{u}_o^\top \mathbf{v}_c$ lớn: kéo cặp thật lại gần nhau.
- Các số hạng sau nhỏ khi $\mathbf{u}_{n_k}^\top \mathbf{v}_c$ rất âm: đẩy cặp giả ra xa.

Ví dụ số, chỉ dùng **một** mẫu âm cho gọn: giả sử $\mathbf{u}_o^\top \mathbf{v}_c = 2$ và $\mathbf{u}_n^\top \mathbf{v}_c = 1$. Thì $\sigma(2) = 0.881$ nên $-\log 0.881 = 0.127$; $\sigma(-1) = 0.269$ nên $-\log 0.269 = 1.313$; tổng $L = 1.44$. Mẫu âm đang bị chấm quá "giống thật" (điểm 1 > 0) nên loss lớn. Huấn luyện đẩy $\mathbf{u}_n^\top \mathbf{v}_c$ xuống âm để $L$ giảm.

**Mẫu âm bốc theo phân phối $f(w)^{0.75}$**, với $f(w)$ là tần suất của từ. Mũ 0.75 làm giảm bớt xác suất của từ phổ biến và tăng một chút cho từ hiếm, so với bốc theo đúng tần suất.

### Subsampling từ phổ biến
Cặp chứa từ quá phổ biến (`the`, `movie`) rất nhiều nhưng ít thông tin. Mỗi lần gặp từ $w$, bỏ nó với xác suất (công thức gốc của Word2Vec):

$$P(\text{bỏ}) = 1 - \sqrt{\frac{t}{f(w)}}$$

với $t$ là ngưỡng (plan dùng $t = 10^{-4}$), $f(w)$ là tần suất của từ. Ví dụ từ có $f = 0.01$: $\sqrt{10^{-4}/0.01} = 0.1$, bỏ 90% lần gặp. Từ có $f \le t$ thì không bị bỏ. Hệ quả: bớt rất nhiều cặp huấn luyện, nên chạy nhanh hơn. (Công thức thực tế trong code có thể là biến thể nhỏ của công thức gốc; số liệu cụ thể xem notebook.)

### Từ vector từ → vector review
Word2Vec cho vector **từ**, nhưng ta cần vector **review**. Cách dùng ở đây: lấy **trung bình** vector các từ của review có trong từ vựng. Review không có từ nào trong từ vựng (tần suất ≥ 5) thì là vector 0; notebook đếm số review này.

Cái giá của trung bình:

- **Mất thứ tự**, giống BoW.
- **Co về tâm.** Trung bình của nhiều vector từ phần lớn cùng hướng chung (từ chung chung kéo tất cả về cùng một vùng) nên vector review nào cũng giống nhau khá nhiều. Hệ quả: cosine giữa **mọi** cặp review đều cao, nên chỉ có **hiệu số cùng lớp − khác lớp** mới có ý nghĩa (mục 6).
- Từ trong review dài và ngắn đều đóng góp trọng số như nhau.

### Vì sao `good` gần `bad`?
Số chạy thử: láng giềng gần nhất của `good` có `decent, great, pretty, really` và cả **`bad`**; của `bad` có `horrible, awful, terrible` và cả **`good`**.

Lý do: Word2Vec chỉ nhìn **ngữ cảnh**, và `good`, `bad` xuất hiện trong ngữ cảnh gần như y hệt: "a *good* movie", "a *bad* movie", "was really *good*", "was really *bad*". Mô hình không có thông tin về trái nghĩa. Đây là giới hạn đã biết khi dùng Word2Vec cho phân tích cảm xúc.

Láng giềng của `boring` (`dull, predictable, tedious`) và `funny` (`hilarious, jokes, laugh`) thì hợp lý, vì những từ đó thường đi với nhóm từ đặc trưng cho cùng một sắc thái.

### Vì sao PyTorch, không `gensim`
`gensim` là thư viện Word2Vec phổ biến nhất nhưng **không có** trong danh sách thư viện đề bài cho phép. Danh sách có PyTorch (nhóm Deep Learning), nên Word2Vec được cài bằng PyTorch (`book/word2vec_torch.py`). Lợi ích phụ cho vấn đáp: người làm hiểu từng bước (bốc cặp, mẫu âm, hàm mất mát) thay vì gọi hàm có sẵn.

### Ưu / nhược điểm

- Ưu: vector ngắn (100 chiều), đặc, từ gần nghĩa gần nhau (`boring`/`dull`), không cần nhãn để huấn luyện (huấn luyện không giám sát).
- Nhược: huấn luyện tốn thời gian (bản chạy thử khoảng 145 s mỗi epoch); mỗi chiều **không đọc được**; `good`/`bad` gần nhau; trung bình làm mất thứ tự và co về tâm; từ ngoài từ vựng (OOV) không có vector; từ hiếm (tần suất < 5) bị bỏ.

---

## 5. Biểu diễn thưa và biểu diễn đặc

| | BoW / TF-IDF | Word2Vec (trung bình) |
|---|---|---|
| Số chiều | 73 328 → 4.7 triệu (n-gram) | 100 |
| Sparsity | 99.86% → 99.99% | khoảng 0 (vector đặc) |
| Một chiều là gì | một từ / n-gram cụ thể, đọc được | một hướng ẩn, không đọc được |
| Từ gần nghĩa | hai chiều không liên quan | hai vector gần nhau |
| Học từ đâu | chỉ đếm | huấn luyện một mạng nhỏ trên train |
| Lưu trữ | `scipy.sparse` | mảng thường |

Điểm cần nhớ: số chiều và sparsity nói về **hình dạng** của biểu diễn, không nói biểu diễn nào "tốt hơn". Biểu diễn tốt hơn hay không phải xem ở các số đo ở mục 6 và 7 và ở hiệu quả phân loại.

---

## 6. Cosine similarity

### Vấn đề
Cần đo "hai review giống nhau đến đâu" trong không gian đặc trưng. Khoảng cách Euclid phụ thuộc **độ dài** vector: review dài (nhiều từ, tf lớn) luôn xa mọi review khác. Ta chỉ quan tâm hai review **cùng hướng** (cùng bàn về những từ như nhau) hay không.

### Công thức

$$\cos(\mathbf{x}, \mathbf{y}) = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|\,\|\mathbf{y}\|} = \frac{\sum_j x_j y_j}{\sqrt{\sum_j x_j^2}\sqrt{\sum_j y_j^2}}$$

- Tử số: tích vô hướng, lớn nếu hai vector cùng có giá trị lớn ở những chiều giống nhau.
- Mẫu số: tích hai độ dài, để bỏ ảnh hưởng độ dài.
- Giá trị trong $[-1, 1]$ nói chung; với BoW/TF-IDF (không có số âm) trong $[0, 1]$. $1$ nghĩa là cùng hướng, $0$ nghĩa là không chia sẻ từ nào.

Ví dụ tính tay 1: $\mathbf{x} = (1, 1, 0)$, $\mathbf{y} = (1, 0, 1)$. Tử số $= 1$; mẫu số $= \sqrt2 \cdot \sqrt2 = 2$; $\cos = 0.5$.

Ví dụ tính tay 2, với các vector TF-IDF đã chuẩn hóa ở mục 3 (độ dài đã bằng 1 nên cosine chính là tích vô hướng). Thứ tự chiều `do, hay, lam, phim`:

- d1 $= (0, 0.6198, 0.6198, 0.4813)$, d3 $= (0, 0.7896, 0, 0.6132)$: $\cos = 0.6198 \cdot 0.7896 + 0.4813 \cdot 0.6132 = 0.4894 + 0.2951 = 0.785$.
- d1 và d2 $= (0.7203, 0, 0.5479, 0.4254)$: $\cos = 0.6198 \cdot 0.5479 + 0.4813 \cdot 0.4254 = 0.3396 + 0.2047 = 0.544$.

d1 gần d3 hơn d2 vì d1 và d3 cùng có `hay`, còn `do` (hiếm, trọng số cao) chỉ có ở d2.

Sau chuẩn hóa L2, TF-IDF có cosine bằng tích vô hướng, và khoảng cách Euclid được suy ra từ cosine, nên chuẩn hóa L2 là lý do TF-IDF hợp với cosine.

### Cùng lớp và khác lớp; đọc gap
Trên mẫu 2 000 review test (1 000 mỗi lớp), tính ma trận cosine mọi cặp, rồi:

- `within_class`: cosine trung bình trên các cặp **cùng nhãn** (bỏ đường chéo, vì cosine của một review với chính nó luôn bằng 1);
- `between_class`: cosine trung bình trên các cặp **khác nhãn**;
- `gap = within − between`.

Biểu diễn tách lớp tốt thì `gap` dương và lớn. Nhưng:

- **Không so giá trị tuyệt đối giữa các biểu diễn.** Với TF-IDF thưa, cosine trung bình rất thấp (hai review ngẫu nhiên chia sẻ ít từ). Với Word2Vec trung bình, cosine mọi cặp đều cao (co về tâm). Hai thang đo khác nhau.
- Nên đọc `gap` (và nếu muốn so, so gap trên cùng thang, ví dụ gap chia `within`).
- Gap dự kiến **nhỏ** ở mọi biểu diễn, vì review cùng thể loại phim (kinh dị, hoạt hình...) giống nhau hơn review cùng cảm xúc. Xem mục 7.

---

## 7. Silhouette thấp mà vẫn phân loại tốt; t-SNE cho dữ liệu thưa

Silhouette score, $a(i)$, $b(i)$ và công thức $s(i) = \frac{b(i) - a(i)}{\max(a(i), b(i))}$ đã giải thích ở [11](11_giam-chieu.md). Ở đây dùng nhãn thật (positive/negative) làm cụm, `metric="cosine"`, tính trên biểu diễn **đầy đủ** của mẫu 2 000 review.

### Vì sao silhouette gần 0
Silhouette đo "các điểm cùng nhãn có tụ thành một đám tách bạch khỏi đám kia không". Trong IMDB, hướng biến thiên lớn nhất của review là **chủ đề / thể loại / tên diễn viên**, không phải cảm xúc. Review khen và review chê cùng bàn về một bộ phim kinh dị thì gần nhau hơn review khen kinh dị và review khen hài. Nên hai lớp **trộn lẫn** thành một đám lớn, $a(i) \approx b(i)$, silhouette gần 0.

### Vì sao mô hình vẫn phân loại được
Silhouette và t-SNE nhìn **hình dạng cụm toàn cục** (khoảng cách mọi hướng). Còn Logistic Regression ([19](19_stemming-lemmatization.md)) chỉ cần **một hướng** trong không gian: tổ hợp tuyến tính các từ như `boring`, `excellent`. Dọc theo hướng đó hai lớp có thể tách khá rõ, dù trong không gian đầy đủ chúng trộn lẫn. Bằng chứng: mô hình tuyến tính ở bước 14–15 đạt F1 khoảng 0.88 trên BoW. Kết luận: **silhouette thấp ≠ không phân loại được**; nó chỉ nói là cảm xúc không phải trục biến thiên chính.

### Vì sao không tính silhouette trên t-SNE 2D
t-SNE bảo toàn **láng giềng gần**, không bảo toàn khoảng cách xa; kích thước đám và khoảng cách giữa các đám trong hình không có ý nghĩa định lượng ([11](11_giam-chieu.md)). Silhouette dựa trên khoảng cách trung bình nên tính trên tọa độ t-SNE là đo một thứ bị biến dạng. Silhouette tính trên biểu diễn đầy đủ; t-SNE chỉ để **nhìn**.

### TruncatedSVD trước t-SNE
t-SNE trực tiếp trên vector hàng triệu chiều rất chậm. `TruncatedSVD(n_components=50)` là phép giảm chiều giống PCA ([11](11_giam-chieu.md)) nhưng chạy trực tiếp trên ma trận thưa (PCA chuẩn cần trừ trung bình, làm ma trận thưa thành đặc). Quy trình: biểu diễn thưa → SVD 50 chiều → t-SNE 2D. Word2Vec chỉ 100 chiều nên đưa thẳng vào t-SNE. SVD này fit trên chính mẫu 2 000 vì chỉ phục vụ trực quan hóa, không phải bước học để dùng cho mô hình, nên không gây rò rỉ.

---

## 8. Câu hỏi vấn đáp có thể gặp

**Hỏi:** TF-IDF khác BoW chỗ nào, vì sao tốt hơn?
**Đáp:** BoW chỉ đếm số lần. TF-IDF nhân thêm $idf = \ln\frac{1+N}{1+df}+1$, hạ trọng số từ xuất hiện ở nhiều review (`movie`) và nâng trọng số từ hiếm, rồi chuẩn hóa L2 để review dài/ngắn cùng độ dài. Không phải lúc nào cũng "tốt hơn" cho phân loại, nhưng thường tốt hơn cho đo độ giống nhau.

**Hỏi:** Số chiều của TF-IDF $n \le 3$ là gần 4.7 triệu, sao không dùng luôn?
**Đáp:** Phần lớn n-gram chỉ xuất hiện trong một review (với `min_df = 2` số chiều bigram giảm từ 1.8 triệu xuống 353 nghìn), nên chúng không tổng quát hóa được mà chỉ làm ma trận thưa hơn và nặng hơn. Đó là đuôi dài Zipf ở mức cụm từ. Trong đồ án đặt `min_df = 1` để báo cáo số chiều thật, theo yêu cầu đề.

**Hỏi:** Vì sao bigram hữu ích cho cảm xúc?
**Đáp:** Unigram không thấy phủ định: `good` trong "not good" vẫn là `good`. Bigram `not good` (Treebank: `n't good`) là một đặc trưng riêng, nên bắt được đảo nghĩa cục bộ.

**Hỏi:** Word2Vec học như thế nào? Có dùng nhãn không?
**Đáp:** Skip-gram: với mỗi từ trung tâm, dự đoán từ ngữ cảnh trong cửa sổ. Dùng negative sampling: kéo cặp thật lại gần, đẩy 5 cặp giả ngẫu nhiên ra xa, qua hàm mất mát với sigmoid. Không dùng nhãn, chỉ dùng văn bản train.

**Hỏi:** Vì sao `good` và `bad` lại gần nhau trong Word2Vec?
**Đáp:** Vì chúng xuất hiện trong ngữ cảnh gần như y hệt ("a good/bad movie"), mà Word2Vec chỉ học từ ngữ cảnh, không có thông tin trái nghĩa. Đây là giới hạn đã biết khi dùng cho phân tích cảm xúc.

**Hỏi:** Vì sao dùng cosine thay vì khoảng cách Euclid?
**Đáp:** Cosine chỉ đo góc (hướng) giữa hai vector, không phụ thuộc độ dài, nên review dài hay ngắn không ảnh hưởng. Euclid phụ thuộc độ dài vector.

**Hỏi:** Silhouette gần 0 có nghĩa là biểu diễn vô dụng không?
**Đáp:** Không. Silhouette đo độ tách cụm trong toàn bộ không gian; ở IMDB trục biến thiên chính là chủ đề phim chứ không phải cảm xúc nên hai lớp trộn lẫn. Mô hình tuyến tính chỉ cần một hướng tách lớp, nên vẫn đạt F1 khoảng 0.88 trên BoW.

**Hỏi:** Vì sao không tính silhouette trên hình t-SNE?
**Đáp:** t-SNE chỉ giữ láng giềng gần, khoảng cách và kích thước đám trong hình bị biến dạng, nên silhouette trên đó không đáng tin. Tính trên biểu diễn đầy đủ; t-SNE chỉ để trực quan hóa.

**Hỏi:** Vì sao fit vectorizer và Word2Vec chỉ trên train?
**Đáp:** Từ vựng, IDF và vector từ đều là thứ học từ dữ liệu; fit trên test là rò rỉ ([01](01_chia-du-lieu.md)). Mẫu đánh giá lấy từ test chỉ được `transform`.

**Hỏi:** Vì sao không dùng `gensim`?
**Đáp:** Đề bài có danh sách thư viện cho phép, `gensim` không nằm trong đó, còn PyTorch thì có. Nên Word2Vec được cài bằng PyTorch.
