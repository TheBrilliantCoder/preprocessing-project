# 21. Sentence Transformer, K-Means và Linear SVM

Tài liệu này phục vụ chương 7 (`book/07_sentence_transformer_text.ipynb`, bước 17, phần `[Nâng cao]`). Đề bài yêu cầu: dùng mô hình pretrained `all-MiniLM-L6-v2`, so TF-IDF với Sentence Transformer bằng **silhouette của K-Means** và **Linear SVM**, rồi giải thích khác biệt về ngữ nghĩa.

Đã học ở nơi khác, ở đây chỉ link tới: TF-IDF, n-gram, Word2Vec trung bình, cosine similarity, độ thưa (sparsity), TruncatedSVD, t-SNE, silhouette ([file 20](20_vector-hoa.md), [file 11](11_giam-chieu.md)); Logistic Regression ([file 19](19_stemming-lemmatization.md)); cross-validation, F1-macro ([file 08](08_chuan-hoa.md), [file 12](12_mat-can-bang.md)).

Thứ tự đọc: (1) giới hạn của TF-IDF → (2) pretrained và transfer learning → (3) Sentence Transformer → (4) vì sao đưa văn bản "tự nhiên" → (5) K-Means và silhouette → (6) Linear SVM → (7) đọc kết quả.

---

## 1. Giới hạn của TF-IDF và Word2Vec trung bình

### Vấn đề đặt ra

TF-IDF ([file 20](20_vector-hoa.md)) **so khớp theo từ**: hai review chỉ "giống nhau" khi dùng chung từ (hoặc cụm từ) cụ thể. Hệ quả:

| Trường hợp | Ví dụ | TF-IDF thấy gì |
|---|---|---|
| **Cùng nghĩa, khác từ** | "a total waste of time" và "i want those two hours of my life back" | Gần như không chung từ nào (sau khi bỏ stop words) → cosine ≈ 0, dù cả hai đều chê phim |
| **Cùng từ, khác nghĩa** | "not good at all, boring" và "good, not boring at all" | Cùng một nhóm từ → unigram giống hệt nhau, cosine rất cao, dù nghĩa gần như ngược nhau |

Word2Vec trung bình ([file 20](20_vector-hoa.md)) có học được "từ gần nghĩa" nhưng mỗi từ chỉ có **một** vector cố định, không phụ thuộc ngữ cảnh. Sau khi lấy trung bình các vector từ, **thứ tự từ mất hết**, vector review "co về tâm" (đã học ở file 20), và `good` vẫn gần `bad` vì hai từ xuất hiện trong ngữ cảnh giống nhau.

Mục tiêu của chương 7: dùng một mô hình **đọc cả câu** để hai câu cùng nghĩa có vector gần nhau, hai câu khác nghĩa có vector xa nhau.

---

## 2. Mô hình pretrained và transfer learning

### Vấn đề đặt ra

Để một mô hình hiểu tiếng Anh cần hàng tỉ câu. Tập IMDB của đồ án chỉ có khoảng 50 000 review, quá ít để tự học "nghĩa" từ đầu. Nếu chỉ dùng IMDB, mô hình chỉ học được những gì IMDB có.

### Nó làm gì

- **Pretrained (huấn luyện sẵn)**: một nhóm nghiên cứu đã huấn luyện mô hình trên kho văn bản rất lớn (với `all-MiniLM-L6-v2`: hơn một tỉ cặp câu từ nhiều nguồn) và công bố các **trọng số** (weights, các con số mô hình đã học).
- **Transfer learning (học chuyển giao)**: ta **tải trọng số về dùng lại** cho bài toán của mình. Kiến thức về ngôn ngữ "chuyển" từ kho lớn sang tập nhỏ.
- Trong đồ án này mô hình **không được huấn luyện thêm** (không fine-tune) trên IMDB. Ta chỉ gọi `encode()` để biến văn bản thành vector. Vì không có gì "fit" trên dữ liệu của ta nên **không có nguy cơ rò rỉ** từ bước biểu diễn này. (K-Means, TF-IDF và SVM thì vẫn chỉ fit trên train, như mọi bước trước.)

### Ưu và nhược

- Ưu: có kiến thức ngôn ngữ phong phú ngay cả khi dữ liệu ít; không phải huấn luyện.
- Nhược: nặng hơn TF-IDF (cần chạy mạng nơ-ron, chậm trên CPU); là "hộp đen" khó giải thích từng chiều; mô hình có giới hạn riêng (mục 3).

---

## 3. Sentence Transformer

### Vấn đề đặt ra

Cần một hàm biến **cả câu/đoạn** thành **một vector** sao cho **khoảng cách giữa các vector phản ánh sự gần nghĩa**.

### Nó làm gì

Gồm bốn thành phần nối tiếp.

**(a) Tokenizer WordPiece.** Cắt câu thành các mảnh (subword), tương tự BPE ở [file 17](17_tokenization.md): từ hiếm bị tách thành các mảnh quen thuộc, nên gần như không có OOV. Ví dụ `unbelievable` có thể thành `un`, `##believ`, `##able` (dấu `##` nghĩa là "mảnh nối tiếp, không phải đầu từ"). Mô hình đọc **tối đa 256 token** (`max_seq_length = 256`); phần dư bị **cắt bỏ**.

**(b) Transformer, hiểu ở mức trực giác.** Mỗi token ban đầu có một vector. Qua từng **lớp** Transformer, mỗi token "nhìn" tất cả token khác trong câu rồi cập nhật vector của mình bằng cách **pha trộn thông tin của các token liên quan**, token nào liên quan nhiều thì được "chú ý" (attention) nhiều. Ví dụ trong "not good", vector của `good` sau lớp attention chịu ảnh hưởng của `not` nên khác với `good` đứng một mình. Đây chính là điều Word2Vec không làm được: **vector của một từ phụ thuộc ngữ cảnh**. `all-MiniLM-L6-v2` có **6 lớp** như vậy (chữ "L6" trong tên).

**(c) Mean pooling.** Sau lớp cuối ta có một vector cho **mỗi token**, nhưng cần **một** vector cho cả câu. Cách làm: lấy trung bình các vector token (bỏ qua các ô đệm padding).

Ví dụ (vector 2 chiều cho dễ): câu có 3 token với vector $(1,0)$, $(3,2)$, $(2,4)$.

$$
\text{vector câu} = \frac{(1,0)+(3,2)+(2,4)}{3} = \frac{(6,6)}{3} = (2,2)
$$

Khác với Word2Vec trung bình ở chỗ: ở đây các vector token đã được trộn ngữ cảnh trước khi lấy trung bình, nên thông tin thứ tự/phủ định đã "thấm" vào từng vector. Với `all-MiniLM-L6-v2`, vector câu có **384 chiều**; ta bật `normalize_embeddings=True` để chuẩn hóa L2 (độ dài bằng 1). Khi đó khoảng cách Euclid và cosine tương đương nhau (nên K-Means dùng Euclid vẫn hợp lý), và cosine chính là tích vô hướng.

**(d) Huấn luyện bằng cặp câu tương đồng (contrastive learning).** Đây là cách mô hình học để "gần nghĩa → gần vector":

1. Lấy rất nhiều **cặp câu có nghĩa liên quan** (câu hỏi và câu trả lời, hai tiêu đề trùng chủ đề, ...). Mỗi cặp là **cặp dương**.
2. Trong một lô (batch), câu của các cặp khác được coi là **cặp âm** (không liên quan).
3. Hàm mất mát **kéo** hai vector của cặp dương lại gần nhau (cosine cao) và **đẩy** các cặp âm ra xa (cosine thấp).

Sau khi huấn luyện, câu cùng nghĩa dù khác từ vẫn nằm gần nhau trong không gian 384 chiều. Lưu ý: mô hình được huấn luyện cho **tương đồng nghĩa nói chung**, không phải riêng cho **cảm xúc**. Hai review khen và chê cùng một bộ phim có thể vẫn khá gần nhau vì cùng chủ đề. Điều này quan trọng khi đọc kết quả (mục 7).

### Hệ quả của giới hạn 256 token

Số chạy thử thật trên IMDB:

- Review dài trung bình **297,6** token WordPiece.
- **40,7%** review dài hơn 256 token nên **chỉ phần đầu được đọc**, phần cuối (thường chứa đoạn kết luận "overall I'd give it 3/10") **bị bỏ**.
- Tốc độ trên CPU khoảng **20 giây cho 1 000 review**. Mã hóa cả 49 582 review mất khoảng **16 phút**, nên chương 7 dùng **tập con phân tầng** (8 000 train, 4 000 test, cùng tập con cho cả hai biểu diễn để so công bằng).

Nhược điểm của việc dùng tập con: kết luận có thể lệch chút ít so với toàn bộ dữ liệu. Phải nói rõ điều này khi thi.

### So sánh với phương pháp tương đồng

| | TF-IDF (n ≤ 2) | Word2Vec trung bình | Sentence Transformer |
|---|---|---|---|
| Đơn vị so khớp | Từ / cụm 2 từ | Vector từ cố định | Cả câu, có ngữ cảnh |
| Cùng nghĩa khác từ | Không thấy | Thấy một phần | Thấy tốt |
| Phủ định ("not good") | Chỉ qua bigram | Gần như mất | Có thể nắm |
| Loại vector | **Thưa**, hàng trăm nghìn chiều | Đặc, chiều nhỏ | **Đặc**, 384 chiều |
| Có huấn luyện trên IMDB | Fit trên train | Huấn luyện trên IMDB | Không (pretrained) |
| Giới hạn độ dài | Không | Không | 256 token |
| Chi phí | Rất nhẹ | Trung bình | Nặng nhất |

### Câu hỏi vấn đáp

- **Sentence Transformer khác Word2Vec trung bình ở điểm nào?** Vector từ trong Sentence Transformer phụ thuộc ngữ cảnh nhờ attention, và mô hình được huấn luyện để **cả câu** có vector gần nhau khi cùng nghĩa; Word2Vec cho mỗi từ một vector cố định rồi trung bình, mất thứ tự.
- **Có rò rỉ dữ liệu không khi dùng mô hình pretrained?** Với bước biểu diễn thì không có phần nào được fit trên IMDB (không fine-tune). Rò rỉ chỉ có thể xảy ra ở K-Means, TF-IDF, SVM, và ta fit chúng chỉ trên train con.
- **Review dài hơn 256 token thì sao?** Bị cắt, mô hình chỉ đọc 256 token đầu. Với IMDB điều này ảnh hưởng 40,7% review; là một giới hạn cần nêu trong kết luận.

---

## 4. Vì sao đưa văn bản "gần tự nhiên" cho Sentence Transformer

### Vấn đề đặt ra

Pipeline của TF-IDF ở chương 5–6 làm rất nhiều: chữ thường, bỏ stop words, tách từ bằng regex... Nếu áp y nguyên cho Sentence Transformer thì sao?

### Lý do không làm

Mô hình được huấn luyện trên **câu tự nhiên**. Nếu bỏ stop words, câu "this is not a good movie" thành "not good movie" hoặc tệ hơn, danh sách stop words không giữ phủ định có thể làm mất `not`. Bỏ dấu câu làm mất ranh giới câu. Khi câu không còn tự nhiên, vector mô hình sinh ra kém tin cậy và ta phá chính lợi thế "hiểu cả câu".

Vì vậy chương 7 dùng `text_light` (chuẩn hóa nhẹ của chương 5): **bỏ HTML, URL, mention/hashtag, giữ dấu câu và giữ stop words**. Bước dọn nhẹ vẫn cần, vì thẻ `<br />` và URL là nhiễu không mang nghĩa.

| | Đầu vào cho TF-IDF | Đầu vào cho Sentence Transformer |
|---|---|---|
| Chữ thường | Có | Không bắt buộc (mô hình `uncased` tự chữ thường) |
| Stop words | Bỏ (giữ phủ định) | **Giữ** |
| Dấu câu | Bỏ | **Giữ** |
| Lý do | Giảm chiều, gom tín hiệu vào từ nội dung | Giữ câu tự nhiên như dữ liệu huấn luyện |

Đây là một lựa chọn đáng nhớ: "mỗi biểu diễn có tiền xử lý phù hợp với nó", không có một pipeline chung cho mọi mô hình.

### Câu hỏi vấn đáp

- **Vì sao không bỏ stop words cho Sentence Transformer?** Mô hình được huấn luyện trên câu tự nhiên; stop words và dấu câu mang cấu trúc và phủ định mà attention dùng đến. Bỏ đi làm câu mất tự nhiên.

---

## 5. K-Means và silhouette

### Vấn đề đặt ra

Muốn biết biểu diễn nào cho không gian mà **các review tự gom thành cụm gọn** mà không cần nhãn. K-Means là thuật toán **phân cụm** (clustering): thuộc **học không giám sát**, chỉ nhìn vector, không nhìn nhãn (đã nhắc ở [file 07](07_ngoai-lai.md)).

### K-Means làm gì

Cho $k$ (số cụm). Thuật toán lặp lại:

1. **Khởi tạo**: chọn $k$ điểm làm **tâm cụm** (centroid) ban đầu.
2. **Gán cụm**: mỗi điểm vào cụm của tâm **gần nhất**.
3. **Cập nhật tâm**: tâm mới = **trung bình** các điểm trong cụm.
4. Lặp bước 2–3 đến khi không điểm nào đổi cụm.

Mục tiêu nó giảm dần là tổng bình phương khoảng cách từ mỗi điểm đến tâm cụm của nó:

$$
J = \sum_{j=1}^{k} \sum_{x_i \in C_j} \lVert x_i - \mu_j \rVert^2
$$

Trong đó $C_j$ là cụm thứ $j$, $\mu_j$ là tâm của nó, $x_i$ là một vector review.

**Ví dụ tính tay** (1 chiều, $k=2$): sáu điểm $1, 2, 3, 10, 11, 12$. Khởi tạo tâm xấu: $\mu_1 = 1$, $\mu_2 = 2$.

- Gán lần 1: điểm 1 → $\mu_1$; điểm 2 → $\mu_2$ (khoảng cách 0); điểm 3 → $\mu_2$ (1 so với 2); 10, 11, 12 → $\mu_2$. Cụm 1 = {1}, cụm 2 = {2, 3, 10, 11, 12}.
- Cập nhật: $\mu_1 = 1$, $\mu_2 = (2+3+10+11+12)/5 = 7{,}6$.
- Gán lần 2: điểm 2 cách $\mu_1$ là 1, cách $\mu_2$ là 5,6 → sang cụm 1; điểm 3 (2 so với 4,6) → cụm 1; điểm 10 (9 so với 2,4) → cụm 2. Cụm 1 = {1, 2, 3}, cụm 2 = {10, 11, 12}.
- Cập nhật: $\mu_1 = 2$, $\mu_2 = 11$. Gán lại không đổi → **dừng**.

Ví dụ cho thấy kết quả phụ thuộc điểm khởi tạo: nếu khởi tạo xấu hơn nữa, K-Means có thể kẹt ở một lời giải kém (cực tiểu địa phương, local minimum). Vì vậy dùng `n_init=10`: chạy 10 lần với 10 bộ tâm ban đầu ngẫu nhiên khác nhau và **giữ lần có $J$ nhỏ nhất**. `random_state=RANDOM_STATE` để kết quả tái lập.

**Vì sao $k = 2$?** Dữ liệu có hai nhãn (pos/neg). Ta muốn hỏi: nếu để thuật toán tự chia làm hai nhóm thì hai nhóm đó có trùng với hai nhãn không?

**Vì sao khoảng cách Euclid dùng được dù ta nói cosine?** Cả hai vector đều đã chuẩn hóa L2. Với vector độ dài 1: $\lVert a-b\rVert^2 = 2 - 2\cos(a,b)$, nên Euclid và cosine xếp thứ tự giống nhau.

K-Means được **fit trên train con**; trên test (`eval_idx`) ta chỉ **gán cụm** bằng `predict`, không fit lại.

### Silhouette với nhãn cụm so với nhãn thật

Silhouette ([file 11](11_giam-chieu.md)) đo mỗi điểm gần cụm của mình bao nhiêu so với cụm gần nhất khác: $s(i)=\dfrac{b(i)-a(i)}{\max(a(i),b(i))}$. Chương 7 tính **hai** silhouette (cùng khoảng cách cosine, cùng 2 000 review `eval_idx`):

- **`silhouette_true`**: nhãn là nhãn thật pos/neg. Câu hỏi: "hai lớp cảm xúc có tách nhau trong không gian không?". Đây là số so trực tiếp được với chương 6 (ở chương 6 các biểu diễn TF-IDF/Word2Vec cho silhouette gần 0).
- **`silhouette_kmeans`**: nhãn là cụm do K-Means gán. Câu hỏi: "K-Means có tìm được cấu trúc cụm gọn không?". Đây là "chất lượng phân cụm" đề bài yêu cầu.

Hai số này có thể rất khác nhau. K-Means có thể tách các review theo **chủ đề hay độ dài** (phim hành động so với phim tình cảm) thay vì theo cảm xúc: cụm gọn (silhouette K-Means cao) nhưng **không liên quan nhãn**.

### Tỉ lệ khớp cụm–nhãn (`cluster_label_agreement`)

Cụm K-Means có số thứ tự 0/1 tùy ý, không có nghĩa "0 là neg". Nên ta thử **hai cách ghép** cụm với nhãn và lấy cách tốt hơn.

Ví dụ giả định, 200 review:

| | neg | pos |
|---|---|---|
| Cụm 0 | 60 | 40 |
| Cụm 1 | 30 | 70 |

- Ghép (cụm 0 = neg, cụm 1 = pos): đúng $60 + 70 = 130$ → 65%.
- Ghép ngược: đúng $40 + 30 = 70$ → 35%.
- `cluster_label_agreement` $= \max(65\%, 35\%) = 65\%$.

Với 2 lớp cân bằng, đoán mò cho khoảng 50%, nên số gần 50% nghĩa là cụm **không** phản ánh cảm xúc. Con số này bổ sung cho silhouette: silhouette cao chỉ nói cụm gọn, không nói cụm trùng cảm xúc.

### So sánh với phương pháp tương đồng

K-Means là phương pháp phân cụm đầu tiên trong tài liệu (DBSCAN ở [file 07](07_ngoai-lai.md) dùng để tìm ngoại lai, không phải để chia nhóm). Điểm khác bản chất:

| | K-Means | DBSCAN ([file 07](07_ngoai-lai.md)) |
|---|---|---|
| Cần chọn số cụm trước | Có ($k$) | Không (chọn `eps`, `min_samples`) |
| Hình dạng cụm | Cầu/lồi, quanh tâm | Tùy ý |
| Điểm nhiễu | Mỗi điểm đều vào một cụm | Có nhãn nhiễu |

### Câu hỏi vấn đáp

- **K-Means làm việc thế nào?** Khởi tạo $k$ tâm, gán mỗi điểm vào tâm gần nhất, tính lại tâm bằng trung bình, lặp đến khi hết đổi.
- **`n_init=10` để làm gì?** Kết quả phụ thuộc tâm khởi tạo; chạy 10 lần và giữ lần tốt nhất để tránh kẹt ở lời giải kém.
- **Silhouette K-Means cao nhưng khớp nhãn chỉ ~50%, nghĩa là gì?** Cụm gọn nhưng gom theo tiêu chí khác (chủ đề, độ dài, phong cách), không theo cảm xúc.

---

## 6. Linear SVM

### Vấn đề đặt ra

K-Means không dùng nhãn, nên không cho biết biểu diễn có **dùng được cho phân loại** hay không. Cần một bộ phân loại có giám sát, cùng loại cho cả hai biểu diễn, để so công bằng. Linear SVM (Support Vector Machine tuyến tính) là lựa chọn kinh điển cho văn bản vì chạy tốt với vector thưa chiều rất cao (TF-IDF) lẫn vector đặc (embedding).

### Nó làm gì

Với vector $x$, mô hình tính điểm $f(x) = w\cdot x + b$ và dự đoán lớp dương nếu $f(x) > 0$, âm nếu $f(x) < 0$. Đặt nhãn $y \in \{-1, +1\}$. Hình học: $f(x)=0$ là một **siêu phẳng** (hyperplane; trong 2 chiều là một đường thẳng) chia không gian làm hai phía.

Có vô số siêu phẳng chia đúng dữ liệu; SVM chọn cái có **lề (margin) rộng nhất**: khoảng cách từ siêu phẳng đến điểm gần nhất của mỗi lớp là lớn nhất. Các điểm nằm sát lề gọi là **vector hỗ trợ** (support vectors). Chiều rộng lề là $2/\lVert w\rVert$, nên lề rộng nghĩa là $\lVert w\rVert$ nhỏ.

Khi dữ liệu không tách hoàn toàn, cho phép phạm lỗi, đo bằng **hinge loss**:

$$
\ell(x, y) = \max\bigl(0,\; 1 - y\,f(x)\bigr)
$$

Cách đọc: nếu điểm đúng phía và nằm ngoài lề ($y f(x) \ge 1$) thì phạt 0. Nếu đúng phía nhưng lọt vào vùng lề, hoặc sai phía, thì phạt tăng tuyến tính.

Ví dụ với $y = +1$:

| $f(x)$ | $y f(x)$ | Hinge loss | Ý nghĩa |
|---|---|---|---|
| 2 | 2 | $\max(0, 1-2)=0$ | Đúng, xa lề → không phạt |
| 0,5 | 0,5 | $0{,}5$ | Đúng phía nhưng lọt vào vùng lề |
| $-1$ | $-1$ | $2$ | Sai phía → phạt nặng |

Hàm mục tiêu (cái mô hình cực tiểu hóa):

$$
\min_{w,b}\;\; \tfrac{1}{2}\lVert w\rVert^2 \;+\; C \sum_{i=1}^{n} \max\bigl(0,\,1 - y_i f(x_i)\bigr)
$$

Số hạng đầu muốn **lề rộng**, số hạng sau muốn **ít lỗi**. **Tham số $C$** là nút cân bằng:

- $C$ **lớn**: sợ lỗi, lề hẹp, bám sát train, dễ **quá khớp** (overfit).
- $C$ **nhỏ**: chấp nhận lỗi, lề rộng, mô hình đơn giản hơn.

Chương 7 dùng `LinearSVC(C=1.0)`, giá trị mặc định, không tinh chỉnh (vì mục tiêu là so hai biểu diễn dưới cùng điều kiện, không phải tối ưu tuyệt đối).

**Đặt trong `Pipeline`.** Với TF-IDF, vectorizer nằm **trong** pipeline để mỗi fold của cross-validation tự fit lại từ vựng và idf trên phần train của fold ([file 13](13_pipeline-tong-ket.md)); nếu fit TF-IDF trên toàn bộ train rồi mới chia fold thì idf đã "thấy" phần validation, là rò rỉ nhẹ. Với Sentence Transformer thì không có gì để fit lại nên chỉ cần SVM.

**Cách đánh giá:** F1-macro 5-fold `StratifiedKFold` trên **train con** (lấy trung bình và độ lệch chuẩn qua 5 fold), rồi fit một lần trên toàn train con và chấm trên **test con** (F1-macro, accuracy). Xem [file 08](08_chuan-hoa.md), [file 12](12_mat-can-bang.md).

### Ưu và nhược

- Ưu: nhanh với dữ liệu thưa chiều cao; thường rất mạnh với TF-IDF; ít nhạy với số chiều lớn vì chỉ cần $w$.
- Nhược: chỉ cho điểm $f(x)$, **không** ra xác suất trực tiếp; phụ thuộc thang đo đặc trưng (TF-IDF và embedding đều đã chuẩn hóa L2 nên ổn); tuyến tính nên không tự bắt quan hệ phi tuyến.

### So sánh với Logistic Regression ([file 19](19_stemming-lemmatization.md))

| | Linear SVM | Logistic Regression |
|---|---|---|
| Đầu ra | Điểm $f(x)$ | Xác suất qua sigmoid |
| Hàm mất mát | Hinge: $\max(0, 1-yf)$ | Log loss |
| Điểm đúng và xa ranh giới | Mất mát **bằng 0**, không ảnh hưởng nữa | Vẫn đóng góp (rất nhỏ) |
| Điều quyết định ranh giới | Chủ yếu điểm sát lề (support vectors) | Mọi điểm |
| Hình dạng ranh giới | Siêu phẳng | Siêu phẳng |

Cả hai đều là bộ phân loại tuyến tính; trên văn bản thường cho kết quả gần nhau. Khác biệt chính nằm ở hàm mất mát.

### Câu hỏi vấn đáp

- **SVM chọn siêu phẳng nào?** Siêu phẳng chia đúng và có lề rộng nhất, đồng thời phạt các điểm lọt vào lề hoặc sai phía bằng hinge loss.
- **$C$ làm gì?** Cân bằng giữa lề rộng và ít lỗi trên train: $C$ lớn bám train hơn, $C$ nhỏ đơn giản hơn.
- **Vì sao bỏ TF-IDF vào Pipeline khi cross-validation?** Để mỗi fold fit lại từ vựng và idf chỉ trên phần train của fold, tránh rò rỉ từ phần validation.
- **SVM khác Logistic Regression thế nào?** Cùng là phân loại tuyến tính; SVM dùng hinge loss, điểm đúng và xa lề thì không đóng góp nữa; Logistic dùng log loss và cho xác suất.

---

## 7. Đọc kết quả: phân cụm, phân loại và khi nào dùng cái nào

### Phân cụm tốt không có nghĩa phân loại tốt (và ngược lại)

Hai phép đo hỏi hai câu khác nhau:

- **Silhouette/K-Means (không giám sát)**: các điểm có **tự** tụ thành nhóm gọn không?
- **Linear SVM (có giám sát)**: có **tồn tại** một siêu phẳng chia đúng hai nhãn không, khi được xem nhãn lúc train?

Đã gặp hiện tượng này ở [file 20](20_vector-hoa.md): TF-IDF có silhouette gần 0 mà vẫn phân loại tốt, vì lớp cảm xúc được chia bởi **một vài hướng** trong không gian rất nhiều chiều (từ như `great`, `waste`), chứ không tạo thành hai đám gọn. Ngược lại, embedding ngữ nghĩa có thể gom review theo chủ đề rất gọn (silhouette K-Means khá) nhưng nếu chủ đề không trùng cảm xúc thì `cluster_label_agreement` thấp. **Vì vậy chương 7 báo cả ba loại số** (silhouette cụm, silhouette nhãn thật, khớp cụm–nhãn) cộng F1 của SVM, và không kết luận chỉ từ một số.

### Đặc và thưa

| | TF-IDF (n ≤ 2, `min_df=2`) | Sentence Transformer |
|---|---|---|
| Số chiều | Hàng trăm nghìn | 384 |
| Loại vector | Thưa (hầu hết là 0) | Đặc (mọi chiều có giá trị) |
| Một chiều nghĩa là gì | Một từ/cụm cụ thể, đọc được | Không có nghĩa riêng, chỉ cả vector mới có nghĩa |
| Giải thích hệ số mô hình | Dễ ("từ `waste` có hệ số âm lớn") | Khó |

Nhận xét cho vấn đáp: TF-IDF mạnh cho phân loại cảm xúc khi có nhiều nhãn vì từ khóa như `great`, `awful` đã là tín hiệu rất mạnh; Sentence Transformer có thể không thắng, và **nếu số thật cho thấy nó thua TF-IDF thì cứ trình bày đúng số thật và giải thích** (plan nhấn mạnh điều này): 256 token cắt mất phần kết của 40,7% review, mô hình huấn luyện cho "gần nghĩa" chứ không riêng cho "cùng cảm xúc", và ta không fine-tune.

### Khi nào dùng cái nào

| Tình huống | Gợi ý |
|---|---|
| Nhiều dữ liệu có nhãn, cần phân loại nhanh, cần giải thích đặc trưng | TF-IDF + Linear SVM/Logistic |
| Ít nhãn, câu ngắn, cần hiểu nghĩa | Embedding pretrained |
| **Tìm kiếm ngữ nghĩa**, tìm câu tương tự dù khác từ, gom nhóm chủ đề | Sentence Transformer (đúng thế mạnh) |
| Văn bản dài hơn nhiều so với 256 token | Cần chia đoạn hoặc cân nhắc lại |
| Tài nguyên hạn chế (CPU) | TF-IDF (rất nhẹ) |

### Ba phần "khác biệt ngữ nghĩa" của chương 7

Những ví dụ này để **thấy** khác biệt, ngoài các con số tổng hợp:

1. **Ma trận cosine câu tự viết**: các cặp cùng nghĩa khác từ, cùng từ khác nghĩa, và một cặp không liên quan. Dự đoán (cần đối chiếu với kết quả thật trong notebook): TF-IDF cho cặp cùng nghĩa khác từ ≈ 0 còn Sentence Transformer cho cao; cặp "not good at all, boring" / "good, not boring at all" có cosine TF-IDF cao vì dùng chung từ, trong khi đó nghĩa ngược nhau. Chú ý: bigram giúp TF-IDF phần nào (cặp "not good" khác "good not"), nhưng không thể hiểu "not boring" là khen.
2. **Láng giềng gần nhất** của hai review test trong train con theo mỗi biểu diễn: xem láng giềng TF-IDF trùng từ, láng giềng Sentence Transformer trùng ý.
3. **t-SNE hai ô** ([file 11](11_giam-chieu.md), [file 20](20_vector-hoa.md)): TF-IDF phải qua `TruncatedSVD(50)` trước t-SNE vì quá thưa và nhiều chiều. Nhớ lại: không tính silhouette trên t-SNE, chỉ dùng để nhìn.

### Câu hỏi vấn đáp tổng hợp

- **Vì sao Sentence Transformer có thể cho silhouette cao hơn TF-IDF nhưng vẫn không thắng ở phân loại?** Vì silhouette đo độ gọn của cụm tự nhiên (thường theo chủ đề), còn phân loại cảm xúc chỉ cần một hướng phân tách đúng nhãn. Hai câu hỏi khác nhau.
- **Vì sao dùng tập con 8 000/4 000?** Mã hóa cả 49 582 review mất khoảng 16 phút trên CPU (khoảng 20 giây cho 1 000 review), vượt giới hạn của một lần chạy notebook. Cả hai biểu diễn dùng đúng tập con này nên so sánh vẫn công bằng; hạn chế là kết quả có thể lệch chút ít so với toàn bộ dữ liệu.
- **Embedding đặc 384 chiều khác TF-IDF thưa thế nào?** Đặc, ít chiều, mỗi chiều không có nghĩa riêng, nắm được ngữ nghĩa; TF-IDF thưa, rất nhiều chiều, mỗi chiều là một từ/cụm đọc được, chỉ so khớp theo từ.
- **Vì sao `eval_idx` phải nằm trọn trong test con?** Để silhouette của chương 7 so được trực tiếp với chương 6 trên cùng 2 000 review.
