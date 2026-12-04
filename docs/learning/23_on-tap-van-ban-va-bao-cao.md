# 23. Ôn tập phần văn bản, câu hỏi xuyên suốt và dàn ý trình bày

File này **không giới thiệu kỹ thuật mới**. Nó gom lại phần (b) dữ liệu văn bản (IMDB) để ôn vấn đáp, cùng kiểu với [bảng ôn tập ở file 13](13_pipeline-tong-ket.md) cho phần (a). Mọi giải thích chi tiết nằm ở file 14 → 21; ở đây chỉ có "chọn gì, vì sao, bỏ gì" kèm số.

Số lấy từ output đã lưu của notebook và "Nhật ký cài đặt" của các plan 11–17. Khi số nào là **F1-macro** hay **F1 lớp `>50K`** thì ghi rõ, vì đồ án có nhiều loại F1 không so với nhau được.

Quy ước chương (theo notebook trong book): chương 4 = EDA văn bản (`04_EDA_text`), chương 5 = chuẩn hóa → tokenization → stop words → stemming/lemmatization (`05_preprocessing_text`), chương 6 = vector hóa (`06_vectorization_text`), chương 7 = Sentence Transformer (`07_sentence_transformer_text`).

---

## 1. Bảng ôn vấn đáp phần văn bản

Cách dùng: mỗi dòng trả lời "em chọn gì, vì sao, và vì sao không chọn cái khác".

### 1.1. Dữ liệu và EDA (chương 4)

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| Chọn tập và chia | IMDB 50K, **giữ split gốc** (chia theo phim) | Sau bỏ trùng: train 24904 (bỏ 96), test 24678 (bỏ 199 trùng trong test và 123 có trong train); `pos` 50,08% (train), 50,30% (test) | Chia ngẫu nhiên lại: review của cùng một phim lọt vào cả hai tập, điểm test đẹp giả. Giữ review trùng: rò rỉ giữa train và test | [14](14_du-lieu-van-ban-va-do-dai.md), [01](01_chia-du-lieu.md) |
| Tách từ để đếm | Regex tối giản | `br` (từ thẻ `<br />`) hạng 6 (neg) và 8 (pos) trong top-50; `<br` có ở 58,69% review | Đếm trên văn bản thô: đếm cả rác HTML | [14](14_du-lieu-van-ban-va-do-dai.md) |
| So độ dài hai lớp | **Mann-Whitney U** + hệ số rank-biserial, không dùng t-test | Số từ: median 175 (neg) / 174 (pos), p = 0,683, r = −0,003; số ký tự p = 0,832, r = 0,002. Skewness ≈ 2,1, D'Agostino p ≈ 0 ở cả hai lớp | t-test: giả định phân phối chuẩn bị vi phạm (lệch phải). Chỉ nhìn p-value: n lớn nên p vô nghĩa, phải đọc r | [14](14_du-lieu-van-ban-va-do-dai.md), [05](05_kiem-dinh-co-che-thieu.md), [02](02_kiem-dinh-phan-phoi-chuan.md) |
| Từ phổ biến | Bảng top-50 theo lớp; từ phổ biến ≠ từ phân biệt lớp | `top50_overlap` = 46/50 từ chung giữa hai lớp | Word cloud làm kết luận chính: chỉ minh họa, không đo được | [15](15_tan-suat-tu.md) |
| Độ đa dạng từ vựng | TTR so ở **cùng N**; định luật Zipf; hapax | TTR giảm theo N (neg 0,496 → 0,0357); TTR toàn bộ 0,0196 (neg) / 0,0198 (pos); Zipf hạng 10–10 000: s ≈ 1,20–1,24, R² ≈ 0,996; V = 79718, hapax 38,27% | So TTR giữa hai tập khác N: không công bằng | [15](15_tan-suat-tu.md) |

### 1.2. Chuẩn hóa, tokenization, stop words, stemming (chương 5)

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| Chuẩn hóa văn bản | Pipeline 6 bước (chữ thường, HTML, URL/email, mention/hashtag, ký tự đặc biệt và số, khoảng trắng); **giữ điểm `x/10`** thành `ratinglow/mid/high`; giữ `'` trong từ | Từ vựng 280617 → 79646 (−71,62%); bước 5 giảm 66,24%, lowercase 10,33%, html 6,19%. Điểm `x/10`: thấp 605 neg / 4 pos, cao 24 neg / 794 pos (chỉ 5,96% review có điểm). Mọi KS D < 0,01 | Xóa hết số: mất tín hiệu mạnh nhất của review có điểm. Regex HTML ngây thơ: xóa nhầm văn bản | [16](16_chuan-hoa-van-ban.md) |
| Bước mention/hashtag | Vẫn giữ trong pipeline nhưng tác dụng gần bằng 0 | Đổi 0,02% review (5 token từ vựng); `@` có 82, trong đó 24 trong e-mail, 0 mention | Bỏ bước: không hại gì, giữ cho tổng quát. Nhận xét: "xử lý nhiều hơn chưa chắc tốt hơn" | [16](16_chuan-hoa-van-ban.md) |
| Dấu `?` | **Xóa** (quyết định của người dùng ở bước 12), ghi là đánh đổi | `?` có ở 37,71% review neg so với 21,40% pos: mất một chút tín hiệu | Giữ `?`: tín hiệu thật, nhưng làm pipeline phức tạp thêm | [16](16_chuan-hoa-van-ban.md) |
| Tokenization | **Word-level** (NLTK Treebank) làm mặc định các bước sau | OOV token / OOV type / độ dài: word 0,89% / 36,34% / 231,7; sentence 97,22% / 99,14% / 12,0; char 0 / 0 / 1234,7; BPE 10k 0 / 0 / 259,8; word top-10000 5,61% / 86,26% | Sentence-level: gần như mọi câu là OOV. Char: chuỗi quá dài, mất nghĩa từ. BPE: không OOV, nhưng thêm bước huấn luyện, dùng khi cần. BPE sweep: vocab càng lớn chuỗi càng ngắn (369,8 → 243,3) | [17](17_tokenization.md) |
| Stop words | Biến thể **`nltk_keep_negation`** (bỏ stop words NLTK, giữ phủ định) | F1-macro CV Naive Bayes: `none` 0,8456 ± 0,0036; `nltk` 0,8615; `nltk_keep_negation` 0,8620. Token giảm 47,52% / 46,75% nhưng từ vựng gần như không đổi (73461 → 73312 / 73328) | Giữ hết: thấp hơn ~0,016 (mọi fold). Bỏ cả phủ định: `no`, `n't` mang MI cao (MI `n't` = 0,010034, `no` 0,01138). Lưu ý: `nltk` và `nltk_keep_negation` chênh nhau trong vùng nhiễu | [18](18_stop-words.md) |
| Stemming / lemmatization | **Không dùng** (`none`) cho các bước sau | F1-macro CV Logistic Regression: none **0,8818**; Porter 0,8733; Snowball 0,8725; `wordnet_noun` 0,8798; `wordnet_pos` 0,8760; mọi fold Δ ≤ 0 so với none. Collision: Porter 48,43%, Snowball 49,47%, `wordnet_noun` 20,51%, `wordnet_pos` 33,04% | Porter/Snowball: gộp quá tay (`was` → `wa`, `general`/`generous` → `gener`). Lemmatization có POS: đúng ngôn ngữ nhưng vẫn kém none (`raped` → `rap`, `coped` → `cop` lộ lỗi). POS tagging thêm 95,4 s | [19](19_stemming-lemmatization.md) |

### 1.3. Vector hóa (chương 6)

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| BoW và TF-IDF | Lưu **dạng sparse** | Số chiều 73328; độ thưa 99,862% (BoW và TF-IDF 1-gram) | Lưu dạng dense: bộ nhớ quá lớn | [20](20_vector-hoa.md) |
| n-gram | `ngram_range=(1, n)` và `min_df` để kiềm chế số chiều | n ≤ 2: 1824884 chiều, thưa 99,988%; n ≤ 3: 4712119 chiều, 99,993%; hapax 39,9% / 80,7% / 90,5%; với `min_df=2`: 44049 / 353075 / 449090 | n-gram lớn không kiểm soát: số chiều bùng nổ, phần lớn là cụm chỉ xuất hiện một lần. **Chương này không so F1 giữa các n-gram**, nên không nói "n ≤ 2 tốt nhất" | [20](20_vector-hoa.md) |
| Word2Vec | Skip-gram, negative sampling, **tự cài bằng PyTorch** | Từ vựng 28605; ~10,7 triệu cặp/epoch; loss 2,754 → 2,569 → 2,482; 115 s | `gensim`: ngoài danh sách thư viện của đề. Trung bình vector từ → vector review làm "co về tâm" nên các review gần nhau | [20](20_vector-hoa.md) |
| Cosine và silhouette | So khoảng cách cùng lớp / khác lớp bằng **gap cosine**, silhouette nhãn thật | Gap: bow 0,0050; tfidf_1 0,0024; tfidf_2 0,0011; tfidf_3 0,0010; word2vec **0,0095**. Silhouette: 0,0058 / 0,0024 / 0,0011 / 0,0010 / **0,0776** | Silhouette trên t-SNE: t-SNE bóp méo khoảng cách. Hiểu nhầm "silhouette thấp = biểu diễn tệ": F1 của mô hình vẫn ~0,88 (xem câu hỏi 7 ở mục 2) | [20](20_vector-hoa.md), [11](11_giam-chieu.md) |

### 1.4. Sentence Transformer (chương 7)

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| Biểu diễn nâng cao | `all-MiniLM-L6-v2`, 384 chiều, mean pooling, **tập con** 8000 train (4000/4000) và 4000 test (2000/2000) | 192,9 s cho 12000 review (~20 s/1000); 41,4% review bị cắt ở 256 token (trung bình 299,3 token WordPiece) | Chạy trên 25000 + 25000 review: quá lâu trên CPU. Phép so với TF-IDF trong chương 7 dùng cùng 5 fold trên tập con này | [21](21_sentence-transformer.md) |
| Giữ stop words và dấu câu | Đưa văn bản gần thô vào Sentence Transformer | Mô hình học trên văn bản tự nhiên; ngữ cảnh cần cả stop words | Áp pipeline chuẩn hóa mạnh như TF-IDF: phá cấu trúc câu mà mô hình dựa vào | [21](21_sentence-transformer.md), [16](16_chuan-hoa-van-ban.md) |
| So Sentence Transformer với TF-IDF | Kết luận theo số thật: **TF-IDF + Linear SVM thắng** ở phân loại | F1-macro CV: TF-IDF 0,8862 ± 0,0070, ST 0,8062 ± 0,0055; test: 0,8757 / 0,7995. Cặp cùng nghĩa khác từ: cosine TF-IDF 0,00, ST 0,35; cặp cùng từ ngược nghĩa: 0,29 / 0,91 | "ST luôn tốt hơn": dự đoán ban đầu, bị số liệu bác. ST bị cắt 256 token, không tinh chỉnh (fine-tune), và hiểu "ngữ nghĩa chung" chứ không phải "cảm xúc" | [21](21_sentence-transformer.md) |
| K-Means | k = 2, so với nhãn thật | silhouette_kmeans: TF-IDF 0,0031 / ST 0,0588; silhouette_true: 0,0017 / 0,0165; `cluster_label_agreement`: 0,5815 / 0,5735 | Kỳ vọng "hai cụm = pos/neg": sai, cụm chia theo **chủ đề** (thể loại phim) chứ không theo cảm xúc | [21](21_sentence-transformer.md) |

### Ba con số nên thuộc lòng (phần văn bản)

1. **Từ vựng 280617 → 79646** (−71,62%) sau chuẩn hóa; bước 5 (ký tự đặc biệt và số) đóng góp phần lớn (66,24%).
2. **F1-macro Naive Bayes 0,8456 → 0,8620** khi bỏ stop words NLTK nhưng giữ phủ định; còn **stemming làm Logistic Regression giảm** (0,8818 → 0,8733 Porter).
3. **TF-IDF + SVM 0,8862 so với Sentence Transformer 0,8062** (F1-macro CV): biểu diễn "hiện đại" không tự động tốt hơn.

### Lưu ý khi đối chiếu số

- **F1-macro** của phần văn bản (nhãn cân bằng 50/50) khác **F1 lớp `>50K`** của phần bảng (nhãn lệch 3,18 : 1). Không so 0,88 với 0,66.
- Số F1 CV (5-fold trên train) thường **cao hơn** F1 test: Naive Bayes CV 0,8456–0,8620 so với test 0,8114–0,8273. Lý do: test IMDB gồm **phim khác** với train, còn các fold CV chia review ngẫu nhiên nên review cùng phim nằm ở cả hai phía. Số CV vì vậy hơi lạc quan.
- Chương 7 chạy trên **tập con**, nên không so trực tiếp số F1 của nó với chương 5 (đầy đủ 24904 review). Cái đáng so là TF-IDF và Sentence Transformer **trong cùng chương 7**.

---

## 2. Câu hỏi vấn đáp xuyên suốt cả đồ án

**1. Vì sao p-value rất nhỏ mà em vẫn nói khác biệt không đáng kể?**
Vì n rất lớn nên kiểm định bắt được cả khác biệt cực nhỏ. Phải đọc cùng **độ lớn hiệu ứng**. Ví dụ so độ dài review ở IMDB: n khoảng 25000 mỗi lớp nhưng p = 0,683 và r = −0,003, tức là không khác. Ở phần bảng, D'Agostino bác bỏ phân phối chuẩn gần như mọi cột (n = 39073), nên em xem thêm skewness và Q-Q plot; chọn đặc trưng không xếp bằng p-value mà dùng η/Cramér's V. Xem [02](02_kiem-dinh-phan-phoi-chuan.md), [10](10_lua-chon-dac-trung.md), [14](14_du-lieu-van-ban-va-do-dai.md).

**2. Tiền xử lý nhiều hơn có luôn tốt hơn không? Cho ví dụ.**
Không. Stemming làm F1-macro Logistic Regression giảm (none 0,8818, Porter 0,8733, Snowball 0,8725, mọi fold Δ ≤ 0). Lemmatization có POS (0,8760) đúng hơn về ngôn ngữ nhưng vẫn không hơn none. Bước mention/hashtag chỉ đổi 0,02% review. Ở phần bảng, Quantile cho `capital-*` (0,4907) kém cấu hình chọn (0,5211) và PCA không làm F1 tăng. Xem [19](19_stemming-lemmatization.md), [16](16_chuan-hoa-van-ban.md), [08](08_chuan-hoa.md), [11](11_giam-chieu.md).

**3. Em chống rò rỉ dữ liệu ở những chỗ nào?**
(a) Chia train/test **trước** mọi phân tích ([01](01_chia-du-lieu.md)); (b) mọi thứ học từ dữ liệu (imputer, scaler, encoder, selector, từ vựng, vectorizer) chỉ `fit` trên train, đóng gói trong `Pipeline` nên cả cross-validation không rò ([13](13_pipeline-tong-ket.md)); (c) mã hóa Target dùng cross fitting ([09](09_ma-hoa.md)); (d) resampling chỉ trong fold huấn luyện, và em có cấu hình rò rỉ cố ý để chứng minh (CV F1-macro 0,8204 so với test 0,7698) ([12](12_mat-can-bang.md)); (e) ở IMDB bỏ review trùng giữa train và test, từ vựng OOV tính theo từ vựng học trên train ([14](14_du-lieu-van-ban-va-do-dai.md), [17](17_tokenization.md)); (f) test chỉ dùng một lần ở cuối.

**4. Vì sao dùng cùng fold khi so sánh các phương pháp?**
Để chênh lệch giữa hai phương pháp không do cách chia dữ liệu. Em so **cặp theo fold** (Δ mỗi fold): stop words `nltk_keep_negation` hơn `none` ở cả 5 fold (min Δ +0,0130); stemming kém hơn `none` ở mọi fold. Nếu trung bình chênh nhưng fold lúc hơn lúc kém thì chưa đủ kết luận. Xem [08](08_chuan-hoa.md), [18](18_stop-words.md).

**5. Vì sao silhouette gần 0 mà mô hình vẫn phân loại tốt?**
Silhouette đo các điểm có **tụ thành cụm trong toàn không gian** hay không. Văn bản thưa 99,86% và khoảng cách cosine giữa các review gần như bằng nhau, nên silhouette chỉ 0,0058 (BoW) hoặc 0,0024 (TF-IDF). Nhưng mô hình tuyến tính chỉ cần **một vài hướng** (từ như `bad`, `great`) để chia hai lớp, và F1-macro vẫn ~0,88. Review cụm theo **chủ đề**, ranh giới cảm xúc cắt ngang các cụm: K-Means k = 2 chỉ khớp nhãn 0,57–0,58. Xem [20](20_vector-hoa.md), [21](21_sentence-transformer.md).

**6. Vì sao Sentence Transformer thua TF-IDF, trong khi nó "hiểu nghĩa"?**
F1-macro CV: 0,8062 so với 0,8862 (test 0,7995 so với 0,8757). Lý do: embedding mã hóa nghĩa chung (cặp cùng từ ngược nghĩa cosine 0,91) chứ không tách cảm xúc; 41,4% review bị cắt ở 256 token; em chưa fine-tune; chỉ dùng tập con 8000. TF-IDF + Linear SVM học trực tiếp từ nhãn trên từng từ. Kết luận chỉ đúng với điều kiện này, không phải mọi bài toán. Xem [21](21_sentence-transformer.md).

**7. Điểm giống và khác giữa tiền xử lý dữ liệu bảng và văn bản?**
Giống: chia trước, `fit` trên train, chọn bằng cross-validation, quyết định dựa trên số liệu EDA. Khác: bảng có **giá trị thiếu, ngoại lai, thang đo**; văn bản có **nhiễu ký tự (HTML, số), từ vựng khổng lồ và rất thưa**. Mã hóa biến phân loại ↔ vector hóa (cả hai biến chữ thành số; One-Hot gần với BoW). Chọn đặc trưng ↔ bỏ stop words/`min_df`. PCA/giảm chiều ↔ TruncatedSVD trước t-SNE. Xem [09](09_ma-hoa.md), [10](10_lua-chon-dac-trung.md), [20](20_vector-hoa.md).

**8. Vì sao em giữ phủ định khi bỏ stop words?**
Danh sách NLTK chứa `no`, `not`... mà đây là từ mang nhiều thông tin cảm xúc: MI(`no`) = 0,01138, MI(`n't`) = 0,010034, cao hơn nhiều trung bình stop words (0,000985) và trung bình còn lại (0,000130). Có điểm cần thành thật: F1 của `nltk_keep_negation` (0,8620) và `nltk` (0,8615) **chênh trong vùng nhiễu**; em chọn vì có lý do ngôn ngữ và không tệ hơn. Xem [18](18_stop-words.md).

**9. Vì sao bỏ stop words giảm gần một nửa token mà từ vựng gần như không đổi?**
Stop words ít loại nhưng **lặp rất nhiều lần** (đỉnh của luật Zipf): 198 từ chiếm 47,52% token, nhưng từ vựng chỉ giảm 73461 → 73312. Vậy bỏ stop words giúp giảm độ dài chuỗi/chi phí, không giúp giảm số chiều. Xem [15](15_tan-suat-tu.md), [18](18_stop-words.md).

**10. Vì sao chọn `class_weight="balanced"` mà không phải SMOTE hay baseline?**
Thước đo chính của phần bảng là F1 lớp `>50K`: `class_weight` 0,6765 so với baseline 0,6654, recall 0,824 so với 0,610. SMOTENC (0,6766) cho kết quả tương đương nhưng phức tạp hơn và phải nằm trong pipeline riêng. Đánh đổi thành thật: precision 0,732 → 0,574, F1-macro 0,7857 → 0,7717; AUC gần như không đổi. Xem [12](12_mat-can-bang.md).

**11. Vì sao chặn ngoại lai thay vì xóa?**
Ngoại lai của Adult là người thu nhập cao thật: `capital-gain` > 15024 có 296 dòng, 97,64% là `>50K`. Xóa là mất đúng nhóm cần dự đoán. Em chặn ở phân vị 1%/99% học trên train. Xem [07](07_ngoai-lai.md).

**12. Số F1 CV và F1 test khác nhau thì tin số nào?**
F1 test là phép đo cuối, dùng một lần. F1 CV dùng để **chọn** phương án. Ở IMDB CV cao hơn test (Naive Bayes 0,8620 so với 0,8273) vì test là phim khác. Vì vậy so sánh giữa các phương pháp dùng CV cùng fold, còn báo cáo hiệu quả cuối dùng test. Xem [01](01_chia-du-lieu.md), [18](18_stop-words.md).

**13. Đồ án có hạn chế gì? Em thành thật nói gì?**
(a) Chương 7 chỉ chạy trên tập con 8000/4000 vì CPU; (b) Sentence Transformer cắt 256 token, chưa fine-tune; (c) chưa tinh chỉnh siêu tham số các mô hình; (d) xóa `?` làm mất một ít tín hiệu (37,71% neg so với 21,40% pos); (e) giả định MAR ở phần bảng là giả định làm việc, MNAR không kiểm định được; (f) chưa so F1 giữa các n-gram nên không kết luận n-gram nào tốt nhất. Xem [04](04_gia-tri-thieu-co-che.md), [20](20_vector-hoa.md), [21](21_sentence-transformer.md).

**14. Em có thể tái lập đồ án không?**
Có. `RANDOM_STATE = 42` cho mọi thứ ngẫu nhiên, `uv.lock` khóa phiên bản, dữ liệu tải từ Hugging Face, notebook chạy sạch từ đầu đến cuối, book build từ output đã lưu và đăng lên GitHub Pages. Xem [22](22_xuat-ban-va-tai-lap.md).

---

## 3. Dàn ý trình bày đồ án trong 3–5 phút

Mỗi chương một câu chốt. Nói ngắn, nêu một con số làm chứng cho mỗi ý.

| Phút | Ý | Câu chốt (kèm số) |
|---|---|---|
| 0:00–0:30 | **Mở đầu**: hai tập, hai bài toán | "Phần (a) Adult: dự đoán thu nhập > 50K từ 48842 dòng bảng. Phần (b) IMDB: phân loại cảm xúc 50K review. Em chia train/test trước, mọi bước học từ dữ liệu chỉ fit trên train." |
| 0:30–1:15 | **Chương 1–2 (bảng): EDA và dữ liệu thiếu** | "Cả 6 cột số không chuẩn (skewness `capital-gain` 12,2). Giá trị thiếu không MCAR (Little p ≈ 3e-293), em coi là MAR và điền nhãn `Unknown`, không điền mode vì mode `occupation` sai 87%." |
| 1:15–2:00 | **Chương 2–3 (bảng): ngoại lai, chuẩn hóa, mã hóa, chọn đặc trưng, mất cân bằng** | "Ngoại lai là người giàu thật nên em chặn chứ không xóa. Quantile cho 4 cột, Min-Max cho `capital-*`. One-Hot, Binary cho `native-country`. Chọn 9 trong 13 cột. `class_weight` cho F1 0,6765 so với baseline 0,6654; PCA không giúp." |
| 2:00–2:30 | **Pipeline (bảng)** | "Tất cả nằm trong một `Pipeline`; kết quả tái lập khớp 1e-9; em còn chứng minh rò rỉ bằng cấu hình sai có chủ đích." |
| 2:30–3:15 | **Chương 4–5 (văn bản): EDA và chuẩn hóa** | "Hai lớp review dài như nhau (r = −0,003), từ vựng theo Zipf, 38% là hapax. Chuẩn hóa 6 bước giảm từ vựng 71,62%; em giữ điểm `x/10` vì nó phân biệt lớp rõ (24 neg / 794 pos ở nhóm điểm cao)." |
| 3:15–4:00 | **Chương 5: stop words, stemming** | "Bỏ stop words nhưng giữ phủ định tăng F1-macro 0,8456 → 0,8620. Stemming thì **làm kém đi** (0,8818 → 0,8733): xử lý nhiều hơn chưa chắc tốt hơn." |
| 4:00–4:40 | **Chương 6–7: vector hóa và Sentence Transformer** | "5 biểu diễn: BoW, TF-IDF 3 mức n-gram, Word2Vec tự cài bằng PyTorch. Silhouette gần 0 nhưng F1 ~0,88. Sentence Transformer thua TF-IDF + SVM (0,8062 so với 0,8862)." |
| 4:40–5:00 | **Kết** | "Bài học chung: chống rò rỉ, đọc độ lớn hiệu ứng thay vì p-value, và thử rồi đo chứ không mặc định cho là kỹ thuật phức tạp tốt hơn. Hạn chế: tập con ở chương 7, chưa tinh chỉnh siêu tham số." |

Mẹo trình bày: nếu chỉ có 3 phút, bỏ dòng "Pipeline" và gộp hai dòng vector hóa; nếu bị hỏi sâu, quay về bảng ở mục 1 và các file 02 → 22 tương ứng.
