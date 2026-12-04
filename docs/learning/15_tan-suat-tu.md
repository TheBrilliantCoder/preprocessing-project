# 15. Tần suất từ: top-50, word cloud, TTR, Zipf

Tài liệu cho [bước 11](../plans/11_eda-van-ban.md). Phần cài đặt nằm trong `book/04_EDA_text.ipynb` (mục 3 "Từ phổ biến và word cloud", mục 4 "Độ phong phú từ vựng (TTR)", mục 5 "Định luật Zipf").

Câu hỏi của file: **Từ nào xuất hiện nhiều nhất, từ vựng của hai lớp phong phú đến đâu, và tần suất từ có theo một quy luật chung không?**

Kiến thức nền (không giải thích lại):

- Corpus, token, type, vocabulary (V), N, cách tách từ tối giản bằng regex, vì sao `br` lọt vào top-50: [file 14](14_du-lieu-van-ban-va-do-dai.md).
- Hồi quy tuyến tính, $R^2$: dùng ở mức cơ bản, được giải thích ngắn ngay chỗ dùng ở mục 4. Hệ số tương quan Pearson: [file 03](03_tuong-quan.md).
- `random_state`: [file 01](01_chia-du-lieu.md).

Thứ tự đọc: bảng top-k và stop words → word cloud → phổ biến so với phân biệt lớp → TTR → Zipf → hapax.

**Về số liệu.** Các ví dụ tính tay là **số giả định** để hiểu công thức. Số thật nằm trong notebook (các biến `top50_by_class`, `top50_overlap`, `ttr_by_n`, `ttr_full`, `zipf_fit`, `hapax_ratio`, `vocab_size`).

---

## 1. Đếm tần suất từ, bảng top-k và stop words

### Vấn đề đặt ra

Một review chứa vài trăm token; cả train chứa hàng triệu. Không ai đọc hết, nên ta tóm tắt bằng cách **đếm mỗi từ xuất hiện bao nhiêu lần** (tần suất, frequency) rồi xem k từ đứng đầu (bảng top-k, ở đây k = 50).

### Nó làm gì

Với mỗi lớp (`neg`, `pos`), gom token của mọi review vào một bộ đếm (`collections.Counter`), sắp theo tần suất giảm dần, lấy 50 từ đầu. Bảng có cột hạng, từ và tần suất của từng lớp.

### Điều bảng top-50 thường cho thấy

Top-50 của tiếng Anh gần như toàn **stop words**: các từ chức năng như `the`, `and`, `a`, `of`, `to`, `is`, `it`. (Stop words là từ rất phổ biến, mang ít thông tin về nội dung; có nên bỏ hay không sẽ bàn ở bước tiền xử lý sau, ở đây chỉ nêu ý.) Vì cả `neg` lẫn `pos` đều là tiếng Anh viết về phim, hai bảng top-50 **rất giống nhau**. Notebook đếm số từ chung của hai bảng (`top50_overlap`). Con số này lớn nghĩa là top-k tần suất thô gần như không phân biệt được hai lớp.

Ngoài ra top-50 còn lộ `br` (xem file 14): một "từ" không phải từ, bằng chứng cho bước loại HTML.

Ví dụ nhỏ tính tay: hai lớp, mỗi lớp vài token.

- neg: `the movie was bad and the plot was bad` → `the` 2, `was` 2, `bad` 2, `movie` 1, `and` 1, `plot` 1.
- pos: `the movie was great and the plot was great` → `the` 2, `was` 2, `great` 2, `movie` 1, `and` 1, `plot` 1.

Hai bảng chỉ khác đúng một từ (`bad` / `great`), phần còn lại giống hệt.

---

## 2. Word cloud

### Vấn đề đặt ra

Bảng 50 dòng khó "nhìn". Word cloud (đám mây từ) vẽ các từ với **cỡ chữ tỉ lệ với tần suất**, cho cái nhìn tổng quát trong một hình.

### Nó làm gì ở đồ án này

Nếu vẽ thẳng từ top-50 thô thì đám mây toàn `the`, `and`, `a`. Vì vậy ta lọc trước khi vẽ: bỏ stop words tiếng Anh của NLTK và token `br`, để thấy các từ mang nội dung (`movie`, `film`, `good`, ...). **Bộ lọc này chỉ để vẽ hình**; nó chưa phải bước tiền xử lý của đồ án, và bảng top-50, TTR, Zipf vẫn tính trên token thô. Tham số `random_state=RANDOM_STATE` giữ bố cục hình giống nhau mỗi lần chạy.

### Ưu điểm và nhược điểm

| | Word cloud |
|---|---|
| Ưu | Trực quan, nhìn một lần thấy chủ đề chính; hợp để minh họa trong báo cáo |
| Nhược | **Không định lượng**: không có trục, không biết chênh bao nhiêu lần; cỡ chữ dễ đọc sai (từ dài trông to hơn từ ngắn cùng tần suất); vị trí và màu là ngẫu nhiên, không mang nghĩa; từ phổ biến ở cả hai lớp vẫn chiếm chỗ |

Vì thế word cloud **bổ sung** cho bảng top-50 chứ không thay thế.

---

## 3. Từ phổ biến so với từ phân biệt lớp

**Phổ biến** là xuất hiện nhiều. **Phân biệt lớp** là xuất hiện nhiều ở lớp này **và** ít ở lớp kia. Hai khái niệm khác nhau.

Ví dụ giả định (tần suất trên 12 500 review mỗi lớp):

| Từ | neg | pos | Nhận xét |
|---|---|---|---|
| `movie` | 30 000 | 28 000 | Rất phổ biến nhưng gần như bằng nhau ở hai lớp, **không phân biệt** |
| `awful` | 1 200 | 100 | Ít phổ biến hơn nhiều nhưng lệch hẳn về `neg`, **phân biệt tốt** |

Vì vậy từ cỡ chữ to nhất trong word cloud (phổ biến nhất) chưa chắc hữu ích cho phân loại cảm xúc. Bước này **chỉ nhận xét** điều đó; ta không thêm kỹ thuật đo độ phân biệt.

---

## 4. Type-token ratio (TTR)

### Vấn đề đặt ra

Muốn biết văn bản của lớp `pos` dùng từ phong phú hơn lớp `neg` hay không, nghĩa là có nhiều từ khác nhau hơn hay lặp đi lặp lại cùng ít từ.

### Nó làm gì

$$TTR = \frac{V}{N}$$

- $V$: số từ khác nhau (type).
- $N$: tổng số token.
- TTR trong $(0, 1]$. TTR = 1 nghĩa là mỗi từ chỉ xuất hiện một lần; TTR nhỏ nghĩa là từ lặp nhiều.

Ví dụ tính tay: `the cat sat on the mat the end` có N = 8 token. Type: `the, cat, sat, on, mat, end` nên V = 6, TTR = 6/8 = 0.75. Nếu chỉ lấy 4 token đầu (`the cat sat on`) thì V = 4, N = 4, TTR = 1.0.

### Vì sao TTR phụ thuộc N, và cách so công bằng

Càng đọc nhiều, ta càng gặp lại những từ đã có (`the`, `movie`) và càng ít gặp từ mới. Nên **TTR giảm khi N tăng**, dù văn bản cùng "phong cách". Ví dụ giả định: văn bản A có N = 1 000, V = 300 (TTR = 0.30); văn bản B cùng phong cách với N = 100 000, V = 8 000 (TTR = 0.08). Kết luận "B nghèo từ hơn A" là sai: B chỉ dài hơn.

Cách so công bằng, đúng như notebook làm:

1. Trộn thứ tự review của mỗi lớp bằng `RANDOM_STATE` (để phần cắt không bị thiên về review đầu tiên).
2. Nối token lại và **cắt ở cùng N** cho cả hai lớp, ví dụ N ∈ {1 000, 10 000, 100 000, 1 000 000}.
3. Tính TTR tại từng N, vẽ đường TTR theo N (trục x log). Hai đường gần nhau nghĩa là từ vựng hai lớp phong phú tương đương; mỗi đường đều giảm dần.

Notebook cũng in TTR trên **toàn bộ** token mỗi lớp (`ttr_full`) kèm N. Hai lớp có tổng N hơi khác nhau, nên con số này dễ gây hiểu lầm: lớp có N lớn hơn sẽ có TTR thấp hơn chỉ vì dài hơn.

### Ưu điểm và nhược điểm

| | TTR |
|---|---|
| Ưu | Công thức đơn giản, dễ giải thích; so được hai nguồn **khi cùng N** |
| Nhược | Phụ thuộc mạnh vào N nên so ở N khác nhau là sai; một con số duy nhất không mô tả được độ dài đuôi từ hiếm; nhạy với cách tách từ (chữ hoa/thường, dấu nháy...) |

---

## 5. Định luật Zipf

### Vấn đề đặt ra

Tần suất từ không rải đều: vài từ cực phổ biến, phần lớn từ cực hiếm. Có quy luật nào mô tả được sự chênh lệch đó không? Biết quy luật giúp ta hiểu vì sao từ vựng sau này rất thưa.

### Nó làm gì

Sắp từ theo tần suất giảm dần; **hạng** (rank) $r = 1$ là từ phổ biến nhất. Định luật Zipf nói:

$$f(r) \approx \frac{C}{r^{s}}, \qquad s \approx 1$$

- $f(r)$: tần suất của từ hạng $r$.
- $C$: hằng số, xấp xỉ tần suất của từ hạng 1.
- $s$: số mũ, với văn bản tự nhiên thường gần 1.

Với $s = 1$: từ hạng 2 xuất hiện khoảng một nửa từ hạng 1, từ hạng 3 khoảng một phần ba, từ hạng 10 khoảng một phần mười.

Ví dụ tính tay: giả sử $C = 60\,000$ và $s = 1$. Khi đó $f(1) = 60\,000$, $f(2) = 30\,000$, $f(10) = 6\,000$, $f(100) = 600$.

### Vì sao log-log thành đường thẳng

Lấy log hai vế:

$$\log f = \log C - s \log r$$

Đây là phương trình đường thẳng $y = a + bx$ với $x = \log r$, $y = \log f$ và **độ dốc $b = -s$**. Trên ví dụ trên (log cơ số 10): $\log_{10} r = 0, 0.30, 1, 2$ ứng với $\log_{10} f = 4.78, 4.48, 3.78, 2.78$. Mỗi khi $r$ tăng 10 lần (x tăng 1) thì $f$ giảm 10 lần (y giảm 1), độ dốc đúng $-1$. Trên đồ thị thường (không log), đường cong dốc đứng rồi bẹt, rất khó nhìn; trên log-log thì thẳng, nên dễ kiểm tra bằng mắt và bằng hồi quy.

### Ước lượng s bằng hồi quy

Notebook hồi quy tuyến tính (`scipy.stats.linregress`) của $\log_{10} f$ theo $\log_{10} r$. Từ kết quả:

- $s$ = **trừ độ dốc** ($s = -b$). Có $s$ gần 1 là tuân theo Zipf.
- $R^2$ (hệ số xác định, nằm trong [0, 1]) cho biết đường thẳng giải thích bao nhiêu phần biến thiên của $\log f$. Gần 1 nghĩa là các điểm nằm sát đường thẳng.

Báo cáo trên hai khoảng hạng: **toàn bộ** và **hạng 10 đến 10 000** (bỏ đầu và đuôi).

### Vì sao đầu và đuôi lệch khỏi đường thẳng

- **Đầu** (vài hạng đầu như `the`, `and`): tần suất từ chức năng không đúng theo quy luật mượt, thường thấp hơn hoặc cao hơn đường tham chiếu một chút.
- **Đuôi**: ở cuối, rất nhiều từ có cùng tần suất 1, 2, 3 (số nguyên nhỏ). Đồ thị thành các **bậc thang** nằm ngang, do tần suất không thể nhỏ hơn 1 và các từ cùng tần suất chiếm nhiều hạng liên tiếp. Đuôi này kéo hồi quy lệch, và $R^2$ trên toàn bộ hạng thường kém hơn trên khoảng giữa.

Vì thế khoảng 10 đến 10 000 (phần "thân") khớp đường thẳng tốt hơn; đó là lý do phải báo cáo cả hai khoảng thay vì chỉ một.

### Ưu điểm và nhược điểm

| | Phân tích Zipf |
|---|---|
| Ưu | Một mô hình ngắn gọn, dùng được cho mọi ngôn ngữ; giúp giải thích vì sao từ vựng thưa và vì sao luôn có từ mới ở dữ liệu chưa thấy |
| Nhược | Là xấp xỉ, không phải định luật chính xác; hồi quy log-log thiên về phần đuôi (nhiều điểm hơn), nên ước lượng $s$ nhạy với khoảng hạng chọn; $R^2$ cao không chứng minh đúng Zipf, chỉ cho thấy khá thẳng |

---

## 6. Hapax, đuôi dài và độ thưa

**Hapax legomena** là các từ chỉ xuất hiện **đúng 1 lần** trong corpus.

$$\text{hapax\_ratio} = \frac{\text{số từ có tần suất đúng 1}}{V}$$

Ví dụ nhỏ: corpus có V = 10 type với tần suất 50, 20, 8, 5, 3, 2, 1, 1, 1, 1. Có 4 hapax nên hapax_ratio = 4/10 = 40%.

Theo Zipf, đuôi từ vựng rất dài và đa số từ trong đó cực hiếm, nên hapax thường chiếm **một phần lớn** kích thước từ vựng (thường vài chục phần trăm). Ý nghĩa cho các bước sau (mới nêu ý, sẽ làm ở bước tiền xử lý):

- **Thưa (sparsity)**: nếu mỗi từ là một cột đặc trưng thì phần lớn cột chỉ có vài giá trị khác 0 (một từ hapax xuất hiện đúng ở một review). Ma trận rất thưa, và các cột này gần như vô dụng cho mô hình vì chẳng có ví dụ nào để học.
- **OOV (out-of-vocabulary)**: một từ hiếm gặp ở train, hoặc chưa từng gặp, sẽ không có trong từ vựng. Khi gặp review ở test chứa từ đó, mô hình không biết xử lý thế nào. Vì từ hiếm nhiều như vậy, ở test luôn có một tỉ lệ token là OOV, và từ vựng train càng lọc chặt thì tỉ lệ này càng cao.

---

## So sánh các chỉ số trong file này

Các chỉ số trả lời những câu hỏi khác nhau, không thay thế nhau:

| Chỉ số | Trả lời câu hỏi | Lưu ý |
|---|---|---|
| Top-50 | Từ nào nhiều nhất? | Toàn stop words; hai lớp rất giống nhau |
| Word cloud | Chủ đề (từ nội dung) chính là gì? | Chỉ minh họa, cần lọc stop words |
| TTR theo N | Từ vựng phong phú đến đâu? | Chỉ so ở cùng N |
| Zipf (s, $R^2$) | Phân bố tần suất có theo quy luật không? | Đầu và đuôi lệch |
| Hapax ratio | Có bao nhiêu từ chỉ gặp một lần? | Đo độ dài đuôi, liên quan độ thưa và OOV |

---

## Câu hỏi vấn đáp có thể gặp

**1. Vì sao top-50 từ của `neg` và `pos` gần giống nhau? Điều đó nói gì?**
Vì top-50 toàn từ chức năng (`the`, `and`, `a`...), xuất hiện nhiều ở mọi văn bản tiếng Anh bất kể cảm xúc. Nó cho thấy tần suất thô không phân biệt được hai lớp, và là bằng chứng cần xử lý stop words ở bước sau.

**2. TTR là gì, vì sao không so TTR của hai lớp trên toàn bộ dữ liệu?**
TTR = V/N, số từ khác nhau chia tổng số token. TTR giảm khi N tăng, nên hai lớp có N khác nhau sẽ có TTR khác nhau chỉ vì độ dài, không phải vì độ phong phú. Phải cắt cả hai lớp ở cùng N (1 000, 10 000, ...) rồi mới so.

**3. Định luật Zipf nói gì? Làm sao kiểm tra?**
Tần suất từ hạng $r$ tỉ lệ nghịch với $r^s$, với $s \approx 1$. Lấy log hai vế thành đường thẳng với độ dốc $-s$ trên đồ thị log-log. Ta hồi quy $\log f$ theo $\log r$, lấy $s$ = trừ độ dốc và xem $R^2$. $s$ gần 1 và $R^2$ cao nghĩa là khớp tốt.

**4. Vì sao báo cáo Zipf cả trên "toàn bộ hạng" và "hạng 10 đến 10 000"?**
Đầu (vài từ chức năng) và đuôi (hàng nghìn từ cùng tần suất 1, 2, 3 tạo bậc thang) lệch khỏi đường thẳng. Phần giữa khớp tốt hơn, nên $R^2$ và $s$ ở đó đáng tin hơn để đánh giá quy luật.

**5. Hapax ratio cao gây ra vấn đề gì cho mô hình?**
Nhiều từ chỉ xuất hiện một lần nghĩa là từ vựng thưa: nhiều cột đặc trưng gần như toàn số 0 và không có đủ ví dụ để học. Ở test cũng sẽ gặp nhiều từ chưa có trong từ vựng train (OOV).

**6. Word cloud có thay thế được bảng top-50 không?**
Không. Word cloud đẹp và tổng quát nhưng không định lượng, cỡ chữ dễ đọc sai và bị ảnh hưởng bởi độ dài từ. Dùng nó để minh họa, còn bảng số là căn cứ.
