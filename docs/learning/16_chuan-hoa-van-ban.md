# 16. Chuẩn hóa văn bản: pipeline 6 bước và các điều kiện riêng cho IMDB

Tài liệu cho [bước 12](../plans/12_chuan-hoa-van-ban.md). Phần cài đặt nằm trong `book/text_prep.py` (các hàm chuẩn hóa) và `book/05_preprocessing_text.ipynb` (mục 1 "Pipeline chuẩn hóa văn bản").

Câu hỏi của file: **Làm sao đưa mỗi review về một dạng "sạch, thống nhất" mà không làm mất tín hiệu cảm xúc, và đo xem mỗi bước đã đổi gì?**

Kiến thức nền (không giải thích lại):

- Corpus, token, type, từ vựng (V), N, tách từ tối giản bằng regex, vì sao `br` lọt vào top-50, phân phối độ dài lệch phải: [file 14](14_du-lieu-van-ban-va-do-dai.md).
- Hapax, độ thưa, OOV (mới nêu ý): [file 15](15_tan-suat-tu.md).
- KS hai mẫu (thống kê D, ECDF): [file 07](07_ngoai-lai.md), mục KS.
- Rò rỉ dữ liệu, `fit`/`transform`: [file 01](01_chia-du-lieu.md).

Thứ tự đọc: chuẩn hóa là gì → regex đủ đọc → sáu bước → bốn "điều kiện cụ thể" → thứ tự bước → vì sao không có `fit` → cách đo tác động.

**Về số liệu.** Ví dụ tính tay dưới đây là **số giả định** để hiểu công thức. Các số thật trên train (24 904 review) nằm trong bảng căn cứ của plan và trong notebook (biến `normalization_impact`, `rating_by_label`, `hash_symbol_counts`, `at_symbol_counts`, `final_checks`, `normalization_tests`).

---

## 1. Chuẩn hóa văn bản là gì, vì sao cần

### Vấn đề đặt ra

Máy xem `Movie`, `movie`, `movie.` và `movie!` là **bốn chuỗi khác nhau**, dù con người đọc đều là "movie". Văn bản thô còn lẫn thứ không phải lời nói: thẻ `<br />`, URL, ký hiệu lạ. Nếu để nguyên:

- Từ vựng (V) phình ra: cùng một từ chiếm nhiều chỗ.
- Mỗi biến thể xuất hiện ít lần hơn, dữ liệu **thưa** hơn (xem hapax ở [file 15](15_tan-suat-tu.md)), mô hình khó học.
- Rác như `br` chiếm hạng cao trong bảng tần suất mà không mang nghĩa.

### Nó làm gì

**Chuẩn hóa văn bản (text normalization)** là chuỗi phép biến đổi đưa các cách viết khác nhau của cùng một thứ về một dạng. Đồ án dùng 6 bước theo đúng thứ tự đề bài:

1. `lowercase`: chuyển chữ thường.
2. `remove_html`: bỏ thẻ HTML.
3. `remove_urls`: bỏ URL (và email).
4. `remove_mentions_hashtags`: bỏ mention và hashtag.
5. `remove_special_chars_numbers`: bỏ ký tự đặc biệt và số, **có điều kiện**.
6. `normalize_whitespace`: gộp khoảng trắng.

Mỗi bước là một **hàm thuần** (nhận chuỗi, trả chuỗi). Cả pipeline là việc gọi lần lượt sáu hàm, đầu ra bước này là đầu vào bước sau (áp **cộng dồn**).

### Đánh đổi chung

Chuẩn hóa luôn **mất thông tin** để đổi lấy sự gọn. `Great` viết hoa có thể diễn tả hào hứng; `!` có thể mang cảm xúc. Mỗi bước phải cân: mất gì, được gì. Vì thế đồ án đo từng bước (mục 7) thay vì áp một lượt rồi thôi.

---

## 2. Regex đủ để đọc các mẫu trong plan

### Vấn đề đặt ra

Các bước 2–5 cần tìm "mọi chỗ có dạng thẻ HTML", "mọi chỗ có dạng URL"... Tìm đúng một chuỗi cố định thì không đủ; ta cần **mẫu** mô tả một họ chuỗi. Công cụ là **biểu thức chính quy (regular expression, regex)**, thư viện chuẩn `re` của Python. Regex đã xuất hiện ở [file 14](14_du-lieu-van-ban-va-do-dai.md) để tách từ; ở đây thêm vài mảnh nữa.

### Các mảnh cần biết

| Ký hiệu | Nghĩa | Ví dụ |
|---|---|---|
| `[a-z]` | một ký tự trong lớp (đây: chữ thường a–z) | `[a-z]` khớp `b` |
| `[^a-z]` | một ký tự **không** thuộc lớp (`^` đầu lớp là phủ định) | khớp `7`, `!` |
| `\d` | một chữ số | khớp `5` |
| `\w` | ký tự "từ": chữ, số, `_` | khớp `a`, `7`, `_` |
| `\s` | một khoảng trắng (cách, tab, xuống dòng) | |
| `\S` | một ký tự **không** phải khoảng trắng | khớp `a`, `.`, `@` |
| `*` | lặp 0 lần trở lên | `\w*` |
| `+` | lặp 1 lần trở lên | `\S+` |
| `?` | có hoặc không | `/?` |
| `\b` | ranh giới từ (chỗ giữa ký tự `\w` và không-`\w`) | |
| `(?<!\S)` | **lookbehind phủ định**: ngay trước vị trí này **không** có ký tự `\S`, tức là đang ở đầu chuỗi hoặc sau một khoảng trắng | |

Lookbehind không "ăn" ký tự: nó chỉ **kiểm tra điều kiện** về phía trước đó. Dùng nó để nói "đầu token".

### Đọc thử hai mẫu trong plan

`(?<!\S)@[a-z_]\w*` (mention):

- `(?<!\S)`: đứng ở đầu token.
- `@`: ký tự `@`.
- `[a-z_]`: sau đó là một chữ cái (hoặc `_`).
- `\w*`: rồi các ký tự từ còn lại.

Trên `thanks @user42 !` khớp `@user42`. Trên `f@ck` **không** khớp, vì trước `@` là `f` (một `\S`).

`</?[a-z][a-z0-9]*\b[^<>]*>` (thẻ HTML):

- `<`, rồi `/?` (có thể có `/` nếu là thẻ đóng).
- `[a-z][a-z0-9]*`: tên thẻ, bắt đầu bằng chữ cái (`br`, `i`, `hr`, `h1`).
- `\b[^<>]*`: phần thuộc tính tùy ý, **không chứa `<` hay `>`** (để không "nuốt" quá xa).
- `>`: kết thúc thẻ.

Khớp `<br />`, `<i>`, `</i>`. Không khớp `< $600 per screen` vì sau `<` là khoảng trắng chứ không phải chữ cái hay `/`.

### Hai thói quen tốt

- **Biên dịch một lần** (`re.compile`) ở đầu file rồi dùng lại: 25 000 review × 6 bước chạy nhanh hơn.
- Regex chỉ nhìn **hình dạng chuỗi**, không hiểu nghĩa. Mỗi mẫu là một giả định về dữ liệu; phải kiểm thử bằng chuỗi tự viết (task kiểm thử trong notebook, bảng `normalization_tests`).

---

## 3. Sáu bước: mỗi bước giải quyết gì

Ví dụ xuyên suốt, một câu mô phỏng review IMDB (tự viết):

```
Great film!<br /><br />Don't miss it. See http://imdb.com/x or mail me@yahoo.com. 8/10 #1 pick.
```

| Bước | Hàm | Nhìn thấy gì sau bước |
|---|---|---|
| 0 | (gốc) | `Great film!<br /><br />Don't miss it. See http://imdb.com/x or mail me@yahoo.com. 8/10 #1 pick.` |
| 1 | `lowercase` | `great film!<br /><br />don't miss it. see http://imdb.com/x or mail me@yahoo.com. 8/10 #1 pick.` |
| 2 | `remove_html` | `great film!   don't miss it. see http://imdb.com/x or mail me@yahoo.com. 8/10 #1 pick.` |
| 3 | `remove_urls` | `great film!   don't miss it. see  or mail . 8/10 #1 pick.` |
| 4 | `remove_mentions_hashtags` | không đổi (`#1` không phải hashtag, xem mục 4) |
| 5 | `remove_special_chars_numbers` | `great film   don't miss it  see  or mail   ratinghigh  pick ` |
| 6 | `normalize_whitespace` | `great film don't miss it see or mail ratinghigh pick` |

(Số khoảng trắng trong bảng là minh họa; điểm cần thấy là các bước để lại "lỗ" khoảng trắng, bước 6 dọn chúng.)

### Bước 1: chữ thường

Gộp `Movie`/`movie`/`MOVIE`. Có một lý do thứ tự quan trọng: các regex ở bước 2–5 viết với `[a-z]` (chỉ chữ thường). Nếu chưa hạ chữ thường, `<BR />` sẽ không khớp mẫu HTML. Làm bước 1 trước nên các mẫu sau chỉ cần một dạng.

Đánh đổi: mất dấu hiệu viết hoa (`AWFUL` nhấn mạnh). Chấp nhận vì từ vựng gọn hơn nhiều.

### Bước 2: bỏ thẻ HTML, thay bằng **một khoảng trắng**

Review IMDB chứa `<br />` ở 58.7% (xem [file 14](14_du-lieu-van-ban-va-do-dai.md), `br` lọt top-50). Thay thẻ bằng khoảng trắng chứ **không xóa thành chuỗi rỗng**, vì xóa sẽ làm hai từ dính nhau:

- `great<br />then` → xóa rỗng: `greatthen` (một từ mới, vô nghĩa).
- `great<br />then` → thay bằng cách: `great then` (đúng).

(Trong dữ liệu thật hay gặp `end.<br /><br />The`; ở đây dấu `.` cứu được vì bước 5 biến nó thành khoảng trắng, nhưng khi hai từ không có dấu câu giữa thì sẽ dính. Đồng thời, nếu chỉ tách bằng khoảng trắng như cách đo ở mục 7, `end.the` đã là một type lạ.)

**Vì sao regex HTML ngây thơ xóa nhầm.** Mẫu ngây thơ `<[^>]+>` nghĩa là "từ `<` đến `>` gần nhất". Trong train có review viết dạng `< $600 per screen ...`. Một câu mô phỏng (tự viết):

```
tickets cost < $600 per screen ... and the sequel > the original
```

Mẫu ngây thơ coi `< $600 per screen ... and the sequel >` là một "thẻ" và **xóa cả đoạn văn**. Mẫu của đồ án đòi `<` đi liền chữ cái hoặc `/`, nên `< $600` (sau `<` là khoảng trắng) không bị coi là thẻ. Bài học: regex tham lam xóa nhầm thì mất dữ liệu **âm thầm**, không báo lỗi.

Tại sao không dùng BeautifulSoup: đề chỉ cho phép một danh sách thư viện, không có nó; và HTML trong IMDB gần như chỉ là `<br />` (58.7% review), thẻ khác chỉ 0.05%.

### Bước 3: bỏ URL và email

URL (`http://...`, `www...`) là chuỗi dài, gần như **duy nhất** từng cái: mỗi cái là một type xuất hiện một lần (hapax, [file 15](15_tan-suat-tu.md)), chỉ làm V phình lên và không có nghĩa cảm xúc. Email (`\S+@\S+\.\S+`) cũng vậy. Plan gộp email vào bước này vì kiểm tra cho thấy `@` trong IMDB chủ yếu là email (mục 4).

URL chỉ 0.38% review nên bước này ảnh hưởng nhỏ.

### Bước 4: bỏ mention và hashtag

Mention (`@user`) và hashtag (`#great`) là đặc sản của mạng xã hội (Twitter). Review phim hầu như không có. Dự kiến bước này gần như không đổi gì; **chính điều đó là kết luận**: bước hợp với dữ liệu Twitter, không hợp với IMDB. Vẫn cài vì đề yêu cầu, và chứng minh bằng số (`docs_changed_rate` gần 0).

### Bước 5: bỏ ký tự đặc biệt và số (có điều kiện)

Đây là bước làm V giảm mạnh nhất, vì dấu câu dính vào từ (`movie.`, `movie!`, `movie,`) thành các type khác nhau khi tách theo khoảng trắng. Bước này có ba điều kiện (mục 4).

### Bước 6: chuẩn hóa khoảng trắng

Các bước trước để lại nhiều khoảng trắng liên tiếp (thẻ → cách, ký tự → cách). Bước 6 gộp mọi chuỗi khoảng trắng (cách, tab, xuống dòng) thành **một dấu cách** và cắt đầu cuối.

Hệ quả cần nhớ: `str.split()` mặc định đã coi nhiều khoảng trắng như một dấu phân cách. Nên bước 6 **không đổi số từ** (và không đổi V đo bằng `split()`), chỉ đổi **số ký tự**. Plan dự kiến điều này; nếu số thật xác nhận thì đó là lời giải thích cho một dòng "không đổi" trong bảng `normalization_impact`.

---

## 4. Bốn "điều kiện cụ thể" và cái giá khi thiếu chúng

Đề yêu cầu loại ký tự đặc biệt và số "với điều kiện cụ thể": không xóa mù quáng. Mỗi điều kiện dưới đây dựa trên một quan sát từ dữ liệu train.

| Điều kiện | Quan sát từ dữ liệu | Nếu không có nó thì mất gì |
|---|---|---|
| Đổi `x/10` thành token `ratinglow`/`ratingmid`/`ratinghigh` | 6.0% review có điểm `x/10`; điểm ≤ 4 có 560 `neg` / 10 `pos`, điểm ≥ 7 có 24 `neg` / 752 `pos` | Xóa số là xóa luôn tín hiệu cảm xúc mạnh nhất |
| Giữ `'` giữa hai chữ cái | 88% review có từ rút gọn (`don't`, `it's`) | `don't` thành `dont`: một từ lạ, không khớp stop words/tokenizer sau này, mất phủ định |
| `#1` không phải hashtag (hashtag đòi `#` + **chữ cái**) | `#` ở 0.67% review, chủ yếu là `#1`, `#2` ("số 1") | Bước 4 xóa mất "#1" như thể rác; thực ra là thông tin xếp hạng, và sẽ đi qua luật số ở bước 5 |
| `@` chủ yếu là email, mention đòi `@` **đầu token** + chữ cái | `@` ở 0.3% review, chủ yếu `@yahoo`, `@hotmail` và chữ che tục `f@ck` | Coi `f@ck` là mention thì xóa mất từ cảm xúc; để email lọt thì tạo type rác |

### 4.1 Điểm `x/10`

Cách làm: **trước** khi xóa số, thay mẫu `x/10` (x từ 0 đến 10, có thể có phần thập phân và khoảng trắng như `7.5/10`, `8 / 10`) bằng một trong ba token chữ:

- `x ≤ 4` → `ratinglow`
- `4 < x < 7` → `ratingmid`
- `x ≥ 7` → `ratinghigh`

Ví dụ: `8/10` → `ratinghigh`; `3.5 / 10` → `ratinglow`; `5/10` → `ratingmid`.

Token là **chữ**, nên sống sót qua bước xóa số. Ngưỡng 4 và 7 là quy ước cố định trên thang 10, đặt **trước** khi nhìn nhãn. Không chỉnh ngưỡng cho phân lớp tốt hơn: làm thế là học từ nhãn trên toàn train mà không có cross-validation (xem mục 6 và [file 01](01_chia-du-lieu.md)).

Cái giá của quy tắc: nén thông tin (7 và 10 đều là `ratinghigh`), và chỉ xử lý thang `/10`; điểm kiểu `4 stars` hay `B+` không được bắt.

### 4.2 Dấu nháy trong từ

Chỉ giữ `'` khi **nằm giữa hai chữ cái**: `don't`, `it's` giữ nguyên; `'quoted'` (nháy dùng làm ngoặc) mất hai dấu nháy, còn lại `quoted`. Quy tắc này phân biệt nháy là một phần của từ với nháy là dấu câu.

### 4.3 `#1` và `f@ck`

Đây là điều kiện về **độ chặt của regex**: mẫu hashtag/mention được viết chặt để chỉ bắt đúng thứ người ta gọi là hashtag/mention (xem lookbehind ở mục 2). Một mẫu lỏng (`#\w+`, `@\w+`) sẽ bắt `#1` và phần sau `@` của `f@ck`, là những thứ không phải hashtag hay mention.

### 4.4 Cái giá chấp nhận: bỏ `!` và `?`

Bước 5 xóa mọi ký tự còn lại, **kể cả `!` và `?`**. Biện minh bằng dữ liệu: `!` xuất hiện ở 35.3% review `neg` và 33.5% review `pos`, gần bằng nhau, nên xóa ít mất thông tin phân biệt lớp. Nhưng đây là **đánh đổi**, không phải điều hiển nhiên: `!` có thể mang cảm xúc ở cấp độ từng review, và mô hình sau này không còn thấy nó. Khi phân tích phải nêu rõ.

---

## 5. Thứ tự các bước quan trọng

Hoán đổi bước là cách dễ nhất làm pipeline sai mà **không báo lỗi**.

| Hoán đổi | Hậu quả |
|---|---|
| Xóa ký tự đặc biệt (bước 5) **trước** URL (bước 3) | `http://imdb.com/x` bị xé thành `http imdb com x`: regex URL không còn thấy `://` nên không khớp, và để lại 4 mảnh rác thành "từ" |
| Xóa số (bước 5) **trước** luật điểm | `8/10` thành ` / `, rồi `/` cũng thành khoảng trắng: mất điểm, không còn gì để đổi thành `ratinghigh` |
| Xóa ký tự đặc biệt **trước** HTML (bước 2) | `<br />` mất `<`, `>`, `/` còn lại `br` đứng như một từ thật (đúng cái ta muốn tránh: `br` lọt top-50) |
| Chữ thường **sau** các bước regex | Mẫu viết bằng `[a-z]` bỏ sót `<BR />`, `HTTP://...`, `@USER` |
| Gộp khoảng trắng **không ở cuối** | Các bước sau lại sinh thêm khoảng trắng thừa |

Nguyên tắc chung: **bước nhận diện cấu trúc** (HTML, URL, điểm) làm trước **bước xóa tổng quát** (ký tự đặc biệt, số); bước dọn dẹp khoảng trắng làm cuối. Đó cũng là thứ tự đề bài liệt kê.

---

## 6. Hàm thuần, không `fit`: vì sao áp cho test không gây rò rỉ

### Vấn đề đặt ra

Ở phần bảng, ta luôn nhắc: scaler, imputer, encoder **chỉ `fit` trên train**, nếu không là rò rỉ dữ liệu ([file 01](01_chia-du-lieu.md), [file 13](13_pipeline-tong-ket.md)). Vậy pipeline văn bản có cần quy tắc đó không?

### Câu trả lời

Không, vì sáu hàm **không học gì từ dữ liệu**. So sánh:

| | `StandardScaler` (phần bảng) | `lowercase`, `remove_html`... (phần văn bản) |
|---|---|---|
| Có tham số học từ dữ liệu? | Có: trung bình và độ lệch chuẩn của cột | Không: quy tắc viết sẵn |
| Kết quả cho một bản ghi phụ thuộc bản ghi khác? | Có (qua mean, std của train) | Không: mỗi review biến đổi một mình |
| Cần `fit` trên train? | Bắt buộc | Không có `fit` |
| Áp cho test có rò rỉ không? | Chỉ khi `fit` trên test/cả hai | Không |

Vì vậy plan áp `normalize_text` cho **cả train và test** như nhau, lưu vào cột `text_norm`.

### Hai chỗ vẫn phải cẩn thận

1. **Quyết định** (chọn ngưỡng 4/7, chọn giữ `'`, chọn bỏ `!`) không được lấy từ test. Mọi số đo để ra quyết định chỉ tính trên train. Ngưỡng điểm cố định theo quy ước, không chỉnh theo nhãn.
2. Về sau, những thứ **có học từ dữ liệu** (tập từ vựng, stop words tự tính, TF-IDF) sẽ quay lại quy tắc "chỉ `fit` trên train". Chuẩn hóa chỉ là ngoại lệ vì nó là quy tắc cố định.

---

## 7. Đo tác động của từng bước

### Vấn đề đặt ra

Đề yêu cầu: "với mỗi bước, báo cáo tỉ lệ từ vựng thay đổi và tác động đến phân phối độ dài văn bản". Tức là không chỉ so gốc với cuối, mà đo **từng bước**.

### Cách đo

Áp **cộng dồn**: văn bản sau bước $k$ là đầu vào bước $k+1$. Sau mỗi bước, trên train, đo:

**(a) Tỉ lệ từ vựng thay đổi.**

$$\text{vocab\_change\_rate}_k = \frac{V_{k-1} - V_k}{V_{k-1}}$$

- $V_k$: số type (từ phân biệt) sau bước $k$ ($V_0$ là văn bản gốc).
- Tử số: số type giảm đi so với bước trước. Mẫu số: số type trước đó. Kết quả là tỉ lệ giảm (0.4 nghĩa là V giảm 40%).
- Tỉ lệ **cộng dồn** `vocab_change_cum` $= (V_0 - V_k)/V_0$, so với văn bản gốc.

**Ví dụ tính tay** (số giả định). Corpus gồm 3 review: `Great movie.` / `great Movie!` / `The movie`. Tách theo khoảng trắng:

| Giai đoạn | Tập type | $V$ | Giảm so với bước trước | Giảm cộng dồn |
|---|---|---|---|---|
| Gốc | Great, movie., great, Movie!, The, movie | 6 | | |
| Sau chữ thường | great, movie., movie!, the, movie | 5 | (6−5)/6 ≈ 16.7% | 16.7% |
| Sau bỏ ký tự đặc biệt | great, movie, the | 3 | (5−3)/5 = 40% | (6−3)/6 = 50% |

Dòng cuối cho thấy một sự thật: tỉ lệ từng bước dùng **mẫu số của bước trước**, còn cộng dồn dùng **mẫu số gốc**; hai con số khác nhau, đừng cộng các tỉ lệ từng bước.

**(b) % review bị bước đó thay đổi** (`docs_changed_rate`): chia số review mà văn bản sau khác văn bản trước cho tổng. Số này cho biết bước nào **thật sự có tác dụng**: bước 4 dự kiến gần 0%, bước 2 khoảng 58.7% (chính là tỉ lệ có `<br />`).

**(c) Phân phối độ dài.** Số từ `len(text.split())` và số ký tự: mean, median, và hình boxplot/violin cho **từng giai đoạn** (gốc + 6 bước = 7 giai đoạn), trục log (vì phân phối độ dài lệch phải, xem [file 14](14_du-lieu-van-ban-va-do-dai.md)).

**(d) KS hai mẫu** giữa phân phối số từ trước và sau mỗi bước. D là khoảng cách lớn nhất giữa hai ECDF ([file 07](07_ngoai-lai.md)): D gần 0 nghĩa là phân phối gần như không đổi, D càng lớn thì thay đổi càng nhiều.

### Vì sao đo từ vựng bằng `split()` chứ không dùng regex của bước 11

Regex tách từ của [file 14](14_du-lieu-van-ban-va-do-dai.md) vốn đã **bỏ dấu câu và chuyển chữ thường**. Nếu đo V bằng nó, thì bước 1 (chữ thường) và bước 5 (bỏ ký tự) **tự nhiên không đổi V**, vì regex đã làm hộ trước rồi: ta sẽ kết luận sai là hai bước vô dụng. `str.split()` chỉ cắt theo khoảng trắng, giữ nguyên dấu câu và chữ hoa, nên **lộ ra** tác dụng của từng bước. Phép đo phải phân biệt được tác dụng của đối tượng cần đo.

### Hạn chế của KS ở đây: mẫu ghép cặp

KS hai mẫu giả định hai mẫu **độc lập**. Nhưng "số từ trước" và "số từ sau" là cùng 24 904 review đo hai lần (mẫu ghép cặp). Hệ quả:

- D vẫn đo được **độ lớn** thay đổi của phân phối, nên dùng để so các bước với nhau.
- p-value **không đáng tin theo nghĩa kiểm định**: nó đánh giá như thể là hai nhóm review khác nhau. Với n lớn, p-value cũng sẽ rất nhỏ cho thay đổi nhỏ (xem lại ý "đọc p-value cùng độ lớn hiệu ứng" ở [file 14](14_du-lieu-van-ban-va-do-dai.md)). Vì vậy plan dùng D là chính, p-value chỉ để tham khảo.

Cách đọc đúng: bước có D ≈ 0 thì không đổi phân phối số từ; bước có D lớn thì đổi rõ (dự kiến bước 2 và 5: một bước bỏ token `br`, một bước tách/xóa token).

### Kiểm tra cuối

Sau bước 6, notebook kiểm tra hai điều trong `final_checks`: ký tự `<` không còn trong train, và `br` không còn trong top-50. Đây là cách tự kiểm: nếu bước 2 sai, `br` vẫn còn đó.

---

## 8. Ưu và nhược điểm của pipeline này

| Ưu | Nhược |
|---|---|
| Quy tắc rõ, từng bước đo được | Mất thông tin: chữ hoa, `!`, `?`, số ngoài thang `/10` |
| Không `fit` nên không rò rỉ | Regex chỉ bắt được hình dạng đã nghĩ tới (`4 stars` không bắt được; `2nd` thành `nd`) |
| Giữ được tín hiệu điểm `x/10` và phủ định `don't` | Ngưỡng 4/7 là quy ước, không tối ưu cho dữ liệu |
| Bước 4 vô dụng với IMDB nhưng có số chứng minh | Bước 4 viết cho Twitter, không đóng góp ở đây |

---

## 9. Câu hỏi vấn đáp có thể gặp

**Hỏi: Vì sao thay thẻ HTML bằng một khoảng trắng chứ không xóa hẳn?**
Xóa hẳn làm hai từ liền nhau dính lại: `great<br />then` thành `greatthen`, một type lạ. Thay bằng khoảng trắng giữ ranh giới, các khoảng trắng thừa sẽ được bước 6 gộp.

**Hỏi: Vì sao không xóa hết chữ số mà phải giữ điểm `x/10`?**
Điểm là tín hiệu cảm xúc mạnh nhất: điểm ≤ 4 có 560 review `neg` so với 10 `pos`, điểm ≥ 7 có 24 `neg` so với 752 `pos`. Nên trước khi xóa số, đổi `x/10` thành token chữ `ratinglow`/`ratingmid`/`ratinghigh`. Ngưỡng 4 và 7 cố định theo quy ước thang 10, không chỉnh theo nhãn để tránh học từ nhãn không kiểm chứng.

**Hỏi: Pipeline này có cần `fit` trên train không? Áp lên test có rò rỉ không?**
Không cần, vì sáu hàm là quy tắc cố định, không học tham số từ dữ liệu, và mỗi review biến đổi độc lập với review khác. Áp cho test không gây rò rỉ. Quy tắc `fit` chỉ trên train sẽ quay lại với các bước có học (từ vựng, TF-IDF).

**Hỏi: Bước mention/hashtag gần như không đổi gì trên IMDB, vậy sao vẫn làm?**
Đề yêu cầu, và kết quả "không đổi" là phát hiện có giá trị: `@` trong IMDB chủ yếu là email hoặc chữ che tục (`f@ck`), `#` chủ yếu là `#1`. Bước này viết cho dữ liệu mạng xã hội. Ta chứng minh bằng số (`docs_changed_rate` gần 0) thay vì chỉ khẳng định.

**Hỏi: Vì sao đo từ vựng bằng `split()` mà không dùng regex tách từ ở chương 4?**
Regex của chương 4 đã bỏ dấu câu và hạ chữ thường, nên che mất tác dụng của bước 1 và 5. `split()` giữ nguyên chúng nên mỗi bước hiện đúng tác dụng của mình.

**Hỏi: KS hai mẫu ở đây có hạn chế gì?**
Hai mẫu là cùng các review trước và sau biến đổi (ghép cặp), không độc lập như KS giả định. Nên D dùng để đo độ lớn thay đổi, p-value chỉ tham khảo.
