# 07. Ngoại lai (outlier)

Tài liệu cho [bước 04](../plans/04_ngoai-lai.md). Số liệu lấy từ [book/02_preprocessing_tabular.ipynb](../../book/02_preprocessing_tabular.ipynb), tính trên **train** (n = 39073, xem [file 01](01_chia-du-lieu.md)).

Câu hỏi của file: **dòng nào trong dữ liệu bất thường, các cách phát hiện có đồng ý với nhau không, và nên làm gì với chúng?**

Kiến thức nền cần có: IQR, phân vị, skewness, zero-inflated, z-score ở [file 02](02_kiem-dinh-phan-phoi-chuan.md); Mann-Whitney U ở [file 05](05_kiem-dinh-co-che-thieu.md); khoảng cách Euclid, k-NN, chuẩn hóa z-score ở [file 06](06_dien-khuyet.md); `fit` chỉ trên train ở [file 01](01_chia-du-lieu.md).

Thứ tự đọc: ngoại lai là gì → IQR và Z-score → Isolation Forest → LOF → DBSCAN → Jaccard → KS → xử lý.

**Về số liệu.** Mỗi phương pháp có hai loại ví dụ: **ví dụ nhỏ tính tay** để hiểu cách làm, và **số thật trên Adult** lấy từ phần "## 2. Ngoại lai" của notebook (đã chạy xong). Mục 10 gom kết quả thật thành một bảng để ôn.

---

## 1. Ngoại lai là gì

### Vấn đề đặt ra

**Ngoại lai** (outlier) là điểm dữ liệu khác hẳn phần còn lại. Nó có thể kéo lệch trung bình, độ lệch chuẩn, đường hồi quy, và làm các phương pháp dựa trên khoảng cách (k-NN, DBSCAN) hoạt động sai. Nhưng xóa nhầm ngoại lai cũng tai hại, vì có ngoại lai là **tín hiệu thật**.

### Hai điều cần phân biệt

**Ngoại lai không đồng nghĩa với lỗi.** Có hai loại nguyên nhân:

| Loại | Ví dụ | Nên làm gì |
|---|---|---|
| Lỗi nhập hoặc đo | Tuổi = 200 | Sửa hoặc loại |
| Giá trị thật nhưng hiếm | Một người có `capital-gain` = 99999 | Thường nên giữ, vì mô hình cần thấy cả trường hợp hiếm |

Phát hiện chỉ trả lời "điểm này hiếm". Quyết định "xóa hay giữ" là bước riêng (mục 9).

**Ngoại lai đơn biến và đa biến:**

- **Đơn biến**: giá trị của **một cột** quá xa phần còn lại. IQR và Z-score tìm loại này, mỗi cột một lần.
- **Đa biến**: từng giá trị riêng lẻ bình thường, nhưng **tổ hợp** thì hiếm. Ví dụ: một người 17 tuổi có `education-num` = 16 (bằng tiến sĩ). Tuổi 17 phổ biến, `education-num` = 16 cũng có thật, nhưng hai điều cùng lúc gần như không xảy ra. Nhìn từng cột riêng sẽ không thấy. Isolation Forest, LOF, DBSCAN tìm loại này.

Cả năm phương pháp trong file là **không giám sát** (unsupervised): chúng không dùng nhãn `income`. Nhãn chỉ được dùng ở mục 9 để *xem* các ngoại lai thuộc nhóm nào, không dùng để phát hiện.

---

## 2. IQR và Z-score

### Vấn đề đặt ra

Cần quy tắc nhanh, theo từng cột, để gắn cờ giá trị quá xa. Hai quy tắc phổ biến nhất.

### Nó làm gì

**Quy tắc IQR** (xem IQR ở [file 02](02_kiem-dinh-phan-phoi-chuan.md)). Gọi Q1, Q3 là phân vị 25% và 75%, IQR = Q3 − Q1:

```
ngưỡng dưới = Q1 − 1.5 · IQR
ngưỡng trên = Q3 + 1.5 · IQR
```

Giá trị nằm ngoài [ngưỡng dưới, ngưỡng trên] bị gắn cờ. Hệ số 1.5 là quy ước. Với dữ liệu chuẩn, quy tắc này gắn cờ khoảng 0.7% giá trị.

**Quy tắc Z-score** (xem điểm z ở [file 02](02_kiem-dinh-phan-phoi-chuan.md)):

```
z = (x − mean) / std        gắn cờ nếu |z| > 3
```

- mean, std: trung bình và độ lệch chuẩn của cột.
- Ngưỡng 3 lấy từ quy tắc 68-95-99.7: với dữ liệu chuẩn, chỉ khoảng 0.3% giá trị nằm ngoài ±3σ.

**Từ cột lên dòng.** Mỗi cột cho một cờ, nên ta gom lại: **một dòng là ngoại lai nếu ít nhất một cột bị gắn cờ**. Hệ quả: càng nhiều cột, tỉ lệ dòng bị gắn cờ càng cao. Trên Adult, tổng tỉ lệ từng cột của IQR là 0.44 + 2.92 + 3.73 + 8.16 + 4.64 + 27.64 = 47.53%, còn tỉ lệ **dòng** là 41.39% (nhỏ hơn tổng vì một dòng có thể bị cờ ở nhiều cột). Với Z-score, tổng 8.67% và tỉ lệ dòng 8.41%.

### Ví dụ tính tay

Cột `[1, 2, 3, 4, 100]`.

- **IQR**: Q1 = 2, Q3 = 4, IQR = 2. Ngưỡng: 2 − 3 = −1 và 4 + 3 = 7. Giá trị 100 > 7, bị gắn cờ. Đúng như mong đợi.
- **Z-score**: mean = 22, độ lệch chuẩn mẫu ≈ 43.62. z của 100 là (100 − 22) / 43.62 ≈ **1.79**, nhỏ hơn 3, **không** bị gắn cờ.

Vì sao Z-score hụt? Chính ngoại lai kéo mean và std lên, nên chính nó trông không còn quá xa (hiệu ứng **che khuất**, masking). Với n điểm và std mẫu, |z| lớn nhất có thể đạt là (n − 1)/√n. Với n = 5 chỉ là 1.79, nên ngưỡng 3 không bao giờ đạt được. Với n = 39073 hạn chế này gần như không có, nhưng ý chính còn đó: mean và std **không bền** với ngoại lai, còn Q1 và Q3 thì bền hơn.

### Ưu và nhược điểm trên Adult

| | IQR | Z-score |
|---|---|---|
| Giả định | Không cần phân phối chuẩn | Ngầm giả định gần chuẩn (ngưỡng 3 lấy từ phân phối chuẩn) |
| Nhạy với ngoại lai khi tính ngưỡng | Ít (dùng phân vị) | Nhiều (dùng mean, std) |
| Dữ liệu lệch | Ngưỡng đối xứng quanh Q1, Q3, đuôi dài vẫn bị gắn cờ nhiều | Tương tự |
| Tỉ lệ dòng bị gắn cờ trên Adult | 41.39% | 8.41% |

Tỉ lệ 41.39% nghĩa là gần một nửa dữ liệu là "ngoại lai", điều vô lý. Hai nguyên nhân, đều đã thấy trong notebook:

**(a) Cột dồn tại 0 (zero-inflated).** `capital-gain` và `capital-loss` có Q1 = Q3 = 0 và chỉ 8.16% và 4.64% dòng khác 0. Khi Q1 = Q3 thì IQR = 0, ngưỡng dưới và trên đều bằng 0. **Mọi giá trị khác 0 đều bị gắn cờ.** Đó chính là lý do IQR của `capital-gain` là 8.16% (đúng bằng tỉ lệ khác 0). Với Z-score, `capital-loss` bị gắn 4.51% trong khi khác 0 chỉ 4.64%: mean gần 0 và std nhỏ nên hầu hết giá trị khác 0 (cỡ 1900) đều vượt 3 std.

Cách xử lý: tính ngưỡng **chỉ trên phần khác 0**. Trên toàn bộ dòng, `capital-gain` từ 8.16% (IQR) còn 0.48%, `capital-loss` từ 4.64% còn 0.31%. Khi đó (trên 3190 dòng `capital-gain` khác 0): IQR gắn cờ 5.86% (xấp xỉ 187 dòng), Z-score gắn cờ 5.67% (181 dòng). Con số 181 trùng đúng số dòng có `capital-gain` = 99999 (181 dòng). Giá trị 99999 là cực trị rõ nhất; nhiều khả năng đây là giá trị "trần" quy ước của dữ liệu (top-coding) hơn là số tiền thật. Đây là phỏng đoán từ dữ liệu, không kiểm chứng được trong dự án.

**(b) Dữ liệu dồn đỉnh.** `hours-per-week` có 46.50% dòng bằng đúng 40 ([file 02](02_kiem-dinh-phan-phoi-chuan.md)). Số thật: Q1 = 40, Q3 = 45, IQR = 5, nên ngưỡng là 40 − 7.5 = **32.5** và 45 + 7.5 = **52.5**. Người làm 30 giờ (bán thời gian) hay 55 giờ đều ngoài khoảng đó và bị gắn cờ, dù hoàn toàn bình thường. Kết quả: 27.64% dòng bị IQR gắn cờ ở cột này, trong khi Z-score (std lớn hơn) chỉ gắn 1.43%.

**Sau khi điều chỉnh.** Notebook báo cáo ba mức cho IQR và hai mức cho Z-score:

| Phiên bản | IQR | Z-score |
|---|---|---|
| Máy móc, ngưỡng tính trên cả cột | 41.39% | 8.41% |
| Tính `capital-*` trên phần khác 0 | 32.91% | 3.97% |
| Như trên và **bỏ** `hours-per-week` khỏi IQR (bản dùng cho các bước sau) | **7.57%** (2957 dòng) | 3.97% (1551 dòng) |

Việc bỏ `hours-per-week` khỏi IQR là một lựa chọn, không phải quy tắc chung: ta thấy IQR không hợp với cột dồn đỉnh nên không áp máy móc. Z-score vẫn giữ cột này.

Bài học: IQR đo "xa so với phần giữa", và khi phần giữa quá chặt thì mọi thứ đều xa. **Ngoại lai theo quy tắc thống kê chưa chắc là bất thường theo nghĩa thực tế.**

### Câu hỏi vấn đáp

**Vì sao IQR gắn cờ tới 41.39% dòng trên Adult?**
Hai nguyên nhân: (1) `capital-gain`, `capital-loss` có IQR = 0 nên mọi giá trị khác 0 bị gắn cờ; (2) `hours-per-week` dồn 46.50% ở đúng 40 nên IQR rất hẹp, gắn cờ 27.64%. Cộng với việc "một dòng bị gắn cờ nếu bất kỳ cột nào bị cờ".

**Khi nào Z-score không đáng tin?**
Khi dữ liệu lệch mạnh hoặc có ngoại lai lớn, vì mean và std tự bị ngoại lai kéo. Ví dụ `[1, 2, 3, 4, 100]` cho z của 100 chỉ 1.79.

**IQR hay Z-score tốt hơn?**
Không có cái nào luôn tốt hơn. IQR bền hơn với ngoại lai, không đòi hỏi chuẩn. Z-score đơn giản nhưng dựa vào mean và std. Trên Adult cả hai đều gặp khó vì cột zero-inflated và dồn đỉnh.

---

## 3. Chuẩn bị cho ba phương pháp đa biến

Isolation Forest, LOF, DBSCAN trong notebook chạy trên **6 cột số cùng lúc**. Trước đó 6 cột được chuẩn hóa z-score (scaler fit trên train, xem [file 06](06_dien-khuyet.md)).

Vì sao cần? LOF và DBSCAN đo **khoảng cách Euclid** giữa các dòng. Nếu không chuẩn hóa, `fnlwgt` (cỡ hàng trăm nghìn) áp đảo `age` (cỡ vài chục), và khoảng cách gần như chỉ phản ánh `fnlwgt`. Sau chuẩn hóa mỗi cột có std = 1 nên đóng góp ngang nhau. Isolation Forest chọn ngưỡng cắt ngẫu nhiên trong từng cột nên không nhạy với thang đo, nhưng dùng chung ma trận cho cả ba phương pháp giúp so sánh công bằng.

---

## 4. Isolation Forest (IF)

### Vấn đề đặt ra

IQR và Z-score chỉ nhìn từng cột. Ta cần cách tìm điểm bất thường **theo tổ hợp cột**, và không phải chọn ngưỡng cho từng cột.

### Nó làm gì

Ý tưởng: **điểm bất thường dễ bị cô lập**. Hình dung một đám đông và một người đứng xa một mình: chỉ vài nhát kẻ vạch là tách người đó ra, còn người trong đám đông phải kẻ nhiều nhát.

Một **cây cô lập** (isolation tree) được dựng ngẫu nhiên:

1. Chọn ngẫu nhiên một cột.
2. Chọn ngẫu nhiên một ngưỡng cắt giữa giá trị nhỏ nhất và lớn nhất của cột đó (trong nhóm điểm hiện có).
3. Chia nhóm thành hai phần theo ngưỡng. Lặp lại trên từng phần cho tới khi mỗi điểm nằm riêng một mình (hoặc chạm độ sâu tối đa).

**Độ dài đường đi** h(x) của điểm x là số lần cắt cần để cô lập nó. Một cây thì quá ngẫu nhiên, nên dựng cả **rừng** (mặc định 100 cây, mỗi cây dựng trên một mẫu con tối đa 256 điểm) rồi lấy trung bình E[h(x)].

Chuyển thành điểm bất thường:

```
s(x) = 2^( − E[h(x)] / c(n) )
c(n) = 2·(ln(n−1) + 0.5772) − 2(n−1)/n
```

- n: kích thước mẫu con dùng để dựng mỗi cây (256).
- c(n): độ dài đường đi trung bình **kỳ vọng** của một điểm trong cây ngẫu nhiên cỡ n, dùng để chuẩn hóa. Với n = 256, c ≈ 10.2.
- s(x) gần 1: đường đi ngắn, **bất thường**. s gần 0.5: điểm bình thường. s nhỏ hơn 0.5 nhiều: rất "sâu" trong đám đông.

Ví dụ số: E[h] = 4 cho s = 2^(−4/10.2) ≈ 0.76 (nghi ngờ); E[h] = 10 cho s ≈ 0.51 (bình thường).

**Tham số `contamination`**: tỉ lệ dòng ta muốn gắn cờ. Mô hình tính điểm s cho mọi dòng, rồi lấy ngưỡng sao cho **đúng tỉ lệ đó** các dòng có điểm cao nhất bị gắn cờ. Hai hệ quả quan trọng:

- Tỉ lệ gắn cờ **xấp xỉ bằng contamination do cách đặt ngưỡng**, không phải kết quả tìm ra. Contamination không phải ước lượng "thực sự có bao nhiêu ngoại lai", mà là ta chọn gắn cờ bao nhiêu.
- Cùng `random_state`, ba mức contamination dùng **chung một rừng cây**, chỉ khác ngưỡng cắt. Vì thế tập gắn cờ ở 0.01 nằm trọn trong tập ở 0.05, và tập ở 0.05 nằm trong tập ở 0.1 (xem mục 7: ma trận Jaccard sẽ cho giá trị khoảng 0.2, 0.5, 0.1).

### Kết quả thật trên Adult

| contamination | Số dòng gắn cờ | Tỉ lệ thực |
|---|---|---|
| 0.01 | 391 | 1.001% |
| 0.05 | 1954 | 5.001% |
| 0.10 | 3908 | 10.002% |

Đúng như giải thích: tỉ lệ ≈ contamination do cách đặt ngưỡng. Các dòng IF gắn cờ ở mức 1% có `capital-gain` lệch trung bình 6.56 độ lệch chuẩn (toàn tập: 0.26), và 46.0% trong đó có `capital-gain` = 99999. Tăng contamination thì tập mở rộng sang các dòng ít cực đoan hơn. Tức IF trên Adult chủ yếu bắt các dòng có **giá trị cực đoan ở một hay vài cột**, nhất là hai cột vốn.

### Ví dụ tính tay (một cột)

Cột `[1, 2, 3, 4, 100]`. Chọn ngưỡng ngẫu nhiên trong [1, 100], giả sử ngưỡng 37: nhóm trái `{1, 2, 3, 4}`, nhóm phải `{100}`. **Chỉ một nhát cắt đã cô lập 100.** Muốn cô lập 3, cần thêm nhiều nhát nữa, vì 4 điểm 1 đến 4 nằm sát nhau trong khoảng nhỏ so với phạm vi 1 đến 100 mà ngưỡng được rút từ đó. Trung bình trên nhiều cây, đường đi của 100 ngắn hơn rõ rệt.

Với hai cột, ví dụ (17 tuổi, `education-num` 16): để tách người này cần cắt đúng vào vùng hẹp ở cả hai cột, nhưng vùng đó gần như không có điểm khác nên chỉ cần ít nhát. Tuổi 17 hay `education-num` 16 riêng lẻ không hiếm, nhưng tổ hợp thì nằm ở góc trống của không gian.

### Ưu và nhược điểm

| | |
|---|---|
| **Ưu** | Bắt được ngoại lai đa biến. Nhanh, chạy được trên dữ liệu lớn. Không cần chuẩn hóa nghiêm ngặt, không giả định phân phối. |
| **Nhược** | Phải chọn `contamination` (một tham số tùy ý). Kết quả có yếu tố ngẫu nhiên (đặt `random_state`). Cột có ít giá trị phân biệt (như `education-num`, 16 mức) cho ngưỡng cắt ít lựa chọn. Không giải thích được "vì sao" một dòng bất thường như IQR. |

### So sánh với IQR và Z-score

| Tiêu chí | IQR / Z-score | Isolation Forest |
|---|---|---|
| Nhìn | Từng cột riêng | Nhiều cột cùng lúc |
| Bắt tổ hợp bất thường | Không | Có |
| Giả định phân phối | Z-score cần gần chuẩn, IQR không | Không |
| Tham số | Hệ số 1.5, ngưỡng 3 (quy ước) | `contamination` (do ta chọn tỉ lệ gắn cờ) |
| Giải thích kết quả | Dễ: "x vượt ngưỡng cột này" | Khó hơn: "điểm bất thường cao" |
| Tỉ lệ gắn cờ | Do dữ liệu quyết định (41.39%, 8.41%) | Do ta quyết định (≈ contamination) |

Điểm cuối cùng là khác biệt quan trọng: IQR và Z-score **cho ra** tỉ lệ ngoại lai, còn IF **nhận vào** tỉ lệ đó.

### Câu hỏi vấn đáp

**Vì sao điểm bất thường có đường đi ngắn trong Isolation Forest?**
Vì nó nằm xa hoặc ở vùng thưa, nên một ngưỡng cắt ngẫu nhiên có xác suất cao tách nó khỏi phần còn lại ngay. Điểm trong đám đông phải cắt nhiều lần mới đứng riêng.

**Đặt `contamination` = 0.05 có nghĩa là 5% dữ liệu thật sự là ngoại lai không?**
Không. Nó chỉ yêu cầu mô hình gắn cờ 5% dòng có điểm bất thường cao nhất. Tỉ lệ gắn cờ ≈ 5% do cách đặt ngưỡng, không phải kết luận từ dữ liệu.

**IF khác IQR ở điểm nào?**
IQR xét từng cột riêng và dùng ngưỡng cố định; IF xét tổ hợp cột và xếp hạng mọi dòng theo mức bất thường, rồi ta cắt ở một tỉ lệ.

---

## 5. LOF (Local Outlier Factor)

### Vấn đề đặt ra

IF coi một điểm là bất thường nếu nó dễ bị cô lập **so với toàn bộ dữ liệu**. Nhưng dữ liệu thường có vùng dày và vùng thưa. Một điểm cách láng giềng 3 đơn vị có thể bình thường trong vùng thưa, nhưng bất thường nếu cả vùng quanh nó chỉ cách nhau 0.3. Cần một thước đo **cục bộ**: so mật độ của một điểm với mật độ của chính láng giềng nó.

### Nó làm gì

Cho `n_neighbors` = k. Với mỗi điểm p:

1. **k-distance(p)**: khoảng cách từ p tới láng giềng thứ k gần nhất.
2. **Reachability distance** (khoảng cách tiếp cận) từ p tới láng giềng o:
   `reach(p, o) = max( k-distance(o), d(p, o) )`
   Ý: nếu p rất gần o thì ta không dùng khoảng cách nhỏ đó, mà dùng ít nhất k-distance của o. Việc này làm số đo ổn định hơn khi các điểm sát nhau.
3. **Mật độ tiếp cận cục bộ** lrd (local reachability density): nghịch đảo của trung bình reach(p, o) trên k láng giềng. Điểm có láng giềng ở xa → trung bình reach lớn → lrd nhỏ (vùng thưa).
4. **LOF**: so mật độ của láng giềng với mật độ của p:

```
LOF(p) = ( trung bình lrd(o) của các láng giềng o ) / lrd(p)
```

- LOF ≈ 1: mật độ của p tương đương láng giềng, bình thường.
- LOF ≫ 1: p thưa hơn hẳn láng giềng, **ngoại lai cục bộ**.

### Ví dụ tính tay

Năm điểm trên một đường thẳng: 0, 1, 2, 3, 10. Chọn k = 2.

| Điểm | Hai láng giềng gần nhất | k-distance |
|---|---|---|
| 0 | 1, 2 | 2 |
| 1 | 0, 2 | 1 |
| 2 | 1, 3 | 1 |
| 3 | 2, 1 | 2 |
| 10 | 3, 2 | 8 |

Tính reach rồi lrd. Điểm 0: reach(0, 1) = max(1, 1) = 1; reach(0, 2) = max(1, 2) = 2; trung bình 1.5, lrd = 1/1.5 ≈ 0.667. Các điểm 1, 2, 3 tính tương tự đều cho trung bình 1.5, lrd ≈ 0.667. Điểm 10: reach(10, 3) = max(2, 7) = 7; reach(10, 2) = max(1, 8) = 8; trung bình 7.5, lrd = 1/7.5 ≈ 0.133.

LOF:

- Điểm 0: láng giềng 1 và 2 đều có lrd 0.667, nên LOF = 0.667 / 0.667 = **1**. Điểm 1, 2, 3 cũng bằng 1.
- Điểm 10: láng giềng 3 và 2 có lrd 0.667, nên LOF = 0.667 / 0.133 = **5**.

Điểm 10 có mật độ chỉ bằng 1/5 mật độ của láng giềng. Nó là ngoại lai, còn bốn điểm kia bình thường.

**Ý nghĩa của "cục bộ".** Thêm một đám thứ hai, rất thưa, ở xa (ví dụ 100, 120, 140, 160). Khoảng cách giữa các điểm trong đám đó là 20, lớn hơn nhiều so với khoảng cách 1 ở đám đầu, nhưng LOF của chúng vẫn gần 1 vì chúng so với **láng giềng cùng đám** có mật độ tương tự. Một phương pháp toàn cục (như IF dựa trên độ dễ cô lập) có thể coi cả đám thưa là bất thường.

### Ưu và nhược điểm

| | |
|---|---|
| **Ưu** | Phát hiện điểm bất thường **so với vùng quanh nó**, hợp với dữ liệu có nhiều vùng mật độ khác nhau. Cho điểm liên tục (LOF) chứ không chỉ nhãn có/không. |
| **Nhược** | Phải chọn `n_neighbors` và kết quả thay đổi theo nó. Cần tính khoảng cách giữa nhiều cặp điểm (chậm hơn IF khi dữ liệu lớn). Nhạy với **điểm trùng lặp**. Nhạy với thang đo (phải chuẩn hóa). |

**Điểm trùng lặp.** Nếu có hơn k dòng giống hệt nhau thì khoảng cách giữa chúng bằng 0, reach bằng 0, lrd thành vô cực, và `scikit-learn` cảnh báo. Dữ liệu số rời rạc của Adult có trùng lặp, nhưng **chưa đủ nặng để gây cảnh báo**: trên ma trận đã chuẩn hóa có 316 dòng trùng trên 39073 dòng, và nhóm trùng lớn nhất chỉ có 3 dòng, nhỏ hơn mọi k đã thử (10, 20, 50). Vì vậy notebook không phát cảnh báo nào. Cảnh báo chỉ xuất hiện nếu có nhóm trùng lớn hơn k.

**Cách `scikit-learn` gắn cờ.** Ngoài `n_neighbors`, LOF cần một ngưỡng. Notebook dùng `contamination="auto"` (mặc định): gắn cờ điểm có LOF lớn hơn khoảng 1.5, nên tỉ lệ gắn cờ **do dữ liệu quyết định** và thay đổi theo `n_neighbors`. Nếu đặt `contamination` là một số thì giống IF: gắn cờ đúng tỉ lệ đó.

**Kết quả thật trên Adult:**

| n_neighbors | Số dòng gắn cờ | Tỉ lệ |
|---|---|---|
| 10 | 1742 | 4.458% |
| 20 | 1612 | 4.126% |
| 50 | 1480 | 3.788% |

k càng lớn, mật độ ước lượng trên vùng càng rộng và ít dao động, nên càng ít điểm bị coi là chênh so với láng giềng.

**LOF bắt loại dòng khác hẳn các phương pháp trước.** Các dòng LOF-10 gắn cờ có `capital-gain` lệch trung bình 0.29 độ lệch chuẩn (toàn tập: 0.26), chỉ 0.2% có `capital-gain` = 99999, và **81.1% không có cột nào lệch quá 2 độ lệch chuẩn** (toàn tập: 79.2%). Nghĩa là về từng cột, các dòng này trông bình thường như dòng thường; chúng chỉ bất thường **so với láng giềng của chúng** (vùng thưa cục bộ). Đây là ngoại lai đa biến theo nghĩa cục bộ, đúng loại mà IQR và Z-score không thấy.

**Chọn `n_neighbors`.** Nhỏ (10): nhạy với biến động cục bộ, có thể gắn cờ cả cụm nhỏ lẻ. Lớn (50): "nhìn" vùng rộng hơn, mượt hơn, nhưng có thể bỏ sót ngoại lai nhỏ. Quy tắc chung là phải lớn hơn số dòng trùng lặp và cỡ nhỏ nhất của một cụm muốn coi là bình thường.

### So sánh với Isolation Forest

| Tiêu chí | Isolation Forest | LOF |
|---|---|---|
| Khái niệm "bất thường" | Dễ bị cô lập (toàn cục) | Mật độ thấp hơn láng giềng (cục bộ) |
| Dùng khoảng cách | Không | Có (phải chuẩn hóa) |
| Tham số chính | `contamination` | `n_neighbors` |
| Tốc độ trên dữ liệu lớn | Nhanh | Chậm hơn (tìm láng giềng cho mọi điểm) |
| Dữ liệu có nhiều vùng mật độ khác nhau | Có thể gắn cờ cả vùng thưa | Xử lý tốt hơn |
| Điểm trùng lặp | Ít ảnh hưởng | Gây cảnh báo, sai số |

### Câu hỏi vấn đáp

**Điểm LOF = 1 và LOF = 5 nghĩa là gì?**
LOF = 1: mật độ quanh điểm bằng mật độ quanh láng giềng, bình thường. LOF = 5: mật độ của điểm chỉ khoảng 1/5 của láng giềng, rất thưa so với xung quanh, nghi là ngoại lai.

**Vì sao phải chuẩn hóa trước LOF?**
Vì LOF dựa trên khoảng cách. Cột có thang lớn như `fnlwgt` sẽ quyết định gần như toàn bộ khoảng cách và LOF thực chất chỉ đo bất thường theo cột đó.

**Vì sao `novelty=False`?**
Ta chỉ đánh dấu ngoại lai **trên chính tập train** để quyết định xóa hay giữ, không cần dùng mô hình đoán điểm mới. Test không bao giờ bị xóa dòng (mục 9).

---

## 6. DBSCAN

### Vấn đề đặt ra

LOF cho điểm liên tục rồi ta cắt theo ngưỡng. Cách khác: gom dữ liệu thành các **cụm** dày, và coi điểm không thuộc cụm nào là ngoại lai. Tiêu chí khá tự nhiên: ngoại lai là điểm "lạc" khỏi mọi đám đông.

### Nó làm gì

DBSCAN (Density-Based Spatial Clustering of Applications with Noise) có hai tham số:

- **eps** (ε): bán kính "vùng lân cận".
- **min_samples**: số điểm tối thiểu (tính cả chính điểm đó) trong vùng lân cận để vùng coi là dày.

Mỗi điểm thuộc một trong ba loại:

| Loại | Điều kiện |
|---|---|
| **Điểm lõi** (core) | Trong bán kính eps có ít nhất `min_samples` điểm |
| **Điểm biên** (border) | Không phải lõi, nhưng nằm trong bán kính eps của một điểm lõi |
| **Điểm nhiễu** (noise) | Không phải cả hai |

Một **cụm** là tập các điểm lõi nối tiếp nhau (điểm lõi này nằm trong eps của điểm lõi kia) cộng các điểm biên của chúng. `scikit-learn` gán nhãn cụm 0, 1, 2, ... và nhãn **−1 cho điểm nhiễu**. Trong đồ án, điểm nhiễu chính là ngoại lai.

### Ví dụ tính tay

Bảy điểm trên đường thẳng: 1, 2, 3, 10, 11, 12, 50. Chọn eps = 1.5, `min_samples` = 3.

| Điểm | Điểm trong bán kính 1.5 (kể cả nó) | Số | Loại |
|---|---|---|---|
| 1 | 1, 2 | 2 | Biên (nằm trong eps của lõi 2) |
| 2 | 1, 2, 3 | 3 | **Lõi** |
| 3 | 2, 3 | 2 | Biên |
| 10 | 10, 11 | 2 | Biên (của lõi 11) |
| 11 | 10, 11, 12 | 3 | **Lõi** |
| 12 | 11, 12 | 2 | Biên |
| 50 | 50 | 1 | **Nhiễu** |

Kết quả: hai cụm {1, 2, 3} và {10, 11, 12}, một điểm nhiễu (50). Tỉ lệ nhiễu 1/7 ≈ 14%.

Số cụm không do ta đặt, mà do dữ liệu quyết định. Đó là khác biệt lớn với k-means (phải chọn số cụm).

### Chọn tham số: đồ thị k-distance

**min_samples.** Quy ước hay dùng: `min_samples` = 2 × số chiều. Với 6 cột số, `min_samples` = 12. Đặt nhỏ thì mọi thứ thành lõi, ít nhiễu; đặt lớn thì nhiều điểm thành nhiễu.

**eps.** Dùng **đồ thị k-distance** với k = `min_samples`:

1. Với mỗi điểm, tính khoảng cách tới láng giềng thứ k.
2. Sắp xếp các khoảng cách từ nhỏ đến lớn rồi vẽ.
3. Tìm **điểm gãy** (elbow): đoạn đầu thấp và phẳng, rồi đột ngột dốc lên.

Đoạn phẳng là các điểm ở vùng dày (láng giềng thứ k vẫn gần). Đoạn dốc là các điểm ở vùng thưa. Chọn eps ở chỗ gãy: nhỏ hơn thì quá nhiều điểm thành nhiễu, lớn hơn thì các cụm bị nối vào nhau và ít nhiễu. Một chi tiết cài đặt: khi tìm láng giềng trên chính tập dữ liệu, hàng xóm đầu tiên là **chính điểm đó** (khoảng cách 0). Vì DBSCAN cũng đếm cả chính điểm, hai cách đếm khớp nhau nếu lấy khoảng cách tới láng giềng thứ 12 *kể cả chính nó*.

Việc chọn điểm gãy bằng mắt mang tính chủ quan. Vì vậy plan cho phép thử thêm tối đa hai giá trị eps khi tỉ lệ nhiễu quá thấp (< 0.1%) hoặc quá cao (> 30%).

### Kết quả thật trên Adult

- Điểm gãy của đồ thị k-distance (k = 12) nằm ở **eps = 0.85**. Notebook chọn điểm gãy bằng một quy tắc lặp lại được: điểm trên đường cong xa nhất đường thẳng nối hai đầu (sau khi chuẩn hóa về [0, 1]), thay vì ước lượng bằng mắt.
- Với eps = 0.85 và `min_samples` = 12: **3 cụm** (36456, 1336, 64 điểm) và **1217 điểm nhiễu = 3.11%**. Tỉ lệ nằm trong khoảng 0.1% đến 30% nên không cần thử thêm eps.
- Có 5.95% điểm có láng giềng thứ 12 xa hơn eps, nhiều hơn 3.11% nhiễu. Chênh lệch là các **điểm biên**: không đủ láng giềng để làm lõi, nhưng nằm trong eps của một điểm lõi nên vẫn thuộc cụm.
- Một cụm chiếm 93.3% dữ liệu. DBSCAN ở đây không tìm ra cấu trúc cụm rõ rệt, mà chủ yếu hoạt động như bộ lọc "điểm lạc khỏi vùng đông".

### Ưu và nhược điểm

| | |
|---|---|
| **Ưu** | Không cần biết trước số cụm. Tìm được cụm hình dạng bất kỳ. Điểm nhiễu là kết quả tự nhiên của thuật toán. |
| **Nhược** | Chỉ **một** eps cho cả dữ liệu, nên không xử lý được khi các vùng có mật độ rất khác nhau. Nhạy với eps (đổi một chút, tỉ lệ nhiễu đổi nhiều). Phụ thuộc khoảng cách nên cần chuẩn hóa. Kết quả chỉ là nhãn "nhiễu hay không", không có điểm mức độ. |

### So sánh với LOF

| Tiêu chí | LOF | DBSCAN |
|---|---|---|
| Ý tưởng | Mật độ cục bộ so với láng giềng | Có thuộc cụm dày nào không |
| Mật độ | **Cục bộ** (so từng điểm với láng giềng) | **Một ngưỡng chung** eps cho mọi vùng |
| Đầu ra | Điểm liên tục (LOF), phải chọn ngưỡng | Nhãn: cụm hoặc −1 |
| Tham số | `n_neighbors` | `eps`, `min_samples` |
| Tỉ lệ gắn cờ | Tùy cách đặt ngưỡng | **Kết quả** của (eps, min_samples), ta không đặt trực tiếp |
| Vùng có mật độ khác nhau | Xử lý được | Dễ sai: vùng thưa có thể bị coi hết là nhiễu |

### Câu hỏi vấn đáp

**Điểm biên khác điểm nhiễu thế nào?**
Điểm biên có ít láng giềng nên không phải lõi, nhưng nằm trong bán kính eps của một điểm lõi nên vẫn thuộc cụm. Điểm nhiễu không gần điểm lõi nào.

**Vì sao chọn eps ở điểm gãy của đồ thị k-distance?**
Trước điểm gãy là các điểm ở vùng dày, sau là điểm ở vùng thưa. eps ở chỗ gãy phân tách hai nhóm đó.

**DBSCAN khác LOF ở điểm nào?**
LOF so mật độ cục bộ từng điểm với láng giềng, cho điểm liên tục. DBSCAN dùng một eps chung, cho nhãn cụm hoặc nhiễu và số lượng nhiễu là kết quả chứ không do ta đặt.

---

## 7. Hệ số Jaccard

### Vấn đề đặt ra

Có 9 cách gắn cờ (IQR, Z-score, IF × 3, LOF × 3, DBSCAN). Chúng có gắn cờ **cùng những dòng** không? Nếu hai phương pháp đều gắn cờ 5% nhưng là hai nhóm dòng khác nhau, thì "5% ngoại lai" của chúng là hai thứ khác nhau.

### Nó làm gì

Coi mỗi phương pháp là một **tập** các dòng bị gắn cờ. Hệ số Jaccard giữa hai tập A và B:

```
J(A, B) = |A ∩ B| / |A ∪ B|
```

- |A ∩ B|: số dòng cả hai cùng gắn cờ.
- |A ∪ B|: số dòng ít nhất một trong hai gắn cờ.
- J nằm giữa 0 (không dòng nào chung) và 1 (hai tập giống hệt).

**Ví dụ tính tay.** A = {1, 2, 3, 4}, B = {3, 4, 5}. Giao = {3, 4} (2 phần tử), hợp = {1, 2, 3, 4, 5} (5 phần tử). J = 2/5 = **0.4**.

Làm cho cả 9 phương pháp, từng cặp, ta được **ma trận Jaccard 9 × 9** (đường chéo luôn bằng 1, ma trận đối xứng) và vẽ heatmap ([file 03](03_tuong-quan.md) đã giới thiệu heatmap).

### Cách đọc đúng: tỉ lệ gắn cờ chặn trên Jaccard

Nếu tập nhỏ có kích thước a và tập lớn có kích thước b (a ≤ b) thì dù tập nhỏ nằm **trọn trong** tập lớn, J cũng chỉ đạt a/b (giao = a, hợp = b). Ví dụ trên Adult: IF 1% (391 dòng) và IQR (2957 dòng) có J tối đa 391/2957 ≈ 0.13; kết quả thật là 0.09. Jaccard thấp không có nghĩa hai phương pháp bất đồng, có thể chỉ do chênh lệch tỉ lệ. Khi đọc ma trận, luôn nhìn kèm tỉ lệ gắn cờ.

### Kết quả thật trên Adult

Ma trận 9 × 9 cho thấy chồng chéo **rất thấp**: cặp giống nhau nhất chỉ đạt 0.50, phần lớn các cặp dưới 0.20.

| Nhóm cặp | Jaccard | Cách hiểu |
|---|---|---|
| IF 5% và IF 10% | 0.50 | Giống do cấu trúc: các tập IF lồng nhau nên J = tỉ số kích thước (1954/3908). Cũng vậy IF 1% và 5%: 0.20; 1% và 10%: 0.10. Khớp dự đoán ở mục 4 |
| LOF-10 và LOF-20 | 0.47 | Cùng họ; LOF-20 và LOF-50: 0.37; nhưng LOF-10 và LOF-50 chỉ 0.17 |
| IF 5% và DBSCAN | 0.39 | Cặp giống nhau nhất không phải do cấu trúc; cả hai đều bắt dòng có giá trị cực đoan |
| IQR và Z-score | 0.31 | Cùng nhìn từng cột nhưng ngưỡng khác |
| LOF và mọi phương pháp khác | 0.02 đến 0.13 | LOF đánh dấu loại dòng khác (vùng thưa cục bộ, mục 5) |

Bài học: chín cấu hình cho từ 1% đến 10% số dòng và chín danh sách khác nhau. **Không có "tỉ lệ ngoại lai thật" duy nhất**, vì mỗi phương pháp định nghĩa ngoại lai theo một cách.

### Ưu và nhược điểm

- **Ưu:** đơn giản, không cần nhãn, so được các phương pháp có kích thước tập khác nhau.
- **Nhược:** bị tỉ lệ gắn cờ chi phối (như trên). Chỉ nói **chồng chéo** bao nhiêu, không nói phương pháp nào **đúng**: hai phương pháp giống nhau có thể cùng sai.

### Câu hỏi vấn đáp

**Jaccard = 0 nghĩa là gì?**
Hai tập không có dòng chung: hai phương pháp gắn cờ hai nhóm dòng hoàn toàn khác nhau.

**Jaccard cao có chứng tỏ cả hai phương pháp đúng không?**
Không. Nó chỉ cho thấy hai phương pháp đồng ý với nhau. Không có đáp án thật để chấm đúng sai (không có nhãn "ngoại lai").

**Vì sao Jaccard của IF 1% và IQR rất thấp?**
Vì hai tập chênh nhau nhiều kích thước (391 và 2957 dòng), nên J ≤ 391/2957 ≈ 0.13 dù IF nằm hoàn toàn trong IQR. Kết quả thật là 0.09.

---

## 8. KS test hai mẫu

### Vấn đề đặt ra

Sau khi bỏ các dòng ngoại lai, phân phối của từng cột thay đổi bao nhiêu? Nếu bỏ rất ít mà phân phối đổi nhiều, ngoại lai đang giữ vai trò lớn. Nếu bỏ nhiều mà phân phối gần như không đổi, việc loại bỏ vô hại (hoặc vô ích).

### Nó làm gì

**Kiểm định Kolmogorov-Smirnov hai mẫu** (KS) so hai mẫu bằng **hàm phân phối tích lũy thực nghiệm** (ECDF, empirical cumulative distribution function). ECDF F(x) là tỉ lệ giá trị trong mẫu **không lớn hơn x**: nó đi từ 0 đến 1, nhảy lên tại mỗi giá trị quan sát.

Thống kê D là chênh lệch lớn nhất giữa hai ECDF:

```
D = max_x | F₁(x) − F₂(x) |
```

- D nằm giữa 0 (hai ECDF trùng nhau) và 1 (hai mẫu hoàn toàn tách nhau).
- H0: hai mẫu cùng một phân phối. p-value nhỏ thì bác bỏ H0 (xem H0 và p-value ở [file 02](02_kiem-dinh-phan-phoi-chuan.md)).

Trong đồ án, với mỗi phương pháp và mỗi cột: mẫu 1 là cột **trước** khi bỏ ngoại lai, mẫu 2 là cột **sau** khi bỏ. Kết quả: bảng D và p-value cho (9 phương pháp) × (6 cột).

### Ví dụ tính tay

Mẫu 1 (trước) = {1, 2, 3, 10}. Bỏ ngoại lai 10 được mẫu 2 (sau) = {1, 2, 3}.

| x | F₁(x) | F₂(x) | chênh lệch |
|---|---|---|---|
| 1 | 0.25 | 0.333 | 0.083 |
| 2 | 0.50 | 0.667 | 0.167 |
| 3 | 0.75 | 1.000 | 0.250 |
| 10 | 1.00 | 1.000 | 0 |

D = **0.25**. Bỏ một giá trị lớn đẩy ECDF mẫu 2 lên cao hơn: sau khi bỏ, mọi giá trị còn lại "nhỏ hơn" tương đối.

### Cách đọc D và p-value trong đồ án

**Cận trên của D.** Hai mẫu ở đây **lồng nhau** (mẫu sau là một phần của mẫu trước). Nếu bỏ tỉ lệ r của dòng thì chênh lệch tối đa giữa hai ECDF là:

```
D ≤ r / (1 − r)
```

(Lý do: ECDF sau = (F₁ − phần bị bỏ dưới x) / (1 − r), mà phần bị bỏ dưới x nằm trong [0, r] và r·F₁ nằm trong [0, r].) Ví dụ trên Adult: IF 10% (r = 0.10) có D tối đa 0.111, IF 1% có D tối đa 0.0101. Đây là điều cần biết khi so các phương pháp: **phương pháp bỏ nhiều dòng hơn có D tối đa lớn hơn**, nên đừng so D thô giữa hai phương pháp mà bỏ qua tỉ lệ bỏ. D gần cận trên nghĩa là phần bỏ **tập trung ở một đầu** của phân phối; D gần 0 nghĩa là phần bỏ rải đều.

**p-value.** Hai lý do nên đọc p-value với thận trọng:

- n = 39073 lớn, nên sai khác rất nhỏ cũng cho p cực nhỏ (như đã nói ở [file 02](02_kiem-dinh-phan-phoi-chuan.md): kiểm định nhạy khi n lớn). Vì thế **D là thước đo mức độ thay đổi, p-value chỉ báo hiệu có hay không**.
- Hai mẫu **không độc lập** (mẫu sau là một phần của mẫu trước), trái với giả định của KS hai mẫu nên p-value không chính xác. Dùng p-value như một chỉ dấu thô, và ưu tiên D.

### Kết quả thật trên Adult

Bảng D gồm 9 phương pháp × 6 cột = 54 phép so sánh.

- **D rất nhỏ ở mọi nơi.** D lớn nhất chỉ **0.0449** (IF 10%, `capital-loss`), nghĩa là hai ECDF chênh nhau tối đa khoảng 4.5 điểm phần trăm. Kế tiếp: IQR với `education-num` (0.0373), IQR với `fnlwgt` (0.0296), IF 5% với `capital-loss` (0.0274).
- **Xếp hạng theo D trung bình qua 6 cột:** IF 10% (0.0215) > IQR (0.0148) > IF 5% (0.0137) > DBSCAN (0.0082) > Z-score (0.0067) > LOF (≈ 0.0045) > IF 1% (0.0036). Xếp hạng này phản ánh phần nào tỉ lệ dòng bỏ: IF 1% bỏ ít nhất nên D nhỏ nhất.
- **IF làm đổi `capital-loss` nhiều nhất:** những người có khoản lỗ vốn lớn bị loại, đuôi phải của cột co lại.
- **LOF hầu như không làm đổi cột nào** (mọi D ≤ 0.012), nhất quán với việc LOF bắt các dòng không cực đoan ở từng cột (mục 5).
- **p-value:** **19 trong 54 phép có p < 0.05**, dù D lớn nhất chỉ 0.0449. Đây là minh họa trực tiếp cho "n lớn thì kiểm định quá nhạy" ở [file 02](02_kiem-dinh-phan-phoi-chuan.md): p nhỏ không có nghĩa phân phối đổi nhiều.

Kết luận cho bước xử lý: xóa dòng theo bất kỳ phương pháp nào cũng không làm phân phối từng cột đổi nhiều (D ≤ 0.045), nên phân phối không phải căn cứ chính để quyết định. Căn cứ chính là nhãn (mục 9).

### Ưu và nhược điểm

- **Ưu:** không cần giả định phân phối. Nhạy với **mọi** loại khác biệt: dịch chuyển, độ rộng, hình dạng. D dễ hiểu bằng hình: khoảng cách lớn nhất giữa hai đường tích lũy.
- **Nhược:** chỉ cho biết một con số tổng ("khác nhau nhiều không"), không nói khác ở phần nào của phân phối. Không độc lập như đã nói. Bị cỡ mẫu chi phối ở phần p-value.

### So sánh với Mann-Whitney U

Cả hai đều so **hai mẫu số**, đều không cần phân phối chuẩn, đều dựa trên thứ hạng hoặc ECDF (Mann-Whitney ở [file 05](05_kiem-dinh-co-che-thieu.md)).

| Tiêu chí | Mann-Whitney U | KS hai mẫu |
|---|---|---|
| Câu hỏi | Một mẫu có xu hướng lớn hơn mẫu kia không (dịch chuyển vị trí) | Hai phân phối có khác nhau ở **bất kỳ chỗ nào** không |
| Nhạy với | Dịch chuyển trung tâm | Dịch chuyển, độ rộng, hình dạng |
| Có thể bỏ sót | Khác biệt về độ rộng khi tâm giống nhau | Khác biệt nhỏ chỉ ở đuôi cực xa (ECDF gần 0 hoặc 1 nên chênh lệch nhỏ) |
| Thống kê | U (đếm cặp) | D (chênh ECDF lớn nhất) |

**Ví dụ tính tay cho thấy MW bỏ sót.** Mẫu A = {−2, −1, 1, 2} và B = {−10, −9, 9, 10}. Cả hai đối xứng quanh 0, nên tâm giống nhau, nhưng B rộng hơn nhiều.

- Mann-Whitney: đếm số cặp (a, b) với a > b. Mỗi giá trị của A lớn hơn đúng 2 giá trị của B (−10 và −9), nên U = 8 = (4 × 4)/2, đúng bằng mức kỳ vọng nếu hai mẫu không khác biệt. Mann-Whitney **không phát hiện gì** (p ≈ 1).
- KS: so ECDF, lớn nhất tại x = −9 (F_B = 0.5, F_A = 0) và x = 2 (F_A = 1, F_B = 0.5). D = **0.5**. KS thấy rõ khác biệt về độ rộng.

Vì sao chọn KS cho bước này: loại ngoại lai thường **cắt đuôi** (làm cột "hẹp" lại) mà ít làm đổi trung tâm. Đó chính là thay đổi về độ rộng và hình dạng, loại khác biệt mà KS nhạy hơn Mann-Whitney. Mann-Whitney ở [file 05](05_kiem-dinh-co-che-thieu.md) phù hợp với câu hỏi khác: "nhóm thiếu có tuổi trung bình khác nhóm không thiếu không".

### Câu hỏi vấn đáp

**D = 0.25 nghĩa là gì?**
Tại điểm khác nhau nhiều nhất, tỉ lệ giá trị ≤ x của hai mẫu chênh nhau 0.25 (25 điểm phần trăm).

**Vì sao đọc D hơn là p-value ở đây?**
n lớn nên p gần như luôn nhỏ. Hai mẫu còn không độc lập nên p không chính xác. D cho biết khác biệt lớn cỡ nào.

**Vì sao dùng KS mà không dùng Mann-Whitney?**
KS nhạy với mọi thay đổi của phân phối, kể cả độ rộng và đuôi. Mann-Whitney chỉ nhạy với dịch chuyển vị trí và có thể bỏ sót việc cắt đuôi đối xứng.

---

## 9. Xử lý ngoại lai: xóa, chặn giá trị, hay giữ

### Vấn đề đặt ra

Phát hiện xong, ta phải quyết định. Đề bài ghi "phát hiện và **xử lý**". Mỗi cách có cái giá riêng.

### Ba lựa chọn

**Xóa dòng.** Bỏ hẳn các dòng ngoại lai khỏi train.

- Ưu: đơn giản, triệt để.
- Nhược: mất thông tin, thu nhỏ dữ liệu, và có thể xóa nhầm **tín hiệu thật**. Ví dụ: nếu những người có `capital-gain` = 99999 hầu hết thuộc nhóm `>50K`, xóa họ làm mô hình không còn thấy mối liên hệ "lãi vốn rất lớn → thu nhập cao".

**Chặn giá trị** (capping, hay winsorizing). Giữ dòng, nhưng đưa giá trị quá xa về một ngưỡng. Ví dụ cột `[1, 2, 3, 4, 100]` với ngưỡng trên 7 thành `[1, 2, 3, 4, 7]`. Ngưỡng thường là phân vị (như 1% và 99%) **học trên train**.

- Ưu: không mất dòng, giảm ảnh hưởng của giá trị cực lớn lên mean, std và các mô hình nhạy với thang.
- Nhược: bóp méo giá trị thật (99999 bị kéo xuống ngưỡng thấp hơn nhiều). Phải chọn ngưỡng.

**Giữ nguyên, dùng phép biến đổi bền với ngoại lai** (ví dụ chuẩn hóa dựa trên phân vị). Không đổi dữ liệu ở bước này, để bước chuẩn hóa sau xử lý. Các kỹ thuật đó (Robust Scaling, Quantile Transform) **chưa được giải thích**, sẽ có ở bước chuẩn hóa.

### Dùng kết quả của đồ án để quyết định

Hai căn cứ, đều lấy từ bảng kết quả (không thêm kiểm định):

1. **KS**: xóa một tập ngoại lai làm phân phối đổi bao nhiêu (D). Kết quả: rất ít (D ≤ 0.045), nên căn cứ này không đủ để quyết định.
2. **Tỉ lệ `>50K` trong tập ngoại lai** so với tỉ lệ chung (23.93%). Nếu tập ngoại lai giàu hẳn, chúng mang thông tin về nhãn và xóa là mất tín hiệu. Notebook định nghĩa "giàu hẳn" là **từ gấp đôi trở lên**, tức ≥ 47.85% (ngưỡng 2× là lựa chọn của notebook, không phải quy tắc chung).

| Phương pháp | `>50K` trong tập ngoại lai |
|---|---|
| IF 1% / 5% / 10% | 78.77% / 58.34% / 48.46% |
| DBSCAN | 52.42% |
| Z-score | 30.43% |
| LOF-10 / 20 / 50 | 20.21% / 19.23% / 22.43% |
| IQR | 19.38% |

Bốn tập (IF × 3 và DBSCAN) vượt ngưỡng. Lý do dễ hiểu: ngoại lai thật của Adult là những người có lãi vốn lớn, mà lãi vốn lớn gắn chặt với thu nhập cao. Nhãn chỉ được dùng để **xem** ngoại lai, không dùng để phát hiện.

**Quyết định: chặn giá trị (capping) theo phân vị 1% và 99%, học trên train; không xóa dòng nào.** Lý do: (1) xóa các dòng giàu là xóa đúng nhóm mô hình cần học; (2) các tập còn lại không giàu hơn gấp đôi, nhưng chồng chéo rất ít nhau (mục 7), nên không phương pháp nào cho một danh sách "lỗi" đáng tin; (3) KS cho thấy xóa dòng cũng chẳng thay đổi phân phối đáng kể để đáng đánh đổi.

Ngưỡng học trên train:

| Cột | Ngưỡng dưới | Ngưỡng trên |
|---|---|---|
| `age` | 17 | 74 |
| `fnlwgt` | 27126.32 | 508004.08 |
| `education-num` | 3 | 16 |
| `capital-gain` | 0 | 15024 |
| `capital-loss` | 0 | 1980 |
| `hours-per-week` | 8 | 80 |

Có 2555 dòng train (6.54%) bị đổi ít nhất một giá trị; trong đó 30.57% là `>50K`. Riêng `capital-gain` trên 15024 có 296 dòng, và **97.64% trong đó là `>50K`**. Test không bị xóa dòng nào (số dòng vẫn 9769).

**Cái giá của capping.** Mọi `capital-gain` trên 15024, kể cả 99999, đều bị chặn về 15024, nên mất khác biệt giữa "lãi vốn rất cao" và "lãi vốn cực cao". Chấp nhận được vì cả hai gần như chắc chắn `>50K` (97.64%), nhưng cần nhớ khi đọc kết quả mô hình.

### Vì sao không bao giờ xóa dòng ở test

Test mô phỏng dữ liệu mô hình sẽ gặp khi dùng thật (xem [file 01](01_chia-du-lieu.md)). Khi triển khai, ta không thể từ chối dự đoán cho một khách hàng chỉ vì họ là ngoại lai. Nếu xóa dòng ở test, điểm đánh giá sẽ **đẹp hơn thực tế** (một dạng rò rỉ). Do đó:

- Xóa dòng: **chỉ trên train**.
- Chặn giá trị: ngưỡng **học trên train**, rồi áp dụng cho cả train và test (đây là phép biến đổi giữ nguyên số dòng nên không vi phạm điều trên).
- Ngưỡng IQR, scaler, rừng cô lập, LOF, DBSCAN: đều fit trên train.

### Câu hỏi vấn đáp

**Vì sao không xóa ngoại lai ở test?**
Test phải giống dữ liệu thật mô hình sẽ gặp. Xóa dòng ở test làm điểm đánh giá đẹp hơn thực tế.

**Khi nào nên chặn giá trị thay vì xóa?**
Khi ngoại lai là giá trị thật mang thông tin (ví dụ liên quan đến nhãn), hoặc khi không muốn mất dòng nhưng muốn giảm tác động của giá trị quá lớn.

**Đã so sánh 9 bộ phát hiện, sao lại xử lý bằng capping theo phân vị chứ không dùng chính bộ phát hiện?**
Các bộ phát hiện cho thấy ngoại lai mang tín hiệu nhãn (IF và DBSCAN: ≥ 2 lần tỉ lệ `>50K` chung), nên không xóa dòng. Chín bộ còn cho chín danh sách khác nhau (Jaccard thấp), nên không bộ nào là danh sách "lỗi" đáng tin. Capping chỉ giới hạn độ lớn để các mô hình nhạy với thang đo không bị kéo lệch, và áp được cho cả test vì không xóa dòng. Đánh đổi: mất phân biệt giữa các giá trị trên ngưỡng (ví dụ 15024 và 99999).

**Làm sao biết một ngoại lai là lỗi hay thật?**
Phương pháp thống kê không phân biệt được. Cần kiến thức về dữ liệu, ví dụ tuổi 200 là lỗi, còn lãi vốn rất cao có thể là thật. Trong đồ án, ta dùng tỉ lệ `>50K` và KS làm căn cứ.

---

## 10. Bảng ôn: kết quả thật trên Adult

| Câu hỏi | Kết quả |
|---|---|
| Tỉ lệ dòng gắn cờ của IQR và Z-score (bản dùng) | 7.57% và 3.97% (máy móc: 41.39% và 8.41%) |
| IF 1% / 5% / 10% | 1.00% / 5.00% / 10.00% (do ta đặt) |
| LOF k = 10 / 20 / 50 | 4.46% / 4.13% / 3.79% (do dữ liệu quyết định) |
| DBSCAN | eps = 0.85, `min_samples` = 12, nhiễu 3.11%, 3 cụm |
| Jaccard cao nhất, thấp nhất | 0.50 (IF 5% và 10%, do lồng nhau); LOF với phương pháp khác 0.02 đến 0.13 |
| `>50K` trong tập ngoại lai | IF 78.8 / 58.3 / 48.5; DBSCAN 52.4; Z-score 30.4; LOF 19 đến 22; IQR 19.4 (chung 23.93) |
| D lớn nhất của KS | 0.0449 (IF 10%, `capital-loss`); 19/54 phép có p < 0.05 |
| Quyết định | Capping 1%/99% học trên train; không xóa dòng; test giữ nguyên số dòng |

---

## Tóm tắt so sánh các phương pháp

| | IQR | Z-score | Isolation Forest | LOF | DBSCAN |
|---|---|---|---|---|---|
| Phạm vi | Từng cột | Từng cột | Nhiều cột | Nhiều cột | Nhiều cột |
| Ý tưởng | Xa Q1, Q3 | Xa mean theo std | Dễ cô lập | Mật độ thấp hơn láng giềng | Không thuộc cụm dày |
| Cần chuẩn hóa | Không | Tự chuẩn hóa | Không bắt buộc | Có | Có |
| Tham số | 1.5 | 3 | `contamination` | `n_neighbors` | `eps`, `min_samples` |
| Tỉ lệ gắn cờ | Dữ liệu quyết định | Dữ liệu quyết định | Ta đặt | Tùy ngưỡng | Dữ liệu quyết định |
| Điểm yếu trên Adult | Cột zero-inflated, dồn đỉnh | Mean, std bị kéo, cột zero-inflated | Chủ yếu bắt dòng cực đoan ở cột vốn; phải chọn `contamination` | Chồng chéo rất thấp với phương pháp khác; dòng trùng lặp nếu nhiều hơn k | Một cụm chiếm 93%; một eps chung, nhạy với eps |
