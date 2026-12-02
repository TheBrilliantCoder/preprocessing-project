# 01. Chia dữ liệu

Tài liệu cho [bước 01](../plans/01_eda-phan-phoi-tuong-quan.md). Số liệu lấy từ [book/01_EDA_tabular.ipynb](../../book/01_EDA_tabular.ipynb).

Từ cần biết trước:

- **Bản ghi** (record): một dòng của bảng, ở đây là một người.
- **Đặc trưng** (feature): một cột đầu vào, ví dụ `age`, `workclass`. Adult có 14 đặc trưng.
- **Nhãn** (label, target): cột cần dự đoán, ở đây là `income` (`<=50K` hoặc `>50K`).
- **Mô hình** (model): chương trình học quy luật từ dữ liệu để đoán nhãn.
- **EDA** (Exploratory Data Analysis, phân tích khám phá): xem thống kê và biểu đồ để hiểu dữ liệu trước khi xử lý.

---

## 1. Chia tập train và test (train/test split)

### Vấn đề đặt ra

Ta muốn biết mô hình đoán đúng đến đâu trên **người nó chưa từng gặp**. Nếu chấm điểm trên chính dữ liệu đã học, mô hình chỉ cần học thuộc là được điểm cao. Giống như ra đề thi trùng với đề đã ôn: điểm cao nhưng không nói lên năng lực.

### Nó làm gì

Chia dữ liệu thành hai phần không trùng bản ghi:

| Tập | Dùng để | Kích thước trong đồ án |
|---|---|---|
| **Train** (huấn luyện) | Phân tích, học mọi tham số, huấn luyện mô hình | 39073 (80%) |
| **Test** (kiểm tra) | Chỉ để đánh giá cuối cùng | 9769 (20%) |

Các bước trong notebook:

1. Gộp hai phần có sẵn trên Hugging Face (32561 + 16281 = 48842 bản ghi).
2. Tách đặc trưng `X` và nhãn `y`.
3. Gọi `train_test_split(..., test_size=0.2)` của scikit-learn: xáo trộn rồi lấy 20% làm test.

### Ưu điểm và nhược điểm

- **Ưu:** đơn giản, nhanh. Với 9769 bản ghi test, kết quả đánh giá khá ổn định.
- **Nhược:** mô hình mất 20% dữ liệu để học. Điểm số phụ thuộc vào lần chia: chia khác thì điểm hơi khác. Với tập nhỏ (vài trăm dòng), dao động này lớn.

### Câu hỏi vấn đáp

**Vì sao chia 80/20?**
Đó là tỉ lệ thông dụng, không phải quy luật. Train cần đủ lớn để học, test cần đủ lớn để đánh giá tin cậy. Adult có 48842 bản ghi nên 80/20 đáp ứng cả hai.

**Dữ liệu đã chia sẵn train/test, sao lại gộp rồi chia lại?**
Để tự kiểm soát tỉ lệ 80/20, có phân tầng và có seed cố định. Cách chia có sẵn khoảng 67/33.

**Giải mã `?` thành giá trị thiếu trước khi chia có sao không?**
Không sao. Đó là quy tắc cố định áp cho từng dòng, không học gì từ phân phối của dữ liệu.

---

## 2. Rò rỉ dữ liệu (data leakage) và vì sao chia trước khi phân tích

### Vấn đề đặt ra

**Rò rỉ dữ liệu** là khi thông tin của tập test lọt vào quá trình xây dựng mô hình. Hậu quả: điểm trên test **đẹp hơn thực tế**, đem mô hình ra dùng thật thì kém hơn.

### Cách phòng tránh

1. Chia train/test **trước**.
2. Mọi thống kê dùng để **ra quyết định** (phân phối, tương quan, ngưỡng) chỉ tính trên `X_train`.
3. Mọi thứ **học từ dữ liệu** chỉ **fit** trên train, rồi **transform** cả train và test.
   - *Fit*: học tham số từ dữ liệu, ví dụ tính trung bình.
   - *Transform*: dùng tham số đã học để biến đổi dữ liệu.
   - Ví dụ các thứ phải fit: bộ điền giá trị thiếu (imputer), bộ co giãn thang đo (scaler), bộ mã hóa chữ thành số (encoder).

### Ví dụ tính tay

Giả sử cần điền tuổi bị thiếu bằng trung bình. Tuổi trong train là `[20, 30, 40]`, trong test là `[90]`.

| Cách làm | Trung bình dùng để điền | Đúng hay sai |
|---|---|---|
| Fit trên train | (20+30+40)/3 = **30** | Đúng |
| Fit trên toàn bộ | (20+30+40+90)/4 = **45** | Sai: giá trị 90 của test đã ảnh hưởng đến cách xử lý train |

Rò rỉ không chỉ xảy ra trong code. Nếu **nhìn** biểu đồ của toàn bộ dữ liệu rồi chọn phương pháp xử lý, thông tin test cũng đã lọt vào qua quyết định của người làm. Vì vậy chia trước cả EDA.

### Ưu điểm và nhược điểm

- **Ưu:** điểm đánh giá trung thực.
- **Nhược:** phải kỷ luật khi viết code. EDA bỏ qua 20% dữ liệu (với Adult vẫn còn 39073 dòng nên không đáng kể).

### Câu hỏi vấn đáp

**Cho ví dụ rò rỉ dữ liệu.**
Tính trung bình để điền khuyết trên toàn bộ dữ liệu rồi mới chia train/test.

**Transform test bằng tham số của train, nếu test khác train thì sao?**
Vẫn dùng tham số của train. Khi dùng thật, dữ liệu mới đến từng dòng, ta không có sẵn thống kê của nó. Test phải mô phỏng đúng tình huống đó.

**Làm sao biết đã bị rò rỉ?**
Không có phép thử tự động chắc chắn. Dấu hiệu nghi ngờ là điểm cao bất thường. Cách chắc nhất là kiểm tra trong code: không lệnh `fit` nào nhận dữ liệu test.

---

## 3. Chia phân tầng (stratified split)

### Vấn đề đặt ra

Adult bị **lệch lớp** (class imbalance): khoảng 76% `<=50K`, 24% `>50K`. Chia hoàn toàn ngẫu nhiên thì tỉ lệ này ở train và test có thể xê dịch. Test có tỉ lệ khác train thì điểm đánh giá bị nhiễu. Lớp càng hiếm, dữ liệu càng ít thì càng nghiêm trọng.

### Nó làm gì

Chia dữ liệu thành các **tầng** theo nhãn, rồi lấy 20% **trong từng tầng** làm test. Trong code chỉ thêm `stratify=target`.

Ví dụ với 1000 người (760 `<=50K`, 240 `>50K`):

| | `<=50K` | `>50K` | Tổng |
|---|---|---|---|
| Train (80% mỗi tầng) | 608 | 192 | 800 |
| Test (20% mỗi tầng) | 152 | 48 | 200 |

Cả hai tập đều đúng 76/24.

Kết quả thật trong notebook:

| Tập | `<=50K` | `>50K` |
|---|---|---|
| Toàn bộ | 0.7607 | 0.2393 |
| Train (39073) | 0.7607 | 0.2393 |
| Test (9769) | 0.7607 | 0.2393 |

### Ưu điểm và nhược điểm

- **Ưu:** giữ đúng tỉ lệ lớp, đánh giá ổn định hơn. Gần như không tốn thêm gì.
- **Nhược:** chỉ giữ tỉ lệ của **cột được phân tầng**. Tỉ lệ `sex` hay phân phối `age` không được bảo đảm. Mỗi tầng cần ít nhất 2 bản ghi. Phân tầng **không sửa** được lệch lớp: train vẫn là 76/24.

### So sánh với chia ngẫu nhiên thường

| Tiêu chí | Ngẫu nhiên | Phân tầng |
|---|---|---|
| Tỉ lệ lớp ở train/test | Xê dịch ngẫu nhiên | Gần như giống hệt dữ liệu gốc |
| Cần biết nhãn khi chia | Không | Có |
| Khi dữ liệu nhỏ, lớp hiếm | Rủi ro cao | An toàn hơn |
| Trên Adult | Tỉ lệ `>50K` ở test dao động điển hình khoảng ±0.4 điểm phần trăm | Khớp đến 4 chữ số thập phân |

Nói thẳng khi bị hỏi: Adult khá lớn nên chia ngẫu nhiên cũng không lệch nhiều. Phân tầng vẫn được dùng vì miễn phí và loại bỏ hẳn nguồn dao động này.

### Câu hỏi vấn đáp

**Stratified split là gì, vì sao dùng?**
Chia sao cho tỉ lệ các lớp ở train và test giống dữ liệu gốc. Adult lệch lớp 76/24 nên cần giữ tỉ lệ để đánh giá đúng.

**Phân tầng có làm dữ liệu cân bằng không?**
Không. Nó giữ nguyên độ lệch. Cân bằng lại lớp là kỹ thuật khác, chỉ được áp lên train.

**Phân tầng theo nhãn có phải rò rỉ dữ liệu không?**
Về lý thuyết nó dùng nhãn của toàn bộ dữ liệu khi chia, nhưng chỉ để quyết định dòng nào vào tập nào. Không tham số nào của mô hình hay bước xử lý được học từ test. Đây là cách làm chuẩn.

---

## 4. `random_state` và tính tái lập (reproducibility)

### Vấn đề đặt ra

Chia dữ liệu có xáo trộn ngẫu nhiên. Mỗi lần chạy ra một cách chia khác thì mọi con số trong báo cáo thay đổi, người chấm không kiểm tra lại được.

### Nó làm gì

Máy tính sinh số **giả ngẫu nhiên** (pseudo-random) từ một số khởi đầu gọi là **seed**. Cùng seed cho cùng dãy số. `random_state` là seed của hàm cụ thể. Đồ án dùng một hằng số chung `RANDOM_STATE = 42`.

Cùng dữ liệu, cùng thứ tự dòng, cùng tham số, cùng phiên bản thư viện thì kết quả chia giống hệt. Nhờ vậy `load_adult_split()` trong [book/adult_data.py](../../book/adult_data.py) (notebook 02 dùng) phải cho đúng các dòng train/test mà notebook 01 chia. Plan bước 01 yêu cầu kiểm tra điều này bằng `assert` trên `X_train.index` và `X_test.index`.

### Ưu điểm và nhược điểm

- **Ưu:** chạy lại ra đúng số cũ, dễ tìm lỗi, so sánh các phương pháp trên cùng một cách chia.
- **Nhược:** kết quả ứng với **một** lần chia. Seed cố định không làm kết quả đúng hơn, chỉ làm nó lặp lại được.

### Câu hỏi vấn đáp

**Số 42 có gì đặc biệt?**
Không. Số nguyên nào cũng được. Quan trọng là cố định.

**Đổi seed thì kết quả có đổi không?**
Có, bản ghi trong train/test sẽ khác nên số liệu đổi nhẹ. Không nên thử nhiều seed rồi chọn seed cho điểm đẹp nhất, vì đó là chọn mô hình dựa trên test.
