# 13. Pipeline và bảng ôn tập phần dữ liệu bảng

Tài liệu cho [bước 10](../plans/10_pipeline-tong-ket.md). Phần cài đặt nằm trong `book/03_encoding_selection_tabular.ipynb` (mục "5. Pipeline và tổng kết") và `book/tabular_prep.py` (hàm `make_tabular_pipeline`, hai transformer `AdultImputer`, `Winsorizer`).

File có hai phần:

- **Phần A (mục 1–5): Pipeline.** Gom mọi bước tiền xử lý thành một đối tượng duy nhất, vì sao làm vậy là chống rò rỉ dữ liệu, và vì sao các bước đứng theo thứ tự đó.
- **Phần B (mục 6): "Phao" ôn vấn đáp.** Một bảng tóm tắt mọi quyết định của phần dữ liệu bảng, từ EDA đến mô hình cuối, kèm con số và link về file giải thích.

Kiến thức nền (không giải thích lại):

- Rò rỉ dữ liệu, `fit`/`transform`, imputer/scaler/encoder, train/test: [file 01](01_chia-du-lieu.md).
- Cross-validation, `Pipeline` (đã dùng để đo F1), precision/recall/F1: [file 08](08_chuan-hoa.md).
- `class_weight`, `imblearn` Pipeline, F1-macro, AUC: [file 12](12_mat-can-bang.md).

> **Lưu ý về số liệu trong file này.** Mọi số ở phần B lấy từ nhật ký cài đặt của plan 01 → 09 và từ file 01 → 12. Mô hình cuối `LogisticRegression(max_iter=1000, class_weight="balanced")` do người dùng chọn ở bước 10. Số đo của pipeline (kích thước sau tiền xử lý, `final_pipeline_results`) do notebook in ra khi chạy mục 5; **file này không ghi trước**, hãy đối chiếu với notebook.

---

# Phần A. Pipeline

## 1. Vì sao cần Pipeline

### Vấn đề đặt ra

Sau bước 03 → 09, ta có chuỗi việc: điền giá trị thiếu, chặn ngoại lai, chọn cột, chuẩn hóa cột số, mã hóa cột chữ, rồi mới huấn luyện mô hình. Nếu làm từng bước bằng tay, mỗi bước là một biến trung gian (`X_train_imputed`, `X_train_clean`, `X_train_scaled`, ...) và dễ sai ở ba chỗ:

1. **Rò rỉ dữ liệu** ([file 01](01_chia-du-lieu.md)): lỡ `fit` một bước trên cả train lẫn test, hoặc `fit` trên toàn bộ dữ liệu trước khi chia fold khi làm cross-validation.
2. **Quên một bước** hoặc làm sai thứ tự khi có dữ liệu mới (ví dụ quên chặn ngoại lai trên test).
3. **Khó tái lập**: người khác (hoặc chính bạn sau một tháng) không biết đã làm gì theo thứ tự nào.

### Nó làm gì

`Pipeline` của scikit-learn là một **danh sách các bước nối đuôi nhau**: mỗi bước (transformer) có `fit` và `transform`, bước cuối là mô hình (estimator) có `fit` và `predict`.

```python
pipe = Pipeline([("buoc_1", ...), ("buoc_2", ...), ("mo_hinh", ...)])
pipe.fit(X_train, y_train)        # fit lần lượt từng bước, chỉ trên train
pipe.predict_proba(X_test)        # chỉ transform (không fit lại) rồi dự đoán
```

Hai lệnh đó làm toàn bộ việc, và quy tắc cốt lõi của đồ án ("mọi thứ học từ dữ liệu chỉ `fit` trên train") được **bảo đảm bởi cấu trúc**, không dựa vào việc người viết nhớ.

Cụ thể khi gọi `pipe.fit(X_train, y_train)`: bước 1 `fit` trên `X_train`, rồi `transform` `X_train`; kết quả đưa cho bước 2 `fit`, rồi `transform`; cứ thế đến mô hình. Khi gọi `predict` trên `X_test`, mỗi bước chỉ `transform` bằng những gì đã học từ train.

### Ưu điểm và nhược điểm

- **Ưu:** một đối tượng để `fit`, `predict`, lưu, tái dùng; chống rò rỉ; đi cùng cross-validation đúng cách (xem mục 3).
- **Nhược:** muốn xem kết quả trung gian phải gọi riêng (`pipe[:2].transform(X)`); mọi bước phải theo giao diện `fit`/`transform`, nên các thao tác như **xóa dòng ngoại lai** không nhét vào được (xem mục 4).

### So sánh: làm tay từng bước so với Pipeline

| Tiêu chí | Làm tay | Pipeline |
|---|---|---|
| Rò rỉ khi cross-validation | Dễ sai: tiền xử lý toàn bộ dữ liệu rồi mới chia fold | Mỗi fold `fit` lại từ đầu trên phần train của fold |
| Thêm dữ liệu mới | Phải nhớ chạy lại đủ các bước | `pipe.predict(X_moi)` |
| Đọc hiểu | Nhiều biến trung gian | Một danh sách bước, đọc từ trên xuống |
| Gỡ lỗi từng bước | Dễ (có sẵn biến) | Phải cắt lát `pipe[:k]` |

### Câu hỏi vấn đáp

**Pipeline giúp gì cho đồ án?**
Gom mọi bước tiền xử lý và mô hình thành một đối tượng, nên khi `fit` chỉ trên train thì mọi tham số học được (ngưỡng ngoại lai, trung bình, nhãn mode, bảng mã hóa) đều đến từ train. Kết quả tái lập được và không rò rỉ.

**Khi gọi `pipe.predict(X_test)`, pipeline có `fit` lại không?**
Không. Mỗi bước chỉ `transform` bằng tham số đã học lúc `fit` trên train.

---

## 2. `ColumnTransformer`: mỗi nhóm cột một cách xử lý

### Vấn đề đặt ra

Adult có cột số và cột chữ, mỗi loại cần cách xử lý khác nhau (chuẩn hóa so với mã hóa). Một `Pipeline` đơn giản áp **cùng một** bước lên mọi cột, nên không dùng được.

### Nó làm gì

`ColumnTransformer` nhận danh sách `(tên, transformer, các cột)`: mỗi transformer chỉ xử lý nhóm cột của nó, các kết quả được **ghép ngang** thành một ma trận.

Trong đồ án:

| Nhóm cột | Transformer | Chọn ở |
|---|---|---|
| `age`, `education-num`, `hours-per-week` (nếu còn sau chọn đặc trưng) | Quantile uniform, từng cột | [file 08](08_chuan-hoa.md) |
| `capital-gain`, `capital-loss` | Min-Max | [file 08](08_chuan-hoa.md) |
| 6 cột chữ ít nhãn | One-Hot `drop="first"` | [file 09](09_ma-hoa.md) |
| `native-country` (nếu còn) | Binary | [file 09](09_ma-hoa.md) |

Hai hàm `make_numeric_scaler(columns)` và `make_categorical_encoder(columns)` trong `tabular_prep.py` đã là các `ColumnTransformer` như vậy; pipeline cuối chỉ tạo chúng với **đúng các cột đã chọn** (`SELECTED_FEATURES`).

Hai chi tiết cần biết:

- Cột nào không được nhắc đến trong `ColumnTransformer` bị **bỏ** (mặc định `remainder="drop"`). Chính nhờ vậy `fnlwgt`, `race`, `sex`, `native-country` biến mất khỏi dữ liệu cuối ngay ở bước này (bước chọn cột đã loại chúng trước đó).
- Thứ tự cột đầu ra theo thứ tự các mục trong danh sách, không theo thứ tự cột gốc.

### Ưu điểm và nhược điểm

- **Ưu:** mỗi nhóm cột một cách xử lý, mọi thứ vẫn nằm trong một `fit`. Mỗi transformer bên trong cũng chỉ `fit` trên train.
- **Nhược:** đầu ra là mảng chứ không còn tên cột gốc (cần `get_feature_names_out` để đặt lại tên); cột nhắc thiếu sẽ âm thầm bị bỏ.

### Câu hỏi vấn đáp

**Vì sao không dùng một `Pipeline` thường cho cả cột số và cột chữ?**
Vì `Pipeline` áp cùng một bước lên mọi cột. Chuẩn hóa không áp được cho cột chữ, mã hóa One-Hot không cần cho cột số. `ColumnTransformer` chia cột thành nhóm, mỗi nhóm một transformer rồi ghép lại.

**`ColumnTransformer` có đảm bảo không rò rỉ không?**
Có, miễn là nó nằm trong `Pipeline`: khi `Pipeline` `fit` trên train thì `ColumnTransformer` và các transformer con chỉ học từ train.

---

## 3. Transformer tự viết: `fit` và `transform`

### Vấn đề đặt ra

Vài bước của đồ án không có sẵn trong scikit-learn: điền `"Unknown"`/`"Not-applicable"` theo cách của đồ án, chặn giá trị theo phân vị 1%/99% (winsorizing), mã hóa Binary, Frequency. Nếu viết thành hàm rời `impute_adult(X_train, X_test)` thì hàm phải nhận cả train lẫn test và người gọi phải nhớ truyền đúng. Muốn nhét vào `Pipeline` thì phải thành transformer.

### Nó làm gì

Một transformer là lớp có hai phương thức:

- `fit(X, y=None)`: **học** tham số từ `X` (chỉ gọi trên train) và lưu vào thuộc tính có đuôi `_` (quy ước của scikit-learn).
- `transform(X)`: **áp** những gì đã học lên `X` (train hay test đều được), **không học thêm**.

Kế thừa `BaseEstimator` (có `get_params`, `clone`) và `TransformerMixin` (cho sẵn `fit_transform`). Phác thảo cho `Winsorizer`:

```python
class Winsorizer(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.low_  = X.quantile(0.01)     # học ngưỡng từ train
        self.high_ = X.quantile(0.99)
        return self
    def transform(self, X):
        return X.clip(self.low_, self.high_, axis=1)   # áp ngưỡng đã học
```

Trong đồ án:

| Transformer | `fit` học gì | `transform` làm gì |
|---|---|---|
| `AdultImputer` | mode của `native-country` trên train | điền `"Unknown"` cho `workclass`, `"Unknown"`/`"Not-applicable"` cho `occupation`, mode cho `native-country` ([file 06](06_dien-khuyet.md)) |
| `Winsorizer` | phân vị 1% và 99% của từng cột số trên train | chặn giá trị vượt ngưỡng ([file 07](07_ngoai-lai.md)) |
| `BinaryEncoder`, `FrequencyEncoder` | bảng mã nhãn và tần suất | áp bảng mã (nhãn lạ ra 000 hoặc 0) ([file 09](09_ma-hoa.md)) |

Các transformer mới **gọi lại hoặc dùng chung hằng số** với `impute_adult` và `handle_outliers` đã dùng trong notebook 02, không chép lại logic. Nhờ vậy cùng một lựa chọn chỉ nằm ở một chỗ.

### Ưu điểm và nhược điểm

- **Ưu:** biến một thao tác tùy chỉnh thành một mảnh lắp được vào `Pipeline`; tách rõ "học" và "áp".
- **Nhược:** phải tự bảo đảm `transform` không học gì thêm (nếu lỡ tính ngưỡng trong `transform` thì rò rỉ ngay).

### Câu hỏi vấn đáp

**Vì sao `Winsorizer` phải tính phân vị trong `fit` mà không phải trong `transform`?**
Nếu tính trong `transform`, thì khi gọi trên test nó sẽ tính phân vị của **test**, tức dùng thông tin test và làm hai tập bị chặn bằng hai ngưỡng khác nhau. Tính trong `fit` (chỉ trên train) rồi dùng lại cho test là cách đúng.

**Thuộc tính `low_` có dấu gạch dưới cuối để làm gì?**
Là quy ước scikit-learn cho "thứ được học trong `fit`". Nhìn dấu đó biết thuộc tính chỉ tồn tại sau `fit`.

---

## 4. Thứ tự các bước và lý do

Pipeline của đồ án (đúng theo plan bước 10):

```
dữ liệu thô (14 cột, có NaN)
   │ 1. AdultImputer         điền giá trị thiếu (cột chữ)
   │ 2. Winsorizer           chặn ngoại lai (cột số)
   │ 3. chọn cột SELECTED_FEATURES (9 cột)
   │ 4. ColumnTransformer    chuẩn hóa cột số + mã hóa cột chữ (bỏ 2 cột trùng khít)
   │ 5. LogisticRegression(max_iter=1000, class_weight="balanced")
   ▼ xác suất `>50K`
```

Lý do của từng vị trí:

| Thứ tự | Vì sao bước này đứng trước bước kia |
|---|---|
| Điền khuyết **trước** mọi thứ | Phần lớn bước sau (mã hóa, mô hình) không chịu được NaN. Cột bị thiếu thật của Adult là cột chữ, nên điền ra nhãn (`"Unknown"`...) để mã hóa coi như một nhãn bình thường ([file 06](06_dien-khuyet.md)). |
| Chặn ngoại lai **trước** chuẩn hóa | Chuẩn hóa dựa vào min/max hoặc trung bình/độ lệch chuẩn, các số rất nhạy với giá trị cực đoan. `capital-gain` có giá trị 99999 (top-coding, 181 dòng) sẽ ép mọi giá trị còn lại về gần 0 sau Min-Max. Chặn trước thì thang đo phản ánh phần thân dữ liệu ([file 07](07_ngoai-lai.md), [file 08](08_chuan-hoa.md)). Riêng Quantile dựa trên hạng nên ít nhạy hơn, nhưng thứ tự vẫn nhất quán cho cả 6 cột. |
| Chọn cột **trước** chuẩn hóa và mã hóa | Không phí công mã hóa cột sẽ bỏ (`native-country` 41 nhãn là cột tốn nhất), và `ColumnTransformer` chỉ cần mô tả đúng 9 cột. Chọn cột chỉ **bỏ cột**, không học tham số từ dữ liệu trong pipeline (danh sách đã chốt ở bước 07 bằng CV trên train), nên đặt ở đâu cũng không rò rỉ. |
| Chuẩn hóa và mã hóa **sau** các bước làm sạch | Hai bước này học tham số (min/max, phân vị, bảng mã), nên cần dữ liệu đã sạch để tham số không bị méo bởi NaN hay ngoại lai. |
| Mô hình **cuối cùng** | Nhận ma trận số đã sẵn sàng. |

**Hai cột trùng khít.** Vì `impute_adult` đặt nhãn cho `workclass` và `occupation` cùng lúc, `workclass_Never-worked` ≡ `occupation_Not-applicable` (8 dòng) và `workclass_Unknown` ≡ `occupation_Unknown` (2233 dòng) ([file 09](09_ma-hoa.md): VIF = ∞). `make_categorical_encoder` bỏ hai cột `occupation_...`. Chỉ bỏ khi **cả hai** cột `workclass` và `occupation` đều còn trong tập chọn: nếu thiếu một trong hai thì chúng không còn là bản sao.

**Không đưa vào pipeline:**

- **Xóa dòng ngoại lai.** Transformer scikit-learn chỉ biến đổi giá trị, không thêm hay bớt số dòng của `X` khi `predict` (và `y` sẽ lệch dòng). Đồ án chọn chặn giá trị chứ không xóa nên vừa khớp vừa đúng với lựa chọn ở bước 04 ([file 07](07_ngoai-lai.md)).
- **Resampling (SMOTE, RUS).** Đồ án chọn `class_weight`, vốn là tham số của mô hình, không làm đổi dữ liệu nên không cần bước riêng và không thể rò rỉ ([file 12](12_mat-can-bang.md), mục 6 và 7). Nếu dùng SMOTE thì phải dùng `imblearn` Pipeline để chỉ resample ở fold huấn luyện.
- **PCA/t-SNE.** Đồ án không giảm chiều trong mô hình cuối (xem dòng "giảm chiều" ở bảng mục 6).

### Câu hỏi vấn đáp

**Vì sao chặn ngoại lai trước chuẩn hóa mà không phải sau?**
Chuẩn hóa như Min-Max dùng giá trị lớn nhất. Một giá trị cực đoan như `capital-gain` = 99999 làm mọi giá trị còn lại bị nén sát 0. Chặn trước thì min/max phản ánh phần thân dữ liệu.

**Vì sao điền khuyết đứng đầu pipeline?**
Mã hóa và mô hình không xử lý được NaN. Với cột chữ, điền nhãn thay thế để các bước sau xem như một nhãn bình thường.

**Vì sao không đưa SMOTE vào pipeline cuối?**
Vì mô hình cuối dùng `class_weight="balanced"`, không đổi dữ liệu. Nếu dùng SMOTE thì phải đặt trong `imblearn` Pipeline để chỉ tạo mẫu giả ở phần huấn luyện của từng fold.

---

## 5. Vì sao Pipeline chống rò rỉ dữ liệu

Ôn lại ([file 01](01_chia-du-lieu.md)): rò rỉ là khi thông tin từ tập kiểm tra lọt vào bước huấn luyện, làm điểm đánh giá đẹp hơn thực tế. Có hai lối rò rỉ trong tiền xử lý.

**Lối 1: `fit` bước tiền xử lý trên cả train lẫn test.** Ví dụ tính phân vị 99% của `capital-gain` trên toàn bộ 48842 dòng rồi mới chia. Pipeline đóng cửa lối này vì `pipe.fit(X_train, y_train)` chỉ nhìn thấy train; test chỉ đi qua `transform`.

**Lối 2: rò rỉ trong cross-validation.** Đây là lối khó thấy hơn. Giả sử ta tiền xử lý **toàn bộ train** (tính ngưỡng, mean, mã hóa) rồi mới chạy CV 5 fold. Khi đó fold kiểm tra đã "góp mặt" vào việc tính ngưỡng cho fold huấn luyện. Nhúng bước tiền xử lý vào `Pipeline` rồi đưa pipeline cho `cross_val_score` thì ở **mỗi** fold, toàn bộ chuỗi được `fit` lại chỉ trên phần huấn luyện của fold đó. Đây cũng là lý do mọi thí nghiệm CV ở [file 08](08_chuan-hoa.md), [file 09](09_ma-hoa.md), [file 10](10_lua-chon-dac-trung.md) đặt scaler/encoder trong `Pipeline`, và vì sao thí nghiệm cố tình sai ở [file 12](12_mat-can-bang.md) mục 7 (resample trước khi chia fold) lệch điểm: CV F1-macro 0.8204 so với test 0.7698.

Đồ án còn kiểm tra tính tái lập của pipeline cuối theo plan bước 10:

- xác suất dự đoán trên test của pipeline khớp (sai khác < 1e-9) với cấu hình `class_weight` làm **từng bước** ở phần 4 của notebook;
- dựng và `fit` hai lần cho kết quả giống nhau (cùng `RANDOM_STATE`);
- pipeline chạy được thẳng trên dữ liệu thô có NaN, không cần gọi `impute_adult` trước.

Ba kiểm tra này chứng minh pipeline không đổi kết quả của các bước trước, chỉ gói chúng lại.

### Câu hỏi vấn đáp

**Làm sao biết pipeline không làm khác so với làm từng bước?**
Vì notebook so xác suất dự đoán trên test của pipeline với cấu hình làm từng bước (sai khác < 1e-9), và so các chỉ số với số đã báo cáo ở bước 09.

**Nếu quên đặt scaler trong Pipeline mà chuẩn hóa trước khi CV thì sao?**
Mỗi fold kiểm tra đã góp vào trung bình/độ lệch chuẩn dùng để chuẩn hóa fold huấn luyện, nên điểm CV lạc quan hơn thực tế (lối rò rỉ thứ hai ở trên). Mức rò rỉ với scaler thường nhỏ, nhưng nguyên tắc không đổi, và với resampling hay target encoding thì lệch lớn hơn.

---

# Phần B. "Phao" ôn vấn đáp cho phần dữ liệu bảng

## 6. Bảng quyết định: bước → lựa chọn → căn cứ → phương án đã loại

Cách dùng: mỗi dòng trả lời "em chọn gì, vì sao, và vì sao không chọn cái khác". Số F1 nếu không ghi rõ là **F1 lớp `>50K`**. F1 của CV (5-fold trên train) và F1 trên test **khác nhau**, nên phần ghi chú nói rõ đo ở đâu.

### 6.1. Dữ liệu và EDA

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| Chọn tập dữ liệu | Adult (bảng, 14 thuộc tính: 6 số, 8 chữ) | 48842 bản ghi; thiếu lớn nhất 5.75% ở `occupation`; đủ điều kiện đề bài | — | [01](01_chia-du-lieu.md) |
| Chia dữ liệu | 80/20, **phân tầng** theo nhãn, `RANDOM_STATE = 42`; chia **trước** mọi phân tích | Train 39073, test 9769; tỉ lệ `>50K` 23.93% ở cả hai | Chia ngẫu nhiên thường: tỉ lệ lớp có thể lệch giữa hai tập. Phân tích trước khi chia: rò rỉ | [01](01_chia-du-lieu.md) |
| Kiểm định phân phối | D'Agostino-Pearson (dựa trên skewness và kurtosis) | Cả 6 cột số không chuẩn; skewness `capital-gain` 12.233, `capital-loss` 4.595, `fnlwgt` 1.425 | Shapiro-Wilk: n = 39073 quá lớn, p-value không còn tin được; chỉ dùng kèm Q-Q plot và độ lệch | [02](02_kiem-dinh-phan-phoi-chuan.md) |
| Tương quan | Pearson **và** Spearman, ngưỡng \|r\| > 0.9 | 0 cặp vượt ngưỡng; max Pearson 0.147, Spearman 0.168 | Chỉ Pearson: nhạy ngoại lai (`capital-gain`). Lưu ý: `education` ↔ `education-num` trùng một-một nhưng không hiện trên heatmap vì `education` là cột chữ | [03](03_tuong-quan.md) |

### 6.2. Giá trị thiếu

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| Cơ chế thiếu | `workclass`, `occupation`, `native-country` coi là **MAR** (giả định làm việc); dòng `Never-worked` là thiếu cấu trúc | Little's MCAR: d² = 1456.95, df = 24, p = 3.3e-293, 5 mẫu thiếu; `workclass` khác ở 5/6 cột số; `>50K`: 9.45% (thiếu) so với 24.80% (có), chi² 271.89, p = 4.4e-61; 8/8 dòng `Never-worked` không có `occupation` | Kết luận MCAR: Little bác bỏ; MNAR: không kiểm định được từ dữ liệu quan sát | [04](04_gia-tri-thieu-co-che.md), [05](05_kiem-dinh-co-che-thieu.md) |
| Điền cột số | MICE (không dùng trong pipeline vì Adult không có ô số thiếu thật) | RMSE (thiếu nhân tạo 10% MCAR): MICE 0.9890, mean 0.9994, median 1.0063, mode 1.0242, k-NN k=5 1.1396; MICE thắng mean ở 10/10 lần lặp (hiệu −0.0100 ± 0.0012); MICE 0.13 s, k-NN ~30 s | k-NN: chậm hơn 200 lần và RMSE kém hơn mean. Mean/median/mode: bỏ qua quan hệ giữa các cột | [06](06_dien-khuyet.md) |
| Điền cột chữ | `"Unknown"` cho `workclass`; `"Unknown"`/`"Not-applicable"` cho `occupation`; **mode** (`United-States`) cho `native-country` | Mode đúng: `workclass` 75.16%, `occupation` **13.21%**, `native-country` **91.52%**; `occupation` thiếu 2241 (gồm 8 `Not-applicable`); `native-country` thiếu không liên quan thu nhập (25.73% so với 23.89%, p = 0.284) | Điền mode cho mọi cột: mode `occupation` sai 87% và xóa mất thông tin "thiếu có ý nghĩa" (MAR). Xóa dòng: mất ít nhất ~5.7% dữ liệu và làm lệch tỉ lệ `>50K` (nhóm thiếu `workclass` chỉ 9.45% là `>50K`) | [06](06_dien-khuyet.md) |

### 6.3. Ngoại lai và chuẩn hóa

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| Ngoại lai | **Chặn** giá trị (capping) ở phân vị 1%/99% học trên train; không xóa dòng | Tập ngoại lai của Isolation Forest (3 mức) và DBSCAN có `>50K` ≥ 2 × 23.93%: ngoại lai ở Adult là người giàu, không phải lỗi; 2555 dòng (6.54%) bị đổi; `capital-gain` > 15024: 296 dòng, 97.64% là `>50K` | Xóa dòng: mất đúng nhóm có thông tin nhất. IQR máy móc gắn cờ 41.39% dòng (do `capital-*` có IQR = 0) và Z-score 8.41%: quá nhiều để gọi là "ngoại lai". LOF chỉ giao với phương pháp khác Jaccard 0.02–0.13 | [07](07_ngoai-lai.md) |
| Chuẩn hóa | **Quantile uniform** cho `age`, `fnlwgt`, `education-num`, `hours-per-week`; **Min-Max** cho `capital-gain`, `capital-loss` | F1 5-fold (hồi quy logistic, cột số): **0.5211 ± 0.0083**, so với không chuẩn hóa 0.5049 (hơn ở 5/5 fold); Quantile đưa skewness 4 cột về ~0 (0.007, −0.015, 0.051, 0.024) | Quantile normal 0.4621 (kém nhất). Quantile cho cả `capital-*`: 0.4907 (hơn 90% giá trị bằng 0 nên Quantile chỉ tạo các bậc thang). Z-score 0.5046, Robust 0.5046 (IQR = 0 ở `capital-*`, `scale_` = 1), Min-Max 0.5038: không cải thiện | [08](08_chuan-hoa.md) |

### 6.4. Mã hóa, chọn đặc trưng, giảm chiều

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| Mã hóa | **One-Hot `drop="first"`** cho 6 cột chữ ≤ 20 nhãn, **Binary** cho `native-country` (41 nhãn); 51 cột (bỏ thêm 2 cột trùng khít còn 49 khi đủ 13 cột) | F1 5-fold: Binary 0.6645, One-Hot đủ cột 0.6652, `drop="first"` 0.6658, Target 0.6549, Frequency 0.6228, Ordinal **0.5687** | Ordinal: tạo thứ tự giả (F1 thấp nhất). One-Hot đủ cột: 92 cột, VIF = ∞ (bẫy biến giả). Target: F1 0.6549, thấp hơn One-Hot ~0.01 và dễ rò rỉ (cần cross-fitting). Frequency: nhãn khác nhau cùng tần suất bị gộp. One-Hot cho `native-country`: thêm ~40 cột thưa | [09](09_ma-hoa.md) |
| Đa cộng tuyến | Bỏ 2 cột trùng khít do điền khuyết (`occupation_Unknown`, `occupation_Not-applicable`) | VIF: One-Hot đủ cột = ∞ (rank_deficit 9); Ordinal max 1.68; Frequency max 2.22; Target max 16.57 (`relationship`, `marital-status`) | Chỉ xét \|r\| > 0.9 theo cặp (file 03): bỏ sót cộng tuyến giữa nhiều cột | [09](09_ma-hoa.md), [03](03_tuong-quan.md) |
| Chọn đặc trưng | **Gradient Boosting importance**, k = 9; bỏ `fnlwgt`, `race`, `sex`, `native-country` | F1 CV của k = 9: 0.6620 ± 0.0016, trong 1 độ lệch chuẩn so với tốt nhất (ngưỡng 0.6597); test: 0.6654 (9 cột) so với 0.6676 (cả 13 cột), chênh 0.0022 | RF impurity: xếp `fnlwgt` hạng 1 (0.180) nhưng permutation chỉ hạng 10 (F1 giảm 0.0046), tức thiên lệch. ANOVA F: `fnlwgt` η = 0.0054, p = 0.286 (loại đúng, nhưng chỉ nhìn từng cột riêng). RFECV: chọn 10 cột, F1 0.6661, lâu hơn (~25 s). Cả 5 phương pháp đều giữ cặp `marital-status`/`relationship` (VIF 34) | [10](10_lua-chon-dac-trung.md) |
| Giảm chiều | **Không** đưa PCA/t-SNE vào mô hình cuối | PCA cần 35/38/44 thành phần cho 90/95/99% phương sai trên 49 cột: giảm ít; F1 35 thành phần 0.6633, 49 thành phần 0.6644 (không tăng); PC1 (8.60% phương sai) toàn là bit `native-country`; silhouette PCA 2D 0.1265, t-SNE 0.047–0.052 | PCA: khó giải thích cột (trộn các cột), ít giảm được vì One-Hot thưa. t-SNE: không có `transform` cho dữ liệu mới, chỉ để vẽ. UMAP: không làm (nêu lý do trong notebook) | [11](11_giam-chieu.md) |

### 6.5. Mất cân bằng lớp và mô hình cuối

| Bước | Lựa chọn | Căn cứ (con số) | Phương án đã loại và vì sao | Tài liệu |
|---|---|---|---|---|
| Mất cân bằng | **`class_weight="balanced"`** trong hồi quy logistic (người dùng chọn ở bước 10) | Tỉ số lớp 3.18 : 1 (29724 / 9349). Test: **F1 0.6765** (so với baseline 0.6654), recall 0.8242 (so với 0.6099), AUC 0.9071 (so với 0.9075) | **Baseline** (không xử lý): F1-macro cao hơn (**0.7857** so với 0.7717) và precision cao hơn (0.7320 so với 0.5737), nhưng recall chỉ 0.610 (so với 0.824). Chọn `class_weight` vì chương 3 dùng F1 lớp `>50K` làm thước đo chính. Đánh đổi: precision 0.732 → 0.574, F1-macro 0.7857 → 0.7717, AUC gần như không đổi. SMOTENC (F1 0.6766 ≈ `class_weight`, nhưng phức tạp hơn và phải đặt trong pipeline riêng), RUS (0.6746, bỏ dữ liệu), SMOTE sau One-Hot (0.6745), ADASYN (0.6634, thấp hơn baseline) | [12](12_mat-can-bang.md) |
| Vì sao không chỉ resample | Chỉ resample trong fold huấn luyện (nếu dùng); `class_weight` không đổi dữ liệu | Cấu hình sai có chủ đích: CV F1-macro 0.8204 so với test 0.7698 (lệch 0.0506); CV đúng 0.7735 | Resample trước khi chia fold: rò rỉ | [12](12_mat-can-bang.md), [01](01_chia-du-lieu.md) |
| **Mô hình cuối** | `LogisticRegression(max_iter=1000, class_weight="balanced")` trong **một `Pipeline`** | Xem dòng mất cân bằng; test: F1 0.6765, F1-macro 0.7717, AUC 0.9071. Pipeline tái lập đúng các số này (sai khác xác suất < 1e-9) | Làm từng bước bằng tay: dễ rò rỉ, khó tái lập | mục 1–5 ở trên |

### Ba con số nên thuộc lòng

1. **39073 / 9769**, tỉ lệ `>50K` **23.93%**: chia 80/20 phân tầng, `RANDOM_STATE = 42`.
2. **F1 0.6765 so với 0.6654** (test): `class_weight` so với baseline; đánh đổi precision 0.574 so với 0.732.
3. **9 cột** trong 13 cột gốc (`SELECTED_FEATURES`): bỏ `fnlwgt`, `race`, `sex`, `native-country`; F1 CV 0.6620 ± 0.0016.

### Lưu ý khi đối chiếu số

- Có **nhiều loại F1** cùng xuất hiện: F1 CV 5-fold trên train (0.5211 chuẩn hóa, 0.6645 mã hóa, 0.6620 chọn đặc trưng) và F1 test (0.6654, 0.6765). Các F1 CV ở các bước khác nhau **không so với nhau được** vì mô hình và tập cột khác nhau (thí nghiệm chuẩn hóa chỉ dùng cột số nên F1 chỉ ~0.52, còn thí nghiệm mã hóa và chọn đặc trưng đã có cột chữ nên ~0.66).
- F1 baseline trên test là **0.6654** (9 cột chọn lọc), còn F1 CV mã hóa 0.6645 là của 13 cột trên train: gần nhau nhưng là hai phép đo.
- Mô hình ở thí nghiệm mất cân bằng dùng 9 cột đã chọn, chuẩn hóa và mã hóa như pipeline cuối.

## 7. Câu hỏi vấn đáp tổng hợp

**Tóm tắt pipeline của em trong 30 giây?**
Dữ liệu thô vào, điền giá trị thiếu (nhãn `Unknown` cho cột chữ), chặn ngoại lai ở phân vị 1%/99%, chọn 9 cột, chuẩn hóa cột số (Quantile uniform cho 4 cột, Min-Max cho `capital-*`), mã hóa cột chữ (One-Hot, Binary cho `native-country`), rồi hồi quy logistic có `class_weight="balanced"`. Tất cả nằm trong một `Pipeline`, `fit` trên train, test chỉ `transform`.

**Vì sao chọn `class_weight` thay vì baseline, khi baseline có F1-macro cao hơn?**
Em dùng F1 của lớp `>50K` làm thước đo chính (lớp thiểu số là lớp quan tâm). Theo thước đo đó `class_weight` tốt hơn: 0.6765 so với 0.6654, recall 0.824 so với 0.610. Đổi lại precision giảm 0.732 → 0.574 và F1-macro giảm 0.7857 → 0.7717; AUC gần như không đổi nên khả năng xếp hạng như nhau, chỉ là điểm cắt khác. Nếu ưu tiên precision hoặc F1-macro thì baseline hợp hơn.

**Vì sao chặn ngoại lai mà không xóa?**
Vì ngoại lai của Adult chủ yếu là người thu nhập cao thật: `capital-gain` trên 15024 có 296 dòng, 97.64% là `>50K`. Xóa là xóa đúng thông tin cần dự đoán. Chặn giữ lại dòng, chỉ kéo giá trị về ngưỡng 99%.

**Vì sao Quantile cho 4 cột nhưng Min-Max cho `capital-*`?**
Hơn 90% giá trị `capital-gain`/`capital-loss` bằng 0 (91.8%, 95.4%), Quantile chỉ tạo bậc thang trên đống giá trị trùng. F1 CV: Quantile cho cả `capital-*` 0.4907, so với cấu hình chọn 0.5211.

**Vì sao không dùng PCA?**
PCA cần 35 thành phần để giữ 90% phương sai trên 49 cột: giảm không đáng kể. F1 không tăng (0.6633 so với 0.6644). PC1 chỉ là bit mã hóa `native-country`, khó giải thích. Chọn đặc trưng cho kết quả tương đương mà còn giữ nguyên ý nghĩa cột.

**Làm sao em biết pipeline không rò rỉ dữ liệu?**
Mọi tham số học được (nhãn mode, phân vị chặn, min/max, bảng Quantile, bảng mã Binary) nằm trong `fit` của các transformer, và `fit` chỉ gọi với train. Em còn kiểm tra tái lập: xác suất test khớp với cấu hình làm từng bước (< 1e-9) và hai lần `fit` cho cùng kết quả.

**Pipeline này có hạn chế gì khi gặp dữ liệu mới?**
Nếu dữ liệu mới có nhãn chưa từng thấy ở cột chữ thì One-Hot/Binary cần cấu hình xử lý nhãn lạ (Binary trả 000, Frequency trả 0 trong code đồ án). Nếu phân phối thay đổi nhiều thì ngưỡng chặn và Quantile học từ train có thể không còn hợp.
