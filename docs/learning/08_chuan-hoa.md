# 08. Chuẩn hóa (scaling)

Tài liệu cho [bước 05](../plans/05_chuan-hoa.md). Dữ liệu đầu vào của bước này là `X_train_clean` / `X_test_clean`: 6 cột số của Adult sau khi đã điền khuyết (bước 03) và **chặn giá trị 1%/99%** (bước 04, xem [file 07](07_ngoai-lai.md)).

Câu hỏi của file: **6 cột số có đơn vị và thang đo rất khác nhau; làm sao đưa chúng về mặt bằng chung, và cách nào hợp với từng cột?**

Kiến thức nền: skewness, IQR, phân vị, z-score, kiểm định giả thuyết, p-value ở [file 02](02_kiem-dinh-phan-phoi-chuan.md); `fit` chỉ trên train, rò rỉ dữ liệu ở [file 01](01_chia-du-lieu.md); k-NN, khoảng cách Euclid ở [file 06](06_dien-khuyet.md); capping, IQR = 0 ở [file 07](07_ngoai-lai.md); Mann-Whitney, Chi-square ở [file 05](05_kiem-dinh-co-che-thieu.md).

Thứ tự đọc: vì sao cần chuẩn hóa → Min-Max, Z-score, Robust → Quantile → phép tuyến tính không đổi hình dạng → so sánh 5 bộ → Levene → violin plot → cross-validation, F1.

**Về số liệu.** Các ví dụ nhỏ `[2, 4, 6, 8, 100]` và hai nhóm A, B là **tính tay** để hiểu công thức. Các mục "**Trên Adult**" lấy số thật từ phần `## 3. Chuẩn hóa` của [book/02_preprocessing_tabular.ipynb](../../book/02_preprocessing_tabular.ipynb) (train n = 39073, sau điền khuyết và capping ở bước 04). Mục 10 tổng hợp kết quả và lựa chọn cuối cùng.


---

## 1. Vì sao cần chuẩn hóa

### Vấn đề đặt ra

6 cột số của Adult có thang đo rất khác nhau:

| Cột | Khoảng giá trị (sau capping, nếu đã biết) |
|---|---|
| `age` | 17 → 74 |
| `education-num` | 1 → 16 |
| `hours-per-week` | 8 → 80 |
| `capital-gain` | 0 → 15024 (`capital-loss` cũng nhiều số 0, thang cỡ nghìn) |
| `fnlwgt` | 27126 → 508004 |

Mô hình **dựa trên khoảng cách hoặc gradient** sẽ bị cột có số lớn "nuốt" các cột còn lại.

**Ví dụ k-NN** (khoảng cách Euclid, xem [file 06](06_dien-khuyet.md)). Ba người, hai đặc trưng (`age`, `capital-gain`):

- A = (30, 0), B = (60, 0), C = (31, 2000).
- d(A, B) = √(30² + 0²) = 30.
- d(A, C) = √(1² + 2000²) ≈ 2000.

Về tuổi, C gần A hơn B rất nhiều (31 so với 30). Nhưng k-NN lại coi B gần A hơn C gấp ~67 lần, chỉ vì `capital-gain` có đơn vị lớn. Cột `age` gần như bị bỏ qua.

**Mô hình dùng gradient** (hồi quy logistic, mạng nơ-ron): hệ số của cột có số lớn phải rất nhỏ, còn cột có số nhỏ thì hệ số lớn. Việc tối ưu bằng gradient trở nên chậm và dễ dao động. Ngoài ra, các mô hình có **điều chuẩn** (regularization, phạt hệ số lớn) sẽ phạt các cột không công bằng, tùy theo đơn vị.

**Mô hình cây** (decision tree, random forest) thì khác: cây chỉ hỏi "x có lớn hơn ngưỡng t không?", nên không đổi khi biến đổi tăng dần (đơn điệu) từng cột. Cây **không cần** chuẩn hóa.

### Chuẩn hóa không làm gì

Chuẩn hóa chỉ đổi **thang đo** (và, với Quantile, đổi cả hình dạng). Nó không điền thiếu, không bỏ ngoại lai, không thêm thông tin. Vì vậy ngoại lai phải được xử lý **trước** (đã làm ở bước 04), nếu không các bộ chuẩn hóa nhạy với ngoại lai (Min-Max, Z-score) sẽ bị méo.

### Câu hỏi vấn đáp
- **Mô hình nào cần chuẩn hóa, mô hình nào không?** Cần: k-NN, SVM, hồi quy có điều chuẩn, mạng nơ-ron, PCA (dựa trên khoảng cách/phương sai/gradient). Không cần: cây, random forest, gradient boosting (chỉ so sánh với ngưỡng).
- **Chuẩn hóa xong dữ liệu có "đẹp" hơn không?** Chưa chắc. Chỉ đổi thang đo. Muốn đổi hình dạng (bớt lệch) cần phép phi tuyến như Quantile.

---

## 2. Min-Max, Z-score, Robust

Ba bộ này đều có dạng **phép tuyến tính**: `x' = (x − a) / b`, tức trừ một hằng số rồi chia một hằng số. Chúng chỉ khác nhau ở cách chọn `a` (tâm) và `b` (thước đo độ rộng).

### Ví dụ chung (tính tay)

Một cột giả có 5 giá trị, giá trị cuối là ngoại lai:

```
x = [2, 4, 6, 8, 100]
```

Các số cần dùng: min = 2, max = 100; trung bình μ = 24; độ lệch chuẩn σ = √(((−22)² + (−20)² + (−18)² + (−16)² + 76²) / 5) = √1448 ≈ 38.05 (chia cho n, đây là cách `StandardScaler` của scikit-learn tính, tức phương sai tổng thể); trung vị = 6, Q1 = 4, Q3 = 8, IQR = 4.

### 2.1. Min-Max

**Nó làm gì.** Co giãn để giá trị nhỏ nhất → 0, lớn nhất → 1:

```
x' = (x − min) / (max − min)
```

`min`, `max` là giá trị nhỏ nhất, lớn nhất của cột (học từ train).

**Ví dụ.** `x' = (x − 2) / 98`:

```
[0, 0.020, 0.041, 0.061, 1]
```

**Ưu điểm.** Kết quả nằm trong [0, 1], dễ diễn giải, giữ nguyên hình dạng phân phối.

**Nhược điểm.** `min` và `max` là hai giá trị **nhạy nhất với ngoại lai**. Ở ví dụ, một số 100 khiến bốn giá trị còn lại bị nén vào [0, 0.061]: gần như không còn phân biệt được. Trên **test**, giá trị nằm ngoài [min, max] của train sẽ rơi ra ngoài [0, 1] (ví dụ −0.1 hay 1.2): đây là hành vi bình thường, không phải lỗi.

### 2.2. Z-score (StandardScaler)

**Nó làm gì.** Đưa về trung bình 0, độ lệch chuẩn 1 (z-score đã học ở [file 02](02_kiem-dinh-phan-phoi-chuan.md)):

```
x' = (x − μ) / σ
```

**Ví dụ.** `x' = (x − 24) / 38.05`:

```
[−0.578, −0.526, −0.473, −0.420, 1.997]
```

Trung bình ≈ 0, độ lệch chuẩn = 1 (chính xác là 1 theo công thức chia n).

**Ưu điểm.** Phổ biến, hợp với mô hình tuyến tính và PCA; không bị ép vào đoạn cố định như Min-Max.

**Nhược điểm.** μ và σ **cũng bị ngoại lai kéo** (ở ví dụ, ngoại lai 100 làm σ = 38 trong khi bốn điểm còn lại chỉ cách nhau 2). Z-score không giới hạn giá trị: một điểm vẫn có thể có z = 20. Nó cũng không làm phân phối "chuẩn" như cái tên gợi ý: hình dạng giữ nguyên, chỉ đổi thang đo.

### 2.3. Robust Scaling

**Nó làm gì.** Dùng trung vị và IQR thay cho trung bình và độ lệch chuẩn:

```
x' = (x − trung vị) / IQR
```

Trung vị và IQR gần như không bị ngoại lai kéo, nên gọi là "bền" (robust).

**Ví dụ.** `x' = (x − 6) / 4`:

```
[−1, −0.5, 0, 0.5, 23.5]
```

Bốn giá trị "bình thường" nằm trong [−1, 0.5], tức vẫn phân biệt rõ; ngoại lai thì vẫn xa (23.5), không bị nén vào chung. So với Min-Max ở trên (bốn giá trị bị nén vào [0, 0.061]), phần "thân" được giữ rộng rãi hơn nhiều.

**Nhược điểm: IQR = 0.** Sau capping, `capital-gain` và `capital-loss` vẫn có hơn 90% giá trị bằng 0, nên Q1 = Q3 = 0 và IQR = 0. Chia cho 0 là không được: scikit-learn đặt thang đo bằng 1 trong trường hợp này, tức Robust chỉ **trừ trung vị (0)** mà **không co giãn**. Hai cột này giữ nguyên giá trị gốc (0 → 15024), trong khi các cột khác nằm quanh vài đơn vị. **Trên Adult**: `RobustScaler.scale_` của `capital-gain` và `capital-loss` đều bằng **1.0**; hai cột giữ nguyên khoảng 0 → 15024 và 0 → 1980, trong khi các cột khác nằm trong vài đơn vị. Đây là điểm cần nhớ khi vấn đáp: Robust Scaling không phải lúc nào cũng "bền", nó hỏng khi cột có hơn nửa giá trị trùng nhau (zero-inflated, xem [file 02](02_kiem-dinh-phan-phoi-chuan.md)).

### Câu hỏi vấn đáp
- **Min-Max, Z-score, Robust khác nhau ở đâu?** Cùng là `(x − tâm) / thước đo`. Min-Max dùng (min, max − min), Z-score dùng (μ, σ), Robust dùng (trung vị, IQR). Cách chọn càng ít phụ thuộc cực trị thì càng bền với ngoại lai.
- **Vì sao Z-score không làm dữ liệu phân phối chuẩn?** Vì nó chỉ trừ và chia hằng số (phép tuyến tính), hình dạng không đổi (mục 4).

---

## 3. Quantile Transform

### Vấn đề đặt ra

Ba bộ tuyến tính không sửa được **độ lệch** của phân phối. Ở chương 1, `capital-gain` có skewness 12.2 và `fnlwgt` 1.42. Sau capping (bước 04) các số này nhỏ hơn (`capital-gain` 4.639, `fnlwgt` 0.785), nhưng dù chuẩn hóa tuyến tính, đuôi dài vẫn còn nguyên. Cần phép biến đổi **phi tuyến**.

### Nó làm gì

Với mỗi giá trị x, tính **hạng phân vị** của nó trong dữ liệu train: x đứng ở phần trăm thứ mấy (xem phân vị ở [file 02](02_kiem-dinh-phan-phoi-chuan.md)). Rồi ánh xạ hạng đó sang phân phối đích:

- **Uniform**: giữ nguyên hạng phân vị, kết quả nằm trong [0, 1] và có hình dạng **phẳng** (đều).
- **Normal**: đưa hạng phân vị `p` qua hàm phân vị ngược của phân phối chuẩn chuẩn tắc `Φ⁻¹(p)`, kết quả có hình chuông.

Triển khai: `QuantileTransformer(output_distribution="uniform")` hoặc `"normal"`. Mặc định `n_quantiles=1000` (dùng 1000 mốc phân vị để nội suy; ghi lại khi báo cáo) và tính trên một mẫu con (`subsample`) nếu dữ liệu rất lớn.

**Ví dụ (tính tay).** Cùng `x = [2, 4, 6, 8, 100]`. Hạng phân vị của 5 giá trị (từ nhỏ đến lớn) là 0, 0.25, 0.5, 0.75, 1:

```
Uniform: [0, 0.25, 0.5, 0.75, 1]
Normal : [−5.2, −0.674, 0, 0.674, 5.2]
```

(Hạng 0 và 1 đi qua `Φ⁻¹` ra −∞ và +∞, nên scikit-learn chặn ở khoảng ±5.2.) Ngoại lai 100 giờ chỉ còn "lớn nhất" chứ không còn xa hơn: khoảng cách 8 → 100 bị nén bằng khoảng cách 6 → 8. Đuôi bị ép lại.

Đây chính là Q-Q plot ([file 02](02_kiem-dinh-phan-phoi-chuan.md)) được "kéo thẳng": Q-Q plot đặt phân vị mẫu cạnh phân vị lý thuyết; Quantile normal thay mỗi giá trị bằng phân vị lý thuyết tương ứng, nên điểm nằm đúng trên đường thẳng.

### Ưu điểm và nhược điểm

**Ưu điểm.** Giảm mạnh độ lệch và ảnh hưởng của ngoại lai (đuôi bị ép). Không cần giả định hình dạng.

**Nhược điểm.**
1. **Mất thông tin khoảng cách.** Chỉ còn **thứ tự**. Chênh lệch giữa 8 và 100 không còn phản ánh trong kết quả. Với cột mà độ lớn có ý nghĩa, mất mát là thật.
2. **Dữ liệu dồn một giá trị tạo ra "bậc thang".** Nếu hơn 90% `capital-gain` bằng 0, mọi số 0 có chung một hạng phân vị, nên phải bị gom thành **một cục** có cùng giá trị, không trải đều được. Chỉ phần ít ỏi còn lại được rải ra.

   **Trên Adult** (đo thật trên train): `capital-gain` có 91.84% và `capital-loss` 95.36% giá trị bằng 0. Dưới Quantile uniform, số 0 vẫn là 0 và các giá trị khác 0 bị nén vào [0.920, 1] (`capital-gain`) và [0.954, 1] (`capital-loss`). Skewness của `capital-gain` chỉ giảm từ 4.639 xuống 3.060, `capital-loss` từ 4.416 xuống 4.313. Dưới Quantile normal, các số 0 thành −5.199 (mức chặn của `Φ⁻¹`), các giá trị khác 0 bắt đầu từ 1.406 và 1.687: hai cục cách nhau hơn 6 đơn vị, không có hình chuông. Khi đó cái "bậc thang" là thật và lớn.

   Ngược lại, với `age`, `fnlwgt`, `hours-per-week` (ít giá trị trùng hơn), Quantile uniform đưa skewness về gần 0: 0.007, −0.015, 0.024; `education-num` 0.051. Riêng `hours-per-week` có 46% người làm đúng 40 giờ nên vẫn có một dải hẹp (cục) tại giá trị 0.47: khoảng cách giữa 39, 40, 41 giờ không còn nghĩa như cũ.
3. Là phép **phi tuyến**, nên làm đổi quan hệ giữa các cột và đổi các thống kê như Levene (mục 7).

### Câu hỏi vấn đáp
- **Quantile Transform làm gì với ngoại lai?** Ép chúng về vị trí "lớn nhất"/"nhỏ nhất", không còn xa nữa. Vì dựa trên thứ hạng, nó bền với ngoại lai.
- **Uniform khác Normal chỗ nào?** Cùng dựa trên hạng phân vị. Uniform giữ nguyên hạng (phẳng); Normal biến hạng thành điểm z của phân phối chuẩn (chuông).

---

## 4. Phép tuyến tính không đổi hình dạng phân phối

Đây là ý quan trọng khi vấn đáp.

**Phát biểu.** Min-Max, Z-score và Robust đều có dạng `x' = (x − a) / b` với `b > 0`. Phép biến đổi này **không đổi hình dạng** phân phối: chỉ dịch (trừ `a`) và phóng to/thu nhỏ (chia `b`) trục hoành. Đồ thị histogram giống hệt, chỉ khác nhãn trục.

**Hệ quả với skewness.** Skewness (độ lệch, [file 02](02_kiem-dinh-phan-phoi-chuan.md)) là `E[(x − μ)³] / σ³`. Dịch không đổi `x − μ`, còn nhân với `1/b` ở tử (mũ 3) và mẫu (σ cũng nhân với `1/b`, mũ 3) triệt tiêu nhau. Vậy:

```
skewness(Min-Max) = skewness(Z-score) = skewness(Robust) = skewness(gốc)
```

Tức, bất kể dùng bộ tuyến tính nào, skewness vẫn giữ nguyên.

**Trên Adult** (bảng `scaling_summary`): skewness của Min-Max, Z-score, Robust giống hệt bản gốc, chênh lệch lớn nhất chỉ 3.55e-15 (sai số làm tròn). Các giá trị gốc sau capping: `age` 0.489, `fnlwgt` 0.785, `education-num` −0.253, `capital-gain` 4.639, `capital-loss` 4.416, `hours-per-week` 0.017. (Khác số ở chương 1, ví dụ `age` 0.56, vì đã điền khuyết và chặn giá trị.) Chỉ Quantile mới đổi skewness.

**Ý nghĩa.** Chọn giữa ba bộ tuyến tính chỉ là chọn **thang đo**, không phải chọn **hình dạng**. Nếu mục tiêu là bớt lệch, ba bộ này không giúp.

---

## 5. So sánh 5 bộ chuẩn hóa

Theo thứ tự xuất hiện:

| Tiêu chí | Min-Max | Z-score | Robust | Quantile uniform | Quantile normal |
|---|---|---|---|---|---|
| Công thức | `(x − min) / (max − min)` | `(x − μ) / σ` | `(x − trung vị) / IQR` | hạng phân vị `p` | `Φ⁻¹(p)` |
| Tuyến tính? | Có | Có | Có | Không | Không |
| Đổi hình dạng (skewness)? | Không | Không | Không | Có (về phẳng) | Có (về chuông) |
| Khoảng giá trị | [0, 1] trên train | không giới hạn | không giới hạn | [0, 1] | khoảng [−5.2, 5.2] |
| Nhạy ngoại lai | Rất nhạy (min, max) | Nhạy (μ, σ) | Bền (trung vị, IQR) | Rất bền (chỉ dùng hạng) | Rất bền |
| Giữ khoảng cách giữa các giá trị | Có (tỉ lệ) | Có (tỉ lệ) | Có (tỉ lệ) | Không | Không |
| Hỏng khi | max = min | σ = 0 | IQR = 0 (đặt thang 1, không co giãn) | giá trị dồn một cục (bậc thang) | như uniform |
| Ví dụ từ `[2,4,6,8,100]` | `[0, .02, .04, .06, 1]` | `[−.58, −.53, −.47, −.42, 2.0]` | `[−1, −.5, 0, .5, 23.5]` | `[0, .25, .5, .75, 1]` | `[−5.2, −.67, 0, .67, 5.2]` |

Gợi ý ban đầu (chương 1): cột lệch nặng hoặc zero-inflated → Quantile hoặc Robust. Kết quả thật ở mục 10 cho thấy gợi ý này **đúng cho 4 cột thường** nhưng **sai cho `capital-*`**: ở đó Quantile làm F1 giảm, Min-Max mới phù hợp.

---

## 6. So sánh với phương pháp đã học

### 6.1. Robust Scaling so với quy tắc IQR ([file 07](07_ngoai-lai.md))

Cùng dùng IQR, nhưng cho **hai việc khác nhau**:

| | Quy tắc IQR ([file 07](07_ngoai-lai.md)) | Robust Scaling |
|---|---|---|
| Dùng để | Gắn cờ ngoại lai: x ngoài `[Q1 − 1.5·IQR, Q3 + 1.5·IQR]` | Đổi thang đo cả cột: `(x − trung vị) / IQR` |
| Kết quả | Mỗi dòng: bình thường / ngoại lai | Mỗi giá trị: một số mới |
| Có bỏ hay đổi dữ liệu? | Không đổi giá trị (chỉ gắn cờ; việc loại hay chặn là bước sau) | Đổi mọi giá trị |
| Khi IQR = 0 | Ngưỡng dưới = ngưỡng trên = 0, mọi giá trị khác 0 đều bị gắn cờ (xem phần IQR = 0 và `capital-*` ở [file 07](07_ngoai-lai.md)) | Thang đo bị đặt bằng 1, không co giãn |

Cùng một nguyên nhân (IQR = 0 vì zero-inflated) làm hỏng cả hai. Bài học chung: các công cụ dựa trên IQR chỉ đáng tin khi hơn nửa dữ liệu không trùng nhau.

### 6.2. Quantile normal so với kiểm định phân phối chuẩn ([file 02](02_kiem-dinh-phan-phoi-chuan.md))

| | Shapiro-Wilk, D'Agostino-Pearson | Quantile normal |
|---|---|---|
| Vai trò | **Chẩn đoán**: dữ liệu có chuẩn không? Trả lời có/không (p-value) | **Biến đổi**: ép dữ liệu thành dạng chuông |
| Thay đổi dữ liệu? | Không | Có |
| Khi nào dùng | Trước chuẩn hóa (chương 1), để chọn phương pháp | Là một lựa chọn chuẩn hóa |

Chúng bổ trợ nhau: kiểm định cho thấy cột nào lệch (nên cân nhắc Quantile), còn Quantile normal làm cho cột trông chuẩn hơn. Lưu ý: notebook **không chạy lại kiểm định phân phối chuẩn** sau chuẩn hóa, nên đây chỉ là suy luận. Bằng chứng gián tiếp: skewness của `age`, `fnlwgt`, `hours-per-week` sau Quantile về gần 0, nhưng `capital-*` vẫn là hai cục (mục 3), nên chắc chắn không phải chuông. Kiểm định chuẩn trên n rất lớn nhạy (xem power ở [file 02](02_kiem-dinh-phan-phoi-chuan.md)), nên nên xem thêm biểu đồ, không chỉ p-value.

---

## 7. Levene's test và đồng nhất phương sai

### Vấn đề đặt ra

Nhiều kiểm định và mô hình (ANOVA, hồi quy tuyến tính, LDA) giả định các nhóm có **phương sai bằng nhau**. Tính chất này gọi là **đồng nhất phương sai** (homoscedasticity); trái lại là **bất đồng nhất phương sai** (heteroscedasticity). Cần một kiểm định để hỏi: các nhóm có độ phân tán như nhau không?

(Phương sai = trung bình bình phương độ lệch so với trung bình = σ², xem [file 05](05_kiem-dinh-co-che-thieu.md).)

### Nó làm gì

**Levene's test** kiểm định:
- H0: phương sai của k nhóm **bằng nhau**.
- H1: có ít nhất một nhóm phương sai khác.

**Các bước:**

1. Với mỗi nhóm i, tính **độ lệch tuyệt đối** của mỗi giá trị so với tâm của nhóm: `z_ij = |x_ij − tâm_i|`.
2. Chạy ANOVA một chiều (so trung bình giữa các nhóm) trên các `z_ij`. Ý tưởng: nhóm nào phân tán rộng thì `z` trung bình lớn hơn.
3. Thống kê W theo phân phối F với bậc tự do (k − 1, N − k), N là tổng số quan sát. Giá trị W lớn, p-value nhỏ → bác bỏ H0.

**Biến thể Brown-Forsythe:** tâm = **trung vị** (`center="median"` trong `scipy.stats.levene`), thay vì trung bình. Bền hơn khi dữ liệu không chuẩn hoặc lệch. Với dữ liệu lệch nặng như Adult, nên dùng bản này.

### Ví dụ tính tay

Hai nhóm: A = [1, 2, 3, 4, 5], B = [2, 4, 6, 8, 10]. Phương sai mẫu của A = 2.5, B = 10 (gấp 4 lần).

- Trung vị: A = 3, B = 6.
- `z_A = [2, 1, 0, 1, 2]` (trung bình 1.2); `z_B = [4, 2, 0, 2, 4]` (trung bình 2.4); trung bình chung = 1.8.
- Tử (giữa các nhóm) = 5·(1.2 − 1.8)² + 5·(2.4 − 1.8)² = 3.6.
- Mẫu (trong các nhóm) = (0.64 + 0.04 + 1.44 + 0.04 + 0.64) + (2.56 + 0.16 + 5.76 + 0.16 + 2.56) = 2.8 + 11.2 = 14.
- `W = (N − k) / (k − 1) × 3.6 / 14 = 8 × 0.257 ≈ 2.06`.

**Phép tuyến tính không đổi W.** Giả sử áp một phép tuyến tính `x' = (x − a) / b` (b > 0) cho **cả hai nhóm**, chẳng hạn Min-Max trên toàn cột. Mọi `z_ij` đều chia cho `b` (phần trừ `a` triệt tiêu khi lấy |x − trung vị|). Khi đó cả tử và mẫu đều chia cho `b²`, nên **W không đổi**. Ở ví dụ: chia mọi giá trị cho 10 → W vẫn ≈ 2.06. Quantile là phép **phi tuyến**, kéo giãn khoảng cách không đều, nên W **đổi**.

Đây là điều bước 05 kiểm tra bằng `assert` (cách (b) bên dưới).

### Hai cách dùng trong bước 05

- **(a) Giữa 6 cột** sau từng phương pháp: coi 6 cột là 6 nhóm. Câu hỏi: sau chuẩn hóa, các cột đã có mức biến thiên cùng cỡ chưa? Trước chuẩn hóa thì không (σ của `fnlwgt` lớn hơn `education-num` hàng trăm nghìn lần).
- **(b) Giữa hai lớp `income`** trong từng cột, trước và sau chuẩn hóa. Câu hỏi: nhóm `>50K` có độ phân tán khác nhóm `<=50K` không? Theo lý thuyết ở trên, W dưới Min-Max/Z-score/Robust **bằng** W gốc; chỉ Quantile đổi.

Cả hai cách đều báo statistic, p-value và **tỉ số phương sai lớn nhất / nhỏ nhất** để xem độ chênh thật.

### Ưu điểm và nhược điểm

**Ưu điểm.** Bản median ít nhạy với dữ liệu không chuẩn; đơn giản.

**Nhược điểm.**
- **n lớn thì p rất nhạy.** Với 39073 dòng, chênh lệch phương sai rất nhỏ cũng cho p-value ≈ 0 (cùng vấn đề với power ở [file 02](02_kiem-dinh-phan-phoi-chuan.md)). Nên nhìn **statistic và tỉ số phương sai** chứ không chỉ p.
- **Giả định độc lập** giữa các nhóm. Ở cách (b), hai lớp là hai tập dòng khác nhau nên ổn. Ở cách (a), 6 cột đến từ **cùng các dòng** nên không độc lập; kết quả chỉ nên coi là mô tả, không phải kết luận thống kê chặt.
- Z-score làm phương sai mỗi cột bằng 1 nhưng **không làm Levene bằng 0**. Levene so độ lệch tuyệt đối quanh trung vị, không phải phương sai; với cột lệch nặng, hai đại lượng này khác nhau.

### So sánh với các kiểm định đã học ([file 05](05_kiem-dinh-co-che-thieu.md))

| Kiểm định | So sánh cái gì | Dữ liệu |
|---|---|---|
| Mann-Whitney U | **Vị trí** (xu hướng giá trị lớn hơn) giữa 2 nhóm | số |
| Chi-square độc lập | Hai cột **phân loại** có phụ thuộc nhau không | phân loại |
| Levene (Brown-Forsythe) | **Độ phân tán** (phương sai) giữa k nhóm | số |

Cùng là so sánh nhóm, nhưng hỏi ba câu hỏi khác nhau. Có thể có hai nhóm cùng trung vị (Mann-Whitney không bác bỏ) mà phân tán khác hẳn (Levene bác bỏ). Chi-square không so được các nhóm số.

### Câu hỏi vấn đáp
- **Levene kiểm định gì, H0 là gì?** Phương sai các nhóm bằng nhau. p nhỏ → ít nhất một nhóm phân tán khác.
- **Vì sao dùng `center="median"`?** Bền hơn với dữ liệu lệch, không chuẩn. Tên: Brown-Forsythe.
- **Vì sao Min-Max/Z-score/Robust không đổi statistic Levene giữa hai lớp?** Vì phép tuyến tính nhân mọi độ lệch với cùng một hằng số, tử và mẫu của W cùng đổi theo tỉ lệ bình phương, nên triệt tiêu. Quantile phi tuyến nên đổi.

---

## 8. Đọc violin plot

### Vấn đề đặt ra

Bảng min/max/median không cho thấy **hình dạng**. Cần biểu đồ so sánh phân phối giữa các phương pháp.

### Nó làm gì

**Violin plot** vẽ mỗi phân phối thành một hình "đàn violin":
- Chiều rộng tại một mức giá trị = **mật độ** (nơi nhiều điểm thì rộng). Mật độ được ước lượng bằng KDE (kernel density estimation: làm mịn histogram), vẽ đối xứng hai bên.
- Bên trong thường có hộp nhỏ (box): vạch giữa là trung vị, hai cạnh hộp là Q1 và Q3.

### Cách đọc

- **Cân xứng hay lệch**: thân phình ở dưới, đuôi dài lên trên → lệch phải (như `capital-gain`).
- **Có nhiều đỉnh không**: hai phình ở hai độ cao → phân phối hai đỉnh.
- **Một đường rất phẳng, sát đáy** (zero-inflated): hơn 90% giá trị bằng 0 tạo một "cục" ở 0, kèm đuôi rất mảnh.
- **So giữa các phương pháp** (cùng một cột): ba bộ tuyến tính cho **cùng hình dạng**, chỉ khác thang trục (mục 4). Quantile uniform cho hình gần chữ nhật; Quantile normal cho hình chuông (nếu cột không có cục dồn).

Vì thang đo khác nhau giữa các phương pháp, mỗi cột nên được vẽ với trục riêng cho từng phương pháp (không dùng chung trục), nếu không các violin tuyến tính sẽ trông "nhỏ".

### Lưu ý

- KDE có thể kéo dài **ra ngoài min/max** thật của dữ liệu (tham số `cut`), nên đầu đuôi nhìn dài hơn thực tế.
- Vẽ trên mẫu con 5000 dòng để nhanh là chấp nhận được, nhưng **chỉ để vẽ**; mọi thống kê (skewness, Levene...) tính trên toàn bộ train.

### Câu hỏi vấn đáp
- **Violin plot khác box plot chỗ nào?** Box plot chỉ có 5 con số (min, Q1, trung vị, Q3, max); violin cho thấy cả hình dạng (đa đỉnh, cục dồn).
- **Vì sao dùng violin để đánh giá chuẩn hóa?** Để thấy phép nào đổi hình dạng, phép nào chỉ đổi thang.

---

## 9. Fit trên train, Pipeline và đánh giá bằng cross-validation

### 9.1. Fit trên train

Như mọi bộ học từ dữ liệu ([file 01](01_chia-du-lieu.md)): `min`, `max`, `μ`, `σ`, trung vị, IQR, các mốc phân vị đều **học từ train**, rồi áp **đúng các tham số đó** cho test. Nếu fit cả trên test là rò rỉ dữ liệu (test ảnh hưởng thang đo).

### 9.2. Cross-validation k-fold

**Vấn đề.** Muốn so 6 cách chuẩn hóa (5 bộ + "không chuẩn hóa") bằng điểm của mô hình, nhưng không được đụng đến test (test dành cho đánh giá cuối). Một lần chia train/validation duy nhất cho kết quả phụ thuộc vào may rủi lần chia đó.

**Nó làm gì.** **Cross-validation k-fold** (kiểm định chéo k phần) chia train thành k phần (fold) cỡ bằng nhau. Lần lượt, mỗi phần làm tập kiểm tra (validation), k − 1 phần còn lại huấn luyện. Có k điểm số; lấy **trung bình** và **độ lệch chuẩn** của chúng.

Với k = 5 và train n = 39073: mỗi fold ≈ 7815 dòng; mỗi lần huấn luyện trên ≈ 31258 dòng, kiểm tra trên ≈ 7815 dòng, lặp 5 lần.

Bước 05 dùng `StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)`: **phân tầng** (stratified, như [file 01](01_chia-du-lieu.md)) để mỗi fold giữ đúng tỉ lệ `>50K` (khoảng 24%); `shuffle=True` xáo trước khi chia, `random_state` cố định để tái lập.

**Độ lệch chuẩn giữa các fold** cho biết điểm số dao động bao nhiêu chỉ do cách chia. Quy tắc nhanh: nếu hai phương pháp chênh nhau **ít hơn** độ lệch chuẩn đó thì chưa thể nói phương pháp này tốt hơn (đây là quy tắc kinh nghiệm, không phải kiểm định chặt, vì các fold dùng chung dữ liệu nên không độc lập).

### 9.3. Pipeline trong cross-validation

Nếu chuẩn hóa **toàn train trước rồi mới chia fold**, tập kiểm tra của mỗi fold đã góp phần vào `μ`, `σ`: rò rỉ nhẹ, điểm số bị lạc quan. Cách đúng: đặt scaler và mô hình vào một `Pipeline`:

```
Pipeline([("scaler", scaler), ("model", LogisticRegression(max_iter=1000))])
```

Trong mỗi fold, Pipeline **fit scaler chỉ trên phần huấn luyện**, rồi transform phần kiểm tra. Tức là thực hiện đúng quy tắc "chỉ fit trên train" ở mức từng fold.

### 9.4. Precision, recall, F1

**Vấn đề.** Lớp `>50K` chỉ chiếm khoảng 24% (xem [file 01](01_chia-du-lieu.md), lệch lớp). Đo bằng **độ chính xác** (accuracy = tỉ lệ dự đoán đúng) dễ gây hiểu lầm: mô hình luôn đoán `<=50K` đã đúng ~76%.

**Bảng nhầm lẫn** (confusion matrix) với `>50K` là lớp dương (positive):

| | Dự đoán `>50K` | Dự đoán `<=50K` |
|---|---|---|
| Thật `>50K` | TP (đúng dương) | FN (bỏ sót) |
| Thật `<=50K` | FP (báo nhầm) | TN |

- **Precision** (độ chuẩn) = `TP / (TP + FP)`: trong những người mô hình báo `>50K`, bao nhiêu phần đúng.
- **Recall** (độ phủ) = `TP / (TP + FN)`: trong những người thật sự `>50K`, mô hình tìm ra bao nhiêu phần.
- **F1** = `2 · P · R / (P + R)`, **trung bình điều hòa** của precision (P) và recall (R). Chỉ cao khi **cả hai** cùng cao; nếu một trong hai gần 0 thì F1 gần 0.

**Ví dụ (100 người, 24 người `>50K`).**
- Mô hình luôn đoán `<=50K`: accuracy = 76% nhưng TP = 0, nên recall = 0, F1 = 0.
- Mô hình khác: TP = 12, FP = 6, FN = 12. P = 12/18 ≈ 0.667, R = 12/24 = 0.5, F1 = 2 · 0.667 · 0.5 / 1.167 ≈ 0.571.

Trong bước 05, F1 của lớp `>50K` (`y` đổi sang 0/1, `>50K` = 1) là điểm số duy nhất để so 5 bộ chuẩn hóa.

### Lưu ý cho bước 05

- `X_train_clean` được chặn giá trị bằng ngưỡng 1%/99% **tính trên toàn train** (bước 04), nên một chút thông tin của fold kiểm tra đã nằm trong ngưỡng. Ảnh hưởng nhỏ, nhưng khi vấn đáp nên biết và có thể nêu.
- Hồi quy logistic (`LogisticRegression`) dùng gradient, nên là mô hình **nhạy** với thang đo. Một mô hình cây sẽ không cho thấy khác biệt giữa các bộ chuẩn hóa.

### Câu hỏi vấn đáp
- **Vì sao dùng F1 thay vì accuracy?** Lớp `>50K` hiếm (~24%); accuracy bị lớp đa số làm đẹp. F1 phạt cả bỏ sót và báo nhầm.
- **Vì sao scaler phải nằm trong Pipeline khi cross-validation?** Để mỗi fold tự fit scaler trên phần huấn luyện của nó, không để dữ liệu kiểm tra ảnh hưởng thang đo (tránh rò rỉ).
- **5-fold có nghĩa gì?** Chia train thành 5 phần, lần lượt giữ một phần để kiểm tra; lấy trung bình 5 điểm.

---

## 10. Kết quả thật trên Adult và lựa chọn cuối

Tất cả số dưới đây lấy từ notebook, tính trên train (n = 39073). Mỗi mục kèm điều cần rút ra khi vấn đáp.

### 10.1. Robust gặp IQR = 0
`RobustScaler.scale_` = 1.0 cho `capital-gain`, `capital-loss`: chỉ trừ median (0), không co giãn. Hai cột giữ nguyên 0 → 15024 và 0 → 1980. (Mục 2.3)

### 10.2. Skewness
Ba phép tuyến tính giữ nguyên skewness (sai khác ≤ 3.6e-15). Quantile uniform đưa `age`, `fnlwgt`, `education-num`, `hours-per-week` về 0.007, −0.015, 0.051, 0.024. `capital-gain` chỉ giảm từ 4.64 xuống 3.06 vì các số 0 trùng nhau không tách ra được. (Mục 3, 4)

### 10.3. Levene giữa hai lớp `income` (cách b)
Ba phép tuyến tính giữ nguyên statistic đúng như lý thuyết (`assert` qua, sai khác < 1e-6): `age` 872.5, `fnlwgt` 11.5, `education-num` 353.4, `capital-gain` 5209.6, `capital-loss` 856.3, `hours-per-week` 15.1. Quantile làm đổi statistic: `age` lên 2150.5 (uniform) và 1228.4 (normal), `education-num` xuống 8.4 và 67.4, `capital-gain` xuống 3094.6 và 3590.9. Tỉ số phương sai giữa hai lớp lớn nhất ở `capital-gain` (35.2 lần), còn `fnlwgt` (1.05) và `education-num` (1.03) gần như bằng nhau, nên p nhỏ ở hai cột này chủ yếu do n lớn. (Mục 7)

### 10.4. Levene giữa 6 cột (cách a)

| Phương pháp | Statistic | Tỉ số phương sai max/min |
|---|---|---|
| Gốc | 52144 | 1.53e9 |
| Min-Max | 6793 | 2.07 |
| Z-score | 4286 | 1.00 |
| Robust | 2271 | 1.34e7 |
| Quantile uniform | 9322 | 1.99 |
| Quantile normal | 835.3 | 3.26 |

Mọi p ≈ 0. **Z-score có tỉ số phương sai đúng 1.00 nhưng Levene vẫn bác bỏ.** Hai lý do (đã giải thích ở mục 7): (1) Levene (`center="median"`) đo độ lệch tuyệt đối so với **median**, phản ánh phần "thân" của cột, không phải phương sai; `capital-*` có hơn 90% giá trị bằng median nên độ lệch điển hình gần 0 trong khi phương sai (bị đuôi phải chi phối) vẫn bằng 1; (2) n lớn nên p rất nhạy. Robust có tỉ số phương sai tệ nhất (1.34e7, vì `capital-*` không co giãn) nhưng statistic thấp thứ hai, cho thấy statistic và tỉ số phương sai không đi cùng chiều. Kết luận: chuẩn hóa đưa các cột về **cùng thang**, không thể làm chúng có **cùng hình dạng**.

### 10.5. F1 5-fold (hồi quy logistic, 6 cột số)

| Cấu hình | F1 (trung bình ± độ lệch chuẩn) |
|---|---|
| Không chuẩn hóa | 0.5049 ± 0.0090 |
| Min-Max | 0.5038 |
| Z-score | 0.5046 |
| Robust | 0.5046 |
| Quantile uniform | 0.5090 ± 0.0076 |
| Quantile normal | 0.4621 ± 0.0065 |
| Gợi ý chương 1 (`chapter1_hint`) | 0.4907 ± 0.0089 |
| Cấu hình tuyến tính trước đó (Z-score, Robust, Min-Max) | 0.5043 ± 0.0096 |
| **Cấu hình chốt** | **0.5211 ± 0.0083** |

Ba phép tuyến tính chênh `none` tối đa 0.0012, nhỏ hơn nhiều so với độ lệch chuẩn giữa các fold (≈ 0.009): về thực tế không khác. Lý do: hồi quy logistic về nguyên tắc không phụ thuộc thang của biến, thang chỉ ảnh hưởng tốc độ hội tụ và mức phạt L2. Quantile uniform hơn 0.0041 (4/5 fold) nhưng chưa vượt rõ độ lệch chuẩn. Quantile normal kém hơn 0.0428, gấp 4-5 lần độ lệch chuẩn và kém ở cả 5 fold. (Mục 9)

### 10.6. Cấu hình chốt

| Cột | Bộ chuẩn hóa |
|---|---|
| `age`, `fnlwgt`, `education-num`, `hours-per-week` | Quantile uniform |
| `capital-gain`, `capital-loss` | Min-Max |

F1 = 0.5211 ± 0.0083, hơn không chuẩn hóa +0.0162, **hơn ở 5/5 fold**. Đóng gói trong `make_numeric_scaler()` ở `book/tabular_prep.py`.

### Câu hỏi vấn đáp tổng hợp

1. **Vì sao chọn Quantile cho 4 cột nhưng Min-Max cho `capital-*`?**
   - Bốn cột kia không cột nào chuẩn (chương 1) và có ít giá trị trùng hơn; Quantile uniform đưa skewness về gần 0 và đưa về thang [0, 1].
   - `capital-*` có 91.84% và 95.36% giá trị bằng 0. Quantile phải gom các số 0 vào một bậc rồi nén phần còn lại vào [0.920, 1] và [0.954, 1], mất khác biệt giữa lãi vốn vừa và lớn, và skewness gần như không giảm (3.06 và 4.31). Áp Quantile cho `capital-*` (đúng gợi ý chương 1) cho F1 0.4907, thấp hơn cấu hình chốt 0.0304.
   - Min-Max giữ số 0 là 0 và giữ tỉ lệ giữa các giá trị khác 0. Sau capping, giá trị lớn nhất chỉ là 15024 và 1980, nên cực trị không còn làm hỏng Min-Max.

2. **F1 0.5211 có lạc quan không?**
   - Có. Ta thử nhiều cấu hình trên **cùng các fold** rồi chọn cấu hình tốt nhất, nên điểm của cấu hình được chọn thường cao hơn điểm thật trên dữ liệu mới. Mức hơn `none` (+0.0162) gấp khoảng 2 lần độ lệch chuẩn và thắng ở 5/5 fold nên khó chỉ là may rủi, nhưng 0.5211 không phải F1 cuối. Chương 3 sẽ đánh giá trên **test** chưa dùng để chọn.
   - Ngoài ra, ngưỡng capping ở bước 04 học trên toàn train trước khi chia fold (rò rỉ rất nhỏ, chỉ qua 12 con số ngưỡng, và như nhau ở mọi dòng bảng).

3. **Vì sao Quantile normal tệ nhất?**
   - Sự thật đo được: F1 0.4621, thấp hơn `none` 0.0428 và kém ở 5/5 fold.
   - Nguyên nhân: notebook chỉ nêu **giả thuyết**, chưa có thí nghiệm riêng để xác nhận. Nghi ngờ chính là hai cột `capital-*`: dưới Quantile normal số 0 bị đẩy xuống −5.199 và các giá trị khác 0 bắt đầu từ 1.406 và 1.687, cách nhau hơn 6 đơn vị, nên hồi quy logistic phải xử lý một bước nhảy rất lớn. Bằng chứng gián tiếp: Quantile áp cho `capital-*` (`chapter1_hint`) cũng làm F1 giảm. Nhưng chưa kiểm chứng riêng "Quantile normal cho 4 cột thường, Min-Max cho `capital-*`", nên khi vấn đáp nên nói đây là nghi ngờ có căn cứ chứ không phải kết luận.

4. **Quantile có nhược điểm gì với cấu hình chốt?** Chỉ giữ thứ hạng, mất khoảng cách thật: 39 giờ và 41 giờ chênh 2 giờ nhưng 46% người làm đúng 40 giờ nên chúng bị đẩy xa nhau; các `education-num` bằng nhau cùng một bậc và độ dài bậc theo số người chứ không theo số năm học. Có thể hại k-NN, phân cụm; mô hình cây gần như không bị ảnh hưởng. Cấu hình được chọn bằng hồi quy logistic, nên nếu chương 3 dùng mô hình khác, cần chạy lại so sánh.
