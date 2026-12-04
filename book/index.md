# Tiền xử lý dữ liệu: Adult Census Income và IMDB Movie Reviews

**Sinh viên:** Võ Duy Lộc, MSSV 24127441.
**Mã nguồn:** [github.com/TheBrilliantCoder/preprocessing-project](https://github.com/TheBrilliantCoder/preprocessing-project).

## Mục tiêu

Đồ án khảo sát các kỹ thuật tiền xử lý trên hai dạng dữ liệu. Mỗi kỹ thuật đều có lý thuyết ngắn, chạy thật trên dữ liệu, đo tác động bằng số liệu, rồi mới chọn. Lựa chọn nào cũng kèm con số làm căn cứ, và mọi thứ học từ dữ liệu (từ vựng, thang chuẩn hóa, bộ mã hóa...) chỉ học trên tập huấn luyện.

## Hai tập dữ liệu

| | Phần (a): dữ liệu bảng | Phần (b): dữ liệu văn bản |
|---|---|---|
| Tập | Adult Census Income | IMDB Movie Reviews |
| Nguồn | [`cestwc/census-income`](https://huggingface.co/datasets/cestwc/census-income) (Hugging Face), gốc UCI | [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) (Hugging Face) |
| Kích thước | 48 842 dòng, 14 thuộc tính (6 số, 8 phân loại); chia 80/20 có phân tầng: train 39 073, test 9 769 | Split gốc, sau khi bỏ trùng: train 24 904, test 24 678 |
| Nhãn | `income`: `<=50K` 76,07%, `>50K` 23,93% (mất cân bằng) | Cảm xúc `neg`/`pos`, cân bằng (`pos` 50,08% ở train) |

## Bản đồ các chương

**Phần (a): dữ liệu bảng (Adult)**

1. [Chương 1: Phân tích khám phá](01_EDA_tabular.ipynb). Không cột số nào có phân phối chuẩn (6/6 bị bác bỏ); `capital-gain` có 91,84% giá trị bằng 0; `workclass`, `occupation` thiếu không ngẫu nhiên (5,71% và 5,74%).
2. [Chương 2: Điền khuyết, ngoại lai, chuẩn hóa](02_preprocessing_tabular.ipynb). Cột phân loại thiếu điền `"Unknown"`; ngoại lai xử lý bằng chặn giá trị ở phân vị 1%/99% (6,54% dòng train); chuẩn hóa nâng F1 từ 0,5049 lên 0,5211.
3. [Chương 3: Mã hóa, chọn đặc trưng, giảm chiều](03_encoding_selection_tabular.ipynb). One-Hot kết hợp Binary, chọn 9 thuộc tính (F1 test 0,6654 so với 0,6676 của 13 thuộc tính), xử lý mất cân bằng bằng `class_weight="balanced"`, đóng gói thành pipeline.

**Phần (b): dữ liệu văn bản (IMDB)**

4. [Chương 4: Phân tích khám phá](04_EDA_text.ipynb). Độ dài hai lớp không khác biệt (trung vị 175 so với 174 từ); `<br` xuất hiện trong 58,69% review; từ vựng theo định luật Zipf (hệ số $s \approx 1{,}2$).
5. [Chương 5: Chuẩn hóa, tách từ, stop words, stemming](05_preprocessing_text.ipynb). Pipeline 6 bước giảm từ vựng 71,62% (280 617 → 79 646); tách từ ở mức từ; bỏ stop words nhưng giữ phủ định; không dùng stemming hay lemmatization.
6. [Chương 6: Vector hóa](06_vectorization_text.ipynb). So BoW, TF-IDF (n = 1, 2, 3) và Word2Vec trên cùng thước đo (cosine, silhouette, t-SNE); biểu diễn thưa có từ 73 328 đến 4,7 triệu chiều, Word2Vec chỉ 100 chiều.
7. [Chương 7: Sentence Transformer (nâng cao)](07_sentence_transformer_text.ipynb). Trên tập con, TF-IDF n≤2 + Linear SVM đạt F1-macro test 0,8757, cao hơn Sentence Transformer `all-MiniLM-L6-v2` (0,7995).

**Báo cáo**

8. [Báo cáo: phân tích so sánh và thảo luận](report.md). Gom số liệu của cả 7 chương thành bảng so sánh theo từng nhóm kỹ thuật, thảo luận 8 bài học xuyên suốt (p-value khi n lớn, xử lý nhiều hơn chưa chắc tốt hơn, kiểm soát rò rỉ dữ liệu...), so sánh hai loại dữ liệu và nêu hạn chế.

## Quy trình từng phần

- **Bảng:** tải và chia train/test → EDA (phân phối, tương quan, giá trị thiếu) → điền khuyết → ngoại lai → chuẩn hóa → mã hóa → chọn đặc trưng → giảm chiều → xử lý mất cân bằng lớp → pipeline.
- **Văn bản:** tải và bỏ trùng → EDA (độ dài, từ phổ biến, TTR, Zipf) → chuẩn hóa văn bản → tách từ → stop words → stemming/lemmatization → vector hóa (BoW, TF-IDF, Word2Vec) → Sentence Transformer.

## Các lựa chọn chính

| Phần | Lựa chọn | Căn cứ |
|---|---|---|
| Bảng | Điền `"Unknown"` cho `workclass`, `occupation` | Nhóm thiếu `workclass` chỉ 9,45% `>50K` so với 24,80% |
| Bảng | Chặn giá trị thay vì xóa ngoại lai | 97,64% dòng `capital-gain` vượt ngưỡng là `>50K`, xóa là mất thông tin |
| Bảng | Quantile cho 4 cột, Min-Max cho `capital-*` | F1 5-fold 0,5211 so với 0,5049 khi không chuẩn hóa |
| Bảng | Giữ 9 thuộc tính | F1 test 0,6654, gần bằng 13 thuộc tính (0,6676) |
| Văn bản | Bỏ stop words, giữ `no`, `not`, `nor` | F1-macro CV 0,8620; từ phủ định có thông tin tương hỗ cao |
| Văn bản | Không stemming, không lemmatization | Không biến thể nào vượt `none` ở bất kỳ fold nào |
| Văn bản | TF-IDF n≤2 cho phân loại | F1-macro test 0,8757, hơn Sentence Transformer 0,7995 và rẻ hơn khoảng 160 lần |

## Tái lập

Hướng dẫn cài môi trường, chạy lại notebook và build book có trong [README của repository](https://github.com/TheBrilliantCoder/preprocessing-project#readme). Khi build book, notebook **không** được chạy lại: trang web dùng output đã lưu sẵn trong từng notebook, vốn đã được chạy sạch từ đầu đến cuối trước khi lưu.
