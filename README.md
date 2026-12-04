# THÔNG TIN ĐỒ ÁN

- **Họ tên:** Võ Duy Lộc
- **MSSV:** 24127441

**Book đã xuất bản:** https://thebrilliantcoder.github.io/preprocessing-project/ (có hiệu lực sau khi bật GitHub Pages, xem mục "Xuất bản").

Đồ án là một Jupyter Book gồm 7 notebook trong thư mục `book/`: chương 1–3 cho dữ liệu bảng (Adult), chương 4–7 cho dữ liệu văn bản (IMDB). Trang mở đầu [`book/index.md`](book/index.md) tóm tắt toàn bộ quá trình và kết quả.

## MÔ TẢ TẬP DỮ LIỆU

Đồ án dùng hai tập dữ liệu. Dữ liệu thô **không** được đưa vào repository; notebook tự tải từ Hugging Face khi chạy.

### 1. Dữ liệu bảng: Adult Census Income

- **Nguồn:** [`cestwc/census-income`](https://huggingface.co/datasets/cestwc/census-income) trên Hugging Face (bản sao của [UCI Adult](https://archive.ics.uci.edu/dataset/2/adult)).
- **Nội dung:** 48 842 dòng, 14 thuộc tính (6 số, 8 phân loại), giá trị `?` được chuyển thành khuyết (`NaN`). Biến mục tiêu `income` (`<=50K` 76,07%, `>50K` 23,93%).
- **Chia dữ liệu:** train/test 80/20, phân tầng theo `income`, `RANDOM_STATE = 42` (hàm `load_adult_split()` trong `book/adult_data.py`): train 39 073, test 9 769.
- **Đã làm (chương 1–3):** EDA (kiểm định phân phối, tương quan, phân tích MCAR/MAR), điền khuyết, phát hiện và xử lý ngoại lai, chuẩn hóa, mã hóa biến phân loại, chọn đặc trưng, giảm chiều, xử lý mất cân bằng lớp, đóng gói pipeline. Mọi phép biến đổi học từ dữ liệu chỉ fit trên train.

### 2. Dữ liệu văn bản: IMDB Movie Reviews

- **Nguồn:** [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) trên Hugging Face, giữ split gốc (25 000 train + 25 000 test, cân bằng hai lớp).
- **Nội dung:** cột `text` (nội dung review, có thẻ HTML như `<br />`) và `label` (cảm xúc `neg`/`pos`). Sau khi bỏ review trùng: train 24 904, test 24 678 (`book/imdb_data.py`).
- **Đã làm (chương 4–7):** EDA (độ dài, từ phổ biến, TTR, Zipf), chuẩn hóa văn bản 6 bước, tokenization và OOV, stop words, stemming/lemmatization, vector hóa (BoW, TF-IDF, Word2Vec), Sentence Transformer. Từ vựng và vectorizer chỉ fit trên train.

---

## CẤU TRÚC REPOSITORY

```
.
├── book/
│   ├── myst.yml                          # cấu hình Jupyter Book (mục lục, theme)
│   ├── index.md                          # trang mở đầu
│   ├── 01_EDA_tabular.ipynb              # chương 1
│   ├── 02_preprocessing_tabular.ipynb    # chương 2
│   ├── 03_encoding_selection_tabular.ipynb  # chương 3
│   ├── 04_EDA_text.ipynb                 # chương 4
│   ├── 05_preprocessing_text.ipynb       # chương 5
│   ├── 06_vectorization_text.ipynb       # chương 6
│   ├── 07_sentence_transformer_text.ipynb  # chương 7
│   └── adult_data.py, imdb_data.py, tabular_prep.py, text_prep.py, word2vec_torch.py  # code dùng chung
├── docs/learning/                        # tài liệu học về các kỹ thuật dùng trong đồ án
├── .github/workflows/deploy.yml          # build và đăng book lên GitHub Pages
├── pyproject.toml, uv.lock               # khai báo và khóa phiên bản thư viện (uv)
├── requirements.txt                      # danh sách phiên bản cụ thể, xuất từ uv.lock
└── README.md
```

## CÀI ĐẶT MÔI TRƯỜNG

Yêu cầu: Python **3.11 trở lên**, công cụ [`uv`](https://docs.astral.sh/uv/), và Node.js 18 trở lên (cho bước build book; Jupyter Book 2 chạy trên MyST).

Cài bằng `uv` (khuyến nghị, đúng phiên bản đã khóa trong `uv.lock`):

```bash
uv sync
```

Hoặc bằng `pip` trong một môi trường ảo (`requirements.txt` đã có sẵn dòng `--extra-index-url` cho torch):

```bash
pip install -r requirements.txt
```

Ghi chú:

- `torch` dùng bản **CPU** (từ `https://download.pytorch.org/whl/cpu`), không cần GPU.
- Tài nguyên NLTK được notebook **tự tải** khi chạy: `stopwords`, `punkt_tab`, `wordnet`, `omw-1.4`, `averaged_perceptron_tagger_eng`.
- Mô hình Sentence Transformer `all-MiniLM-L6-v2` (chương 7) và dữ liệu hai tập cũng được tự tải từ Hugging Face ở lần chạy đầu, nên cần kết nối mạng.

## CHẠY LẠI NOTEBOOK

Từng notebook chạy sạch từ đầu đến cuối bằng lệnh (thay `<notebook>` bằng tên file):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace book/<notebook>.ipynb
```

Thời gian ước lượng trên CPU thường (lần chạy đầu lâu hơn vì phải tải dữ liệu và mô hình): chương 2 khoảng 2 phút, chương 4 khoảng 2 phút, chương 5 khoảng 4,3 phút, chương 6 khoảng 4,5–5 phút, chương 7 khoảng 4 phút; chương 1 và 3 khoảng vài phút. Toàn bộ 7 chương chạy khoảng 20 phút. Mọi thứ ngẫu nhiên dùng `RANDOM_STATE = 42`.

## BUILD BOOK

Book dùng **Jupyter Book 2** (MyST). Build **không chạy lại notebook**: trang web dùng output đã lưu sẵn trong từng notebook, nên hãy chạy lại và lưu notebook (mục trên) trước khi build nếu có sửa code.

```bash
cd book
uv run jupyter book build --html
```

Kết quả nằm ở `book/_build/html/`. Để xem trước trên máy (có tải lại khi sửa file):

```bash
cd book
uv run jupyter book start
```

## XUẤT BẢN LÊN GITHUB PAGES

Workflow [`.github/workflows/deploy.yml`](.github/workflows/deploy.yml) tự build và đăng book mỗi khi push lên nhánh `main` (hoặc chạy tay ở tab Actions). Workflow đặt `BASE_URL=/preprocessing-project` để đường dẫn đúng với địa chỉ GitHub Pages của repository.

Thiết lập một lần: trên GitHub, vào **Settings → Pages → Build and deployment → Source: GitHub Actions**. Sau lần chạy workflow thành công, book có tại địa chỉ ở đầu file này.

## LIÊN KẾT TÀI NGUYÊN NGOÀI

- Adult Census Income, bản dùng trong đồ án: [`cestwc/census-income`](https://huggingface.co/datasets/cestwc/census-income) (Hugging Face).
- Adult Census Income, nguồn gốc: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/2/adult).
- IMDB Movie Reviews: [`stanfordnlp/imdb`](https://huggingface.co/datasets/stanfordnlp/imdb) (Hugging Face).
- Mô hình Sentence Transformer: [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
