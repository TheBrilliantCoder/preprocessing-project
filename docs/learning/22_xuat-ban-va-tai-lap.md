# 22. Xuất bản book và tính tái lập

Tài liệu cho [bước 18](../plans/18_xuat-ban-book.md). Đây là bước hạ tầng, không có kỹ thuật tiền xử lý mới. Mục tiêu của file: khi thầy hỏi "repo này có gì, build thế nào, vì sao tin được kết quả", bạn trả lời được.

Kiến thức nền (không giải thích lại):

- `RANDOM_STATE = 42`, seed, tính tái lập, rò rỉ dữ liệu: [file 01](01_chia-du-lieu.md).
- `Pipeline` và vì sao fit chỉ trên train: [file 13](13_pipeline-tong-ket.md).

> **Lưu ý.** Chi tiết cấu hình (tên file, tên action, số phiên bản) lấy từ plan. Nếu cài đặt thực tế khác, hãy đối chiếu với repo (`book/myst.yml`, `.github/workflows/deploy.yml`, `README.md`).

---

## 1. Jupyter Book 2 và MyST

### Vấn đề đặt ra

Đề bài yêu cầu nộp **một link trang web** thay vì một đống file `.ipynb`. Cần công cụ biến notebook thành website có mục lục, công thức, hình.

### Nó làm gì

- **Jupyter Book 2** là công cụ build, chạy trên **MyST** (Markedly Structured Text, một cú pháp Markdown mở rộng). Mỗi **notebook là nguồn của một trang**: ô markdown thành văn bản, ô code kèm output thành khối code và kết quả.
- **`book/myst.yml`** là file cấu hình duy nhất: tiêu đề, tác giả, link GitHub, **mục lục (`toc`)** và theme (`book-theme`). Mục lục xếp trang chủ `index.md`, rồi phần (a) bảng (chương 1–3) và phần (b) văn bản (chương 4–7).
- **`book/index.md`** là trang mở đầu: giới thiệu, bản đồ chương, các lựa chọn chính.
- Lệnh build: `cd book && jupyter book build --html`. Kết quả là thư mục `book/_build/html` (website tĩnh, không cần server). Lệnh `jupyter book start` chỉ để xem trước trên máy.

### Build không chạy lại notebook

Điểm dễ bị hỏi nhất: **build chỉ đọc output đã lưu trong file `.ipynb`**, không thực thi code. Vì vậy:

| Việc | Ai làm | Khi nào |
|---|---|---|
| Chạy notebook, sinh output | `jupyter nbconvert --to notebook --execute --inplace book/<notebook>.ipynb` | Mỗi khi sửa code |
| Dựng website từ output đã lưu | `jupyter book build --html` | Khi cần xem hoặc xuất bản |

Lý do chọn như vậy: các notebook văn bản tải mô hình, dữ liệu và chạy nhiều phút (chương 5 khoảng 4 phút, chương 6 khoảng 5 phút, chương 7 khoảng 4 phút). Nếu mỗi lần push đều chạy lại thì chậm và dễ hỏng vì mạng. Đánh đổi: nếu quên chạy lại notebook sau khi sửa code, trang web sẽ hiện **output cũ**. Cách giữ trung thực: luôn chạy `nbconvert --execute` (chạy từ ô đầu đến ô cuối, không bỏ ô) trước khi commit. Một notebook chạy hết mà không lỗi nghĩa là "chạy sạch".

---

## 2. Tính tái lập (reproducibility)

### Vấn đề đặt ra

Kết quả chỉ đáng tin nếu người khác chạy lại cho ra **cùng số**. Bốn thứ có thể làm lệch: ngẫu nhiên, phiên bản thư viện, dữ liệu, phần cứng.

### Nó làm gì

| Nguồn lệch | Cách đồ án xử lý |
|---|---|
| Ngẫu nhiên (chia train/test, K-Means, mô hình, SMOTE...) | Một hằng số `RANDOM_STATE = 42` dùng cho mọi thứ ngẫu nhiên ([file 01](01_chia-du-lieu.md)) |
| Phiên bản thư viện | `uv.lock` ghi phiên bản **chính xác** của mọi gói (kể cả gói con) và `requirements.txt` xuất từ lock đó, mỗi dòng dạng `gói==phiên_bản` |
| Dữ liệu | **Không push dữ liệu thô** lên repo. Notebook tự tải từ Hugging Face qua `adult_data.py` và `imdb_data.py`, nên mọi người có cùng nguồn |
| Phần cứng | `torch` dùng bản **CPU** (khai báo trong `pyproject.toml`), nên không cần GPU và tránh chênh lệch số học giữa GPU với CPU |

### `pyproject.toml`, `uv.lock` và `requirements.txt`

- `pyproject.toml`: khai báo **ràng buộc rộng** (ví dụ `scikit-learn>=1.9.1`) và `requires-python >= 3.11`. Đây là "tôi cần gì".
- `uv.lock`: bản chốt **đúng phiên bản** đã giải ra từ ràng buộc trên. Đây là "tôi đã dùng gì". `uv sync` cài đúng theo lock.
- `requirements.txt`: cùng nội dung lock nhưng ở định dạng `pip` quen thuộc, để người không dùng `uv` vẫn cài được. Đề bài yêu cầu "version cụ thể của toàn bộ thư viện", đây là file đáp ứng yêu cầu đó.

### Ưu điểm và nhược điểm

- Ưu: người chấm cài đúng môi trường đã chạy ra kết quả; không phụ thuộc tải dữ liệu thủ công.
- Nhược: cần mạng để tải dữ liệu, mô hình Sentence Transformer và tài nguyên NLTK (`stopwords`, `punkt_tab`, `wordnet`...), các thứ này notebook tự tải lần đầu. Hạt giống cố định giúp tái lập nhưng không bảo đảm **giống từng chữ số** khi khác phiên bản thư viện hoặc hệ điều hành; đó là lý do phải khóa phiên bản.

---

## 3. GitHub Pages và GitHub Actions

### Vấn đề đặt ra

Đề yêu cầu link trang book **xuất bản trên GitHub Pages**. Có thể đẩy thủ công (`ghp-import`), nhưng khó tái lập và dễ quên.

### Nó làm gì

- **GitHub Pages**: dịch vụ miễn phí của GitHub phục vụ một website tĩnh từ repo. Địa chỉ dạng `https://<tài-khoản>.github.io/<tên-repo>/`.
- **GitHub Actions**: GitHub chạy giúp một chuỗi lệnh trên máy ảo mỗi khi có sự kiện (ví dụ push). Chuỗi lệnh gọi là **workflow**, viết trong `.github/workflows/deploy.yml`.
- Workflow của đồ án chạy khi push lên `main` (hoặc bấm tay `workflow_dispatch`), các bước theo thứ tự:
  1. checkout repo;
  2. cài Node và Python;
  3. cài `jupyter-book` đúng phiên bản trong lock;
  4. `cd book && jupyter book build --html`;
  5. tải thư mục `book/_build/html` lên làm "artifact" của Pages;
  6. `deploy-pages` đăng artifact đó lên GitHub Pages.
- **`BASE_URL`**: trang nằm ở `.../preprocessing-project/` chứ không phải gốc tên miền. Khi build đặt `BASE_URL=/preprocessing-project` để mọi link, CSS, hình trỏ đúng thư mục con. Thiếu biến này thì trang mở ra trắng hoặc mất định dạng.
- Workflow **không** chạy lại notebook và không cài torch hay tải dữ liệu (xem mục 1), nên chạy nhanh.
- Một việc làm tay một lần: vào Settings → Pages → Source chọn **GitHub Actions**.

---

## 4. Bản đồ repo

```
README.md                    thông tin sinh viên, mô tả dữ liệu, cách cài, build, xuất bản
pyproject.toml, uv.lock      ràng buộc và bản chốt phiên bản (uv)
requirements.txt             bản chốt ở định dạng pip
.github/workflows/           workflow build và đăng lên Pages
book/
  myst.yml, index.md         cấu hình, mục lục, trang mở đầu
  01..03_*.ipynb             phần (a) bảng: EDA, tiền xử lý, mã hóa/chọn đặc trưng/pipeline
  04..07_*.ipynb             phần (b) văn bản: EDA, tiền xử lý, vector hóa, Sentence Transformer
  adult_data.py, imdb_data.py   tải dữ liệu, chia train/test, RANDOM_STATE
  tabular_prep.py, text_prep.py, word2vec_torch.py   hàm dùng chung cho notebook
docs/learning/               tài liệu học (các file như file này)
```

`docs/plans/` có trong `.gitignore` nên không lên repo; `docs/learning/` thì có.

---

## 5. Câu hỏi vấn đáp có thể gặp

**Nếu thầy clone repo về thì chạy lại thế nào?**
Cài Python ≥ 3.11 và `uv`, chạy `uv sync` (hoặc `pip install -r requirements.txt`), rồi chạy từng notebook bằng `uv run jupyter nbconvert --to notebook --execute --inplace book/<notebook>.ipynb`. Dữ liệu, mô hình và tài nguyên NLTK tự tải về lần đầu. Muốn xem book thì `cd book && uv run jupyter book start`.

**Vì sao không push dữ liệu lên repo?**
Đề bài cấm push dữ liệu thô, và không cần: dữ liệu công khai trên Hugging Face, notebook tải bằng code nên ai cũng có cùng bản. Repo nhẹ, và nguồn dữ liệu rõ ràng.

**Làm sao biết notebook chạy sạch?**
Mỗi notebook đã được chạy từ ô đầu đến ô cuối bằng `nbconvert --execute` và lưu output. Nếu có lỗi thì lệnh dừng và báo. Website build từ đúng các output đó.

**Vì sao build không chạy lại notebook?**
Để build nhanh và không phụ thuộc mạng hay tải mô hình. Đổi lại phải nhớ chạy notebook trước khi commit, nếu không trang sẽ hiện output cũ.

**`requirements.txt` khác `pyproject.toml` ở đâu?**
`pyproject.toml` ghi ràng buộc rộng (`>=`), `requirements.txt` ghi đúng phiên bản (`==`) của mọi gói đã dùng, nên cài ra môi trường giống hệt.

**GitHub Actions làm gì khi tôi push?**
Chạy workflow: dựng book từ output đã lưu và đăng lên GitHub Pages, nên trang luôn khớp với nhánh `main`.
