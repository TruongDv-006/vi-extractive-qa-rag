# Module 01: Hạ tầng và tiện ích chung

## 1. Mục tiêu

Tạo nền tảng chung để 3 người làm song song mà không vướng nhau: môi trường cài đặt giống nhau trên local, Kaggle và Colab; config thống nhất; I/O và seed chuẩn; tracking W&B; test và CI. Module này phục vụ trực tiếp yêu cầu của đề về **`requirements.txt`**, **README hướng dẫn tái lập** và **log huấn luyện chia sẻ với giảng viên**.

## 2. Phụ trách

- **Chủ module:** TV2 · **Reviewer:** TV3
- **Tuần:** T1 (N1–N3) cho phần cốt lõi; T2 cho `Makefile` và CI; T4 cho README tái lập.
- **Task liên quan:** T1-TV2-01, T1-TV2-02, T1-TV2-03, T2-TV2-07, T4-TV2-01.

## 3. Cây file

```
requirements.txt                       T1
pyproject.toml                         T1
.env.example                           T1
Makefile                               T2
.github/pull_request_template.md       T1
.github/workflows/ci.yml               T2 (tùy chọn)
configs/base.yaml                      T1
src/viqa/__init__.py                   T1
src/viqa/common/
├── __init__.py
├── config.py                          T1
├── io.py                              T1
├── paths.py                           T1
├── seed.py                            T1
├── tracking.py                        T1–T2
└── timing.py                          T2
tests/conftest.py                      T1
tests/test_config.py, test_io.py       T1
notebooks/colab/00_template_runner.ipynb   T1
```

## 4. Đặc tả từng file

### 4.1 File ở thư mục gốc

| File | Nội dung |
|---|---|
| `requirements.txt` | Chia theo nhóm, có comment. **Lõi:** transformers, datasets, accelerate. **Retrieval:** sentence-transformers, faiss-cpu, bm25s (để đối chiếu). **Tiếng Việt:** py_vncorenlp, pyvi, underthesea. **LLM:** bitsandbytes, peft, trl. **Dữ liệu:** pandas, numpy, pymupdf hoặc pypdf, python-docx. **Đánh giá/vẽ:** scikit-learn, matplotlib. **App:** gradio. **Khác:** wandb, pyyaml, tqdm. **Dev:** pytest, ruff. **Không pin `torch`** vì Kaggle và Colab có sẵn bản khớp CUDA. Pin các thư viện còn lại sau khi đã chạy thử trên Kaggle ở T1 |
| `pyproject.toml` | `[project]`: tên `viqa`, `version = "0.1.0"`, `requires-python = ">=3.10"`. Tìm package trong `src/`. `[tool.ruff]`: line-length 100, target py310, nhóm luật E, F, I, B, UP. `[tool.pytest.ini_options]`: `testpaths = ["tests"]`, markers `slow` và `gpu`, mặc định bỏ qua hai marker này |
| `.env.example` | `HF_TOKEN=`, `WANDB_API_KEY=`, `WANDB_ENTITY=`, `WANDB_PROJECT=viqa-rag`, `WANDB_MODE=online`, `HF_HOME=` (thư mục cache), `VNCORENLP_DIR=` (nơi lưu VnCoreNLP). Chỉ có tên biến, không có giá trị thật |
| `Makefile` | Các target `setup`, `lint`, `format`, `test`, `data` (prepare_viquad + build_corpus), `quyche`, `index-bm25`, `index-dense`, `eval-retrieval`, `train-qa`, `rag`, `tables`, `figures`, `demo`. Mỗi target gọi đúng một script với config mặc định |
| `.github/pull_request_template.md` | Các mục: Task ID và `Closes #`; mô tả; cách kiểm tra; kết quả (`exp_id`, số, W&B); checklist (ruff, pytest, docs, không có dữ liệu hay secrets, đã ghi nguồn). Xem [05 §3](../05-quy-trinh-lam-viec-nhom.md#3-pull-request-và-review) |
| `.github/workflows/ci.yml` (tùy chọn) | Chạy khi có PR: Python 3.10, cài bộ phụ thuộc tối thiểu cho CPU, `ruff check .`, `pytest -m "not slow and not gpu"` |

### 4.2 `configs/base.yaml`

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `seed` | 42 | Seed toàn cục |
| `paths.data_dir` / `processed_dir` / `outputs_dir` / `results_dir` | `data`, `data/processed`, `outputs`, `results` | Tương đối so với thư mục gốc repo |
| `wandb.project` / `entity` / `mode` | `viqa-rag` / từ env / `online` | Khi chạy test thì `mode` là `disabled` |
| `device` | `auto` | Tự chọn `cuda` nếu có |
| `fp16` | `true` | T4 không hỗ trợ bf16 |
| `num_workers` | 2 | DataLoader |
| `text.segmenter` | `vncorenlp` | Backend tách từ mặc định |
| `text.tone_normalization` | `true` | Thống nhất vị trí dấu thanh trong `normalize_for_match` |

### 4.3 `src/viqa/common/`

| File | Thành phần chính | Vào → Ra | Ghi chú |
|---|---|---|---|
| `config.py` | `load_config(path, overrides)`: đọc YAML, nếu có `base:` thì nạp base trước rồi **merge sâu**; áp dụng `--set a.b=c` (tự ép kiểu int, float, bool, list); kiểm tra có `exp_id`. `save_config(cfg, path)`: ghi config đã resolve. `add_common_args(parser)`: thêm `--config`, `--set` (lặp được), `--dry-run` | YAML và overrides → dict | Mọi script đều dùng. Config đã resolve được lưu vào `outputs/<module>/<exp_id>/config.yaml` |
| `io.py` | `read_jsonl`, `write_jsonl`, `append_jsonl` (ghi dần khi chạy dài), `read_json`, `write_json`, `validate_records(records, schema_name)` theo schema ở [03](../03-luong-du-lieu-va-giao-dien.md) | Đường dẫn ↔ list[dict] | UTF-8, `ensure_ascii=False`, tự tạo thư mục cha |
| `paths.py` | `PROJECT_ROOT` (tìm thư mục chứa `pyproject.toml`), `DATA_DIR`, `OUTPUTS_DIR`, `RESULTS_DIR`, `resolve(path)` | — | Chạy được từ bất kỳ thư mục nào, kể cả Kaggle |
| `seed.py` | `set_seed(seed, deterministic=False)`: random, numpy, torch, cuda, `PYTHONHASHSEED`; tùy chọn bật cuDNN deterministic | int → — | Gọi ở đầu mọi script |
| `tracking.py` | `init_tracking(cfg, job_type)`: tạo W&B run theo quy ước tên, group, tags; log config, `git_commit`, phần cứng, `pip freeze`. `get_git_commit()`. `log_metrics()`, `finish()` | Config → run | Tự chuyển sang `disabled` khi không có API key hoặc khi chạy test |
| `timing.py` | `Timer` (context manager, đo ms), `latency_stats(list_ms)` trả median, p95, mean | — | Dùng để đo độ trễ retrieval và generation |

### 4.4 Test và notebook runner

| File | Nội dung |
|---|---|
| `tests/conftest.py` | Đặt `WANDB_MODE=disabled`; fixture `fixtures_dir`, `tiny_corpus`, `tiny_qa`, `tmp_outputs`; bỏ qua test `slow` và `gpu` nếu không có cờ |
| `tests/test_config.py` | Kế thừa base, merge sâu, `--set` ép kiểu đúng, báo lỗi khi thiếu `exp_id` |
| `tests/test_io.py` | Đọc ghi round-trip với chuỗi tiếng Việt có dấu, `append_jsonl`, `validate_records` báo đúng trường thiếu |
| `notebooks/colab/00_template_runner.ipynb` | Các ô: (1) mục đích, người, commit; (2) `nvidia-smi`; (3) clone repo và checkout branch hoặc commit; (4) cài đặt; (5) nạp Secrets vào env; (6) chạy script kèm config; (7) đẩy checkpoint lên HF Hub; (8) in và tải file kết quả JSON |

## 5. Lệnh chạy dự kiến

```bash
pip install -r requirements.txt && pip install -e .
cp .env.example .env            # rồi điền token (KHÔNG commit .env)
ruff check . && ruff format --check .
pytest -q                       # bỏ qua slow/gpu
pytest -q -m slow               # chạy riêng các test chậm (cần tải model)
make test && make lint          # sau khi có Makefile (T2)
```

## 6. Lưu ý kỹ thuật

- **Không pin `torch`.** Pin cứng dễ làm vỡ CUDA trên Kaggle/Colab. Ghi phiên bản thực tế bằng `pip freeze` lên W&B.
- `py_vncorenlp` cần **Java** và cần đường dẫn tuyệt đối tới thư mục model. Kiểm tra `java -version` trên Kaggle/Colab ở T1. Nếu không có Java thì dùng pyvi (chỉ cho BM25; PhoBERT nên dùng RDRSegmenter).
- `bitsandbytes` cần GPU. Trên máy chỉ có CPU thì import lazy để test không bị lỗi.
- Đường dẫn: luôn đi qua `paths.resolve`, không dùng đường dẫn tuyệt đối của máy cá nhân, không viết `C:\...` hay `/home/...`.
- Seed cố định vẫn **không bảo đảm** tái lập 100% trên GPU (cuDNN và các phép atomic không xác định). Ghi chú điều này trong báo cáo.

## 7. Definition of Done

- [ ] Cả 3 người chạy được `pip install -e .` và `pytest` ở local; runner chạy được trên Kaggle (T1).
- [ ] `load_config` có kế thừa và `--set`, được TV1 và TV3 dùng trong script của họ.
- [ ] W&B log đủ config, git hash và phần cứng; project đã chia sẻ với giảng viên.
- [ ] (T4) README có đủ các bước tái lập; `make tables` sinh lại bảng chính.

## 8. Câu hỏi vấn đáp liên quan

Vì sao tách config khỏi code? Merge sâu hoạt động thế nào? Vì sao seed cố định vẫn có thể không tái lập được trên GPU? Vì sao không pin `torch`? (xem thêm [07 §5](../07-on-tap-van-dap.md#5-tv2-retrieval-và-hạ-tầng))

## Makefile và CPU CI tuần 2

Makefile có setup/lint/test/data/quyche/index/eval-retrieval/retrieval-week2/rag/tables/demo. Đổi `PYTHON`, `CONFIG`, `RAG_CONFIG` bằng biến make. Windows không có make có thể chạy trực tiếp các lệnh Python trong target.

`.github/workflows/ci.yml` chạy pytest CPU (loại slow/gpu theo pyproject) và lint đầy đủ phần TV2: common/text/data/retrieval, CLI data/retrieval/report, test mới. Lint toàn repo còn lỗi có sẵn trong app/RAG; không sửa module người khác trong task TV2 này. CI cần GitHub chạy sau khi thành viên tự push.
