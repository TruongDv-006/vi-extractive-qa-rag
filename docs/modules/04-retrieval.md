# Module 04: Retrieval (BM25, dense, hybrid)

## 1. Mục tiêu

- **Yêu cầu tối thiểu:** retriever **BM25** và **dense embedding** cho hệ thống RAG, có đánh giá truy hồi (Recall@k).
- **Mở rộng:** **so sánh BM25, dense và hybrid**, có ablation và phân tích lỗi; reranker là tùy chọn.
- Cung cấp **một điểm vào duy nhất** `build_retriever(cfg)` cho `rag/` và `app/`.

## 2. Phụ trách

- **Chủ module:** TV2 · **Reviewer:** TV3 (cũng là người dự phòng)
- **Tuần:** T1 (BM25, metric) → T2 (dense, hybrid, factory, kho quy chế) → T3 (ablation, phân tích lỗi, reranker tùy chọn)
- **Task:** T1-TV2-06…08, T2-TV2-01…05, T3-TV2-01…03

## 3. Cây file

```
src/viqa/retrieval/
├── __init__.py
├── base.py              T1   Hit, Retriever (giao diện chung)
├── bm25.py              T1   BM25 nhóm tự cài (inverted index)
├── dense.py             T2   bi-encoder + FAISS
├── hybrid.py            T2   RRF, weighted fusion
├── rerank.py            T3   cross-encoder (tùy chọn)
└── factory.py           T2   build_retriever(cfg)
configs/retrieval/
├── bm25_syllable.yaml       T1 (E2.1, E2.3, E2.9)
├── bm25_word.yaml           T1 (E2.2)
├── dense_me5_base.yaml      T2 (E2.4)
├── dense_bge_m3.yaml        T2 (E2.5)
├── dense_vi_biencoder.yaml  T2 (E2.6)
├── hybrid_rrf.yaml          T2 (E2.7, E2.10)
├── hybrid_weighted.yaml     T2 (E2.8)
└── rerank_bge.yaml          T3 (E2.11, tùy chọn)
scripts/retrieval/
├── build_index.py       T1–T2
├── search.py            T1   thử truy vấn tương tác
└── eval_retrieval.py    T1
notebooks/colab/run_retrieval.ipynb                 T2
notebooks/analysis/20_tv2_retrieval-analysis.ipynb  T3
```

Metric nằm ở `src/viqa/evaluation/retrieval_metrics.py` (TV2), đặc tả ở [modules/07](07-danh-gia-va-ket-qua.md).

## 4. Đặc tả từng file

### 4.1 `base.py`

| Thành phần | Mô tả |
|---|---|
| `Hit` | `(pid: str, score: float, rank: int)` |
| `Retriever` (lớp trừu tượng) | `build(passages)`, `search(query, k) -> list[Hit]`, `batch_search(queries, k)`, `save(dir)`, `load(dir)`, thuộc tính `name`. Kết quả sắp giảm dần theo điểm; hai đoạn bằng điểm thì xếp theo `pid` để luôn ổn định |

### 4.2 `bm25.py` (nhóm tự cài)

1. **Build:** tokenize mọi đoạn bằng `tokenize_for_bm25` (âm tiết hoặc từ). Xây **inverted index** `term → [(doc_idx, tf)]`, `doc_len`, `avgdl`, `df`, `N`.
2. **IDF kiểu Lucene:** `idf(t) = ln(1 + (N − df + 0,5) / (df + 0,5))`, luôn dương.
3. **Điểm:** `score(D, Q) = Σ_{t ∈ Q} idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|D|/avgdl))`, chỉ tính trên các đoạn có xuất hiện từ của câu hỏi (duyệt postings). Từ lặp lại trong câu hỏi: mặc định chỉ tính một lần, ghi rõ lựa chọn này trong docstring.
4. **Top-k:** cộng dồn điểm vào mảng numpy rồi dùng `argpartition`, sau đó sắp xếp phần top-k.
5. **Lưu/nạp:** postings và thống kê ghi ra `outputs/retrieval/bm25_<mode>/` (npz hoặc pickle) kèm `meta.json` (k1, b, mode, số đoạn).
6. **Đối chiếu (E2.3):** so với `bm25s` (method `lucene`, cùng k1, b và cùng token). Top-10 phải trùng ≥ 99% và điểm lệch dưới 1e-4. Nếu khác thì giải thích được do công thức IDF hay do tokenizer.
- **Độ phức tạp:** build O(tổng số token); truy vấn O(tổng độ dài postings của các từ trong câu hỏi).

### 4.3 `dense.py`

| Thành phần | Mô tả |
|---|---|
| `Encoder` | Bao sentence-transformers (hoặc `AutoModel` với pooling theo model card). Tự thêm tiền tố `query:` / `passage:` nếu model cần (e5). Tự tách từ nếu `segment_input` bật (vietnamese-bi-encoder). Có `max_length`, chuẩn hóa L2, fp16 trên GPU |
| `DenseRetriever.build` | Encode kho theo lô trên GPU (Kaggle/Colab) → ma trận float32 → FAISS `IndexFlatIP` → lưu `index.faiss`, `pids.json`, `meta.json` (model, số chiều, tiền tố, ngày tạo) vào `outputs/retrieval/<tên>/` |
| `DenseRetriever.search` | Encode câu hỏi (CPU là đủ cho e5-base), gọi `index.search`, ánh xạ chỉ số sang `pid` |

| Model | Tiền tố | Tách từ | `max_length` | Ghi chú |
|---|---|---|---|---|
| `intfloat/multilingual-e5-base` | `query: ` / `passage: ` | Không | 512 | Mean pooling, chuẩn hóa |
| `BAAI/bge-m3` | Không | Không | 512 (cho đoạn) | Chỉ dùng phần dense; khoảng 568M tham số nên encode kho trên GPU |
| `bkai-foundation-models/vietnamese-bi-encoder` | Không | **Có** (RDRSegmenter) | 256 | Dựa trên PhoBERT |

### 4.4 `hybrid.py`

1. Lấy **N ứng viên** (mặc định 100) từ mỗi retriever thành phần.
2. **RRF:** `s(d) = Σ_i 1/(k + rank_i(d))`, k = 60. Đoạn không có mặt trong danh sách của một retriever thì không được cộng phần của retriever đó.
3. **Weighted:** chuẩn hóa min-max điểm của từng retriever **theo từng câu hỏi** trên hợp các ứng viên (thiếu thì gán 0; nếu max = min thì gán 1 cho mọi đoạn), rồi `s = α·dense + (1 − α)·bm25`.
4. Trả top-k. `HybridRetriever` cũng là một `Retriever` nên `rag/` không cần biết bên trong.
- Chọn phương pháp và tham số **trên val** (E2.7, E2.8, E2.10).

### 4.5 `rerank.py` (tùy chọn, E2.11)

- Cross-encoder `BAAI/bge-reranker-v2-m3` chấm lại cặp (câu hỏi, đoạn) cho top-`n` (20) của hybrid, rồi sắp xếp lại. Bọc dưới dạng `Retriever` (bao retriever gốc). Đo thêm độ trễ trên GPU.

### 4.6 `factory.py`

- `build_retriever(cfg)`: đọc `retriever.type` (`bm25` / `dense` / `hybrid` / `rerank`), **nạp index đã lưu** (nếu chưa có thì báo lỗi, chỉ dẫn chạy `build_index`), và trả về `Retriever`. Với hybrid thì đệ quy theo `hybrid.components` (đường dẫn tới các config con).

### 4.7 Scripts

| Script | Việc làm |
|---|---|
| `build_index.py --config ...` | Đọc kho (`corpus`) → `build` → `save` → in thống kê (số đoạn, kích thước index, thời gian) |
| `search.py --config ... --query "..."` | In top-k kèm điểm và đoạn trích, dùng để debug và chuẩn bị demo |
| `eval_retrieval.py --config ... --split val\|test` | `batch_search` → ghi run (3.5) → `retrieval_metrics.evaluate` → `results/retrieval/<exp_id>.json` (có CI) |

## 5. Cấu hình (`configs/retrieval/*.yaml`)

| Khóa | Mặc định | Ý nghĩa |
|---|---|---|
| `exp_id` | `E2.x` | |
| `corpus` | `data/processed/corpus/viquad_corpus.jsonl` | Đổi sang `quyche_corpus.jsonl` cho E6.1 |
| `qrels` | `data/processed/qrels/viquad_{split}.jsonl` | |
| `retriever.type` | `bm25` / `dense` / `hybrid` / `rerank` | |
| `bm25.k1` / `b` / `tokenizer` / `stopwords` | 1.5 / 0.75 / `syllable` / false | `tokenizer`: `syllable` hoặc `word` |
| `dense.model_name` / `query_prefix` / `passage_prefix` | theo bảng ở 4.3 | |
| `dense.max_length` / `batch_size` / `segment_input` / `fp16` | 512 / 64 / false / true | |
| `hybrid.components` | `[configs/retrieval/bm25_syllable.yaml, configs/retrieval/dense_me5_base.yaml]` | |
| `hybrid.method` / `rrf_k` / `alpha` / `candidates` | `rrf` / 60 / 0.5 / 100 | |
| `rerank.model_name` / `top_n` | `BAAI/bge-reranker-v2-m3` / 20 | |
| `eval.ks` | `[1, 5, 10, 20, 100]` | |
| `index_dir` | `outputs/retrieval/<tên>` | |

## 6. Lệnh chạy dự kiến

```bash
python scripts/retrieval/build_index.py    --config configs/retrieval/bm25_syllable.yaml
python scripts/retrieval/eval_retrieval.py --config configs/retrieval/bm25_syllable.yaml --split test
python scripts/retrieval/build_index.py    --config configs/retrieval/dense_me5_base.yaml     # trên GPU
python scripts/retrieval/eval_retrieval.py --config configs/retrieval/hybrid_rrf.yaml --split val
python scripts/retrieval/search.py         --config configs/retrieval/hybrid_rrf.yaml --query "Thủ đô của Việt Nam là gì?"
python scripts/retrieval/eval_retrieval.py --config configs/retrieval/bm25_syllable.yaml --set exp_id=E2.9 --set bm25.k1=1.2 --split val
```

## 7. Kiểm thử

| Test | Nội dung |
|---|---|
| `test_bm25.py` | Kho đồ chơi 3–5 đoạn, điểm tính tay khớp đến 1e-6; thứ hạng đúng; câu hỏi rỗng; từ chưa từng gặp; save/load cho cùng kết quả |
| `test_hybrid.py` | RRF trên hai danh sách đồ chơi cho thứ tự mong đợi; weighted xử lý được max = min; đoạn chỉ xuất hiện ở một retriever |
| `test_dense.py` | Dùng encoder giả (vector cố định) để kiểm tra build, search và ánh xạ `pid`; `k` lớn hơn số đoạn thì không trả chỉ số -1. Test với model thật đánh dấu `slow` |
| `test_retrieval_metrics.py` | Xem [modules/07](07-danh-gia-va-ket-qua.md) |

## 8. Lưu ý kỹ thuật

- Câu hỏi và đoạn văn phải dùng **cùng chuẩn hóa và cùng tokenizer**. Đây là lỗi hay gặp nhất khi viết BM25.
- **e5 bắt buộc có tiền tố.** vietnamese-bi-encoder bắt buộc tách từ. Ghi cả hai vào `meta.json` của index.
- Luôn chuẩn hóa L2 trước khi dùng `IndexFlatIP`. Với kho vài nghìn đến vài chục nghìn đoạn, tìm kiếm chính xác vẫn nhanh nên không cần IVF hay HNSW.
- Đo độ trễ **sau** bước warm-up và không tính thời gian nạp model. Ghi rõ phần cứng (CPU hay GPU).
- Kho quy chế: tiêu đề Điều đã có trong `text` nên BM25 và dense đều được lợi. E6.1 đánh giá ở mức Điều (đoạn đúng là bất kỳ chunk nào thuộc Điều đó).
- Câu hỏi ViQuAD được viết khi nhìn đoạn văn nên **trùng từ nhiều**, và BM25 dự kiến là baseline mạnh. Cần giải thích điều này trong báo cáo, và kiểm chứng trên bộ câu hỏi quy chế (diễn đạt tự do hơn).

## 9. Phân tích (T3)

- **E2.9 / E2.10:** ablation BM25 và fusion, chọn trên val.
- **Đường cong Recall@k** (k từ 1 đến 100) cho BM25, dense tốt nhất và hybrid, lưu vào `results/figures/recall_at_k.pdf`.
- **50 lỗi truy hồi** của hybrid ở top-10, phân loại: diễn đạt lại hoặc lệch từ vựng / thực thể và số liệu / đoạn gần trùng có chứa đáp án / câu hỏi mơ hồ / lỗi tách từ. Có bảng tỉ lệ và ví dụ.

## 10. Definition of Done

- [ ] E2.1–E2.3 có kết quả; BM25 tự cài khớp với thư viện (T1).
- [ ] E2.4–E2.8 có kết quả; `build_retriever` được RAG và demo dùng (T2).
- [x] Index kho quy chế đã dựng (T2); E6.1 đủ ba hệ thống, ablation và phân tích lỗi xong (T3).
- [ ] Test xanh; `meta.json` của mọi index ghi đủ thông tin để tái lập.

## 11. Câu hỏi vấn đáp liên quan

Xem [07 §5](../07-on-tap-van-dap.md#5-tv2-retrieval-và-hạ-tầng): công thức BM25, k1/b, IDF, inverted index, bi-encoder và cross-encoder, tiền tố e5, RRF, weighted fusion, Recall/MRR/nDCG.

## Bổ sung TV2 tuần 2 (26/11/2026)

- `python scripts/retrieval/run_week2.py`: build BM25 + E2.4–E2.6, đánh giá val, chọn dense theo Recall@10 rồi MRR@10. RRF k=60, top-100; weighted thử alpha 0,3/0,5/0,7 trên val. Chỉ cấu hình đã chọn được chạy test cho E2.7/E2.8.
- Config hybrid đã chọn ở `outputs/retrieval/selected_configs/`; quyết định chọn ở `results/retrieval/week2_selection.json`. RAG/demo cần dùng config đã chọn này; các config mặc định vẫn dùng e5 và alpha=0,5 cho tới khi có kết quả thực.
- `notebooks/colab/run_retrieval_week2.ipynb` cài môi trường, chạy ma trận GPU và đóng ZIP index/kết quả. Phải review/commit/push code TV2 trước khi clone trên GPU; có thể checkout commit cụ thể qua REF. Đã chạy E2.4–E2.8 trên Kaggle và nhập kết quả; xem phần chốt bên dưới.
- Dense dùng fp16 khi encoder ở CUDA, float32 cho FAISS CPU. Eval warmup 1 truy vấn, ghi thiết bị encode thực, git hash, resolved config, p50/p95 encode và tìm kiếm riêng. Độ trễ tổng vẫn giữ schema cũ.
- `quyche_bm25.yaml` và `quyche_dense.yaml` dùng kho quy chế, index riêng. Không dùng test quy chế để chọn siêu tham số.
- `scripts/report/make_tables.py` sinh `results/tables/retrieval.csv` từ các JSON đã có; không thay bảng v1 đã đóng băng và không điền số chưa chạy.

### Bản Kaggle v2 giảm bộ nhớ (26/11/2026)

Dense batch mặc định 4; thử lại với 2 rồi 1 khi CUDA OOM, không đổi max_length/model/split. Nạp trọng số trực tiếp theo fp16 ở CPU trước khi chuyển sang CUDA (cần accelerate). Dựng index theo 64 passage, lưu `partial.faiss` nguyên tử; `resume.json` nhận diện corpus và encoder, `complete.json` xác nhận index hoàn tất. `build_and_save` chỉ bỏ qua hoặc chạy tiếp khi fingerprint khớp. Phần đã xong được dùng lại, không giữ toàn bộ embedding trong RAM.

Eval ghi từng câu vào `.partial.jsonl`; `retrieval/checkpoints.py` kiểm tra thứ tự qid và xử lý dòng cuối ghi dở. Config, corpus, qrels và index/component đều được hash để không trộn checkpoint của hai thí nghiệm. `iter_jsonl` + metric hỗ trợ iterator giúp không giữ toàn bộ top-100 của hàng nghìn truy vấn trong RAM. Run hoàn tất cùng fingerprint được dùng lại.

CLI `run_week2 --skip-dense` ghép hybrid từ các dense index đã dựng. Kaggle v2 tách ba encoder thành ba ô, log đầy đủ ghi file, notebook chỉ in trạng thái ngắn. Không nhúng ZIP/PDF trong ô code: dùng notebook nhỏ đi cùng `TV2_week2_bundle_v2.zip` dưới Kaggle Input. Snapshot ZIP sau mỗi subprocess kết thúc, kể cả lỗi; khi kernel bị dừng, chạy lại trong cùng working directory sẽ tiếp tục checkpoint còn trên đĩa. Khi reset hoàn toàn phiên, phải cung cấp ZIP đã tải qua Input và đặt RESUME_ARCHIVE.

Đã kiểm tra CPU bằng OOM giả lập, ngắt index sau 64 passage, phục hồi run sau từng câu, invalidation corpus đổi và metric iterator. Chưa xác minh peak VRAM trên Kaggle thực.

### Kết quả E2.4 và thống kê HasAns

Đã kiểm tra và nhập ZIP E2.4 ngày 26/11/2026, gồm val/test, run top-100 và index e5-base. `results/retrieval/week2_import_validation.json` ghi kiểm tra metric và phần còn thiếu. Metadata `n_answerable` đếm cờ answerable; `n_queries_with_gold_pids` đếm câu có PID đúng. ViQuAD NoAns vẫn có đoạn nguồn, nên hai số này khác nhau. Eval cũng cập nhật metadata cache bản cũ, không cần chạy lại encoder.

## Chốt ma trận tuần 2 — 26/11/2026

Đã có đủ E2.4–E2.8 val/test và ba trial alpha trên val. Lựa chọn val: BGE-M3, weighted alpha=0,5; test weighted R@10=94,55%, MRR@10=81,61%. `dense_best.yaml`, `hybrid_best.yaml`, `hybrid_rrf_selected.yaml` là config có commit được, ghép đúng encoder/alpha đã chạy. Các config mặc định ban đầu và bảng v1 giữ nguyên để tái lập thí nghiệm cũ.

Handoff TV3: khi chạy E3.3 dùng `--set retriever_config=configs/retrieval/dense_best.yaml`; E3.4 dùng `--set retriever_config=configs/retrieval/hybrid_best.yaml`. Các override này thay retriever ở lượt chạy mới; không viết lại kết quả RAG/reader cũ. Index thật đã có ở outputs/retrieval, factory chỉ nạp encoder khi search.

Đã kiểm tra đủ 15 run/metric và 4 dense index. Xem results/retrieval/week2_import_validation.json. Quy chế đã có cả BM25/dense; kết quả 25 câu là smoke v1. Ngày 27/11/2026 đã hoàn tất bộ 60 câu có audit nguồn; E6.1 toàn bộ bộ mới thuộc kế hoạch tuần 3.

### Kho quy chế đủ dữ liệu tuần 2

T2-TV2-06 đã hoàn tất ngày 27/11/2026: bộ 60 câu, qrels, audit nguồn, snapshot 25 cũ. Config quyche_bm25/quyche_dense được cố định vào snapshot25-v1 cho smoke cũ; quyche_bm25_60/quyche_dense_60 dùng đủ 60. QC-BM25-60 là kiểm tra CPU thêm: R@10=85% toàn bộ 60 (100% trên 51 câu có gold). Không so trực tiếp 85% với 72% smoke vì số lượng/NoAns khác nhau; giữ ngưỡng, index và siêu tham số, không tune trên test.

## Tuần 3: ablation, lỗi và quy chế

`run_week3.py` bắt buộc sweep.split=val. E2.9: 2 chế độ stopword × 4 k1 × 3 b = 24 trial. Grid dùng postings/NumPy nhưng công thức và tie-break theo PID khớp BM25Retriever (test score/rank và baseline thực E2.2). Tokenize một lần; không giữ toàn bộ ma trận tất cả câu hỏi × corpus. Stopwords=True trước đây là no-op, nay dùng 20 từ chức năng cố định, giữ phủ định/từ hỏi; danh sách có trong JSON kết quả.

E2.10: RRF k=10/30/60/100 và weighted alpha=0,3/0,5/0,7, N=20/50/100; replay từ E2.2_val và E2.5_val, dùng đúng HybridRetriever production. Không yêu cầu encode lại; không khai độ trễ phục vụ từ replay. Chỉ chọn trên val theo Recall@10 rồi MRR@10. BM25 cache có thể trả ít hơn N nếu không đủ đoạn khớp; không bù PID giả. Các config *_week3_selected không thay config tuần 2 đã đóng băng và chưa có kết quả test cho cấu hình mới.

Curve k=1..100 lấy từ test 3.814 câu và cấu hình tuần 2 cố định. Mẫu lỗi 50 câu lấy reservoir seed42 từ 208 miss top-10; CSV công khai chỉ có PID/qid/nhãn/lý do. Ngữ cảnh thật để outputs/ không commit theo quy định dữ liệu. Nhãn đối chiếu bằng AI, không khai là người gán độc lập. Trong 208 miss có 107 NoAns và 101 HasAns; mẫu có 28/22. Không suy tỷ lệ nhóm nguyên nhân của mẫu ra toàn bộ tập. Một số NoAns đổi chủ thể khỏi gold; cờ substring answer cũng có thể dương tính giả (Nga trong Singapore).

E6.1: BM25, BGE-M3, weighted alpha0,5 (cố định từ val ViQuAD). Mỗi truy vấn xếp theo Điều duy nhất (doc_id + article_number), bỏ Điều trùng trước tính k. Mẫu số retrieval = 51 HasAns; 9 NoAns tách riêng, không bị tính thành thất bại tìm đoạn có đáp án. E6.1.json có status partial/complete và missing_systems, chỉ complete khi đủ cả ba hệ thống trên cùng hash nguồn/protocol. Dùng GPU `eval_quyche.py --build-dense` cho index BGE mới của 145 đoạn; script kiểm tra PID/corpus/encoder để không nạp nhầm index ViQuAD.

E6.3: so sánh BM25 cố định theo Điều, theo Khoản và window200 (stride100, gồm tiền tố Điều) trên bộ quy chế 60 câu. Không chọn chunking dựa trên test; chỉ báo cáo so sánh. Gold là Điều, không phải khẳng định mọi window chứa span đáp án. Reranker E2.11 là TC, chưa chạy trong đợt này.

Kết quả E6.1 cuối đã nhập/kiểm chứng: BM25/BGE-M3/hybrid R@1=82,35/92,16/94,12%, MRR@10=89,62/94,61/96,41%; R@10 đều 100% trên 51 HasAns. Xem results/retrieval/week3_import_validation.json. Đầu việc chính tuần 3 TV2 hoàn tất; E2.11 tùy chọn chưa chạy.
