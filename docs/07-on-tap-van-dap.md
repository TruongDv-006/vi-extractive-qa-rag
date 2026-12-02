# 07. Ôn tập vấn đáp

> Vấn đáp chiếm **30% điểm, chấm riêng từng người**. Nếu dưới **4/10** thì tổng điểm bài tập lớn tối đa chỉ còn **5/10**, dù điểm nhóm cao đến đâu.
> File này do cả nhóm cùng cập nhật. Câu hỏi gặp trong các buổi review chéo hoặc mock thì thêm vào [mục 9](#9-câu-hỏi-đã-gặp-ghi-sau-mỗi-buổi).

## 1. Rubric (theo đề)

Mỗi sinh viên được hỏi khoảng 5–7 phút, gồm câu hỏi về phần mình phụ trách và **ít nhất một câu về phần của bạn khác**. Giảng viên có thể **chọn ngẫu nhiên một đoạn code trong repo** để hỏi.

| Tiêu chí | Điểm | Câu hỏi mẫu của đề |
|---|---|---|
| Hiểu phần code mình phụ trách | 3 | Hàm này làm gì? Vì sao em viết mask như thế này? |
| Hiểu phương pháp | 3 | Tại sao Transformer không dùng RNN mà vẫn biết thứ tự từ? |
| Giải thích kết quả | 2 | Vì sao mô hình sai nhiều ở lớp này? Có thêm thời gian em sẽ thử gì? |
| Xử lý tình huống | 2 | Đổi siêu tham số này thì kết quả thay đổi ra sao? Sửa nhanh một đoạn code tại chỗ |

## 2. Cách chuẩn bị

1. **Code của mình:** với mỗi hàm public, nói được đầu vào, đầu ra, các trường hợp biên và vì sao viết như vậy. Mở bất kỳ file nào của mình cũng phải giải thích được trong 1 phút.
2. **Code do AI viết** cũng bị hỏi như code tự viết. Hiểu hết trước khi merge.
3. **Phần của người khác:** nắm ý chính và các con số chính. Đây là lý do có reviewer luân phiên và buổi review chéo.
4. **Kết quả:** thuộc các con số chính (EM/F1, Recall@10, F1 của RAG, tỉ lệ ảo giác) và **lý do** đằng sau.
5. **Tình huống:** tập sửa nhanh tại chỗ, như đổi `top_k`, đổi ngưỡng τ, thêm một cụm từ chối, đổi `k1`, sửa chuẩn hóa. Biết chạy lại test.

## 3. Câu hỏi nền tảng (ai cũng phải trả lời được)

| # | Câu hỏi | Ý chính cần có |
|---|---|---|
| 1 | Self-attention tính như thế nào? Vì sao chia cho √d_k? | Q, K, V; softmax(QKᵀ/√d_k)·V; chia √d_k để tích vô hướng không quá lớn làm softmax bão hòa |
| 2 | Multi-head attention có lợi gì? | Mỗi head học một kiểu quan hệ trong một không gian con riêng, sau đó ghép lại |
| 3 | **Tại sao Transformer không dùng RNN mà vẫn biết thứ tự từ?** | Positional embedding: XLM-R và PhoBERT dùng vị trí tuyệt đối học được; Qwen dùng RoPE (xoay vector Q, K theo vị trí) |
| 4 | Encoder-only khác decoder-only thế nào? Vì sao QA trích xuất dùng XLM-R, còn sinh câu trả lời dùng Qwen? | Encoder nhìn ngữ cảnh hai chiều nên hợp với dự đoán span; decoder dùng causal mask để sinh từng token |
| 5 | Pretraining MLM khác CLM thế nào? | MLM: che token rồi đoán lại (RoBERTa). CLM: đoán token tiếp theo (GPT, Qwen) |
| 6 | BPE, SentencePiece và byte-level BPE khác nhau gì? Tiếng Việt cần lưu ý gì? | PhoBERT dùng BPE trên văn bản đã tách từ; XLM-R dùng SentencePiece; Qwen dùng byte-level BPE. Tiếng Việt có âm tiết, từ ghép và dấu (NFC) |
| 7 | Fine-tuning cập nhật những gì? Vì sao cần warmup? | Toàn bộ trọng số với lr nhỏ; warmup tránh các bước cập nhật lớn đầu tiên phá vỡ trọng số pretrained |
| 8 | Cross-entropy và softmax liên quan thế nào? Logit là gì? | Logit là điểm thô trước softmax; CE = −log xác suất của lớp đúng |
| 9 | Overfitting nhận biết thế nào? Chống bằng gì? | Loss train giảm nhưng val tăng; early stopping theo F1 val, weight decay, dropout, thêm dữ liệu |
| 10 | Mixed precision fp16: lợi và rủi ro? | Nhanh hơn, ít bộ nhớ hơn; có thể tràn hoặc mất số nên cần loss scaling. T4 không có bf16 |
| 11 | Gradient accumulation là gì? | Cộng dồn gradient qua nhiều batch nhỏ rồi mới cập nhật, tương đương một batch lớn (với LayerNorm thì không vấn đề gì) |
| 12 | Vì sao chia val theo bài viết, và vì sao không tune trên test? | Tránh cùng đoạn văn xuất hiện ở cả train và val (rò rỉ); tune trên test làm kết quả lạc quan sai |

## 4. TV1: Extractive QA và LoRA

| # | Câu hỏi | Ý chính |
|---|---|---|
| 1 | Span head trả ra gì? Loss là gì? | Linear d→2 cho ra start_logits và end_logits trên mỗi token; loss = (CE_start + CE_end)/2 |
| 2 | Vì sao cần `max_length` và `doc_stride`? Đổi stride thì sao? | Đoạn dài thì cắt thành nhiều cửa sổ chồng lấn. Stride nhỏ cho nhiều cửa sổ hơn (chậm hơn); chồng lấn ít thì đáp án dễ bị cắt đôi |
| 3 | Câu không có đáp án được xử lý thế nào khi huấn luyện và khi suy luận? | Nhãn trỏ về CLS; khi suy luận tính `null_odds = null_score − điểm span tốt nhất`, trả rỗng nếu `null_odds > τ` (`postprocess.apply_null_threshold`) |
| 4 | τ chọn thế nào? Tăng τ thì sao? | Quét τ trên val để F1 lớn nhất, trên span **chưa áp ngưỡng** (xem #48). τ cao thì ít trả rỗng hơn: HasAns tăng, NoAns giảm |
| 5 | Hậu xử lý n-best lọc những span nào? | end < start, span nằm ngoài ngữ cảnh (phần câu hỏi), span dài hơn `max_answer_tokens` |
| 6 | EM khác F1 thế nào? Vì sao F1 tính theo âm tiết? Chuẩn hóa gồm những gì? | EM yêu cầu khớp hoàn toàn; F1 tính trên tập token. Âm tiết là đơn vị tự nhiên khi tách theo khoảng trắng. Chuẩn hóa: NFC, dấu thanh, lowercase, bỏ dấu câu |
| 7 | Vì sao PhoBERT cần tách từ? Không tách thì sao? | PhoBERT được pretrain trên văn bản đã tách từ bằng RDRSegmenter; không tách thì input lệch với phân phối pretrain (E1.6) |
| 8 | Tokenizer PhoBERT không có `offset_mapping`, em căn chỉnh thế nào? Đáp án nằm giữa một từ ghép thì sao? | Ánh xạ ký tự ↔ từ ↔ subword; mở rộng ra biên từ và đếm số ca lệch biên |
| 9 | XLM-R và PhoBERT khác nhau ở đâu? | Đa ngữ (khoảng 100 ngôn ngữ, vocab khoảng 250k, tối đa 512 token) so với đơn ngữ tiếng Việt (vocab khoảng 64k, tối đa 256 token); dữ liệu pretrain khác nhau |
| 10 | Base và large đánh đổi gì? Vì sao large dùng lr nhỏ hơn? | Large thường chính xác hơn nhưng chậm và tốn bộ nhớ; nhiều tham số thì dễ mất ổn định nên cần lr nhỏ (nhóm dùng 1,5e-5). Không phải lúc nào cũng hơn: XLM-R-large > base, nhưng PhoBERT-large < base (xem #59) |
| 11 | LoRA là gì? Vì sao khởi tạo B bằng 0? | W' = W + (α/r)·B·A với r ≪ d, chỉ huấn luyện A và B. B = 0 nên lúc đầu ΔW = 0 và mô hình giữ nguyên hành vi ban đầu |
| 12 | QLoRA khác LoRA ở đâu? | Mô hình nền được lượng tử 4-bit NF4 (có double quantization), dùng paged optimizer; adapter vẫn ở fp16. Nhờ vậy chạy được trên T4 |
| 13 | Vì sao khi SFT chỉ tính loss trên phần trả lời? | Để mô hình học cách trả lời, không học lại prompt; gradient tập trung vào phần cần học |
| 14 | Vì sao dữ liệu SFT có đoạn nhiễu và xáo thứ tự? | Dạy mô hình chọn đúng đoạn và trích đúng; tránh thiên vị luôn chọn [1] |
| 15 | Retriever + reader khác retriever + LLM thế nào? | Reader trích span, khó bịa nhưng cứng nhắc; LLM linh hoạt nhưng dễ ảo giác và dài dòng (E3.8 so với E3.4) |

### 4.1 Câu hỏi về code TV1 tuần 1 (gắn với file cụ thể)

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 16 | `scripts/data/download_viquad.py` | Vì sao cố định `revision` khi tải dataset? | Người đăng có thể sửa dataset; cố định commit sha thì ai tải cũng ra cùng dữ liệu (kiểm bằng checksum trong `SOURCE.txt`) → tái lập được |
| 17 | `download_viquad.py` | Vì sao không dùng split `test` của mirror? | `answers = null` ở mọi câu (không công bố nhãn). Test của nhóm = dev chính thức, val tách từ train |
| 18 | `download_viquad.py` | Vì sao không commit dữ liệu? | Giấy phép UIT-ViQuAD cấm phân phối lại; repo có giảng viên; lịch sử git không xóa được. Ai cần thì chạy script |
| 19 | `src/viqa/data/viquad.py` | Vì sao `qid` có tiền tố `train_`/`dev_`? | Mirror đánh số lại `uit_id` từ đầu ở mỗi file nên trùng giữa train và dev (3.813 cặp); thêm tiền tố để `qid` duy nhất (docs/03 v0.1) |
| 20 | `viquad.py` | Sau chuẩn hóa NFC, `answer_start` thay đổi thế nào? Vì sao chọn lần xuất hiện **gần nhất** chứ không `find` đầu tiên? | NFC có thể đổi độ dài chuỗi phía trước → ánh xạ offset bằng `len(normalize(context[:start]))`. Đáp án có thể xuất hiện nhiều lần; lần gần offset gốc mới đúng ngữ cảnh. Dữ liệu gốc có khoảng 260 span lệch (đa số lệch 1 ký tự) |
| 21 | `viquad.py` | Vì sao không gộp khoảng trắng trong `context`? | Gộp khoảng trắng làm dịch offset; chỉ NFC và bỏ ký tự ẩn. Câu hỏi và title thì được gộp |
| 22 | `viquad.py` | Tách val theo title thế nào để chạy lại ra đúng kết quả? | Sort title rồi shuffle bằng `random.Random(42)`; không phụ thuộc thứ tự bản ghi hay `PYTHONHASHSEED`. `val_ratio` tính theo số bài viết. Script assert không có title chung |
| 23 | `viquad.py` | `doc_id`/`pid` sinh thế nào? Đoạn trùng thì sao? | `vqd_{doc_idx:04d}` theo thứ tự title (train rồi dev); `vq_{doc}_{para}`; đoạn trùng hệt sau NFC dùng chung `pid` |
| 24 | `src/viqa/qa/preprocess.py` | Vì sao tự chia cửa sổ trượt thay vì `return_overflowing_tokens`? Làm sao chứng minh đúng? | Với transformers 5.17 / tokenizers 0.23 cờ này chỉ trả một phần overflow → mất cuối đoạn mà không báo lỗi. Test so khớp với `tokenizer(q, c)` khi chỉ có 1 cửa sổ và test hợp các cửa sổ phủ hết ngữ cảnh |
| 25 | `preprocess.py` | Độ dài mỗi cửa sổ ngữ cảnh tính thế nào? Ràng buộc với `doc_stride`? | `budget = max_length − len(q) − 4` (4 token đặc biệt `<s> </s></s> </s>`); bước nhảy `budget − doc_stride`; phải có `doc_stride < budget`, nếu không báo `ValueError` |
| 26 | `preprocess.py` | Đáp án bị biên cửa sổ cắt ngang thì gán nhãn gì? Vì sao? | Gán CLS (0, 0). Không có span đúng trọn vẹn trong cửa sổ đó; cửa sổ chồng lấn khác sẽ chứa trọn đáp án |
| 27 | `preprocess.py` | Token start/end tìm bằng offset thế nào? Vì sao round-trip có ca lệch (vd. `17,`)? | start = token ngữ cảnh đầu tiên có `offset_end > start_char`; end = token cuối có `offset_start < end_char`. Subword `17,` gộp cả dấu phẩy nên span token rộng hơn đáp án; metric bỏ dấu câu nên không ảnh hưởng |
| 28 | `preprocess.py` | Vì sao eval feature đặt `offset_mapping = None` ở phần câu hỏi? | Để hậu xử lý bỏ qua span nằm ngoài ngữ cảnh (không trả lời bằng chữ trong câu hỏi) |
| 29 | `src/viqa/evaluation/qa_metrics.py` | Chuẩn hóa trước khi so khớp gồm những bước nào, theo thứ tự? | NFC → lowercase → xóa dấu câu, ký hiệu, ký tự ẩn → đưa dấu thanh vần oa/oe/uy về kiểu cũ ("hoà" → "hòa") → gộp khoảng trắng. Không bỏ dấu tiếng Việt |
| 30 | `qa_metrics.py` | Vì sao đưa dấu thanh về kiểu **cũ**? | EDA: kiểu cũ chiếm khoảng 81% trong đoạn văn, 87% trong câu hỏi |
| 31 | `qa_metrics.py` | Câu không đáp án được chấm thế nào? | Vàng là `[""]`; dự đoán rỗng → EM = F1 = 1, ngược lại 0. Báo HasAns và NoAns riêng |
| 32 | `qa_metrics.py` | Thuật toán tìm ngưỡng null tốt nhất? | Bắt đầu: mọi câu trả rỗng (điểm = số câu NoAns, τ = null_odds nhỏ nhất − 1, xem #49). Sắp theo `null_odds` tăng dần, lần lượt "mở" từng câu: HasAns cộng điểm của nó, NoAns có dự đoán bị trừ 1; ghi τ = null_odds của câu vừa mở khi vượt kỷ lục. Trả rỗng khi `null_odds > τ`. O(n log n). Viết lại theo `evaluate-v2.0.py` của SQuAD |
| 33 | `qa_metrics.py` | Vì sao "1.000" và "1000" được coi là bằng nhau? Có rủi ro gì? | Dấu câu bị xóa hẳn (như SQuAD). Rủi ro: "Hà-Nội" thành "hànội", khác "hà nội" |
| 34 | `notebooks/eda/01_tv1_eda-viquad.ipynb` | Số liệu nào quyết định `max_length`/`doc_stride`? | XLM-R: 5,75% cặp vượt 384, 0,86% vượt 512 → 384/128 (khoảng 1,06 feature/câu). PhoBERT: 11,1% cặp vượt 256 → 256/128 (khoảng 1,14 feature/câu), bắt buộc cửa sổ trượt |
| 35 | EDA | Vì sao PhoBERT ít token/âm tiết hơn XLM-R (0,92 so với 1,20) mà vẫn vượt giới hạn nhiều hơn? | Tách từ gộp âm tiết nên chuỗi ngắn hơn, nhưng giới hạn 256 thấp hơn nhiều so với 384 |
| 36 | `data/samples/` | Vì sao mẫu phải tự soạn? Mẫu có những trường hợp biên nào? | Không được phân phối lại ViQuAD. Đoạn Wikipedia CC BY-SA ghi nguồn; có đáp án xuất hiện 2 lần, 2 đáp án vàng, dấu thanh kiểu cũ, số/ký hiệu, câu không đáp án dạng "bẫy" |
| 37 | `src/viqa/qa/model.py` | Span head gồm gì? Loss tính thế nào? | Encoder (`AutoModel`) → dropout → `Linear(d, 2)` → `start_logits`, `end_logits` (B×T). Loss = (CE_start + CE_end)/2, tính bằng float32. Có test khớp `XLMRobertaForQuestionAnswering` khi cùng trọng số |
| 38 | `model.py` | Vì sao mask padding bằng −1e4 mà không phải −inf hay −1e9? | Để softmax ≈ 0 ở padding. −1e9 tràn fp16 (min ≈ −65504); −inf có thể sinh NaN khi cả hàng bị mask |
| 39 | `src/viqa/qa/postprocess.py` | Vì sao null score lấy **min** qua các cửa sổ, còn span lấy **max**? | Chỉ cần một cửa sổ chứa đáp án là đủ: cửa sổ đó có null thấp và span cao. Lấy min null tránh việc các cửa sổ không chứa đáp án (luôn "nghĩ" là null) kéo cả câu về rỗng |
| 40 | `postprocess.py` | n-best lọc những cặp (start, end) nào? | Token ngoài ngữ cảnh (offset `None`), end < start, độ dài > `max_answer_tokens` (30). Điểm = start_logit + end_logit |
| 41 | `src/viqa/qa/train.py` | Vì sao tự viết vòng lặp thay vì dùng `Trainer`? Một bước huấn luyện gồm gì? | Dễ giải thích, không phụ thuộc `datasets`. autocast fp16 → loss/grad_accum → `scaler.scale().backward()` → (đủ grad_accum) `unscale_` → clip 1,0 → `scaler.step` → `update` → `scheduler.step` |
| 42 | `train.py` | GradScaler để làm gì? Vì sao phải `unscale_` trước khi clip? | fp16 dễ underflow gradient nhỏ → nhân loss với hệ số lớn rồi chia lại. Clip phải làm trên gradient thật, nên bỏ hệ số scale trước |
| 43 | `train.py` | Vì sao không áp weight decay cho bias và LayerNorm? | Weight decay là regularization cho ma trận trọng số; kéo bias/hệ số LayerNorm về 0 không giúp tổng quát mà làm lệch chuẩn hóa (quy ước từ BERT) |
| 44 | `train.py` | Smoke E1.0 để làm gì? Vì sao chỉ 20% train và τ = 0? | Kiểm tra pipeline chạy thông trên GPU, có số liệu sớm cho proposal. τ chưa tune (T2-TV1-02); file kết quả vẫn báo `best_f1` với τ tốt nhất để tham khảo |

### 4.2 Câu hỏi về code TV1 tuần 2 và kết quả E1.1–E1.7

Số liệu lấy từ `results/qa/E1.*.json`, [results/README.md](../results/README.md) và data card [data/README.md](../data/README.md). Nói rõ chỗ nào là **giả thuyết**.

**Ngưỡng null τ**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 45 | `src/viqa/qa/postprocess.py` (`apply_null_threshold`) | `null_odds` là gì? Khi nào trả rỗng? | `null_odds = null_score − score(span tốt nhất)`, với null_score = min qua cửa sổ của start_logit[CLS] + end_logit[CLS] (#39). Trả `""` khi `null_odds > τ`. Câu không có span hợp lệ: `null_odds = NO_SPAN_ODDS = 1e9` (số hữu hạn thay cho inf để JSON hợp lệ) → luôn rỗng |
| 46 | `src/viqa/qa/train.py` (`score_with_threshold`, `run_eval`) | τ tune ở đâu, áp cho test thế nào? Vì sao không tune trên test? | `run` tune τ trên val mỗi epoch (`best_f1_thresh`), lưu cạnh checkpoint. `run_eval` dự đoán val, **tune lại τ trên val**, rồi áp **nguyên** τ đó lên test. Tune trên test là dùng nhãn test để chọn tham số → số lạc quan, không còn là ước lượng khách quan cho dữ liệu mới. Test `test_run_eval_uses_val_threshold_on_test` |
| 47 | `results/qa/E1.*.json` | Vì sao τ mỗi model một khác (E1.1: 0,27; E1.2: −0,31; E1.3: −1,28; E1.4: −1,47)? Chọn theo `best_exact_thresh` hay `best_f1_thresh`? | Logit không được hiệu chỉnh (calibrate): thang điểm CLS so với span tùy từng model, nên τ phải tune riêng cho từng checkpoint. Nhóm chọn theo **F1** (`best_f1_thresh`); hai ngưỡng có thể khác xa, vd. E1.1 val: τ tối ưu EM = −0,79, tối ưu F1 = 0,27 |
| 48 | `postprocess.py` (`tune_null_threshold`) | Lỗi đã sửa: vì sao tune τ phải dùng span **chưa áp ngưỡng** (τ = +∞)? | `find_best_threshold` "mở" một câu HasAns thì cộng **điểm của dự đoán đưa vào**. Nếu đưa dự đoán đã áp τ = 0, các câu HasAns có `null_odds > 0` đã bị trả rỗng → mở ra được 0 điểm → thuật toán thấy nâng τ lên trên 0 là vô ích, τ bị kéo lệch. Sửa: áp τ = +∞ (luôn trả span tốt nhất) rồi mới quét. E1.1 val: τ cũ −0,025 (F1 64,27) → τ đúng 0,27 (F1 64,37). Test `test_tune_threshold_uses_unthresholded_spans` |
| 49 | `src/viqa/evaluation/qa_metrics.py` (`find_best_threshold`) | Lỗi đã sửa: trạng thái "trả rỗng hết" trả τ = 0 sai khi nào? | Script SQuAD gốc khởi tạo τ = 0 cho trạng thái này. Nếu mọi `null_odds` âm thì τ = 0 vẫn "mở" mọi câu (vì `null_odds ≤ 0`) → điểm thực tế khác điểm hàm báo. Sửa: τ khởi tạo = null_odds nhỏ nhất − 1, chắc chắn làm mọi câu rỗng. Test `test_threshold_all_null_with_negative_odds` |

**n-best**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 50 | `postprocess.py` (`collect_nbest`, `_feature_spans`) | n-best được gộp qua các cửa sổ thế nào? Vì sao khử trùng theo vị trí **ký tự**? | Mỗi cửa sổ: top-`n_best` start × top-`n_best` end (mặc định 20), lọc (#40), điểm = start_logit + end_logit. Gộp mọi cửa sổ vào dict `(start_char, end_char) → điểm cao nhất`, sắp giảm dần, giữ `n_best`. Hai cửa sổ chồng lấn cho cùng span nhưng chỉ số token khác nhau, chỉ offset ký tự là chung. Test `test_nbest_dedupes_same_span_across_windows` |
| 51 | `postprocess.py` | Vì sao tách `collect_nbest` (bước 1–3) khỏi `apply_null_threshold` (bước 4)? | Chạy model **một lần**: tune τ chỉ cần áp lại ngưỡng lên n-best đã có, không dự đoán lại. n-best còn được ghi ra `nbest_{split}.jsonl` để phân tích lỗi; `predictor` cũng gọi `collect_nbest` rồi tự áp τ |

**PhoBERT: tách từ và căn chỉnh**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 52 | `src/viqa/qa/phobert_align.py` | Tóm tắt chuỗi căn chỉnh ký tự ↔ từ ↔ subword | Tokenizer PhoBERT là loại chậm, không có `offset_mapping`. `segment_words` (RDRSegmenter + tách dấu câu) → `align_words` (một con trỏ trái→phải, âm tiết đầu tìm trong 50 ký tự, các âm tiết sau chỉ cách nhau bởi khoảng trắng; không khớp → `None`) → `_PhobertEncoder.pieces` tokenize **từng từ** (BPE của PhoBERT xử lý mỗi từ độc lập), mọi subword mang offset của từ → dùng lại `make_windows`/`train_columns`/`eval_columns` của XLM-R |
| 53 | `phobert_align.py` (`alignment_report`) | Subword mang offset của cả từ thì hệ quả gì? Lệch biên ảnh hưởng EM ra sao? | Span dự đoán luôn trọn từ. Đáp án có biên giữa từ ghép (vd. `vào_khoảng`) bị mở rộng ra biên từ → PhoBERT **không thể** đạt EM nguyên văn câu đó (F1 vẫn được một phần). Đo trên 1.000 câu train (669 có đáp án): 98,95% (662/669) khôi phục đúng nguyên văn, 0 mất, 7 lệch biên (5 do từ ghép, 2 do nhãn gốc bị cắt cụt), 2/137.995 từ không căn được |
| 54 | `phobert_align.py` (`_tone_normalized`) | RDRSegmenter đổi "Cộng hòa" thành "Cộng_hoà", em xử lý thế nào? Vì sao offset vẫn đúng? | Thống nhất vị trí dấu thanh cho **cả** văn bản lẫn từ rồi mới so khớp. Chỉ thay một âm tiết khi bản chuẩn hóa **cùng số ký tự NFC** ("hoà"/"hòa" đều 3 ký tự, chỉ dời dấu), nên vị trí trên chuỗi chuẩn hóa trùng chuỗi gốc; đáp án luôn cắt từ văn bản gốc. Không xử lý: 798 từ không căn được, 9 đáp án mất, còn 96,86%. Test `test_align_words_tolerates_tone_position_change` |
| 55 | `phobert_align.py` (`segment_words`, `_split_glued_punct`) | Vì sao tách dấu câu dính chữ? Vì sao trừ dấu giữa hai chữ số? | RDRSegmenter để nguyên "Ý.", "dặm.Mỗi", "yếu-bị" → đáp án "30 dặm" chỉ trả được "30 dặm.Mỗi". Tách dấu câu thành token riêng, nhưng giữ "8.435.700", "9,5" để không phá số. `_` không coi là dấu câu. Cả hai xử lý (#54, #55) cùng đưa tỉ lệ lên 98,95% |
| 56 | `phobert_align.py` (`syllable_segmenter`) | Ablation E1.6 (không tách từ) vì sao dùng `syllable_segmenter` mà không cắt theo khoảng trắng? | Cắt khoảng trắng thì "944." là một từ → đáp án "944" thành "944." (trên `data/samples` chỉ khoảng 62% đáp án khôi phục đúng, so với ≥ 99% của `syllable_segmenter`, test `test_syllable_segmenter_splits_punctuation_only`). Khi đó E1.6 đo lẫn ảnh hưởng của dấu câu, không chỉ của việc ghép âm tiết thành từ — biến số phải duy nhất |
| 57 | `postprocess.py`, `phobert_align.py` | Dấu `_` của văn bản tách từ có làm sai EM/F1 không? | Không. Hậu xử lý cắt `context[start_char:end_char]` trên văn bản **gốc** theo offset, nên câu trả lời không có `_`; metric giống hệt XLM-R |

**Kết quả**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 58 | `results/qa/E1.1–E1.4.json` | So sánh bốn model trên test? | F1/EM test: XLM-R-base 62,59/53,46; PhoBERT-base-v2 70,88/60,88 (**+8,3 F1** so với XLM-R-base); XLM-R-large **72,07**/62,51 (tốt nhất, NoAns 71,49 cao nhất, nhưng train 89,5 phút so với 21,5 của PhoBERT-base); PhoBERT-large 69,36/59,02. PhoBERT-base thắng XLM-R-base dù chỉ có 256 token và bị lệch biên: (giả thuyết) pretrain đơn ngữ tiếng Việt theo đơn vị từ, vocab không phải chia cho khoảng 100 ngôn ngữ |
| 59 | `E1.2.json`, `E1.4.json` | Vì sao PhoBERT-large **kém** PhoBERT-base (−1,5 F1)? | **Giả thuyết**, chưa kiểm chứng: (1) ít bước cập nhật hơn khoảng 3 lần: base batch 16 × 3 epoch, large batch hiệu dụng 32 (4 × 8) × 2 epoch; val F1 của large vẫn tăng ở epoch 2 → chưa hội tụ, lr cũng nhỏ hơn (1,5e-5 so với 3e-5). (2) Khác dữ liệu pretrain: base là `phobert-base-v2`, large là `phobert-large` (bản đầu). (3) Mỗi cấu hình 1 seed, chênh 1,5 F1 có thể một phần là nhiễu. Kiểm chứng: chạy large với cùng số bước, hoặc bootstrap CI |
| 60 | `results/qa/E1.7.json`, `src/viqa/qa/sweep.py` | Sweep lr cho kết quả gì? Vì sao lr 5e-5 có HasAns cao mà NoAns thấp? | Val, XLM-R-base, 1 epoch: 2e-5 → F1 53,35; **3e-5 → 55,10** (chọn, khớp lr của E1.1/E1.2); 5e-5 → 54,87 (HasAns F1 68,80 cao nhất, NoAns 26,49 thấp nhất, τ = 0,74). **Giả thuyết**: lr cao học nhanh logit span (2/3 dữ liệu là HasAns) hơn logit CLS, nên null_odds nhìn chung thấp; τ được chọn để tối đa F1 **tổng** nên chấp nhận "luôn trả lời" vì phần HasAns được nhiều hơn phần NoAns mất. Vì vậy so sánh theo F1 tổng, không theo HasAns. `merge_sweep` báo lỗi nếu có file không phải split val |
| 61 | `E1.7.json`, `E1.1.json` | Cùng lr 3e-5 mà val F1 của E1.7 (55,10) thấp hơn E1.1 (64,37)? | E1.7 chỉ 1 epoch (để sweep rẻ, khoảng 11,5 phút/lần), E1.1 3 epoch; lịch warmup/decay cũng tính theo tổng số bước nên khác nhau. Sweep chỉ dùng để **xếp hạng** lr, không so trực tiếp với E1.1 |
| 62 | `data/README.md`, `E1.0.json` | Baseline "luôn trả rỗng" được bao nhiêu? Vì sao phải báo? | EM = F1 = tỉ lệ NoAns: **30,44** trên test, 32,91 trên val. Smoke E1.0 (F1 val 35,61; HasAns F1 chỉ 11,10, NoAns 85,59) chỉ nhỉnh hơn baseline → chứng tỏ cần so với baseline mới biết mô hình học được gì |

**Kỹ thuật huấn luyện** (bổ sung #41–43)

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 63 | `train.py` (`train_one_epoch`, `run`) | Vì sao chia loss cho `grad_accum`? Batch hiệu dụng và số bước scheduler tính thế nào? | `backward` cộng dồn gradient; chia `grad_accum` để tổng bằng gradient **trung bình** của batch lớn (lr giữ nguyên nghĩa). Batch hiệu dụng = `batch_size × grad_accum`: base 16 × 1, large 4 × 8 = 32 (batch 4 vì bộ nhớ T4 16 GB). `total_steps = ceil(len(loader)/grad_accum) × epochs` tính theo bước **optimizer**. Nhóm batch cuối epoch có thể thiếu nhưng vẫn chia `grad_accum` → gradient nhỏ hơn một chút, không đáng kể |
| 64 | `train.py` (`gradient_checkpointing_enable`) | Gradient checkpointing đổi gì lấy gì? | Không lưu activation trung gian của các lớp encoder, khi backward thì forward lại để tính → tiết kiệm bộ nhớ activation, đổi lại chậm hơn (thêm một lần forward). Chỉ bật cho bản large (E1.3, E1.4) |
| 65 | `train.py` (`get_linear_schedule_with_warmup`) | Lịch lr gồm gì? Vì sao cần warmup? | lr tăng tuyến tính từ 0 lên lr đỉnh trong `warmup_ratio` = 10% tổng số bước, rồi giảm tuyến tính về 0. Đầu huấn luyện span head còn ngẫu nhiên và thống kê moment của AdamW chưa ổn định → gradient lớn dễ phá trọng số pretrained |
| 66 | `model.py`, `train.py` | T4 không có bf16 nên dùng fp16. Những chỗ nào trong code phòng tràn số fp16? | (1) `MASK_VALUE = −1e4` thay vì −1e9/−inf (#38); (2) `span_loss` ép logit sang float32 trước cross-entropy; (3) `GradScaler` chống underflow gradient, `unscale_` trước clip (#42). fp16 chỉ bật khi có CUDA; trên CPU (test) chạy fp32 |

**Predictor**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 67 | `src/viqa/qa/predictor.py` (`from_pretrained`) | τ của predictor lấy từ đâu? | Theo thứ tự: tham số `null_threshold` → `null_threshold.json` cạnh checkpoint (`train.run` ghi khi lưu `checkpoint-best`) → 0 kèm cảnh báo. Checkpoint E1.1 trên HF chưa có file τ đúng → dùng `load_null_threshold_from_results("results/qa/E1.1.json")` (τ = 0,27). Loại model nhận theo `tokenizer.is_fast` (nhanh → XLM-R) |
| 68 | `predictor.py` (`predict_over_passages`) | Chọn câu trả lời qua nhiều đoạn thế nào? Hạn chế? | Đọc từng đoạn, bỏ đoạn bị coi là null (`null_odds > τ`), lấy span có `score` cao nhất, trả kèm `pid`; mọi đoạn null → từ chối. Hạn chế: `score` là **logit thô**, không hiệu chỉnh giữa các đoạn (mỗi đoạn chuẩn hóa softmax riêng khi train), và quyết định null làm độc lập từng đoạn. Hướng cải tiến: chuẩn hóa chung qua các đoạn, kết hợp điểm retriever, hoặc reranker |

**Câu hỏi "bẫy"**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 69 | `src/viqa/data/viquad.py` | Nếu tách val ngẫu nhiên theo câu hỏi (không theo title) thì sao? | Cùng đoạn văn có câu hỏi ở cả train và val → mô hình đã thấy ngữ cảnh, val F1 lạc quan, chọn τ/epoch/lr theo val bị sai. Val của nhóm: 14 bài, 513 đoạn, 3.522 câu, không chung title với train |
| 70 | `qa_metrics.py` (`evaluate`) | Vì sao luôn báo HasAns và NoAns riêng? | Số tổng che mất đánh đổi do τ: E1.0 có NoAns 85,59 nhưng HasAns F1 chỉ 11,10; E1.7 lr 5e-5 có HasAns cao nhất nhưng NoAns thấp nhất. Model "luôn trả rỗng" vẫn được 30,44 F1 test |
| 71 | `train.py` | Val vừa dùng chọn epoch, vừa tune τ. Có sao không? | Có thiên lệch nhẹ: số val lạc quan hơn thực tế (vd. E1.3 val F1 74,59, test 72,07). Vì vậy chỉ báo cáo số **test**, và test không dùng để chọn bất cứ thứ gì |

### 4.3 Câu hỏi về code TV1 tuần 3: ablation, phân tích lỗi, QLoRA (E1.5, E1.6, E5.1)

**Ablation và phân tích lỗi QA**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 72 | `results/qa/E1.5.json` | E1.5 cho thấy gì về `max_length`/`doc_stride`? | 6 cấu hình chỉ trong 54,30–55,22 F1 val, mặc định 384×128 tốt nhất (khớp E1.7-lr3e-5 = 55,10, tức tái lập được). Đánh đổi: cửa sổ dài và stride lớn → HasAns F1 tăng (59,69 → 66,33) vì đáp án ít bị cắt giữa hai cửa sổ, nhưng NoAns giảm (43,74 → 29,77). Giả thuyết (chưa kiểm chứng): cửa sổ dài chứa nhiều câu "gần đúng" hơn nên span score dễ thắng null score; cần xem τ và null_odds từng cấu hình. Chỉ 1 epoch, chênh 0,9 F1 có thể nằm trong nhiễu seed |
| 73 | `results/qa/E1.6.json`, `phobert_align.py` | Vì sao PhoBERT không tách từ thì kém hơn, và kém ở đâu? | PhoBERT được pretrain trên văn bản đã tách từ (`Hà_Nội`); đưa âm tiết rời là lệch phân phối với lúc pretrain. Giảm 4,46 F1 (70,90 → 66,44), nhưng HasAns F1 gần như giữ (68,57 → 67,89); giảm chủ yếu ở NoAns (75,67 → 63,50): mô hình vẫn tìm được span nhưng kém hơn trong việc nhận ra "không có đáp án" |
| 74 | `evaluation/error_analysis.py` (`question_type`) | Vì sao phân loại câu hỏi phải khớp theo âm tiết, và vì sao có thứ tự ưu tiên? | So chuỗi con thì "ai" khớp nhầm trong "hai", "lại", "mai". Thứ tự: cụm dài trước cụm ngắn chứa nó ("như thế nào" là HOW trước "nào" là WHAT; "năm bao nhiêu" là TIME trước "bao nhiêu" là NUMBER, còn "bao nhiêu năm" là khoảng thời gian nên vẫn NUMBER) |
| 75 | `error_analysis.py` (`outcome_of`, `qa_confusion`) | Sáu kết cục là gì, E1.3 lỗi nhiều nhất ở đâu? | exact, partial (lệch biên span), wrong_span, false_empty (trả rỗng sai), hallucinated (NoAns mà vẫn trả lời), correct_empty. E1.3 test: partial 572 > false_empty 460 > hallucinated 331 ≫ wrong_span 67 → lỗi chủ yếu là **biên** span và **quyết định null**, hiếm khi chọn sai hẳn chỗ |
| 76 | `error_analysis.py` (`breakdown`) | Vì sao đọc F1 theo nhóm phải xem kèm số câu NoAns của nhóm? | NoAns chỉ có điểm 0 hoặc 100, nên nhóm có nhiều NoAns thì F1 dao động mạnh mà không phản ánh chất lượng trích span. Vì vậy bảng có thêm `n_no_ans` và bảng riêng chỉ trên HasAns |
| 77 | `scripts/eval/error_analysis.py` | Vì sao ví dụ lỗi ghi vào `outputs/` mà không vào `results/`? | Ví dụ chứa câu hỏi và ngữ cảnh ViQuAD thật; giấy phép ViQuAD không cho phân phối lại. `results/` (có commit) chỉ chứa số tổng hợp |

**QLoRA (E5.1)**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 78 | `lora/train.py` (`tokenize_sft_example`) | Mask loss chỉ trên câu trả lời làm thế nào? | Mã hóa hai lần bằng cùng chat template: prompt (đến `<\|im_start\|>assistant\n`) và chuỗi đầy đủ. Prompt phải là tiền tố của chuỗi đầy đủ; phần còn lại (câu trả lời + `<\|im_end\|>`) giữ nhãn, prompt gán −100 để CrossEntropy bỏ qua. Mẫu dài hơn `max_seq_len` bị **bỏ**, không cắt (cắt phải mất câu trả lời, cắt trái lệch prompt so với lúc suy luận) |
| 79 | `configs/lora/qwen2.5-1.5b_qlora.yaml` | QLoRA gồm những gì, vì sao chạy được trên T4? | Trọng số nền lượng tử NF4 4-bit (~1 GB cho 1.5B), double quant, compute fp16 (T4 không có bf16); chỉ học ma trận LoRA A, B (r=16, α=32 → scale 2) trên attention và MLP: 18,5M/1,56B tham số (1,18%). Optimizer paged AdamW 8-bit, gradient checkpointing |
| 80 | `configs/lora/...yaml` (`eval_batch_size`) | Vì sao train batch 2 chạy được mà eval batch 4 lại OOM? | Logits = batch × số token × vocab 151.936, ép fp32 khi tính loss: 4 chuỗi ~1.770 token cần ~4 GiB một lần. Train batch 2 ≤ 4.096 token, và `group_by_length` đưa batch dài nhất lên đầu nên trường hợp xấu nhất đã chạy qua ở bước 1. Sửa: `eval_batch_size: 1` (không đổi kết quả huấn luyện) |
| 81 | `results/lora/E5.1.json` | LoRA tăng F1 hybrid 18 điểm. Có phải mô hình "trả lời giỏi hơn"? | Không hẳn: HasAns F1 chỉ +2,06; mức tăng chủ yếu từ NoAns (14,47 → 69,74), tức mô hình học được **từ chối**. Đổi lại từ chối sai tăng 5,6% → 39,08%. Với oracle (đoạn đúng chắc chắn có), HasAns F1 tăng rõ (+9,94) và trích nguồn đúng 53,3 → 83,19. Giả thuyết: tỉ lệ mẫu từ chối trong SFT, cộng với đoạn nhiễu của retriever, làm mô hình từ chối khi không chắc; kiểm chứng bằng E5.2 |
| 82 | `lora/train.py` (`chat_template_ids`, `compat_training_kwargs`) | Kaggle lên transformers v5 làm hỏng gì, sửa thế nào? | (1) `apply_chat_template(tokenize=True)` trả dict thay vì list id → `list()` chỉ ra tên khóa, mọi mẫu bị báo "câu trả lời rỗng"; sửa bằng cách lấy `input_ids`. (2) `TrainingArguments` bỏ `warmup_ratio` (dùng `warmup_steps` số thực < 1) và `group_by_length` (dùng `train_sampling_strategy`); code đọc danh sách trường của bản đang cài để chọn tên, và báo mọi tham số không hỗ trợ một lần |
| 83 | `notebooks/colab/run_lora.ipynb` | Vì sao mỗi tiến trình chỉ thấy một GPU dù máy có 2? | `Trainer` thấy 2 GPU sẽ bọc mô hình 4-bit bằng `DataParallel`, dễ lỗi. Đặt `CUDA_VISIBLE_DEVICES` cho từng tiến trình: GPU 0 train, GPU 1 build index và eval base song song (base không cần adapter), xong train thì 2 lần eval LoRA chia cho 2 GPU |

### 4.4 Câu hỏi bổ sung cho báo cáo cuối: QLoRA, ablation, phân tích lỗi, τ, E3.8

Bổ sung (không lặp) các câu #45–83. Số liệu lấy từ `results/lora/E5.1.json`, `results/lora/E5.1_train.json`, `results/lora/sft_data_v1.md`, `results/qa/E1.3_breakdown.json`, `results/rag/E3.8.json`. Chỗ nào là **giả thuyết** thì nói rõ.

**QLoRA (E5.1)**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 84 | `bitsandbytes` (qua `configs/lora/qwen2.5-1.5b_qlora.yaml`) | NF4 khác int4 thường ở đâu? Double quantization lượng tử cái gì? | int4 chia đều 16 mức trên đoạn [min, max]. NF4 đặt 16 mức theo **phân vị của phân phối chuẩn**, vì trọng số pretrained gần phân phối chuẩn quanh 0, nên mỗi mức được dùng đều hơn và sai số nhỏ hơn. Trọng số chia khối, mỗi khối có một hằng số scale; double quant lượng tử luôn **các hằng số scale** đó để bớt bộ nhớ. Khi tính, khối 4-bit được giải lượng tử về fp16 (compute dtype) rồi mới nhân ma trận. Trọng số nền đóng băng; gradient chỉ cập nhật A, B của LoRA |
| 85 | `results/lora/sft_data_v1.md`, `E5.1_train.json` | `max_seq_len = 2048` được chọn thế nào? | Bằng **số đo** độ dài token (tokenizer Qwen2.5, đủ hội thoại) trên dữ liệu SFT v1 (few_shot=false, 2–4 đoạn nhiễu): p50 1.237, p95 1.785, p99 2.083. Tỉ lệ mẫu vượt: 1024 → 75,6%; 1536 → 18,2%; 2048 → 1,3%. Chọn 2048: chỉ bỏ 101/8.000 mẫu train (74 HasAns, 27 NoAns) và 1/500 mẫu val. Mỗi đoạn nhiễu thêm khoảng 130–140 token ở trung vị, few-shot thêm khoảng 190, nên giữ `few_shot: false` |
| 86 | `lora/train.py`, config | Vì sao không tăng lên 4096 cho khỏi bỏ mẫu? Batch 2 × accum 8 nghĩa là gì? | Bộ nhớ activation và logits (vocab 151.936) tăng theo độ dài chuỗi; trên T4 16 GB, 2048 đã phải dùng batch 2 và gradient checkpointing. Bỏ 1,3% mẫu thì phân phối thay đổi không đáng kể (mẫu bị bỏ có 26,7% NoAns, toàn tập 32,15%). Batch hiệu dụng = 2 × 8 = 16 mẫu mỗi bước optimizer; 1 epoch trên 7.899 mẫu ra 494 bước, chạy 253,4 phút trên một T4 |
| 87 | `lora/train.py` (`tokenize_sft_example`) | Nếu tính loss trên cả prompt thì sao? | Prompt dài khoảng 1.200 token, câu trả lời trung bình chỉ 16,42 token. Tính loss trên cả chuỗi thì gần như toàn bộ gradient đến từ việc học lại ngữ cảnh ViQuAD và system prompt (vốn có sẵn ở đầu vào), còn tín hiệu "trả lời gì, trích nguồn nào, khi nào từ chối" bị pha loãng khoảng 75 lần |
| 88 | `results/lora/E5.1.json` | Vì sao LoRA tăng NoAns mà đồng thời tăng từ chối nhầm? Có mâu thuẫn không? | Không mâu thuẫn: cả hai là cùng một thay đổi, mô hình **từ chối nhiều hơn**. Hybrid: refusal recall (NoAns) 14,47 → 69,74, nhưng từ chối nhầm trên HasAns 5,6% → 39,08% và refusal precision **giảm** 53,01 → 43,80. Oracle: từ chối nhầm 4,45% → 16,52%. Base 1.5B gần như không biết từ chối; SFT có 32,15% mẫu NoAns, nên mô hình học từ chối. **Giả thuyết**: khi ngữ cảnh có đoạn nhiễu và mô hình không chắc, nó chọn câu từ chối vì đó là chuỗi cố định, dễ học. Một phần từ chối ở hybrid là hợp lý: retriever trượt 65/696 câu HasAns (9,34%, số đo ở E3.8 cùng retriever, top-5), nhưng điều đó không giải thích hết 39,08%. Kiểm chứng: E5.2 (giảm tỉ lệ mẫu từ chối trong SFT) |
| 89 | `results/lora/E5.1.json` | Vì sao so oracle với hybrid khi đánh giá LoRA? | Oracle đưa đúng đoạn vàng (top-1), loại bỏ lỗi truy hồi, nên đo riêng năng lực đọc và sinh. Ở oracle, LoRA tăng HasAns F1 rõ (55,72 → 65,66) và trích nguồn đúng 53,3 → 83,19. Ở hybrid, HasAns F1 chỉ +2,06 → phần lớn lợi ích bị nhiễu truy hồi và từ chối nhầm ăn mất |
| 90 | `E5.1.json` | Kết quả E5.1 có chắc chắn không? | Mỗi điều kiện một lần chạy, 1 epoch, 1 seed, chưa có khoảng tin cậy bootstrap. Base và LoRA cùng retriever, cùng top-5, cùng prompt v1, greedy, cùng test1000, nên so sánh là công bằng; nhưng chênh lệch nhỏ (vd. +2,06 HasAns F1) có thể nằm trong nhiễu |

**Ablation và phân tích lỗi QA (E1.5, E1.6, E1.3)**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 91 | `results/qa/E1.5.json`, `E1.6.json` | Vì sao ablation chạy trên **val**? E1.5 chỉ 1 epoch thì kết luận được đến đâu? | Ablation là chọn cấu hình, nên phải làm trên val; test chỉ dùng để báo cáo. E1.5 chạy 1 epoch để rẻ (6 cấu hình), nên chỉ dùng để **xếp hạng**: chênh tối đa 0,92 F1 (54,30–55,22) là nhỏ, có thể nằm trong nhiễu seed, nên kết luận đúng là "384×128 đủ tốt, không cần đổi", không phải "384×128 tốt hơn hẳn". E1.6 dùng đúng cấu hình E1.2 (3 epoch), nên chênh 4,46 F1 đáng tin hơn |
| 92 | `results/qa/E1.3_breakdown.json` | E1.3 yếu ở loại câu hỏi nào? Vì sao? | Tính trên HasAns: WHY F1 64,95 (EM 46,43), HOW 67,43 (EM 44,72), thấp hơn TIME 79,39 và NUMBER 74,91. Khoảng cách EM–F1 lớn ở WHY/HOW cho thấy mô hình tìm đúng vùng nhưng **sai biên**: đáp án "tại sao/như thế nào" dài, không có ranh giới rõ. Cùng hướng: đáp án ≥ 21 âm tiết có EM 30,20 dù F1 58,55. Độ dài ngữ cảnh thì không có xu hướng rõ (F1 71–77; nhóm < 100 âm tiết chỉ 10 câu) |
| 93 | `E1.3_breakdown.json` (`confusion`) | Ma trận HasAns/NoAns của E1.3 nói gì về τ? | HasAns: 2.193 trả lời, 460 trả rỗng sai. NoAns: 830 trả rỗng đúng, 331 vẫn trả lời. Trả rỗng có precision 64,34, recall 71,49. τ tune theo F1 tổng nên cân hai loại lỗi; đổi τ chỉ dịch lỗi từ bên này sang bên kia, không giảm cả hai. Muốn giảm cả hai cần null score tốt hơn (vd. hiệu chỉnh, mô hình lớn hơn), không phải τ khác |

**Ngưỡng null τ khi đọc nhiều đoạn và phân rã E3.8**

| # | File | Câu hỏi | Ý chính |
|---|---|---|---|
| 94 | `configs/rag/reader_hybrid.yaml`, `predictor.py` | Reader trong E3.8 dùng τ nào? Có vấn đề gì? | Dùng τ = −1,28 của E1.3 (`null_threshold_from: results/qa/E1.3.json`), tune trên val khi **mỗi câu chỉ có một đoạn vàng**. Trong E3.8, reader đọc top-5 và chỉ từ chối khi **cả 5 đoạn** đều có `null_odds > τ` (#68). Càng nhiều đoạn, càng dễ có một đoạn lọt ngưỡng, nên τ cũ làm reader ít từ chối hơn mức tối ưu. Hướng sửa (kế hoạch tuần 4): tune lại τ trên val trong đúng thiết lập top-5 |
| 95 | `results/rag/E3.8.json` (`gap_breakdown_f1`) | Khoảng cách 7,86 F1 giữa E3.8 (63,72) và oracle E1.3 (71,58) được phân rã thế nào? | Chia test1000 thành 3 nhóm rời nhau, mỗi phần = (số câu nhóm / 1.000) × (F1 oracle − F1 pipeline) trên nhóm đó. (1) HasAns mà retriever trượt (65 câu): 0,065 × (58,63 − 9,48) = **3,19**. (2) HasAns mà retriever trúng (631 câu), mất điểm vì đoạn nhiễu: 0,631 × (72,85 − 71,47) = **0,87**. (3) NoAns (304 câu), từ chối kém đi: 0,304 × (71,71 − 59,21) = **3,80**. Tổng 7,86. Kết luận: đoạn nhiễu gần như không hại reader; điểm mất nằm ở truy hồi trượt và ở quyết định từ chối (#94) |
| 96 | `E3.8.json` | Vì sao F1 khi retriever trượt vẫn 9,48, không phải 0? Vì sao oracle trên nhóm trượt chỉ 58,63? | Qrels chỉ ghi một đoạn vàng; đoạn khác có thể chứa đáp án hoặc trùng một phần token, nên F1 > 0. Oracle trên nhóm trượt thấp hơn nhóm trúng (58,63 so với 72,85): câu retriever trượt cũng là câu khó đọc hơn (hiệu ứng chọn mẫu), nên phần (1) là chênh trên **chính nhóm đó**, không giả định nhóm đó dễ như phần còn lại |
| 97 | `E3.8.json` | Reader (E3.8) so với LLM trong RAG thì nên chọn cái nào cho demo? | Reader: F1 63,72, trích nguồn đúng 71,84%, 133 ms/câu (35 truy hồi + 98 đọc), chạy được trên CPU. LoRA 1.5B cùng retriever, cùng test1000: F1 49,67, khoảng 1,9 giây/câu. Reader chỉ trích span, khó bịa nhưng không diễn đạt lại được; LLM linh hoạt hơn, hợp với câu quy chế cần tổng hợp. Vì vậy demo có chế độ CPU (BM25 + reader) và chế độ GPU (LLM) |

## 5. TV2: Retrieval và hạ tầng

| # | Câu hỏi | Ý chính |
|---|---|---|
| 1 | Công thức BM25? k1 và b nghĩa là gì? | Tổng theo từ của câu hỏi: IDF · tf·(k1+1)/(tf + k1·(1−b+b·\|D\|/avgdl)). k1 điều khiển mức bão hòa của tf; b điều khiển mức chuẩn hóa theo độ dài |
| 2 | Inverted index là gì? Tìm kiếm tốn bao nhiêu? | Ánh xạ từ → danh sách (đoạn, tf). Chỉ duyệt postings của các từ trong câu hỏi |
| 3 | IDF kiểu Lucene khác kiểu Okapi gốc thế nào? | ln(1 + (N−df+0,5)/(df+0,5)) luôn dương; công thức Okapi gốc có thể âm với từ quá phổ biến |
| 4 | Token âm tiết khác token từ thế nào đối với BM25? | Token từ chính xác ngữ nghĩa hơn nhưng phụ thuộc chất lượng tách từ; token âm tiết bền hơn với lỗi tách từ (E2.1 so với E2.2) |
| 5 | Bi-encoder khác cross-encoder thế nào? | Bi-encoder mã hóa câu hỏi và đoạn riêng nên tính trước được vector đoạn, rất nhanh. Cross-encoder mã hóa cả cặp nên chính xác hơn nhưng chậm, dùng để rerank |
| 6 | Dense retriever được huấn luyện thế nào? | Học tương phản (contrastive): kéo cặp (câu hỏi, đoạn đúng) lại gần, đẩy các đoạn khác (in-batch negatives, hard negatives) ra xa |
| 7 | Vì sao e5 cần tiền tố `query:` / `passage:`? | Mô hình được huấn luyện với tiền tố đó; bỏ đi làm chất lượng giảm |
| 8 | Vì sao chuẩn hóa vector rồi dùng inner product? | Với vector đơn vị, inner product bằng cosine; `IndexFlatIP` cho kết quả chính xác |
| 9 | FlatIP, IVF và HNSW khác nhau thế nào? | Flat tìm chính xác, hợp với kho nhỏ (vài nghìn đến vài chục nghìn đoạn). IVF và HNSW tìm xấp xỉ, dùng cho kho lớn |
| 10 | RRF hoạt động thế nào? Vì sao không cần chuẩn hóa điểm? k có vai trò gì? | Σ 1/(k + rank); chỉ dùng thứ hạng nên không quan tâm thang điểm. k lớn thì đóng góp của các thứ hạng đầu và sau gần nhau hơn |
| 11 | Weighted fusion cần lưu ý gì? | Thang điểm khác nhau nên phải min-max theo từng câu hỏi; trường hợp mọi điểm bằng nhau thì tránh chia cho 0; đoạn thiếu điểm thì gán 0 |
| 12 | Recall@k, MRR và nDCG khác nhau gì? Một đoạn đúng thì nDCG bằng bao nhiêu? | Recall@k: có hay không. MRR: thứ hạng đầu tiên. nDCG: chiết khấu theo vị trí. Một đoạn đúng thì nDCG = 1/log2(rank+1) |
| 13 | Vì sao BM25 mạnh trên ViQuAD? Hybrid giúp gì? | Câu hỏi được viết khi nhìn đoạn văn nên trùng từ nhiều. Hybrid kết hợp khớp từ vựng và khớp ngữ nghĩa |
| 14 | Answer-recall khác Recall@k ở đâu? | Đoạn khác cũng có thể chứa đáp án; qrels chỉ ghi một đoạn nên Recall@k có thể đánh giá thấp |
| 15 | Vì sao gắn tiêu đề Điều vào mỗi chunk quy chế? | Chunk tách theo Khoản thường mất ngữ cảnh "đang nói về điều gì"; tiêu đề giúp cả BM25 lẫn dense |
| 16 | Bootstrap CI là gì? Paired bootstrap dùng khi nào? | Lấy mẫu lại có hoàn lại để ước lượng độ biến động; paired bootstrap khi so hai hệ thống trên cùng một tập câu hỏi |

## 6. TV3: LLM, RAG, ảo giác và demo

| # | Câu hỏi | Ý chính |
|---|---|---|
| 1 | LLM sinh văn bản thế nào? | Tự hồi quy: mỗi bước dự đoán token tiếp theo; causal mask chỉ cho nhìn các token trước |
| 2 | Greedy khác sampling thế nào? Vì sao đánh giá dùng greedy? | Sampling dùng temperature và top-p nên ngẫu nhiên; greedy cho kết quả xác định, tái lập được |
| 3 | Lượng tử 4-bit ảnh hưởng gì? Model 7B 4-bit cần bao nhiêu bộ nhớ? | Giảm bộ nhớ nhiều, chất lượng giảm ít. 7B × 0,5 byte ≈ 3,5 GB trọng số, cộng thêm KV cache và các phần khác |
| 4 | Chat template là gì? Vì sao phải dùng đúng? | Định dạng vai trò system, user, assistant mà model được huấn luyện; dùng sai template thì model trả lời kém |
| 5 | Prompt của nhóm thiết kế thế nào? | System prompt yêu cầu chỉ dựa trên ngữ cảnh, đánh số đoạn [1..k], câu từ chối chuẩn, few-shot, có `prompt_version` |
| 6 | Vì sao RAG giảm ảo giác, và khi nào thì không? | Có bằng chứng trong ngữ cảnh để dựa vào. Không giảm khi truy hồi sai, ngữ cảnh nhiễu, hoặc LLM bỏ qua ngữ cảnh |
| 7 | "Lost in the middle" là gì? | Thông tin ở giữa ngữ cảnh dài dễ bị bỏ qua, nên đặt đoạn quan trọng lên đầu |
| 8 | Closed-book và oracle dùng để làm gì? | Đo cận dưới (không truy hồi) và cận trên (truy hồi hoàn hảo), từ đó tách lỗi do truy hồi khỏi lỗi do sinh |
| 9 | Tăng top-k thì sao? | Recall tăng nhưng nhiễu tăng, prompt dài hơn, chậm hơn; có điểm tối ưu (E3.6) |
| 10 | Ảo giác ngoại sinh khác nội sinh thế nào? 6 nhãn của nhóm là gì? | Ngoại sinh: thông tin không có trong ngữ cảnh. Nội sinh: mâu thuẫn với ngữ cảnh. Xem [04 §8](04-thi-nghiem-va-danh-gia.md#8-giao-thức-đánh-giá-ảo-giác) |
| 11 | Cohen's κ và Fleiss' κ? Vì sao không dùng % đồng ý? | κ = (p_o − p_e)/(1 − p_e) đã trừ phần trùng do ngẫu nhiên; Fleiss dùng cho nhiều người gán |
| 12 | Chấm faithfulness bằng NLI hoặc LLM-judge có hạn chế gì? | NLI bị giới hạn độ dài và nhạy với cách diễn đạt; LLM-judge có thiên lệch (thích câu dài, thích cùng họ mô hình) nên phải đo độ khớp với nhãn tay |
| 13 | Vì sao EM thấp với câu trả lời sinh ra? Contain bù được gì và có điểm yếu gì? | Câu sinh dài hơn span. Contain bỏ qua phần thừa, nhưng dễ trùng ngẫu nhiên với đáp án rất ngắn (vd. một chữ số) |
| 14 | Vì sao cần padding trái khi sinh theo batch? | Decoder sinh tiếp từ token cuối, nên token cuối của mọi câu trong batch phải thẳng hàng |
| 15 | Kiến trúc demo? | Gradio gọi backend; backend nạp lazy, có cache; có chế độ CPU (BM25 + reader) và chế độ GPU (LLM 4-bit) |

## 7. Giải thích kết quả

- Vì sao mô hình QA sai nhiều ở câu hỏi "tại sao" / "như thế nào"? Gợi ý: đáp án dài, ranh giới span mơ hồ.
- NoAns khó hơn hay dễ hơn HasAns với mô hình của nhóm? Vì sao? Ngưỡng τ ảnh hưởng thế nào?
- PhoBERT hay XLM-R tốt hơn trên ViQuAD? Giải thích bằng tokenizer, max length và dữ liệu pretrain.
- Vì sao hybrid **không** tốt hơn BM25 (nếu đúng là như vậy)? Khi nào dense có lợi hơn (bộ câu hỏi quy chế)?
- Khoảng cách từ RAG-hybrid đến oracle nói lên điều gì về retriever?
- LoRA làm tăng hay giảm tỉ lệ từ chối? Có đánh đổi với HasAns không?
- Nếu có thêm thời gian, em sẽ thử gì? Ví dụ: fine-tune bi-encoder với hard negatives, reranker, mô hình lớn hơn, tập ảo giác lớn hơn.

## 8. Xử lý tình huống

| Tình huống | Hướng trả lời hoặc thao tác |
|---|---|
| Đổi `doc_stride` từ 128 xuống 64 | Nhiều feature hơn nên chậm hơn; ít ca đáp án bị cắt đôi; F1 thường thay đổi ít |
| Tăng τ | Ít trả rỗng hơn, HasAns tăng, NoAns giảm |
| BM25 với `b = 0` hoặc `k1` nhỏ | `b = 0`: bỏ chuẩn hóa độ dài, đoạn dài được lợi. `k1` nhỏ: tf bão hòa nhanh, gần với kiểu chỉ xét có hay không có từ |
| RRF với k = 1 thay vì 60 | Thứ hạng 1 áp đảo, hybrid gần như chỉ theo retriever đứng đầu |
| Bỏ tiền tố của e5 | Recall giảm. Chạy lại `eval_retrieval` với `--set dense.query_prefix=""` để kiểm chứng |
| Temperature từ 0 lên 1 | Câu trả lời đa dạng hơn, không tái lập được, dễ ảo giác hơn |
| Sửa nhanh: thêm cụm từ chối mới | Sửa danh sách mẫu nhận diện trong `generation/postprocess.py`, thêm test, chạy `pytest` |
| Sửa nhanh: đổi `top_k` | `--set top_k=3` khi chạy, không cần sửa code |
| Sửa nhanh: chuẩn hóa không lowercase | Sửa `normalize_for_match`, chạy lại test metric và giải thích EM/F1 sẽ thay đổi thế nào |

## 9. Câu hỏi đã gặp (ghi sau mỗi buổi)

| Ngày | Buổi | Người được hỏi | Câu hỏi | Trả lời đã tốt chưa? Cần ôn gì? |
|---|---|---|---|---|
| | Review chéo lần 1 (T3-N6) | | | |
| | Mock vòng 1 (T4-N6) | | | |
| | Mock vòng 2 (T4-N7) | | | |

## 10. Lịch luyện tập

| Khi nào | Hình thức | Ghi chú |
|---|---|---|
| Suốt quá trình | Review PR có câu hỏi | Reviewer hỏi ít nhất một câu mỗi PR |
| T3-N6 | Review chéo lần 1 | Mỗi người trình bày 15 phút, hai người còn lại hỏi |
| T4-N6–N7 | Mock vấn đáp 2 vòng | Mỗi người khoảng 7 phút, có câu về phần người khác và một đoạn code chọn ngẫu nhiên |
| T6 (trước buổi thi) | Tự ôn 30 phút | Đọc lại file này và code của mình |

## TV2 tuần 3 — câu hỏi vấn đáp

- Vì sao BM25 grid NumPy phải khớp cả điểm lẫn tie-break của bản tham chiếu? Trọng số k1/b tác động thế nào tới độ bão hòa tần suất và chuẩn hóa độ dài?
- Vì sao bật stopword nhưng không lọc token là một ablation vô hiệu? Tại sao giữ từ phủ định/từ hỏi?
- Khi replay cache top-100, có được thử N=200 không? Tại sao latency replay không phải latency encode+search?
- Vì sao chọn RRF-k/alpha trên val, còn curve/error dùng test cố định? Có được gộp BM25-best mới và fusion-best rồi khai là cấu hình đã đánh giá không?
- Khi Nga khớp substring trong Singapore, answer-recall có chứng minh đáp án đúng không?
- Vì sao NoAns hỏi Việt Nam nhưng gold-context là Uganda không phải một phán xét relevance bình thường cho retrieval mở?
- Metric theo Điều có cần gộp các Khoản trước cutoff k không? Mẫu số 51 và 60 khác nhau vì đâu?
- Một Điều dài 1.221 từ, một Khoản 620 từ và window200 gây khác biệt gì với encoder giới hạn 512 token? Kết quả BM25 chunking chưa đủ để kết luận về dense.
