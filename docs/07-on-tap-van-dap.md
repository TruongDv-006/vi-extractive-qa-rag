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
| 3 | Câu không có đáp án được xử lý thế nào khi huấn luyện và khi suy luận? | Nhãn trỏ về CLS; khi suy luận so null score với span tốt nhất cộng ngưỡng τ |
| 4 | τ chọn thế nào? Tăng τ thì sao? | Quét τ trên val để F1 lớn nhất. τ cao thì ít trả rỗng hơn: HasAns tăng, NoAns giảm |
| 5 | Hậu xử lý n-best lọc những span nào? | end < start, span nằm ngoài ngữ cảnh (phần câu hỏi), span dài hơn `max_answer_tokens` |
| 6 | EM khác F1 thế nào? Vì sao F1 tính theo âm tiết? Chuẩn hóa gồm những gì? | EM yêu cầu khớp hoàn toàn; F1 tính trên tập token. Âm tiết là đơn vị tự nhiên khi tách theo khoảng trắng. Chuẩn hóa: NFC, dấu thanh, lowercase, bỏ dấu câu |
| 7 | Vì sao PhoBERT cần tách từ? Không tách thì sao? | PhoBERT được pretrain trên văn bản đã tách từ bằng RDRSegmenter; không tách thì input lệch với phân phối pretrain (E1.6) |
| 8 | Tokenizer PhoBERT không có `offset_mapping`, em căn chỉnh thế nào? Đáp án nằm giữa một từ ghép thì sao? | Ánh xạ ký tự ↔ từ ↔ subword; mở rộng ra biên từ và đếm số ca lệch biên |
| 9 | XLM-R và PhoBERT khác nhau ở đâu? | Đa ngữ (khoảng 100 ngôn ngữ, vocab khoảng 250k, tối đa 512 token) so với đơn ngữ tiếng Việt (vocab khoảng 64k, tối đa 256 token); dữ liệu pretrain khác nhau |
| 10 | Base và large đánh đổi gì? Vì sao large dùng lr nhỏ hơn? | Large chính xác hơn nhưng chậm và tốn bộ nhớ; nhiều tham số thì dễ mất ổn định nên cần lr nhỏ |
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
| 32 | `qa_metrics.py` | Thuật toán tìm ngưỡng null tốt nhất? | Bắt đầu: mọi câu trả rỗng (điểm = số câu NoAns). Sắp theo `null_odds` tăng dần, lần lượt "mở" từng câu: HasAns cộng điểm của nó, NoAns có dự đoán bị trừ 1; ghi τ tại kỷ lục. Trả rỗng khi `null_odds > τ`. Viết lại theo `evaluate-v2.0.py` của SQuAD |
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
