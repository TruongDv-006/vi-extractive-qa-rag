# 08. Tài liệu tham khảo

> Đề yêu cầu: *"Related Work: chỉ trích dẫn tài liệu nhóm đã đọc."* Vì vậy chỉ đánh dấu **Đã đọc** khi thực sự đọc xong, và chỉ trích những bài đã đánh dấu.
> BibTeX lấy từ ACL Anthology, trang hội nghị hoặc arXiv rồi đưa vào `reports/shared/references.bib`, giữ **đúng key** như bảng dưới. Trước khi dùng phải kiểm tra lại thông tin xuất bản (tác giả, năm, nơi công bố).

## 1. Bài chính (cả nhóm đọc trong T1, task T1-ALL-03)

| # | Tài liệu | Nơi công bố | Dùng cho | BibTeX key | Đã đọc |
|---|---|---|---|---|---|
| 1 | Nguyen và cộng sự. *A Vietnamese Dataset for Evaluating Machine Reading Comprehension* (UIT-ViQuAD) | COLING 2020 | Dữ liệu, Related Work | `nguyen-etal-2020-vietnamese` | [ ] TV1 [ ] TV2 [ ] TV3 |
| 2 | Nguyen và cộng sự. *VLSP 2021 – ViMRC Challenge: Vietnamese Machine Reading Comprehension* (giới thiệu UIT-ViQuAD 2.0) | VNU Journal of Science: CS & CE, 2022 | Dữ liệu, câu hỏi không có đáp án | `nguyen2022vimrc` | [ ] TV1 [ ] TV2 [ ] TV3 |
| 3 | Lewis và cộng sự. *Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks* | NeurIPS 2020 | RAG | `lewis2020rag` | [ ] TV1 [ ] TV2 [ ] TV3 |
| 4 | Karpukhin và cộng sự. *Dense Passage Retrieval for Open-Domain Question Answering* | EMNLP 2020 | Dense retrieval, retriever-reader | `karpukhin-etal-2020-dense` | [ ] TV1 [ ] TV2 [ ] TV3 |

## 2. Theo mảng

### TV1: Extractive QA và LoRA

| # | Tài liệu | Nơi công bố | Dùng cho | BibTeX key | Đã đọc |
|---|---|---|---|---|---|
| 5 | Rajpurkar, Jia, Liang. *Know What You Don't Know: Unanswerable Questions for SQuAD* | ACL 2018 | Câu không có đáp án, metric | `rajpurkar-etal-2018-know` | [ ] |
| 6 | Devlin và cộng sự. *BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding* | NAACL 2019 | Span head cho QA | `devlin-etal-2019-bert` | [ ] |
| 7 | Nguyen, Nguyen. *PhoBERT: Pre-trained language models for Vietnamese* | Findings of EMNLP 2020 | PhoBERT | `nguyen-tuan-nguyen-2020-phobert` | [ ] |
| 8 | Conneau và cộng sự. *Unsupervised Cross-lingual Representation Learning at Scale* (XLM-R) | ACL 2020 | XLM-R | `conneau-etal-2020-unsupervised` | [ ] |
| 9 | Vu và cộng sự. *VnCoreNLP: A Vietnamese Natural Language Processing Toolkit* | NAACL 2018 (Demo) | Tách từ RDRSegmenter | `vu-etal-2018-vncorenlp` | [ ] |
| 10 | Hu và cộng sự. *LoRA: Low-Rank Adaptation of Large Language Models* | ICLR 2022 | LoRA | `hu2022lora` | [ ] |
| 11 | Dettmers và cộng sự. *QLoRA: Efficient Finetuning of Quantized LLMs* | NeurIPS 2023 | QLoRA, NF4 | `dettmers2023qlora` | [ ] |

### TV2: Retrieval

| # | Tài liệu | Nơi công bố | Dùng cho | BibTeX key | Đã đọc |
|---|---|---|---|---|---|
| 12 | Robertson, Zaragoza. *The Probabilistic Relevance Framework: BM25 and Beyond* | Foundations and Trends in IR, 2009 | BM25 | `robertson2009bm25` | [ ] |
| 13 | Chen và cộng sự. *Reading Wikipedia to Answer Open-Domain Questions* (DrQA) | ACL 2017 | Retriever-reader | `chen-etal-2017-reading` | [ ] |
| 14 | Reimers, Gurevych. *Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks* | EMNLP-IJCNLP 2019 | Bi-encoder | `reimers-gurevych-2019-sentence` | [ ] |
| 15 | Wang và cộng sự. *Multilingual E5 Text Embeddings: A Technical Report* | arXiv 2024 | multilingual-e5 | `wang2024me5` | [ ] |
| 16 | Chen và cộng sự. *M3-Embedding (BGE M3): Multi-Linguality, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation* | Findings of ACL 2024 | bge-m3 | `chen-etal-2024-m3` | [ ] |
| 17 | Cormack, Clarke, Büttcher. *Reciprocal Rank Fusion Outperforms Condorcet and Individual Rank Learning Methods* | SIGIR 2009 | RRF | `cormack2009rrf` | [ ] |
| 18 | Johnson, Douze, Jégou. *Billion-scale Similarity Search with GPUs* (FAISS) | IEEE Trans. Big Data, 2019 | FAISS | `johnson2019faiss` | [ ] |
| 19 | Koehn. *Statistical Significance Tests for Machine Translation Evaluation* | EMNLP 2004 | Paired bootstrap | `koehn-2004-statistical` | [ ] |

### TV3: LLM, RAG và ảo giác

| # | Tài liệu | Nơi công bố | Dùng cho | BibTeX key | Đã đọc |
|---|---|---|---|---|---|
| 20 | Liu và cộng sự. *Lost in the Middle: How Language Models Use Long Contexts* | TACL 2024 | Thứ tự đoạn trong prompt | `liu-etal-2024-lost` | [ ] |
| 21 | Ji và cộng sự. *Survey of Hallucination in Natural Language Generation* | ACM Computing Surveys 2023 | Định nghĩa ảo giác | `ji2023survey` | [ ] |
| 22 | Es và cộng sự. *RAGAS: Automated Evaluation of Retrieval Augmented Generation* | EACL 2024 (Demo) | Faithfulness | `es-etal-2024-ragas` | [ ] |
| 23 | Zheng và cộng sự. *Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena* | NeurIPS 2023 (Datasets & Benchmarks) | LLM-as-judge và thiên lệch | `zheng2023judging` | [ ] |
| 24 | Qwen Team. *Qwen2.5 Technical Report* | arXiv 2024 | LLM chính (nếu chọn Qwen) | `qwen2025qwen25` | [ ] |
| 25 | Conneau và cộng sự. *XNLI: Evaluating Cross-lingual Sentence Representations* | EMNLP 2018 | NLI có tiếng Việt cho bộ chấm tự động | `conneau-etal-2018-xnli` | [ ] |
| 26 | Cohen (1960), *A Coefficient of Agreement for Nominal Scales*; Fleiss (1971), *Measuring Nominal Scale Agreement Among Many Raters* | Educ. Psychol. Meas.; Psychol. Bulletin | Hệ số κ | `cohen1960kappa`, `fleiss1971kappa` | [ ] |

## 3. Mô hình, dữ liệu và thư viện cần trích dẫn

| Thành phần | Trích dẫn | Ghi chú |
|---|---|---|
| UIT-ViQuAD 2.0 | #1, #2 | Giấy phép riêng của UIT NLP, không phân phối lại |
| `xlm-roberta-base` / `-large` | #8 | |
| `vinai/phobert-base-v2` / `phobert-large` | #7 (và model card) | Cần tách từ bằng VnCoreNLP (#9) |
| `intfloat/multilingual-e5-base` | #15 | |
| `BAAI/bge-m3`, `BAAI/bge-reranker-v2-m3` | #16 (và model card) | |
| `bkai-foundation-models/vietnamese-bi-encoder` | Model card trên Hugging Face (`@misc`) | |
| `Qwen/Qwen2.5-*-Instruct` | #24 | |
| `Viet-Mistral/Vistral-7B-Chat`, `SeaLLMs/SeaLLMs-v3-*` (nếu dùng) | Model card / báo cáo kỹ thuật tương ứng | Kiểm tra lại nguồn trích dẫn chính thức |
| Mô hình NLI đa ngữ (nếu dùng) | Model card + DeBERTaV3 (He và cộng sự, ICLR 2023) + #25 | |
| Hugging Face Transformers | Wolf và cộng sự, EMNLP 2020 (Demo) | `wolf-etal-2020-transformers` |
| Hugging Face Datasets | Lhoest và cộng sự, EMNLP 2021 (Demo) | `lhoest-etal-2021-datasets` |
| sentence-transformers | #14 | |
| FAISS | #18 | |
| bm25s (nếu dùng để đối chiếu) | Lù, arXiv 2024 | `lu2024bm25s` |
| PEFT, TRL, bitsandbytes | Repo GitHub (`@misc`); bitsandbytes kèm #11 | |
| VnCoreNLP / pyvi / underthesea | #9 / repo GitHub (`@misc`) | |
| Gradio | Abid và cộng sự, arXiv 2019 | `abid2019gradio` |
| Weights & Biases | Biewald, 2020 (`@misc`) | |

## 4. Ghi chú đọc bài (mỗi bài khoảng 3–5 dòng)

> Mẫu: **[#] Tên ngắn (người đọc, ngày)**: (1) bài giải quyết vấn đề gì; (2) phương pháp chính; (3) kết quả hoặc con số đáng nhớ; (4) liên quan gì đến dự án và dùng ở mục nào của báo cáo.

- **[1] UIT-ViQuAD** (_, __/__):
- **[2] ViMRC 2021 / UIT-ViQuAD 2.0** (_, __/__):
- **[3] RAG** (_, __/__):
- **[4] DPR** (_, __/__):
