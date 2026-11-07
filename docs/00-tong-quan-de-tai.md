# 00. Tổng quan đề tài và yêu cầu

## 1. Đề tài 10: Hỏi đáp tiếng Việt bằng extractive QA và RAG

Tóm tắt theo file đề bài của môn Học sâu:

| Mục | Nội dung |
|---|---|
| **Mô tả** | Xây dựng hai hệ thống hỏi đáp tiếng Việt: (1) mô hình trích câu trả lời từ đoạn văn cho sẵn; (2) hệ thống truy hồi kết hợp sinh (RAG) trên kho tài liệu |
| **Đầu vào** | Câu hỏi tiếng Việt. Với extractive QA thì kèm một đoạn văn ngữ cảnh; với RAG thì kèm một kho tài liệu |
| **Đầu ra** | Câu trả lời (một đoạn trích trong ngữ cảnh, hoặc câu trả lời được sinh ra) kèm tài liệu nguồn được truy hồi |
| **Dữ liệu** | UIT-ViQuAD 2.0, hoặc một kho tài liệu như quy chế đào tạo. **Nhóm dùng cả hai** (xem mục 3) |
| **Kiến thức liên quan** | Question answering, BM25, dense retrieval, pretrained LM, LLM, LoRA |
| **Yêu cầu tối thiểu** (đủ để đạt khá) | Fine-tune PhoBERT hoặc XLM-R cho extractive QA (đánh giá EM và F1); xây hệ thống RAG gồm retriever (BM25 và dense embedding) và một LLM mã nguồn mở |
| **Mở rộng** (cần để đạt giỏi) | So sánh BM25, dense và hybrid retrieval; đánh giá hiện tượng ảo giác; fine-tune LLM nhỏ bằng LoRA; làm chatbot demo |
| **Phân công gợi ý** | (1) extractive QA; (2) retriever và đánh giá truy hồi; (3) LLM, sinh câu trả lời và demo |
| **Chỉ số đánh giá / mức GPU** | EM, F1, Recall@k. Mức GPU: **Cao** (nhóm chạy trên Colab/Kaggle T4, xem [04](04-thi-nghiem-va-danh-gia.md)) |

Phân công thực tế của nhóm điều chỉnh nhẹ so với gợi ý: **LoRA giao cho TV1** để cân tải ở tuần 3. Đề cho phép chia lại nhưng phải ghi rõ trong báo cáo (mục "Đóng góp của thành viên"). Chi tiết ở [01](01-ke-hoach-4-tuan.md).

## 2. Hai hệ thống

```mermaid
flowchart LR
  subgraph S1["Hệ thống 1: Extractive QA"]
    Q1["Câu hỏi"] --> M1["XLM-R / PhoBERT<br/>+ span head (start, end)"]
    C1["Đoạn văn ngữ cảnh"] --> M1
    M1 --> A1["Đoạn trích trả lời<br/>hoặc rỗng (không có đáp án)"]
  end
  subgraph S2["Hệ thống 2: RAG"]
    Q2["Câu hỏi"] --> R["Retriever<br/>BM25 · Dense · Hybrid"]
    K[("Kho tài liệu<br/>đoạn ViQuAD · quy chế đào tạo")] --> R
    R --> P["Top-k đoạn<br/>+ prompt có đánh số [1..k]"]
    P --> G["LLM mã nguồn mở<br/>(4-bit, có thể thêm LoRA)"]
    P -.-> RD["Extractive reader<br/>(để so sánh)"]
    G --> A2["Câu trả lời + nguồn trích dẫn"]
    RD -.-> A2
  end
```

- **Extractive QA** học vị trí bắt đầu và kết thúc của câu trả lời trong đoạn văn. Câu hỏi không có đáp án (UIT-ViQuAD 2.0 có loại này) được dự đoán bằng token CLS kết hợp ngưỡng null score.
- **RAG** truy hồi top-k đoạn liên quan, đưa vào prompt rồi để LLM sinh câu trả lời ngắn kèm số thứ tự đoạn đã dùng. Khi tài liệu không chứa thông tin, LLM phải trả câu từ chối chuẩn: *"Không tìm thấy thông tin trong tài liệu."*
- **Cầu nối giữa hai hệ thống:** mô hình extractive QA đã fine-tune cũng được dùng làm *reader* trong pipeline "retriever + reader" (E3.8). Nhờ vậy nhóm so sánh được trực tiếp giữa *trích xuất* và *sinh*.

## 3. Dữ liệu sử dụng

| Dữ liệu | Vai trò | Ghi chú |
|---|---|---|
| **UIT-ViQuAD 2.0** | Huấn luyện và đánh giá extractive QA; các đoạn văn của nó tạo thành **kho RAG chính** để đánh giá định lượng (mỗi câu hỏi có sẵn đoạn đúng, nên tính được Recall@k) | Gồm câu hỏi có đáp án và **không có đáp án**. Val được tách từ train theo bài viết; test là dev chính thức. Có giấy phép riêng, không commit vào repo |
| **Quy chế đào tạo** của trường | Kho RAG thứ hai cho **chatbot demo**. Đánh giá bằng 60–90 câu hỏi nhóm tự soạn | Văn bản công khai, phải ghi nguồn. Chia chunk theo Chương/Điều/Khoản |

Chi tiết: [data/README.md](../data/README.md) và [modules/02](modules/02-du-lieu-va-xu-ly-tieng-viet.md).

## 4. Checklist yêu cầu và cách nhóm thực hiện

Ký hiệu loại: **BB** = bắt buộc (yêu cầu tối thiểu) · **MR** = mở rộng (để đạt giỏi) · **TC** = nhóm tự thêm để phân tích sâu hơn. Exp ID tra trong [04](04-thi-nghiem-va-danh-gia.md).

| # | Yêu cầu | Loại | Cách thực hiện | Module | Người | Tuần | Exp ID | Xong |
|---|---|---|---|---|---|---|---|---|
| 1 | Fine-tune PhoBERT **hoặc** XLM-R cho extractive QA | BB | Làm **cả hai** để so sánh: XLM-R-base, PhoBERT-base (large nếu kịp) | `qa/` | TV1 | T1–T2 | E1.0–E1.4 | [ ] |
| 2 | Đánh giá EM và F1 | BB | EM/F1 có chuẩn hóa tiếng Việt, tách HasAns/NoAns, tune ngưỡng null trên val | `evaluation/qa_metrics` | TV1 | T1–T2 | E1.x | [ ] |
| 3 | Retriever BM25 | BB | **Nhóm tự cài** BM25 (inverted index), đối chiếu với thư viện; thử token âm tiết và token từ | `retrieval/bm25` | TV2 | T1 | E2.1–E2.3 | [ ] |
| 4 | Retriever dense embedding | BB | multilingual-e5-base, bge-m3, vietnamese-bi-encoder với FAISS | `retrieval/dense` | TV2 | T2 | E2.4–E2.6 | [ ] |
| 5 | LLM mã nguồn mở sinh câu trả lời kèm nguồn | BB | Qwen2.5 (3B/7B, 4-bit) hoặc Vistral/SeaLLMs tùy kết quả smoke test; prompt có trích dẫn [i] | `generation/`, `rag/` | TV3 | T1–T2 | E3.2–E3.5 | [ ] |
| 6 | Đánh giá truy hồi (Recall@k) | BB | Recall@{1,5,10,20,100}, MRR@10, nDCG@10, answer-recall, độ trễ | `evaluation/retrieval_metrics` | TV2 | T1–T2 | E2.x | [ ] |
| 7 | So sánh BM25, dense và hybrid | MR | Hybrid RRF và weighted; so sánh cả ở mức truy hồi và mức RAG end-to-end; có ablation | `retrieval/hybrid` | TV2, TV3 | T2–T3 | E2.7–E2.10, E3.2–E3.4 | [ ] |
| 8 | Đánh giá hiện tượng ảo giác | MR | Gán nhãn tay 180 mẫu (6 nhãn, Fleiss' κ) + bộ chấm tự động (NLI/LLM-judge) + khả năng từ chối | `evaluation/hallucination` | TV3 + cả nhóm | T2–T3 | E4.1–E4.3 | [ ] |
| 9 | Fine-tune LLM nhỏ bằng LoRA | MR | QLoRA Qwen2.5-1.5B-Instruct trên dữ liệu SFT tạo từ ViQuAD train | `lora/` | TV1 | T2–T3 | E5.1–E5.2 | [ ] |
| 10 | Chatbot demo | MR | Gradio 2 tab (QA và chatbot RAG), hiển thị nguồn, cho chọn kho, retriever và bộ sinh | `app/` | TV3 | T2–T4 | — | [ ] |
| 11 | Retriever + extractive reader so với retriever + LLM | TC | Dùng mô hình QA đã fine-tune làm reader | `rag/reader_pipeline` | TV1, TV2 | T2 | E3.8 | [ ] |
| 12 | Closed-book và oracle | TC | Định lượng phần đóng góp của truy hồi (cận dưới và cận trên) | `rag/pipeline` | TV3 | T2 | E3.1, E3.5 | [ ] |
| 13 | Kho quy chế và bộ câu hỏi tự soạn | TC | Đánh giá retrieval và RAG trên miền khác Wikipedia | `data/quyche`, `rag/` | TV2, TV3 | T2–T3 | E6.1–E6.3 | [ ] |
| 14 | Khoảng tin cậy bootstrap cho các so sánh chính | TC | 95% CI và paired bootstrap | `evaluation/stats` | TV2 | T3 | — | [ ] |

## 5. Tiêu chí chấm và hành động của nhóm

Điểm bài tập lớn gồm **70% điểm nhóm** và **30% vấn đáp cá nhân**.

| Thành phần | Tỉ trọng | Đề yêu cầu | Nhóm làm gì |
|---|---|---|---|
| Kỹ thuật và thí nghiệm | 25% | Cài đặt đúng, phần tự cài đạt yêu cầu, thí nghiệm có kiểm soát. **Không chấm theo độ chính xác cao hay thấp** | Có danh sách phần tự cài rõ ràng (BM25, span head + loss, tiền/hậu xử lý QA, căn chỉnh PhoBERT, fusion, pipeline RAG, metric, Fleiss' κ). Cố định split, seed và tập test; mỗi lần chỉ đổi một yếu tố; có unit test |
| Phân tích và báo cáo | 25% | Ablation, phân tích lỗi, giải thích kết quả, đúng format ACL, trích dẫn đúng | Ablation E1.5–E1.7, E2.9–E2.10, E3.6; phân tích lỗi theo loại câu hỏi, lỗi truy hồi và ảo giác; bootstrap CI; checklist ACL ở [06](06-bao-cao-acl-va-thuyet-trinh.md) |
| Quá trình | 10% | Proposal và milestone đúng hạn; lịch sử commit và log huấn luyện đều đặn trong 6 tuần | Hạn nội bộ sớm hơn 1 ngày; mỗi người có commit ít nhất 3–4 ngày mỗi tuần (kể cả T5–T6); log W&B chia sẻ với giảng viên |
| Thuyết trình và demo | 10% | Trình bày rõ ràng, demo chạy được | Slide 10–12 phút, tập 2 lượt; demo có chế độ CPU dự phòng và video dự phòng |
| Vấn đáp | 30% (cá nhân) | Hiểu code mình phụ trách, hiểu phương pháp, giải thích kết quả, xử lý tình huống | Review chéo qua PR, buổi trình bày module ở T3, mock vấn đáp ở T4, ngân hàng câu hỏi ở [07](07-on-tap-van-dap.md) |

**Ngưỡng vấn đáp:** sinh viên có điểm vấn đáp dưới 4/10 thì tổng điểm bài tập lớn không vượt quá 5/10. Vì vậy **mỗi người phải nắm chắc phần của mình và nắm ý chính phần của người khác**.

## 6. Quy định chung và cách tuân thủ

| Quy định | Cách nhóm tuân thủ | Task |
|---|---|---|
| Tạo repo GitHub và mời giảng viên ngay từ tuần 1 | Owner repo mời giảng viên ngày đầu tiên | T1-ALL-02 |
| Log huấn luyện (W&B hoặc TensorBoard) phải chia sẻ với giảng viên | W&B project `viqa-rag` (team academic hoặc public), link ghi trong README và proposal | T1-ALL-02 |
| Code bị kiểm tra trùng lặp bằng MOSS hoặc JPlag | Tự viết code; đoạn tham khảo ghi `# Adapted from <url>`; không chép repo phổ biến | Mọi task |
| Được dùng công cụ AI nhưng phải khai báo đã dùng vào việc gì | Ghi nhật ký ở [09](09-nhat-ky-su-dung-ai.md), tổng hợp vào báo cáo | Mọi task |
| Được dùng mã nguồn mở và mô hình pretrained nhưng phải trích dẫn và ghi rõ phần tự cài | Bảng "tự cài vs thư viện" trong mục Method của báo cáo | T4-ALL-01 |
| Phần vượt giới hạn trang không được chấm | Kiểm tra số trang trước khi nộp (checklist ở [06](06-bao-cao-acl-va-thuyet-trinh.md)) | T1/T3/T4 |
| Nộp muộn bị trừ điểm theo ngày | Hạn nội bộ sớm hơn hạn thật 1 ngày | — |
| Kết quả không vượt baseline vẫn có thể được điểm tốt nếu thí nghiệm đúng và phân tích được nguyên nhân | Mọi kết quả, kể cả kết quả "xấu", đều ghi vào sổ thí nghiệm và có phần phân tích | — |
| Không đưa dữ liệu lớn hoặc trọng số lớn vào repo; dùng link tải ngoài | `.gitignore` chặn sẵn; checkpoint để trên HF Hub (private), link ghi trong `results/README.md` | — |
| Có README hướng dẫn cài đặt, tải dữ liệu, huấn luyện, đánh giá; có `requirements.txt`; có script tái tạo bảng kết quả chính | README gốc + `scripts/report/make_tables.py` | T1-TV2-01, T4-TV2-01 |

## 7. Mốc nộp và sản phẩm

| Mốc | Hạn chính thức | Hạn nội bộ | Sản phẩm | Biên tập |
|---|---|---|---|---|
| Proposal | Cuối T1 | T1-N6 | PDF ≤ 2 trang: bài toán, đầu vào/đầu ra, dữ liệu, baseline dự kiến, cách đánh giá, phân công | TV3 |
| Milestone report | Cuối T3 | T3-N6 | PDF ≤ 4 trang: kết quả baseline, tiến độ, khó khăn, kế hoạch còn lại | TV2 |
| Bản nháp báo cáo (không chấm) | T5 | Cuối T4 | PDF đủ 8 trang | TV1 |
| Báo cáo cuối và sản phẩm kèm theo | T6 | Cuối T4, chỉnh tiếp trong T5–T6 | `NhomXX_DeTai10.pdf` (≤ 8 trang nội dung), repo, slide, demo | TV1 (báo cáo), TV3 (slide, demo) |
| Thuyết trình và vấn đáp | T6 | — | Slide 10–12 phút, demo; mỗi người khoảng 5–7 phút vấn đáp | Cả nhóm |

## 8. Phạm vi: những gì nhóm **không** làm

- Không huấn luyện LLM từ đầu, chỉ dùng LLM mã nguồn mở có sẵn (có thể thêm LoRA).
- Không dùng API trả phí (GPT, Gemini, Claude...) làm bộ sinh câu trả lời. Bộ chấm LLM-judge cũng dùng mô hình mở.
- Không làm câu hỏi đa bước (multi-hop) và không làm OCR cho PDF dạng ảnh scan (chỉ dùng văn bản có lớp text).
- Chatbot trả lời từng câu hỏi độc lập (single-turn). Bộ nhớ hội thoại nhiều lượt chỉ là tùy chọn nếu dư thời gian.
- Không triển khai production. Demo chạy trên Colab (có link share) hoặc chạy local ở chế độ CPU.

## 9. Thuật ngữ

| Thuật ngữ | Giải thích ngắn |
|---|---|
| **EM (Exact Match)** | Tỉ lệ câu dự đoán trùng khớp hoàn toàn với một đáp án sau khi chuẩn hóa |
| **F1 (QA)** | F1 giữa tập token (âm tiết) của dự đoán và đáp án, lấy giá trị lớn nhất trên các đáp án |
| **HasAns / NoAns** | Tập câu hỏi có đáp án và tập câu hỏi không có đáp án |
| **Null score / ngưỡng null** | Điểm của "không có đáp án" (token CLS). Nếu điểm này vượt span tốt nhất quá ngưỡng τ thì trả rỗng |
| **max_length / doc_stride** | Độ dài tối đa một cửa sổ token và độ chồng lấn giữa các cửa sổ khi đoạn văn quá dài |
| **BM25** | Hàm xếp hạng từ vựng dựa trên tần suất từ (TF), độ hiếm (IDF) và chuẩn hóa độ dài văn bản (tham số k1, b) |
| **Dense retrieval / bi-encoder** | Mã hóa câu hỏi và đoạn văn thành vector riêng rẽ, xếp hạng theo cosine hoặc inner product |
| **Cross-encoder / reranker** | Mã hóa cặp (câu hỏi, đoạn) cùng lúc để chấm lại điểm top ứng viên. Chính xác hơn nhưng chậm hơn |
| **FAISS** | Thư viện tìm kiếm vector gần nhất (dùng `IndexFlatIP` để tìm chính xác) |
| **Hybrid / RRF** | Kết hợp nhiều retriever. RRF: điểm = Σ 1/(k + rank) |
| **Recall@k / MRR / nDCG** | Tỉ lệ có đoạn đúng trong top-k / trung bình nghịch đảo thứ hạng của đoạn đúng đầu tiên / độ lợi tích lũy có chiết khấu theo vị trí |
| **Closed-book / oracle** | LLM trả lời không có tài liệu / LLM được đưa thẳng đoạn đúng (cận trên của truy hồi) |
| **Từ chối (abstention)** | Mô hình trả câu từ chối chuẩn khi tài liệu không chứa thông tin |
| **Ảo giác (hallucination)** | Câu trả lời không được ngữ cảnh hỗ trợ: bịa thêm (extrinsic) hoặc mâu thuẫn với ngữ cảnh (intrinsic) |
| **Faithfulness** | Mức độ câu trả lời trung thành với ngữ cảnh đã truy hồi |
| **LoRA / QLoRA** | Fine-tune bằng ma trận hạng thấp cộng vào trọng số đã đóng băng / LoRA trên mô hình nền lượng tử 4-bit (NF4) |
| **SFT** | Supervised fine-tuning trên cặp (prompt, câu trả lời mẫu) |
| **LLM-as-judge** | Dùng một LLM để chấm câu trả lời theo rubric |
| **Cohen's / Fleiss' κ** | Độ đồng thuận giữa 2 / nhiều người gán nhãn, đã loại phần trùng do ngẫu nhiên |
| **Bootstrap CI** | Khoảng tin cậy ước lượng bằng cách lấy mẫu lặp có hoàn lại trên tập test |
