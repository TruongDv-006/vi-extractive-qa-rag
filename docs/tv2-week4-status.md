# TV2 tuần 4 — 03/12/2026

Làm việc trong repo `viqa-rag`, nhánh mới `tv2/week4-reproducibility`, dựa trên `origin/main` commit `2d75bea`. Không tự stage, commit, push, merge hoặc tag. Notebook cá nhân `Lab08_Dot_Product.ipynb` giữ nguyên ngoài phạm vi.

## Trạng thái tuần 3 trước khi bàn giao tuần 4

- T3-TV2-01: E2.9/E2.10, đường cong Recall@k xong; chỉ chọn trên val.
- T3-TV2-02: 50 lỗi retrieval đã phân tích, có ghi rõ AI hỗ trợ; không khai là nhãn người độc lập.
- T3-TV2-03: bản quy chế v2 60 câu đã đủ BM25/BGE/hybrid. Nhóm tăng lên v3 85 câu (72 HasAns/13 NoAns), E6.1 v3 đã complete: đủ BM25/dense/hybrid, đã tính lại metric và kiểm tra hash/code/protocol/index từ ZIP GPU. R@1=87,50/91,67/95,83%, MRR@10=92,65/94,38/97,45%; R@10 đều 100% trên 72 HasAns. Không dùng kết quả v2 thay v3.
- E6.3 đã chạy lại v3: R@1 theo Điều/Khoản/window200 = 87,50/86,11/88,89%; R@10 đều 100% trên 72 HasAns. Snapshot 60 câu giữ riêng `E6.3_quyche60_v2.json`. Không dùng test để chọn chunking.
- E2.11 reranker tùy chọn chưa chạy. Không cản hoàn tất phần chính trên snapshot v2.
- Nhãn ảo giác TV2 đủ 73 câu; 15 sửa nhãn đã có trong commit `18c35d6` ở nhánh cũ, main chưa nhận. Bản sửa được giữ nguyên trong working tree mới, không chấm lại hoặc mở key.

## Phần kỹ thuật tuần 4 TV2 đã thực hiện

- T4-TV2-01: `make_tables` mở rộng QA/retrieval/RAG/LoRA, bảng Điều theo phiên bản và ledger metric có source/status/view; `make_figures` sinh PNG/PDF từ kết quả nhỏ đã commit, kèm bản sao cho ACL. Manifest SHA-256 ghi nguồn, kết quả partial và thí nghiệm thiếu. Không bịa bảng/hình E4.x khi TV3 chưa gộp nhãn.
- Có `make report`, CLI chạy độc lập và CI CPU chạy sinh bảng/hình. Hướng dẫn cài đặt/dữ liệu/train/eval/demo/checkpoint/index ở `docs/tv2-reproducibility.md`, README trỏ đến lệnh thực tế. Không tạo URL index chưa phát hành.
- `evaluation/stats.py`: percentile bootstrap CI và paired bootstrap tâm hóa dưới H0, seed xác định và bộ nhớ theo lô; có test cho input lỗi/cặp/đơn vị. Không tự gắn CI cho số tổng khi thiếu điểm từng qid.
- Dọn lint: format các file còn lỗi, bỏ biến/import thừa, đặt `strict=False` tường minh cho zip cũ để giữ hành vi; E402 chỉ miễn tại CLI bootstrap sys.path. Giữ nguyên chuỗi prompt/giao diện, dùng miễn E501 cụ thể khi cần bảo toàn chuỗi. Không đổi cấu hình/threshold thí nghiệm.
- T4-ALL-01 phần TV2: điền Related Work retrieval, BM25/dense/fusion/chunking, thiết lập/metric, bảng retrieval sinh tự động, ablation/phân tích lỗi và toàn bộ Limitations vào `reports/final/sections/`. Giữ TODO phần TV1/TV3, chưa gọi đây là PDF cuối đã nộp. Đoạn tài liệu tham khảo là bản soạn có AI hỗ trợ từ nguồn gốc, không đánh dấu thay thành viên là đã đọc bài.

## Kiểm chứng

- `pytest -q`: **265 passed**.
- `ruff check src scripts app tests`: đạt toàn bộ, CI và Makefile dùng cùng phạm vi.
- `git diff --check`: đạt.
- Hai CLI report chạy trên bản sao chỉ chứa source/results, không có raw/processed/model/outputs: **34 sản phẩm trùng từng byte** (CSV, LaTeX, PNG/PDF và manifest). Biên bản: `results/reporting/week4_validation.json`.
- Đã xem đủ 5 hình sinh lại, kiểm tra tiêu đề/mẫu số/trục và khả năng đọc. QA theo loại câu hỏi có riêng all-test và HasAns; không đánh đồng hai mẫu số.
- Bảng hiện có 17 dòng QA, 27 retrieval, 10 RAG, 1 LoRA; bảng Điều giữ từng source/snapshot. Bảng thiếu được ghi trong manifest, không điền số 0 thay cho thí nghiệm chưa chạy.
- Gói notebook/bundle quyche85 đã kiểm tra AST mọi code cell, CRC/checksum payload, đường dẫn giải nén, 85 qrels/72 HasAns và không có raw ViQuAD. Sau đó đã nhập và kiểm chứng kết quả inference GPU đủ ba hệ thống; không cần chạy lại notebook.

## Việc cần chạy thực và phần của nhóm

Đã nhập TV2_quyche85_results.zip, xác thực đúng bundle nguồn và protocol, mọi metric passage/Điều khớp khi tính lại từ ba run 85 câu. Dense/hybrid chạy CUDA; index đủ 145 vector 1024 chiều chuẩn hóa. Không còn phần GPU retrieval TV2 phải chạy. Biên bản: results/retrieval/quyche85_import_validation.json. Các đầu việc chính tuần 3 và phần kỹ thuật tuần 4 của TV2 đã hoàn tất. E2.11 là tùy chọn chưa chạy.

T4-ALL-02/03/04 (review chung, tập thuyết trình, mock vấn đáp) vẫn cần cả nhóm thực hiện. TV1 ghép báo cáo cuối/PDF và TV3 ghép slide/demo; TV2 đã đưa nội dung kỹ thuật, không tự ký hoàn tất phần của người khác. Chưa tag bản cuối.

## Chuẩn bị trình bày TV2 (3–4 phút)

1. Khoảng 60 giây: BM25/inverted index, dense pretrained + FAISS, vì sao chuẩn hóa điểm trước weighted fusion; chỉ rõ phần tự cài/thư viện trong Method.
2. Khoảng 75 giây: dùng `reports/shared/tables/retrieval.tex` và `figures/recall_at_k.pdf`; giải thích hybrid test R@10 94,55%, MRR@10 81,61% và vì sao không lấy số ablation val làm test.
3. Khoảng 60 giây: 50 lỗi và giới hạn qrels NoAns; phân biệt snapshot quy chế 60/85 câu, bài toán tìm đúng Điều với trả lời đúng/từ chối.
4. Khoảng 30 giây: mở README, hai CLI report và manifest hash để chứng minh tái lập CPU không cần chạy lại model.

Câu hỏi tự ôn: Tại sao dense riêng chưa hơn BM25 nhưng hybrid tốt hơn? RRF khác weighted ở đâu? Vì sao Recall theo Điều loại NoAns? Vì sao bootstrap theo câu không phản ánh seed huấn luyện? Khớp đáp án ngắn có chứng minh entailment không? Không ghi là đã mock vấn đáp khi chỉ có dàn ý.

## Hướng dẫn tự commit/push

Đọc `git diff`/`git status` trước. Không `git add .`; giữ notebook Lab08, raw/processed/outputs và ZIP ngoài commit. File nhãn đang diff vì main chưa nhận `18c35d6`; báo TV1 merge nhánh sửa nhãn riêng, không cần gộp CSV vào commit tuần 4.

Các nhóm thay đổi nên tách thành commit nhỏ:

1. `chore: clean Python lint without changing prompts`: các thay đổi format/import/biến thừa trong app, scripts/rag, generation, rag, evaluation/hallucination/rag_metrics và test hiện có.
2. `feat(reporting): regenerate result tables and figures`: src/viqa/reporting, evaluation/stats.py, scripts/report, tests/test_reporting.py, tests/test_stats.py, Makefile và CI.
3. `exp(retrieval): refresh regulation chunking on 85 questions`: E6.1 complete/E6.3 v3, snapshot E6.3 v2, QC-BM25 JSON, notebook quyche85 và sửa UTF-8 subprocess ở quyche_experiments.py. Kèm QC-BGE/QC-HYBRID JSON, snapshot raw v2 và biên bản import; dense/hybrid v3 đã chạy thật.
4. `docs(tv2): add final report content and reproducibility guide`: README/CLAUDE, docs tuần 3/4/tái lập, results/README, reports/final phần TV2; thêm các bảng/hình/manifest sinh lại trong results và reports/shared, biên bản kiểm chứng.

Sau khi tự commit các nhóm trên, push đúng nhánh:

```powershell
cd C:\Users\Acer\Downloads\viqa-rag
git push -u origin tv2/week4-reproducibility
```

Đây chỉ là hướng dẫn; assistant không thực thi stage/commit/push.
