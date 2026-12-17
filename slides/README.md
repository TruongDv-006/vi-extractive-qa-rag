# slides/: slide thuyết trình (10–12 phút) và video demo

Người phụ trách: **TV3** (mỗi thành viên tự làm slide cho phần mình). Hướng dẫn: [docs/06-bao-cao-acl-va-thuyet-trinh.md](../docs/06-bao-cao-acl-va-thuyet-trinh.md) (mục Slide).

- Bản nguồn: **Beamer** [`slides/main.tex`](main.tex) (theme metropolis, font TeX Gyre Heros). Ghi chú cho người nói nằm trong comment `% NÓI:` của từng frame. Hình lấy trực tiếp từ `../reports/shared/figures/` (không copy). Mọi số liệu lấy từ `results/` (đối chiếu lại ngày 04/12/2026). Thí nghiệm chưa chạy (E3.3, E3.6, E3.7, E5.2, E2.11) được ghi là "chưa chạy", không có số. Số do LLM (Claude) gán nhãn (E4.1 phần TV1, E4.1b, chấm tay E6.2-v3) luôn có chú thích nhỏ trên slide.
- Biên dịch: trong thư mục `slides/` chạy `latexmk -xelatex main.tex` (có sẵn [`latexmkrc`](latexmkrc)). Lệnh này ra `main.pdf` **14 trang**, tỉ lệ 16:9.
- Bản xuất PDF để nộp: đổi tên `main.pdf` thành `Nhom17_DeTai10_slides.pdf` (T4).
- Kịch bản demo (5 câu hỏi, chế độ CPU dự phòng, kịch bản video): [`demo_script.md`](demo_script.md).
- Video demo dự phòng (2–3 phút), link: _(điền)_

Dàn ý (14 slide, nói khoảng 10–11 phút, cộng khoảng 2 phút demo):

| # | Nội dung | Người trình bày |
|---|---|---|
| 1 | Tên đề tài, nhóm, thành viên | TV3 |
| 2 | Bài toán: đầu vào và đầu ra của 2 hệ thống, động lực | TV3 |
| 3 | Dữ liệu: UIT-ViQuAD 2.0, kho quy chế, cách chia split | TV1 |
| 4 | Extractive QA: kiến trúc span head, cửa sổ trượt, câu hỏi không có đáp án | TV1 |
| 5 | Kết quả QA (bảng, F1 theo loại câu hỏi) và phân tích lỗi | TV1 |
| 6 | Retrieval: BM25 tự cài, dense, hybrid (RRF, weighted) | TV2 |
| 7 | Kết quả retrieval: ViQuAD test, quy chế, đường cong Recall@k, ablation | TV2 |
| 8 | Pipeline RAG và prompt | TV3 |
| 9 | Kết quả RAG trên test1000: BM25, hybrid, oracle, reader | TV3 |
| 10 | RAG trên quy chế đào tạo (E6.2-v3) | TV3 |
| 11 | Đánh giá ảo giác: gán nhãn tay (E4.1) và chấm tự động (E4.2) | TV3 |
| 12 | QLoRA Qwen2.5-1.5B (E5.1) và khả năng từ chối (E4.3) | TV1 |
| 13 | Demo trực tiếp (có video dự phòng) | TV3 |
| 14 | Kết luận, hạn chế, hướng phát triển | TV2 |
