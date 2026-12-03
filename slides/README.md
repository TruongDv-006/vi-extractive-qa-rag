# slides/: slide thuyết trình (10–12 phút) và video demo

Người phụ trách: **TV3** (mỗi thành viên tự làm slide cho phần mình). Hướng dẫn: [docs/06-bao-cao-acl-va-thuyet-trinh.md](../docs/06-bao-cao-acl-va-thuyet-trinh.md) (mục Slide).

- Bản nguồn: **Beamer** [`slides/main.tex`](main.tex) (theme metropolis, font TeX Gyre Heros). Ghi chú cho người nói nằm trong comment `% NÓI:` của từng frame. Hình lấy trực tiếp từ `../reports/shared/figures/` (không copy). Mọi số liệu lấy từ `results/` (đối chiếu ngày 03/12/2026); thí nghiệm chưa có kết quả (E3.3, E4.2, E4.3, E6.2 chấm tay) được ghi là "chưa có".
- Biên dịch: trong thư mục `slides/` chạy `latexmk -xelatex main.tex` (có sẵn [`latexmkrc`](latexmkrc)). Lệnh này ra `main.pdf` 12 trang, tỉ lệ 16:9.
- Bản xuất PDF để nộp: đổi tên `main.pdf` thành `NhomXX_DeTai10_slides.pdf` (T4).
- Kịch bản demo (5 câu hỏi, chế độ CPU dự phòng, kịch bản video): [`demo_script.md`](demo_script.md).
- Video demo dự phòng (2–3 phút), link: _(điền)_

Dàn ý gợi ý (khoảng 12 slide, mỗi người nói khoảng 4 phút):

| # | Nội dung | Người trình bày |
|---|---|---|
| 1 | Tên đề tài, nhóm, thành viên | TV3 |
| 2 | Bài toán: đầu vào và đầu ra của 2 hệ thống, động lực | TV3 |
| 3 | Dữ liệu: UIT-ViQuAD 2.0, kho quy chế, cách chia split | TV1 |
| 4 | Extractive QA: kiến trúc span head, cửa sổ trượt, câu hỏi không có đáp án | TV1 |
| 5 | Kết quả QA (bảng) và phân tích lỗi | TV1 |
| 6 | Retrieval: BM25 tự cài, dense, hybrid (RRF) | TV2 |
| 7 | Kết quả retrieval: đường cong Recall@k và ablation | TV2 |
| 8 | Pipeline RAG và prompt | TV3 |
| 9 | Kết quả RAG: closed-book, BM25, dense, hybrid, oracle, reader | TV3 |
| 10 | Ảo giác và LoRA | TV3, TV1 |
| 11 | Demo trực tiếp (có video dự phòng) | TV3 |
| 12 | Kết luận, hạn chế, hướng phát triển | TV2 |
