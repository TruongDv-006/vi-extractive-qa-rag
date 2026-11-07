# reports/: báo cáo LaTeX theo template ACL

Hướng dẫn đầy đủ: [docs/06-bao-cao-acl-va-thuyet-trinh.md](../docs/06-bao-cao-acl-va-thuyet-trinh.md)

| Thư mục | Nội dung | Giới hạn nội dung | Hạn | Biên tập |
|---|---|---|---|---|
| `proposal/` | `main.tex` và PDF đã nộp | ≤ 2 trang | Cuối T1 | TV3 |
| `milestone/` | `main.tex` và PDF đã nộp | ≤ 4 trang | Cuối T3 | TV2 |
| `final/` | `main.tex`, `sections/*.tex` và PDF | ≤ 8 trang (không tính References, Limitations, Đóng góp thành viên, Phụ lục) | Xong cuối T4, nộp T6 | TV1 |
| `shared/` | `acl.sty`, `acl_natbib.bst`, `references.bib`, `figures/`, `tables/` dùng chung | | Thiết lập ở T1 | TV3 |

- Dùng template chính thức (kho `acl-org/acl-style-files` hoặc bản ACL trên Overleaf), ở **chế độ không ẩn danh** `\usepackage[final]{acl}`. Ghi đủ họ tên và MSSV của 3 thành viên. Khổ A4, hai cột, không chỉnh font, lề hay cỡ chữ.
- Báo cáo viết tiếng Việt nên biên dịch bằng **XeLaTeX** (hoặc LuaLaTeX). Trên Overleaf chọn Menu → Compiler → XeLaTeX.
- Soạn trên Overleaf. Cuối mỗi tuần và tại mỗi mốc nộp, tải source về rồi commit vào đúng thư mục (commit message dạng `docs(report): ...`).
- Tên file nộp bản cuối theo quy định: `NhomXX_DeTai10.pdf`. Gợi ý cho proposal và milestone: `NhomXX_DeTai10_Proposal.pdf`, `NhomXX_DeTai10_Milestone.pdf`.
