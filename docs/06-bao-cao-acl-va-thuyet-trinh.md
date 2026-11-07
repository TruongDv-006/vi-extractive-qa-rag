# 06. Báo cáo ACL, slide và demo

> Người giữ file: **TV3**. **TV1 viết và biên tập toàn bộ** các báo cáo (proposal, milestone, bản cuối). Cột "Cung cấp nội dung" ở các bảng dưới là người đưa nội dung kỹ thuật và số liệu cho TV1, rồi đọc lại phần đó.

## 1. Template và định dạng (theo đề)

- Dùng **template LaTeX chính thức của ACL** (kho `acl-org/acl-style-files` trên GitHub, hoặc bản ACL trên Overleaf).
- Dùng **chế độ không ẩn danh**: `\usepackage[final]{acl}`. Ghi đầy đủ **họ tên và MSSV** của 3 thành viên.
- Khổ **A4, hai cột**. **Giữ nguyên** font, cỡ chữ và lề của template; không chỉnh để nhồi thêm nội dung.
- Ngôn ngữ là **tiếng Việt**. Thêm gói hỗ trợ tiếng Việt và biên dịch bằng **XeLaTeX** hoặc LuaLaTeX.
- Trích dẫn theo kiểu tác giả–năm của ACL (`\citet{...}` khi tên tác giả là một phần của câu, `\citep{...}` khi đặt trong ngoặc). Tài liệu tham khảo quản lý bằng **BibTeX** (`reports/shared/references.bib`).
- Phần vượt giới hạn trang **không được chấm**.

### Thiết lập tiếng Việt với XeLaTeX (T1-TV3-02)

1. Trên Overleaf: Menu → Compiler → **XeLaTeX**.
2. Trong preamble, sau dòng `\usepackage[final]{acl}`: nạp `fontspec` và đặt font chính là một bản Times có đủ glyph tiếng Việt (vd. *TeX Gyre Termes*, có sẵn trong TeX Live/Overleaf) để giữ đúng font của template. Có thể thêm `babel` với tùy chọn `vietnamese` để có tên mục "Hình", "Bảng" bằng tiếng Việt và ngắt dòng đúng.
3. Kiểm tra bản PDF hiển thị đúng mọi dấu (ví dụ chuỗi "Hỏi đáp tiếng Việt: ỹ ỷ ữ ử ợ"). Không có ô vuông hay ký tự lạ thì đạt.
4. Nếu acl.sty xung đột với fontspec (cảnh báo về font) thì tham khảo ví dụ cho XeLaTeX/LuaLaTeX trong kho acl-style-files (nếu có) hoặc hỏi giảng viên. **Không sửa acl.sty.**

## 2. Đồng bộ Overleaf và repo

- Soạn thảo chính trên **Overleaf** (cả nhóm cùng sửa). Gói Overleaf miễn phí không đồng bộ GitHub tự động, nên **cuối mỗi tuần và tại mỗi mốc nộp**, biên tập viên tải source (Menu → Download → Source) rồi commit vào `reports/<mốc>/`, gồm `.tex`, `.bib`, hình và PDF đã nộp. Không commit file phụ khi biên dịch.
- Phương án khác: soạn local bằng VS Code + LaTeX Workshop (XeLaTeX) rồi push. Mỗi mốc chỉ chọn **một** nơi làm nguồn chính.
- Bảng và hình: sinh bằng `scripts/report/make_tables.py` và `make_figures.py` vào `results/tables/` và `results/figures/`, rồi chép sang `reports/shared/{tables,figures}/` (hoặc upload lên Overleaf). **Không gõ tay số liệu** vào bảng.
- Cấu trúc bản cuối: `reports/final/main.tex` chỉ chứa preamble và các lệnh `\input{sections/...}`. Mỗi mục là một file trong `sections/` để tránh xung đột khi nhiều người cùng sửa.

## 3. Proposal (≤ 2 trang), hạn cuối T1, TV1 viết

Nội dung bắt buộc theo đề: **bài toán, đầu vào/đầu ra, dữ liệu, baseline dự kiến, cách đánh giá, phân công**.

| Mục | Cung cấp nội dung | Độ dài | Nội dung |
|---|---|---|---|
| Tiêu đề, tác giả (tên + MSSV) | TV3 | — | Tên đề tài, Nhóm XX |
| 1. Giới thiệu và phát biểu bài toán | TV3 | 0,3 trang | Động lực; đầu vào/đầu ra của 2 hệ thống; câu hỏi không có đáp án; trích nguồn |
| 2. Dữ liệu | TV1 | 0,3 trang | UIT-ViQuAD 2.0 (thống kê từ data card), cách chia split; kho quy chế đào tạo |
| 3. Phương pháp và baseline dự kiến | TV1, TV2, TV3 | 0,6 trang | QA: XLM-R, PhoBERT. Retrieval: BM25 (tự cài), dense, hybrid. RAG: LLM mở, closed-book, oracle. Mở rộng: ảo giác, LoRA, demo |
| 4. Đánh giá | TV2 | 0,3 trang | EM/F1 (HasAns/NoAns), Recall@k/MRR/nDCG, metric RAG, giao thức ảo giác |
| 5. Kế hoạch và phân công | TV3 | 0,3 trang | Bảng tuần (rút gọn từ docs/01), vai trò TV1/TV2/TV3, link repo và W&B |
| (Kết quả sơ bộ nếu có) | Cả nhóm | Vài dòng | E1.0, E2.1, E3.1 smoke |
| Tài liệu tham khảo | TV2 | Không tính trang | BibTeX |

## 4. Milestone report (≤ 4 trang), hạn cuối T3, TV1 viết

Nội dung bắt buộc theo đề: **kết quả baseline, tiến độ, khó khăn, kế hoạch còn lại**.

| Mục | Cung cấp nội dung | Độ dài | Nội dung |
|---|---|---|---|
| 1. Tóm tắt bài toán và thay đổi so với proposal | TV2 | 0,3 trang | |
| 2. Dữ liệu và thiết lập thí nghiệm | TV1 | 0,5 trang | Split, phần cứng, siêu tham số chính |
| 3. Kết quả hiện tại | TV1, TV2, TV3 | 1,7 trang | Bảng QA (E1.1, E1.2...), retrieval (E2.1–E2.8), RAG (E3.1–E3.5, E3.8), nhận xét ban đầu |
| 4. Tiến độ so với kế hoạch | TV2 | 0,4 trang | Việc đã xong, việc chưa xong và lý do |
| 5. Khó khăn và cách xử lý | Cả nhóm | 0,5 trang | Căn chỉnh span PhoBERT, quota GPU, LLM trả lời dài dòng... |
| 6. Kế hoạch còn lại (T4–T6) | TV2 | 0,4 trang | LoRA, ảo giác, phân tích, báo cáo cuối |

## 5. Báo cáo cuối (8 trang)

Cấu trúc theo đúng thứ tự đề yêu cầu:

| # | Mục | Cung cấp nội dung | Độ dài gợi ý | Nội dung chính | Nguồn số liệu |
|---|---|---|---|---|---|
| — | **Abstract** (150–250 từ) | TV1 | — | Bài toán, phương pháp, **kết quả chính kèm con số** | results/ |
| 1 | **Introduction** | TV3 | 0,75 trang | Động lực, phát biểu bài toán (đầu vào/đầu ra rõ ràng), tóm tắt đóng góp | |
| 2 | **Related Work** | TV2 (mỗi người một đoạn) | 0,75 trang | QA tiếng Việt và MRC; sparse, dense, hybrid retrieval; RAG; ảo giác; PEFT/LoRA. **Chỉ trích bài đã đọc** | docs/08 |
| 3 | **Method** | TV1 (QA, LoRA), TV2 (retrieval), TV3 (RAG) | 2 trang | Kiến trúc kèm **hình minh họa** (Hình 1); hàm loss; cửa sổ trượt và ngưỡng null; BM25, dense, fusion; prompt; QLoRA. **Bảng "nhóm tự cài vs thư viện"** | |
| 4 | **Experiments** | Cả nhóm | 2 trang | Dữ liệu và cách chia; thiết lập (siêu tham số, phần cứng, thời gian); metric; Bảng 2–4 so với baseline | results/tables |
| 5 | **Analysis** | Cả nhóm | 1,75 trang | Ablation; phân tích lỗi (loại câu hỏi, lỗi truy hồi); ảo giác (Bảng 5, Hình 4); ví dụ đầu ra tốt và xấu | results/figures |
| 6 | **Conclusion** | TV1 | 0,25 trang | Kết quả chính, hướng phát triển | |
| — | **Limitations** (bắt buộc, không tính vào 8 trang) | TV2 | — | Giới hạn của dữ liệu (một miền Wikipedia, câu hỏi viết khi nhìn đoạn), phương pháp (LLM 4-bit nhỏ, T4), đánh giá (mẫu ảo giác nhỏ, bộ chấm tự động có thiên lệch) | |
| — | **Đóng góp của thành viên** (bắt buộc, không tính vào 8 trang) | TV1 | — | Bảng: thành viên → các phần đã làm → **tỉ lệ đóng góp ước tính (%)**. Kèm tiểu mục **Khai báo sử dụng công cụ AI** (TV1 viết) | docs/01 |
| — | **References** | TV2 | — | BibTeX, kiểu ACL | references.bib |
| — | **Appendix** (tùy chọn) | Cả nhóm | — | Prompt, siêu tham số đầy đủ, ablation chi tiết, thêm ví dụ. Phụ lục có thể không được đọc, nên **nội dung chính phải nằm trong 8 trang** | |

Bảng và hình dự kiến được liệt kê ở [04 §4](04-thi-nghiem-va-danh-gia.md#4-bảng-và-hình-dự-kiến-trong-báo-cáo).

**Mẹo viết:**
- Mỗi bảng hoặc hình phải được nhắc tới và **diễn giải** trong văn bản, không chỉ dán vào.
- Kết quả không như kỳ vọng thì nêu giả thuyết nguyên nhân và bằng chứng (ablation hoặc ví dụ).
- Ghi rõ mọi thứ "dùng sẵn" (pretrained, thư viện) kèm trích dẫn.
- Viết thống nhất thuật ngữ: giữ nguyên tiếng Anh cho tên phương pháp, ở lần đầu xuất hiện thì giải thích bằng tiếng Việt.

## 6. Đặt tên và nộp

| Sản phẩm | Tên file / nơi lưu |
|---|---|
| Báo cáo cuối | `NhomXX_DeTai10.pdf` (theo quy định), lưu ở `reports/final/` |
| Proposal / Milestone (gợi ý) | `NhomXX_DeTai10_Proposal.pdf`, `NhomXX_DeTai10_Milestone.pdf` |
| Slide | `slides/NhomXX_DeTai10_slides.pdf` |
| Mã nguồn | Link repo GitHub (giảng viên đã được mời từ T1), tag `v1.0-ban-cuoi` |
| Demo | Link Colab hoặc video dự phòng (ghi trong `slides/README.md`) |

## 7. Checklist trước khi nộp

**Áp dụng cho mọi mốc:**
- [ ] Đúng template ACL, có `\usepackage[final]{acl}`, A4, hai cột, không chỉnh font, lề hay cỡ chữ.
- [ ] Có họ tên và MSSV đủ 3 người; tiếng Việt hiển thị đúng dấu.
- [ ] **Không vượt giới hạn trang** (2 / 4 / 8 trang nội dung).
- [ ] Trích dẫn dùng `\citet`/`\citep`, mọi mục trong References đều được trích trong bài, không có `??`.
- [ ] Số liệu khớp với `results/*.json` (bản cuối do TV1 rà, task T4-TV1-02).
- [ ] Bảng và hình có caption, được nhắc tới trong văn bản, đọc được khi in đen trắng.
- [ ] Đã commit source và PDF vào `reports/<mốc>/`. Hạn nội bộ sớm hơn hạn thật 1 ngày.

**Riêng bản cuối:**
- [ ] Đủ 11 mục theo thứ tự; Abstract 150–250 từ và có con số.
- [ ] Method ghi rõ **phần tự cài và phần dùng thư viện**; có hình kiến trúc.
- [ ] Experiments có chia train/val/test, siêu tham số, phần cứng, thời gian huấn luyện.
- [ ] Analysis có ablation, phân tích lỗi, trực quan hóa, ví dụ tốt và xấu.
- [ ] Có Limitations, Đóng góp thành viên (kèm %), Khai báo AI.
- [ ] README của repo đủ hướng dẫn cài đặt, dữ liệu, huấn luyện, đánh giá; `make_tables` tái tạo được bảng chính.

## 8. Slide và thuyết trình (10–12 phút)

- **Dàn ý** (khoảng 12 slide) ở [slides/README.md](../slides/README.md). Mỗi người trình bày phần của mình khoảng 4 phút.
- **Nguyên tắc:** mỗi slide một ý chính; dùng hình và bảng từ `results/`, chữ lớn, tối đa khoảng 30 chữ mỗi slide; chỉ để con số quan trọng nhất; slide cuối nêu kết luận và hạn chế.
- **Tập** 2 lượt có bấm giờ (T4-ALL-03), quay lại để tự xem. Chuẩn bị câu trả lời cho các câu hỏi dễ gặp (xem [07](07-on-tap-van-dap.md)).

## 9. Demo

- **Kịch bản demo** (khoảng 2 phút): 5 câu hỏi chuẩn bị sẵn: 2 câu ViQuAD (một câu BM25 thắng, một câu dense hoặc hybrid thắng), 2 câu quy chế, 1 câu không có đáp án để cho thấy mô hình **từ chối**. Lần lượt chỉ vào nguồn trích dẫn.
- **Chuẩn bị trước buổi thuyết trình 30 phút:** mở Colab GPU, nạp sẵn mô hình, kiểm tra link share. Có sẵn **chế độ CPU** (BM25 + reader) phòng khi không có GPU.
- **Video dự phòng** dài 2–3 phút (T4-TV3-02), mở được khi offline.
- Chi tiết kỹ thuật ở [modules/08](modules/08-demo-chatbot.md).
