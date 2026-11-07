# Tài liệu dự án ViQA-RAG

Thư mục `docs/` là **nguồn chuẩn** cho kế hoạch, cấu trúc repo, schema dữ liệu và các quy ước của nhóm. Nếu code thay đổi khác với tài liệu thì **cập nhật tài liệu ngay trong cùng PR**.

## Thứ tự đọc

1. **Mới vào dự án:** [00](00-tong-quan-de-tai.md) → [01](01-ke-hoach-4-tuan.md) → [02](02-cau-truc-thu-muc.md) → [05](05-quy-trinh-lam-viec-nhom.md) → doc module của mình trong [modules/](modules/README.md).
2. **Trước khi viết code:** [03](03-luong-du-lieu-va-giao-dien.md) (schema và giao diện) và doc module tương ứng.
3. **Trước khi chạy thí nghiệm:** [04](04-thi-nghiem-va-danh-gia.md) (metric, ma trận thí nghiệm, W&B, chạy trên Kaggle/Colab).
4. **Trước mỗi mốc nộp:** [06](06-bao-cao-acl-va-thuyet-trinh.md). **Trước vấn đáp:** [07](07-on-tap-van-dap.md).

## Mục lục

| File | Nội dung | Người cập nhật chính | Khi nào cập nhật |
|---|---|---|---|
| [00-tong-quan-de-tai.md](00-tong-quan-de-tai.md) | Đề bài, checklist yêu cầu tối thiểu và mở rộng, tiêu chí chấm, quy định, mốc nộp, thuật ngữ | TV3 | Khi đề hoặc quy định thay đổi |
| [01-ke-hoach-4-tuan.md](01-ke-hoach-4-tuan.md) | Kế hoạch theo ngày, phân công, giờ công, DoD, đường găng, rủi ro, ngân sách GPU | TV2 giữ file; mỗi người cập nhật trạng thái task của mình | Cuối mỗi tuần |
| [02-cau-truc-thu-muc.md](02-cau-truc-thu-muc.md) | Cây thư mục đầy đủ, vai trò từng thư mục và file, quy tắc đặt tên và commit | TV2 | Khi thêm, đổi hoặc xóa file/thư mục |
| [03-luong-du-lieu-va-giao-dien.md](03-luong-du-lieu-va-giao-dien.md) | Luồng dữ liệu, schema JSONL/CSV/JSON, quy ước ID, giao diện giữa các module | TV2 và người đổi giao diện | Khi đổi schema hoặc giao diện (PR nhãn `interface-change`) |
| [04-thi-nghiem-va-danh-gia.md](04-thi-nghiem-va-danh-gia.md) | Nguyên tắc thí nghiệm, định nghĩa metric, ma trận E1–E6, W&B, giao thức đánh giá ảo giác, chạy trên Kaggle/Colab | TV1 | Khi thêm hoặc bỏ thí nghiệm |
| [05-quy-trinh-lam-viec-nhom.md](05-quy-trinh-lam-viec-nhom.md) | Git, commit, PR, review, Issues, họp, secrets, liêm chính | TV2 | Khi đổi quy trình |
| [06-bao-cao-acl-va-thuyet-trinh.md](06-bao-cao-acl-va-thuyet-trinh.md) | Template ACL, cấu trúc 3 mốc nộp, ai viết mục nào, checklist, slide, demo | TV3 | Trước mỗi mốc nộp |
| [07-on-tap-van-dap.md](07-on-tap-van-dap.md) | Rubric, ngân hàng câu hỏi chung và theo phần, lịch mock vấn đáp | Cả nhóm | Sau mỗi buổi review chéo hoặc mock |
| [08-tai-lieu-tham-khao.md](08-tai-lieu-tham-khao.md) | Danh sách bài cần đọc, người đọc, BibTeX key, tóm tắt | Cả nhóm | Khi đọc xong một bài |
| [09-nhat-ky-su-dung-ai.md](09-nhat-ky-su-dung-ai.md) | Nhật ký khai báo sử dụng công cụ AI (bắt buộc) | Người dùng AI tự ghi | Mỗi lần dùng AI cho việc đáng kể |
| [modules/](modules/README.md) | Đặc tả chi tiết từng module: file, hàm, config, lệnh, test, DoD | Chủ module | Khi code module thay đổi |

## Quy ước viết tài liệu

- Viết tiếng Việt có dấu, giữ thuật ngữ tiếng Anh khi cần (span, retriever, prompt...).
- Tên file và thư mục dùng chữ thường, không dấu, nối bằng `-` (vd. `ke-hoach-4-tuan.md`).
- Đường dẫn trong repo viết trong backtick (`src/viqa/qa/model.py`). Link giữa các tài liệu dùng đường dẫn tương đối.
- Mỗi thay đổi lớn về kế hoạch ghi vào mục "Nhật ký thay đổi kế hoạch" ở cuối [01](01-ke-hoach-4-tuan.md).
