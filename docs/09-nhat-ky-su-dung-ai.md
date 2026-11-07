# 09. Nhật ký sử dụng công cụ AI

> Quy định của môn: *"Công cụ AI: được dùng, nhưng phải khai báo trong báo cáo đã dùng vào việc gì. Phần vấn đáp có thể hỏi cả những đoạn code do AI viết."*
> File này là nguồn để viết tiểu mục **"Khai báo sử dụng công cụ AI"** trong báo cáo cuối (thuộc mục Đóng góp thành viên, xem [06 §5](06-bao-cao-acl-va-thuyet-trinh.md#5-báo-cáo-cuối-8-trang)).

## Quy tắc ghi

1. Ghi **mỗi lần dùng AI cho việc đáng kể**: sinh hoặc sửa code, thiết kế thuật toán, viết hoặc sửa văn bản báo cáo, tạo dữ liệu, debug khó. Hỏi đáp kiến thức chung thì không bắt buộc ghi.
2. Ghi rõ **phạm vi** (file, hàm, mục báo cáo) và **mức độ nhóm chỉnh sửa** (giữ nguyên / sửa một phần / chỉ tham khảo ý tưởng).
3. Người merge code do AI hỗ trợ phải **hiểu và giải thích được** đoạn code đó (xem [07](07-on-tap-van-dap.md)).
4. Không đưa dữ liệu có giấy phép hạn chế (UIT-ViQuAD) hay thông tin cá nhân vào công cụ AI ngoài phạm vi cần thiết.
5. Không ghi model ID hay token vào file này. Chỉ cần tên công cụ.

## Nhật ký

| # | Ngày | Người | Công cụ | Mục đích | Phạm vi (file / mục) | Mức độ nhóm chỉnh sửa | Ghi chú |
|---|---|---|---|---|---|---|---|
| 1 | 05/11/2026 | _(người yêu cầu)_ | Claude Code (Anthropic) | Lập kế hoạch 4 tuần và phân công từ file đề bài; thiết kế cấu trúc repo; viết `CLAUDE.md` và toàn bộ `docs/`; tạo khung thư mục (README, `.gitkeep`), cập nhật `.gitignore` và `README.md`. Chưa viết code | `CLAUDE.md`, `README.md`, `.gitignore`, `docs/**`, README trong các thư mục | _(nhóm điền sau khi review: giữ nguyên / sửa một phần)_ | Cả nhóm cần đọc và duyệt lại kế hoạch ở buổi kickoff (T1-ALL-01) |
| 2 | | | | | | | |

## Tổng hợp cho báo cáo (điền ở T4)

| Hạng mục | Công cụ | Đã dùng vào việc gì | Ai kiểm tra |
|---|---|---|---|
| Lập kế hoạch và tài liệu | | | |
| Code | | | |
| Viết báo cáo | | | |
| Khác | | | |
