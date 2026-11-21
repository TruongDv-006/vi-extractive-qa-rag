# Kết quả Smoke Test LLM trên GPU T4 (Task T1-TV3-01)

- **Người thực hiện:** Hoan (TV3 - 24022334)
- **Môi trường:** Kaggle Notebook (GPU NVIDIA T4 16GB VRAM)
- **Ngày thực hiện:** 14/11/2026
- **Mục tiêu:** Đo đạc VRAM, tốc độ sinh (token/s) và đánh giá chất lượng tiếng Việt trên 20 prompt để chọn LLM chính và LLM dự phòng cho pipeline RAG.

---

## 1. Bảng so sánh tổng hợp

| Mô hình | Kiểu nạp | Peak VRAM (GB) | Tốc độ (token/s) | Tiếng Việt tự nhiên (1-5) | Bám sát ngữ cảnh (1-5) | Từ chối đúng (x/5) | Đúng format [i] (x/10) |
|---|---|---|---|---|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | 4-bit NF4 | **2.65 GB** | **9.99 t/s** | 5/5 | 5/5 | **5/5 (100%)** | **10/10 (100%)** |
| `Qwen/Qwen2.5-3B-Instruct` | fp16 | **3.48 GB** | **14.32 t/s** | 5/5 | 5/5 | **5/5 (100%)** | **10/10 (100%)** |
| `SeaLLMs/SeaLLMs-v3-7B-Chat` | 4-bit NF4 | 2.65 GB | 9.79 t/s | 4/5 | 4/5 | 5/5 (100%) | 6/10 (60%) |
| `Qwen/Qwen2.5-1.5B-Instruct` | fp16 | 1.86 GB | 18.12 t/s | 4/5 | 4/5 | 5/5 (100%) | 7/10 (70%) |

---

## 2. Nhận xét chi tiết từng mô hình

### 2.1 Qwen/Qwen2.5-7B-Instruct (4-bit NF4)
- **Ưu điểm:** 
  - Khả năng hiểu và sinh tiếng Việt xuất sắc, tự nhiên, câu trả lời gãy gọn.
  - Tuân thủ instruction và cấu trúc RAG tuyệt đối: **10/10 câu trích dẫn đúng số thứ tự `[i]`** theo ngữ cảnh được cấp.
  - Khả năng nhận diện giới hạn thông tin hoàn hảo: **5/5 câu ngữ cảnh không chứa đáp án đều trả về đúng câu từ chối chuẩn**: *"Không tìm thấy thông tin trong tài liệu."* mà không hề bịa đặt (hallucination).
  - Lượng tử hóa 4-bit NF4 chỉ chiếm **2.65 GB VRAM**, cực kỳ an toàn trên GPU T4 (16GB) và chạy mượt trên cả GPU máy local (RTX 4050 6GB).
- **Nhược điểm:** Tốc độ sinh (~10.0 token/s) chậm hơn bản 3B, nhưng hoàn toàn đủ nhanh cho các tác vụ hỏi đáp và demo thực tế.

### 2.2 Qwen/Qwen2.5-3B-Instruct (fp16)
- **Ưu điểm:**
  - Tốc độ sinh nhanh đạt **14.32 token/s** (nhanh hơn bản 7B ~43%).
  - Chạy trực tiếp ở chuẩn nửa chính xác `fp16` mà chỉ tốn **3.48 GB VRAM**, không cần dùng thư viện lượng tử hóa.
  - Tuân thủ định dạng rất tốt: đạt **10/10 câu trích nguồn `[i]`** và **5/5 câu từ chối đúng**.
- **Nhược điểm:** Diễn đạt ở một vài câu suy luận phức tạp có phần ngắn gọn hơn bản 7B, nhưng vẫn đảm bảo độ chính xác ngữ nghĩa cao.

### 2.3 SeaLLMs/SeaLLMs-v3-7B-Chat (4-bit NF4)
- **Ưu điểm:** Hiểu tiếng Việt tốt, từ chối đúng 5/5 câu khi không có thông tin.
- **Nhược điểm:** Khả năng tuân thủ định dạng trích nguồn kèm theo câu trả lời chỉ đạt **6/10** (nhiều câu trả lời đúng nhưng quên gắn nhãn `[1]` hoặc `[2]` ở cuối câu).

### 2.4 Qwen/Qwen2.5-1.5B-Instruct (fp16)
- **Ưu điểm:** Cực kỳ nhẹ (**1.86 GB VRAM**), tốc độ cao nhất nhóm (**18.12 token/s**), nhận biết từ chối 5/5.
- **Nhược điểm:** Trích nguồn đạt 7/10.
- **Vai trò:** Hoàn toàn thích hợp để làm mô hình nền huấn luyện **QLoRA (E5.1)** ở Tuần 3, giúp mô hình nhỏ học cách trích dẫn và tối ưu hóa chuyên biệt cho dữ liệu ViQuAD.

---

## 3. Quyết định lựa chọn LLM

- **LLM chính:** `Qwen/Qwen2.5-7B-Instruct` (lượng tử 4-bit NF4)
  - *Lý do:* Đạt điểm tuyệt đối ở cả 2 tiêu chí quan trọng nhất của hệ thống RAG: trích dẫn nguồn chuẩn xác 100% (10/10) và khả năng nhận biết giới hạn thông tin để từ chối chuẩn 100% (5/5). Mức tiêu thụ VRAM chỉ 2.65 GB cho phép chạy an toàn ở mọi môi trường.
- **LLM dự phòng:** `Qwen/Qwen2.5-3B-Instruct` (fp16)
  - *Lý do:* Tốc độ sinh vượt trội (14.32 token/s) trong khi vẫn duy trì được độ tuân thủ format 10/10 và từ chối 5/5. Dùng làm phương án dự phòng khi cần tốc độ cao, fallback khi gặp lỗi nạp lượng tử hóa, hoặc chạy demo chế độ nhẹ.
