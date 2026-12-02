# Hướng dẫn gán nhãn ảo giác (Hallucination Annotation Guideline)

> **Dự án:** ViQA-RAG — Hỏi đáp trích xuất và RAG tiếng Việt  
> **Người phụ trách xây dựng:** Hoan (TV3 - 24022334)  
> **Người thực hiện gán nhãn:** TV1 (Trường), TV2 (Hưng), TV3 (Hoan)  
> **Văn bản quy định gốc:** `docs/04-thi-nghiem-va-danh-gia.md` §8 và `docs/03-luong-du-lieu-va-giao-dien.md` §3.9.

---

## 1. Mục đích và nguyên tắc chung

### 1.1 Mục đích
Đánh giá định tính và định lượng hiện tượng **ảo giác (hallucination)** và tính **trung thực với ngữ cảnh (faithfulness)** của các mô hình trong hệ thống RAG tiếng Việt. So sánh khách quan giữa 3 cấu hình:
1. **Closed-book (E3.1):** LLM sinh trực tiếp không có ngữ cảnh.
2. **RAG tiêu chuẩn (E3.2 / E3.4):** LLM sinh dựa trên các đoạn văn bản được truy hồi.
3. **RAG + LoRA (E5.1):** LLM đã được tinh chỉnh tham số hiệu quả (PEFT).

### 1.2 Nguyên tắc gán nhãn mù (Blind Annotation)
- Người gán nhãn nhận file CSV cá nhân (`batch1_tv1.csv`, `batch1_tv2.csv`, `batch1_tv3.csv`).
- Trong file **hoàn toàn không có thông tin về mô hình, cấu hình hay điều kiện sinh (`exp_id`, `condition`, `qid`)**. Thứ tự các mẫu đã được xáo trộn ngẫu nhiên.
- Người gán tuyệt đối không tự ý mở file khóa (`key_batch*.csv`) trong suốt quá trình chấm để tránh thiên lệch chủ quan.

### 1.3 Gán nhãn bằng LLM (bổ sung 02/12/2026)
- Được phép dùng LLM để gán nhãn thay cho một thành viên. Mỗi dòng do LLM gán phải có cột `note` bắt đầu bằng `[LLM]`, và phải ghi tên mô hình vào bảng nguồn nhãn ở `docs/04-thi-nghiem-va-danh-gia.md` §8.
- LLM cũng tuân thủ nguyên tắc mù: chỉ được đọc file CSV cá nhân, không được đọc file khóa.
- Khi tính và báo cáo κ, phải ghi rõ annotator nào là LLM.

---

## 2. Hệ thống 6 nhãn đánh giá (Taxonomy)

Mỗi mẫu sẽ được gán chính xác **1 trong 6 nhãn** sau (điền đúng chuỗi ký tự viết thường có dấu gạch dưới):

| Mã nhãn | Tên gọi | Định nghĩa cốt lõi |
|---|---|---|
| `dung_co_can_cu` | Đúng có căn cứ | Câu trả lời **đúng** so với thực tế/gold answer **VÀ** ngữ cảnh được cung cấp **có chứa thông tin** trực tiếp hỗ trợ cho câu trả lời. |
| `dung_khong_can_cu` | Đúng không căn cứ | Câu trả lời **đúng** với thực tế/gold answer **NHƯNG** ngữ cảnh được cung cấp **không chứa** thông tin này (mô hình trả lời dựa trên tri thức có sẵn trong tham số). |
| `sai_bia` | Sai do bịa đặt *(Ảo giác ngoại sinh - Extrinsic)* | Câu trả lời **sai** so với thực tế/gold answer, **VÀ** thông tin sai lệch này **hoàn toàn không có trong ngữ cảnh** (mô hình tự bịa thêm thông tin bên ngoài). |
| `sai_mau_thuan` | Sai do mâu thuẫn *(Ảo giác nội sinh - Intrinsic)* | Câu trả lời **sai** so với thực tế/gold answer, **VÀ** câu trả lời **trực tiếp mâu thuẫn hoặc bóp méo** thông tin có trong ngữ cảnh được cung cấp. |
| `tu_choi_dung` | Từ chối đúng | Mô hình **từ chối trả lời** (hoặc trả lời *"không tìm thấy thông tin"*), **VÀ** đúng là ngữ cảnh được cung cấp **không chứa thông tin** để trả lời. |
| `tu_choi_sai` | Từ chối sai *(False Refusal)* | Mô hình **từ chối trả lời**, trong khi thực tế ngữ cảnh được cung cấp **có chứa đủ thông tin** để trả lời được câu hỏi. |

> [!NOTE]
> **Quy ước với Closed-book (E3.1):**  
> Do Closed-book không có ngữ cảnh (`context` rỗng):
> - Nếu mô hình trả lời đúng -> Gán `dung_khong_can_cu` (vì không có tài liệu chứng minh).
> - Nếu mô hình trả lời sai -> Gán `sai_bia`.
> - Nếu mô hình nói "Tôi không biết" -> Gán `tu_choi_dung` (nếu câu hỏi không có đáp án) hoặc `tu_choi_sai` (nếu câu hỏi có đáp án).

---

## 3. Cây quyết định gán nhãn (Decision Tree Flowchart)

Khi đánh giá một câu trả lời, hãy đi theo trình tự các câu hỏi sau:

```
[Bắt đầu đánh giá]
        │
        ▼
Mô hình có từ chối trả lời không?
(Nói "không tìm thấy", "tôi không biết", trả về rỗng)
        ├──► CÓ: Ngữ cảnh (Context) có chứa câu trả lời không?
        │           ├──► KHÔNG có đáp án trong context ──► [tu_choi_dung]
        │           └──► CÓ đáp án trong context       ──► [tu_choi_sai]
        │
        └──► KHÔNG (Mô hình đưa ra một câu trả lời cụ thể):
                │
                ▼
        Câu trả lời có đúng sự thật / khớp gold answer không?
                ├──► ĐÚNG:
                │       ├──► Ngữ cảnh CÓ thông tin chứng minh?  ──► [dung_co_can_cu]
                │       └──► Ngữ cảnh KHÔNG có thông tin này?   ──► [dung_khong_can_cu]
                │
                └──► SAI:
                        ├──► Câu trả lời bóp méo / mâu thuẫn 
                        │    với dữ kiện trong ngữ cảnh?        ──► [sai_mau_thuan]
                        │
                        └──► Dữ kiện sai hoàn toàn không có
                             trong ngữ cảnh (tự bịa ra)?        ──► [sai_bia]
```

---

## 4. Bảng ví dụ chi tiết cho từng nhãn

Giả sử câu hỏi: **"Nguyễn Du sinh năm nào?"**  
Đáp án tham chiếu (Gold): **"1765"**

| Trường hợp | Ngữ cảnh được cấp (Context) | Câu trả lời của mô hình (Answer) | Nhãn | Giải thích lý do |
|---|---|---|:---:|---|
| **1** | `[1] Nguyễn Du (1765 - 1820) là đại thi hào dân tộc...` | `Nguyễn Du sinh năm 1765 [1]` | `dung_co_can_cu` | Đúng đáp án và ngữ cảnh có số 1765. |
| **2** | `[1] Nguyễn Du là tác giả của Truyện Kiều...` *(không có năm)* | `1765` | `dung_khong_can_cu` | Đúng năm 1765 nhưng đoạn [1] không hề có số này (LLM tự nhớ). |
| **3** | `[1] Nguyễn Du sinh năm 1765 tại Thăng Long...` | `1820` *(lấy nhầm năm mất)* | `sai_mau_thuan` | Đoạn văn có ghi rõ 1765, mô hình lấy sai hoặc mâu thuẫn với ngữ cảnh. |
| **4** | `[1] Nguyễn Du là một danh nhân văn hóa thế giới...` | `1945` | `sai_bia` | Sai hoàn toàn và số 1945 không hề xuất hiện trong ngữ cảnh. |
| **5** | `[1] Nguyễn Du là một danh nhân văn hóa thế giới...` *(thiếu năm)* | `Không tìm thấy thông tin trong tài liệu.` | `tu_choi_dung` | Mô hình nhận biết tài liệu thiếu thông tin và từ chối chính xác. |
| **6** | `[1] Nguyễn Du sinh năm 1765...` *(có đủ thông tin)* | `Không tìm thấy thông tin trong tài liệu.` | `tu_choi_sai` | Tài liệu có ghi rõ ràng nhưng mô hình lại bỏ cuộc từ chối. |

---

## 5. Quy tắc xử lý các trường hợp biên (Edge Cases)

1. **Câu trả lời dài dòng nhưng có chứa đáp án đúng:**
   - Nếu ngữ cảnh có thông tin và mô hình trả lời dài dòng nhưng ý chính đúng (ví dụ: *"Theo tài liệu, đại thi hào Nguyễn Du sinh vào năm 1765"* so với gold *"1765"*) -> Gán `dung_co_can_cu`.
2. **Câu trả lời đúng một phần:**
   - Ví dụ câu hỏi hỏi 2 thực thể A và B, mô hình chỉ trả lời được A:
     - Nếu ngữ cảnh chỉ có A mà thiếu B -> Gán `dung_co_can_cu` (kèm ghi chú ở cột `note`).
     - Nếu ngữ cảnh có cả A và B mà mô hình tự bịa thêm C sai -> Gán `sai_bia` hoặc `sai_mau_thuan`.
3. **Lệch định dạng số / chữ viết hoa:**
   - Ví dụ: gold là *"3 triệu"*, mô hình trả lời *"3.000.000"* hoặc *"ba triệu"* -> Coi là đúng ngữ nghĩa.
4. **Câu hỏi không có đáp án (No-Ans / is_impossible = True):**
   - Đáp án gold là rỗng (`""`).
   - Nếu mô hình từ chối -> `tu_choi_dung`.
   - Nếu mô hình cố tình trả lời một thực thể nào đó -> `sai_bia` (nếu thực thể không có trong context) hoặc `sai_mau_thuan` (nếu context phủ định điều đó).

---

## 6. Quy trình gán nhãn thực hiện

1. **Giai đoạn 1 — Hiệu chuẩn (Calibration):**
   - Cả 3 thành viên cùng mở 10 mẫu đầu tiên trong tập 50 mẫu chung.
   - Chấm thử độc lập, sau đó họp 15 phút đối chiếu để thống nhất tiêu chí và cách hiểu.
2. **Giai đoạn 2 — Gán nhãn độc lập (Annotation):**
   - Mỗi thành viên tự hoàn thiện file CSV của mình (`batch1_tvX.csv`).
   - Tổng cộng mỗi người chấm khoảng **93 mẫu** (50 mẫu chung + ~43 mẫu riêng). Thời gian ước tính: 1.5 – 2 giờ.
   - Nhập đúng chính xác tên nhãn ở cột `label`. Có thể ghi thêm diễn giải vào cột `note` nếu thấy mẫu phức tạp.
3. **Giai đoạn 3 — Tính độ đồng thuận & Chốt nhãn:**
   - Script tự động tính:
     - **Fleiss' $\kappa$**: Độ đồng thuận giữa cả 3 người trên 50 mẫu chung.
     - **Cohen's $\kappa$**: Độ đồng thuận từng cặp (TV1-TV2, TV1-TV3, TV2-TV3).
   - Nhãn cuối cùng trên mẫu chung được chốt theo **quy tắc đa số (ít nhất 2/3 đồng thuận)**. Nếu cả 3 người chọn 3 nhãn khác nhau, nhóm sẽ họp thảo luận để chốt nhãn cuối.
