# 05. Quy trình làm việc nhóm

> Người giữ file: **TV2**. Điểm **Quá trình (10%)** chấm proposal và milestone đúng hạn, cùng **lịch sử commit và log huấn luyện đều đặn trong 6 tuần**. Quy trình dưới đây nhằm giữ điểm này và giúp mọi người hiểu code của nhau để vấn đáp.

## 1. Nhánh và quyền

- **Trưởng nhóm là TV1.** Mọi thay đổi vào `main` (code, config, docs, báo cáo, kết quả) đều phải được TV1 duyệt, và **chỉ TV1 bấm merge**.
- `main` luôn chạy được. **Không push thẳng vào `main`**. Branch protection cho `main` (TV1 là owner repo, tự thiết lập):
  - Bật "Require a pull request before merging" với **Required approvals = 1**.
  - Bật **"Require review from Code Owners"**. File `.github/CODEOWNERS` gán TV1 làm chủ toàn bộ repo, nên mọi PR đều cần TV1 approve.
  - **Không** bật "Do not allow bypassing the above settings". TV1 không thể tự approve PR của chính mình, nên với PR của TV1, sau khi TV2 approve thì TV1 dùng quyền admin để merge.
- Mỗi task một nhánh, đặt tên `tvX/<module>-<mo-ta-ngan>`, vd. `tv1/qa-sliding-window`, `tv2/bm25-inverted-index`, `tv3/rag-pipeline-v1`.
- Rebase hoặc merge `main` vào nhánh của mình thường xuyên (ít nhất mỗi ngày làm việc) để tránh xung đột lớn. Xóa nhánh sau khi merge.
- Chế độ merge: **"Rebase and merge"** hoặc **"Create a merge commit"** để giữ lại từng commit của từng người. **Không dùng squash**, vì squash gộp mọi commit thành một và làm mất lịch sử đóng góp đều đặn.
- Tag cuối mỗi tuần: `v0.1-tuan1`, `v0.2-tuan2`, `v0.3-milestone`, `v1.0-ban-cuoi`.

## 2. Commit

- **Nhỏ và thường xuyên.** Mỗi người nên có commit ít nhất 3–4 ngày mỗi tuần, kể cả trong T5–T6 (sửa báo cáo, test, docstring).
- **Mỗi commit chỉ làm một việc (atomic commit)** để sau này dễ debug:
  - Không gộp nhiều thay đổi không liên quan vào một commit (vd. vừa sửa BM25 vừa đổi prompt vừa sửa docs). Tách bằng `git add <file>` hoặc `git add -p` để chọn từng phần.
  - Mỗi commit nên ở trạng thái chạy được: `pytest -q` và `ruff check .` vẫn qua. Như vậy `git bisect` mới tìm đúng commit gây lỗi, và `git revert <hash>` gỡ được đúng một thay đổi mà không kéo theo thứ khác.
  - Tách code, test và kết quả thí nghiệm khi hợp lý: `feat(...)` cho logic, `test(...)` cho test, `exp(...)` cho config và metric. Riêng thay đổi đổi hành vi thì nên commit kèm test của nó.
  - Không trộn refactor, đổi tên hay format lại (`ruff format`) với thay đổi logic, nếu không diff sẽ khó review và khó tìm lỗi.
  - Nếu message cần chữ "và" để mô tả hai việc khác nhau thì nên tách thành hai commit.
- Theo **Conventional Commits**: `<loại>(<phạm vi>): <mô tả ngắn>`. Mô tả viết tiếng Việt hoặc tiếng Anh, nhưng thống nhất trong một PR.

| Loại | Dùng khi | Ví dụ |
|---|---|---|
| `feat` | Thêm chức năng | `feat(qa): thêm cửa sổ trượt cho XLM-R` |
| `fix` | Sửa lỗi | `fix(text): giữ nguyên offset khi chuẩn hóa NFC` |
| `exp` | Thêm kết quả, config thí nghiệm | `exp(retrieval): kết quả E2.4 multilingual-e5-base` |
| `test` | Thêm hoặc sửa test | `test(bm25): kiểm tra điểm với kho đồ chơi` |
| `docs` | Tài liệu, báo cáo | `docs(report): nháp Method phần retrieval` |
| `refactor` | Sửa cấu trúc, không đổi hành vi | `refactor(rag): tách parse_output khỏi pipeline` |
| `chore` | Cấu hình, thư viện, dọn dẹp | `chore: pin transformers sau khi test trên Kaggle` |

- Tránh commit message mơ hồ kiểu "update", "fix bug", "final", "abc".
- **Không commit:** dữ liệu, trọng số, index, secrets, notebook còn output nặng (xem [02 §5](02-cau-truc-thu-muc.md#5-được-commit-và-không-được-commit)).
- Code tham khảo từ nguồn ngoài phải có comment `# Adapted from <url> (<giấy phép>)` ngay tại chỗ. Commit message ghi `(adapted)` cho rõ.

## 3. Pull request và review

**Mở PR khi:** xong một task hoặc một phần task có thể chạy độc lập, và đã chạy `ruff check .` và `pytest -q` trên máy mình.

**Mô tả PR** theo template (`.github/pull_request_template.md`, tạo ở T1-TV2-01):
1. Task ID và `Closes #<issue>`.
2. Làm gì và tại sao. Có thay đổi giao diện hay schema không (nếu có thì gắn nhãn `interface-change` và cập nhật [03](03-luong-du-lieu-va-giao-dien.md)).
3. Đã kiểm tra thế nào (test, lệnh đã chạy).
4. Kết quả (nếu có): `exp_id`, số liệu chính, link W&B, đã thêm dòng vào sổ thí nghiệm chưa.
5. Checklist: [ ] ruff · [ ] pytest · [ ] đã cập nhật docs/02, docs/03 và doc module · [ ] không có dữ liệu hoặc secrets · [ ] code tham khảo đã ghi nguồn · [ ] nhật ký AI (nếu có dùng).

**Ai duyệt và ai merge:**

| PR của | Reviewer theo vòng | Duyệt cuối (lead) | Người merge | Lý do review theo vòng |
|---|---|---|---|---|
| TV1 | TV2 | (TV1 là tác giả) | TV1, sau khi TV2 approve | TV2 dự phòng cho phần QA |
| TV2 | TV3 | TV1 | TV1 | TV3 dự phòng cho phần retrieval |
| TV3 | TV1 | TV1 (gộp chung một lượt) | TV1 | TV1 dự phòng cho phần LLM/RAG |

- Reviewer theo vòng vẫn giữ nguyên, vì mục đích là để mỗi người hiểu code của người khác phục vụ vấn đáp, chứ không chỉ để kiểm soát.
- Thứ tự: reviewer theo vòng review trước, sau đó TV1 duyệt cuối và merge. TV1 có quyền yêu cầu sửa (Request changes) với bất kỳ PR nào.
- Thay đổi docs/01 (kế hoạch), docs/03 (schema, giao diện) hoặc phân công **bắt buộc** phải có TV1 duyệt. Người giữ từng file docs vẫn chịu trách nhiệm cập nhật nội dung.

**Reviewer phải:** chạy lại test; đọc hiểu logic chính; **đặt ít nhất một câu hỏi** về code (luyện tập vấn đáp); kiểm tra docs đã được cập nhật. Thời gian phản hồi review tối đa 24 giờ. **Vì mọi PR đều phải qua TV1, TV1 cần duyệt trong vòng 24 giờ** để không thành nút thắt. Nếu TV1 vắng quá 24 giờ, TV2 được duyệt thay và ghi chú trong PR để TV1 xem lại sau. PR khẩn trong ngày tích hợp thì review trực tiếp.

## 4. Quản lý task bằng GitHub

- **Issues:** mỗi task trong [01](01-ke-hoach-4-tuan.md) là một issue, tiêu đề `[T2-TV1-03] Căn chỉnh span cho PhoBERT`. Nội dung chép các bước và "Đầu ra" từ docs/01.
- **Nhãn:** `tv1` `tv2` `tv3` · `tuan-1`…`tuan-4` · `bat-buoc` `mo-rong` `tuy-chon` · `bug` · `interface-change` · `bao-cao`.
- **GitHub Milestones:** `Proposal (cuối T1)`, `Milestone (cuối T3)`, `Final (T4, nộp T6)`.
- **Project board:** Todo → In progress → Review → Done. Ai cầm task nào thì tự kéo thẻ.
- Quyết định quan trọng (đổi kế hoạch, chọn LLM, chọn cấu hình tốt nhất) ghi vào comment của issue liên quan và vào [01 §17](01-ke-hoach-4-tuan.md#17-nhật-ký-thay-đổi-kế-hoạch).

## 5. Họp và giao tiếp

| Hình thức | Khi nào | Nội dung |
|---|---|---|
| Kickoff | T1-N1, 90 phút | Chốt vai trò, tài khoản, lịch |
| Sync | N1 và N4 hằng tuần, 30 phút | Mục tiêu, tiến độ, vướng mắc, lịch GPU |
| Tổng kết tuần | N7, 45 phút | Demo kết quả, merge, tag, cập nhật docs/01 và trạng thái trong CLAUDE.md |
| Check-in không đồng bộ | Hằng ngày trong nhóm chat | 3 dòng: hôm qua / hôm nay / vướng mắc |
| Review chéo | T3-N6 | Mỗi người trình bày module của mình 15 phút |
| Mock vấn đáp | T4-N6–N7 | Theo [07](07-on-tap-van-dap.md) |

Bị vướng quá **2 giờ** thì báo ngay trong nhóm chat, đừng ôm việc một mình.

## 6. Tài khoản, secrets và GPU

- **Secrets:** `HF_TOKEN`, `WANDB_API_KEY`, `kaggle.json` **không bao giờ** đưa vào repo, notebook hay log. Ở máy local, tạo `.env` từ `.env.example` (đã ignore). Trên Kaggle/Colab dùng Secrets. Nếu lỡ lộ token thì **thu hồi ngay** và báo nhóm.
- **Hugging Face:** checkpoint và adapter để ở repo **private** dưới org hoặc tài khoản của nhóm. Link ghi vào `results/README.md`. Mô hình gated (Gemma, Llama...) thì từng người phải chấp nhận license.
- **W&B:** mỗi người dùng API key của mình, cùng log vào team/project `viqa-rag`. Giảng viên có quyền xem.
- **Lịch GPU:** ghi trong issue ghim "Lịch GPU tuần n": tài khoản Kaggle nào, job gì, ước lượng bao nhiêu giờ. Job dài chạy bằng "Save & Run All". Ước lượng nhu cầu ở [01 §14](01-ke-hoach-4-tuan.md#14-ngân-sách-gpu).

## 7. Liêm chính học thuật

1. **Tự cài là chính.** Những phần nhóm tự cài và sẽ liệt kê trong báo cáo: BM25 (inverted index, chấm điểm), span head và loss, tiền/hậu xử lý QA (cửa sổ trượt, n-best, ngưỡng null), căn chỉnh span PhoBERT, fusion hybrid (RRF, weighted), pipeline RAG, prompt và hậu xử lý câu trả lời, các metric (EM/F1, Recall/MRR/nDCG, metric RAG), Fleiss' κ, bootstrap, dữ liệu SFT.
2. **Dùng thư viện thì ghi rõ:** transformers (model, tokenizer, Trainer), sentence-transformers, FAISS, peft, trl, bitsandbytes, VnCoreNLP/pyvi/underthesea, Gradio, W&B. Mục Method của báo cáo có bảng "tự cài vs thư viện".
3. **Không chép** code từ repo khác của cùng bài toán, kể cả repo của nhóm khóa trước. MOSS/JPlag sẽ so với các nhóm khác và với repo phổ biến. Nếu thật sự cần tham khảo thì viết lại theo cách hiểu của mình và ghi nguồn.
4. **Công cụ AI:** được phép, nhưng mỗi lần dùng cho việc đáng kể phải ghi vào [09](09-nhat-ky-su-dung-ai.md). Code do AI viết **phải hiểu được và giải thích được** vì có thể bị hỏi trong vấn đáp. **AI không được commit, push hay tạo PR hộ**: thành viên tự đọc diff, tự `git add`/`git commit`/`git push` bằng tài khoản của mình, vì lịch sử commit là bằng chứng đóng góp cá nhân (điểm Quá trình) và người commit phải chịu trách nhiệm về nội dung đó.
5. **Dữ liệu:** tôn trọng giấy phép UIT-ViQuAD (không phân phối lại), ghi nguồn văn bản quy chế và các đoạn Wikipedia dùng làm mẫu.
6. **Trích dẫn:** chỉ trích dẫn tài liệu mà nhóm đã đọc. Ghi người đọc ở [08](08-tai-lieu-tham-khao.md).

## 8. Xử lý sự cố thường gặp

| Sự cố | Cách xử lý |
|---|---|
| Xung đột merge ở file docs | Người merge sau tự giải quyết, giữ nội dung của cả hai bên |
| Lỡ commit file lớn hoặc dữ liệu | Chưa push thì `git reset`; đã push thì báo TV2, xóa khỏi lịch sử, đổi token nếu có lộ |
| Phiên Kaggle bị ngắt giữa chừng | Chạy tiếp từ checkpoint gần nhất; pipeline RAG có cơ chế bỏ qua qid đã có |
| Kết quả không tái lập được | So sánh config, git hash, phiên bản thư viện (`pip freeze` đã log trên W&B), seed |
| Thành viên vắng dài | Reviewer của module tiếp quản (xem bảng ở mục 3); họp lại kế hoạch, cắt bớt task TC |

## 9. Definition of Done (DoD) chung cho một task

Một task chỉ được coi là **xong** khi:
- [ ] Code nằm trong `src/viqa` (logic) và `scripts/` (CLI), có docstring tiếng Việt.
- [ ] Có unit test chạy trên CPU và `pytest` xanh; `ruff` sạch.
- [ ] Đọc và ghi đúng schema ở [03](03-luong-du-lieu-va-giao-dien.md).
- [ ] Đã cập nhật [02](02-cau-truc-thu-muc.md) và doc module (nếu thêm hoặc đổi file).
- [ ] Nếu có kết quả: đã có file `results/<module>/<exp_id>.json` và dòng trong sổ đăng ký, kèm link W&B.
- [ ] PR đã được review và merge; issue đã đóng.
- [ ] Đã demo hoặc trình bày ngắn trong buổi tổng kết tuần.
