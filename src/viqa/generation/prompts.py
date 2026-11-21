"""Định nghĩa và quản lý các phiên bản prompt cho hệ thống RAG và Closed-book.

Theo đặc tả docs/modules/05-sinh-cau-tra-loi-va-rag.md.
Mọi thay đổi nội dung prompt đều phải tạo version mới và ghi nhận lịch sử.
- v0: Zero-shot cho RAG và Closed-book.
- v1: Few-shot (2 ví dụ: 1 có trích dẫn [i], 1 từ chối; chuẩn hóa định dạng).
"""

from __future__ import annotations

from typing import Any

# Câu từ chối chuẩn khi tài liệu không chứa thông tin
REFUSAL_RESPONSE = "Không tìm thấy thông tin trong tài liệu."

# Câu trả lời chuẩn cho closed-book khi không chắc chắn
CLOSED_BOOK_UNKNOWN = "Tôi không biết."

# System prompt cho RAG bản v0
SYSTEM_RAG_V0 = (
    "Bạn là trợ lý hỏi đáp tiếng Việt. Chỉ sử dụng thông tin trong các đoạn tài liệu "
    "được cung cấp để trả lời. Trả lời ngắn gọn nhất có thể (một cụm từ hoặc một câu). "
    "Sau câu trả lời, ghi số thứ tự đoạn đã dùng trong ngoặc vuông, ví dụ [2]. "
    'Nếu các đoạn tài liệu không chứa thông tin để trả lời, chỉ trả lời đúng một câu: '
    f'"{REFUSAL_RESPONSE}"'
)

# System prompt cho Closed-book bản v0
SYSTEM_CLOSED_BOOK_V0 = (
    "Bạn là trợ lý hỏi đáp tiếng Việt. Trả lời ngắn gọn câu hỏi sau (một cụm từ hoặc một câu). "
    f'Nếu không biết chắc, chỉ trả lời: "{CLOSED_BOOK_UNKNOWN}"'
)

# System prompt cho RAG bản v1
SYSTEM_RAG_V1 = (
    "Bạn là trợ lý hỏi đáp tiếng Việt chính xác và trung thực. "
    "Nhiệm vụ của bạn là chỉ sử dụng thông tin có trong các đoạn tài liệu được cung cấp để trả lời câu hỏi. "
    "Quy tắc bắt buộc:\n"
    "1. Trả lời ngắn gọn nhất có thể (chỉ một cụm từ hoặc một câu ngắn).\n"
    "2. Kèm theo số thứ tự của đoạn tài liệu chứa thông tin chứng minh câu trả lời trong ngoặc vuông, ví dụ: [1] hoặc [2].\n"
    "3. Tuyệt đối không suy diễn hay sử dụng kiến thức bên ngoài tài liệu.\n"
    f'4. Nếu tài liệu không chứa thông tin để trả lời, chỉ trả lời duy nhất: "{REFUSAL_RESPONSE}"'
)

# Few-shot mẫu cho RAG v1 (tự soạn, không lấy từ split test)
FEW_SHOT_RAG_V1 = [
    {
        "role": "user",
        "content": (
            "Tài liệu:\n"
            "[1] (Nguyễn Du) Nguyễn Du (1765 – 1820), tên chữ là Tố Như, hiệu Thanh Hiên, "
            "là một nhà thơ, nhà văn hóa lớn thời Lê mạt Nguyễn sơ, tác giả của kiệt tác Truyện Kiều.\n\n"
            "Câu hỏi: Nguyễn Du sinh năm nào?\n"
            "Trả lời:"
        ),
    },
    {
        "role": "assistant",
        "content": "1765 [1]",
    },
    {
        "role": "user",
        "content": (
            "Tài liệu:\n"
            "[1] (Sao Hỏa) Sao Hỏa là hành tinh thứ tư tính từ Mặt Trời trong Hệ Mặt Trời, "
            "thường được gọi là Hành tinh Đỏ do có nhiều sắt oxit trên bề mặt.\n\n"
            "Câu hỏi: Sao Hỏa có bao nhiêu vệ tinh tự nhiên?\n"
            "Trả lời:"
        ),
    },
    {
        "role": "assistant",
        "content": REFUSAL_RESPONSE,
    },
]

# Few-shot mẫu cho Closed-book v1
FEW_SHOT_CLOSED_BOOK_V1 = [
    {
        "role": "user",
        "content": "Câu hỏi: Thủ đô của nước Pháp là gì?\nTrả lời:",
    },
    {
        "role": "assistant",
        "content": "Paris",
    },
    {
        "role": "user",
        "content": "Câu hỏi: Ai là người đầu tiên đặt chân lên Sao Kim?\nTrả lời:",
    },
    {
        "role": "assistant",
        "content": CLOSED_BOOK_UNKNOWN,
    },
]


def format_passages(passages: list[dict[str, Any] | str] | None) -> str:
    """Định dạng danh sách các đoạn văn bản thành chuỗi có đánh số [1]..[k].

    Args:
        passages: Danh sách các đoạn văn bản. Mỗi phần tử có thể là:
            - dict: chứa 'title' và 'text' (hoặc 'content')
            - str: chuỗi nội dung văn bản thuần

    Returns:
        Chuỗi văn bản đã đánh số, ví dụ:
        [1] (Hà Nội) Hà Nội là thủ đô...
        [2] (Lịch sử) Năm 1010, vua Lý Thái Tổ...
    """
    if not passages:
        return ""

    formatted_lines: list[str] = []
    for idx, p in enumerate(passages, start=1):
        if isinstance(p, dict):
            title = p.get("title", "").strip()
            text = (p.get("text") or p.get("content") or "").strip()
            if title:
                formatted_lines.append(f"[{idx}] ({title}) {text}")
            else:
                formatted_lines.append(f"[{idx}] {text}")
        else:
            formatted_lines.append(f"[{idx}] {str(p).strip()}")

    return "\n".join(formatted_lines)


def build_prompt(
    question: str,
    passages: list[dict[str, Any] | str] | None = None,
    version: str = "v1",
    mode: str = "rag",
    few_shot: bool = True,
) -> list[dict[str, str]]:
    """Tạo cấu trúc messages (system + few-shot + user) theo chat template của Hugging Face.

    Args:
        question: Câu hỏi của người dùng.
        passages: Danh sách đoạn văn bản ngữ cảnh (bắt buộc với mode='rag' hoặc 'oracle').
        version: Phiên bản prompt ('v0', 'v1'). Mặc định 'v1'.
        mode: Chế độ sinh câu trả lời ('rag', 'closed_book', 'oracle').
        few_shot: Có chèn các lượt hội thoại mẫu (few-shot) hay không (chỉ áp dụng từ v1).

    Returns:
        Danh sách các message dạng `[{"role": "...", "content": "..."}]`.

    Raises:
        ValueError: Nếu mode hoặc version không hợp lệ.
    """
    clean_question = question.strip()

    if version == "v0":
        if mode in ("rag", "oracle"):
            context_str = format_passages(passages)
            user_content = (
                f"Tài liệu:\n{context_str}\n\n"
                f"Câu hỏi: {clean_question}\n"
                f"Trả lời:"
            )
            return [
                {"role": "system", "content": SYSTEM_RAG_V0},
                {"role": "user", "content": user_content},
            ]
        elif mode == "closed_book":
            user_content = f"Câu hỏi: {clean_question}\nTrả lời:"
            return [
                {"role": "system", "content": SYSTEM_CLOSED_BOOK_V0},
                {"role": "user", "content": user_content},
            ]
        else:
            raise ValueError(
                f"Chế độ '{mode}' không được hỗ trợ. Chọn trong: 'rag', 'closed_book', 'oracle'."
            )

    if version == "v1":
        if mode in ("rag", "oracle"):
            context_str = format_passages(passages)
            messages = [{"role": "system", "content": SYSTEM_RAG_V1}]
            if few_shot:
                messages.extend(FEW_SHOT_RAG_V1)
            user_content = (
                f"Tài liệu:\n{context_str}\n\n"
                f"Câu hỏi: {clean_question}\n"
                f"Trả lời:"
            )
            messages.append({"role": "user", "content": user_content})
            return messages

        elif mode == "closed_book":
            messages = [{"role": "system", "content": SYSTEM_CLOSED_BOOK_V0}]
            if few_shot:
                messages.extend(FEW_SHOT_CLOSED_BOOK_V1)
            user_content = f"Câu hỏi: {clean_question}\nTrả lời:"
            messages.append({"role": "user", "content": user_content})
            return messages
        else:
            raise ValueError(
                f"Chế độ '{mode}' không được hỗ trợ. Chọn trong: 'rag', 'closed_book', 'oracle'."
            )

    raise ValueError(f"Phiên bản prompt '{version}' chưa được hỗ trợ.")
