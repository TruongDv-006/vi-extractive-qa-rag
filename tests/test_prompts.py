"""Kiểm thử unit test cho module viqa.generation.prompts.

Hỗ trợ chạy bằng cả pytest và python -m unittest (thư viện chuẩn).
"""

import os
import sys
import unittest

# Đảm bảo import được package viqa từ thư mục src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from viqa.generation.prompts import (  # noqa: E402
    CLOSED_BOOK_UNKNOWN,
    REFUSAL_RESPONSE,
    SYSTEM_CLOSED_BOOK_V0,
    SYSTEM_RAG_V0,
    SYSTEM_RAG_V1,
    build_prompt,
    format_passages,
)


class TestPrompts(unittest.TestCase):
    """Bộ kiểm thử cho các hàm xử lý prompt trong viqa.generation."""

    def test_format_passages_empty(self):
        """Kiểm tra khi danh sách đoạn văn rỗng hoặc None."""
        self.assertEqual(format_passages([]), "")
        self.assertEqual(format_passages(None), "")

    def test_format_passages_with_dicts(self):
        """Kiểm tra format danh sách các dict chứa title và text."""
        passages = [
            {"title": "Hà Nội", "text": "Hà Nội là thủ đô của Việt Nam."},
            {"title": "TP.HCM", "text": "TP.HCM là trung tâm kinh tế phía Nam."},
        ]
        formatted = format_passages(passages)
        self.assertIn("[1] (Hà Nội) Hà Nội là thủ đô của Việt Nam.", formatted)
        self.assertIn("[2] (TP.HCM) TP.HCM là trung tâm kinh tế phía Nam.", formatted)
        self.assertTrue(formatted.startswith("[1]"))

    def test_format_passages_with_strings(self):
        """Kiểm tra format danh sách các chuỗi string thuần."""
        passages = ["Đoạn văn thứ nhất.", "Đoạn văn thứ hai."]
        formatted = format_passages(passages)
        self.assertIn("[1] Đoạn văn thứ nhất.", formatted)
        self.assertIn("[2] Đoạn văn thứ hai.", formatted)

    def test_build_prompt_rag_v0(self):
        """Kiểm tra tạo prompt RAG v0 hợp lệ."""
        question = "Hà Nội ở đâu?"
        passages = [{"title": "Địa lý", "text": "Hà Nội ở miền Bắc."}]

        messages = build_prompt(question, passages, version="v0", mode="rag")

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], SYSTEM_RAG_V0)
        self.assertIn(REFUSAL_RESPONSE, messages[0]["content"])

        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Tài liệu:\n[1] (Địa lý) Hà Nội ở miền Bắc.", messages[1]["content"])
        self.assertIn("Câu hỏi: Hà Nội ở đâu?", messages[1]["content"])
        self.assertTrue(messages[1]["content"].endswith("Trả lời:"))

    def test_build_prompt_closed_book_v0(self):
        """Kiểm tra tạo prompt Closed-book v0 hợp lệ."""
        question = "Thủ đô của Pháp là gì?"
        messages = build_prompt(question, version="v0", mode="closed_book")

        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], SYSTEM_CLOSED_BOOK_V0)
        self.assertIn(CLOSED_BOOK_UNKNOWN, messages[0]["content"])

        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[1]["content"], "Câu hỏi: Thủ đô của Pháp là gì?\nTrả lời:")

    def test_build_prompt_rag_v1_few_shot(self):
        """Kiểm tra prompt RAG v1 có few-shot (6 messages: system + 4 few-shot + 1 user)."""
        question = "Việt Nam có bao nhiêu tỉnh thành?"
        passages = [{"title": "Hành chính", "text": "Việt Nam có 63 tỉnh thành."}]

        messages = build_prompt(question, passages, version="v1", mode="rag", few_shot=True)

        self.assertEqual(len(messages), 6)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[0]["content"], SYSTEM_RAG_V1)

        # Kiểm tra 2 ví dụ few-shot
        self.assertEqual(messages[1]["role"], "user")
        self.assertIn("Nguyễn Du sinh năm nào?", messages[1]["content"])
        self.assertEqual(messages[2]["role"], "assistant")
        self.assertEqual(messages[2]["content"], "1765 [1]")

        self.assertEqual(messages[3]["role"], "user")
        self.assertIn("Sao Hỏa có bao nhiêu vệ tinh tự nhiên?", messages[3]["content"])
        self.assertEqual(messages[4]["role"], "assistant")
        self.assertEqual(messages[4]["content"], REFUSAL_RESPONSE)

        # Lượt hỏi cuối
        self.assertEqual(messages[5]["role"], "user")
        self.assertIn("Câu hỏi: Việt Nam có bao nhiêu tỉnh thành?", messages[5]["content"])

    def test_build_prompt_rag_v1_zero_shot(self):
        """Kiểm tra prompt RAG v1 khi tắt few-shot (chỉ có system + 1 user)."""
        question = "Việt Nam có bao nhiêu tỉnh thành?"
        passages = [{"title": "Hành chính", "text": "Việt Nam có 63 tỉnh thành."}]

        messages = build_prompt(question, passages, version="v1", mode="rag", few_shot=False)
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")

    def test_version_difference(self):
        """Đảm bảo các version khác nhau thì tạo system prompt khác nhau."""
        p0 = build_prompt("Test", passages=["Đoạn 1"], version="v0", mode="rag")
        p1 = build_prompt("Test", passages=["Đoạn 1"], version="v1", mode="rag")
        self.assertNotEqual(p0[0]["content"], p1[0]["content"])

    def test_build_prompt_invalid_inputs(self):
        """Kiểm tra ném lỗi khi truyền version hoặc mode sai."""
        with self.assertRaises(ValueError):
            build_prompt("Câu hỏi?", version="v999", mode="rag")

        with self.assertRaises(ValueError):
            build_prompt("Câu hỏi?", version="v0", mode="invalid_mode")


if __name__ == "__main__":
    unittest.main()
