"""Unit test cho mô-đun hậu xử lý thế hệ LLM (viqa.generation.postprocess)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from viqa.generation.postprocess import (
    clean_raw_output,
    extract_citations,
    is_refusal,
    parse_output,
)


class TestPostprocess(unittest.TestCase):
    def setUp(self):
        self.sample_passages = [
            {"pid": "vq_0001_001", "title": "Hà Nội", "text": "Hà Nội là thủ đô của Việt Nam."},
            {"pid": "vq_0001_002", "title": "Địa lý", "text": "Diện tích khoảng 3.359 km²."},
            {"pid": "vq_0001_003", "title": "Dân số", "text": "Dân số năm 2019 hơn 8 triệu người."},
        ]

    def test_clean_raw_output(self):
        raw_1 = "Trả lời: Hà Nội là thủ đô Việt Nam. [1]\n\nCâu hỏi: Diện tích là bao nhiêu?"
        cleaned_1 = clean_raw_output(raw_1)
        self.assertEqual(cleaned_1, "Hà Nội là thủ đô Việt Nam. [1]")

        raw_2 = "Đáp án: 3.359 km² [2]\n[3] (Dân số) Dân số..."
        cleaned_2 = clean_raw_output(raw_2)
        self.assertEqual(cleaned_2, "3.359 km² [2]")

        raw_3 = "   Answer: 8 triệu người [3]   "
        cleaned_3 = clean_raw_output(raw_3)
        self.assertEqual(cleaned_3, "8 triệu người [3]")

    def test_extract_citations_valid_and_order(self):
        # Tách đúng trích dẫn [2], [1][3]
        text = "Hà Nội có diện tích lớn [2] và dân số đông [3][1]."
        clean_text, cited = extract_citations(text, self.sample_passages)
        self.assertEqual(clean_text, "Hà Nội có diện tích lớn  và dân số đông")
        self.assertEqual(cited, ["vq_0001_002", "vq_0001_003", "vq_0001_001"])

    def test_extract_citations_out_of_range(self):
        # Bỏ qua chỉ số ngoài khoảng (ví dụ [99], [0])
        text = "Thủ đô Việt Nam [1] [99] [0]."
        clean_text, cited = extract_citations(text, self.sample_passages)
        self.assertEqual(clean_text, "Thủ đô Việt Nam")
        self.assertEqual(cited, ["vq_0001_001"])

    def test_extract_citations_duplicate(self):
        # Không trùng lặp pid
        text = "Thông tin tại [1] và [1]."
        clean_text, cited = extract_citations(text, self.sample_passages)
        self.assertEqual(cited, ["vq_0001_001"])

    def test_is_refusal_variants(self):
        refusals = [
            "Không tìm thấy thông tin trong tài liệu.",
            "không có thông tin trong các đoạn văn",
            "Tài liệu không chứa thông tin để trả lời.",
            "Tôi không biết.",
            "Thông tin này không được đề cập.",
            "Không thể xác định từ tài liệu.",
            "",
            "   ",
        ]
        for ref in refusals:
            with self.subTest(refusal=ref):
                self.assertTrue(is_refusal(ref))

        non_refusals = [
            "Hà Nội là thủ đô của Việt Nam.",
            "Năm 1945",
            "3.359 km²",
        ]
        for non_ref in non_refusals:
            with self.subTest(non_refusal=non_ref):
                self.assertFalse(is_refusal(non_ref))

    def test_parse_output_normal(self):
        raw = "Trả lời: Hà Nội [1].\nCâu hỏi: Tiếp theo là gì?"
        res = parse_output(raw, self.sample_passages)
        self.assertEqual(res["answer"], "Hà Nội")
        self.assertFalse(res["abstained"])
        self.assertEqual(res["cited_pids"], ["vq_0001_001"])

    def test_parse_output_refusal(self):
        raw = "Không tìm thấy thông tin trong tài liệu."
        res = parse_output(raw, self.sample_passages)
        self.assertEqual(res["answer"], "")
        self.assertTrue(res["abstained"])


if __name__ == "__main__":
    unittest.main()
