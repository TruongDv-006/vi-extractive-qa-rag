"""Unit test cho backend demo (app.backend).

Theo đặc tả docs/modules/08-demo-chatbot.md §9:
Kiểm tra answer_rag trả đúng định dạng nguồn và answer_extractive xử lý ca null.
Không phụ thuộc vào thư viện giao diện gradio.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.backend import answer_extractive, answer_rag, load_backend
from viqa.retrieval.base import Hit, Retriever


class MockRetriever(Retriever):
    def build(self, passages):
        pass

    def search(self, query, k=10):
        return [
            Hit(pid="smp_0000_000", score=0.95, rank=1),
        ]


class MockGenerator:
    def __init__(self):
        self.model_id = "mock_model"

    def generate(self, batch_messages):
        return [{
            "text": "Ngô Quyền đánh bại quân Nam Hán năm 938. [1]",
            "n_in": 100,
            "n_out": 15,
            "ms": 12.0,
        }]


class TestDemoBackend(unittest.TestCase):
    def setUp(self):
        # Thiết lập cấu hình giả lập cho backend
        self.mock_cfg = {
            "corpora": {
                "viquad": {
                    "corpus": "data/samples/viquad_sample.jsonl",
                    "retrievers": {},
                }
            },
            "prompt_version": "v1",
        }
        load_backend(self.mock_cfg)

    def test_answer_extractive_normal(self):
        context = "Ngô Quyền lãnh đạo nhân dân đánh bại quân Nam Hán năm 938."
        question = "Ai đánh bại quân Nam Hán?"

        res = answer_extractive(context, question)
        self.assertIn("answer", res)
        self.assertIn("highlighted", res)
        self.assertFalse(res["is_null"])
        self.assertGreater(res["score"], 0.0)

        # Highlighted phải là list tuple (text, label)
        self.assertTrue(isinstance(res["highlighted"], list))
        self.assertTrue(any(item[1] == "Đáp án" for item in res["highlighted"]))

    def test_answer_extractive_null_case(self):
        # Trường hợp context hoặc question rỗng
        res_empty = answer_extractive("", "")
        self.assertTrue(res_empty["is_null"])
        self.assertEqual(res_empty["score"], 0.0)

    def test_answer_rag_empty_question(self):
        res = answer_rag("")
        self.assertIn("Vui lòng nhập câu hỏi", res["answer"])
        self.assertEqual(res["latency"]["retrieve"], 0.0)

    def test_answer_rag_with_mocks(self):
        import app.backend as b_mod

        # Inject mock retriever và generator
        b_mod._RETRIEVER_CACHE["viquad_bm25"] = MockRetriever()
        b_mod._GENERATOR_CACHE["qwen_7b"] = MockGenerator()

        res = answer_rag(
            question="Ai đánh bại quân Nam Hán?",
            corpus_key="viquad",
            retriever_key="bm25",
            top_k=1,
            generator_key="qwen_7b",
        )

        self.assertIn("answer", res)
        self.assertIn("sources_markdown", res)
        self.assertIn("latency", res)
        self.assertFalse(res["abstained"])

        # Kiểm tra bảng nguồn markdown có chứa pid và đánh dấu trích dẫn
        self.assertIn("smp_0000_000", res["sources_markdown"])
        self.assertIn("Được trích dẫn", res["sources_markdown"])


if __name__ == "__main__":
    unittest.main()
