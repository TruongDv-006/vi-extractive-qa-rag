"""Unit test cho backend demo v1 (app.backend).

Theo đặc tả docs/modules/08-demo-chatbot.md §9:
Kiểm tra answer_rag (cả LLM và Extractive Reader) trả đúng định dạng nguồn,
và answer_extractive xử lý cả ca có đáp án và ca null.
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import app.backend as b_mod  # noqa: E402
from app.backend import answer_extractive, answer_rag, load_backend, load_examples  # noqa: E402
from viqa.retrieval.base import Hit, Retriever  # noqa: E402


class MockRetriever(Retriever):
    def build(self, passages):
        pass

    def search(self, query, k=10):
        return [Hit(pid="smp_0000_000", score=0.95, rank=1)]


class MockGenerator:
    model_id = "mock_qwen"

    def generate(self, batch_messages):
        return [
            {
                "text": "Ngô Quyền đánh bại quân Nam Hán năm 938. [1]",
                "n_in": 100,
                "n_out": 15,
                "ms": 12.0,
            }
        ]


class MockReader:
    def predict(self, question, context):
        return {
            "text": "quân Nam Hán",
            "score": 4.2,
            "start_char": 25,
            "end_char": 37,
            "is_null": False,
            "null_score": -1.5,
            "candidates": [{"text": "quân Nam Hán", "score": 4.2}],
        }

    def predict_over_passages(self, question, passages):
        return {
            "text": "quân Nam Hán",
            "score": 4.2,
            "start_char": 25,
            "end_char": 37,
            "is_null": False,
            "pid": passages[0]["pid"],
            "per_passage": [
                {"text": "quân Nam Hán", "score": 4.2, "is_null": False, "pid": passages[0]["pid"]}
            ],
        }


class TestDemoBackend(unittest.TestCase):
    def setUp(self):
        b_mod._RETRIEVER_CACHE.clear()
        b_mod._GENERATOR_CACHE.clear()
        b_mod._READER_CACHE.clear()
        b_mod._CORPUS_CACHE.clear()
        load_backend(
            {
                "corpora": {
                    "viquad": {
                        "corpus": "data/samples/viquad_sample.jsonl",
                        "retrievers": {},
                    }
                },
                "readers": {"xlmr_base": {"checkpoint": "mock", "model_type": "xlmr"}},
                "prompt_version": "v1",
            }
        )

    def test_load_examples(self):
        examples = load_examples()
        self.assertIn("viquad", examples)
        self.assertIn("quyche", examples)
        self.assertGreaterEqual(len(examples["quyche"]), 1)

    def test_answer_extractive_with_reader(self):
        b_mod._READER_CACHE["xlmr_base"] = MockReader()
        context = "Ngô Quyền lãnh đạo đánh bại quân Nam Hán năm 938."
        res = answer_extractive(context, "Đánh bại quân nào?", model_name="xlmr_base")
        self.assertEqual(res["answer"], "quân Nam Hán")
        self.assertFalse(res["is_null"])
        self.assertTrue(any(lbl == "Đáp án" for _, lbl in res["highlighted"]))
        self.assertEqual(len(res["nbest"]), 1)

    def test_answer_extractive_null_case(self):
        res_empty = answer_extractive("", "")
        self.assertTrue(res_empty["is_null"])
        self.assertEqual(res_empty["score"], 0.0)

    def test_answer_rag_llm_and_reader(self):
        b_mod._RETRIEVER_CACHE["viquad_bm25"] = MockRetriever()
        b_mod._GENERATOR_CACHE["qwen_7b"] = MockGenerator()
        b_mod._READER_CACHE["xlmr_base"] = MockReader()

        # LLM mode
        res_llm = answer_rag(
            question="Ai đánh bại quân Nam Hán?",
            corpus_key="viquad",
            retriever_key="bm25",
            top_k=1,
            generator_key="qwen_7b",
        )
        self.assertFalse(res_llm["abstained"])
        self.assertIn("smp_0000_000", res_llm["sources_markdown"])
        self.assertIn("Được trích dẫn", res_llm["sources_markdown"])

        # Extractive Reader mode
        res_reader = answer_rag(
            question="Đánh bại quân nào?",
            corpus_key="viquad",
            retriever_key="bm25",
            top_k=1,
            generator_key="reader:xlmr_base",
        )
        self.assertFalse(res_reader["abstained"])
        self.assertEqual(res_reader["answer"], "quân Nam Hán")
        self.assertEqual(res_reader["cited_pids"], ["smp_0000_000"])


if __name__ == "__main__":
    unittest.main()
