"""Kiểm thử unit test cho viqa.rag.pipeline.RAGPipeline.

Sử dụng MockRetriever và MockGenerator để kiểm tra:
1. Độ tương thích chuẩn schema docs/03 §3.7.
2. Hoạt động chính xác của 3 chế độ: closed_book, rag, oracle.
3. Cơ chế phục hồi (resumable) khi chạy tiếp.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any

# Đảm bảo import được package viqa từ thư mục src
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from viqa.common.io import read_jsonl, write_jsonl
from viqa.rag.pipeline import RAGPipeline
from viqa.retrieval.base import Hit, Retriever


class MockRetriever(Retriever):
    """Retriever giả lập cho kiểm thử."""

    def build(self, passages: list[dict[str, Any]]) -> None:
        pass

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return [
            Hit(pid="vq_0001_001", score=0.95, rank=1),
            Hit(pid="vq_0001_002", score=0.85, rank=2),
        ][:k]


class MockGenerator:
    """LLM Generator giả lập cho kiểm thử."""

    def __init__(self, default_response: str = "Hà Nội [1]"):
        self.default_response = default_response
        self.call_count = 0
        self.generated_queries: list[str] = []

    def generate(self, batch_messages: list[list[dict[str, str]]]) -> list[dict[str, Any]]:
        self.call_count += len(batch_messages)
        results = []
        for msgs in batch_messages:
            user_text = msgs[-1]["content"]
            self.generated_queries.append(user_text)
            results.append(
                {
                    "text": self.default_response,
                    "n_in": 120,
                    "n_out": 10,
                    "ms": 15.5,
                }
            )
        return results


class TestRAGPipeline(unittest.TestCase):
    def setUp(self):
        self.corpus = {
            "vq_0001_001": {
                "pid": "vq_0001_001",
                "title": "Hà Nội",
                "text": "Hà Nội là thủ đô của Việt Nam.",
            },
            "vq_0001_002": {
                "pid": "vq_0001_002",
                "title": "Diện tích",
                "text": "Diện tích rộng lớn.",
            },
            "vq_0002_001": {
                "pid": "vq_0002_001",
                "title": "Sài Gòn",
                "text": "TP.HCM là trung tâm kinh tế.",
            },
        }
        self.mock_retriever = MockRetriever()
        self.mock_generator = MockGenerator(default_response="Hà Nội [1]")

    def test_schema_conformance_rag(self):
        pipeline = RAGPipeline(
            retriever=self.mock_retriever,
            generator=self.mock_generator,
            prompt_version="v1",
            top_k=2,
            mode="rag",
            corpus=self.corpus,
            retriever_name="mock_bm25",
            generator_name="mock_qwen",
        )

        res = pipeline.answer(question="Thủ đô của Việt Nam là gì?", qid="q_001")

        # Kiểm tra đầy đủ các trường schema §3.7
        expected_keys = {
            "qid",
            "question",
            "answer",
            "abstained",
            "cited_pids",
            "retrieved",
            "mode",
            "retriever",
            "generator",
            "adapter",
            "prompt_version",
            "top_k",
            "raw_output",
            "latency_ms",
            "n_input_tokens",
            "n_output_tokens",
        }
        self.assertEqual(set(res.keys()), expected_keys)

        self.assertEqual(res["qid"], "q_001")
        self.assertEqual(res["answer"], "Hà Nội")
        self.assertFalse(res["abstained"])
        self.assertEqual(res["cited_pids"], ["vq_0001_001"])
        self.assertEqual(len(res["retrieved"]), 2)
        self.assertEqual(res["retrieved"][0]["pid"], "vq_0001_001")
        self.assertEqual(res["mode"], "rag")
        self.assertEqual(res["retriever"], "mock_bm25")
        self.assertEqual(res["generator"], "mock_qwen")
        self.assertIn("retrieve", res["latency_ms"])
        self.assertIn("generate", res["latency_ms"])

    def test_mode_oracle(self):
        pipeline = RAGPipeline(
            retriever=None,
            generator=self.mock_generator,
            mode="oracle",
            corpus=self.corpus,
        )

        res = pipeline.answer(
            question="Sài Gòn ở đâu?",
            qid="q_002",
            gold_pids=["vq_0002_001"],
        )

        self.assertEqual(res["mode"], "oracle")
        self.assertEqual(res["retriever"], "oracle")
        self.assertEqual(len(res["retrieved"]), 1)
        self.assertEqual(res["retrieved"][0]["pid"], "vq_0002_001")

    def test_mode_closed_book(self):
        pipeline = RAGPipeline(
            retriever=None,
            generator=self.mock_generator,
            mode="closed_book",
        )

        res = pipeline.answer(question="Mặt trời mọc ở hướng nào?", qid="q_003")

        self.assertEqual(res["mode"], "closed_book")
        self.assertEqual(res["retriever"], "none")
        self.assertEqual(res["retrieved"], [])

    def test_run_resumable(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_file = Path(tmp_dir) / "predictions.jsonl"

            # Giả lập file đã có sẵn câu q_001
            existing_record = {
                "qid": "q_001",
                "question": "Câu hỏi cũ đã làm?",
                "answer": "Đã xong",
                "abstained": False,
                "cited_pids": [],
                "retrieved": [],
                "mode": "rag",
                "retriever": "mock",
                "generator": "mock",
                "adapter": None,
                "prompt_version": "v1",
                "top_k": 2,
                "raw_output": "Đã xong",
                "latency_ms": {"retrieve": 0.0, "generate": 0.0},
                "n_input_tokens": 10,
                "n_output_tokens": 5,
            }
            write_jsonl([existing_record], out_file)

            # Khởi tạo generator mới để đếm số lần gọi
            test_gen = MockGenerator(default_response="Đáp án mới [1]")
            pipeline = RAGPipeline(
                retriever=self.mock_retriever,
                generator=test_gen,
                mode="rag",
                corpus=self.corpus,
            )

            questions = [
                {"qid": "q_001", "question": "Câu hỏi cũ đã làm?"},
                {"qid": "q_002", "question": "Câu hỏi mới thứ nhất?"},
                {"qid": "q_003", "question": "Câu hỏi mới thứ hai?"},
            ]

            pipeline.run(questions, out_path=out_file, batch_size=2)

            # Chỉ được gọi generator cho 2 câu mới (q_002 và q_003)
            self.assertEqual(test_gen.call_count, 2)

            # Tổng số bản ghi trong file sau khi chạy phải là 3
            saved_records = read_jsonl(out_file)
            self.assertEqual(len(saved_records), 3)
            saved_qids = [r["qid"] for r in saved_records]
            self.assertEqual(saved_qids, ["q_001", "q_002", "q_003"])


if __name__ == "__main__":
    unittest.main()
