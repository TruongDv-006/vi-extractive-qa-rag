"""Unit test cho mô-đun đánh giá RAG (viqa.evaluation.rag_metrics)."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from viqa.evaluation.rag_metrics import contains_match, evaluate_rag


class TestRAGMetrics(unittest.TestCase):
    def test_contains_match(self):
        # Có đáp án và bao hàm
        self.assertEqual(contains_match("Hà Nội là thủ đô của Việt Nam", ["Hà Nội"]), 1.0)
        # Có đáp án nhưng không bao hàm
        self.assertEqual(contains_match("TP.HCM là trung tâm", ["Hà Nội"]), 0.0)
        # Không có đáp án và dự đoán rỗng -> đúng
        self.assertEqual(contains_match("", [""]), 1.0)
        # Không có đáp án nhưng trả lời bừa -> sai
        self.assertEqual(contains_match("Có câu trả lời", [""]), 0.0)

    def test_evaluate_rag_full(self):
        references = [
            # q1: HasAns
            {"qid": "q1", "is_impossible": False, "answers": {"text": ["Hà Nội"]}},
            # q2: HasAns (bị false refusal)
            {"qid": "q2", "is_impossible": False, "answers": {"text": ["3.359 km²"]}},
            # q3: NoAns (từ chối đúng)
            {"qid": "q3", "is_impossible": True, "answers": {"text": []}},
            # q4: NoAns (trả lời bừa)
            {"qid": "q4", "is_impossible": True, "answers": {"text": []}},
        ]

        outputs = [
            # q1: trả lời đúng và trích nguồn đúng pid1
            {
                "qid": "q1",
                "answer": "Hà Nội",
                "abstained": False,
                "cited_pids": ["pid1"],
                "retrieved": [{"pid": "pid1", "score": 1.0, "rank": 1}],
                "latency_ms": {"retrieve": 5.0, "generate": 20.0},
            },
            # q2: từ chối nhầm
            {
                "qid": "q2",
                "answer": "",
                "abstained": True,
                "cited_pids": [],
                "retrieved": [],
                "latency_ms": {"retrieve": 5.0, "generate": 10.0},
            },
            # q3: từ chối chuẩn
            {
                "qid": "q3",
                "answer": "",
                "abstained": True,
                "cited_pids": [],
                "retrieved": [],
                "latency_ms": {"retrieve": 5.0, "generate": 10.0},
            },
            # q4: bị ảo giác trả lời bừa
            {
                "qid": "q4",
                "answer": "Đáp án bịa",
                "abstained": False,
                "cited_pids": ["pid9"],
                "retrieved": [],
                "latency_ms": {"retrieve": 5.0, "generate": 20.0},
            },
        ]

        qrels = {
            "q1": ["pid1"],
            "q2": ["pid2"],
            "q3": [],
            "q4": [],
        }

        metrics = evaluate_rag(outputs, references, qrels=qrels)

        # 4 câu: q1 đúng (EM=1), q2 sai (EM=0), q3 đúng (EM=1), q4 sai (EM=0) -> EM = 50.0%
        self.assertEqual(metrics["exact"], 50.0)
        self.assertEqual(metrics["has_ans_exact"], 50.0)
        self.assertEqual(metrics["no_ans_exact"], 50.0)

        # Refusal: TP = 1 (q3), FP = 1 (q2), FN = 1 (q4), TN = 1 (q1)
        # Precision = 1/(1+1) = 50%, Recall = 1/(1+1) = 50%, F1 = 50%
        self.assertEqual(metrics["refusal_precision"], 50.0)
        self.assertEqual(metrics["refusal_recall"], 50.0)
        self.assertEqual(metrics["refusal_f1"], 50.0)
        self.assertEqual(metrics["false_refusal_rate"], 50.0)

        # Citation: trên q1, q2 -> q1 cited pid1 in ["pid1"] (đúng), q2 rỗng -> 1/2 = 50%
        self.assertEqual(metrics["citation_acc"], 50.0)


if __name__ == "__main__":
    unittest.main()
