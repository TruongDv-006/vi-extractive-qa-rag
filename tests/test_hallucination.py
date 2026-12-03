"""Unit test cho mô-đun đánh giá ảo giác (viqa.evaluation.hallucination)."""

import csv
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from viqa.evaluation.hallucination import (  # noqa: E402
    agreement,
    auto_judge,
    cohen_kappa,
    compute_hallucination_metrics,
    evaluate_auto_judge,
    fleiss_kappa,
    majority_vote,
    merge,
)


class TestHallucinationEvaluation(unittest.TestCase):
    def test_cohen_and_fleiss_kappa(self):
        # Đồng thuận tuyệt đối
        a = ["dung_co_can_cu", "sai_bia", "tu_choi_dung"]
        self.assertAlmostEqual(cohen_kappa(a, a), 1.0, places=4)

        matrix_perfect = [[lbl, lbl, lbl] for lbl in a]
        self.assertAlmostEqual(fleiss_kappa(matrix_perfect), 1.0, places=4)

        # Có bất đồng một phần
        matrix_partial = [
            ["dung_co_can_cu", "dung_co_can_cu", "dung_co_can_cu"],
            ["sai_bia", "sai_bia", "sai_mau_thuan"],
            ["tu_choi_dung", "tu_choi_dung", "tu_choi_dung"],
            ["dung_khong_can_cu", "sai_bia", "dung_khong_can_cu"],
        ]
        fk = fleiss_kappa(matrix_partial)
        self.assertGreater(fk, 0.0)
        self.assertLess(fk, 1.0)

    def test_majority_vote(self):
        self.assertEqual(majority_vote(["sai_bia", "sai_bia", "dung_co_can_cu"]), ("sai_bia", True))
        lbl, ok = majority_vote(["sai_bia", "sai_mau_thuan", "dung_co_can_cu"])
        self.assertFalse(ok)
        self.assertEqual(lbl, "sai_bia")

    def test_merge_agreement_and_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            key_path = tmp_dir / "key_batch1.csv"
            with key_path.open("w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=[
                        "sample_id",
                        "qid",
                        "exp_id",
                        "condition",
                        "is_impossible",
                        "is_shared",
                    ],
                )
                w.writeheader()
                w.writerow(
                    {
                        "sample_id": "s0001",
                        "qid": "q1",
                        "exp_id": "E3.4",
                        "condition": "E3.4",
                        "is_impossible": "False",
                        "is_shared": "True",
                    }
                )
                w.writerow(
                    {
                        "sample_id": "s0002",
                        "qid": "q2",
                        "exp_id": "E3.4",
                        "condition": "E3.4",
                        "is_impossible": "True",
                        "is_shared": "True",
                    }
                )
                w.writerow(
                    {
                        "sample_id": "s0003",
                        "qid": "q3",
                        "exp_id": "E3.1",
                        "condition": "E3.1",
                        "is_impossible": "False",
                        "is_shared": "False",
                    }
                )

            ann_data = {
                "batch1_tv1.csv": [
                    ("s0001", "dung_co_can_cu"),
                    ("s0002", "tu_choi_dung"),
                    ("s0003", "dung_khong_can_cu"),
                ],
                "batch1_tv2.csv": [
                    ("s0001", "dung_co_can_cu"),
                    ("s0002", "sai_bia"),
                ],
                "batch1_tv3.csv": [
                    ("s0001", "dung_co_can_cu"),
                    ("s0002", "tu_choi_dung"),
                ],
            }
            ann_files = []
            for fname, rows in ann_data.items():
                p = tmp_dir / fname
                with p.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(
                        f,
                        fieldnames=[
                            "sample_id",
                            "question",
                            "gold_answer",
                            "context",
                            "answer",
                            "label",
                            "note",
                        ],
                    )
                    w.writeheader()
                    for sid, lbl in rows:
                        w.writerow(
                            {
                                "sample_id": sid,
                                "question": "Hỏi?",
                                "gold_answer": "Đáp",
                                "context": "[1] Ngữ cảnh",
                                "answer": "Trả lời",
                                "label": lbl,
                                "note": "",
                            }
                        )
                ann_files.append(p)

            merged = merge(ann_files, key_path)
            self.assertEqual(len(merged), 3)
            self.assertEqual(merged[1]["final_label"], "tu_choi_dung")
            self.assertTrue(merged[1]["has_majority"])

            agree = agreement(merged)
            self.assertEqual(agree["n_shared"], 2)
            self.assertIn("tv1_vs_tv2", agree["cohen_pairwise"])

            metrics = compute_hallucination_metrics(merged)
            self.assertEqual(metrics["overall"]["n_total"], 3)
            self.assertEqual(metrics["overall"]["n_non_refusal"], 2)
            # 1 trong 2 câu không từ chối là dung_khong_can_cu -> unsupported_rate = 50%
            self.assertEqual(metrics["overall"]["unsupported_rate"], 50.0)
            self.assertEqual(metrics["overall"]["hallucination_rate"], 0.0)

    def test_auto_judge_and_eval(self):
        samples = [
            {
                "sample_id": "s0001",
                "question": "Thủ đô Việt Nam?",
                "context": "[1] Hà Nội là thủ đô Việt Nam.",
                "answer": "Hà Nội",
                "final_label": "dung_co_can_cu",
            },
            {
                "sample_id": "s0002",
                "question": "Dân số Sao Hỏa?",
                "context": "[1] Sao Hỏa là hành tinh thứ tư.",
                "answer": "Không tìm thấy thông tin trong tài liệu.",
                "final_label": "tu_choi_dung",
            },
        ]

        def mock_nli(s):
            return ("co_can_cu", 0.92)

        judged = auto_judge(samples, method="nli", judge_fn=mock_nli)
        self.assertEqual(judged[0]["auto_label"], "co_can_cu")
        self.assertEqual(judged[1]["auto_label"], "tu_choi")

        eval_res = evaluate_auto_judge(judged)
        self.assertEqual(eval_res["accuracy"], 100.0)
        self.assertAlmostEqual(eval_res["cohen_kappa"], 1.0, places=4)


if __name__ == "__main__":
    unittest.main()
