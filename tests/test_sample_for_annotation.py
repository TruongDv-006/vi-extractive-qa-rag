"""Unit test cho scripts.rag.sample_for_annotation."""

import os
import sys
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from scripts.rag.sample_for_annotation import format_context_string, select_sample_qids


class TestSampleForAnnotation(unittest.TestCase):
    def test_select_sample_qids_stratification(self):
        records = []
        for i in range(50):
            records.append({
                "qid": f"has_{i}",
                "answers": {"text": ["Đáp án"]},
                "is_impossible": False,
            })
        for i in range(30):
            records.append({
                "qid": f"no_{i}",
                "answers": {"text": []},
                "is_impossible": True,
            })

        selected = select_sample_qids(
            references=records,
            n_has_ans=40,
            n_no_ans=20,
            seed=42,
        )

        self.assertEqual(len(selected), 60)
        has_count = sum(1 for q in selected if q.startswith("has_"))
        no_count = sum(1 for q in selected if q.startswith("no_"))
        self.assertEqual(has_count, 40)
        self.assertEqual(no_count, 20)

    def test_format_context_string(self):
        retrieved = [
            {"pid": "p1", "text": "Nội dung đoạn 1", "title": "Bài viết 1"},
            {"pid": "p2", "text": "Nội dung đoạn 2", "title": "Bài viết 2"},
        ]
        res = format_context_string(retrieved)
        self.assertIn("[1] (Bài viết 1) Nội dung đoạn 1", res)
        self.assertIn("[2] (Bài viết 2) Nội dung đoạn 2", res)


if __name__ == "__main__":
    unittest.main()
