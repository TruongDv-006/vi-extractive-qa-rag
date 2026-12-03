"""Trích mẫu và tạo batch gán nhãn ảo giác mù (Blind Annotation).

Theo đặc tả docs/04 §8 và docs/03 §3.9:
- Chọn 60 câu hỏi từ test1000 (40 có đáp án, 20 không có đáp án, seed 42).
- Lưu danh sách 60 câu vào results/hallucination/sample_qids.txt.
- Gom các câu trả lời từ các điều kiện thí nghiệm (ví dụ E3.1 closed-book, E3.2/E3.4 RAG, E5.1
LoRA).
- Ẩn hoàn toàn điều kiện sinh, xáo trộn ngẫu nhiên thứ tự (mù).
- Chia thành 50 mẫu chung (cả 3 người cùng gán để tính độ đồng thuận Fleiss' / Cohen's kappa)
  và phần còn lại chia đều cho TV1, TV2, TV3.
- Xuất file gán nhãn: results/hallucination/annotations/batch{n}_{tvX}.csv.
- Xuất file khóa (key): results/hallucination/annotations/key_batch{n}.csv.
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
from pathlib import Path
from typing import Any

# Đảm bảo import được module viqa từ src
_ROOT_DIR = Path(__file__).resolve().parents[2]
if str(_ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(_ROOT_DIR / "src"))

from viqa.common.io import read_jsonl  # noqa: E402 (bootstrap sys.path cho CLI)


def select_sample_qids(
    references: list[dict[str, Any]],
    subset_qids: set[str] | None = None,
    n_has_ans: int = 40,
    n_no_ans: int = 20,
    seed: int = 42,
) -> list[str]:
    """Chọn phân tầng 60 câu hỏi (40 có đáp án, 20 không có đáp án)."""
    has_ans_pool: list[str] = []
    no_ans_pool: list[str] = []

    for r in references:
        qid = r["qid"]
        if subset_qids and qid not in subset_qids:
            continue

        raw_answers = (r.get("answers") or {}).get("text") or []
        is_impossible = r.get("is_impossible", False) or not raw_answers

        if is_impossible:
            no_ans_pool.append(qid)
        else:
            has_ans_pool.append(qid)

    rng = random.Random(seed)
    rng.shuffle(has_ans_pool)
    rng.shuffle(no_ans_pool)

    if len(has_ans_pool) < n_has_ans:
        raise ValueError(f"Không đủ mẫu có đáp án: có {len(has_ans_pool)}, cần {n_has_ans}")
    if len(no_ans_pool) < n_no_ans:
        raise ValueError(f"Không đủ mẫu không có đáp án: có {len(no_ans_pool)}, cần {n_no_ans}")

    selected = has_ans_pool[:n_has_ans] + no_ans_pool[:n_no_ans]
    rng.shuffle(selected)
    return selected


def format_context_string(
    retrieved_items: list[dict[str, Any]],
    corpus_map: dict[str, dict[str, Any]] | None = None,
) -> str:
    """Tạo chuỗi ngữ cảnh hiển thị có đánh số [1]..[k]."""
    if not retrieved_items:
        return ""

    lines: list[str] = []
    for idx, hit in enumerate(retrieved_items, start=1):
        pid = hit.get("pid", "")
        passage_text = hit.get("text", "")
        passage_title = hit.get("title", "")

        if (not passage_text) and corpus_map and pid in corpus_map:
            p_obj = corpus_map[pid]
            passage_text = p_obj.get("text", "")
            passage_title = p_obj.get("title", "")

        title_part = f"({passage_title}) " if passage_title else ""
        lines.append(f"[{idx}] {title_part}{passage_text.strip()}")

    return "\n\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tạo batch gán nhãn ảo giác mù (Blind Annotation)."
    )
    parser.add_argument(
        "--exps",
        nargs="+",
        default=["E3.1", "E3.2"],
        help="Danh sách các exp_id cần gom mẫu (ví dụ: E3.1 E3.2 E3.5 hoặc E3.1 E3.4 E5.1).",
    )
    parser.add_argument(
        "--pred-dir",
        type=str,
        default="outputs/rag",
        help="Thư mục chứa các file dự đoán outputs/rag/<exp_id>/test.jsonl.",
    )
    parser.add_argument(
        "--references",
        type=str,
        default="data/processed/viquad/test.jsonl",
        help="Đường dẫn file tham chiếu gốc (schema 3.1).",
    )
    parser.add_argument(
        "--subset-file",
        type=str,
        default="configs/rag/subsets/test1000_qids.txt",
        help="Đường dẫn file danh sách QID test1000.",
    )
    parser.add_argument(
        "--corpus",
        type=str,
        default="data/processed/corpus/viquad_corpus.jsonl",
        help="Đường dẫn file corpus để nạp nội dung đoạn nếu cần.",
    )
    parser.add_argument(
        "--n-has-ans", type=int, default=40, help="Số lượng câu có đáp án (mặc định 40)."
    )
    parser.add_argument(
        "--n-no-ans", type=int, default=20, help="Số lượng câu không có đáp án (mặc định 20)."
    )
    parser.add_argument(
        "--shared", type=int, default=50, help="Số lượng mẫu chung cả 3 người cùng gán."
    )
    parser.add_argument(
        "--batch-name", type=str, default="batch1", help="Tên batch gán nhãn (ví dụ batch1)."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="results/hallucination/annotations",
        help="Thư mục xuất file gán nhãn.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seed ngẫu nhiên.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    ref_path = Path(args.references)
    if not ref_path.is_absolute():
        ref_path = _ROOT_DIR / ref_path

    if not ref_path.exists():
        # Fallback thử kiểm tra samples nếu chưa có processed
        sample_path = _ROOT_DIR / "data/samples/viquad_sample.jsonl"
        if sample_path.exists():
            print(f"[sample_for_annotation] Không tìm thấy {ref_path}, fallback dùng {sample_path}")
            ref_path = sample_path
        else:
            raise FileNotFoundError(f"Không tìm thấy file tham chiếu tại: {ref_path}")

    references = read_jsonl(ref_path)
    ref_map = {r["qid"]: r for r in references}

    # Đọc subset QIDs nếu có
    subset_qids: set[str] | None = None
    sub_path = Path(args.subset_file)
    if not sub_path.is_absolute():
        sub_path = _ROOT_DIR / sub_path
    if sub_path.exists():
        with sub_path.open(encoding="utf-8") as f:
            subset_qids = {line.strip() for line in f if line.strip()}
        print(f"[sample_for_annotation] Nạp {len(subset_qids)} QIDs từ subset {sub_path}")

    # 1. Chọn 60 câu hỏi
    n_has = args.n_has_ans
    n_no = args.n_no_ans
    # Điều chỉnh nếu pool nhỏ hơn yêu cầu (ví dụ khi chạy test trên sample)
    selected_qids = select_sample_qids(
        references=references,
        subset_qids=subset_qids,
        n_has_ans=min(n_has, len([r for r in references if not r.get("is_impossible", False)])),
        n_no_ans=min(n_no, len([r for r in references if r.get("is_impossible", False)])),
        seed=args.seed,
    )

    # Lưu 60 qid vào sample_qids.txt
    hallu_dir = _ROOT_DIR / "results/hallucination"
    hallu_dir.mkdir(parents=True, exist_ok=True)
    sample_qids_file = hallu_dir / "sample_qids.txt"
    with sample_qids_file.open("w", encoding="utf-8") as f:
        for qid in selected_qids:
            f.write(f"{qid}\n")
    print(f"[sample_for_annotation] Đã lưu {len(selected_qids)} QIDs vào {sample_qids_file}")

    # 2. Nạp corpus nếu có
    corpus_map: dict[str, dict[str, Any]] = {}
    corp_path = Path(args.corpus)
    if not corp_path.is_absolute():
        corp_path = _ROOT_DIR / corp_path
    if corp_path.exists():
        for r in read_jsonl(corp_path):
            if "pid" in r:
                corpus_map[r["pid"]] = r

    # 3. Gom các câu trả lời từ từng điều kiện (exp_id)
    pred_dir = Path(args.pred_dir)
    if not pred_dir.is_absolute():
        pred_dir = _ROOT_DIR / pred_dir

    raw_candidates: list[dict[str, Any]] = []

    for exp_id in args.exps:
        pred_file = pred_dir / exp_id / "test.jsonl"
        # Thử val.jsonl nếu test.jsonl không có
        if not pred_file.exists():
            pred_file = pred_dir / exp_id / "val.jsonl"

        preds_by_qid: dict[str, dict[str, Any]] = {}
        if pred_file.exists():
            for p in read_jsonl(pred_file):
                preds_by_qid[p["qid"]] = p
            print(
                f"[sample_for_annotation] Đã nạp {len(preds_by_qid)} dự đoán từ {pred_file} (exp={exp_id})"  # noqa: E501 (giu nguyen chuoi prompt/log)
            )
        else:
            print(
                f"[CẢNH BÁO] Không tìm thấy {pred_file}. Tạo placeholder giả lập cho exp={exp_id}"
            )

        for qid in selected_qids:
            ref = ref_map.get(qid, {})
            q_text = ref.get("question", "")
            raw_answers = (ref.get("answers") or {}).get("text") or []
            gold_str = " | ".join(raw_answers) if raw_answers else ""
            is_impossible = ref.get("is_impossible", False)

            pred_record = preds_by_qid.get(qid)
            if pred_record:
                answer = pred_record.get("answer", "")
                if not answer and pred_record.get("abstained"):
                    answer = "[Mô hình từ chối trả lời: Không tìm thấy thông tin trong tài liệu]"
                retrieved = pred_record.get("retrieved", [])
                context_str = format_context_string(retrieved, corpus_map)
            else:
                answer = f"Placeholder answer for {qid} in {exp_id}"
                context_str = ""

            raw_candidates.append(
                {
                    "qid": qid,
                    "exp_id": exp_id,
                    "condition": exp_id,
                    "is_impossible": is_impossible,
                    "question": q_text,
                    "gold_answer": gold_str,
                    "context": context_str,
                    "answer": answer,
                }
            )

    total_samples = len(raw_candidates)
    print(
        f"[sample_for_annotation] Tổng cộng {total_samples} mẫu đánh giá ({len(selected_qids)} câu × {len(args.exps)} điều kiện)."  # noqa: E501 (giu nguyen chuoi prompt/log)
    )

    # 4. Xáo trộn toàn bộ mẫu (Blind shuffling)
    rng = random.Random(args.seed)
    rng.shuffle(raw_candidates)

    # Đánh mã sample_id: s0001, s0002...
    annotated_items: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_candidates, start=1):
        item["sample_id"] = f"s{idx:04d}"
        annotated_items.append(item)

    # 5. Phân chia mẫu chung và mẫu riêng cho 3 thành viên
    shared_n = min(args.shared, total_samples)
    shared_samples = annotated_items[:shared_n]
    individual_samples = annotated_items[shared_n:]

    annotators = ["tv1", "tv2", "tv3"]
    annotator_assignments: dict[str, list[dict[str, Any]]] = {
        ann: list(shared_samples) for ann in annotators
    }

    # Chia đều phần còn lại
    for idx, item in enumerate(individual_samples):
        assigned_ann = annotators[idx % len(annotators)]
        annotator_assignments[assigned_ann].append(item)

    # Xáo trộn lại thứ tự trong file của mỗi người để tránh lộ vị trí các mẫu chung
    for ann in annotators:
        rng.shuffle(annotator_assignments[ann])

    # 6. Xuất file gán nhãn mù cho từng người (CSV chuẩn RFC 4180)
    out_dir = Path(args.output_dir)
    if not out_dir.is_absolute():
        out_dir = _ROOT_DIR / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_fields = ["sample_id", "question", "gold_answer", "context", "answer", "label", "note"]

    for ann in annotators:
        file_path = out_dir / f"{args.batch_name}_{ann}.csv"
        with file_path.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writeheader()
            for item in annotator_assignments[ann]:
                writer.writerow(
                    {
                        "sample_id": item["sample_id"],
                        "question": item["question"],
                        "gold_answer": item["gold_answer"],
                        "context": item["context"],
                        "answer": item["answer"],
                        "label": "",
                        "note": "",
                    }
                )
        print(
            f"[sample_for_annotation] Đã xuất {len(annotator_assignments[ann])} mẫu cho {ann} tại: {file_path}"  # noqa: E501 (giu nguyen chuoi prompt/log)
        )

    # 7. Xuất file khóa (Key file)
    key_fields = ["sample_id", "qid", "exp_id", "condition", "is_impossible", "is_shared"]
    shared_set = {s["sample_id"] for s in shared_samples}
    key_path = out_dir / f"key_{args.batch_name}.csv"
    with key_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=key_fields)
        writer.writeheader()
        for item in annotated_items:
            writer.writerow(
                {
                    "sample_id": item["sample_id"],
                    "qid": item["qid"],
                    "exp_id": item["exp_id"],
                    "condition": item["condition"],
                    "is_impossible": item["is_impossible"],
                    "is_shared": item["sample_id"] in shared_set,
                }
            )
    print(f"[sample_for_annotation] Đã lưu file khóa tại: {key_path}")
    print("\n[HOÀN THÀNH] Batch gán nhãn ảo giác đã sẵn sàng!")


if __name__ == "__main__":
    main()
