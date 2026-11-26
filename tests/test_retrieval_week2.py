import pytest

from viqa.retrieval.week2 import select_best


def test_selection_uses_val_then_mrr_tiebreak():
    def result(recall, mrr):
        return {"split": "val", "metrics": {"recall@10": recall, "mrr@10": mrr}}

    candidates = [result(90, 80), result(91, 70), result(91, 75)]
    assert select_best(candidates) is candidates[2]
    with pytest.raises(ValueError, match="val"):
        select_best([{**candidates[0], "split": "test"}])


def test_week2_freezes_dense_and_alpha_before_test(monkeypatch, tmp_path):
    import shutil
    from pathlib import Path

    from viqa.common.config import load_config
    from viqa.common.io import write_json
    from viqa.retrieval import week2

    shutil.copytree(Path("configs"), tmp_path / "configs")
    monkeypatch.setattr(week2, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(week2, "resolve", lambda path: tmp_path / path)
    evaluations = []

    def fake_run(command, **kwargs):
        config_path = command[command.index("--config") + 1]
        cfg = load_config(tmp_path / config_path)
        if "--split" not in command:
            return
        split = command[command.index("--split") + 1]
        evaluations.append((cfg["exp_id"], split))
        score = {"E2.4": 80, "E2.5": 90, "E2.6": 85}.get(cfg["exp_id"], 70)
        if "hybrid" in cfg:
            assert cfg["hybrid"]["components"][1].endswith("dense_bge_m3.yaml")
            if cfg["hybrid"]["alpha"] == 0.7:
                score = 95
            if split == "test" and cfg["hybrid"]["method"] == "weighted":
                assert cfg["hybrid"]["alpha"] == 0.7
        suffix = "" if split == "val" else "_test"
        write_json(
            {
                "exp_id": cfg["exp_id"],
                "config_path": config_path,
                "split": split,
                "metrics": {"recall@10": score, "mrr@10": score},
            },
            tmp_path / f"results/retrieval/{cfg['exp_id']}{suffix}.json",
        )

    monkeypatch.setattr(week2.subprocess, "run", fake_run)
    week2.run_week2()
    assert evaluations[:3] == [("E2.4", "val"), ("E2.5", "val"), ("E2.6", "val")]
    assert not any("alpha" in exp_id and split == "test" for exp_id, split in evaluations)
