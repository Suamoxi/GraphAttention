"""CPU-only collection behavior on a failed or incomplete evaluation."""
import json
from zipfile import ZipFile

from scripts.collect_m47_10_analysis import collect


def test_partial_evaluation_and_training_collection(tmp_path, monkeypatch):
    root = tmp_path/"campaign"
    train = root/"a1"/"train_s42"
    train.mkdir(parents=True)
    (train/"history.csv").write_text("epoch,loss\n0,1.0\n")
    (train/"epoch_0060.pt").write_bytes(b"must not upload")
    job = root/"evaluations"/"job_123"
    job.mkdir(parents=True)
    (job/"submission.json").write_text(json.dumps({"epoch":60,"scope":"anchor"}))
    case = job/"a2"/"Re54_Ma0.2"
    case.mkdir(parents=True)
    (case/"status.json").write_text(json.dumps({"status":"failed","error":"test"}))
    monkeypatch.setattr("scripts.collect_m47_10_analysis.command",lambda *a: {"returncode":0})
    archive = collect(root,"123",logs=tmp_path)
    with ZipFile(archive) as z:
        names = z.namelist()
        assert any(n.endswith("training/a1/history.csv") for n in names)
        assert not any(n.endswith(".pt") for n in names)
        manifest = json.loads(z.read(next(n for n in names if n.endswith("collection_manifest.json"))))
        assert "evaluation/a1/Re54_Ma0.2/result.json" in manifest["missing"]
        report = json.loads(z.read(next(n for n in names if n.endswith("comparison.json"))))
        assert report["status"] == "partial_or_review_required"


def test_training_job_logs_collected_without_checkpoint(tmp_path, monkeypatch):
    from zipfile import ZipFile
    root = tmp_path / "campaign"
    train = root / "a3" / "train_s42"
    train.mkdir(parents=True)
    (train / "history.csv").write_text("epoch,loss\n149,0.2\n")
    (train / "epoch_0150.pt").write_bytes(b"exclude")
    (tmp_path / "m47_10_a3_123.out").write_text("completed")
    monkeypatch.setattr("scripts.collect_m47_10_analysis.command", lambda *a: {"returncode":0})
    archive = collect(root, None, training_jobs=("123",), logs=tmp_path)
    with ZipFile(archive) as z:
        names = z.namelist()
        assert any(n.endswith("slurm/m47_10_a3_123.out") for n in names)
        assert not any(n.endswith(".pt") for n in names)
        manifest = json.loads(z.read(next(n for n in names if n.endswith("collection_manifest.json"))))
        assert manifest["training_job_ids"] == ["123"]
        assert "slurm/missing_job_123.err" in manifest["missing"]
