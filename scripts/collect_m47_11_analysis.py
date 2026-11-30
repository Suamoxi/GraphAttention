"""Collect the M47.11 analysis inputs into a compact scratch-only ZIP."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

MODES = (
    "baseline", "device", "cached", "baseline_no_checkpoint",
    "cached_no_checkpoint", "baseline_repeat",
)
RUNS = Path("/scratch/coop/theret/GraphAttention_runs")


def command(*args):
    try:
        result = subprocess.run(args, capture_output=True, text=True,
                                timeout=20, check=False)
        return {"returncode": result.returncode, "stdout": result.stdout,
                "stderr": result.stderr}
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"error": str(exc)}


def collect(job_id: str, root: Path, logs: Path = RUNS) -> Path:
    if not job_id.isascii() or not job_id.isdigit():
        raise ValueError("use the numeric Slurm job ID")
    run = root / f"job_{job_id}"
    if not run.is_dir():
        raise FileNotFoundError(run)
    output = root / "analysis_bundles"
    output.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc)
    name = f"m47_11_job_{job_id}_{now:%Y%m%dT%H%M%S%fZ}"
    archive = output / f"{name}.zip"
    requested = {"summary.json": run / "summary.json"}
    for mode in MODES:
        requested[f"{mode}/report.json"] = run / mode / "report.json"
        requested[f"logs/{mode}.log"] = run / f"{mode}.log"
    for extension in ("out", "err"):
        filename = f"m47_11_runtime_{job_id}.{extension}"
        requested[f"slurm/{filename}"] = logs / filename

    # Collect even failed/incomplete jobs. Missing evidence is explicit.
    included = []
    missing = []
    repo = Path(__file__).resolve().parents[1]
    manifest = {
        "protocol": "m47_11_analysis_bundle_v1",
        "job_id": job_id,
        "collected_at_utc": now.isoformat(),
        "source_directory": str(run),
        "collector_git": command("git", "-C", str(repo), "rev-parse", "HEAD"),
        "collector_git_status": command("git", "-C", str(repo), "status", "--short"),
        "slurm_accounting": command(
            "sacct", "-j", job_id,
            "--format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList,MaxRSS",
            "--parsable2",
        ),
        "included": included,
        "missing": missing,
        "excluded": "audit_step_*.pt, model checkpoints, raw CFD fields, compilation caches",
        "warning": "Collection may be partial; prefer collecting after the job is terminal. "
                   "Execution provenance is in benchmark reports, not the collector Git SHA.",
    }
    with NamedTemporaryFile(dir=output, suffix=".zip.tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        with ZipFile(temp, "w", compression=ZIP_DEFLATED, compresslevel=6) as z:
            for relative, source in requested.items():
                if not source.is_file():
                    missing.append(relative)
                    continue
                z.write(source, arcname=f"{name}/{relative}")
                included.append(relative)
            z.writestr(f"{name}/collection_manifest.json",
                       json.dumps(manifest, indent=2) + "\n")
        if not included:
            raise RuntimeError("no analysis artifacts found")
        temp.replace(archive)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Included {len(included)} files; missing {len(missing)}.")
    if missing:
        print("Missing: " + ", ".join(missing))
    print(f"Upload: {archive}")
    return archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job_id", help="Numeric Slurm job ID")
    parser.add_argument("--root", type=Path, default=Path(
        os.environ.get("M47_11_ROOT", str(RUNS / "m47_11_runtime"))))
    args = parser.parse_args()
    collect(args.job_id, args.root)


if __name__ == "__main__":
    main()
