"""Collect an A1-A3 validation array, or the three training histories, in one ZIP."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.collect_m47_11_analysis import command, RUNS
from scripts.m47_10_compare import ARMS, A3_PROGRESS_EPOCHS, expected_cases, write_comparison

DEFAULT_ROOT = RUNS/"m47_10_relative_periodic"


def collect(root: Path, job_id: str | None, *, epoch: int | None = None,
            scope: str | None = None, logs: Path = RUNS,
            training_jobs: tuple[str, ...] = ()) -> Path:
    requested = {}
    comparison_error = None
    for train_id in training_jobs:
        if not train_id.isascii() or not train_id.isdigit():
            raise ValueError("use numeric Slurm training job IDs")
        for ext in ("out", "err"):
            # Each supplied job ID belongs to one named preflight/training stage.
            found = sorted(logs.glob(f"m47_10_*_{train_id}.{ext}"))
            if found:
                for path in found:
                    requested[f"slurm/{path.name}"] = path
            else:
                requested[f"slurm/missing_job_{train_id}.{ext}"] = logs/f"m47_10_missing_{train_id}.{ext}"
    if job_id is not None:
        if not job_id.isascii() or not job_id.isdigit():
            raise ValueError("use a numeric evaluation array job ID")
        directory = root/"evaluations"/f"job_{job_id}"
        if not directory.is_dir():
            raise FileNotFoundError(directory)
        meta = directory/"submission.json"
        if meta.is_file():
            submission = json.loads(meta.read_text())
            epoch,scope = submission["epoch"],submission["scope"]
        elif epoch is None or scope is None:
            raise ValueError("missing submission.json; supply --epoch and --scope")
        cases = expected_cases(scope)
        try:
            write_comparison(directory,epoch,scope)
        except Exception as exc:
            comparison_error = repr(exc)
        for name in ("submission.json","comparison.json","comparison.csv"):
            requested[f"evaluation/{name}"] = directory/name
        groups = ([f"e{e:04d}/a3" for e in A3_PROGRESS_EPOCHS]
                  if scope == "a3_progress" else list(ARMS))
        for ai,group in enumerate(groups):
            for ci,case in enumerate(cases):
                label = case.replace("/","_")
                path = directory/group/label
                for name in ("status.json","result.json",*(f"replicate_{j:04d}.json" for j in range(4))):
                    requested[f"evaluation/{group}/{label}/{name}"] = path/name
                for ext in ("out","err"):
                    filename = f"m47_10_eval_{job_id}_{ai*len(cases)+ci}.{ext}"
                    requested[f"slurm/{filename}"] = logs/filename
    # Always include the training curves and frozen provenance for all arms.
    for arm in ARMS:
        train = root/arm/"train_s42"
        for name in ("history.csv","history.json","run_signature.json","split.json",
                     "summary.json","m47_10_resume_audit.json","stationarity_policy.json",
                     "physical_reference_audit.json"):
            requested[f"training/{arm}/{name}"] = train/name
        for ref in sorted(train.glob("ref_*.yaml")):
            requested[f"training/{arm}/{ref.name}"] = ref
    for name in ("mesh.json","gpu.json","ready.json"):
        requested[f"preflight/{name}"] = root/"preflight"/name
    out = root/"analysis_bundles"
    out.mkdir(parents=True,exist_ok=True)
    now = datetime.now(timezone.utc)
    tag = f"eval_job_{job_id}" if job_id else (f"training_job_{training_jobs[-1]}" if training_jobs else "training")
    name = f"m47_10_{tag}_{now:%Y%m%dT%H%M%S%fZ}"
    archive = out/f"{name}.zip"
    included,missing = [],[]
    repo = Path(__file__).resolve().parents[1]
    manifest = {"protocol":"m47_10_analysis_bundle_v1","job_id":job_id,"epoch":epoch,
                "scope":scope,"collected_at_utc":now.isoformat(),
                "training_job_ids":list(training_jobs),
                "collector_git":command("git","-C",str(repo),"rev-parse","HEAD"),
                "collector_git_status":command("git","-C",str(repo),"status","--short"),
                "slurm_accounting":(
                    {"source":"slurm_host","stdout":os.environ["M47_HOST_SACCT"]}
                    if "M47_HOST_SACCT" in os.environ else
                    command("sacct","-j",",".join(([job_id] if job_id else [])+list(training_jobs)),
                            "--format=JobID,JobName,State,ExitCode,Elapsed,Timelimit,NodeList,MaxRSS",
                            "--parsable2") if job_id or training_jobs else None),
                "included":included,"missing":missing,"comparison_error":comparison_error,
                "excluded":"Raw fields, .pt checkpoints, training tensor dumps, compilation caches. Optional missing training summaries/audits are normal for interrupted runs."}
    with NamedTemporaryFile(dir=out,suffix=".zip.tmp",delete=False) as handle:
        temp = Path(handle.name)
    try:
        with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
            for relative,source in requested.items():
                if not source.is_file():
                    missing.append(relative)
                    continue
                z.write(source,arcname=f"{name}/{relative}")
                included.append(relative)
            if not included:
                raise RuntimeError("no analysis artifacts found")
            z.writestr(f"{name}/collection_manifest.json",json.dumps(manifest,indent=2)+"\n")
        temp.replace(archive)
    finally:
        temp.unlink(missing_ok=True)
    print(f"Included {len(included)} files; missing {len(missing)}.")
    if comparison_error:
        print("Comparison needs review:",comparison_error)
    print(f"Upload: {archive}")
    return archive


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job_id",nargs="?",help="Evaluation array job ID; omit to collect training only")
    p.add_argument("--root",type=Path,default=Path(os.environ.get("M47_10_ROOT",str(DEFAULT_ROOT))))
    p.add_argument("--epoch",type=int,choices=(60,100,200))
    p.add_argument("--scope",choices=("anchor","all","a3_progress"))
    p.add_argument("--training-jobs",nargs="+",default=(),help="Include Slurm logs/accounting for continuation stages")
    args = p.parse_args()
    collect(args.root,args.job_id,epoch=args.epoch,scope=args.scope,training_jobs=tuple(args.training_jobs))


if __name__ == "__main__":
    main()
