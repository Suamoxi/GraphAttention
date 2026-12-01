"""Collect both M47.12 investigations; raw states and checkpoints stay on scratch."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.collect_m47_11_analysis import command, RUNS
from scripts.m47_10_compare import CASES, read_row, matching_error

ROOT=RUNS/"m47_12"
MODES=("baseline","fp32_small_off","fp32_selective","bf16_all",
       "bf16_selective","bf16_no_checkpoint","baseline_repeat")


def compare_generation(directory):
    rows, comparisons, failures=[],{},[]
    for case in CASES:
        case_dir=case.replace("/","_")
        results={}
        for mode in ("full","patch"):
            path=directory/mode/case_dir/"result.json"
            if not path.is_file():
                failures.append({"case":case,"mode":mode,"status":"missing"})
                continue
            result=json.loads(path.read_text())
            if (result.get("status"),result.get("arm"),result.get("case"),result.get("epoch"),
                result.get("training_support")) != ("complete","a3",case,100,
                                                  "full_mesh" if mode=="full" else "partitioned"):
                failures.append({"case":case,"mode":mode,"status":"unexpected metadata"})
                continue
            if mode=="patch" and result.get("partition_protocol")!="m47_12_partition_scratch_v2":
                failures.append({"case":case,"mode":mode,"status":"unexpected partition protocol"})
                continue
            results[mode]=result
            rows.append({"training_support":mode,**read_row(result)})
        if len(results)!=2:
            continue
        a,b=results["full"],results["patch"]
        differences=matching_error(a,b)
        if a["training_signature_sha256"]!=b["training_signature_sha256"]:
            differences.append("parent signature")
        if a["evaluated_checkpoint_signature_sha256"]==b["evaluated_checkpoint_signature_sha256"]:
            differences.append("expected independent checkpoint signatures")
        ra,rb=read_row(a),read_row(b)
        metric_delta={}
        if not differences:
            for k,v in ra.items():
                if k.startswith(("gen_","relative_","pdf_")) or k=="tke_ratio":
                    u=rb.get(k)
                    if isinstance(v,(int,float)) and isinstance(u,(int,float)):
                        metric_delta[k]=u-v
        comparisons[case]={"matched":not differences,"errors":differences,
                           "patch_minus_full":metric_delta}
    return {"protocol":"m47_12_full_mesh_generation_comparison_v1",
            "status":"complete" if not failures and len(comparisons)==6 and all(v["matched"] for v in comparisons.values())
                     else "partial_or_review_required",
            "rows":rows,"cases":comparisons,"failures":failures,
            "warning":"One seed, four realizations per case. Validity counts and full distributions matter; no test-split access."}


def collect(root,runtime_id,train_id,eval_id,extra_jobs=()):
    for job in (train_id,eval_id,*extra_jobs,*(() if runtime_id=="none" else (runtime_id,))):
        if not job.isascii() or not job.isdigit():
            raise ValueError("use numeric Slurm job IDs")
    runtime=root/"runtime"/f"job_{runtime_id}"
    part=root/"partition_scratch"/f"job_{train_id}"
    ev=part/"evaluations"/f"job_{eval_id}"
    requested={}
    if runtime_id!="none":
        requested.update({"runtime/summary.json":runtime/"summary.json",
                          "runtime/operator_profile/report.json":runtime/"operator_profile"/"report.json",
                          "runtime/profile.log":runtime/"profile.log"})
        for mode in MODES:
            requested[f"runtime/{mode}/report.json"]=runtime/mode/"report.json"
            requested[f"runtime/{mode}.log"]=runtime/f"{mode}.log"
    for name in ("partition_manifest.json","status.json","parity.json","history.json",
                 "summary.json","full_mesh_control_history.json","full_mesh_reference_signature.json",
                 "rng_alignment_0050.json","rng_alignment_0100.json"):
        requested[f"partition/{name}"]=part/name
    requested["submission.txt"]=root/"submissions"/f"job_{train_id}.txt"
    for mode in ("full","patch"):
        for case in CASES:
            label=case.replace("/","_")
            for name in ("result.json","status.json",*(f"replicate_{i:04d}.json" for i in range(4))):
                requested[f"generation/{mode}/{label}/{name}"]=ev/mode/label/name
    job_logs=[(train_id,"m47_12_partition"),*((j,"m47_12_partition") for j in extra_jobs)]
    if runtime_id!="none":
        job_logs.append((runtime_id,"m47_12_runtime"))
    for job,prefix in job_logs:
        for ext in ("out","err"):
            name=f"{prefix}_{job}.{ext}"
            requested[f"slurm/{name}"]=RUNS/name
    for index in range(12):
        for ext in ("out","err"):
            name=f"m47_12_eval_{eval_id}_{index}.{ext}"
            requested[f"slurm/{name}"]=RUNS/name
    try:
        comparison=compare_generation(ev)
    except Exception as exc:
        comparison={"status":"comparison_failed","error":repr(exc)}
    out=root/"analysis_bundles"
    out.mkdir(parents=True,exist_ok=True)
    now=datetime.now(timezone.utc)
    name=f"m47_12_train_{train_id}_eval_{eval_id}_{now:%Y%m%dT%H%M%S%fZ}"
    dest=out/f"{name}.zip"
    included,missing=[],[]
    manifest={"protocol":"m47_12_analysis_bundle_v1","runtime_job":runtime_id,"partition_job":train_id,
              "evaluation_job":eval_id,"additional_training_jobs":list(extra_jobs),
              "collector_revision":command("git","rev-parse","HEAD"),
              "slurm_host_accounting":os.environ.get("M47_HOST_SACCT"),
              "included":included,"missing":missing,
              "excluded":"Raw generated fields, model checkpoints, optimizer states, profiler traces and audit tensors."}
    with NamedTemporaryFile(dir=out,suffix=".zip.tmp",delete=False) as h:
        tmp=Path(h.name)
    try:
        with ZipFile(tmp,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
            for relative,path in requested.items():
                if path.is_file():
                    z.write(path,arcname=f"{name}/{relative}")
                    included.append(relative)
                else:
                    missing.append(relative)
            z.writestr(f"{name}/generation/comparison.json",json.dumps(comparison,indent=2,allow_nan=False)+"\n")
            z.writestr(f"{name}/collection_manifest.json",json.dumps(manifest,indent=2)+"\n")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"Included {len(included)} files; missing {len(missing)}")
    print(f"Upload: {dest}")
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runtime_id")
    p.add_argument("train_id")
    p.add_argument("eval_id")
    p.add_argument("--training-resume-jobs",nargs="*",default=[])
    p.add_argument("--root",type=Path,default=Path(os.environ.get("M47_12_ROOT",str(ROOT))))
    args=p.parse_args()
    collect(args.root,args.runtime_id,args.train_id,args.eval_id,args.training_resume_jobs)


if __name__=="__main__":
    main()
