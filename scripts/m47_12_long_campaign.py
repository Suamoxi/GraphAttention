"""Plan, evaluate, and collect the M47 A3/P1 continuation without changing training."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZipFile

from scripts.m47_10_compare import CASES, read_row, matching_error

RUNS = Path("/scratch/coop/theret/GraphAttention_runs")
ROOT = RUNS/"m47_12"
FULL = RUNS/"m47_10_relative_periodic/a3/train_s42"
EPOCHS = (200, 250, 300)


def atomic_json(path, value):
    temp = path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(value,indent=2,allow_nan=False)+"\n")
    temp.replace(path)


def cumulative_hours(directory):
    history = json.loads((directory/"history.json").read_text())["epochs"]
    if len(history) < 300:
        raise RuntimeError(f"training history incomplete: {directory}")
    hours, total = {}, 0.
    for index,row in enumerate(history[:300]):
        seconds = float(row["epoch_wall_seconds"])
        if row["epoch"] != index or not math.isfinite(seconds) or seconds <= 0:
            raise RuntimeError("invalid epoch history")
        total += seconds/3600.
        hours[index+1] = total
    return hours


def nearest_milestone(hours, target, available):
    candidates = sorted(set(available))
    if not candidates or target < hours[candidates[0]] or target > hours[candidates[-1]]:
        raise ValueError("requested GPU time outside available full-mesh history")
    return min(candidates,key=lambda e:(abs(hours[e]-target),e))


def plan(args):
    full,patch = cumulative_hours(args.train_dir),cumulative_hours(args.partition_dir)
    entries,pairs=[],[]
    def add(mode,epoch,label):
        directory=args.train_dir if mode=="full" else args.partition_dir
        if not (directory/f"epoch_{epoch:04d}.pt").is_file():
            raise FileNotFoundError(directory/f"epoch_{epoch:04d}.pt")
        hours=full if mode=="full" else patch
        entries.append({"label":label,"mode":mode,"epoch":epoch,"gpu_hours":hours[epoch]})
    for epoch in EPOCHS:
        add("full",epoch,f"full_e{epoch:04d}")
        add("patch",epoch,f"patch_e{epoch:04d}")
        pairs.append({"label":f"equal_epoch_{epoch}","kind":"equal_epoch",
                      "full":f"full_e{epoch:04d}","patch":f"patch_e{epoch:04d}"})
    available=[e for e in range(10,301,10) if (args.train_dir/f"epoch_{e:04d}.pt").is_file()]
    for epoch in (200,300):
        matched=nearest_milestone(full,patch[epoch],available)
        label=f"time_match_p{epoch:04d}"
        add("full",matched,label)
        pairs.append({"label":f"equal_time_p{epoch}","kind":"nearest_gpu_time",
                      "full":label,"patch":f"patch_e{epoch:04d}"})
    lookup={r["label"]:r for r in entries}
    for pair in pairs:
        a,b=lookup[pair["full"]],lookup[pair["patch"]]
        pair.update(full_epoch=a["epoch"],patch_epoch=b["epoch"],
                    full_gpu_hours=a["gpu_hours"],patch_gpu_hours=b["gpu_hours"],
                    time_difference_hours=a["gpu_hours"]-b["gpu_hours"],
                    relative_time_difference=(a["gpu_hours"]-b["gpu_hours"])/b["gpu_hours"])
    data={"protocol":"m47_12_long_comparison_v1","entries":entries,"pairs":pairs,
          "cases":list(CASES),"samples":4,"steps":50,
          "time_definition":"sum of recorded epoch wall seconds including validation; excludes queue, startup, checkpoint I/O outside epoch timer and lost work"}
    atomic_json(args.campaign_dir/"plan.json",data)
    print(json.dumps(data,indent=2),flush=True)


def evaluate_entry(args):
    from scripts.m47_10_evaluate import run
    data=json.loads((args.campaign_dir/"plan.json").read_text())
    i=args.task_index
    if not 0 <= i < len(data["entries"])*len(CASES):
        raise ValueError("invalid evaluation task index")
    entry=data["entries"][i//len(CASES)]
    case=CASES[i%len(CASES)]
    out=args.campaign_dir/"generation"/entry["label"]/case.replace("/","_")
    run(argparse.Namespace(repo=args.repo,train_dir=args.train_dir,arm="a3",case=case,
        epoch=entry["epoch"],partition_dir=args.partition_dir if entry["mode"]=="patch" else None,
        output_dir=out,archive_root=args.archive_root,reference_dir=args.reference_dir,
        samples=data["samples"],steps=data["steps"],store_fields=True))


def comparison(directory,data):
    results,rows,failures={},[],[]
    for entry in data["entries"]:
        label=entry["label"]
        results[label]={}
        for case in CASES:
            path=directory/"generation"/label/case.replace("/","_")/"result.json"
            if not path.is_file():
                failures.append({"entry":label,"case":case,"error":"missing result"})
                continue
            r=json.loads(path.read_text())
            expected="full_mesh" if entry["mode"]=="full" else "partitioned"
            if (r.get("status"),r.get("case"),r.get("epoch"),r.get("training_support"),r.get("arm")) != (
                    "complete",case,entry["epoch"],expected,"a3"):
                failures.append({"entry":label,"case":case,"error":"unexpected metadata"})
                continue
            results[label][case]=r
            row={**entry,**read_row(r)}
            rs,gs=r["reference"]["spectral"],r["generated"]["spectral"]
            for name in ("total","longitudinal","transverse"):
                key="E_"+name+"_m3_per_s2"
                row[name+"_spectral_energy_ratio"]=(sum(gs[key])/sum(rs[key])
                    if rs is not None and gs is not None and sum(rs[key])!=0 else None)
            rows.append(row)
        signatures={(r["evaluated_checkpoint_signature_sha256"],r["checkpoint_sha256"])
                    for r in results[label].values()}
        if len(signatures)>1:
            failures.append({"entry":label,"error":"inconsistent checkpoint across cases"})
            results[label]={}
    pairs={}
    for pair in data["pairs"]:
        by_case={}
        for case in CASES:
            a=results[pair["full"]].get(case)
            b=results[pair["patch"]].get(case)
            if a is None or b is None:
                by_case[case]={"matched":False,"errors":["missing result"]}
                continue
            errors=matching_error(a,b,match_epoch=(pair["kind"]=="equal_epoch"))
            if a["training_signature_sha256"]!=b["training_signature_sha256"]:
                errors.append("original A3 training signature")
            if a["evaluated_checkpoint_signature_sha256"]==b["evaluated_checkpoint_signature_sha256"]:
                errors.append("expected separate full/partition checkpoint signatures")
            ra,rb=read_row(a),read_row(b)
            delta={}
            paired=[]
            if not errors:
                for k,v in ra.items():
                    u=rb.get(k)
                    if (k.startswith(("gen_","relative_","pdf_")) or k=="tke_ratio") and isinstance(v,(int,float)) and isinstance(u,(int,float)):
                        delta[k]=u-v
                for x,y in zip(a["generated_per_snapshot"],b["generated_per_snapshot"],strict=True):
                    sample={"key":x["key"]}
                    for label,key in (("longitudinal_fraction","longitudinal_energy_fraction_integrated"),
                                      ("cross_cancellation","cross_cancellation_integrated")):
                        fx=x["spectral"][key] if x.get("spectral") else None
                        fy=y["spectral"][key] if y.get("spectral") else None
                        sample[label+"_delta"]=fy-fx if fx is not None and fy is not None else None
                    xk,yk=x.get("tke_m2_s2"),y.get("tke_m2_s2")
                    sample["tke_delta"]=yk-xk if xk is not None and yk is not None else None
                    paired.append(sample)
            by_case[case]={"matched":not errors,"errors":errors,"patch_minus_full":delta,"paired_draws":paired}
        pairs[pair["label"]]={**pair,"cases":by_case}
    complete=not failures and all(r["matched"] for p in pairs.values() for r in p["cases"].values())
    return {"protocol":"m47_12_long_comparison_v1","status":"complete" if complete else "partial_or_review_required",
            "rows":rows,"pairs":pairs,"failures":failures,
            "warning":"One training seed; four draws per case; validation only. Nearest time matching is approximate, not identical GPU-hour exposure."}


def collect(args):
    root=args.campaign_dir
    requested={}
    def request(label,path):
        requested[label]=path
    request("submission.txt",root/"submission.txt")
    if args.phase=="collect":
        for directory,label,names in (
            (args.train_dir,"training/full",("history.json","history.csv","summary.json","run_signature.json","split.json","m47_10_resume_audit.json")),
            (args.partition_dir,"training/patch",("history.json","summary.json","status.json","partition_manifest.json","parity.json","full_mesh_control_history.json","full_mesh_reference_signature.json","rng_alignment_0050.json","rng_alignment_0100.json",
               *(f"continuation_{e:04d}.json" for e in (150,200,250,300))))):
            for name in names:
                request(f"{label}/{name}",directory/name)
        for name in ("mesh.json","gpu.json","ready.json"):
            request("preflight/"+name,args.train_dir.parent.parent/"preflight"/name)
        request("plan.json",root/"plan.json")
        if (root/"plan.json").is_file():
            data=json.loads((root/"plan.json").read_text())
            try:
                report=comparison(root,data)
            except Exception as exc:
                report={"status":"comparison_failed","error":repr(exc)}
            atomic_json(root/"comparison.json",report)
            request("comparison.json",root/"comparison.json")
            rows=report.get("rows",[])
            if rows:
                names=list(dict.fromkeys(k for row in rows for k in row))
                with (root/"comparison.csv").open("w",newline="") as stream:
                    writer=csv.DictWriter(stream,fieldnames=names)
                    writer.writeheader()
                    writer.writerows(rows)
                request("comparison.csv",root/"comparison.csv")
            for entry in data["entries"]:
                for case in CASES:
                    rel="generation/"+entry["label"]+"/"+case.replace("/","_")
                    for name in ("status.json","result.json",*(f"replicate_{j:04d}.json" for j in range(4))):
                        request(rel+"/"+name,root/rel/name)
    if args.benchmark_id!="none":
        bench=ROOT/"checkpoint_benchmark"/f"job_{args.benchmark_id}"
        request("benchmark/summary.json",bench/"summary.json")
        for mode in ("baseline","no_checkpoint","baseline_repeat"):
            for name in (f"{mode}.log",f"{mode}/report.json"):
                request("benchmark/"+name,bench/name)
    for job in args.job_ids:
        if not job.isascii() or not job.isdigit():
            raise ValueError("invalid Slurm job ID")
        for ext in ("out","err"):
            found=sorted(RUNS.glob(f"m47_*_{job}.{ext}"))+sorted(RUNS.glob(f"m47_*_{job}_*.{ext}"))
            if not found:
                request(f"slurm/missing_{job}.{ext}",RUNS/f"m47_missing_{job}.{ext}")
            for path in found:
                request("slurm/"+path.name,path)
    out=ROOT/"analysis_bundles"
    out.mkdir(parents=True,exist_ok=True)
    tag=f"m47_12_{'benchmark' if args.phase=='benchmark_collect' else 'long'}_{root.name}_{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    dest=out/(tag+".zip")
    manifest={"protocol":"m47_12_long_bundle_v1","campaign":str(root),
              "phase":args.phase,"benchmark_id":args.benchmark_id,"job_ids":args.job_ids,
              "slurm_host_accounting":os.environ.get("M47_HOST_SACCT"),
              "included":[],"missing":[],"excluded":"Model checkpoints, audit tensors, generated fields and compilation caches."}
    with NamedTemporaryFile(dir=out,suffix=".zip.tmp",delete=False) as handle:
        temp=Path(handle.name)
    try:
        with ZipFile(temp,"w",compression=ZIP_DEFLATED,compresslevel=6) as z:
            for label,path in requested.items():
                if path.is_file():
                    z.write(path,arcname=tag+"/"+label)
                    manifest["included"].append(label)
                else:
                    manifest["missing"].append(label)
            z.writestr(tag+"/collection_manifest.json",json.dumps(manifest,indent=2)+"\n")
        temp.replace(dest)
    finally:
        temp.unlink(missing_ok=True)
    print("Upload:",dest,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase",choices=("plan","eval","collect","benchmark_collect"),required=True)
    p.add_argument("--campaign-dir",type=Path,required=True)
    p.add_argument("--partition-dir",type=Path,required=True)
    p.add_argument("--train-dir",type=Path,default=FULL)
    p.add_argument("--repo",type=Path,required=True)
    p.add_argument("--archive-root",type=Path,default=Path("/archivenfs/phlusim/HIT_DNS_COMP"))
    p.add_argument("--reference-dir",type=Path,default=RUNS/"m47_physical_conditions/case_references")
    p.add_argument("--task-index",type=int)
    p.add_argument("--benchmark-id",default="none")
    p.add_argument("--job-ids",nargs="*",default=[])
    args=p.parse_args()
    if args.phase=="plan":
        plan(args)
    elif args.phase=="eval":
        evaluate_entry(args)
    else:
        collect(args)


if __name__=="__main__":
    main()
