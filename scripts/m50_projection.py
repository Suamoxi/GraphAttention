"""M50-P: matched control, terminal mean correction, projected Heun integration."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from graph_attention.tasks import FlowMatchingTask
from graph_attention.tasks.flow_matching import _deterministic_sampling_source
from graph_attention.tasks.mean_projection import SpatialMeanProjection, projected_heun
from scripts.audit_m49_global_integrals import sha256
from scripts.evaluate_m49_generation import validate_checkpoint, write
from scripts.generate_generative import run_generative_generation
from scripts.m50_covariance_trajectory import OBSERVE
from scripts.m51_common import (
    contract,prior_table,standardized_prior,prior_indices,prior_record,
    generation_config,read_generation,evaluate,GEN_IDS,NODES,STEPS,SEED,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir",type=Path,required=True)
    parser.add_argument("--epoch",type=int,choices=(500,1000),required=True)
    parser.add_argument("--audit",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--tag",required=True)
    args = parser.parse_args()
    if not args.tag.replace("_","").isalnum():
        parser.error("invalid output tag")
    run,out = args.run_dir.resolve(),args.output.resolve()
    cfg,manifest,scalers = contract(run)
    if str(cfg.task._target_) != "graph_attention.tasks.FlowMatchingTask":
        raise ValueError("M50-P requires the original linear task")
    checkpoint = run/f"epoch_{args.epoch:04d}.pt"
    validate_checkpoint(torch.load(checkpoint,map_location="cpu",weights_only=True),cfg,args.epoch)
    means = prior_table(args.audit,cfg,manifest)
    z = standardized_prior(means,scalers)
    draw = prior_record(means,manifest)
    requested = np.asarray(draw["target_mean_nondimensional"])
    requested_z = z[prior_indices(GEN_IDS,len(z))]
    out.mkdir(parents=True,exist_ok=False)
    write(out/"prior.json",dict(**draw,audit_sha256=sha256(args.audit)))
    common = dict(epoch=args.epoch,run=run.name,checkpoint_sha256=sha256(checkpoint),
                  prior_sha256=sha256(out/"prior.json"))
    names = {arm:f"m50_projection_e{args.epoch:04d}_{args.tag}_{arm}_heun50_seed5678"
             for arm in ("control","projected")}
    outputs = {}
    trajectories = {}
    reference = None
    control = None
    for arm in ("control","projected"):
        accum = {step:[] for step in OBSERVE}
        seen = []
        def sampler(model,batch,*,task,**kwargs):
            if type(task) is not FlowMatchingTask or kwargs["steps"] != STEPS or kwargs["solver"] != "heun":
                raise ValueError("unexpected M50-P task/sampler")
            keys = tuple(kwargs["sampling_keys"])
            seen.extend(keys)
            p = SpatialMeanProjection(batch)
            source = _deterministic_sampling_source(batch,kwargs["sampling_seed"],keys)
            m0 = p.means(source)
            target = torch.as_tensor(z[prior_indices(keys,len(z))],
                                     device=source.device,dtype=source.dtype)
            def observe(step,state):
                if step not in accum:
                    return
                t = step/STEPS
                actual = p.means(state)
                residual = actual-((1-t)*m0+t*target)
                variance = p.means(p.center(state).square())
                accum[step].append(torch.cat((actual,residual,variance),dim=1).cpu().numpy())
            if arm == "control":
                return task.sample_standardized(model,batch,**kwargs,step_observer=observe)
            return projected_heun(task,model,batch,source,m0,target,steps=STEPS,
                                  projection=p,step_observer=observe)
        run_generative_generation(generation_config(run,args.epoch,names[arm]),
            diagnostic_sampler=sampler,
            diagnostic_source_distribution="iid_standard_normal_unique_nodes")
        if tuple(seen) != GEN_IDS:
            raise ValueError("incomplete or misordered diagnostic population")
        trajectories[arm] = {}
        for step,records in accum.items():
            values = np.concatenate(records)
            if values.shape != (180,15):
                raise ValueError("incomplete trajectory coverage")
            trajectories[arm][str(step/STEPS)] = dict(
                mean=values[:,:5].mean(0).tolist(),
                mean_path_residual_rms=np.sqrt(np.mean(values[:,5:10]**2,axis=0)).tolist(),
                mean_path_residual_max_abs=np.max(np.abs(values[:,5:10]),axis=0).tolist(),
                within_snapshot_variance=values[:,10:].mean(0).tolist())
        path = run/"generations"/names[arm]
        a = read_generation(path,manifest)
        if reference is None:
            reference = a["target_nondimensional"]
        elif not torch.equal(reference,a["target_nondimensional"]):
            raise ValueError("reference population changed between arms")
        outputs[arm] = evaluate(a,cfg,manifest,out/arm,metadata=dict(**common,arm=arm),
                                desired_means=requested)
        if arm == "control":
            control = a
            # Identical reference and generated IDs, noise, and control realization.
            # Only the constant component is replaced; no spectral rescaling.
            x = a["generated_standardized"].reshape(180,NODES,5)
            target = torch.as_tensor(requested_z,dtype=x.dtype)
            corrected = (x-x.mean(dim=1,keepdim=True,dtype=torch.float64).to(x.dtype)
                         +target[:,None,:]).reshape(-1,5)
            nondim = scalers.inputs.to(dtype=torch.float32).inverse(corrected,tuple(a["channel_names"]))
            terminal = dict(a,generated_standardized=corrected,generated_nondimensional=nondim,
                            postprocessing="terminal_mean_replacement_only")
            torch.save(terminal,out/"terminal_corrected.pt")
            outputs["terminal"] = evaluate(terminal,cfg,manifest,out/"terminal",
                metadata=dict(**common,arm="terminal"),desired_means=requested)
            del terminal,corrected,nondim
    # Compare the fresh control with the historical one. This is diagnostic,
    # not a prerequisite for the internally paired intervention.
    archived_path = run/"generations"/f"m49_validation_epoch_{args.epoch:04d}_heun50_seed5678"
    archived = read_generation(archived_path,manifest)
    if not torch.equal(archived["target_nondimensional"],reference):
        raise ValueError("historical reference population differs")
    d = control["generated_standardized"]-archived["generated_standardized"]
    parity = dict(rms=float(d.square().mean().sqrt()),max_abs=float(d.abs().max()),
                  allclose_rtol_1e_4_atol_1e_4=bool(torch.allclose(
                      control["generated_standardized"],archived["generated_standardized"],
                      rtol=1e-4,atol=1e-4)))
    write(out/"comparison.json",dict(protocol="m50_projection_v1",**common,
        prior=draw,trajectory=trajectories,historical_control_reproduction=parity,
        paths={k:str(out/k/"physical_metrics.json") for k in outputs},
        snapshot_energy_statistics={k:v["generated"]["snapshot_energy_statistics"] for k,v in outputs.items()},
        admissible_counts={k:v["generated"]["all_stored_nodes_admissible_count"] for k,v in outputs.items()},
        relative_spectrum_l1={k:v["relative_spectrum_l1"] for k,v in outputs.items()},
        note="paired noise across intervention arms; unpaired physical references; terminal correction is not projected integration"))
    print(f"COMPLETE {out/'comparison.json'}",flush=True)


if __name__ == "__main__":
    main()
