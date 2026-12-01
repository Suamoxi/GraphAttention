"""Evaluate M51 immutable checkpoints without conditioning on held-out fields."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from graph_attention.tasks.m51_flow_matching import MeanFluctuationFlowMatchingTask
from scripts.audit_m49_global_integrals import sha256
from scripts.evaluate_m49_generation import validate_checkpoint, write
from scripts.generate_generative import run_generative_generation
from scripts.m51_common import (contract,prior_table,standardized_prior,prior_indices,prior_record,
    generation_config,read_generation,evaluate,GEN_IDS,NAMES)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir",type=Path,required=True)
    p.add_argument("--epoch",type=int,required=True)
    args = p.parse_args()
    if not 1<=args.epoch<=1000:
        p.error("invalid immutable checkpoint epoch")
    run=args.run_dir.resolve()
    cfg,manifest,scalers=contract(run)
    variant={v:k for k,v in NAMES.items()}.get(run.name)
    expected={"a":"MeanFluctuationFlowMatchingTask","b":"TrigonometricFlowMatchingTask"}
    if variant is None or str(cfg.task._target_).rsplit(".",1)[-1]!=expected[variant]:
        raise ValueError("unexpected M51 variant")
    checkpoint=run/f"epoch_{args.epoch:04d}.pt"
    validate_checkpoint(torch.load(checkpoint,map_location="cpu",weights_only=True),cfg,args.epoch)
    control=Path(str(cfg.generative.m51_control_run))
    _,_,control_scalers=contract(control)
    if (sha256(control/"standardizers.pt")!=cfg.generative.frozen_standardizers_sha256
            or sha256(control/"resolved_config.yaml")!=cfg.generative.m51_control_config_sha256
            or sha256(control/"dataset_split_manifest.json")!=cfg.generative.m51_control_manifest_sha256
            or not torch.equal(scalers.inputs.mean,control_scalers.inputs.mean)
            or not torch.equal(scalers.inputs.scale,control_scalers.inputs.scale)):
        raise ValueError("M51 scaler/control provenance differs")
    name=f"m51_validation_epoch_{args.epoch:04d}_heun50_seed5678"
    dest=run/"generations"/name
    sampler=label=draw=desired=None
    meta=dict(variant=variant,epoch=args.epoch,run=run.name,
              checkpoint_sha256=sha256(checkpoint),config_sha256=sha256(run/"resolved_config.yaml"),
              control_run=str(control),frozen_standardizers_sha256=cfg.generative.frozen_standardizers_sha256)
    if variant=="a":
        audit=Path(str(cfg.generative.m51_global_audit))
        if sha256(audit)!=cfg.generative.m51_global_audit_sha256:
            raise ValueError("global mean prior changed after training")
        means=prior_table(audit,cfg,manifest)
        z=standardized_prior(means,scalers)
        np.testing.assert_allclose(z[:,1:].mean(0),cfg.task.global_condition_center,rtol=1e-10,atol=1e-12)
        np.testing.assert_allclose(z[:,1:].std(0),cfg.task.global_condition_scale,rtol=1e-10,atol=1e-12)
        if abs(float(z[0,0])-float(cfg.task.fixed_density_mean_standardized))>1e-10:
            raise ValueError("fixed mass changed after training")
        draw=prior_record(means,manifest)
        desired=np.asarray(draw["target_mean_nondimensional"])
        meta["global_prior_audit_sha256"]=sha256(audit)
        def sampler(model,batch,*,task,**kwargs):
            if not isinstance(task,MeanFluctuationFlowMatchingTask):
                raise TypeError("expected M51-A")
            keys=tuple(kwargs["sampling_keys"])
            target=torch.as_tensor(z[prior_indices(keys,len(z))],
                                   device=batch.inputs.device,dtype=batch.inputs.dtype)
            return task.sample_standardized(model,batch,**kwargs,target_means=target)
        label="iid_gaussian_projected_to_zero_spatial_mean; independent_joint_training_mean_prior"
    if not dest.exists():
        run_generative_generation(generation_config(run,args.epoch,name),
            diagnostic_sampler=sampler,diagnostic_source_distribution=label)
    summary=json.loads((dest/"summary.json").read_text())
    if (summary["source_checkpoint"]!=checkpoint.name
            or summary["source_checkpoint_epoch"]!=args.epoch-1
            or summary["source_run_name"]!=run.name or summary["generation_batch_size"]!=8
            or (label is not None and summary["initial_state_distribution"]!=label)):
        raise ValueError("existing generation protocol differs")
    a=read_generation(dest,manifest)
    if draw is not None:
        record=dict(**draw,audit_sha256=meta["global_prior_audit_sha256"])
        path=dest/"global_prior.json"
        if path.exists() and json.loads(path.read_text())!=record:
            raise ValueError("existing sampled global means differ")
        write(path,record)
    evaluate(a,cfg,manifest,dest,metadata=meta,desired_means=desired)


if __name__=="__main__":
    main()
