"""Start/resume independent M51 variants from the frozen periodic M49 contract."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from scripts.audit_m49_global_integrals import sha256
from scripts.m51_common import REPO,SPLIT,PERIODIC,NAMES,contract,prior_table,standardized_prior
from scripts.train_generative import run_generative_training


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--control-run",type=Path,required=True)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--variant",choices=tuple(NAMES),required=True)
    p.add_argument("--max-epochs",type=int,default=500)
    p.add_argument("--audit",type=Path)
    p.add_argument("--resume",action="store_true")
    args = p.parse_args()
    if not 25 <= args.max_epochs <= 1000 or args.max_epochs%25:
        p.error("cumulative epoch target must be a multiple of 25, <=1000")
    control = args.control_run.resolve()
    cfg,manifest,scalers = contract(control)
    if (control.name != PERIODIC or str(cfg.task._target_)!="graph_attention.tasks.FlowMatchingTask"
            or int(cfg.seed)!=42 or int(cfg.model.hidden_dim)!=128 or int(cfg.model.num_layers)!=10
            or int(cfg.model.num_heads)!=4 or int(cfg.generative.batch_size)!=8
            or int(cfg.generative.gradient_accumulation_steps)!=2):
        raise ValueError("unexpected periodic training control")
    # New work uses main, not the historical worktree. Only identical case
    # and split bytes may replace these frozen absolute paths.
    case = REPO/"cases/HIT_LES_FORCED.yaml"
    if (sha256(case)!=sha256(Path(str(cfg.data.case_file)))
            or sha256(SPLIT)!=sha256(Path(str(cfg.generative.split_manifest_file)))):
        raise ValueError("current main case/split differs from the frozen control")
    cfg.data.case_file = str(case)
    cfg.generative.split_manifest_file = str(SPLIT)
    cfg.run_name = NAMES[args.variant]
    cfg.generative.output_root = str(args.root.resolve()/"training")
    cfg.generative.resume = args.resume
    cfg.generative.max_epochs = args.max_epochs
    cfg.generative.strict_resume = True
    cfg.generative.checkpoint_every = 25
    cfg.generative.evaluate_test = False
    cfg.generative.frozen_standardizers_file = str(control/"standardizers.pt")
    cfg.generative.frozen_standardizers_sha256 = sha256(control/"standardizers.pt")
    cfg.generative.m51_control_run = str(control)
    cfg.generative.m51_control_config_sha256 = sha256(control/"resolved_config.yaml")
    cfg.generative.m51_control_manifest_sha256 = sha256(control/"dataset_split_manifest.json")
    target = "graph_attention.tasks.m51_flow_matching."
    if args.variant == "a":
        if args.audit is None:
            p.error("M51-A needs the qualified FP64 global integral audit")
        audit = args.audit.resolve()
        means = prior_table(audit,cfg,manifest)
        z = standardized_prior(means,scalers)
        scales = z[:,1:].std(0)
        if not np.isfinite(scales).all() or np.any(scales <= 0):
            raise ValueError("varying global conditions must have positive training std")
        cfg.task._target_ = target+"MeanFluctuationFlowMatchingTask"
        cfg.task.global_condition_center = z[:,1:].mean(0).tolist()
        cfg.task.global_condition_scale = scales.tolist()
        cfg.task.fixed_density_mean_standardized = float(z[0,0])
        cfg.generative.m51_global_audit = str(audit)
        cfg.generative.m51_global_audit_sha256 = sha256(audit)
    else:
        cfg.task._target_ = target+"TrigonometricFlowMatchingTask"
    run = Path(str(cfg.generative.output_root))/str(cfg.run_name)
    if args.resume and not (run/"last.pt").is_file():
        raise FileNotFoundError("resume requires the existing last.pt")
    print(OmegaConf.to_yaml(cfg,resolve=True),flush=True)
    run_generative_training(cfg)


if __name__ == "__main__":
    main()
