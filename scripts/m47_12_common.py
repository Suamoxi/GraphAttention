"""Frozen A3 context shared by the disposable M47.12 probes."""
from __future__ import annotations

from pathlib import Path
import torch

from graph_attention.tasks import FlowMatchingTask
from graph_attention.training.data_pipeline import GraphTaskCollator, task_batch_to_device
from graph_attention.training.model_factory import instantiate_controlled_model
from scripts.m47_10_contract import contract
from scripts.m47_reference_conditioning import CONDITION_NAMES
from scripts.train_m43_b_multires import FIELDS, load_training_checkpoint

RUNS = Path("/scratch/coop/theret/GraphAttention_runs")
TRAIN = RUNS/"m47_10_relative_periodic/a3/train_s42"
ROOT = RUNS/"m47_12"


def add_inputs(p):
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--archive-root", type=Path, default=Path("/archivenfs/phlusim/HIT_DNS_COMP"))
    p.add_argument("--reference-dir", type=Path, default=RUNS/"m47_physical_conditions/case_references")
    p.add_argument("--train-dir", type=Path, default=TRAIN)


def context(args, epoch):
    """epoch=0 creates fresh weights/Adam/RNG; positive epochs restore an A3 probe."""
    if not torch.cuda.is_available():
        raise RuntimeError("M47.12 requires CUDA")
    device = torch.device("cuda:0")
    origin, dataset, split, recipe, scalers = contract(args)
    task = FlowMatchingTask(state_fields=FIELDS, conditioning_parameters=CONDITION_NAMES["mach_re"],
                            physical_nondimensionalization=True, validation_seed=1234,
                            time_embedding_scale=1000.0)
    collator = GraphTaskCollator(task, dataset.field_catalog,
                                {"attention_edge_indices": {"dilated": "exact_two_hop"}})
    index = {sid: i for i, sid in enumerate(dataset.sample_ids)}
    torch.manual_seed(42)
    host = collator([dataset[index[split.validation_ids[0]]]])
    model, initialization = instantiate_controlled_model(recipe, task.make_validation_problem(scalers.transform(host)), seed=42)
    del host
    model = model.to(device=device, dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    generator = torch.Generator(device=device).manual_seed(1042)
    history = []
    if epoch:
        saved = load_training_checkpoint(args.train_dir/f"epoch_{epoch:04d}.pt",
                                         signature_sha256=origin["sha256"],
                                         model=model, optimizer=optimizer, generator=generator)
        if int(saved["epoch"])+1 != epoch or len(saved["history"]) != epoch:
            raise RuntimeError("wrong immutable starting checkpoint")
        if saved["initialization"] != initialization:
            raise RuntimeError("controlled initialization metadata differs from original A3")
        history = saved["history"]
        del saved
    if any(group["lr"] != 1e-4 or group["weight_decay"] != 0.0 for group in optimizer.param_groups):
        raise RuntimeError("unexpected optimizer settings")
    return (origin, dataset, split, task, collator, scalers.to(device=device, dtype=torch.float32),
            model, optimizer, generator, history, device, index, initialization)


def prepare(sample, collator, scalers, device):
    host = collator([sample])
    return scalers.transform(task_batch_to_device(host, device=device, dtype=torch.float32))
