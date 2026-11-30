"""Shared checkpoint I/O; no campaign-specific resume or optimizer policy."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from graph_attention.training import ChannelStandardizer, TaskStandardizers


def _validate_generative_standardizers(standardizers: Any) -> None:
    if standardizers.inputs.channel_names != standardizers.targets.channel_names:
        raise RuntimeError("generative input/target standardizers have different channels")
    if not torch.equal(standardizers.inputs.mean, standardizers.targets.mean):
        raise RuntimeError("generative input/target means must be identical")
    if not torch.equal(standardizers.inputs.scale, standardizers.targets.scale):
        raise RuntimeError("generative input/target scales must be identical")


def _atomic_torch_save(payload: Any, path: Path) -> None:
    """Replace a checkpoint atomically so wall-time termination cannot corrupt the prior file."""

    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _load_standardizers(path: Path) -> TaskStandardizers:
    """Load frozen train-only scaling without rescanning the full dataset."""

    if not path.is_file():
        raise FileNotFoundError(f"saved standardizers are missing: {path}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    inputs = payload["inputs"]
    targets = payload["targets"]
    return TaskStandardizers(
        inputs=ChannelStandardizer(
            channel_names=tuple(inputs["channel_names"]),
            mean=inputs["mean"],
            scale=inputs["scale"],
        ),
        targets=ChannelStandardizer(
            channel_names=tuple(targets["channel_names"]),
            mean=targets["mean"],
            scale=targets["scale"],
        ),
        train_sample_ids=tuple(payload["train_sample_ids"]),
        physical_nondimensionalization=bool(
            payload["physical_nondimensionalization"]
        ),
        weighting=str(payload["weighting"]),
    )
