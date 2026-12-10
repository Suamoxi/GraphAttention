"""Opt-in TF32-disabled FP32 arithmetic contract for generative campaigns."""
from __future__ import annotations

import torch

STRICT_FP32 = {
    "matmul_precision": "highest",
    "allow_tf32_matmul": False,
    "allow_tf32_cudnn": False,
}


def fp32_math_policy():
    return dict(matmul_precision=torch.get_float32_matmul_precision(),
                allow_tf32_matmul=torch.backends.cuda.matmul.allow_tf32,
                allow_tf32_cudnn=torch.backends.cudnn.allow_tf32)


def require_strict_fp32():
    policy = fp32_math_policy()
    if policy != STRICT_FP32:
        raise RuntimeError(f"strict FP32 arithmetic required; observed {policy}")
    if torch.is_autocast_enabled("cuda") or torch.is_autocast_enabled("cpu"):
        raise RuntimeError("strict FP32 campaign must not run inside autocast")
    return policy


def enable_strict_fp32():
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return require_strict_fp32()
