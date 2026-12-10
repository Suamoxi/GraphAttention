"""Check the opt-in math contract without changing test-process defaults."""
import pytest
import torch

from graph_attention.utils.precision import (
    STRICT_FP32, enable_strict_fp32, fp32_math_policy, require_strict_fp32,
)


def test_strict_fp32_policy():
    before = fp32_math_policy()
    try:
        assert enable_strict_fp32() == STRICT_FP32
        assert require_strict_fp32() == STRICT_FP32
        torch.backends.cuda.matmul.allow_tf32 = True
        with pytest.raises(RuntimeError, match="strict FP32 arithmetic"):
            require_strict_fp32()
    finally:
        torch.set_float32_matmul_precision(before["matmul_precision"])
        torch.backends.cuda.matmul.allow_tf32 = before["allow_tf32_matmul"]
        torch.backends.cudnn.allow_tf32 = before["allow_tf32_cudnn"]
