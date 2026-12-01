# Relative-only DiNAT modernization (qualification)

Opt in with `model=dinat_modern` in the existing generative training command.
Keep the M49 dataset, split, physical conditions, dimensions, optimizer, hop
schedule, FM objective and sampler fixed. Use a new run_name; do not resume
legacy checkpoints into a modern architecture. The original dinat_dit config
and parameter contract remain unchanged. The controlled factory matches legacy
weights first and initializes new parameters with seed+2.

| Arm | qk_norm | rope_fraction | relative_bias_mode | ffn_type |
|---|---|---|---|---|
| A0 | false | 0.0 | displacement | gelu |
| A1 | true | 0.0 | displacement | gelu |
| A2 | false | 0.5 | displacement | gelu |
| A3 | true | 0.5 | displacement | gelu |
| A4 | true | 0.5 | distance | gelu |
| A5 | true | 0.0 | fourier | gelu |
| A6 | true | 0.5 | distance | swiglu |

Override each option with model.qk_norm=false etc. All arms use relative-only
coordinates. The original displacement bias remains; the optional distance
and Fourier residual MLP starts at zero. A2 is hybrid RoPE+bias, not pure RoPE.
SwiGLU approximately matches the original FFN weight count.

The provisional wavelengths [0.05,0.2,0.8] use the globally nondimensionalized
coordinate units; measure edge length distributions before production runs.
RoPE uses fixed directional wavevectors, snapped to nonzero integer reciprocal
lattice modes for a scalar periodic box length. This supports 2D/3D open
domains and square/cubic periodic boxes, not arbitrary periodic lattices.
Nodewise rotations preserve sparse SDDMM. Fourier residual bias can increase
per-edge activation memory.

Qualification:

```bash
PYTHONPATH=src:. python -m pytest -q tests/unit/test_dinat_modern.py \
  tests/unit/test_dinat_dit.py tests/unit/test_m49_relative_only.py \
  tests/unit/test_m49_hop_schedule.py tests/unit/test_sparse_transformer.py
```

Standard forward is the implementation target, including activation
checkpointing and existing backend dispatch. GPU Triton, BF16 and real mesh
training still require qualification. Partitioned, owned-query and streamed
inference reject modernized models until their separate paths are adapted and
parity-tested. No production training or performance claims are made.
