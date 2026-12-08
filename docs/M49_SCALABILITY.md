# M49 scalability: total velocity kinetic energy

This is a synthetic compute benchmark, not a physical training run. Compare
the production periodic relative-bias sparse DiNAT and pure axial RoPE Full
DiT. Both use a complete unique-node cubic torus, 10 layers, width 128,
4 heads, FP32 tensors with high matmul precision/TF32 allowed, B=1, no
checkpointing, identical optimizer settings and conditioning dimensions.
Sparse exact shells have 6 and 18 directed edges per node; no self loops.
Full attention uses optimized SDPA; do not infer quadratic peak memory
from quadratic arithmetic. Positional encoding and kernels are not matched:
this compares deployed architectures, not an isolated connectivity ablation.

Start with a clean main on Grace:

    export M49_SCALE_SHA=$(git rev-parse HEAD)
    sbatch scripts/slurm/m49_scalability.slurm

The array has a two-job cap and compares 32,40,48,64 cubed for both;
96 and 128 cubed for sparse only. Higher full sizes and checkpointing are
deferred until measured cost/memory are known. Each JSON records individual
synchronized warmup and steady-state forward/train times, hardware, precision,
setup time, peak allocated/reserved memory and failure stage. The first
warmup includes cold caches; train times include backward and AdamW.
Forward measurement precedes allocation of AdamW optimizer states.
Do not mix GPU models or compare checkpointed to non-checkpointed points
without labeling. OOM is a result, not a runtime. Do not extrapolate it as one.

Use only total velocity energy spectrum and TKE for the current physics
comparison. Intermediate existing Full RoPE checkpoints may be evaluated
with the qualified M49 evaluator (Heun50, seed5678, 180 validation samples).
No training is triggered by this benchmark. No high-resolution dataset
is assumed present or modified by this workflow.
