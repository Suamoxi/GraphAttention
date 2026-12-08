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

## First spectral extension and source inventory

The reference M49 training/generation archive records GH200 GPUs. Use actual
device provenance, not a presumed GPU model. The first additional evaluations
are Full RoPE E10/E20/E40 (approximately the training costs of sparse
E250/E500/E1000), and periodic DiNAT E300 (equal-epoch comparison). All use
the exact same saved checkpoint, 180 validation samples, Heun-50 and B=8.
The evaluator retains its historical metrics, but the scalability analysis
uses only total velocity energy spectra and TKE. Optional array indices
4-6 add Full RoPE E100/E150/E250.

    export M49_SCALE_SHA=$(git rev-parse HEAD)
    B=$(sbatch --parsable scripts/slurm/m49_scalability.slurm)
    B=${B%%;*}
    E=$(sbatch --parsable --dependency=afterany:$B scripts/slurm/m49_scalability_eval.slurm)
    E=${E%%;*}
    echo "benchmark=$B evaluation=$E"
    bash scripts/audit_m49_resolution_source.sh

This orders the GPU arrays so at most two of these jobs are running
concurrently. The metadata audit runs directly on the login node and needs
no allocation. It targets the known Re94/Ma0.05 candidate and adjacent Mach
cases in the existing HIT_DNS_COMP hierarchy. The archived 129^3-node
mesh is expected to yield 128^3 unique periodic representatives, but
coordinate/endpoint/field checks are needed before resampling. This is not
the same physical regime as M49 Re37 forced HIT. Do not mix their references.
If the login mounts do not expose the archive, use a CPU-only allocation
with explicit --gres=gpu:0 after reviewing the audit. No filtered dataset
is created or overwritten before inspection of the actual source layout.

After the arrays have finished:

    bash scripts/collect_m49_scalability.sh "$B" "$E"

Upload the source audit ZIP and the result ZIP. The collector deliberately
excludes raw tensors, checkpoint files and compiler caches.
