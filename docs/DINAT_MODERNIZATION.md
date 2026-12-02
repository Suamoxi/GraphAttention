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


## Isolated Grace qualification (2026-12-02)

The modernization branch is separate from main. Do not edit historical M49
Slurm files to accommodate Git worktrees. A worktree has a **.git file**, not
necessarily a .git directory. Modernization launchers check `test -f .git`
and an explicit branch name. They never write into the historical M49 root.

From the existing repository (assuming the worktree does not yet exist):

```bash
cd /scratch/coop/theret/GraphAttention
git fetch origin dinat-modernization
if git show-ref --verify --quiet refs/heads/dinat-modernization; then
    git worktree add /scratch/coop/theret/GraphAttention_modern dinat-modernization
else
    git worktree add --track -b dinat-modernization \
        /scratch/coop/theret/GraphAttention_modern origin/dinat-modernization
fi
cd /scratch/coop/theret/GraphAttention_modern
git status --short --branch
git rev-parse HEAD
```

All qualification artifacts are under
`/scratch/coop/theret/GraphAttention_runs/dinat_modernization`. Ensure
`/scratch/coop/theret/GraphAttention_runs` exists before submitting, since
Slurm opens its initial stdout/stderr paths before the job begins.

```bash
mkdir -p /scratch/coop/theret/GraphAttention_runs
cd /scratch/coop/theret/GraphAttention_modern
sbatch scripts/slurm/dinat_modern_qualify.slurm
```

Inspect the completed job's stdout/stderr and the scratch qualification
report; do **not** infer success merely from job completion. The qualification
job covers CPU regression and CUDA sparse/AMP test selection, but **does not**
establish large-mesh memory suitability, across-resolution generation
consistency, or M41 partition parity.

Before committing to the provisional wavelengths, audit the **training**
graph's local/dilated nondimensional edge statistics. An existing frozen M49
periodic run supplies its original resolved configuration and split.

```bash
REPO=/scratch/coop/theret/GraphAttention_modern
ROOT=/scratch/coop/theret/GraphAttention_runs/dinat_modernization
REF=/scratch/coop/theret/GraphAttention_runs/m49/training/m49_dinat_periodic_relative_fp32_h128_l10_h4_b8_a2_seed42_blocked50
IMAGE=/softs/local_arm/singularity/images/pyg25.03.sif
PYTHON=/scratch/coop/theret/avbpML_env/bin/python3
mkdir -p "$ROOT/rope"
cd "$REPO"
singularity exec -B /scratch:/scratch -B /home:/home \
  --env "PYTHONPATH=$REPO/src:$REPO" "$IMAGE" "$PYTHON" \
  -m scripts.dinat_modern_rope_statistics \
  --reference-run "$REF" --output "$ROOT/rope/periodic_mesh_scales.json"
```

The report contains observed edge lengths, absolute directional projections,
and candidate integer reciprocal-lattice modes. It does **not** certify their
physical or statistical optimality. Validate phase increments per selected
wavevector and both attention shells, including cross-resolution tests.
For periodic directions, inspect the **actual snapped vector components**:
axis-derived wavelength values in the report are diagnostic proposals, not
an exact account of diagonal-mode snapping.

Only after the numerical qualification and mesh audit pass, launch an
isolated short matched ablation:

```bash
cd /scratch/coop/theret/GraphAttention_modern
sbatch --array=0 scripts/slurm/dinat_modern_train.slurm
# After A0 and representative memory pilots have passed:
# sbatch scripts/slurm/dinat_modern_train.slurm
# sbatch scripts/slurm/dinat_modern_eval.slurm
```

The A0-A6 array uses the M49 blocked split, seed 42, 128 channels, 10 layers,
4 attention heads, effective batch 8x2=16, FP32 CSR/Triton, the existing
Flow Matching task, and the periodic-quotient HIT mesh. Each arm has an
exclusive lock and new directory. No arm automatically resumes or overwrites
an earlier run. The default 25-epoch ablation is a **pilot**, not evidence
of convergence or physical superiority.

For a matched performance and fidelity comparison, include generated-field
PDFs, solenoidal/dilatational spectra, energy/TKE and covariance, boundary
increments, physical admissibility, runtime, maximum allocated GPU memory,
sampling-step sensitivity and seed uncertainty. Reuse the existing M49
generation evaluations and CFDGenerativeBenchmark; compare equal population,
initial Gaussian seeds, solver, NFEs and preprocessing. Do not extrapolate
standard-forward qualification to M41 executors.

M41.1/M41.2/M41.3 always add the coordinate projection in their legacy
implementations, so **even relative-only A0** is excluded until their execution
contract is adapted. All modernized models are likewise excluded.
