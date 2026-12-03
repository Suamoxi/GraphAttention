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

The following original launch instructions are superseded by the measured-mesh
qualification and full-size memory gate below. Do not start an ungated run.

```bash
cd /scratch/coop/theret/GraphAttention_modern
sbatch scripts/slurm/dinat_modern_memory.slurm
# Review the reports before training.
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


## Measured M49 periodic gate (2026-12-02)

At revision `9f91d82e3d9de0390fccd1eb611344a94dbdbaae`,
Grace job 526455 completed (55 passed, 1 DGL skip, 0 failures).
Job 526456 completed the actual training-mesh audit:
32^3 nodes, box length 1, 196608 local and 589824 dilated directed
edges, no edges near the minimum-image cut locus.

For this **specific campaign** (not a general default for other meshes),
freeze the measured candidate wavelength set in
`scripts/dinat_modern_campaign.py`:
`[0.13884009181744894, 0.2267249205292772, 0.2776801836348979]`.
The largest integer mode component is 7 instead of 20; the sampled
phase-increment fraction above pi is zero for both shells. There is
partial reciprocal-mode redundancy, and physical fidelity remains unproven.

Run the seven full-size benchmark arms before launching training:

```bash
cd /scratch/coop/theret/GraphAttention_modern
git pull --ff-only origin dinat-modernization
sbatch scripts/slurm/dinat_modern_memory.slurm
# After the array finishes:
bash scripts/collect_dinat_modern_analysis.sh
```

This reuses the M49 accumulated optimizer benchmark with two warm-up
updates, three measured updates and three inference-mode loss evaluations.
The 16 fixed training snapshots, original scalers, topology, effective
batch 8x2, FP32 policy, model dimensions and optimizer are held fixed.
Each report is written under qualification/memory_<array_job>_a<arm>.json.
The conservative screen uses 85% of GPU capacity for peak allocated and
90% for peak reserved memory. Do not independently reduce the microbatch
for individual arms; review any failure and choose a common execution policy.

The training entry point now consumes the original M49 resolved
configuration and the original split and scaler artifacts (hashes recorded).
It requires a safe per-arm benchmark report on the current clean revision
and the same runtime/hardware before running. The pilot remains 25 epochs,
no implicit continuation or overwrite. After review, to launch just A0:

```bash
export DINAT_MODERN_MEMORY_JOB=<completed_array_job_id>
sbatch --array=0 scripts/slurm/dinat_modern_train.slurm
```

The existing native Linux ZIP collector includes all qualification JSON
reports, logs and evaluation metrics without collecting checkpoint tensors.
No M41 execution changes, physical-improvement claims, or large-mesh
generalization claims follow from the small-graph qualification.


## A7: tetrahedral RoPE and longer training

The A0-A6 campaign is retained. The next controlled comparison is cumulative
100 epochs, with checkpoints every 25 epochs. A7 differs from A2 only in
rotary wavevector construction. The four complete simplex directions are
(1,1,1), (1,-1,-1), (-1,1,-1), (-1,-1,1). With 8 rotary pairs per head,
two four-pair shells fit in each head. Head shell scales are [2,3], [2,4],
[3,4], [2,4]. The new explicit model keys are:

    rope_direction_scheme: tetrahedral
    rope_periodic_mode_scales: [[2,3], [2,4], [3,4], [2,4]]

The scales p label reciprocal-lattice modes of the unit nondimensional
reference box; stored physical wavevectors are 2*pi*p times the signed
tetrahedral directions. On an open mesh they are used directly. On a
different periodic cubic box length L*, the physical frequencies are
snapped to integer modes round(p*L*), with a complete p'=1 shell if rounding
would otherwise select zero. This preserves tetrahedral balance and exact
periodicity, but may duplicate shells on a small box. It does not impose
rotation-equivariance or generalize the physical receptive field.
The original mixed path, old state-dict keys, and metadata remain unchanged.

Do not update the worktree while any modernization job is running or queued.
After updating, run the numerical qualification and requalify memory for
all eight arms on the new revision. Resume A0-A6 with the explicit resume
launcher and current memory report. It accepts their two reviewed historical
checkpoint revisions; A7 must start from the controlled initialization with
the train launcher. The strict runner records any change of revision on
resume. Use matched Heun-50 evaluations at epochs 25 and 100. Collect the
logs, reports and metrics using the existing native Linux ZIP collector.
