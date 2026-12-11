# MeshGraphNet / X-MeshGraphNet Flow Matching baseline

Reference: Nabian et al., X-MeshGraphNet (2024), https://arxiv.org/abs/2411.17164.

This is a **mesh-native X-MGN-inspired adaptation**, not an exact reproduction of the
PhysicsNeMo implementation. The input/output variables, time/regime conditioning
values, task, data split, standardizers and sampling solver are unchanged.
Both variants use the same seeded residual MeshGraphNet processor; only the
connectivity differs. Conditioning uses the existing Fourier features with an
additive node embedding instead of DiT adaLN. The final vector field is zero
at initialization.

- MGN: model=x_meshgraphnet model.multiscale=false geometry=local
- X-MGN: model=x_meshgraphnet geometry=x_meshgraphnet
- Point-cloud kNN at the fine level as well: geometry.x_meshgraphnet.fine_knn=true
- Default: three nested levels, coarsening factor 2 per coordinate direction,
  six nearest neighbours per coarse node, symmetrized, native fine edges.
  The actual number of neighbours after symmetrization/union may exceed six.
- Graph construction runs in the existing per-mesh collator cache. SciPy is
  required only for kNN preprocessing (install project extra xmgn if missing).
  Geometry construction is on CPU; no dense NxN distance matrix is built.
- Periodic quotient uses the physical cubic box for kNN and the existing
  nondimensional minimum-image relative displacement during forward passes.
  Coarse representatives use a geometry-aligned voxel hierarchy, so fixed
  topology is permutation-equivariant but the hierarchy is not equivariant
  to arbitrary cyclic shifts of the physical field on a fixed lattice.
- No partition execution, halo gradient aggregation or CAD sampling is added.
  The current full-graph implementation uses native PyTorch index_add and
  optional block checkpointing. Do not claim original X-MGN scalability or
  optimized implementation speed from this initial baseline.
- Coarse kNN may cross geometric obstacles on complex domains. Qualify new
  geometries before using this topology beyond periodic/open HIT.

## Isolated worktree

Development is on the x-meshgraphnet branch. From the existing main checkout:

    git fetch origin
    git worktree add --track -b x-meshgraphnet /scratch/coop/theret/GraphAttention_xmgn origin/x-meshgraphnet

If the local branch already exists, omit --track -b and use x-meshgraphnet
instead of origin/x-meshgraphnet. Do not remove any worktree with active jobs.
The training runner defaults to the dedicated path; set XMGN_REPO to override it.

## Preflight

From the repository in the target environment:

    python -c "import scipy; print(scipy.__version__)"
    PYTHONPATH=src:. python -m pytest -q -rs tests/unit/test_x_meshgraphnet.py

SciPy-dependent tests skip when the package is missing; a skip is not a
successful X-MGN qualification. CUDA smoke additionally requires a GPU.

The existing synthetic scaling benchmark accepts mgn and xmgn with
--backend index_add. Full and DiNAT keep their existing backend choices.
Use identical side, batch, precision, warmup/repeats and checkpointing flags.
The existing benchmark uses an open Cartesian graph and is not a physical
accuracy or periodic M49 result. Store all outputs on scratch.

## Training

The dedicated xmgn_m49_train.slurm runs the M49 blocked split with the same
periodic quotient, seed, FP32 settings and time scale. Default is a one-epoch
pilot, batch one and gradient accumulation 16, keeping effective batch size
16; checkpointing is enabled for memory. Compare actual peak memory and
runtime before committing to a longer run. The same runner accepts either
mgn or xmgn. No campaign is automatically submitted.

## Collect analysis artifacts

From the dedicated checkout, run on the login node (no Slurm allocation):

    bash scripts/collect_xmgn_analysis.sh

If jobs are running from an older checkout, fetch without changing the working
tree and execute only the collector:

    git fetch origin x-meshgraphnet
    git show origin/x-meshgraphnet:scripts/collect_xmgn_analysis.sh | bash

The ZIP is created on scratch. It includes repository status, Slurm queue and
accounting (including steps), pilot logs, run metadata, history, TensorBoard,
diagnostics/plots, standardizers and generated fields up to the per-file limit.
All omitted files are listed in metadata/inventory.tsv. Model checkpoints and
raw HDF5 fields remain on the cluster. Run the collector again after jobs finish
if the first archive was collected during training.

Optional settings: XMGN_ROOT, XMGN_REPO, XMGN_LOG_DIR, XMGN_ARCHIVE_DIR,
SINCE (accounting start), XMGN_MAX_FILE_MIB (default 512),
XMGN_INCLUDE_FIELDS=0 (omit generated_*.pt).


## Matched 250-epoch periodic campaign

The initial one-epoch X-MGN pilot had null Git provenance inside Singularity.
Keep the pilot unchanged. The updated runtime binds the canonical Grace
scratch path and checks that the container's actual SHA, branch and clean
status match the host; it fails before training if this is not true.

With no X-MGN jobs active, update the dedicated checkout, then submit:

    cd /scratch/coop/theret/GraphAttention_xmgn
    git pull --ff-only origin x-meshgraphnet
    bash scripts/submit_xmgn_250e.sh

The launcher submits MGN and X-MGN independently, each followed by a dependent
evaluation job. At most two jobs in this campaign can run at once. Each model
trains from scratch for 250 epochs with batch 1, accumulation 16, seed 42,
FP32, and checkpoints every 25 completed epochs. The existing pilot remains
under its original run name; the campaign uses the suffix _250e_v1.

Each evaluation uses the canonical M49 validation population (180 independent
generated fields), Heun 50 steps, seed 5678 and batch size 8, for checkpoints
50, 100, 150, 200 and 250. Evaluations are performed after training, not
interleaved with it. Test data are not used for checkpoint selection.
Evaluation records the same physical metrics, spectra, Helmholtz decomposition,
spatial correlations and periodic-boundary diagnostics as the M49 controls.
If evaluation fails after generation completed, the canonical evaluator
reuses that generation and recomputes diagnostics on explicit resubmission.

The campaign job IDs are in campaigns/m49_xmgn_250e_v1/jobs.tsv beneath
XMGN_ROOT. Do not rerun the launcher for a partial submission; inspect the
manifest and submit only the missing job(s). Do not update the worktree
while jobs are pending or running; they verify the submitted SHA.

For a compact analysis archive (all metrics, no large generated tensors):

    XMGN_INCLUDE_FIELDS=0 bash scripts/collect_xmgn_analysis.sh

Keep full generated tensors and checkpoints on scratch for follow-up analyses.
The separate scalability campaign is not automatically submitted.


## Extend the matched campaign to 500 epochs

The 500-epoch launcher splits training into two 250-epoch allocations per
backbone, using strict resume (including optimizer and RNG restoration).
Both training allocations keep checkpoint frequency 25. Every 50th milestone
is evaluated using the existing M49 validation protocol, in two dependent
five-milestone evaluation jobs after training. Each allocation requests one
GPU, with the Grace 12-hour wall-time cap. At most two campaign jobs run at
once, one per backbone.

Check for active jobs before updating the worktree:

    squeue -u "$USER" | grep -E 'JOBID|xmgn'

After all active X-MGN/MGN jobs have ended, update the worktree:

    cd /scratch/coop/theret/GraphAttention_xmgn
    git pull --ff-only origin x-meshgraphnet

If the earlier 250e campaign was never submitted, run:

    bash scripts/submit_xmgn_500e.sh

If both original 250e training runs and their queued jobs have ended, run:

    bash scripts/submit_xmgn_500e.sh --extend-250

The extension reuses the original _250e_v1 run directories and resumes to
500 cumulative epochs. Existing completed early evaluation sets are reused.
Incomplete or failed 250e training must first be recovered separately.
A fresh 500e campaign uses _500e_v1 directories. The one-epoch pilot is not
reused. Campaign job manifests are under XMGN_ROOT/campaigns. No changes to
the training architecture, split, learning rate, or sampler are made.
Do not update the worktree while its jobs are pending or running.

Collect compact results:

    XMGN_INCLUDE_FIELDS=0 bash scripts/collect_xmgn_analysis.sh


## Parameter-matched H200 campaign

Train both variants with width 200, depth 10 and 3,006,605 parameters.
The only model change relative to H128 is width; conditioning embedding
dimension remains 128. Keep the same M49 blocked split, periodic quotient,
geometry, noise, seed, FP32 policy, learning rate, batch/accumulation and
activation checkpointing. Use fresh run names with h200; H128 is preserved.

With no jobs active in this worktree:

    cd /scratch/coop/theret/GraphAttention_xmgn
    git pull --ff-only origin x-meshgraphnet
    bash scripts/submit_xmgn_h200_500e.sh

For each variant, train one real epoch, check parameter count, losses,
provenance, runtime and peak GPU memory, then exercise the trained checkpoint
on eight full 32^3 validation graphs with two Heun steps. This is a feasibility
gate, not a physical accuracy evaluation. The gate requires epoch compute
time <= 360 seconds (100 epochs <= 10 hours, leaving 2 hours margin) and
training/inference peak reserved memory <= 85% of device memory. It writes
h200_qualification.json in the run directory. The first epoch counts toward
the 500-epoch target and is resumed without modifying its checkpoint.

Five dependent training jobs resume to cumulative epochs 100, 200, 300, 400,
500. All save checkpoints every 25 completed epochs. Two evaluation jobs
then evaluate ten immutable checkpoints (50,100,...,500), using the canonical
180-realisation validation population, Heun 50, seed 5678 and batch 8.
At most two jobs from the campaign run at any time. A failed stage blocks its
dependent stages; inspect logs and the qualification report before recovery.
The 100-epoch allocations have a 12-hour cap, not a guarantee of completion.

The manifest is campaigns/m49_xmgn_h200_500e_v1/jobs.tsv under XMGN_ROOT.
Do not update the worktree until pending/running jobs finish. Collect compact
analysis (including H128 controls, qualification JSON, histories, metrics,
and job logs) with:

    XMGN_INCLUDE_FIELDS=0 bash scripts/collect_xmgn_analysis.sh

All data and checkpoints remain on scratch. No separate scalability or
1000-epoch H128 campaign is submitted by this launcher.
