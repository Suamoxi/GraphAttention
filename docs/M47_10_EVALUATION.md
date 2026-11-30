# M47.10 fixed-milestone A1/A2/A3 generation evaluation

Run from the normal clean main checkout after jobs using it have finished.
No scientific training checkpoint or run manifest is modified.

    cd /scratch/coop/theret/GraphAttention
    git pull --ff-only origin main
    bash scripts/slurm/m47_10_submit_eval.sh 60 anchor

This submits three independently scheduled GPU array tasks, one per arm
for Re54/Ma0.2. Repeat on the same validation case at epoch 100 when all
three immutable milestones exist. To cover all six regimes:

    bash scripts/slurm/m47_10_submit_eval.sh 100 all

Each task uses one Grace GPU, four CPUs and a four-hour limit; maximum
three concurrent by default. Override M47_10_EVAL_CONCURRENT if needed.
All tasks check submitted Git revision before execution. Do not pull
changes during any pending/running job using that checkout.

Every arm restores the exact recorded mesh policy, model recipe, physical
references, data inventory and train-only standardizers. Four independent
iid Gaussian draws in Cartesian core order are matched across arms and
epochs; A1 has additional independent random draws on stored duplicate
nodes. Never tie these duplicates, project velocities or modify endpoints.
Heun 50 steps, seed 20261116, no stochastic correction. Explicit source
uses the existing Flow Matching sampler. Source core hashes confirm
matching; it is a new canonical key convention, not a byte-for-byte match
to earlier native-order M47.2 draws.

Five original validation snapshots per case, never test physical fields.
Reference metrics use the original endpoint-inclusive source; all spectral
and PDF comparisons use the same unique grid and physical spacing.
Velocity computed from conservative fields only where the unique-grid
state is finite and density positive; invalid internal energy is separately
counted. No clipping or replacement of failed draws. Report full and
trimmed divergence/curl, raw Nyquist-sphere spectral tensor with weighted
cross cancellation, TKE, periodic wrap increments, actual duplicate
endpoint error (A1 only), physical-velocity and nondimensional-conservative
PDFs. Per-realization PDF histograms use fixed DNS mean/std and a
deterministic 8192-node subsample; outside-range probability is retained.
Four generations are exploratory. All six regimes are represented in
training, so this is not extrapolation to unseen regimes.

Generated nondimensional conservative fields saved by default as canonical
Cartesian arrays on scratch (A1 includes endpoints). Disable with
M47_10_STORE_FIELDS=0. No large fields are included in upload archives.

The evaluation launcher automatically submits a CPU-only Slurm collector
with an afterany dependency on the entire evaluation array. To collect an
already-terminal array again, run:

    sbatch scripts/slurm/m47_collect_analysis.slurm m47_10 ARRAY_JOB_ID

The collector creates comparison.json and comparison.csv, checks
common provenance and paired core hashes, retains per-draw differences,
includes missing/failed tasks and logs, and gathers original training
histories and signatures. One compressed ZIP appears at:

    /scratch/coop/theret/GraphAttention_runs/m47_10_relative_periodic/analysis_bundles/

For training-only results, omit the job ID:

    sbatch scripts/slurm/m47_collect_analysis.slurm m47_10

No GPU results or numerical test success are claimed until the jobs execute.
