# M47.10: A3 continuation to 200 completed epochs

Purpose: test whether longer training helps learn cross-component spatial
covariance. No change to the objective, architecture, topology, precision,
condition, optimizer, RNG, data or train-only scaler. Keep A1/A2 at 100.
M49 is motivation, not evidence that the A3 DNS distribution will improve.

Starting evidence: A3 epoch 100, 4000 optimizer updates. Mean wall time
of last 20 epochs in job 524458's evaluation bundle was 659.557 s.
50 epochs therefore take about 9.16 hours before setup/checkpoint overhead.
Use two sequential GPU allocations, 12 h each, with cumulative targets
150 and 200. Keep every 10-epoch milestone and last/best. No test-set
access or replacement of existing immutable milestone checkpoints.

On a clean idle main checkout:

    cd /scratch/coop/theret/GraphAttention
    git pull --ff-only origin main
    bash scripts/slurm/m47_10_submit_a3_200.sh

Launcher requalifies the existing data and GPU using scoped code/input hashes,
archives previous preflight reports, submits stage 150 and stage 200
with afterok dependencies (cancel on invalid dependency), and a CPU-only
collector with afterany on all submitted stages. If 150 already exists
it skips the first stage. Rerun after a timeout once jobs are terminal;
last.pt and the required starting milestone are checked. The resume
guard preserves the original signature and records execution revision.
Do not update the checkout while pending or running jobs depend on it.
If 200 already exists the launcher refuses redundant training.

Automatic ZIP appears under the existing campaign analysis_bundles/
directory. For manual collection after the jobs finish:

    sbatch scripts/slurm/m47_collect_analysis.slurm m47_10 --training-jobs JOB1 JOB2

Include preflight IDs if desired; the collector captures host Slurm
accounting and available logs, histories, split, signatures, reference
audit and preflight reports. No model checkpoints or raw fields in ZIP.

This is a training-only continuation. Physical evaluation of A3 at
150 and 200, with matched epoch-100 Gaussian cores and frozen validation
references, is a separate follow-up; training MSE alone cannot establish
cross-component covariance recovery. No optimization changes are enabled.

## Concurrent campaign development

Job 524698 failed before the GPU optimizer step: the mesh report and GPU
preflight identities differed. Protocol v2 records each actual Git SHA,
but matches the relevant code tree hash and all input identities rather
than requiring the entire repository SHA to remain identical. An unrelated
M49/M50 script or documentation commit no longer invalidates A3. Changed
shared library/model/task code, frozen input hashes or the training recipe
still invalidate qualification; reports print the mismatched fields.
The resume check compares the conservative training dependency scope to
the reviewed revision plus exact relocated checkpoint helper/trainer blobs.
The existing manifest, optimizer, RNG and checkpoint checks are unchanged.

The same three checkpoint I/O helpers are used by both trainers through
a shared module. M49 Full DiT continuation excludes only the M47-specific
resume guard from its shared-source comparison and verifies the reviewed
checkpoint I/O blob. This is a software-only isolation change; no scientific
equivalence or target-GPU performance result is asserted.

Do not pull over any running or queued jobs using the checkout. Remote
commits alone cannot change it; preflight compatibility across unrelated
changes is not permission to modify a live process's source tree.
