# M47.11: actual A3 runtime and immutable topology benchmark

Benchmark-only, no scientific training changes. M47 already established
the indexed-conditioning backward bottleneck and no advantage of packed
heterogeneous graphs over sequential accumulation.

GraphTaskCollator caches host mesh topology, but packing allocates new
edge tensors. task_batch_to_device transfers them again. DiNAT holds
one version-checked CSR cache entry per hop, so alternating six meshes
evicts previous entries. Test reuse of GPU static geometry and the
existing CSR builder's output separately. Relative displacements and
host collation remain unchanged.

On Grace, clean main with no jobs concurrently using the checkout:

    cd /scratch/coop/theret/GraphAttention
    git pull --ff-only origin main
    sbatch scripts/slurm/m47_11_runtime_benchmark.slurm

Default immutable A3 epoch_0060.pt: same frozen dataset, references,
standardizers, recipe, AdamW state and training RNG in every process.
Override M47_11_EPOCH=100 only if that milestone exists. Same 30 frozen
training IDs in balanced-case order, three 64^3 and three 128^3 per
optimizer step. No test fields or original checkpoint writes.

| Mode | GPU static tensors | CSR per mesh | Activation checkpointing |
|---|---|---|---|
| baseline | no | no | on |
| device | yes | no | on |
| cached | yes | yes | on |
| baseline_no_checkpoint | no | no | off |
| cached_no_checkpoint | yes | yes | off |
| baseline_repeat | no | no | on |

FP32, original Triton backend, sequential single-graph microbatches,
equal-sample AdamW step per six graphs. One cold window, three timed
steady-state windows and one extra-sync detailed window. Fresh process
per mode on the same allocated GPU, using four allocated CPUs to match
M47.10. Repeat the baseline after all candidates to diagnose page-cache
warming and timing drift; prefer this control for speedup comparisons.
Candidate failures/OOM are retained;
baseline failure stops the comparison. Six-case cache scope is bounded;
not a policy for arbitrary changing unstructured meshes.

Outputs: /scratch/coop/theret/GraphAttention_runs/m47_11_runtime/job_JOBID/
Collect all available analysis inputs, including failed-mode logs and
Slurm accounting, into one compressed upload after the job:

    sbatch scripts/slurm/m47_collect_analysis.slurm m47_11 JOBID

The collector uses a CPU-only Slurm allocation. If the benchmark is still
running, add --dependency=afterany:JOBID to sbatch. The ZIP is created in
the campaign's analysis_bundles directory on scratch.
It includes a manifest listing missing files (including for failed jobs).
Keep audit_step_*.pt on scratch unless parity investigation is needed.

Breakdown: HDF5/variant reduction, host collation, device transfer,
standardization, FM problem creation, forward/loss (nested CSR lookup
and construction timing in detailed window), backward, scalar extraction,
optimizer, residual. Extra synchronization only in detailed window.
No TensorBoard/epoch validation or epoch-end checkpoint costs; HDF5
page cache is uncontrolled, so compare both initial and repeated baselines.
Use actual CUDA-reported device capacity,
not GH200 product name or host RAM.

Full gradients (atol=5e-4, rtol=5e-3), post-AdamW parameters
(atol=3e-6, rtol=2e-4) at two warm steps, and all per-sample losses
(atol=5e-5, rtol=5e-4) checked against baseline. Verify observed cache
hits, peak allocated <=85% and reserved <=90% of CUDA-reported memory.
Short probe is not long-run numerical or memory qualification. Do not
enable production changes automatically.
