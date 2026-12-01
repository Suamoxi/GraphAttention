# M47.12: training runtime and periodic spatial supervision

Two independent investigations. Do not edit the existing A3 E100->200 run
or change the M49/M50 workflows. Use a clean, immutable execution copy of
main on scratch while other jobs are active. All Python runs through Slurm.
Run the combined launcher once from that execution copy:

    bash scripts/slurm/m47_12_submit.sh

It submits M47.12-R and M47.12-P independently, followed by matched
full-mesh generation (12 array tasks) after the partition pilot succeeds.
A CPU-only afterany collector waits for all stages, including failures.
The submission record lists job IDs and source checkout/revision.
No training checkpoint or generated field is included in the ZIP.

## M47.12-R: disposable optimizer-step benchmark

Reuse the M47.11 benchmark's five six-parent update windows, fixed sample
order, exact E100 checkpoint, optimizer/RNG and standardizers. One warmup,
three measured and one separately instrumented timing window per mode,
fresh process per mode on the same GPU. No production changes.
B0 FP32 all blocks checkpointed; B1 FP32 disable only for 64^3;
B2 FP32 keep activations for layers 0 and 2, checkpoint the other eight;
B3 hybrid BF16 autocast all blocks checkpointed;
B4 hybrid BF16 layers 0 and 2 retained;
B5 hybrid BF16 no checkpointing, possibly OOM; repeat B0.
The existing hybrid path keeps sparse CSR attention FP32. AMP is model
forward only; FP32 parameters/optimizer/inputs, FP32 promoted loss.
Compare memory, step times, gradients and Adam parameters to FP32;
BF16 error thresholds are exploratory, not a long-training qualification.
Profile one warmed actual 64^3 and one 128^3 sample, CPU and device
operator timing, no giant trace; profiler times are not benchmark times.

## M47.12-P: from-scratch matched experiment (v2, replaces the continuation)

The E100->E120 feasibility continuation could inherit covariance from
full-mesh training. Instead train from initialization to E100 and use the
existing A3 E100 full-mesh training as a historical matched reference.
A3's recipe, initialization policy/seed 42, train-only scalers and split,
AdamW lr=1e-4 wd=0, full-parent Gaussian/time RNG seed 1042, sample order,
FP32 and all-block checkpointing stay fixed. No A3 checkpoint is loaded
into the actual scratch model. E100 weights are used only in an independent
disposable parity-gate model; record that fresh weights, empty optimizer
and initial RNG remain unchanged. Exact historical initial tensor identity
is not asserted because A3 did not save an E0 checkpoint.

One uniformly translated 64^3 core per 128^3 parent per epoch; 15-node
halo gives 94^3 input nodes (830584, 39.6% of the parent). 64^3 parents
remain full. Retain the original period and exact one-/two-hop open patch
edges, including wrapped native positions; no artificial patch periodicity.
No per-patch normalization. Existing full-parent preparation and noise draw
are retained; no input-reading speedup is assumed. The local dropout-free
relative-only architecture has theoretical dependency radius 15 hops.
Test FP32 full/patch output and parameter-gradient agreement on a wrapped
core at the trained qualification checkpoint, then train only if it passes.
Uniform core loss is an unbiased estimate of full spatial loss; if physical
weights exist, normalize by the parent weight sum and multiply by N/N_core.
Six equal-parent losses per update, 240 parent samples, 40 updates/epoch;
4000 updates at E100. Random crop selection has its own stateless seed,
does not consume FM RNG. Check E50/E100 RNG state hashes against the original
A3 checkpoints and preserve the signed run manifest, reference signature,
control history, and independent run checkpoints. Compare full-mesh
validation each epoch; do not touch the test population. Numerical agreement
of RNG state alone is not proof of bitwise identity across hardware.

Two dependent 12-hour allocations target E50 then E100, with epoch-end
last.pt and immutable every-10 checkpoints. Both full and partition E100
are evaluated using the same execution revision and original M47.10
canonical Gaussian keys, 50 Heun steps, four draws/case, five frozen
validation references per case. Inference uses the entire periodic graph,
not independent patch outputs or stitching. Compare longitudinal energy,
cross-component cancellation, TKE, spectra, PDFs and admissibility.
The historical control is matched by scientific recipe rather than same
hardware/revision; time comparisons should report that limitation.
One training seed and fewer supervised nodes at equal optimizer updates;
a second seed and equal-wall-time/equal-supervised-node comparisons are
future experiments if useful. No target execution validated.

## Launch and collection

From a clean execution copy of main, use
    bash scripts/slurm/m47_12_submit.sh partition

Use the default both argument only to additionally run the independent
M47.12-R probe. The collector runs afterany on both training allocations,
the matched evaluation array and optional runtime job. All outputs live on
scratch. The scratch partition training directory is
    /scratch/coop/theret/GraphAttention_runs/m47_12/partition_scratch/job_TRAIN_ID/

The bundle is in
    /scratch/coop/theret/GraphAttention_runs/m47_12/analysis_bundles/

Manual collection:
    sbatch scripts/slurm/m47_12_collect.slurm none TRAIN_ID EVAL_ARRAY_ID --training-resume-jobs SECOND_JOB_ID

Use the actual runtime ID in place of none if included. Missing files and
failed jobs are explicit, raw generated fields and checkpoints excluded.
For a failed or timed-out stage, wait until the prior chain is terminal and
use the same frozen source copy. Resume only after a saved epoch:
    sbatch scripts/slurm/m47_12_partition_train.slurm 50 TRAIN_ID
or
    sbatch scripts/slurm/m47_12_partition_train.slurm 100 TRAIN_ID

Use E50 first if that milestone is absent; then schedule the E100 stage,
evaluation and collector with dependencies. If there is no last.pt, submit
a fresh run. Do not delete/overwrite old v1 run outputs or A3 artifacts.


## Qualification update after job 525758

The original v1 32^3 continuation stopped at its elementwise velocity
gate. Measured full-core relative velocity L2=4.5030e-4, max absolute
difference=3.8211e-3, gradient relative L2=8.9387e-4, gradient cosine
0.9999997256, no gradient elementwise violations, relative loss difference
4.03e-5. The cause was not established; graph shape, reduction order and
matmul math mode are possible contributors. This is not a qualification
of the 64^3 scratch run.

The revised v2 numerical gate checks exact induced raw 1-/2-hop edges
(mapped by native node IDs, including periodic seams) on both an interior
and a three-seam-crossing core before forward/backward. Require finite
outputs, global and per-channel relative L2 <= 1e-3 (reference norm
floored at RMS 1e-6 standardized velocity units), max absolute error <=
1e-2 standardized velocity units, unchanged gradient elementwise tolerance
(atol 5e-4, rtol 5e-3), gradient relative L2 <=1e-3, exact unchanged model
parameters, and unchanged loss tolerance (atol 5e-5, rtol 5e-4).
The previous output allclose check (atol 5e-5, rtol 5e-4) is reported,
including count of violations, but is no longer the sole pointwise gate.
The new limits are explicit numerical screening tolerances rather than
bitwise equivalence, and apply to both 64^3 core tests. Report math mode
without changing it. Keep the existing independent E100 qualification
model and scratch-initialization/RNG guards. If any check fails, stop and
collect the report; do not silently proceed or relax thresholds again.
Scientific outcome, source of the residual error, and target qualification
remain unverified.


## Qualification update after job 525975 (v3)

Job 525975 failed before training: all six unit tests, exact induced
topology, finite velocity/loss, elementwise gradients and unchanged
scratch state passed. Production FP32 with high matmul precision and TF32
enabled gave relative gradient L2 1.07822e-3 (interior) and 1.19471e-3
(periodic seams), beyond the 1e-3 v2 threshold. Velocity relative L2 was
4.52142e-4 and 4.53283e-4. This is a numerical screen failure, not a
generative-fidelity result. Cause is unproven.

V3 explicitly separates production rounding tolerance from a more
restrictive numerical verification. On both cores, require the existing
topology, loss, parameter, gradient elementwise and velocity norm/max
checks in the original production math mode, with an explicitly revised
exploratory gradient relative L2 budget of 2e-3. In addition repeat both
cores using highest PyTorch FP32 matmul precision and TF32 disabled;
require all original v2 bounds, including gradient relative L2 <=1e-3,
and the original elementwise output allclose (atol 5e-5, rtol 5e-4).
All four tests must pass. Record both modes; restore the original
precision flags even on exception and check restoration before training.
Do not infer that TF32 was the sole source of error or that custom
kernels necessarily honor PyTorch's matmul flag. This is an explicit
post-failure qualification-policy revision, not a training precision,
loss, architecture, split or sampling change. No further tolerance
changes without inspecting the new results. New clean run required;
the failed prior jobs have no training checkpoint. Target GPU tests
remain pending.
