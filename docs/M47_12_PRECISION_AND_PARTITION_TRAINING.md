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

## M47.12-P: first controlled continuation

E100 to E120, compare to the immutable full-mesh A3 E120 milestone.
One random torus translation of a 32^3 core per 128^3 parent per epoch.
15-cell halo (5 one-hop and 5 two-hop blocks), read cube 62^3; open patch
edges using exact 1/2-hop Cartesian offsets, periodic original positions
and original nondimensional period. Core and halo may cross original seam.
64^3 parents remain full. No per-patch normalization, changed physical
condition, artificial crop periodicity, or changed weights/RNG time path.
The full physical batch is still read and prepared, with the original
full-size Gaussian draw; only the model's large-graph computation and
supervision are reduced. No claim of data-loader/host-memory optimization.

Relative-only nodewise-normalized, dropout-free local architecture permits
an exact receptive-field halo. On the first real 128^3 case test full
forward/core-only backward vs cropped forward/core-only backward at
identical weights and path point, with wrap seams. Stop if strict FP32
forward and gradient tolerances fail. CPU test verifies seam topology,
native node permutations, weighted core estimator.

Core loss is the uniform channel mean over the sampled core; if node
weights are present multiply by N/N_core and normalize by parent weight
sum, which is an unbiased estimator under uniform translated cores.
Six equally weighted parent losses per update, 240 parent samples and
40 updates per epoch, same seed/order and full-parent FM RNG draws.
The frozen parent train/val split and standardizers are retained.
20 extra epochs / 800 optimizer updates. Full-mesh deterministic
validation every epoch, no test-set access. Checkpoint every 10 epochs.
The new signed partition manifest binds parent checkpoint and scaler
hashes; no modification to the original run_signature or original E120.
No claim of equivalence to full training: substantially fewer supervised
nodes, different gradient variance, one seed, inherited E100 weights.
A fresh-from-scratch matched experiment is needed to test learning global
covariance from initial weights. Same number of optimizer updates is not
the same number of supervised nodes.

Evaluate full E120 and patch E120 on the full periodic A3 graph using the
original M47.10 matched Gaussian source keys, Heun-50, 4 realizations per
case and 5 original validation references. Compare longitudinal energy,
cross-component cancellation, TKE, spectra, PDFs and admissibility.
No patchwise inference or stitching. Raw generated fields remain on scratch.

## Collection and recovery

Automatically generated ZIP in:
    /scratch/coop/theret/GraphAttention_runs/m47_12/analysis_bundles/

Manual collection after the jobs terminate:
    sbatch scripts/slurm/m47_12_collect.slurm RUNTIME_ID TRAIN_ID EVAL_ARRAY_ID

Partial failures are included (missing list and diagnostics). If the
partition run is interrupted after a saved epoch, use the same frozen
execution copy:
    sbatch scripts/slurm/m47_12_partition_train.slurm ORIGINAL_TRAIN_ID

After successful resume, submit a fresh evaluation array with the same
original training ID (dependency afterok on the resumed job if pending).
Then pass the new evaluation ID and --training-resume-jobs RESUME_ID
to the collector. Do not overwrite or delete original output directories.
Target cluster tests and numerical/physical results are pending.
