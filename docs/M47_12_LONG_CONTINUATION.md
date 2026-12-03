# M47.12 A3/P1 continuation and checkpointing benchmark

Run from the clean idle normal main checkout:
    bash scripts/slurm/m47_12_submit_long.sh all 526110

The independent benchmark runs on P1's immutable E100 checkpoint, same
six-parent updates, fixed crops and full-parent RNG, FP32. Fresh processes
on one GPU: checkpointed, uncheckpointed, repeated checkpointed; one
warmup and three measured updates each. Compare losses, gradients,
post-Adam parameters, peak allocated/reserved memory, timing and RNG.
OOM or failed numerical parity is recorded, never changes production.
Use benchmark alone or train alone instead of all when appropriate.
The benchmark ZIP is automatically collected without waiting for training.

A3 continues E200->250->300, P1 E100->150->200->250->300. Each allocation
has 12h limit, and existing epoch-end atomic last.pt plus immutable
every-10 milestones support retry. Each stage restores optimizer and RNG.
Do not change active checkouts. On interruption let the dependent chain
reach terminal state, then run the same launcher with train instead of all;
completed milestones are skipped. No claim of automatic preemption recovery.

P1's original signed v2 E0-E100 manifest is kept, including original
reference checkpoints and qualification. Reviewed continuation audits
record the new source and stage. The A3 conservative guard permits only
exact reviewed optional global/hybrid model and M51 blobs; these are not
enabled in A3/P1. Historical model recipe, initialization, scalers,
sample order, FP32/all-block checkpointing and loss remain unchanged.
RNG alignment at later P1 evaluation is checked against the corresponding
A3 epoch checkpoint, without coupling the training schedules.
No production acceleration adopted from the disposable benchmark.

After both runs reach E300, plan full-mesh evaluation of both at E200,
E250, E300, plus A3 checkpoints closest in cumulative epoch GPU hours
to P1 E200/E300. Nearest times use actual histories and existing 10-epoch
milestones, with residual time mismatch recorded; no extrapolation.
Epoch timing includes validation but excludes queues and other overhead
outside epoch timers. E100 comparison already available. Eight entries
times six cases, four matched Gaussian draws/case, 50 Heun steps, frozen
validation references; no test set. Fields stay on scratch. Comparison
requires common evaluation revision, reference metrics, noise hashes,
original A3 signature and correct independent checkpoint signatures.
The CPU afterany collector writes a compact ZIP with manifests, reports,
histories, metrics and logs, including missing files; no checkpoint or
large field files. Results are in m47_12/analysis_bundles. Target execution
of the extension and new benchmark remains unvalidated.
