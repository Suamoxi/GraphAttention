
# M49 periodic Full DiT extension

Scientific hypothesis: the periodic quotient and relative positional interaction
may reduce nonphysical seam errors in global attention. No learning improvement
is assumed. Two independent variants, both original linear iid Gaussian Flow
Matching, original adaLN-Zero, 128 hidden channels, 4 heads, 10 layers, effective
batch 16, seed 42, exact M49 periodic training scalers and blocked split.
No test population is read. All global attention pairs including self are
retained. Comparison with DiNAT still differs in coverage and self edges.

## Geometry and positional interaction

Require a complete uniform cubic periodic quotient, one common nondimensional
period per packed batch, obtained from existing physical mesh metadata. Map
coordinates to integer lattice indices (tolerance 5e-4 of a cell), verify
bijective coverage. No dependence on exporter numbering. Displacement is
source minus query modulo the side; minimum-image tie at -L/2 on even grids.
Geometry and rotary phases are computed once per forward, shared by blocks.
No absolute coordinate projection is evaluated; its inactive parameters are
retained for exact shared initialization. Nonperiodic and incomplete lattices
are rejected. This is not a general arbitrary-mesh implementation.

A: score q_i dot k_j / sqrt(d) + b_h(d_ij), b is the same MLP shape as DiNAT.
One differentiable table per layer, evaluated on N distinct displacement
vectors. FlexAttention score_mod indexes the table inside the kernel. A
separate exact query-tiled SDPA path uses the same table and all keys, with
bounded 128-query tiles and checkpointed backward; it may use math SDPA
within a tile. No automatic fallback. FlexAttention training must pass a
CUDA reference test with nonzero captured table gradient on the installed
runtime. This is not guaranteed by the Python interpreter version.

B: fixed periodic axial RoPE, harmonics 1,2,4,8,12 on each axis (five
adjacent channel pairs per axis, two of 32 head channels unrotated).
Phase 2*pi*m*n/side, computed FP64 then cast. Rotation before SDPA; never
permit full CUDA math fallback. The selected harmonics are a project
design choice, not a claim of optimum frequencies. Reject aliased
harmonics at or above Nyquist. Reuse the phase/rotation functions for a
future DiNAT-RoPE comparison after agreeing on conventions.

Both variants use identical shared Full DiT initialization from seed 42;
bias parameters separately seeded with 43; Flex and tiled initial states
match exactly. The new geometry MLP initialization is not asserted
bitwise identical to historical DiNAT. Periodic translation equivariance
does not impose isotropy, divergence-free velocity, or conservation.

## Qualification first

Use existing production accumulated optimizer trial with the first 16
training snapshots, two warmup and three measured updates, three
validation-mode forward calls on these same training snapshots. FP32,
no change to matmul flags. Try microbatch 8, then 4 or 2 only if no
safe result. Record peak allocated/reserved memory, median throughput,
estimated epoch time and environment; limits 85% allocated/90% reserved.
These are performance trials, not scientific training results.

On idle clean main, submit scripts/slurm/m49_periodic_full.slurm array
0-2 (0=bias flex, 1=bias tiled, 2=RoPE). Collect afterany with
M49_PFULL_JOB=<array_job> sbatch scripts/collect_m49_periodic_full.sh.
If Flex fails, its failure does not invalidate either independent arm.
Do not start training before reviewing the three results.

For subsequent training, set M49_PFULL_PHASE=train,
M49_PFULL_BENCHMARK_JOB=<array_job>, M49_PFULL_MAX_EPOCHS=<cumulative
multiple of 5>; select only qualified array indices, --time=12:00:00.
Requires same runtime, frozen configuration and safe memory selection.
A projected remaining compute time >10 h is rejected; actual wall time
still depends on measured throughput and I/O. M49_PFULL_RESUME=1 for
ordinary strict cumulative continuation. For generation, phase=eval,
M49_PFULL_EPOCH=<immutable milestone>, M49_PFULL_EVAL_BATCH=<size>,
use existing validation Heun-50 seed5678 evaluator, not test.
Output under GraphAttention_runs/m49_periodic_full. Collect all phases
using M49_PFULL_PHASE, M49_PFULL_JOB, M49_PFULL_INDICES (space-separated),
and M49_PFULL_EPOCH for eval. Collector excludes checkpoints and fields.

Tests: tests/unit/test_m49_periodic_full_dit.py. Verify dense vs tiled
output and gradients, CUDA Flex vs tiled output/gradients, periodic
translation, consistent renumbering, unequal packed graphs, shared
initialization, and actual FM train/sample interface. GPU qualification
and scientific outcome pending.


## FlexAttention debugging: Grace job 527207_0

The first CUDA test failed before the real-mesh benchmark in
PyTorch 2.7.0a0+7c8ec84dab.nv25.03: the score modification mixed scalar
tensor indices with a Python integer axis index, producing
aten._local_scalar_dense in the fake-tensor joint graph trace. The upstream
7c8ec84dab implementation of TransformGetItemToIndex rewrites only
all-tensor indexing; learnable bias tests are present in that revision.

The corrected Flex-only execution derives canonical Cartesian permutations
from the qualified integer geometry once per network forward. Q, K, V are
gathered into canonical order and the attention result restored to native
order. A score_mod uses modular integer arithmetic on flattened attention
indices and a single all-tensor lookup of the same differentiable table.
Compilation uses fullgraph=True, with no silent eager or dense fallback.
The minimum-image equation, trainable parameters, initialization, RoPE and
tiled paths are unchanged. Permuting reductions may alter roundoff.

Qualification: exhaustive integer-index and permutation parity on small
odd/even cubes, fixed-bias CUDA Q/K/V backward, trainable-bias CUDA backward
on 4^3 and 8^3 nodes (4 heads, 32 channels/head), compared against the
unchanged tiled reference with the existing tolerances. The latter tests
must produce nonzero bias gradients. The target benchmark runs only if
these tests pass. Inductor and Triton caches for this arm live on scratch.
CUDA support and throughput remain unverified until the new job runs.

## Staged E300 periodic Full DiT campaign

After active jobs using the checkout have finished, update clean main and
run `bash scripts/slurm/m49_submit_periodic_full_300.sh`.
The script submits relative bias Flex (benchmark 527274, index 0) and axial
RoPE (benchmark 527207, index 2) as independent chains to cumulative E300,
with at most 25 epochs per 12-hour allocation. It inspects only existing
history/checkpoint file metadata on the login node. The zero-based history
last epoch plus one determines the next cumulative multiple of 25; the
actual last.pt and frozen configuration are validated by the existing
training runner inside each allocation. Existing incomplete directories
without checkpoint/history, active periodic-Full jobs, or ambiguous state
are rejected; no output is deleted or overwritten. It uses the original
benchmark for strict-resume config parity. If a previous run used a
different benchmark, inspect its frozen config rather than bypassing checks.
Final E300 Heun50 validation and one archive per variant include all new
stage logs, benchmark report, training history and physical metrics.
Set M49_PFULL_EVAL_AT_END=0 for training-only submission. Failures cancel
dependent stages; collection still runs after any terminal state. User must
review job state after partial submission failures before resubmitting.
The epoch limit is now 300, with the original 10-hour estimated compute gate.
No model equations, initialization, or numerical precision changes.
