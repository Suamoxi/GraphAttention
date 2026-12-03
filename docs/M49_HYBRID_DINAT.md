# M49 nine-layer hybrid DiNAT

Hypothesis: direct global communication in the middle of a sparse DiT may
improve long-wavelength statistics without ten global layers. Opt-in
`model.full_attention_layers: [5]` uses one-based positions. Experiment:
9 blocks with effective topology (1,2,1,2,full,1,2,1,2). All use the same
minimum-image relative geometry bias equation, original adaLN-Zero,
128 hidden channels, 4 heads, linear iid Gaussian Flow Matching, periodic
quotient, physical nondimensionalization, frozen periodic M49 split and
scalers, effective batch 16 and seed 42. The middle block replaces sparse
attention with the qualified canonical-order FlexAttention module. All
weights, including the geometry MLP of that block, are initialized exactly
as a depth-matched sparse model with underlying schedule
(1,2,1,2,1,1,2,1,2). Global attention includes self pairs, unlike the
original sparse blocks; this is part of the coverage intervention. No new
parameters. RoPE is unchanged. No dense mask or full edge list.

The new hybrid is qualified only for complete uniform cubic periodic
lattices with the same nondimensional box length within each packed batch.
The global layer needs no explicit dense edge list. Coordinates, canonical
ordering and bias lookup table geometry are prepared once per forward.
Unequal packed graph sizes use separate attention groups. Missing period,
absolute positional embedding, non-3D, dropout and invalid layer indices
fail explicitly. No arbitrary-mesh full relative bias or half-domain
adjacency is implemented.

Reuse existing periodic Full DiT qualification/training/evaluation
launcher and collector, array index 3 (explicit submission only).
Benchmark before training: actual optimizer trial on the frozen first
16 training IDs, same safety thresholds and effective batch as M49.
Hybrid benchmark record also preserves geometry configuration.
Choose cumulative training milestones based on measured time and the
existing 10h estimated compute gate; <=300 cumulative epochs for hybrid.
The other arms also support E300 (see M49_PERIODIC_FULL_DIT.md); run names are unchanged.
Immutable numbered checkpoints every 5 epochs, ordinary strict resume,
validation-only Heun50 seed5678 evaluation.

Run name m49_pfull_hybrid_fp32_h128_l9_h4_seed42_blocked50
under GraphAttention_runs/m49_periodic_full/training.

Test gates: matched full and sparse parameter keys/values, actual layer
dispatch, CPU tiled reference for shuffled/unequal packed graphs,
translation, checkpointing and gradients, CUDA end-to-end Flex vs tiled
reference, existing learned-bias backward and hop-schedule tests. CUDA
target benchmark remains required. No runtime or statistical advantage
is asserted before measurement.

Scientific comparison: original 10-block periodic DiNAT and 10-block
periodic Full DiT are references, but a nine-block purely sparse
control with the same underlying schedule is needed to isolate the
effect of replacing the middle attention module from network depth.
No new depth-control campaign is automatically launched.
