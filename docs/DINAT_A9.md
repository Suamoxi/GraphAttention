# A9: full rotary, no relative bias

Train only A9 on the frozen M49 periodic LES case. Same split, standardizers,
seed, batch/accumulation, width, depth, exact-hop schedules, FP32, GELU,
optimizer and flow-matching objective as A2. A9 rotates all 32 head channels
and has no learned displacement bias. The first eight pairs per head
are exactly A2's wavevectors; the other eight draw from the same physical
wavelength/direction library, avoiding duplicate unit-box reciprocal
modes. This is a new scheme, leaving earlier configurations unchanged.
The pure path uses score_bias=None and bypasses edge_displacement creation.
Legacy partition executors remain unqualified.

Use the existing modernization checkout only after any pending/running
jobs using that checkout have completed. From the login node:

    cd /scratch/coop/theret/GraphAttention_modern
    git pull --ff-only origin dinat-modernization
    bash scripts/slurm/submit_dinat_modern_a9.sh

The single-arm dependency chain runs focused CPU/CUDA tests and the existing
full-size memory gate, then trains from scratch for 500 epochs (checkpoint
every 25), then generates at 50,100,...,500 with the existing M49 evaluator.
Array cap one for A9 evaluations; no A8, no new Full DiT training. Existing
memory gate enforces exact runtime/hardware and frozen revision; if it fails,
training is not launched. No mutation of previous runs or main. Do not
change the modernization checkout while these jobs are pending or running.

The existing Full DiT RoPE is an empirical reference: axial harmonics,
30 rotated channels, no learned relative bias. A9 uses 32 channels and
mixed directions. This is NOT a strictly matched connectivity ablation.
A2 vs A9 changes both bias and rotary fraction. Use E300 for equal epochs
and actual GPU-hour budgets for equal-compute comparisons. Report total
velocity kinetic-energy spectra, TKE and admissibility; retain other
historical diagnostics. No superiority or speedup claimed before results.

After completion use existing scripts/collect_dinat_modern_analysis.sh.
The job IDs are recorded in the qualification directory. Implementation
requires Grace qualification; do not interpret a successful Git push as
successful GPU tests or training.
