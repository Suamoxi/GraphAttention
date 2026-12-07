# M47.13: trajectory, ensemble and global-mode investigation

Evaluation-only project adaptation/hypothesis. No model parameters, data
membership, training scalers, optimization or default sampler behavior change.
Reuse the M47.10 frozen data/checkpoint/signature contract and the M50.4
spectral_layout, transform, bilinear, observed and aggregate functions.
Use the normal main checkout, with no change while jobs use it. Save on scratch.

## Launch and collection

Run from the clean idle main checkout after a fast-forward pull:

    bash scripts/slurm/m47_13_submit.sh trajectory

Review the archive before launching subsequent independent phases:

    bash scripts/slurm/m47_13_submit.sh diversity
    bash scripts/slurm/m47_13_submit.sh intervention

Each submission runs CPU reference tests, then a GPU array capped at two tasks,
then an afterany CPU collector. Every Slurm allocation declares GRES explicitly.
The output prints the single archive path under GraphAttention_runs/m47_13/analysis_bundles.
No training or checkpoint files are written. No raw fields or checkpoints in ZIP.
The collector includes missing artifacts, statuses, manifests, per-draw
diagnostics and logs even if a task fails. The preflight tests run on Grace;
target performance and end-to-end CUDA numerical behavior are not yet qualified.

## Phase 1: trajectory screening

A3 E200/E300, P1 E250/E300, all six regimes, four historical paired Gaussian
source keys each; 24 tasks, 96 observed 50-step Heun generations. Extra plain
generation for the first draw of each task verifies terminal observer parity
(rtol=atol=1e-4; also record max abs and RMS). Failures or parity mismatches
mark review_required rather than silently asserting comparability.
M47.10's sample seed and unique canonical Gaussian source are retained.
At every accepted step including 0 record standardized global means. At the
14 M50.4 observation steps compute the three rates using the existing
task-owned model velocity on accepted generated and prescribed states,
and exact derivative x1-x0 on prescribed states. The target is an independently
selected validation snapshot (fixed seeded permutation of the five IDs, first
four for the four draws); source and target sharing is for probability path
comparison, not reconstruction. Also compute the analytical zero-mode
variance from all five validation means and unit source variance 1/N.
The observer never changes the state or solver.

For Q=x^T A x, dQ/dt=2 x^T A v. Momentum spectra use nondimensional momentum
scales, nonzero bands as in M50.4, exclude all Nyquist planes from projected
momentum power and report excluded power. Alignment is cross/(sqrt(Qx Qv)),
undefined for zero norm. For zero-mode z, lambda=Cov(z,vbar)/Var(z);
center the ensemble before computing the covariance. Zero variance is
undefined, not replaced by zero. The empirical reference and analytic
reference can differ due to finite sample size. Population variance ddof=0
for path rates; sample dispersion ddof=1 for endpoint diversity.
Physical integrals are reconstructed from standardized means with the stored
training affine inverse and rho_ref, U_ref and periodic physical volume;
units kg, kg m/s, J. No assumption of conservation in generative time.

Use 8192 canonical nodes per draw and time; exact empirical sampled W1 in
standardized units, fixed histogram tails, mean/std/skew/kurtosis,
joint 2D conservative histograms and covariance. Physical admissibility
uses the existing M47 convention; kinetic/internal energy densities use
rhoE - |m|^2/(2rho), with invalid density excluded and counted.
Velocity spectra computed only if density is positive on the entire grid;
no EOS assumption or physical temporal derivative. Joint energy moments
and quantiles use the positive-density subset, including negative internal
energy for diagnosis. Not an exact full-population joint PDF.

## Phase 2: endpoint ensemble diversity

Same four checkpoints/six regimes, 30 independent paired draws per task.
Regenerate the first four historical keys for direct parity comparison;
do not silently reuse unverified fields. 720 generations (96 repeated keys
relative to phase 1). Frozen five validation snapshots remain separate
from a descriptive cohort of every third chronological qualified training
counter (14 snapshots if consecutive). No test or embargo reads. Counter
spacing is not physical decorrelation. No independent larger holdout exists
in the qualified data; additional trajectories require separate qualification.

Full-grid centered physical velocity cross-correlation with normalization
by the L2 norms; compute lag-zero and signed maximum over all periodic
shifts using real FFT, retaining peak shift. Float32 FFT/normed correlation,
FP64 norm accumulation. It does not account for arbitrary rotations.
Phase modes are uniformly sampled independent rFFT modes within three
normalized M50 bands, excluding zero, Nyquist planes and conjugate
duplicates. Cap 2048 per band. Ignore phases below 1e-7 of the component's
maximum amplitude. Report mean cosine phase difference and corrected
squared phase concentration (M R^2-1)/(M-1) per mode using valid M.
Higher-order absolute longitudinal/transverse structure functions (p=2,4,6)
at axial lags 1,2,4,8,N/4, average directions; not a full angular average.
Report generated-generated, validation-validation, training-training and
generated-reference matrices, exact empirical sampled marginal W1 in
fixed validation DNS standard deviations, scalar/spectral dispersion.
Ensemble sensitivity at 4/8/16/24/30 using prefixes and 100 fixed-seed
subsets (one at n=30); percentiles are not independent confidence intervals.
Invalid draws are not replaced. Full FFTs held in CPU memory during pair
correlations, never saved to collection. Runtime/capacity unvalidated.

## Phase 3: global-mode interventions

A3/P1 E300; Re54/Ma0.05, Re54/Ma0.3, Re94/Ma0.3; four matched draws per
checkpoint/case. B0 unchanged 50-step sampler; B1 uniform standardized
endpoint shift to a sampled training-only global mean; B2 replace only
the spatial mean of the learned tangent by target minus source mean at
every Heun evaluation (same solver), so the linear global mean path is
prescribed while the fluctuation tangent is unchanged at the evaluated
state. Use a single deterministic target mean per draw sampled from the
separate thinned training cohort, not a validation sample's mean. B1
preserves standardized nonzero Fourier modes, but not necessarily
physical velocity modes or admissibility. B2 wrapper is single graph only,
delegates periodic model metadata, checks max mean path error and
allclose rtol=atol=1e-5. H100 ordinary 100-step sensitivity control;
200-step test deferred unless needed. Report metrics of all arms even
if density/internal energy become invalid. This is diagnostic inference,
not a new trained conservation method or proof of causal mechanism.
Compare B1/B2/B0 with matched keys and H100 to assess the role of global
modes; no ground truth target field is used to correct generated samples.

## Traceability

scripts/m47_13_trajectory.py, scripts/m47_13_diversity.py,
scripts/m47_13_campaign.py, opt-in probe hooks in scripts/m47_10_evaluate.py.
Tests tests/unit/test_m47_13.py and reused M50.4/Flow Matching tests.
Project hypotheses: missing solenoidal amplification, excessive global
variance, insufficient structural/amplitude diversity; no claims before
measurements. Target runtime not measured; CPU FFT and extra forwards
increase the previous M47 evaluation cost.
