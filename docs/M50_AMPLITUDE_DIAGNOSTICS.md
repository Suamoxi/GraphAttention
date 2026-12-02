# M50 — Diagnose 3D generative amplitude reconstruction

This campaign tests whether the M37/M49 amplitude deficit follows from
the statistical target or the learned probability path. It does not change
the training loss, topology, prior, or integration scheme. Historical
M37/M38 comparisons use different held-out populations; do not infer a
Triton regression from those comparisons.

## M50.1/2: frozen population and snapshot audit

`scripts/m50_population_audit.py` rereads the M49 baseline training and
validation IDs via the frozen dataset, task and canonical physical
preprocessing. Verify all run manifests and the exact saved validation
reference values after mapping native node orders to unique Cartesian
C order. Use the same 32^3 nodes per snapshot for every arm. Training IDs
(800) and validation IDs (180) are used by default. The 181 test IDs are
reserved for a separately requested final audit (`--include-test`); do not
use test measurements for model selection.

For each of rho, rhou, rhov, rhow, rhoE, u, v, w, retain the per-snapshot
mean, population standard deviation, standardized skewness, Pearson
kurtosis, 1/5/50/95/99% quantiles, and three 200-bin empirical histograms
on [-10,10]:
- raw: (q - mu_validation) / sigma_validation;
- centered: (q - mu_snapshot) / sigma_validation;
- standardized: (q - mu_snapshot) / sigma_snapshot.

Variables are physically nondimensional. The shared validation moments
are evaluation coordinates only, not a refit of the model's training
standardizer. Preserve tail counts; density is counts / (all nodes *
bin width), never renormalized over the visible range. Zero-variance
snapshots retain raw and centered counts but have no standardized PDF
or standardized higher moments. Population mean/within/between variance
uses equal snapshots and ddof=0; report the exact identity
Var(q) = mean_s Var_x(q|s) + Var_s mean_x(q|s).
The 5/50/95% pointwise density envelopes are not themselves normalized
probability distributions. Never pair generated and reference IDs.
Report temporal autocorrelations of reference moments and energies only
when snapshot IDs are strictly increasing and uniformly spaced. Lags are
simulation-output intervals, not seconds; no ACF of generated order.

For references reuse the M49 physical population implementation; for
generations reuse their completed physical_metrics.json per-sample records
and aggregate spectra. Compute solenoidal and dilatational full-grid TKE
from each sample's own TKE and FFT fraction, then aggregate, not from a
product of population means. Full-grid energies differ from integrated
spherical-cutoff spectra. Nonfinite or nonpositive-density fields abort
PDF processing; no clipping or silent sample removal. Other admissibility
flags and unavailable physical diagnostics retain their existing M49
semantics. The first campaign covers completed standard Heun-50 evaluations
(including depth and Full DiT when available), not alternative-noise arms.

Launch on a clean normal main checkout, with no active jobs using files
that will be changed by a pull:

```bash
cd /scratch/coop/theret/GraphAttention
git pull --ff-only origin main
sbatch scripts/slurm/m50_population_audit.slurm
```

The launcher runs numerical unit tests before the audit. Historical M49
reports from the original fixed 33^3 evaluator can omit endpoint metadata.
Only accept this legacy case when frozen configuration, Cartesian geometry,
native tensor node counts, report protocol and population IDs agree;
record `report_topology_source` in generated reports and trajectories.
Reduced topologies must have explicit matching metadata. Never overwrite
old physical reports or regenerate a field solely to add metadata.

Outputs:
`/scratch/coop/theret/GraphAttention_runs/m50/statistical_audit/job_JOBID/`
with index.json and compressed JSON per population (all individual
histograms and physics). The reference/ generated phases can run
independently using M50_PHASE=reference or M50_PHASE=generated. After Full
DiT completes, use M50_PHASE=generated and
M50_RUN_NAME=m49_full_dit_fp32_h128_l10_h4_b8_a2_seed42_blocked50 to process
only that run. M50_INCLUDE_TEST=1 explicitly enables the reference test
audit; defer until model decisions are frozen.

## M50.3: Full DiT at available checkpoints

Use existing m49_full_eval.slurm for epochs 25 and 100. For epoch 120,
M49_FREEZE_LAST=1 permits the evaluator to preserve a private byte copy of
last.pt under epoch_0120.pt if no numbered checkpoint already exists.
It uses the training advisory lock, validates the requested exact
zero-based epoch, update count, model and topology, and publishes without
overwriting. A mismatched last.pt or active training lock is an error.
No mutable checkpoint is sampled and no new training is launched.

```bash
for EPOCH in 25 100; do
    M49_EVAL_EPOCH=$EPOCH sbatch scripts/slurm/m49_full_eval.slurm
done
M49_EVAL_EPOCH=120 M49_FREEZE_LAST=1 sbatch scripts/slurm/m49_full_eval.slurm
```

Results remain in the normal M49 validation generation directories.

## M50.4: accepted-state probability path

`scripts/m50_covariance_trajectory.py` uses the existing FlowMatchingTask
step_observer and _model_velocity; no alternative Heun solver. Default
six arms are baseline and periodic at 250/500/1000. Require the matching
completed ordinary evaluation and reuse its microbatch, frozen model,
scalers, 180 validation IDs and sample-keyed Gaussian seed 5678. Compare
accepted Heun states at steps 0,1,5,10,15,20,25,30,35,40,45,48,49,50 with
the empirical independent-source straight interpolant (1-t)x0+t*x1.
The same initial draw is reused for both paths; x1 is the unpaired
validation target. This retains the finite-population cross term instead
of asserting it is exactly zero. The reference is the validation path,
not the training path; if M50.1 establishes distribution shift, interpret
differences accordingly. No test access.

Measure per-channel mean of spatial zero mode, its population second
moment and variance, within-snapshot variance, and Fourier squared power
in four k/k_Nyquist_min bands [0,.25), [.25,.5), [.5,1], and >1.
Exclude k=0 from these bands. FFT orthonormal, power sum divided by
unique-node count. Also examine nondimensional momentum fluctuations
by multiplying standardized momentum channels by their frozen training
scales before applying Fourier longitudinal/transverse projection.
Exclude every even-grid Nyquist plane for the momentum projection and
report excluded power; standardized scalar band powers include those
planes. Momentum squared power is not physical velocity TKE; no division
by intermediate density, no claim of intermediate CFD admissibility.

At each observed accepted state make one extra model forward using the
task's own model velocity (14 extra forwards per batch beyond Heun's 100).
For any fixed linear projection P, Q=||Px||^2/N and
dQ/dt=2 Re <Px,Pv>/N. Use bilinear Fourier products for both learned and
reference derivatives; check longitudinal/transverse closure. Report
mean/std across equal-weight realizations and rates, including the
derivative of population zero-mode variance. A finite sample reference
path is an empirical estimate of the probability path, not a target
trajectory that an individual generated realization must follow.

The generic diagnostic generator retains a separate tagged terminal
artifact on scratch; compare it to the ordinary generation and report
maximum absolute/RMS differences and allclose at rtol=atol=1e-4.
Do not treat a parity failure as a scientifically qualified repeat.
This extra evaluation does not change the sampler, but runtime/kernel
repeatability is not assumed. No existing artifact is overwritten.

```bash
sbatch scripts/slurm/m50_covariance_trajectory.slurm
```

Array indices 0/1/2: baseline 250/500/1000; 3/4/5: periodic
250/500/1000. Results:
`/scratch/coop/theret/GraphAttention_runs/m50/trajectory/job_ARRAY_INDEX/trajectory.json`.
Raw terminal diagnostic artifacts are under each original run's
generations/m50_covariance_* directory. Full DiT can be selected explicitly
with M50_TRAJECTORY_RUN and M50_TRAJECTORY_EPOCH after its ordinary
evaluation; set --array=0 --time=12:00:00 for that separate job.

## Qualification and decisions

Unit tests: test_m50_population_audit.py, test_m50_covariance_trajectory.py,
test_m49_evaluation_checkpoint.py. The new launchers run their tests in
the established Singularity environment before analysis. All jobs <=12 h.
Target execution, memory, repeatability and measured scientific results
are not yet validated. No self-attention, larger-batch, time-weighting,
or covariance-loss training is launched by this campaign; those
ablations depend on the diagnostic evidence.


## M50-S: inference-only stochastic interpolant sampling

Retain the trained linear Gaussian velocity, source, model and scaler.
For forward generative time the exact Gaussian-source score is
s=(t*v-x)/(1-t). Use epsilon=kappa*(1-t)^2 so the stochastic drift is
v+kappa*(1-t)*(t*v-x), without any division at t=1. The additive noise
has coefficient sqrt(2*kappa)*(1-t). Its interval variance is integrated
exactly and the same increment enters the predictor and corrector;
Heun uses two network evaluations per step. No additional learned score.
kappa=0 skips all added arithmetic and RNG draws and follows the exact
historical ODE path. Only the iid Gaussian, unmasked sampler is supported.
The initial draws retain the historical sample-keyed stream; Brownian
draws use a separate hashed purpose and the same per-sample stream across
kappa at fixed step count. Different discretizations are not Brownian
bridge coupled; compare population statistics, not pathwise differences.

Run the six 50-step, 180-validation-snapshot arms:
```bash
sbatch scripts/slurm/m50_stochastic_eval.slurm
```
Array 0/1/2: baseline kappa .1/.5/1; 3/4/5: periodic kappa .1/.5/1.
All use epoch 1000, seed 5678, batch 8, 100 network evaluations per batch.
Require matching existing deterministic Heun-50 generation; no test
access and no modification of existing generation folders. Physical
metrics and M50 per-snapshot reports are written under
generations/m50_sde_epoch_1000_heun50_kappa0p5_seed5678 (varying kappa).
The physical report protocol is separate from historical ODE reports.
A nonpositive-density sample retains physical diagnostics but prevents
publication of the population PDF report. No clipping or rescaling.
The launcher runs CPU numerical tests before generation.

After initial results, repeat promising arms at 100 and if needed 200
steps, with e.g. M50_SDE_STEPS=100 sbatch --array=1 scripts/slurm/m50_stochastic_eval.slurm.
An optional end-to-end deterministic parity repeat uses
M50_SDE_KAPPA=0 sbatch --array=0 scripts/slurm/m50_stochastic_eval.slurm.
Inspect zero-kappa terminal parity if run. Evaluate TKE decomposition,
spectral shape, raw/centered/standardized PDFs, per-snapshot amplitude and
diversity, physical admissibility and directional/periodic diagnostics.
Do not declare improvement based on TKE alone or use the reserved test
population for tuning kappa. These are inference experiments, not
stochastic-interpolant retraining or a guarantee of covariance correction.


## Phase II qualification: native integrals and prescribed-path velocity

Run the existing native SI integral audit on baseline E1000, periodic E500
and E1000, and Full DiT E100 (add later immutable milestones as available).
It rereads all 800 train and 180 validation snapshots in FP64, integrates
mass, momentum and energy with verified periodic unique-node quadrature,
and compares archived generations. A reference mean being nearly constant
does not by itself establish the governing-equation invariant; check forcing,
thermal control and numerical precision before prescribing mass, momentum
or energy. No incompressibility projection for compressible HIT.

M50-V is independent of the trajectory audit and uses the frozen scaler,
model checkpoint and exact chronological split. For each of the 14 M50
observation times and both train/validation populations, evaluate the NN on
X_t=(1-t)X_0+tX_1 using sample-keyed Gaussian sources independent of targets.
Compute predicted, pair-target and paired signed covariance-rate errors
on the same X_t using the existing M50 Fourier and momentum projections.
Record per-snapshot signed errors and residual MSE for chronological block
analysis; the MSE includes irreducible conditional target variance.
No integration or held-out test data. Report physical momentum power in
nondimensional units, not velocity TKE. Compare populations, not matched
fields, across different native mesh topologies.

```bash
sbatch scripts/slurm/m50_prescribed_velocity.slurm
# indices 0 baseline E1000, 1 periodic E500, 2 periodic E1000, 3 Full DiT E100
# later:
M50_V_EPOCH=250 sbatch --array=3 scripts/slurm/m50_prescribed_velocity.slurm
```

All default arms use 800 train and 180 validation snapshots, 14 network
evaluations per batch, batch 8, seed 5678. Compare signed rates to the
training path before interpreting a validation discrepancy as a learning
error. Report per-arm uncertainty with chronological blocks, not IID
snapshot standard errors. A difference of rates on the original generated
and prescribed state populations is not a same-state prediction error.
Only after these diagnostics decide whether to test time weighting,
trigonometric interpolation or explicit mean/fluctuation separation.
Use `bash scripts/collect_m49_m50_analysis.sh` to collect JSON/CSV/configs,
accounting, continuation reports, and logs without transferring weights
or generated fields.


## M50-P: isolate global-mean correction from learned nonzero-mode transport

This inference-only diagnostic uses periodic E500 and E1000, the frozen
chronological split, native unique nodes, 180 sample-keyed Gaussian sources,
and deterministic Heun-50. Each job reruns a fresh control and projected
integration. Terminal correction reuses the fresh control exactly, changing
only its spatial means in standardized conservative coordinates. Compare the
fresh control to the archived control (report parity, do not claim bitwise
equality); the intervention comparisons use the same noise within each job.

The qualified native FP64 integral audit supplies the joint empirical training
mean distribution. Fix only mass (verified constant over training); sample the
three momenta and total energy from one joint training row, independently
with replacement per generated ID. The prior has a separate random stream
and contains no validation/test values. This is a fixed-regime prior, not a
general conservation law for arbitrary forcing and domains.

With P the graphwise spatial centering projection, enforce
mu(t)=(1-t)*mu0+t*mu1 by integrating P*v_theta+(mu1-mu0).
Both Heun predictor and accepted state are projected to the requested mean
to remove roundoff. No clipping, amplitude rescaling or incompressibility.
Report all prescribed/achieved means, accepted-state residuals, within
variance, physical admissibility, spectra and PDFs, plus terminal-correction
and projected-integration energy distributions. Mean reductions accumulate
in FP64; physical states remain FP32, so physical conservation is numerical,
not bitwise FP64 exact. Only verified uniform periodic quotient nodes or
explicit physical integration weights are accepted by the projector.

Launch with `sbatch scripts/slurm/m50_projection.slurm` (0=E500, 1=E1000).
Default audit is `m49/global_integrals/524717/audit.json` relative to the run
root; override M51_GLOBAL_AUDIT with an equivalent qualified report. Output
`m50/projection/job_<array_id>_<index>/comparison.json`. The two stochastic
noise streams from M50-S are not used; the control and projected arms use
the same initial iid Gaussian and differ only in mean handling.


## M51-A and M51-B: independent controlled retraining

Use the periodic M49 h128 L10 H4, batch 8 accumulation 2, seed 42, AdamW
and frozen blocked split. Start from fresh model/optimizer state. The same
exact M49 train-only standardizer artifact is loaded by SHA256 (not refit);
all historical runner calls without this option are unchanged. Only the
case and split path may be remapped from the old worktree to main after
their content hashes match. New runs live under GraphAttention_runs/m51.

A: x'=P x. Train the linear path between P*Gaussian and P*x_data and regress
P*v_theta to P*(x_data-x_source). Supply four extra conditions (global
momenta and energy), individually normalized by the joint FP64 TRAIN
mean-table distribution expressed in frozen standardized coordinates.
Density is not a varying condition, since mass is constant for this case.
The model generates zero-mean fluctuations with the projected source and
Heun solver, then restores one independently sampled joint training mean.
There is no validation-target mean at inference; a missing explicit prior
is rejected. The supervised prescribed-path audit intentionally uses the
actual target's means as conditions when measuring conditional regression.
Model conditioning dimensionality changes from 1 to 5; same seed/backbone
does not guarantee identical initial shared weights.

B: keep all five original fields, no mean projection or extra conditions,
replace only path by cos(pi*t/2)*x0+sin(pi*t/2)*x1 and velocity by
(pi/2)*[-sin(pi*t/2)*x0+cos(pi*t/2)*x1]. Independent Gaussian source,
uniform t and equal-sample velocity MSE unchanged. No variance
normalization beyond the frozen M49 scalers. The existing deterministic
ODE sampler applies to both linear and trig velocities; the linear-path
SDE score formula is deliberately rejected for both M51 variants.

Initial target: 500 cumulative epochs, numbered checkpoints every 25.
Evaluate E100/E250/E500, same 180 validation realizations and sample keys,
Heun-50, native lift for diagnostics; per-snapshot PDFs, TKE components,
spectra, zero means and admissibility. At E500 also evaluate prescribed-path
velocity on train and validation in each variant's own path coordinates.
Compare physical endpoint distributions to M49 and training references;
do not compare raw velocity MSE across different targets as a quality rank.
For A compare conditional transport on centered states, not full-field zero
mode rates. No held-out test data. Extend promising runs to 1000 only after
review.

Launch on idle main:
```bash
bash scripts/slurm/m51_submit.sh projection
# Inspect the M50-P archive before choosing to proceed:
bash scripts/slurm/m51_submit.sh train
```
Each phase automatically submits a CPU collection job after terminal job
states. Manual collection via `sbatch scripts/slurm/m51_collect.slurm`
writes `/scratch/coop/theret/m50p_m51_analysis_*.zip` with expected/missing
artifacts and logs, omitting tensor/checkpoint payloads. M51 training
resumes explicitly via M51_MODE=resume M51_MAX_EPOCHS=<cumulative> and
`sbatch --array=0 or 1 scripts/slurm/m51_train.slurm`. Immutable milestones
can be evaluated by M51_EVAL_EPOCH=<epoch> and `sbatch --array=0 or 3
scripts/slurm/m51_eval.slurm`. No changes to old experiment outputs.


## Conservative-variable shell spectra (report supplement)

Read only the existing 30 M49 and six M51 immutable checkpoint generation
populations (Heun-50, seed 5678, 180 reference and 180 generated IDs); also
read the frozen CFD train/validation populations, never test fields. Use
the existing canonical Cartesian node mapping and verify each saved
reference against the reread validation fields exactly. Enforce the
physical nondimensionalization, channel order, split and generation
provenance. No model execution, new sampling, training or field correction.

For each of rho, rhou, rhov, rhow, rhoE subtract the spatial mean in FP64.
For an orthonormal FFT on N unique nodes, sum |qhat'|^2/N in integer
lattice shells [j-0.5,j+0.5). Include all nonzero modes in the cube,
including the Nyquist planes and corners outside the Nyquist sphere.
No 1/2 factor and no division by shell occupancy or shell width. Thus the
shell sum equals the spatial variance (Parseval); fail on relative
closure error >1e-10. This scalar diagnostic does not change the existing
velocity/Helmholtz spectra or their Nyquist-sphere convention.

Report equal-realization mean absolute shell power, per-snapshot power
and variance, standard deviation, 5/95 percentiles, mean spectrum divided
by mean variance, and separate mean of individually variance-normalized
spectra (zero-variance cases omitted and counted). Constant channels
have undefined normalized spectra, not fabricated zeros. All axes use
the same dimensionless integer shell index kL/(2*pi). Only an isotropic
Cartesian cube is supported. A common periodic extension of the unique
grid is analyzed even for native endpoint-inclusive nonperiodic models;
boundary discontinuities may affect high-k power.

Run on Grace with `sbatch --gres=gpu:0 scripts/slurm/m50_conservative_spectra.slurm`
after updating an idle main checkout. To avoid changing an active checkout,
one may stage only the new audit/test/launcher/collector files with
`git archive` from their main commit, set M50_SPECTRA_CODE and
M50_SPECTRA_REVISION, and use the unchanged checkout for the already
qualified data/geometry helpers. The launcher verifies staged files against
the recorded commit and records the actual helper checkout revision. Output
under GraphAttention_runs/m50/conservative_spectra/job_ID, with index.json,
spectra.csv and individual compressed per-population reports. Submit
`M50_SPECTRA_JOB=ID sbatch --gres=gpu:0 --dependency=afterany:ID scripts/collect_m50_conservative_spectra.sh`
with appropriate CPU resource/log options to collect only these results,
logs, and missing-artifact manifest. Output
/scratch/coop/theret/m50_conservative_spectra_ID_TIMESTAMP.zip.
No raw tensor/checkpoint payload. Tests: test_m50_conservative_spectra.py.
Target data execution pending.
