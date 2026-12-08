# Re94 CEDAR resolution transfer, A9

Separate branch from the frozen A9 revision. Do not change main or
dinat-modernization while the existing campaigns are running.

This first workflow qualifies the actual published Re94 dataset at all
three resolutions, without starting training. Exact original CEDAR
manifest SHA256 is checked, the CPU preflight hashes all 60 HDF5 files and
validates all levels. The original parent IDs are identical at 32, 64 and
128; 30 train, 8 excluded, 22 validation, no independent test. The generic
explicit split loader permits empty test only via an opt-in. Train-only
standardization is fitted separately for the training resolution, never on
held-out fields or from the LES checkpoint.

The reader constructs SI coordinates on the certified canonical C-order
periodic torus; the existing task scales them by L_ref. Parent period is
1 in nondimensional coordinates. The geometry layer constructs precisely
6 directed one-hop and 18 directed exact-two-hop neighbors per node using
periodic rolls, with no stride/dilation change. Small-grid regression
tests compare against the existing generic shortest-path construction.
Legacy AVBP paths remain unchanged.

A9 keeps its mixed-direction, 100% rotary, no-bias model configuration
from the M49 reference. Each qualification tests an actual Re94 sample
at B=1, runs two forward calls and two optimizer updates where safe,
records memory and timing, and distinguishes inference from training
feasibility. No claim about 50-step inference from this short forward
test. Training/validation are not mixed. FP64 fields are read, existing
FP32 task device and A9 kernel paths used. If CUDA OOM is encountered,
retain the report rather than silently shrink the domain.

On the login node:

    cd /scratch/coop/theret/GraphAttention
    git fetch origin m49-cedar-resolution
    git worktree add -b m49-cedar-resolution /scratch/coop/theret/GraphAttention_cedar origin/m49-cedar-resolution
    cd /scratch/coop/theret/GraphAttention_cedar
    MANIFEST=/scratch/coop/theret/GraphAttention_runs/m49_scalability/cedar_pilot/dataset_20261208_151656_7CdnBm/results/dataset_manifest.json
    bash scripts/slurm/submit_cedar_resolution_qualification.sh "$MANIFEST"

Collect after completion using the printed QUAL_DIR:
    bash scripts/collect_cedar_resolution.sh "$QUAL_DIR"

After reviewing qualification, an explicit training job may be submitted
using scripts/slurm/cedar_resolution_train.slurm MANIFEST QUAL_DIR SIDE
EPOCHS ACCUMULATION (B=1, accumulation chosen after review). The launcher
requires the matching revision and hardware qualification; it fits scalers
from that resolution's training set and records them. No training
automatically launched. Epoch budget is not matched to M49's 800-snapshot
LES training; this case contains only 30 training snapshots.

For future zero-shot generation, the existing generic generator accepts
+cedar_target_resolution=64 or 128, only for this manifest-backed reader.
Use reference_split=validation, batch_size=1, num_workers=0,
overwrite=false, a distinct output_name that identifies training and
inference resolution, and the original source run/checkpoint/scalers.
No rescaling or changing positional wavelengths, no artificial periodic
crop wrap, no fine-grid refit. The generation artifact explicitly records
training and inference resolutions and the source manifest hash. Only
run after training and target-resolution forward/memory qualification.
The M49-specific physical evaluator assumes 32^3 and 180 samples;
Re94 physical population metrics and full zero-shot sampling still need
their own validation before scientific conclusions. No high-resolution
generation or actual GPU qualification has been run by this commit.
