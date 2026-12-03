#!/bin/bash
#SBATCH --job-name=dinat_modern_resume
#SBATCH --partition=grace
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --time=12:00:00
#SBATCH --array=0-6%2
#SBATCH --output=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.out
#SBATCH --error=/scratch/coop/theret/GraphAttention_runs/%x_%A_%a.err
# Explicit continuation of the already qualified M49 periodic modernization campaign.
set -euo pipefail

REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
IMAGE=${DINAT_MODERN_IMAGE:-/softs/local_arm/singularity/images/pyg25.03.sif}
PYTHON=${DINAT_MODERN_PYTHON:-/scratch/coop/theret/avbpML_env/bin/python3}
EPOCHS=${DINAT_MODERN_EPOCHS:-25}
IDX=${SLURM_ARRAY_TASK_ID:?Submit with sbatch --array}
MEMORY_JOB=${DINAT_MODERN_MEMORY_JOB:?Specify the original memory qualification array ID}
QUALIFIED_SHA=3b264c6a5eaf3fb07c3959a47b5ac89d19e55821
[[ "$IDX" =~ ^[0-6]$ && "$MEMORY_JOB" =~ ^[0-9]+$ ]]
[[ "$EPOCHS" =~ ^[1-9][0-9]{0,3}$ ]] && (( EPOCHS <= 1000 && EPOCHS % 25 == 0 ))
cd "$REPO"
test "$(git branch --show-current)" = dinat-modernization
test -z "$(git status --porcelain)"
# Only this new launcher may differ from the qualified code revision.
# No architecture, runner, data or configuration changes are waived.
git merge-base --is-ancestor "$QUALIFIED_SHA" HEAD
git diff --quiet "$QUALIFIED_SHA" HEAD -- . ':(exclude)scripts/slurm/dinat_modern_resume.slurm' || {
    echo "Code differs from the qualified campaign; review before resuming" >&2
    exit 2
}
test -e "$IMAGE"
test -x "$PYTHON"
ARM="a$IDX"
RUN_NAME="dinat_modern_${ARM}_periodic_fp32_h128_l10_h4_b8_a2_seed42_blocked50"
TRAIN_ROOT="$ROOT/training"
RUN="$TRAIN_ROOT/$RUN_NAME"
REPORT="$ROOT/qualification/memory_${MEMORY_JOB}_a${IDX}.json"
test -d "$RUN"
exec 9>"$TRAIN_ROOT/$RUN_NAME.lock"
flock -n 9 || { echo "Run already has a writer" >&2; exit 2; }
for file in last.pt best.pt resolved_config.yaml standardizers.pt dataset_split_manifest.json; do
    test -s "$RUN/$file" || { echo "Missing resume artifact: $RUN/$file" >&2; exit 2; }
done
test -s "$REPORT"
source "$REPO/scripts/slurm/dinat_modern_container.sh"
dinat_modern_verify_container_git
printf 'resume_arm=%s target_epochs=%s run=%s qualification=%s\n' "$ARM" "$EPOCHS" "$RUN" "$REPORT"
singularity exec --nv "${BIND[@]}" --env "PYTHONPATH=$REPO/src:$REPO" --env OMP_NUM_THREADS=4 \
    "$IMAGE" "$PYTHON" -u - "$RUN" "$EPOCHS" "$REPORT" "$ARM" "$QUALIFIED_SHA" <<'PY'
import json
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

from scripts.benchmark_m49_depth import choose_trial
from scripts.dinat_modern_campaign import reference, runtime, BATCH, ACCUMULATION
from scripts.train_generative import run_generative_training

run = Path(sys.argv[1]).resolve()
target = int(sys.argv[2])
report = json.loads(Path(sys.argv[3]).read_text())
arm, qualified_sha = sys.argv[4:6]
cfg = OmegaConf.load(run / "resolved_config.yaml")
current = runtime()
measured = report["provenance"]
total = torch.cuda.get_device_properties("cuda").total_memory / 1024**3
reference_run = Path(report["reference_run"])
_, manifest, _, hashes = reference(reference_run)
if (report.get("protocol") != "dinat_modern_m49_periodic_memory_v1"
        or report.get("status") != "ok" or report.get("arm") != arm
        or measured["git"] != {"sha": qualified_sha, "branch": "dinat-modernization", "dirty": False}
        or current["runtime"] != measured["runtime"]
        or current["hardware"] != measured["hardware"]
        or abs(total - report["gpu_total_gib"]) > 1e-6
        or report["reference_sha256"] != hashes
        or report["model"] != OmegaConf.to_container(cfg.model, resolve=True)
        or report["trial"]["microbatch"] != BATCH
        or report["trial"]["accumulation"] != ACCUMULATION
        or report["trial"]["activation_checkpointing"]
        or choose_trial([report["trial"]], total) is None):
    raise RuntimeError("Resume memory/reference contract mismatch")
if (cfg.run_name != run.name
        or Path(cfg.generative.output_root).resolve() != run.parent
        or int(cfg.generative.batch_size) != BATCH
        or int(cfg.generative.gradient_accumulation_steps) != ACCUMULATION
        or cfg.generative.frozen_standardizers_sha256 != hashes["standardizers.pt"]
        or int(cfg.generative.checkpoint_every) != 25
        or int(cfg.seed) != 42):
    raise RuntimeError("Unexpected saved run configuration")
saved_manifest = json.loads((run / "dataset_split_manifest.json").read_text())
for key in ("sample_ids", "train_ids", "validation_ids", "test_ids", "excluded_ids"):
    if saved_manifest[key] != manifest[key]:
        raise RuntimeError(f"Frozen split mismatch: {key}")
last = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
best = torch.load(run / "best.pt", map_location="cpu", weights_only=True)
completed = int(last["epoch"]) + 1
history = last["history"]
updates_per_epoch = len(manifest["train_ids"]) // (BATCH * ACCUMULATION)
if (not 0 < completed < target
        or last["model_class"] != "AlternatingDilatedGeometricDiT"
        or int(last["global_step"]) != completed * updates_per_epoch
        or [int(row["epoch"]) for row in history] != list(range(completed))
        or not all(key in last for key in ("model_state_dict", "optimizer_state_dict",
                        "training_generator_state", "train_loader_generator_state"))
        or int(best["epoch"]) >= completed
        or (run / f"epoch_{target:04d}.pt").exists()):
    raise RuntimeError("Invalid or already completed epoch checkpoint; inspect before resuming")
for checkpoint in (last, best):
    git = checkpoint["runtime_provenance"]["git"]
    if (git["branch"] != "dinat-modernization" or git["dirty"] is not False
            or git["sha"] not in (qualified_sha, current["git"]["sha"])):
        raise RuntimeError("Unexpected checkpoint revision; review continuation")
print(f"RESUME_CHECKPOINT_OK completed_epochs={completed} global_step={last['global_step']} target={target}", flush=True)
del last, best
cfg.generative.resume = True
cfg.generative.max_epochs = target
cfg.generative.strict_resume = True
cfg.generative.evaluate_test = False
run_generative_training(cfg)
PY
for file in last.pt best.pt history.csv summary.json; do
    test -s "$RUN/$file"
done
test -s "$RUN/$(printf 'epoch_%04d.pt' "$EPOCHS")"
printf 'completed_arm=%s target_epochs=%s\n' "$ARM" "$EPOCHS"
