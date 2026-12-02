#!/usr/bin/env bash
set -euo pipefail
REPO=${DINAT_MODERN_REPO:-/scratch/coop/theret/GraphAttention_modern}
ROOT=${DINAT_MODERN_ROOT:-/scratch/coop/theret/GraphAttention_runs/dinat_modernization}
LOGROOT=/scratch/coop/theret/GraphAttention_runs
mkdir -p "$ROOT/analysis"
python3 - "$REPO" "$ROOT" "$LOGROOT" "$@" <<'PY'
import datetime
import pathlib
import subprocess
import sys
import zipfile

repo, root, logs = map(pathlib.Path, sys.argv[1:4])
stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
dest = root / "analysis" / f"dinat_modern_analysis_{stamp}.zip"
def command(args):
    try:
        p = subprocess.run(args, cwd=repo, capture_output=True, text=True)
        return p.stdout + p.stderr + f"\nexit_code={p.returncode}\n"
    except OSError as exc:
        return str(exc)
allowed = (".txt", ".json", ".json.gz", ".csv", ".yaml", ".yml", ".out", ".err", ".png", ".pdf", ".npz")
with zipfile.ZipFile(dest, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for name, args in (
        ("git_head", ["git", "rev-parse", "HEAD"]),
        ("git_status", ["git", "status", "--short", "--branch"]),
        ("git_log", ["git", "log", "-12", "--oneline"]),
        ("squeue", ["squeue", "-u", __import__("getpass").getuser()]),
        ("sacct", ["sacct", "-X", "-S", "2026-12-01", "-u", __import__("getpass").getuser(), "-P", "-o", "JobID,JobName%80,State,ExitCode,Elapsed,MaxRSS,AllocTRES"]),
    ):
        z.writestr(f"provenance/{name}.txt", command(args))
    skipped = []
    for folder in ("qualification", "rope", "training"):
        for p in sorted((root / folder).rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            if not p.name.endswith(allowed) or p.stat().st_size > 50*1024**2:
                skipped.append(str(p.relative_to(root)))
                continue
            z.write(p, str(p.relative_to(root)))
    for p in sorted(logs.glob("dinat_modern_*")):
        if p.is_file() and not p.is_symlink() and p.suffix in (".out", ".err"):
            z.write(p, "slurm/" + p.name)
    z.writestr("provenance/excluded_files.txt", "\n".join(skipped))
    z.writestr("provenance/collection_note.txt", "Read-only snapshot; active jobs may have incomplete artifacts. Check job state before interpreting results. Large tensors/checkpoints excluded.\n")
print(dest)
PY
