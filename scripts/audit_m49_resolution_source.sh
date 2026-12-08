#!/usr/bin/env bash
# Read-only metadata inventory on a login node. Never read field arrays or filter
# simulation data here. Restrict discovery to the known Re94 high-resolution cases.
set -euo pipefail
export LC_ALL=C GIT_OPTIONAL_LOCKS=0
S=/scratch/coop/theret
ROOT="$S/GraphAttention_runs/m49_scalability"
mkdir -p "$ROOT"
OUT=$(mktemp -d "$ROOT/resolution_source_$(date +%Y%m%d_%H%M%S)_XXXXXX")
echo "Audit directory: $OUT"
{
    date -Is
    hostname
    git -C "$S/GraphAttention" rev-parse HEAD
    echo "=== Available mounts ==="
    for r in /archivenfs/phlusim /archive2/cfd-phlusim "$S"; do
        if [[ -d "$r" ]]; then ls -ld "$r"; else echo "Not visible: $r"; fi
    done
    echo "=== Scratch filesystem ==="
    df -h "$S"
    echo "=== Existing case references ==="
    if [[ -d "$S/HIT_DNS_COMP_case_references" ]]; then
        ls -l "$S/HIT_DNS_COMP_case_references"/Re94* || true
        for f in "$S/HIT_DNS_COMP_case_references"/Re94*; do
            [[ -f "$f" ]] || continue
            echo "--- $f ---"
            cat "$f"
        done
    fi
    echo "=== Previous stationarity audit metadata (file inventory only) ==="
    if [[ -d "$S/GraphAttention_runs/m43_dns_stationarity_audit" ]]; then
        find "$S/GraphAttention_runs/m43_dns_stationarity_audit" -maxdepth 3 -type f \
            \( -name '*.json' -o -name '*.csv' -o -name '*.yaml' \) -printf '%p %s bytes\n' | sort
    fi
} >"$OUT/environment.txt" 2>&1
headers() {
    local f=$1
    echo "=== HDF5 metadata: $f ==="
    if command -v h5ls >/dev/null 2>&1; then
        timeout 60 h5ls -r "$f" || echo "h5ls failed or timed out"
    elif command -v python3 >/dev/null 2>&1 && python3 -c 'import h5py' >/dev/null 2>&1; then
        timeout 60 python3 - "$f" <<'PY' || echo "h5py header inspection failed or timed out"
import h5py, sys
with h5py.File(sys.argv[1], "r") as f:
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset):
            print(name, obj.shape, obj.dtype)
    f.visititems(visit)
PY
    else
        echo "HDF5 metadata reader unavailable on this login node"
    fi
}
for parent in /archivenfs/phlusim/HIT_DNS_COMP /archive2/cfd-phlusim/HIT_DNS_COMP "$S/HIT_DNS_COMP"; do
    tag=$(printf '%s' "$parent" | tr '/' '_')
    for mach in Ma0.05 Ma0.2 Ma0.3; do
        d="$parent/Re94/$mach"
        report="$OUT/${tag}_Re94_${mach}.txt"
        list="$OUT/${tag}_Re94_${mach}_files.tsv"
        {
            echo "=== $d ==="
            if [[ ! -d "$d" ]]; then
                echo "Not accessible"
                continue
            fi
            find "$d" -maxdepth 5 -type f \
                \( -iname '*.h5' -o -iname '*.hdf5' -o -name 'run.params' \) \
                -printf '%p\t%s\t%TY-%Tm-%Td %TH:%TM:%TS\n' | sort >"$list" || echo "Incomplete file inventory"
            echo "File count: $(wc -l <"$list")"
            echo "=== Directory counts (snapshot filenames) ==="
            awk -F '\t' '$1 ~ /\/solut[^/]*\.h5$/ {p=$1; sub(/\/[^/]*$/,"",p); n[p]++} END{for(p in n)print n[p],p}' "$list" | sort -nr
            echo "=== Representative meshes ==="
            while IFS= read -r mesh; do headers "$mesh"; done < <(cut -f1 "$list" | grep -Ei '/[^/]*mesh[^/]*\.(h5|hdf5)$' | head -n 3 || true)
            echo "=== Representative snapshots ==="
            first=$(cut -f1 "$list" | grep -E '/solut[^/]*\.h5$' | sed -n '1p' || true)
            last=$(cut -f1 "$list" | grep -E '/solut[^/]*\.h5$' | tail -n 1 || true)
            [[ -z "$first" ]] || headers "$first"
            [[ -z "$last" || "$last" == "$first" ]] || headers "$last"
            echo "=== Simulation parameters ==="
            while IFS= read -r f; do
                echo "--- $f ---"
                head -n 150 "$f"
            done < <(cut -f1 "$list" | grep '/run.params$' || true)
        } >"$report" 2>&1
    done
done
# Separate, small audit archive. Never archive HDF5 data.
(cd "$ROOT" && zip -q -6 "${OUT##*/}.zip" "${OUT##*/}"/*)
unzip -tq "$OUT.zip"
echo "UPLOAD: $OUT.zip"
