"""Read-only comparison of M47.10 A1/A2/A3 evaluation array results."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean

ARMS = ("a1", "a2", "a3")
CASES = ("Re54/Ma0.2", "Re54/Ma0.05", "Re54/Ma0.3",
         "Re94/Ma0.05", "Re94/Ma0.2", "Re94/Ma0.3")
METRICS = ("longitudinal_fraction", "cross_cancellation", "tke_m2_s2",
           "divcurl_trim4", "divcurl_trim0", "unique_invalid_fraction",
           "stored_invalid_fraction")
MATCH_KEYS = ("epoch", "protocol", "revision", "seed", "steps", "sample_count",
              "standardizers_values_sha256", "reference_sample_ids", "unique_shape",
              "spacing_m", "U_ref_m_per_s", "reference_hashes", "qualified_manifest_sha256",
              "sampling_protocol", "numpy_version", "torch_version")


def expected_cases(scope):
    if scope == "anchor":
        return CASES[:1]
    if scope == "all":
        return CASES
    raise ValueError("scope must be anchor or all")


def mean_metric(population, key):
    return population[key]["mean"]


def mean_faces(pop, key):
    values = [v["mean"] for v in pop[key].values() if v["mean"] is not None]
    return mean(values) if values else None


def ratio(a, b):
    return a/b if a is not None and b is not None and b != 0 else None


def spectrum_l1(reference, generated, key):
    if reference is None or generated is None:
        return None
    if reference["k_rad_per_m"] != generated["k_rad_per_m"]:
        raise ValueError("spectral wavenumbers do not match")
    a, b = reference[key], generated[key]
    return ratio(sum(abs(x-y) for x,y in zip(a,b,strict=True)), sum(abs(x) for x in a))


def read_row(result):
    r, g = result["reference"], result["generated"]
    out = {"arm": result["arm"], "case": result["case"], "epoch": result["epoch"],
           "requested": g["requested"], "velocity_valid": g["velocity_valid"],
           "nonfinite_sampler_failures": sum("sampling_failed" in x for x in result["generated_per_snapshot"]),
           "training_validation_mse": result["training_validation_mse"]}
    for key in METRICS:
        out["dns_"+key] = mean_metric(r,key)
        out["gen_"+key] = mean_metric(g,key)
        out["gen_"+key+"_std"] = g[key]["std"]
    for field in ("velocity", "conservative"):
        for key in ("wrap_over_interior", "duplicate_over_interior"):
            label = field+"_"+key
            out["dns_"+label] = mean_faces(r,label)
            out["gen_"+label] = mean_faces(g,label)
    out["tke_ratio"] = ratio(out["gen_tke_m2_s2"], out["dns_tke_m2_s2"])
    for name in ("total", "longitudinal", "transverse"):
        out["relative_"+name+"_spectrum_l1"] = spectrum_l1(
            r["spectral"], g["spectral"], "E_"+name+"_m3_per_s2")
    for field, p in result["pdf"].items():
        out["pdf_wasserstein_over_dns_std_"+field] = p.get("pooled_wasserstein_over_dns_std")
    return out


def matching_error(reference, candidate):
    differences = [key for key in MATCH_KEYS if reference.get(key) != candidate.get(key)]
    r = [(x["key"], x["source_core_sha256"]) for x in reference["generated_per_snapshot"]]
    c = [(x["key"], x["source_core_sha256"]) for x in candidate["generated_per_snapshot"]]
    if r != c:
        differences.append("paired Gaussian core hashes")
    # DNS statistics must agree; tolerate rounding-level differences across hosts.
    for key in METRICS:
        a, b = mean_metric(reference["reference"],key), mean_metric(candidate["reference"],key)
        if a is None or b is None:
            if a != b:
                differences.append("DNS "+key)
        elif not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-12):
            differences.append("DNS "+key)
    return differences


def compare(root: Path, epoch: int, scope: str):
    rows, cases, missing = [], {}, []
    for case in expected_cases(scope):
        results, errors = {}, {}
        for arm in ARMS:
            directory = root/arm/case.replace("/", "_")
            path = directory/"result.json"
            if not path.is_file():
                status_path = directory/"status.json"
                detail = json.loads(status_path.read_text()) if status_path.is_file() else {"status": "missing"}
                missing.append({"arm": arm, "case": case, **detail})
                continue
            result = json.loads(path.read_text())
            if (result.get("status"),result.get("arm"),result.get("case"),result.get("epoch")) != (
                "complete",arm,case,epoch
            ):
                errors[arm] = ["result status/arm/case/epoch mismatch"]
                continue
            results[arm] = result
            rows.append(read_row(result))
        matched = len(results) == 3 and not errors
        if matched:
            for arm in ARMS[1:]:
                errors[arm] = matching_error(results["a1"], results[arm])
            errors = {k:v for k,v in errors.items() if v}
            matched = not errors
        pairs = {}
        if matched:
            for a,b in (("a1","a2"),("a2","a3"),("a1","a3")):
                aa,bb = results[a],results[b]
                pair = {}
                for key in ("longitudinal_fraction","cross_cancellation","tke_m2_s2","divcurl_trim4"):
                    x,y = mean_metric(aa["generated"],key),mean_metric(bb["generated"],key)
                    pair[key+"_difference"] = y-x if x is not None and y is not None else None
                paired = []
                for x,y in zip(aa["generated_per_snapshot"],bb["generated_per_snapshot"],strict=True):
                    fx = x["spectral"]["longitudinal_energy_fraction_integrated"] if x.get("spectral") else None
                    fy = y["spectral"]["longitudinal_energy_fraction_integrated"] if y.get("spectral") else None
                    paired.append({"key": x["key"], "longitudinal_fraction_difference": fy-fx if fx is not None and fy is not None else None})
                pair["paired_longitudinal_differences"] = paired
                pairs[a+"_to_"+b] = pair
        cases[case] = {"matched_three_arm_comparison": matched, "errors": errors,
                       "completed_arms": list(results), "differences": pairs}
    status = "complete" if not missing and all(c["matched_three_arm_comparison"] for c in cases.values()) else "partial_or_review_required"
    return {"protocol":"m47_10_comparison_v1", "status":status, "epoch":epoch, "scope":scope,
            "cases":cases, "missing_or_failed":missing, "rows":rows,
            "warning":"Metrics are conditional on valid fields; check invalid counts and per-realization paired differences. Validation only; four draws are exploratory."}


def write_comparison(root, epoch, scope):
    result = compare(root, epoch, scope)
    path = root/"comparison.json"
    temp = root/"comparison.json.tmp"
    temp.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    temp.replace(path)
    rows = result["rows"]
    if rows:
        names = list(dict.fromkeys(k for row in rows for k in row))
        temp = root/"comparison.csv.tmp"
        with temp.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=names)
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(root/"comparison.csv")
    print(f"[M47.10] {result['status']}: {path}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--epoch", type=int, choices=(60,100), required=True)
    parser.add_argument("--scope", choices=("anchor","all"), required=True)
    args = parser.parse_args()
    write_comparison(args.root,args.epoch,args.scope)


if __name__ == "__main__":
    main()
