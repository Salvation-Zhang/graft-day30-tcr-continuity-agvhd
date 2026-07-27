"""Depth-robust patient-level TCR clone-retention audit for GSE295359.

The cell-level clone table is used only for within-patient rarefaction.
All case-control tests use one summary value per patient.
"""

from __future__ import annotations

import csv
import itertools
import json
from pathlib import Path
import os

import numpy as np


INPUT_DIR = Path(os.environ.get("GSE295359_RESULTS", "data/GSE295359/clone_fate_results"))
OUT_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"
SEED = 295359
N_ITER = 5000
DEPTHS = (20, 30)

METRICS = (
    "clonotype_retention",
    "graft_cell_weighted_retention",
    "D30_persistent_cell_fraction",
    "top10_graft_clone_retention",
)


def read_tsv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def write_tsv(path, rows):
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def exact_test(values, labels):
    values = np.asarray(values, float)
    labels = np.asarray(labels, bool)
    obs = values[labels].mean() - values[~labels].mean()
    null = []
    for chosen in itertools.combinations(range(len(values)), int(labels.sum())):
        mask = np.zeros(len(values), bool)
        mask[list(chosen)] = True
        null.append(values[mask].mean() - values[~mask].mean())
    null = np.asarray(null)
    p = np.mean(np.abs(null) >= abs(obs) - 1e-12)
    return float(obs), float(p), int(len(null))


def bh(p_values):
    p = np.asarray(p_values, float)
    order = np.argsort(p)
    ranked = p[order]
    q = np.minimum.accumulate((ranked * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    result = np.empty_like(q)
    result[order] = np.minimum(q, 1)
    return result


def expand_clone_counts(rows, patient_rows):
    patients = {}
    for row in rows:
        patient = row["patient"]
        entry = patients.setdefault(patient, {
            "aGvHD": row["aGvHD"], "remission_status": row["remission_status"],
            "graft": [], "D30": []
        })
        clone = row["TRB_CDR3aa"]
        entry["graft"].extend([clone] * int(row["graft_cell_count"]))
        entry["D30"].extend([clone] * int(row["D30_cell_count"]))
    for entry in patients.values():
        entry["graft"] = np.asarray(entry["graft"], dtype=object)
    # The clone-level table is graft-anchored and therefore contains D30 counts
    # only for clones already seen in the graft. Restore the remaining D30 cells
    # as unique non-graft sentinels. Their within-D30 clone identities are not
    # needed for graft-to-D30 persistence, but they must remain in the sampling
    # denominator.
    totals = {row["patient"]: int(row["n_D30_TRB_cells"]) for row in patient_rows}
    for patient, entry in patients.items():
        residual = totals[patient] - len(entry["D30"])
        if residual < 0:
            raise ValueError(f"D30 persistent counts exceed total for {patient}")
        entry["D30"].extend([]) if isinstance(entry["D30"], list) else None
        persistent = list(entry["D30"])
        persistent.extend([f"__D30_NEW_{patient}_{i}" for i in range(residual)])
        entry["D30"] = np.asarray(persistent, dtype=object)
    return patients


def metrics_from_draw(graft, d30):
    graft_clones, graft_counts = np.unique(graft, return_counts=True)
    d30_clones, d30_counts = np.unique(d30, return_counts=True)
    g = dict(zip(graft_clones, graft_counts))
    d = dict(zip(d30_clones, d30_counts))
    persistent = set(g) & set(d)
    top10 = {clone for clone, _ in sorted(g.items(), key=lambda x: (-x[1], str(x[0])))[:10]}
    return {
        "clonotype_retention": len(persistent) / len(g),
        "graft_cell_weighted_retention": sum(g[c] for c in persistent) / len(graft),
        "D30_persistent_cell_fraction": sum(d[c] for c in persistent) / len(d30),
        "top10_graft_clone_retention": len(top10 & persistent) / len(top10),
    }


def rarefy_patient(entry, depth, rng):
    accum = {metric: 0.0 for metric in METRICS}
    graft = entry["graft"]
    d30 = entry["D30"]
    for _ in range(N_ITER):
        g = graft[rng.choice(len(graft), depth, replace=False)]
        d = d30[rng.choice(len(d30), depth, replace=False)]
        values = metrics_from_draw(g, d)
        for metric in METRICS:
            accum[metric] += values[metric]
    return {metric: accum[metric] / N_ITER for metric in METRICS}


def retention_composite(rows):
    """Mean within-analysis z score of four predeclared retention metrics."""
    matrix = np.asarray([[float(row[m]) for m in METRICS] for row in rows])
    sd = matrix.std(axis=0, ddof=1)
    z = (matrix - matrix.mean(axis=0)) / np.where(sd > 0, sd, np.nan)
    return np.nanmean(z, axis=1)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    clone_rows = read_tsv(INPUT_DIR / "GSE295359_graft_clone_fate.tsv")
    patient_rows = read_tsv(INPUT_DIR / "GSE295359_patient_clone_fate.tsv")
    patients = expand_clone_counts(clone_rows, patient_rows)
    rng = np.random.default_rng(SEED)

    # Confirm mathematical redundancy of the two D30 fractions.
    complement_error = max(
        abs(float(row["D30_new_clonotype_cell_fraction"]) +
            float(row["D30_persistent_cell_fraction"]) - 1.0)
        for row in patient_rows
    )

    rare_rows = []
    test_rows = []
    for depth in DEPTHS:
        eligible = {
            patient: entry for patient, entry in patients.items()
            if len(entry["graft"]) >= depth and len(entry["D30"]) >= depth
        }
        summaries = []
        for patient, entry in sorted(eligible.items()):
            summary = rarefy_patient(entry, depth, rng)
            row = {
                "depth": depth, "patient": patient, "aGvHD": entry["aGvHD"],
                "remission_status": entry["remission_status"],
                "original_graft_depth": len(entry["graft"]),
                "original_D30_depth": len(entry["D30"]), **summary,
            }
            summaries.append(row)
            rare_rows.append(row)
        labels = np.asarray([row["aGvHD"] == "II-IV" for row in summaries])
        for metric in METRICS:
            effect, p, n_perm = exact_test([row[metric] for row in summaries], labels)
            test_rows.append({
                "analysis": f"rarefaction_depth_{depth}", "metric": metric,
                "n_cases": int(labels.sum()), "n_controls": int((~labels).sum()),
                "effect_case_minus_control": effect, "exact_two_sided_p": p,
                "n_allocations": n_perm,
            })
        composite = retention_composite(summaries)
        for row, value in zip(summaries, composite):
            row["retention_composite"] = value
        effect, p, n_perm = exact_test(composite, labels)
        test_rows.append({
            "analysis": f"rarefaction_depth_{depth}", "metric": "retention_composite",
            "n_cases": int(labels.sum()), "n_controls": int((~labels).sum()),
            "effect_case_minus_control": effect, "exact_two_sided_p": p,
            "n_allocations": n_perm,
        })

    # Original-depth analysis after jointly excluding the two prespecified
    # lowest-depth subjects REL_2 and CR_6.
    original = [row for row in patient_rows if row["patient"] not in {"REL_2", "CR_6"}]
    labels = np.asarray([row["aGvHD"] == "II-IV" for row in original])
    original_numeric = []
    for row in original:
        converted = {"patient": row["patient"], "aGvHD": row["aGvHD"]}
        converted.update({metric: float(row[{
            "clonotype_retention": "graft_clonotype_retention_fraction",
            "graft_cell_weighted_retention": "graft_cell_weighted_retention_fraction",
            "D30_persistent_cell_fraction": "D30_persistent_cell_fraction",
            "top10_graft_clone_retention": "top10_graft_clone_retention_fraction",
        }[metric]]) for metric in METRICS})
        original_numeric.append(converted)
    for metric in METRICS:
        effect, p, n_perm = exact_test([row[metric] for row in original_numeric], labels)
        test_rows.append({
            "analysis": "exclude_REL_2_and_CR_6", "metric": metric,
            "n_cases": int(labels.sum()), "n_controls": int((~labels).sum()),
            "effect_case_minus_control": effect, "exact_two_sided_p": p,
            "n_allocations": n_perm,
        })
    composite = retention_composite(original_numeric)
    effect, p, n_perm = exact_test(composite, labels)
    test_rows.append({
        "analysis": "exclude_REL_2_and_CR_6", "metric": "retention_composite",
        "n_cases": int(labels.sum()), "n_controls": int((~labels).sum()),
        "effect_case_minus_control": effect, "exact_two_sided_p": p,
        "n_allocations": n_perm,
    })

    for analysis in sorted(set(row["analysis"] for row in test_rows)):
        subset = [row for row in test_rows if row["analysis"] == analysis]
        q = bh([row["exact_two_sided_p"] for row in subset])
        for row, value in zip(subset, q):
            row["within_analysis_BH_FDR"] = float(value)

    write_tsv(OUT_DIR / "GSE295359_depth_rarefied_patient_metrics.tsv", rare_rows)
    write_tsv(OUT_DIR / "GSE295359_depth_robust_exact_tests.tsv", test_rows)
    audit = {
        "seed": SEED,
        "iterations_per_patient_depth": N_ITER,
        "depths": DEPTHS,
        "composite_metrics": METRICS,
        "D30_new_plus_persistent_max_absolute_error": complement_error,
        "independent_D30_endpoint_retained": "D30_persistent_cell_fraction",
        "D30_new_fraction_separately_tested": False,
        "unit_of_inference": "patient",
    }
    (OUT_DIR / "GSE295359_depth_robust_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    print("Complement error:", complement_error)
    for row in test_rows:
        print(row)


if __name__ == "__main__":
    main()
