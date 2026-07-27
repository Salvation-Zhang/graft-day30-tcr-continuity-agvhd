#!/usr/bin/env python3
"""Locked combinatorial bounds analysis for unknown GSE295359 aGVHD dates.

This is a sensitivity/bounds analysis, not an attempt to reconstruct chronology.
For k=1,2,3 assumed pre-D30 events among the five eventual aGVHD cases, every
possible affected-case subset is removed. The locked retention composite is
then rebuilt within each admissible dataset and compared with all four controls.
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd


CASES = ["REL_2", "CR_1", "CR_2", "CR_4", "CR_5"]
CONTROLS = ["CR_3", "CR_6", "CR_7", "CR_8"]
METRICS = [
    "graft_clonotype_retention_fraction",
    "graft_cell_weighted_retention_fraction",
    "D30_persistent_cell_fraction",
    "top10_graft_clone_retention_fraction",
]


def exact_label_p(values: np.ndarray, n_case: int) -> tuple[float, float]:
    """Locked one-sided exact P for the prespecified case < control direction."""
    observed = float(values[:n_case].mean() - values[n_case:].mean())
    effects = []
    for idx in itertools.combinations(range(len(values)), n_case):
        mask = np.zeros(len(values), dtype=bool)
        mask[list(idx)] = True
        effects.append(float(values[mask].mean() - values[~mask].mean()))
    effects = np.asarray(effects)
    p = float(np.mean(effects <= observed + 1e-12))
    return observed, p


def make_composite(frame: pd.DataFrame) -> pd.Series:
    """Equal-weight mean of four direction-aligned within-analysis z scores."""
    z = []
    for metric in METRICS:
        x = frame[metric].astype(float)
        sd = float(x.std(ddof=1))
        if not np.isfinite(sd) or sd == 0:
            raise ValueError(f"Metric has zero/invalid SD: {metric}")
        z.append((x - x.mean()) / sd)
    return pd.concat(z, axis=1).mean(axis=1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.input, sep="\t")
    id_candidates = ["patient_id", "patient", "sample_id", "Patient", "sample"]
    id_col = next((c for c in id_candidates if c in df.columns), None)
    if id_col is None:
        raise ValueError(f"Cannot identify patient column. Columns: {list(df.columns)}")
    df[id_col] = df[id_col].astype(str)
    df = df.set_index(id_col, drop=False)

    required_ids = CASES + CONTROLS
    missing_ids = sorted(set(required_ids) - set(df.index))
    missing_metrics = sorted(set(METRICS) - set(df.columns))
    if missing_ids or missing_metrics:
        raise ValueError(f"Missing IDs={missing_ids}; missing metrics={missing_metrics}")

    rows = []
    for k in (1, 2, 3):
        for assumed_post_event in itertools.combinations(CASES, k):
            retained_cases = [x for x in CASES if x not in assumed_post_event]
            ids = retained_cases + CONTROLS
            work = df.loc[ids].copy()
            work["retention_composite"] = make_composite(work)
            values = work.loc[ids, "retention_composite"].to_numpy(float)
            effect, p = exact_label_p(values, len(retained_cases))
            rows.append({
                "assumed_pre_or_by_D30_event_count": k,
                "excluded_as_potentially_post_event_at_D30": ";".join(assumed_post_event),
                "retained_pre_event_case_ids": ";".join(retained_cases),
                "n_retained_cases": len(retained_cases),
                "n_controls": len(CONTROLS),
                "composite_case_minus_control": effect,
                "exact_one_sided_p": p,
                "negative_direction": effect < 0,
                "nominal_p_lt_0_05": p < 0.05,
                "number_label_allocations": math.comb(len(ids), len(retained_cases)),
                "minimum_attainable_one_sided_p": 1 / math.comb(len(ids), len(retained_cases)),
            })

    detail = pd.DataFrame(rows)
    detail.to_csv(args.out / "GSE295359_unknown_event_bounds_all_mappings.tsv", sep="\t", index=False)

    summary_rows = []
    for k, g in detail.groupby("assumed_pre_or_by_D30_event_count", sort=True):
        worst = g.loc[g["composite_case_minus_control"].idxmax()]
        best = g.loc[g["composite_case_minus_control"].idxmin()]
        summary_rows.append({
            "assumed_pre_or_by_D30_event_count": k,
            "n_admissible_mappings": len(g),
            "n_retained_cases": int(g["n_retained_cases"].iloc[0]),
            "effect_min": g["composite_case_minus_control"].min(),
            "effect_median": g["composite_case_minus_control"].median(),
            "effect_max": g["composite_case_minus_control"].max(),
            "fraction_negative_direction": g["negative_direction"].mean(),
            "fraction_nominal_p_lt_0_05": g["nominal_p_lt_0_05"].mean(),
            "worst_case_excluded_subset": worst["excluded_as_potentially_post_event_at_D30"],
            "worst_case_effect": worst["composite_case_minus_control"],
            "worst_case_p": worst["exact_one_sided_p"],
            "best_case_excluded_subset": best["excluded_as_potentially_post_event_at_D30"],
            "best_case_effect": best["composite_case_minus_control"],
            "best_case_p": best["exact_one_sided_p"],
            "minimum_attainable_one_sided_p": g["minimum_attainable_one_sided_p"].iloc[0],
        })
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(args.out / "GSE295359_unknown_event_bounds_summary.tsv", sep="\t", index=False)

    lines = [
        "# GSE295359 unknown-event-date combinatorial bounds", "",
        "This analysis does not recover patient event dates. It asks whether the locked",
        "retention-composite direction survives every possible assignment in which 1, 2,",
        "or 3 of the five eventual aGVHD cases had already developed aGVHD by D30.", "",
        "| Events by D30 | Mappings | Cases retained | Effect range | Negative mappings | P<0.05 mappings | Worst excluded subset |",
        "|---:|---:|---:|---:|---:|---:|---|",
    ]
    for _, r in summary.iterrows():
        lines.append(
            f"| {int(r['assumed_pre_or_by_D30_event_count'])} | {int(r['n_admissible_mappings'])} | "
            f"{int(r['n_retained_cases'])} | {r['effect_min']:.3f} to {r['effect_max']:.3f} | "
            f"{r['fraction_negative_direction']:.1%} | {r['fraction_nominal_p_lt_0_05']:.1%} | "
            f"{r['worst_case_excluded_subset']} |"
        )
    lines += ["", "Interpretation must remain a bounds/sensitivity analysis; it cannot support a prediction claim without actual onset dates."]
    (args.out / "GSE295359_UNKNOWN_EVENT_BOUNDS_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(summary.to_string(index=False))
    print(f"\nWrote results to: {args.out}")


if __name__ == "__main__":
    main()
