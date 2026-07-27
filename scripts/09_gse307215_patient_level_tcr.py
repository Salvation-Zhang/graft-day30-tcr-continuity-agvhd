#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import itertools
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


def truthy(s: pd.Series) -> pd.Series:
    return s.astype(str).str.lower().isin(["true", "1", "yes"])


def patient_from_name(path: Path) -> str | None:
    m = re.search(r"((?:RH|UA)\d+)", path.name, flags=re.I)
    return m.group(1).upper() if m else None


def load_cells(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, compression="gzip" if path.suffix == ".gz" else None, low_memory=False)
    for col in ["productive", "high_confidence", "is_cell"]:
        if col in df.columns:
            df = df[truthy(df[col])]
    if "barcode" not in df.columns:
        raise ValueError(f"No barcode column in {path}")

    cdr3_col = next((c for c in ["cdr3", "cdr3s_aa"] if c in df.columns), None)
    chain_col = next((c for c in ["chain", "locus"] if c in df.columns), None)
    if cdr3_col and chain_col:
        x = df[["barcode", chain_col, cdr3_col]].dropna().astype(str)
        sig = x.groupby("barcode").apply(
            lambda z: "|".join(sorted(set(z[chain_col] + ":" + z[cdr3_col]))),
            include_groups=False,
        )
        return sig.rename("clonotype").reset_index()

    clone_col = next((c for c in ["raw_clonotype_id", "clonotype_id"] if c in df.columns), None)
    if clone_col:
        x = df[["barcode", clone_col]].dropna().astype(str)
        x = x[~x[clone_col].isin(["None", "nan", "", "NoneType"])]
        x = x.groupby("barcode")[clone_col].agg(lambda z: z.value_counts().index[0]).reset_index()
        # 10x numeric clonotype IDs are sample-local and cannot be matched across RH files.
        x[clone_col] = path.name + "::" + x[clone_col]
        return x.rename(columns={clone_col: "clonotype"})
    raise ValueError(f"No clonotype ID or CDR3/chain columns in {path}")


def metrics(clones: np.ndarray) -> dict[str, float]:
    counts = pd.Series(clones).value_counts().to_numpy()
    n = int(counts.sum())
    p = counts / n
    shannon = float(-(p * np.log(p)).sum()) if n else np.nan
    norm_shannon = shannon / math.log(len(counts)) if len(counts) > 1 else 0.0
    return {
        "n_tcr_cells": n,
        "n_unique_clonotypes": len(counts),
        "n_singleton_clonotypes": int((counts == 1).sum()),
        "n_doubleton_clonotypes": int((counts == 2).sum()),
        "maximum_clone_size": int(counts.max()),
        "expanded_clone_cell_fraction": float(counts[counts >= 2].sum() / n),
        "top_clone_cell_fraction": float(counts.max() / n),
        "top10_clone_cell_fraction": float(np.sort(counts)[-10:].sum() / n),
        "normalized_shannon_clonality": float(1 - norm_shannon),
    }


def exact_one_sided(values: np.ndarray, n_severe: int) -> tuple[float, float, int]:
    observed = float(values[:n_severe].mean() - values[n_severe:].mean())
    effects = []
    for idx in itertools.combinations(range(len(values)), n_severe):
        mask = np.zeros(len(values), dtype=bool)
        mask[list(idx)] = True
        effects.append(values[mask].mean() - values[~mask].mean())
    p = float(np.mean(np.asarray(effects) >= observed - 1e-12))
    return observed, p, len(effects)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--contig_dir", required=True, type=Path)
    ap.add_argument("--clinical_map", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--min_depth", type=int, default=30)
    ap.add_argument("--n_rarefactions", type=int, default=1000)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    files = sorted(set(args.contig_dir.rglob("*contig*.csv")) | set(args.contig_dir.rglob("*contig*.csv.gz")))
    found = [(patient_from_name(f), f) for f in files]
    found = [(p, f) for p, f in found if p]
    if not found:
        raise ValueError(f"No RH-labelled contig CSV/CSV.GZ files found under {args.contig_dir}")

    clinical = pd.read_csv(args.clinical_map, sep="\t", dtype=str)
    required = {"sample_id", "patient_id", "clinical_grade"}
    if not required.issubset(clinical.columns):
        raise ValueError(f"Clinical map must contain {sorted(required)}")
    clinical["sample_id"] = clinical["sample_id"].str.upper()
    clinical["patient_id"] = clinical["patient_id"].str.upper()
    grade_map = {"severe": "Severe", "no": "NonSevere", "mild": "NonSevere", "no/mild": "NonSevere", "no, mild": "NonSevere", "nonsevere": "NonSevere", "exclude": "Exclude", "nd": "Exclude"}
    clinical["clinical_grade"] = clinical["clinical_grade"].str.strip().str.lower().map(grade_map)
    sample_to_patient = clinical.drop_duplicates("sample_id").set_index("sample_id")["patient_id"].to_dict()
    patient_grade_table = clinical[["patient_id", "clinical_grade"]].drop_duplicates()
    if patient_grade_table.duplicated("patient_id").any():
        raise ValueError("A patient has conflicting clinical grades in the mapping")
    grade = patient_grade_table.set_index("patient_id")["clinical_grade"].to_dict()

    patient_parts: dict[str, list[pd.DataFrame]] = {}
    inventory = []
    for sample_id, f in found:
        patient = sample_to_patient.get(sample_id)
        if patient is None:
            inventory.append({"sample_id": sample_id, "patient_id": "UNMAPPED", "file": str(f), "n_tcr_cells_file": "", "clinical_grade": "UNMAPPED"})
            continue
        if grade.get(patient) == "Exclude":
            inventory.append({"sample_id": sample_id, "patient_id": patient, "file": str(f), "n_tcr_cells_file": "", "clinical_grade": "Exclude"})
            continue
        cells = load_cells(f)
        # Prefix barcode by file to prevent collisions across multiple biopsies.
        cells["barcode"] = f.name + "::" + cells["barcode"].astype(str)
        patient_parts.setdefault(patient, []).append(cells)
        inventory.append({"sample_id": sample_id, "patient_id": patient, "file": str(f), "n_tcr_cells_file": len(cells), "clinical_grade": grade.get(patient, "UNMAPPED")})
    pd.DataFrame(inventory).to_csv(args.out / "GSE307215_TCR_file_inventory.tsv", sep="\t", index=False)

    unmapped_samples = sorted(set(p for p, _ in found) - set(sample_to_patient))
    if unmapped_samples:
        raise ValueError(f"Patient mapping is missing for RH samples: {unmapped_samples}. See inventory output.")

    pooled = {p: pd.concat(parts, ignore_index=True)["clonotype"].to_numpy(str) for p, parts in patient_parts.items()}
    clone_size_rows = []
    for patient, clones in pooled.items():
        vc = pd.Series(clones).value_counts()
        for size, n_clones in vc.value_counts().sort_index().items():
            clone_size_rows.append({"patient_id": patient, "clinical_grade": grade[patient], "clone_size": int(size), "n_clonotypes": int(n_clones)})
    pd.DataFrame(clone_size_rows).to_csv(args.out / "GSE307215_clone_size_distribution.tsv", sep="\t", index=False)
    eligible = {p: x for p, x in pooled.items() if len(x) >= args.min_depth}
    if len(eligible) < 3:
        raise ValueError("Fewer than three patients meet the locked TCR-depth threshold")
    common_depth = min(map(len, eligible.values()))

    patient_rows = []
    for patient, clones in pooled.items():
        row = {"patient_id": patient, "clinical_grade": grade[patient], "eligible_depth30": len(clones) >= args.min_depth}
        row.update({"unrarefied_" + k: v for k, v in metrics(clones).items()})
        if patient in eligible:
            vals = []
            shannon_vals = []
            for b in range(args.n_rarefactions):
                rng = np.random.default_rng(307215000 + b)
                sampled = rng.choice(clones, size=common_depth, replace=False)
                mm = metrics(sampled)
                vals.append(mm["expanded_clone_cell_fraction"])
                shannon_vals.append(mm["normalized_shannon_clonality"])
            row["rarefied_expanded_clone_cell_fraction"] = float(np.mean(vals))
            row["rarefied_sd"] = float(np.std(vals, ddof=1))
            row["rarefied_normalized_shannon_clonality"] = float(np.mean(shannon_vals))
            row["rarefied_normalized_shannon_sd"] = float(np.std(shannon_vals, ddof=1))
            row["rarefaction_depth"] = common_depth
        patient_rows.append(row)
    patient_df = pd.DataFrame(patient_rows).sort_values(["clinical_grade", "patient_id"])
    patient_df.to_csv(args.out / "GSE307215_patient_level_TCR_metrics.tsv", sep="\t", index=False)

    endpoint_degenerate = (patient_df.loc[patient_df["eligible_depth30"], "unrarefied_expanded_clone_cell_fraction"] == 1.0).all()
    if endpoint_degenerate:
        warning = (
            "QC FAILURE: all patients have unrarefied expanded-clone fraction=1.0. "
            "The locked primary endpoint is degenerate in this input and must not be "
            "interpreted biologically until singleton retention and clonotype fields are audited."
        )
        (args.out / "GSE307215_PRIMARY_ENDPOINT_QC_FAILURE.txt").write_text(warning + "\n", encoding="utf-8")
        print("\n" + warning)

    test = patient_df[patient_df["eligible_depth30"]].copy()
    severe = test[test["clinical_grade"] == "Severe"]
    mild = test[test["clinical_grade"] == "NonSevere"]
    if len(severe) < 2 or len(mild) < 2:
        raise ValueError(f"Need at least 2 eligible patients per grade; Severe={len(severe)}, NonSevere={len(mild)}")
    ordered = pd.concat([severe, mild], ignore_index=True)
    endpoint = "rarefied_normalized_shannon_clonality" if endpoint_degenerate else "rarefied_expanded_clone_cell_fraction"
    values = ordered[endpoint].to_numpy(float)
    effect, p, allocations = exact_one_sided(values, len(severe))
    result = pd.DataFrame([{
        "endpoint": endpoint,
        "endpoint_selection_reason": "locked structural-degeneracy fallback" if endpoint_degenerate else "locked primary endpoint identifiable",
        "n_severe": len(severe), "n_nonsevere": len(mild), "rarefaction_depth": common_depth,
        "mean_severe": severe[endpoint].mean(),
        "mean_nonsevere": mild[endpoint].mean(),
        "effect_severe_minus_nonsevere": effect, "alternative": "greater",
        "exact_one_sided_p": p, "n_label_allocations": allocations,
        "minimum_attainable_one_sided_p": 1 / allocations,
        "direction_supported": effect > 0,
    }])
    result.to_csv(args.out / "GSE307215_locked_patient_level_TCR_test.tsv", sep="\t", index=False)
    print(patient_df.to_string(index=False))
    print("\nLOCKED PRIMARY TEST")
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
