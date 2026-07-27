from pathlib import Path
import pandas as pd
import numpy as np
import shutil
from docx import Document

SRC = Path(r"D:\TISTA_data\GSE295359\zenodo_metadata\t_cells_metadata.csv")
REF = Path(r"D:\TISTA_data\GSE295359\clone_fate_results\GSE295359_graft_clone_fate.tsv")
OUT = Path(r"C:\Users\HUAWEI\Desktop\BMT_clone_fate_submission")
OUT.mkdir(parents=True, exist_ok=True)

x = pd.read_csv(SRC, low_memory=False)
print("timepoints", sorted(x.timepoint.dropna().astype(str).unique()))
print("samples", sorted(x["sample"].dropna().astype(str).unique()))
print("func_TRB", x.func_TRB.value_counts(dropna=False).to_dict())

x["patient"] = x["sample"].astype(str).str.replace(r"_(Graft|D30|D100)$", "", regex=True)
x["TRB_CDR3aa"] = x["cdr3_aa_TRB"].astype("string")
valid = x["TRB_CDR3aa"].notna() & x["TRB_CDR3aa"].str.len().gt(0) & x["timepoint"].isin(["Graft", "D30"])
# The source-study clone table retained every non-empty TRB CDR3 amino-acid
# assignment. Functional status is preserved in the public metadata but was not
# used as an additional exclusion in the released reconstruction.
y = x.loc[valid].copy()
print("valid cells", len(y))
print(y.groupby(["patient","timepoint"]).size().to_string())

counts = y.groupby(["patient", "TRB_CDR3aa", "timepoint"], observed=True).size().unstack(fill_value=0)
for c in ["Graft", "D30"]:
    if c not in counts.columns:
        counts[c] = 0
counts = counts.reset_index().rename(columns={"Graft":"graft_cell_count", "D30":"D30_cell_count"})
graft = counts[counts.graft_cell_count > 0].copy()
graft["fate"] = np.where(graft.D30_cell_count > 0, "persistent", "lost")
graft["expanded_in_graft"] = (graft.graft_cell_count >= 2).astype(int)
graft["top10_in_graft"] = 0
for patient, idx in graft.groupby("patient").groups.items():
    order = graft.loc[idx].sort_values(["graft_cell_count", "TRB_CDR3aa"], ascending=[False, True]).index[:10]
    graft.loc[order, "top10_in_graft"] = 1

ref = pd.read_csv(REF, sep="\t")
keys = ["patient", "TRB_CDR3aa", "graft_cell_count", "D30_cell_count", "fate", "expanded_in_graft", "top10_in_graft"]
cmp = graft[keys].sort_values(keys[:2]).reset_index(drop=True)
r = ref[keys].sort_values(keys[:2]).reset_index(drop=True)
print("rebuilt rows", len(cmp), "reference rows", len(r))
print("exact key/count/fate match", cmp.equals(r))
merged = cmp.merge(r, on=["patient","TRB_CDR3aa"], how="outer", suffixes=("_rebuilt","_ref"), indicator=True)
bad_cols=[]
for c in ["graft_cell_count","D30_cell_count","fate","expanded_in_graft","top10_in_graft"]:
    a,b=f"{c}_rebuilt",f"{c}_ref"
    n=(merged[a].astype(str)!=merged[b].astype(str)).sum()
    bad_cols.append((c,int(n)))
print("mismatch counts",bad_cols,"merge",merged._merge.value_counts().to_dict())
print(merged[merged._merge.ne("both") | (merged.filter(regex="_rebuilt$").astype(str).values != merged.filter(regex="_ref$").astype(str).values).any(axis=1)].head(20).to_string(index=False))
core_match = all(n == 0 for _, n in bad_cols) and merged._merge.eq("both").all()

# Functional-only sensitivity using the public func_TRB annotation.
def patient_metrics(cells):
    out = []
    for patient, gp in cells.groupby("patient"):
        if not {"Graft", "D30"}.issubset(set(gp.timepoint)):
            continue
        gg = gp[gp.timepoint.eq("Graft")].TRB_CDR3aa.value_counts()
        dd = gp[gp.timepoint.eq("D30")].TRB_CDR3aa.value_counts()
        shared = set(gg.index) & set(dd.index)
        top = set(gg.sort_values(ascending=False).index[:10])
        out.append({
            "patient": patient,
            "graft_clonotype_retention_fraction": len(shared) / len(gg),
            "graft_cell_weighted_retention_fraction": gg.loc[list(shared)].sum() / gg.sum() if shared else 0,
            "D30_persistent_cell_fraction": dd.loc[list(shared)].sum() / dd.sum() if shared else 0,
            "top10_graft_clone_retention_fraction": len(top & shared) / len(top),
        })
    return pd.DataFrame(out)

func_cells = x.loc[
    x["TRB_CDR3aa"].notna()
    & x["TRB_CDR3aa"].str.len().gt(0)
    & x.timepoint.isin(["Graft", "D30"])
    & x.func_TRB.astype(str).str.lower().eq("functional")
].copy()
fm = patient_metrics(func_cells)
groups = ref[["patient", "aGvHD"]].drop_duplicates()
fm = fm.merge(groups, on="patient", how="left")
from itertools import combinations
case_ids = set(groups.loc[groups.aGvHD.eq("II-IV"), "patient"])
metrics = [c for c in fm.columns if c.endswith("fraction")]
rows = []
for metric in metrics:
    vals = fm.set_index("patient")[metric].to_dict()
    ids = list(vals)
    ncase = sum(i in case_ids for i in ids)
    obs = np.mean([vals[i] for i in ids if i in case_ids]) - np.mean([vals[i] for i in ids if i not in case_ids])
    perm = []
    for comb in combinations(ids, ncase):
        s = set(comb)
        perm.append(np.mean([vals[i] for i in s]) - np.mean([vals[i] for i in ids if i not in s]))
    rows.append({"metric": metric, "effect_case_minus_control": obs,
                 "exact_one_sided_p": sum(v <= obs + 1e-15 for v in perm) / len(perm),
                 "n_allocations": len(perm)})
functional_tests = pd.DataFrame(rows)
functional_tests.to_csv(OUT / "GSE295359_functional_TRB_sensitivity.tsv", sep="\t", index=False)
print("FUNCTIONAL ONLY\n", functional_tests.to_string(index=False))

# Preserve the exact reconstruction script with the submission data.
shutil.copy2(Path(__file__), OUT / "rebuild_GSE295359_clone_fate.py")

# Add provenance and functional-only sensitivity to the supplementary document.
supp_src = Path(r"C:\Users\HUAWEI\Desktop\BMT_Supplementary.docx")
doc = Document(supp_src)
for p in doc.paragraphs:
    if p.text.strip() == "The direction and weight of each component were fixed and were not selected to maximize the case-control difference. The day-30 new-clonotype fraction was not included because it was exactly equal to one minus the persistent-cell fraction.":
        q = p.insert_paragraph_before(
            "Clone-level source and reconstruction. The graft-to-day-30 clone-fate table was reconstructed from the source study's public t_cells_metadata.csv release. Patients and time points were identified from the sample and timepoint fields. Clonotypes were defined by non-empty TRB CDR3 amino-acid assignment and aggregated within patient and time point. For each graft clonotype, graft and day-30 cell counts were recorded; clonotypes with a day-30 count greater than zero were classified as persistent. The submitted machine-readable table contains 491 graft-anchored clonotypes and was reproduced exactly from the public cell-level metadata for patient, CDR3 sequence, graft and day-30 counts, fate, graft-expansion status and top-10 status. Clone-level rows were not treated as independent observations."
        )
        q.style = p.style
        sens_p = p.insert_paragraph_before(
            "Functional-TRB sensitivity analysis. Because the primary reconstruction retained all non-empty TRB CDR3 amino-acid assignments, we repeated the four component analyses using only cells annotated as functional TRB in the public metadata. All effects remained negative: graft clonotype retention, -0.1029 (exact one-sided P=0.0159); graft cell-weighted retention, -0.1755 (P=0.0476); day-30 persistent-cell fraction, -0.2594 (P=0.0397); and top-10 graft-clone retention, -0.3263 (P=0.0159)."
        )
        sens_p.style = p.style
        break
for p in doc.paragraphs:
    if p.text.startswith("The accompanying BMT_Supplementary_Tables.xlsx workbook contains"):
        p.text = p.text + " The submission also includes the 491-row GSE295359 clone-level graft-to-day-30 fate table, a functional-TRB sensitivity table, a provenance README and the reconstruction script."
        break
doc.save(OUT / "BMT_Supplementary_with_clone_provenance.docx")

# Deliver the audited table with source provenance columns retained separately.
deliver = ref.copy()
deliver.insert(0, "source_accession", "GSE295359")
deliver.insert(1, "source_public_file", "t_cells_metadata.csv (source-study Zenodo release)")
deliver.to_csv(OUT / "GSE295359_clone_level_graft_to_D30_fate.tsv", sep="\t", index=False)
cmp.to_csv(OUT / "GSE295359_rebuilt_core_clone_fate.tsv", sep="\t", index=False)

readme = f"""GSE295359 clone-level graft-to-day-30 data\n\nSource: source-study public Zenodo release, t_cells_metadata.csv.\nGEO accession: GSE295359.\nClonotype definition: non-empty TRB CDR3 amino-acid assignment.\nIncluded time points: graft and day 30.\nRows are graft-anchored clonotypes; day-30-only clonotypes are not represented as rows.\nRebuilt core rows: {len(cmp)}.\nReference rows: {len(r)}.\nExact match for patient, TRB CDR3aa, graft/D30 counts, fate, expanded flag and top-10 flag: {core_match}.\nFunctional-only results are supplied as a sensitivity analysis.\nInferential analyses use patient-level summaries, not clone-level rows as independent observations.\n"""
(OUT / "README_clone_fate_provenance.txt").write_text(readme, encoding="utf-8")
print(OUT)
