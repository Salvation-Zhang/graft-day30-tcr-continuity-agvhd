#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

CASES = ["REL_2", "CR_1", "CR_2", "CR_4", "CR_5"]
CONTROLS = ["CR_3", "CR_6", "CR_7", "CR_8"]
METRICS = [
    ("graft_clonotype_retention_fraction", "Graft clonotype\nretention"),
    ("graft_cell_weighted_retention_fraction", "Cell-weighted\nretention"),
    ("D30_persistent_cell_fraction", "D30 persistent-cell\nfraction"),
    ("top10_graft_clone_retention_fraction", "Top-10 graft-clone\nretention"),
]


def exact_lower(values, n_case):
    values = np.asarray(values, float)
    obs = values[:n_case].mean() - values[n_case:].mean()
    effects = []
    for idx in itertools.combinations(range(len(values)), n_case):
        mask = np.zeros(len(values), bool); mask[list(idx)] = True
        effects.append(values[mask].mean() - values[~mask].mean())
    return obs, np.mean(np.asarray(effects) <= obs + 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--patient_metrics", required=True, type=Path)
    ap.add_argument("--bounds", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args(); args.out.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.patient_metrics, sep="\t")
    id_col = next(c for c in ["patient_id", "patient", "sample_id"] if c in df.columns)
    df[id_col] = df[id_col].astype(str); df = df.set_index(id_col)
    ids = CASES + CONTROLS
    work = df.loc[ids].copy()
    zs = []
    for m, _ in METRICS:
        x = work[m].astype(float); zs.append((x-x.mean())/x.std(ddof=1))
    work["retention_composite"] = pd.concat(zs, axis=1).mean(axis=1)
    comp_effect, comp_p = exact_lower(work.loc[ids, "retention_composite"], len(CASES))

    component_rows = []
    for m, label in METRICS:
        effect, p = exact_lower(work.loc[ids, m], len(CASES))
        component_rows.append({"metric":m, "label":label.replace("\n", " "), "effect":effect, "exact_one_sided_p":p})
    pd.DataFrame(component_rows).to_csv(args.out/"GSE295359_primary_figure_statistics.tsv", sep="\t", index=False)
    pd.DataFrame([{"endpoint":"retention_composite", "effect_case_minus_control_sd":comp_effect, "exact_one_sided_p":comp_p}]).to_csv(args.out/"GSE295359_locked_composite_test.tsv", sep="\t", index=False)

    bounds = pd.read_csv(args.bounds, sep="\t")
    fig = plt.figure(figsize=(15, 10), constrained_layout=True)
    gs = fig.add_gridspec(2, 3, height_ratios=[1, 1.08])

    ax = fig.add_subplot(gs[0,0]); ax.axis("off")
    ax.text(0,1.02,"A",weight="bold",fontsize=17,transform=ax.transAxes)
    ax.text(.5,.91,"Graft",ha="center",weight="bold",fontsize=14)
    ax.text(.5,.69,"↓",ha="center",fontsize=25,color="#56718c")
    ax.text(.5,.51,"Day 30 blood",ha="center",weight="bold",fontsize=14)
    ax.text(.5,.29,"↓",ha="center",fontsize=25,color="#56718c")
    ax.text(.5,.10,"Clonal continuity",ha="center",weight="bold",fontsize=14,color="#173b57")
    ax.text(.5,-.03,"5 eventual grade II–IV aGVHD; 4 controls",ha="center",fontsize=10,color="#596579")

    ax = fig.add_subplot(gs[0,1]); ax.text(-.14,1.02,"B",weight="bold",fontsize=17,transform=ax.transAxes)
    rng=np.random.default_rng(295359)
    for j,(group, plist, color) in enumerate([("Control",CONTROLS,"#2878a8"),("aGVHD",CASES,"#c85742")]):
        vals=work.loc[plist,"retention_composite"].to_numpy()
        ax.scatter(j+rng.uniform(-.08,.08,len(vals)),vals,s=70,color=color,edgecolor="white",linewidth=.8,zorder=3)
        ax.hlines(vals.mean(),j-.20,j+.20,color="black",lw=3)
    ax.set_xticks([0,1],["Controls\n(n=4)","Developed aGVHD\n(n=5)"])
    ax.set_ylabel("Locked retention composite (SD)")
    ax.set_title(f"Case−control effect {comp_effect:.2f} SD\nExact one-sided P={comp_p:.4f}",fontsize=11)
    ax.axhline(0,color="#cbd3dc",lw=1); ax.spines[["top","right"]].set_visible(False)

    ax = fig.add_subplot(gs[0,2]); ax.text(-.14,1.02,"C",weight="bold",fontsize=17,transform=ax.transAxes)
    cr=pd.DataFrame(component_rows).iloc[::-1]
    ax.barh(np.arange(len(cr)),cr.effect,color="#d17a45")
    ax.set_yticks(np.arange(len(cr)),cr.label)
    ax.axvline(0,color="black",lw=1); ax.set_xlabel("Case−control effect (raw scale)")
    for i,(_,r) in enumerate(cr.iterrows()): ax.text(r.effect, i, f"  P={r.exact_one_sided_p:.3f}",va="center",fontsize=9)
    ax.spines[["top","right"]].set_visible(False)

    ax = fig.add_subplot(gs[1,:2]); ax.text(-.07,1.02,"D",weight="bold",fontsize=17,transform=ax.transAxes)
    for i,k in enumerate([1,2,3]):
        g=bounds[bounds["assumed_pre_or_by_D30_event_count"]==k]
        y=np.repeat(i,len(g)); x=g["composite_case_minus_control"].to_numpy()
        ax.scatter(x,y,s=55,color=["#397f9f","#d58a35","#7a6699"][i],alpha=.85)
        ax.hlines(i,x.min(),x.max(),color="black",lw=2)
    ax.set_yticks([0,1,2],["1 case already event-positive\n(4 cases retained)","2 cases already event-positive\n(3 retained)","3 cases already event-positive\n(2 retained)"])
    ax.axvline(0,color="#8d3232",ls="--"); ax.set_xlabel("Composite case−control effect (SD)")
    ax.set_title("All 25 admissible unknown-event-time mappings remained negative",fontsize=12)
    ax.spines[["top","right"]].set_visible(False)

    ax = fig.add_subplot(gs[1,2]); ax.axis("off"); ax.text(-.08,1.02,"E",weight="bold",fontsize=17,transform=ax.transAxes)
    ax.text(.02,.88,"Robustness hierarchy",weight="bold",fontsize=14,color="#173b57")
    items=["TCR-depth rarefaction","Exclusion of REL_2 and CR_6","Leave-one-patient-out direction","Unknown event-time bounds"]
    for i,t in enumerate(items):
        ax.text(.05,.70-i*.15,"✓",fontsize=18,color="#2f8068",weight="bold")
        ax.text(.13,.71-i*.15,t,fontsize=11)
    ax.text(.02,.08,"Interpretation",weight="bold",fontsize=13,color="#173b57")
    ax.text(.02,-.02,"Early post-transplant association;\nnot uniformly pre-event prediction.",fontsize=11,color="#8c3b37")

    fig.suptitle("Reduced graft-to-day-30 T-cell clonal continuity in patients who developed grade II–IV aGVHD",fontsize=18,weight="bold")
    for ext in ["png","svg","pdf"]: fig.savefig(args.out/f"Figure_2_GSE295359_locked_clonal_continuity.{ext}",dpi=300,bbox_inches="tight")
    print(f"Composite effect={comp_effect:.6f}; exact one-sided P={comp_p:.6f}")
    print(f"Wrote figure and statistics to {args.out}")

if __name__ == "__main__": main()
