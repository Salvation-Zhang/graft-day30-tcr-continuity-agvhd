#!/usr/bin/env python3
from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

CASES={"REL_2","CR_1","CR_2","CR_4","CR_5"}
CONTROLS={"CR_3","CR_6","CR_7","CR_8"}

def exact_greater(values, n_case):
    values=np.asarray(values,float); obs=values[:n_case].mean()-values[n_case:].mean(); null=[]
    for idx in itertools.combinations(range(len(values)),n_case):
        m=np.zeros(len(values),bool); m[list(idx)]=True
        null.append(values[m].mean()-values[~m].mean())
    return float(obs),float(np.mean(np.asarray(null)>=obs-1e-12)),len(null)

def model_one(g, n_total_d30, rng, n_sim, graft_total=None):
    g=g[g.graft_cells>0].copy().sort_values("graft_cells",ascending=False)
    counts_g=g.graft_cells.to_numpy(float)
    denom=float(counts_g.sum() if graft_total is None else graft_total)
    p=counts_g/denom; n=int(n_total_d30)
    observed=(g.d30_cells.to_numpy(float)>0)
    expected=1-(1-p)**n if n>0 else np.zeros(len(p))
    obs_frac=float(observed.mean()); exp_frac=float(expected.mean())
    if n>0:
        other=max(0.0,1.0-float(p.sum()))
        probs=np.append(p,other); probs=probs/probs.sum()
        sims=rng.multinomial(n,probs,size=n_sim)[:,:len(p)]
        sim_ret=(sims>0).mean(axis=1); sd=float(sim_ret.std(ddof=1))
    else:
        sim_ret=np.zeros(n_sim); sd=np.nan
    z=(exp_frac-obs_frac)/sd if np.isfinite(sd) and sd>0 else np.nan
    return obs_frac,exp_frac,exp_frac-obs_frac,sd,z,n

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--clone_table",required=True,type=Path)
    ap.add_argument("--patient_table",required=True,type=Path)
    ap.add_argument("--out",required=True,type=Path)
    ap.add_argument("--n_sim",type=int,default=20000)
    args=ap.parse_args(); args.out.mkdir(parents=True,exist_ok=True)
    x=pd.read_csv(args.clone_table,sep="\t")
    aliases={
        "patient_id":["patient_id","patient","subject_id"],
        "clonotype":["clonotype","clone_id","clonotype_id","TRB_CDR3aa"],
        "graft_cells":["graft_cells","graft_cell_count","n_graft_cells"],
        "d30_cells":["d30_cells","D30_cells","D30_cell_count","d30_cell_count","n_d30_cells"],
    }
    ren={}
    for target,cands in aliases.items():
        found=next((c for c in cands if c in x.columns),None)
        if found is None: raise ValueError(f"Missing {target}; columns={list(x.columns)}")
        ren[found]=target
    x=x.rename(columns=ren); x.patient_id=x.patient_id.astype(str)
    x=x[x.patient_id.isin(CASES|CONTROLS)].copy()
    x.graft_cells=pd.to_numeric(x.graft_cells,errors="coerce").fillna(0).astype(int)
    x.d30_cells=pd.to_numeric(x.d30_cells,errors="coerce").fillna(0).astype(int)
    pt=pd.read_csv(args.patient_table,sep="\t")
    pid=next(c for c in ["patient_id","patient"] if c in pt.columns)
    depth_col=next(c for c in ["n_D30_TRB_cells","n_d30_trb_cells","n_D30_TCR_cells"] if c in pt.columns)
    d30_depth=dict(zip(pt[pid].astype(str),pd.to_numeric(pt[depth_col])))
    rng=np.random.default_rng(29535912); rows=[]; strata=[]
    for patient,g in x.groupby("patient_id"):
        if patient not in d30_depth: raise ValueError(f"Missing total D30 depth for {patient}")
        graft_total=float(g.loc[g.graft_cells>0,"graft_cells"].sum())
        vals=model_one(g,d30_depth[patient],rng,args.n_sim,graft_total=graft_total)
        rows.append(dict(patient_id=patient,group="aGVHD" if patient in CASES else "control",
                         observed_retained_fraction=vals[0],expected_retained_fraction=vals[1],
                         raw_excess_loss=vals[2],null_sd=vals[3],standardized_excess_loss=vals[4],
                         n_d30_graft_matched_cells=vals[5],n_graft_clonotypes=int((g.graft_cells>0).sum())))
        gg=g[g.graft_cells>0].sort_values("graft_cells",ascending=False).copy()
        gg["rank"]=np.arange(1,len(gg)+1)
        gg["stratum"]=np.where(gg["rank"]<=10,"Top10",np.where(gg.graft_cells>=2,"Expanded_nonTop10","Singleton"))
        for s,sg in gg.groupby("stratum"):
            if len(sg)<2: continue
            sv=model_one(sg,d30_depth[patient],rng,args.n_sim,graft_total=graft_total)
            strata.append(dict(patient_id=patient,group="aGVHD" if patient in CASES else "control",stratum=s,
                                n_clonotypes=len(sg),observed_retained_fraction=sv[0],expected_retained_fraction=sv[1],
                                raw_excess_loss=sv[2],standardized_excess_loss=sv[4]))
    patient=pd.DataFrame(rows); patient.to_csv(args.out/"GSE295359_detection_adjusted_patient_metrics.tsv",sep="\t",index=False)
    strata_df=pd.DataFrame(strata)
    strata_df.to_csv(args.out/"GSE295359_detection_adjusted_abundance_strata.tsv",sep="\t",index=False)
    ordered=pd.concat([patient[patient.group=="aGVHD"],patient[patient.group=="control"]],ignore_index=True)
    for endpoint in ["standardized_excess_loss","raw_excess_loss"]:
        effect,p,n=exact_greater(ordered[endpoint],sum(ordered.group=="aGVHD"))
        out=pd.DataFrame([dict(endpoint=endpoint,n_cases=5,n_controls=4,effect_case_minus_control=effect,
                               exact_one_sided_p=p,n_label_allocations=n,direction_supported=effect>0)])
        mode="w" if endpoint=="standardized_excess_loss" else "a"
        out.to_csv(args.out/"GSE295359_detection_adjusted_exact_tests.tsv",sep="\t",index=False,mode=mode,header=mode=="w")
    stratum_tests=[]
    for stratum,ss in strata_df.groupby("stratum"):
        for endpoint in ["standardized_excess_loss","raw_excess_loss"]:
            use=ss.dropna(subset=[endpoint])
            cases=use[use.group=="aGVHD"]; controls=use[use.group=="control"]
            if len(cases)<2 or len(controls)<2: continue
            ordered_s=pd.concat([cases,controls],ignore_index=True)
            effect,p,n=exact_greater(ordered_s[endpoint],len(cases))
            stratum_tests.append(dict(stratum=stratum,endpoint=endpoint,n_cases=len(cases),n_controls=len(controls),
                                      effect_case_minus_control=effect,exact_one_sided_p=p,n_label_allocations=n,
                                      direction_supported=effect>0))
    pd.DataFrame(stratum_tests).to_csv(args.out/"GSE295359_detection_adjusted_stratum_exact_tests.tsv",sep="\t",index=False)
    print(patient.sort_values(["group","patient_id"]).to_string(index=False))
    print("\nEXACT TESTS")
    print(pd.read_csv(args.out/"GSE295359_detection_adjusted_exact_tests.tsv",sep="\t").to_string(index=False))
    print("\nABUNDANCE-STRATUM EXACT TESTS")
    print(pd.DataFrame(stratum_tests).to_string(index=False))

if __name__=="__main__": main()
