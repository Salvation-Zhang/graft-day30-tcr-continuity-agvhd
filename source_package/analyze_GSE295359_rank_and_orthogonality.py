from pathlib import Path
from itertools import combinations
import math, shutil
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT=Path(r"D:\TISTA_data\GSE295359")
META=ROOT/"zenodo_metadata"/"t_cells_metadata.csv"
CLONE=ROOT/"clone_fate_results"/"GSE295359_graft_clone_fate.tsv"
PAT=ROOT/"clone_fate_results"/"GSE295359_patient_clone_fate.tsv"
OUT=Path(r"C:\Users\HUAWEI\Desktop\BMT_depth_upgrade")
OUT.mkdir(parents=True,exist_ok=True)
CASE={"CR_1","CR_2","CR_4","CR_5","REL_2"}

def exact_group(vals,alternative="two-sided"):
    vals={k:float(v) for k,v in vals.items() if pd.notna(v)}; ids=list(vals); n=sum(i in CASE for i in ids)
    if n==0 or n==len(ids): return np.nan,np.nan,len(ids)
    obs=np.mean([vals[i] for i in ids if i in CASE])-np.mean([vals[i] for i in ids if i not in CASE])
    perm=[]
    for comb in combinations(ids,n):
        s=set(comb); perm.append(np.mean([vals[i] for i in s])-np.mean([vals[i] for i in ids if i not in s]))
    if alternative=="less": p=np.mean(np.array(perm)<=obs+1e-15)
    elif alternative=="greater": p=np.mean(np.array(perm)>=obs-1e-15)
    else: p=np.mean(np.abs(perm)>=abs(obs)-1e-15)
    return obs,p,len(perm)

def rank_metrics(df,label):
    rows=[]; strata=[]
    for patient,g in df.groupby("patient"):
        g=g.sort_values(["graft_cell_count","TRB_CDR3aa"],ascending=[False,True]).copy(); g["rank"]=range(1,len(g)+1); g["retained"]=(g.D30_cell_count>0).astype(int)
        def frac(mask):
            z=g[mask]; return z.retained.mean() if len(z) else np.nan
        r1=frac(g["rank"].le(5)); r2=frac(g["rank"].between(6,10)); r3=frac(g["rank"].between(11,25)); r4=frac(g["rank"].gt(25)); top=frac(g["rank"].le(10)); low=frac(g["rank"].gt(10))
        # Retention concentration among higher ranks: area under cumulative retained fraction curve.
        cum=g.retained.cumsum()/max(g.retained.sum(),1); auc=np.trapz(cum,dx=1/max(len(g)-1,1))
        rows.append({"definition":label,"patient":patient,"group":"aGVHD" if patient in CASE else "control","n_graft_clonotypes":len(g),"rank1_5":r1,"rank6_10":r2,"rank11_25":r3,"rank_gt25":r4,"top10":top,"lower_than_10":low,"dominant_retention_advantage":top-low if pd.notna(low) else np.nan,"retention_rank_auc":auc})
        for name,val in [("1-5",r1),("6-10",r2),("11-25",r3),(">25",r4)]: strata.append({"definition":label,"patient":patient,"group":"aGVHD" if patient in CASE else "control","rank_stratum":name,"retention":val})
    return pd.DataFrame(rows),pd.DataFrame(strata)

cl=pd.read_csv(CLONE,sep="\t")
all_rank,all_strata=rank_metrics(cl,"all_nonempty_TRB")

meta=pd.read_csv(META,low_memory=False); meta["patient"]=meta["sample"].astype(str).str.replace(r"_(Graft|D30|D100)$","",regex=True); meta["TRB_CDR3aa"]=meta["cdr3_aa_TRB"].astype("string")
f=meta[meta.TRB_CDR3aa.notna() & meta.TRB_CDR3aa.str.len().gt(0) & meta.timepoint.isin(["Graft","D30"]) & meta.func_TRB.astype(str).str.lower().eq("functional")]
fc=f.groupby(["patient","TRB_CDR3aa","timepoint"]).size().unstack(fill_value=0).reset_index().rename(columns={"Graft":"graft_cell_count","D30":"D30_cell_count"}); fc=fc[fc.graft_cell_count.gt(0)]
func_rank,func_strata=rank_metrics(fc,"functional_TRB")
rank=pd.concat([all_rank,func_rank]); strata=pd.concat([all_strata,func_strata]); tests=[]
for definition,d in rank.groupby("definition"):
    for metric in ["rank1_5","rank6_10","rank11_25","rank_gt25","top10","lower_than_10","dominant_retention_advantage","retention_rank_auc"]:
        e,p,n=exact_group(d.set_index("patient")[metric].to_dict(),"less")
        signs=[]
        for omit in d.patient:
            dd=d[d.patient.ne(omit)]; ee,_,_=exact_group(dd.set_index("patient")[metric].to_dict(),"less"); signs.append(ee<0 if pd.notna(ee) else np.nan)
        tests.append({"definition":definition,"metric":metric,"effect_case_minus_control":e,"exact_one_sided_p":p,"n_allocations":n,"lopo_fraction_negative":np.nanmean(signs)})
rank_tests=pd.DataFrame(tests)

def indices(counts):
    a=np.asarray(counts,float); a=a[a>0]; n=a.sum(); p=a/n; s=len(a); H=-(p*np.log(p)).sum(); sim=(p*p).sum()
    top=np.sort(p)[::-1]
    sa=np.sort(a); gini=(2*np.sum(np.arange(1,s+1)*sa)/(s*sa.sum())-(s+1)/s) if s>1 else 0
    return {"richness":s,"shannon":H,"normalized_shannon":H/np.log(s) if s>1 else 0,"simpson_concentration":sim,"inverse_simpson":1/sim,"gini":gini,"top1_fraction":top[0],"top10_fraction":top[:10].sum(),"expanded_cell_fraction":a[a>=2].sum()/n}

div=[]
for definition,xx in [("all_nonempty_TRB",meta[meta.TRB_CDR3aa.notna() & meta.TRB_CDR3aa.str.len().gt(0)]),("functional_TRB",meta[meta.TRB_CDR3aa.notna() & meta.TRB_CDR3aa.str.len().gt(0) & meta.func_TRB.astype(str).str.lower().eq("functional")])]:
    xx=xx[xx.timepoint.isin(["Graft","D30"])].copy()
    for (patient,tp),g in xx.groupby(["patient","timepoint"]):
        if patient=="REL_1": continue
        z=indices(g.TRB_CDR3aa.value_counts().values); z.update({"definition":definition,"patient":patient,"group":"aGVHD" if patient in CASE else "control","timepoint":tp,"tcr_cells":len(g)}); div.append(z)
div=pd.DataFrame(div)
pt=pd.read_csv(PAT,sep="\t"); comps=["graft_clonotype_retention_fraction","graft_cell_weighted_retention_fraction","D30_persistent_cell_fraction","top10_graft_clone_retention_fraction"]
pt["continuity_composite"]=pt[comps].apply(lambda s:(s-s.mean())/s.std(ddof=0)).mean(axis=1)
def spearman_local(x,y):
    a=pd.Series(x).rank().to_numpy(float); b=pd.Series(y).rank().to_numpy(float)
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 else np.nan

divtests=[]; cors=[]
for (definition,tp),d in div.groupby(["definition","timepoint"]):
    for metric in ["richness","shannon","normalized_shannon","simpson_concentration","inverse_simpson","gini","top1_fraction","top10_fraction","expanded_cell_fraction","tcr_cells"]:
        e,p,n=exact_group(d.set_index("patient")[metric].to_dict(),"two-sided"); divtests.append({"definition":definition,"timepoint":tp,"metric":metric,"effect_case_minus_control":e,"exact_two_sided_p":p,"n_allocations":n})
        m=d[["patient",metric]].merge(pt[["patient","continuity_composite"]],on="patient"); rho=spearman_local(m[metric],m.continuity_composite); cors.append({"definition":definition,"timepoint":tp,"metric":metric,"spearman_rho_with_continuity":rho})
divtests=pd.DataFrame(divtests); cors=pd.DataFrame(cors)

rank.to_csv(OUT/"GSE295359_patient_rank_retention_metrics.tsv",sep="\t",index=False); strata.to_csv(OUT/"GSE295359_rank_stratum_retention.tsv",sep="\t",index=False); rank_tests.to_csv(OUT/"GSE295359_rank_retention_exact_tests.tsv",sep="\t",index=False); div.to_csv(OUT/"GSE295359_patient_diversity_clonality.tsv",sep="\t",index=False); divtests.to_csv(OUT/"GSE295359_diversity_exact_tests.tsv",sep="\t",index=False); cors.to_csv(OUT/"GSE295359_continuity_diversity_correlations.tsv",sep="\t",index=False)

print("RANK TESTS\n",rank_tests.to_string(index=False)); print("\nDAY30 DIVERSITY TESTS\n",divtests[divtests.timepoint.eq("D30")].to_string(index=False)); print("\nCORRELATIONS\n",cors[cors.timepoint.eq("D30")].to_string(index=False))

fig,axs=plt.subplots(1,3,figsize=(12,3.8))
colors={"aGVHD":"#C94C4C","control":"#3C78A8"}
dd=strata[strata.definition.eq("all_nonempty_TRB")]; order=["1-5","6-10","11-25",">25"]
for group in ["aGVHD","control"]:
    z=dd[dd.group.eq(group)].groupby("rank_stratum").retention.agg(["mean","sem"]).reindex(order); axs[0].errorbar(order,z["mean"],yerr=z["sem"],marker="o",label=group,color=colors[group])
axs[0].set_ylabel("Graft-clone retention"); axs[0].set_xlabel("Graft abundance rank"); axs[0].legend(frameon=False); axs[0].set_title("Rank-dependent retention")
rr=rank[rank.definition.eq("all_nonempty_TRB")];
for j,(metric,title) in enumerate([("dominant_retention_advantage","Top-10 retention advantage"),("retention_rank_auc","Retention-rank AUC")],start=1):
    for xi,group in enumerate(["aGVHD","control"]):
        vals=rr.loc[rr.group.eq(group),metric].dropna(); axs[j].scatter(np.full(len(vals),xi)+np.linspace(-.05,.05,len(vals)),vals,color=colors[group]); axs[j].hlines(vals.mean(),xi-.22,xi+.22,color="black")
    axs[j].set_xticks([0,1],["aGVHD","Control"]); axs[j].set_title(title); axs[j].axhline(0,color="#999",lw=.7,ls="--") if metric.startswith("dominant") else None
fig.tight_layout(); fig.savefig(OUT/"Figure_rank_retention_candidate.pdf"); fig.savefig(OUT/"Figure_rank_retention_candidate.png",dpi=300); plt.close(fig)
shutil.copy2(Path(__file__),OUT/"analyze_GSE295359_rank_and_orthogonality.py")
print("OUTPUT",OUT)
def spearman(x,y):
    a=pd.Series(x).rank().to_numpy(float); b=pd.Series(y).rank().to_numpy(float)
    return float(np.corrcoef(a,b)[0,1]) if len(a)>1 else np.nan
