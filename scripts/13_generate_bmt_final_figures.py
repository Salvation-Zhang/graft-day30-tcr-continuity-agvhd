#!/usr/bin/env python3
from pathlib import Path
import os
import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

OUT=Path(os.environ.get("BMT_FIGURE_OUTPUT", "outputs/figures"))
OUT.mkdir(parents=True,exist_ok=True)
RED="#C64A42"; BLUE="#2E7FB8"; TEAL="#2A9D8F"; GREY="#6B7280"; LIGHT="#D9E2EC"
plt.rcParams.update({"font.family":"Arial","font.size":10,"axes.titlesize":12,"axes.labelsize":10,"pdf.fonttype":42})

P295=Path(os.environ.get("GSE295359_RESULTS", "data/GSE295359/clone_fate_results"))
P269=Path(os.environ.get("GSE269338_RESULTS", "data/GSE269338/composition_state_results"))
P307=Path(os.environ.get("GSE307215_RESULTS", "data/GSE307215/patient_level_tcr_results"))
DEPTH=Path(os.environ.get("DEPTH_RESULTS", "data/processed"))
CASES=["REL_2","CR_1","CR_2","CR_4","CR_5"]; CTRLS=["CR_3","CR_6","CR_7","CR_8"]
METRICS=[("graft_clonotype_retention_fraction","Clonotype retention"),("graft_cell_weighted_retention_fraction","Cell-weighted retention"),("D30_persistent_cell_fraction","D30 persistent-cell fraction"),("top10_graft_clone_retention_fraction","Top-10 retention")]

def panel(ax,label): ax.text(-.13,1.08,label,transform=ax.transAxes,fontsize=16,fontweight="bold",va="top")
def clean(ax): ax.spines[["top","right"]].set_visible(False)
def exact_lower(v,n):
    v=np.asarray(v,float); obs=v[:n].mean()-v[n:].mean(); null=[]
    for ix in itertools.combinations(range(len(v)),n):
        m=np.zeros(len(v),bool);m[list(ix)]=1;null.append(v[m].mean()-v[~m].mean())
    return obs,np.mean(np.asarray(null)<=obs+1e-12)
def composite(frame):
    z=[]
    for m,_ in METRICS:
        x=frame[m].astype(float);z.append((x-x.mean())/x.std(ddof=1))
    return pd.concat(z,axis=1).mean(axis=1)
def dots(ax,groups,values,ylabel,title=None,errors=None):
    rng=np.random.default_rng(44)
    for j,(lab,ids,col) in enumerate(groups):
        vv=np.asarray([values[i] for i in ids],float); xx=j+rng.uniform(-.07,.07,len(vv))
        if errors is not None: ax.errorbar(xx,vv,yerr=[errors[i] for i in ids],fmt="none",ecolor=col,alpha=.45,capsize=2)
        ax.scatter(xx,vv,s=54,color=col,edgecolor="white",linewidth=.7,zorder=3);ax.hlines(vv.mean(),j-.19,j+.19,color="black",lw=2.4)
    ax.set_xticks(range(len(groups)),[g[0] for g in groups]);ax.set_ylabel(ylabel);clean(ax)
    if title: ax.set_title(title)

# Figure 1
df=pd.read_csv(P295/"GSE295359_patient_clone_fate.tsv",sep="\t").set_index("patient")
component_tests=pd.read_csv(P295/"GSE295359_clone_fate_exact_tests.tsv",sep="\t")
ids=CASES+CTRLS; w=df.loc[ids].copy(); w["composite"]=composite(w)
ce,cp=exact_lower(w.loc[ids,"composite"],5)
fig,axs=plt.subplots(1,3,figsize=(14,4.5),constrained_layout=True)
ax=axs[0];panel(ax,"A");ax.axis("off");ax.set_title("Paired graft-to-day-30 design")
ax.text(.5,.83,"Donor graft TRB repertoire",ha="center",fontsize=13,fontweight="bold",color="#174A6E")
ax.annotate("",xy=(.5,.48),xytext=(.5,.75),arrowprops=dict(arrowstyle="->",lw=2,color=GREY))
ax.text(.5,.42,"Day-30 circulating TRB repertoire",ha="center",fontsize=13,fontweight="bold",color="#174A6E")
ax.text(.5,.19,"5 patients who developed grade II-IV aGVHD\n4 controls",ha="center",fontsize=11)
vals=w["composite"].to_dict();dots(axs[1],[('Developed aGVHD',CASES,RED),('Controls',CTRLS,BLUE)],vals,"Retention composite (SD)",f"Effect {ce:.3f} SD; one-sided exact P={cp:.4f}");panel(axs[1],"B");axs[1].axhline(0,color=LIGHT,lw=1)
effects=[];ps=[]
for m,l in METRICS:
    e=float(w.loc[CASES,m].mean()-w.loc[CTRLS,m].mean())
    source_row=component_tests[(component_tests.metric==m)&(component_tests.analysis=="primary")]
    p=float(source_row.exact_two_sided_p.iloc[0])
    effects.append(e);ps.append(p)
ax=axs[2];panel(ax,"C");yy=np.arange(4);ax.barh(yy,effects,color=TEAL);ax.axvline(0,color="black",lw=.8);ax.set_yticks(yy,[x[1] for x in METRICS]);ax.invert_yaxis();ax.set_xlabel("Case-control effect (raw scale)");ax.set_title("Four descriptive components")
for y,e,p in zip(yy,effects,ps):ax.text(e,y,f"  P={p:.4f}",va="center",fontsize=9)
clean(ax);fig.suptitle("Reduced graft-to-day-30 T-cell clonal continuity",fontsize=17,fontweight="bold")
fig.savefig(OUT/"Figure_1_GSE295359_locked_composite.pdf",bbox_inches="tight");plt.close(fig)

# Figure 2
depth=pd.read_csv(DEPTH/"GSE295359_depth_robust_exact_tests.tsv",sep="\t")
bounds=pd.read_csv(P295/"GSE295359_unknown_event_bounds_all_mappings.tsv",sep="\t")
fig,axs=plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
ax=axs[0,0];panel(ax,"A");sub=depth[depth.metric=="retention_composite"];labs=["Full cohort","Depth 20","Depth 30"];eff=[ce,float(sub[sub.analysis=="rarefaction_depth_20"].effect.iloc[0]),float(sub[sub.analysis=="rarefaction_depth_30"].effect.iloc[0])];ax.bar(labs,eff,color=[TEAL,"#66B2A5","#99CFC5"]);ax.axhline(0,color="black",lw=.8);ax.set_ylabel("Composite effect (SD)");ax.set_title("TCR-depth sensitivity");clean(ax)
ax=axs[0,1];panel(ax,"B");ex=float(sub[sub.analysis=="exclude_REL_2_and_CR_6"].effect.iloc[0]);ax.bar(["Full cohort\n5 vs 4","Exclude REL_2 + CR_6\n4 vs 3"],[ce,ex],color=[TEAL,"#E9A23B"]);ax.axhline(0,color="black",lw=.8);ax.set_ylabel("Composite effect (SD)");ax.set_title("Patient-exclusion sensitivity");ax.text(1,ex+.07,"P=0.0286",ha="center",va="bottom");clean(ax)
ax=axs[1,0];panel(ax,"C");lopo=[]
for omit in ids:
    remain=[i for i in ids if i!=omit];ww=df.loc[remain].copy();ww["c"]=composite(ww);nc=sum(i in CASES for i in remain);order=[i for i in remain if i in CASES]+[i for i in remain if i in CTRLS];lopo.append((omit,ww.loc[order,"c"].iloc[:nc].mean()-ww.loc[order,"c"].iloc[nc:].mean()))
ax.scatter(range(len(lopo)),[x[1] for x in lopo],s=55,color=[RED if x[0] in CASES else BLUE for x in lopo]);ax.axhline(0,color="black",lw=.8);ax.set_xticks(range(len(lopo)),[x[0] for x in lopo],rotation=45);ax.set_ylabel("LOPO composite effect (SD)");ax.set_title("Leave-one-patient-out direction");clean(ax)
ax=axs[1,1];panel(ax,"D")
for j,k in enumerate([1,2,3]):
    g=bounds[bounds.assumed_pre_or_by_D30_event_count==k];x=g.composite_case_minus_control.to_numpy();ax.scatter(x,np.repeat(j,len(x)),s=45,color=[BLUE,"#E9A23B","#7D67A8"][j],alpha=.85);ax.hlines(j,x.min(),x.max(),color="black",lw=2)
ax.axvline(0,color=RED,ls="--");ax.set_yticks([0,1,2],["1 event by D30","2 events by D30","3 events by D30"]);ax.set_xlabel("Composite effect (SD)");ax.set_title("All 25 event-time mappings remained negative");clean(ax)
fig.suptitle("Robustness of the clonal-continuity association",fontsize=17,fontweight="bold");fig.savefig(OUT/"Figure_2_GSE295359_robustness.pdf",bbox_inches="tight");plt.close(fig)

# Figure 3
t=pd.read_csv(P269/"GSE269338_Tcell_patient_scores.tsv",sep="\t"); pre=t[t.group=="pre_aGVHD"].copy();con=t[t.group=="control"].groupby("patient",as_index=False).agg({"published_CTL_CXCR3_CD70":"mean","external_GZMK_tissue_homing_CTL":"mean"});
pre["patient"]=pre.patient.astype(str);con["patient"]=con.patient.astype(str);cases269=pre.patient.tolist();ctrl269=con.patient.tolist();all269=pd.concat([pre[["patient","published_CTL_CXCR3_CD70","external_GZMK_tissue_homing_CTL"]],con],ignore_index=True).set_index("patient")
lopo269=pd.read_csv(P269/"GSE269338_CTL_LOPO_sensitivity.tsv",sep="\t");null=pd.read_csv(P269/"GSE269338_CTL_matched_random_module_effects.tsv",sep="\t").null_effect
fig,axs=plt.subplots(2,2,figsize=(11,8),constrained_layout=True)
vals=all269.published_CTL_CXCR3_CD70.to_dict();dots(axs[0,0],[('Pre-aGVHD',cases269,RED),('Controls',ctrl269,BLUE)],vals,"CTL CXCR3/CD70 score","Effect +0.3107; one-sided exact P=0.0857");panel(axs[0,0],"A")
ax=axs[0,1];panel(ax,"B");ll=lopo269[lopo269.variable=="published_CTL_CXCR3_CD70"];ax.scatter(range(len(ll)),ll.effect_case_minus_control,s=55,color=[RED if g=="pre_aGVHD" else BLUE for g in ll.omitted_group]);ax.axhline(0,color="black",lw=.8);ax.set_xticks(range(len(ll)),ll.omitted_patient.astype(str),rotation=45);ax.set_ylabel("Case-control effect");ax.set_title("All 7 LOPO effects remained positive");clean(ax)
vals=all269.external_GZMK_tissue_homing_CTL.to_dict();dots(axs[1,0],[('Pre-aGVHD',cases269,RED),('Controls',ctrl269,BLUE)],vals,"External five-gene score","Effect +0.2055; two-sided exact P=0.1143");panel(axs[1,0],"C")
ax=axs[1,1];panel(ax,"D");ax.hist(null,bins=35,color="#CFDCE8",edgecolor="white");ax.axvline(.205543,color=RED,lw=3);ax.text(.98,.94,"Observed effect = 0.2055\n11/5,000 null effects ≥ observed\nEmpirical P = 0.0024",ha="right",va="top",transform=ax.transAxes);ax.set_xlabel("Matched random-module effect");ax.set_ylabel("Count");ax.set_title("Module specificity, not patient-level significance");clean(ax)
fig.suptitle("Strictly pre-event circulating CTL-state support",fontsize=17,fontweight="bold");fig.savefig(OUT/"Figure_3_GSE269338_pre_event_support.pdf",bbox_inches="tight");plt.close(fig)

# Figure 4
g=pd.read_csv(P307/"GSE307215_patient_level_TCR_metrics.tsv",sep="\t");g.eligible_depth30=g.eligible_depth30.astype(str).str.lower().eq("true");gg=g[g.eligible_depth30].copy();sev=gg[gg.clinical_grade=="Severe"].patient_id.tolist();non=gg[gg.clinical_grade=="NonSevere"].patient_id.tolist();vals=gg.set_index("patient_id").rarefied_expanded_clone_cell_fraction.to_dict();errs=gg.set_index("patient_id").rarefied_sd.to_dict()
fig,axs=plt.subplots(1,3,figsize=(13,4.5),constrained_layout=True)
ax=axs[0];panel(ax,"A");ax.axis("off");ax.set_title("Patient-level reconstruction");ax.text(.5,.77,"48 intestinal TCR samples",ha="center",fontsize=14,fontweight="bold");ax.annotate("",xy=(.5,.5),xytext=(.5,.68),arrowprops=dict(arrowstyle="->",lw=2,color=GREY));ax.text(.5,.43,"13 classifiable source patients",ha="center",fontsize=13);ax.text(.5,.22,"12 passed depth >=30\n6 Severe; 6 NonSevere",ha="center",fontsize=12)
dots(axs[1],[('Severe',sev,RED),('NonSevere',non,BLUE)],vals,"Rarefied expanded-clone fraction","Effect +0.00695; one-sided exact P=0.4794",errors=errs);panel(axs[1],"B")
ax=axs[2];panel(ax,"C");ordg=gg.sort_values(["clinical_grade","rarefied_expanded_clone_cell_fraction"]);cols=[RED if x=="Severe" else BLUE for x in ordg.clinical_grade];ax.barh(range(len(ordg)),ordg.rarefied_expanded_clone_cell_fraction,xerr=ordg.rarefied_sd,color=cols,alpha=.88);ax.set_yticks(range(len(ordg)),ordg.patient_id);ax.set_xlabel("Rarefied expanded-clone fraction");ax.set_title("Individual patient estimates +/- rarefaction SD");clean(ax)
fig.suptitle("Intestinal TCR clonality did not validate a severity association",fontsize=17,fontweight="bold");fig.savefig(OUT/"Figure_4_GSE307215_patient_level_null.pdf",bbox_inches="tight");plt.close(fig)
print(f"Wrote four BMT figures to {OUT}")
