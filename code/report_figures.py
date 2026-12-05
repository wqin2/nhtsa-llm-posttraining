"""Figures + LaTeX tables for the final report. LLM bars appear once results_v3/llm predictions exist."""
import json, os, sys, glob, numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, accuracy_score
OUT=sys.argv[1]; LLM=sys.argv[2] if len(sys.argv)>2 else None
R=json.load(open("analysis.json")); L=json.load(open("data_v3/labels.json"))
plt.rcParams.update({"font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.edgecolor":"#888","axes.labelcolor":"#333","xtick.color":"#555","ytick.color":"#555"})
C=["#257de0","#f47230","#00b894","#8458ef"]; SETS=["val","natural_test","future_test"]; SN=["Validation\n(balanced)","Natural\nmix","Future\n(2026)"]
def boot(g,p,B=1000):
    g=np.array(g);p=np.array([x if isinstance(x,str) else "__INVALID__" for x in p]);r=np.random.default_rng(0);v=[]
    for _ in range(B):
        i=r.integers(0,len(g),len(g)); v.append(f1_score(g[i],p[i],labels=L,average="macro",zero_division=0))
    return np.percentile(v,[2.5,97.5])
methods={"TF-IDF + LR":{}}
for s in SETS:
    d=pd.read_csv(f"tfidf_pred_{s}.csv").iloc[:1000]; methods["TF-IDF + LR"][s]=(d.gold.tolist(),d.pred.tolist())
if LLM:
    for tag,name in [("zeroshot_1.5b","Qwen 1.5B zero-shot"),("sft_1.5b","Qwen 1.5B LoRA SFT"),("grpo_1.5b","SFT + GRPO")]:
        files={s:f"{LLM}/{tag}_{s}_predictions.jsonl" for s in SETS}
        if all(os.path.exists(f) for f in files.values()):
            methods[name]={}
            for s,f in files.items():
                rows=[json.loads(l) for l in open(f)]; methods[name][s]=([r["gold"] for r in rows],[r["pred"] for r in rows])
summary={}
for m,dd in methods.items():
    summary[m]={}
    for s,(g,p) in dd.items():
        pp=[x if isinstance(x,str) else "__INVALID__" for x in p]
        f=f1_score(g,pp,labels=L,average="macro",zero_division=0); lo,hi=boot(g,p)
        summary[m][s]={"n":len(g),"macro_f1":round(f,3),"ci":[round(lo,3),round(hi,3)],"acc":round(accuracy_score(g,pp),3),
                       "parse_fail":round(float(np.mean([not isinstance(x,str) for x in p])),3)}
json.dump(summary,open(f"{OUT}/summary_1000.json","w"),indent=1)
# (a) grouped bars
fig,ax=plt.subplots(figsize=(3.8,2.7)); n=len(methods); w=0.8/n; x=np.arange(3)
for k,(m,ss) in enumerate(summary.items()):
    v=[ss[s]["macro_f1"] for s in SETS]; e=np.array([[v[i]-ss[s]["ci"][0] for i,s in enumerate(SETS)],[ss[s]["ci"][1]-v[i] for i,s in enumerate(SETS)]])
    b=ax.bar(x+(k-(n-1)/2)*w,v,w*0.92,color=C[k],label=m,yerr=e,error_kw={"elinewidth":0.8,"ecolor":"#444","capsize":1.5})
    for xi,vi in zip(x+(k-(n-1)/2)*w,v): ax.text(xi,0.405,f"{vi:.2f}",ha="center",va="bottom",fontsize=5.5,color="white",rotation=90)
ax.set_xticks(x,SN); ax.set_ylim(0.4,0.95); ax.set_ylabel("Macro-F1"); ax.grid(axis="y",color="#ddd",lw=0.5); ax.set_axisbelow(True)
ax.legend(frameon=False,fontsize=6.3,loc="upper center",bbox_to_anchor=(0.5,-0.2),ncol=2,handlelength=1.2,columnspacing=0.8); ax.set_title("(a) Macro-F1 by evaluation set",fontsize=8)
fig.tight_layout(); fig.savefig(f"{OUT}/fig_eval_sets.pdf"); plt.close(fig)
# (b) learning curve
cv={int(k):v for k,v in R["curve"].items()}; ks=sorted(cv)
fig,ax=plt.subplots(figsize=(3.0,2.6)); ax.plot(ks,[cv[k] for k in ks],"-o",color=C[0],lw=2,ms=5)
for k in ks: ax.annotate(f"{cv[k]:.3f}",(k,cv[k]),textcoords="offset points",xytext=(0,6),ha="center",fontsize=6.5,color="#333")
ax.set_xscale("log"); ax.set_xticks(ks,[f"{k//1000}k" if k<65000 else "65k" for k in ks]); ax.set_ylim(0.70,0.90)
ax.set_xlabel("Training complaints (log scale)"); ax.set_ylabel("Validation macro-F1"); ax.grid(color="#ddd",lw=0.5); ax.set_axisbelow(True)
ax.set_title("(b) TF-IDF learning curve",fontsize=8); fig.tight_layout(); fig.savefig(f"{OUT}/fig_learning_curve.pdf"); plt.close(fig)
# tables
pc=R["tfidf"]; sup=R["support"]
rows=["\\begin{tabular}{lccccc}","\\toprule","System & Val F1 & Natural F1 & $n$ & Future F1 & $n$ \\\\","\\midrule"]
for l in L:
    rows.append(f"{l.title().replace('/',' / ')} & {pc['val']['per_class_f1'][l]:.3f} & {pc['natural_test']['per_class_f1'][l]:.3f} & {sup['natural_test'][l]} & {pc['future_test']['per_class_f1'][l]:.3f} & {sup['future_test'][l]} \\\\")
rows += ["\\midrule",f"Macro-F1 (full set) & {pc['val']['macro_f1']:.3f} & {pc['natural_test']['macro_f1']:.3f} & 5000 & {pc['future_test']['macro_f1']:.3f} & 5000 \\\\","\\bottomrule","\\end{tabular}"]
open(f"{OUT}/tab_perclass.tex","w").write("\n".join(rows))
w=["\\begin{tabular}{ll}","\\toprule","System & Top features \\\\","\\midrule"]
for l in L: w.append(f"{l.title()} & {', '.join(R['top_words'][l][:8])} \\\\")
w+=["\\bottomrule","\\end{tabular}"]
open(f"{OUT}/tab_words.tex","w").write("\n".join(w).replace("_","\\_"))
print(json.dumps(summary,indent=0))
