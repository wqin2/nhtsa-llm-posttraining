import json, re, numpy as np, pandas as pd, time
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, accuracy_score, confusion_matrix
t0=time.time(); R={}
def load(d,s): return pd.read_json(f"{d}/{s}.jsonl",lines=True,dtype={"id":str,"ldate":str,"year":str})
L=json.load(open("data_v3/labels.json"))
tr,va,na,fu=(load("data_v3",s) for s in ["train","val","natural_test","future_test"])
def boot(g,p,B=1000):
    g=np.array(g);p=np.array(p);r=np.random.default_rng(0);v=[]
    for _ in range(B):
        i=r.integers(0,len(g),len(g)); v.append(f1_score(g[i],p[i],labels=L,average="macro",zero_division=0))
    return [round(float(x),3) for x in np.percentile(v,[2.5,97.5])]
vec=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=200_000,sublinear_tf=True)
X=vec.fit_transform(tr.text)
clf=LogisticRegression(C=3.0,max_iter=2000,class_weight="balanced").fit(X,tr.label)
R["tfidf"]={}; P={}
for n,df in [("val",va),("natural_test",na),("future_test",fu)]:
    p=clf.predict(vec.transform(df.text)); P[n]=p
    R["tfidf"][n]={"n":len(df),"acc":round(accuracy_score(df.label,p),3),"macro_f1":round(f1_score(df.label,p,labels=L,average="macro"),3),
                   "ci":boot(df.label,p),"per_class_f1":dict(zip(L,np.round(f1_score(df.label,p,labels=L,average=None),3).tolist()))}
    s=df.iloc[:1000]; ps=p[:1000]
    R["tfidf"][n]["first1000"]={"acc":round(accuracy_score(s.label,ps),3),"macro_f1":round(f1_score(s.label,ps,labels=L,average="macro"),3),"ci":boot(s.label,ps)}
    pd.DataFrame({"id":df.id,"gold":df.label,"pred":p}).to_csv(f"tfidf_pred_{n}.csv",index=False)
R["support"]={n:df.label.value_counts().reindex(L).fillna(0).astype(int).to_dict() for n,df in [("natural_test",na),("future_test",fu)]}
cm=confusion_matrix(va.label,P["val"],labels=L); np.save("cm_val.npy",cm)
R["pairs"]=sorted(((int(cm[i,j]+cm[j,i]),L[i],L[j]) for i in range(12) for j in range(i+1,12)),reverse=True)[:6]
names=vec.get_feature_names_out(); R["top_words"]={lab:list(names[np.argsort(clf.coef_[k])[-10:][::-1]]) for k,lab in enumerate(clf.classes_)}
print("main done",round(time.time()-t0),flush=True)
rng=np.random.default_rng(0); R["curve"]={}
Xv=vec.transform(va.text)
for n in [1000,4000,16000,len(tr)]:
    idx=rng.choice(len(tr),n,replace=False) if n<len(tr) else np.arange(len(tr))
    m=clf if n==len(tr) else LogisticRegression(C=3.0,max_iter=2000,class_weight="balanced").fit(X[idx],tr.label.iloc[idx])
    R["curve"][n]=round(f1_score(va.label,m.predict(Xv),average="macro"),3)
print("curve",R["curve"],round(time.time()-t0),flush=True)
mtr,mva=load("data_ms","train"),load("data_ms","val")
CAMP=re.compile(r"(CAMPAIGN NUMBER:?\s*\w+\s*)\(([^)]*)\)",re.I)
has=mtr.text.str.contains(CAMP)
nm=mtr.text[has].str.extract(CAMP)[1].str.upper().str.split(":").str[0].str.strip().replace({"ENGINE AND ENGINE COOLING":"ENGINE","VISIBILITY":"VISIBILITY/WIPER","SERVICE BRAKES, HYDRAULIC":"SERVICE BRAKES","FUEL SYSTEM, GASOLINE":"FUEL/PROPULSION SYSTEM"})
R["leak"]={"share_train":round(has.mean(),4),"match_label":round((nm.values==mtr.label[has].values).mean(),3)}
hv=mva.text.str.contains(CAMP)
for k,f in [("with_leak",lambda t:t),("leak_removed",lambda t:CAMP.sub(r"\1",t))]:
    v=TfidfVectorizer(ngram_range=(1,2),min_df=2,max_features=200_000,sublinear_tf=True); Xm=v.fit_transform(mtr.text.map(f))
    c=LogisticRegression(C=3.0,max_iter=2000,class_weight="balanced").fit(Xm,mtr.label); p=c.predict(v.transform(mva.text.map(f)))
    R["leak"][k]={"macro_f1":round(f1_score(mva.label,p,average="macro"),3),"acc_template":round(accuracy_score(mva.label[hv],p[hv]),3),"n_template":int(hv.sum()),"acc_other":round(accuracy_score(mva.label[~hv],p[~hv]),3)}
json.dump(R,open("analysis.json","w"),indent=1,default=str); print("all done",round(time.time()-t0))
