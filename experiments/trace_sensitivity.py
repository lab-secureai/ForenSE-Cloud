"""Template overlap and feature sensitivity using archived workload tables."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
ROOT=Path(__file__).resolve().parent.parent / 'data'
stats=pd.read_csv(ROOT/'table_term_index_stats_q1.csv',keep_default_na=False)
queries=pd.read_csv(ROOT/'table_query_workload_q1.csv',keep_default_na=False).sort_values('qid')
terms={w:i for i,w in enumerate(stats.term)}; df=stats.df.to_numpy(int)
ops=['AND','OR','DIFF','NESTED']
templates=[(r.op,tuple(terms[w] for w in r.terms.split('|'))) for r in queries.itertuples()]
def plan(q):
    op,t=q; a=min(t[:2],key=lambda i:df[i]) if op in ('AND','NESTED') else None
    return op,(a,) if op=='AND' else (a,*t[2:]) if op=='NESTED' else t,a
def weights(n):
    rank=np.empty(n,int);rank[np.random.default_rng(20261015).permutation(n)]=np.arange(1,n+1)
    p=rank.astype(float)**-1.10;return p/p.sum()
def features(qs,counts):
    x=np.zeros((len(df),8));arity=np.zeros(len(df)); companions={}
    for q,c in zip(qs,counts):
        if not c:continue
        op,ids,a=plan(q)
        for i in ids:
            x[i,0]+=c;x[i,1+ops.index(op)]+=c;arity[i]+=c*len(ids)
            companions.setdefault(i,set()).update(j for j in ids if j!=i)
        if a is not None:x[a,5]+=c
    vis=np.flatnonzero(x[:,0]);x[vis,6]=arity[vis]/x[vis,0]
    for i,s in companions.items():x[i,7]=len(s)
    if x[:,7].max():x[:,7]/=x[:,7].max()
    x[:,:6]/=counts.sum();return x,vis
def sample(n,seed,p):
    return np.bincount(np.random.default_rng(seed).choice(len(p),size=n,p=p),minlength=len(p))
def replace_templates(shared,seed):
    rng=np.random.default_rng(seed);result=list(templates);existing=set(templates)
    pools={(op,j):np.array([t[j] for o,t in templates if o==op]) for op in ops for j in range(len(next(t for o,t in templates if o==op)))}
    for i in rng.permutation(len(result))[:round((1-shared)*len(result))]:
        op,t=result[i]
        while True:
            candidate=(op,tuple(int(rng.choice(pools[op,j])) for j in range(len(t))))
            if len(set(candidate[1]))==len(t) and candidate not in existing:break
        existing.add(candidate);result[i]=candidate
    return result
def top1(A,T,vis,cols,restrict):
    scaler=StandardScaler().fit(A[:,cols]);a=scaler.transform(A[:,cols]);t=scaler.transform(T[:,cols]);scores=[]
    groups={d:np.flatnonzero(df==d) for d in np.unique(df[vis])} if restrict else {0:np.arange(len(df))}
    for d,cand in groups.items():
        ids=vis[df[vis]==d] if restrict else vis
        tree=cKDTree(a[cand]);nearest,_=tree.query(t[ids],k=1);true=np.linalg.norm(t[ids]-a[ids],axis=1)
        good=true<=nearest+1e-10
        scores.extend((1/tree.query_ball_point(t[ids[good]],nearest[good]+1e-10,return_length=True)).tolist());scores.extend([0.]*(len(ids)-good.sum()))
    return float(np.mean(scores))
def main():
    p=weights(len(templates));targets=[(seed,*features(templates,sample(10000,seed,p))) for seed in [101,202,303,404,505]];rows=[]
    for shared in [1.,.5,0.]:
        for rep in ([0] if shared==1 else [11,22,33]):
            A,_=features(replace_templates(shared,rep),sample(50000,9001,p))
            for seed,T,vis in targets:
                for label,cols in [('frequency',[0]),('all eight',list(range(8)))]:
                    for restrict in [False,True]:
                        rows.append(dict(shared_slots=shared,replicate=rep,seed=seed,features=label,df_filter=restrict,visible=len(vis),top1=top1(A,T,vis,cols,restrict)))
    out=pd.DataFrame(rows);dest=ROOT.parent/'results';dest.mkdir(exist_ok=True)
    out.to_csv(dest/'template_sensitivity_detail.csv',index=False)
    summary=out.groupby(['shared_slots','features','df_filter']).agg(top1=('top1','mean'),sd=('top1','std'),visible=('visible','mean')).reset_index()
    summary.to_csv(dest/'template_sensitivity_summary.csv',index=False);print(summary.to_string(index=False))
if __name__=='__main__':main()
