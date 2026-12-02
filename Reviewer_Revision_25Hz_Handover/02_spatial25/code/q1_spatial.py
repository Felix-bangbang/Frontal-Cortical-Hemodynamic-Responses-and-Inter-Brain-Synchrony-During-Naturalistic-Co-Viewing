#!/usr/bin/env python3
"""25-Hz spatial sensitivity for ISC. Full cohort and full matched-channel non-partner matrices.
Bootstrap resamples original dyads, stratified by familiarity, recomputing nonpartner means.
Same 20,000 draws across methods, yielding paired attenuation CIs.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import numpy as np,pandas as pd
from scipy.stats import wilcoxon
from statsmodels.stats.multitest import multipletests
from config import FILMS
ROOT=Path(__file__).resolve().parents[1];CACHE=ROOT/'cache';OUT=ROOT/'results';OUT.mkdir(exist_ok=True)
P=pd.read_csv(ROOT/'metadata/participants_sorted.csv');GOOD=np.load(ROOT/'metadata/good_92x24.npy');N=len(P);DI=P.dyad.to_numpy();G=P.group.to_numpy();ALLOWED=DI[:,None]!=DI[None,:]
assert len(P)==92 and len(set(DI))==46 and all((CACHE/f'{p.id}.npz').exists() for p in P.itertuples())
D=pd.unique(DI);di=np.array([list(D).index(k) for k in DI]);groups=np.array([G[np.flatnonzero(DI==d)[0]] for d in D]);rng=np.random.default_rng(20261124)
# counts per original dyad; same draws in all analyses.
W=np.zeros((20000,46),np.float64)
for group in ('friend','stranger'):
    j=np.flatnonzero(groups==group);W[:,j]=rng.multinomial(len(j),np.ones(len(j))/len(j),size=len(W))
w=W[:,di];den=N-2*w
assert den.min()>0

def isc(X):
    total=np.zeros((N,N));counts=np.zeros((N,N),int)
    for ch in range(24):
        z=X[:,ch].astype(float);g=GOOD[:,ch];z[~g]=0
        z[g]=(z[g]-z[g].mean(1,keepdims=True))/z[g].std(1,keepdims=True)
        r=z@z.T/z.shape[1];valid=ALLOWED & g[:,None] & g[None,:]
        total[valid]+=np.arctanh(np.clip(r[valid],-.999999,.999999));counts[valid]+=1
    m=np.divide(total,counts,out=np.full_like(total,np.nan),where=counts>0);assert np.isfinite(m[ALLOWED]).all();return m

def boot(m):
    v=np.nan_to_num(m);return np.sum(w*(w@v.T)/den,axis=1)/N

def ci(x):return np.quantile(x,[.025,.975])

def main():
    rows=[];vari=[];matrices={};draws={}
    vals=np.stack([np.load(CACHE/f'{p.id}.npz')['fraction_removed'] for p in P.itertuples()])
    for fi,f in enumerate(FILMS):
      for mi,marker in enumerate(('hbo','hbr')):
        idx=2*fi+mi
        for vi,ver in enumerate(('gsr','pc1')):
            x=vals[:,idx,vi];lo,hi=ci((w@x)/N);vari.append(dict(film=f,marker=marker,version=ver,mean_fraction_removed=x.mean(),median_fraction_removed=np.median(x),ci_low=lo,ci_high=hi))
        for ver in ('raw','gsr','pc1'):
            X=np.stack([np.load(CACHE/f'{p.id}.npz')[f'{f}_{marker}_{ver}'] for p in P.itertuples()]);m=isc(X);del X
            person=np.nanmean(m,axis=1);b=boot(m);lo,hi=ci(b);k=f'{f}_{marker}_{ver}';matrices[k]=m;draws[k]=b
            row=dict(film=f,marker=marker,version=ver,n_dyads=46,mean_isc=person.mean(),ci_low=lo,ci_high=hi,n_positive=(person>0).sum(),p_wilcoxon=wilcoxon(person).pvalue,sample_rate_hz=25.)
            rows.append(row);print(k,row['mean_isc'],lo,hi,row['p_wilcoxon'],flush=True)
    d=pd.DataFrame(rows)
    for _,g in d.groupby(['marker','version']):d.loc[g.index,'q_fdr_3']=multipletests(g.p_wilcoxon,method='fdr_bh')[1]
    for _,g in d.groupby('version'):d.loc[g.index,'q_fdr_6']=multipletests(g.p_wilcoxon,method='fdr_bh')[1]
    d.loc[:,'q_fdr_18']=multipletests(d.p_wilcoxon,method='fdr_bh')[1]
    d.to_csv(OUT/'Q1_Spatial_25Hz_CI.csv',index=False,float_format='%.10g');pd.DataFrame(vari).to_csv(OUT/'Spatial_Variance_Removed_25Hz.csv',index=False,float_format='%.10g')
    np.savez_compressed(OUT/'Q1_Spatial_25Hz_matrices.npz',**matrices,ids=P.id.to_numpy(dtype=str));np.savez_compressed(OUT/'Q1_Spatial_25Hz_bootstrap.npz',**draws)
if __name__=='__main__':main()
