#!/usr/bin/env python3
"""Aggregate only COMPLETE 24-channel matrices. Two-sided re-matching, 20k dyad bootstrap,
FDR families: 3 stimuli per marker/spec; 6 marker-by-stimulus tests per spec;
42 tests across the 7 specified sensitivity variants as a conservative additional family.
The 7 variants: raw 50 s, 100 s, 150 s and whole block; GSR 50 s; PC1 50 s; sub08 50 s (signals and wavelet
scales restricted to 0.02-0.08 Hz).
No stats from incomplete channel sets.
"""
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
from pathlib import Path
import argparse,numpy as np,pandas as pd
from statsmodels.stats.multitest import multipletests
ROOT=Path(__file__).resolve().parents[1];P=pd.read_csv(ROOT/'metadata/participants_sorted.csv');A=P[P.role=='A'];B=P[P.role=='B'];N=46;ii=np.arange(N);OFF=~np.eye(N,dtype=bool);GOOD=np.load(ROOT/'metadata/good_92x24.npy');D=A.dyad.to_numpy(dtype=str)
FILMS=('Audio','Comedy','Horror');MARKERS=('hbo','hbr');VERSIONS=('raw','gsr','pc1','sub08');NAMES=('full_50s','full_100s','full_150s','full_block')
assert len(A)==len(B)==N and np.array_equal(D,B.dyad.to_numpy())

def load(backend,rate,f,m,v):
    tot=np.zeros((len(NAMES),N,N));count=np.zeros((len(NAMES),N,N),int)
    for ch in range(24):
        path=ROOT/'wtc_channels'/f'{backend}_{rate}Hz_{f}_{m}_{v}_ch{ch:02d}.npz'
        with np.load(path) as z:
            x=z['wtc'];assert x.shape==tot.shape and tuple(z['names'])==NAMES and np.array_equal(z['dyads'],D) and z['backend'].item()==backend and z['rate'].item()==rate
            valid=GOOD[A.index,ch,None]&GOOD[B.index,ch][None,:]
            assert np.array_equal(np.isfinite(x),np.broadcast_to(valid,x.shape)) and np.all(x[np.isfinite(x)]>=0)
            tot+=np.nan_to_num(x);count+=np.isfinite(x)
    expected=GOOD[A.index].astype(int)@GOOD[B.index].astype(int).T
    assert np.all(count==expected[None]) and count.min()>0
    return tot/count,count

def get_perm(n):
    rng=np.random.default_rng(20261124);pm=np.empty((n,N),dtype=np.int16)
    for r in range(n):
        while True:
            x=rng.permutation(N)
            if np.all(x!=ii):break
        pm[r]=x
    return pm

def get_boot(n):
    rng=np.random.default_rng(20261124);w=np.zeros((n,N))
    for group in ('friend','stranger'):
        j=np.flatnonzero(A.group.to_numpy()==group);w[:,j]=rng.multinomial(len(j),np.ones(len(j))/len(j),size=n)
    return w

def calc(M,pm,w):
    real=M.diagonal().mean();pseudo=M[OFF].mean();null=M[ii[None,:],pm].mean(1)
    p2=min(1.,2*min((1+np.sum(null>=real))/(len(pm)+1),(1+np.sum(null<=real))/(len(pm)+1)))
    bo=w@M.diagonal()/N - np.sum((w@np.where(OFF,M,0))*w,axis=1)/(N*N-np.sum(w*w,axis=1))
    lo,hi=np.quantile(bo,[.025,.975]);return dict(real=real,pseudo=pseudo,delta=real-pseudo,p_two=p2,ci_low=lo,ci_high=hi),bo

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--rate',type=int,choices=(25,),default=25);ap.add_argument('--backend',choices=('official',),default='official');ap.add_argument('--nperm',type=int,default=100000);ap.add_argument('--nboot',type=int,default=20000);args=ap.parse_args();backend,rate=args.backend,args.rate
    required=[ROOT/'wtc_channels'/f'{backend}_{rate}Hz_{f}_{m}_{v}_ch{ch:02d}.npz' for f in FILMS for m in MARKERS for v in VERSIONS for ch in range(24)];missing=[p for p in required if not p.exists()]
    print('Complete channel files',len(required)-len(missing),'/',len(required))
    if missing:raise RuntimeError(f'Incomplete ({len(missing)} missing); no inferential results generated')
    pm=get_perm(args.nperm);w=get_boot(args.nboot);rows=[];matrices={};draws={}
    for f in FILMS:
      for m in MARKERS:
        for v in VERSIONS:
          mats,counts=load(backend,rate,f,m,v)
          for k in (range(len(NAMES)) if v=='raw' else [0]):
            name=NAMES[k];key=f'{f}_{m}_{v}_{name}';M=mats[k];d,bo=calc(M,pm,w);matrices[key]=M;draws[key]=bo
            rows.append(dict(film=f,marker=m,version=v,summary=name,backend=backend,sample_rate_hz=rate,n_dyads=N,n_channels_min=counts[k].min(),n_channels_max=counts[k].max(),**d))
    d=pd.DataFrame(rows);assert len(d)==42
    for _,g in d.groupby(['marker','version','summary']):d.loc[g.index,'q_fdr_3']=multipletests(g.p_two,method='fdr_bh')[1]
    for _,g in d.groupby(['version','summary']):d.loc[g.index,'q_fdr_6']=multipletests(g.p_two,method='fdr_bh')[1]
    d['q_fdr_42']=multipletests(d.p_two,method='fdr_bh')[1]
    out=ROOT/'results'/f'WTC_{backend}_{rate}Hz';out.mkdir(exist_ok=True)
    d.to_csv(out/'Q2_Sensitivity_CI.csv',index=False,float_format='%.10g');np.savez_compressed(out/'Q2_matrices.npz',dyads=D,**matrices);np.savez_compressed(out/'Q2_bootstrap.npz',**draws)
    print('FINISHED',len(d),'full-matrix tests')
if __name__=='__main__':main()
