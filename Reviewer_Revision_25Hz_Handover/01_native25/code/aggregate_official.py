#!/usr/bin/env python3
"""Aggregate only complete original-25Hz PyWavelets per-channel matrices.

A result is never written from missing or incomplete channel coverage.
Interpretation: WTC is observational synchrony, not proven neural interaction.
"""
from pathlib import Path
import os, json, argparse
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
ROOT=Path(__file__).resolve().parents[1]
F=('Audio','Comedy','Horror');MARKERS=('hbo','hbr');VERSIONS=('raw92','clean88')
TRIMS=(0,30,60,120)
OUT=ROOT/'official_results'
OUT.mkdir(exist_ok=True)

def ppl(version):
    df=pd.read_csv(ROOT/'metadata'/('participants_sorted.csv' if version=='raw92' else 'participants_motion_88.csv'))
    a=df[df.role=='A'].reset_index(drop=True)
    b=df[df.role=='B'].reset_index(drop=True)
    assert len(a)==len(b) and np.array_equal(a.dyad,b.dyad)
    return a,b

def aggregate(film,marker,version):
    pa,pb=ppl(version)
    n=len(pa)
    s=np.zeros((4,n,n),dtype=np.float64)
    count=np.zeros((4,n,n),dtype=np.uint16)
    for ch in range(24):
        path=ROOT/'channel'/f'{film}_{marker}_{version}_ch{ch:02d}.npz'
        if not path.is_file():raise FileNotFoundError(f'Incomplete channel coverage: {path}')
        with np.load(path,allow_pickle=False) as z: v=z['wtc']
        if v.shape!=(4,n,n):raise RuntimeError(f'Invalid matrix shape {path}: {v.shape}')
        ok=np.isfinite(v)
        count+=ok.astype('uint16')
        s[ok]+=v[ok]
    if count.min()==0:raise RuntimeError(f'No valid homologous channels for {film} {marker} {version}')
    return s/count, count

def derangements(n,nperm,seed):
    rng=np.random.default_rng(seed); pp=np.empty((nperm,n),dtype=np.uint8);ix=np.arange(n)
    for i in range(nperm):
        while True:
            q=rng.permutation(n)
            if not np.any(q==ix):break
        pp[i]=q
    return pp

def measured(M, perms):
    n=M.shape[0];ix=np.arange(n)
    real=float(np.trace(M)/n)
    off=~np.eye(n,dtype=bool)
    pseudo=float(M[off].mean());delta=real-pseudo
    null=M[ix[None,:],perms].mean(axis=1)
    up=(1+np.sum(null>=real))/(len(null)+1)
    lo=(1+np.sum(null<=real))/(len(null)+1)
    p2=min(1.,2*min(up,lo))
    center=null.mean()
    pc=(1+np.sum(np.abs(null-center)>=abs(real-center)))/(len(null)+1)
    return {'real':real,'pseudo':pseudo,'delta':delta,'p_one_greater':up,'p_two':p2,
            'p_two_centered':pc,'null_mean':float(center),'null_sd':float(null.std(ddof=1))}

def bootstrap_many(matrices,subj,nboot,seed):
    rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(subj.group.to_numpy()==s) for s in ('friend','stranger')]
    if sum(map(len,groups))!=len(subj):raise RuntimeError('Invalid familiarity groups')
    n=len(subj);keys=list(matrices)
    out=np.empty((nboot,len(keys)),dtype=np.float32)
    for base in range(0,nboot,120):
        m=min(120,nboot-base)
        idx=np.concatenate([rng.choice(q,(m,len(q)),replace=True) for q in groups],axis=1)
        mask=(idx[:,:,None]!=idx[:,None,:]);den=mask.sum((1,2))
        for j,key in enumerate(keys):
            mat=matrices[key]
            real=mat[idx,idx].mean(axis=1)
            ps=mat[idx[:,:,None],idx[:,None,:]]
            pseudo=np.einsum('bij,bij->b',ps,mask)/den
            out[base:base+m,j]=real-pseudo
    intervals={k:np.percentile(out[:,j],[2.5,97.5]) for j,k in enumerate(keys)}
    return intervals,out,keys

def main():
    pa=argparse.ArgumentParser()
    pa.add_argument('--nperm',type=int,default=100000)
    pa.add_argument('--nboot',type=int,default=20000)
    args=pa.parse_args()
    import pywt
    from importlib.metadata import version
    ver=version('PyWavelets')
    assert pywt.__file__ and 'pywt' in str(pywt.__file__).lower()
    if ver!='1.8.0':raise RuntimeError(f'Expected PyWavelets 1.8.0 (original analysis); found {ver}')
    data={}
    for version in VERSIONS:
        a,b=ppl(version);n=len(a)
        for film in F:
            for marker in MARKERS:
                vals,counts=aggregate(film,marker,version)
                for it,trim in enumerate(TRIMS):
                    data[(version,marker,film,trim)]=vals[it]
                np.savez_compressed(OUT/f'{version}_{marker}_{film}_matrix_25Hz.npz',
                                    wtc=vals,trims=np.array(TRIMS),dyads=a.dyad.to_numpy(),channels=counts)
    rows=[];contrasts=[]
    for version in VERSIONS:
        a,b=ppl(version);n=len(a);pms=derangements(n,args.nperm,20261124+n)
        sub={k:v for k,v in data.items() if k[0]==version}
        cis,boot,keys=bootstrap_many(sub,a,args.nboot,20261129+n)
        for key,mat in sub.items():
            _,marker,film,trim=key
            row={'version':version,'marker':marker,'film':film,'trim_s':trim,
                 'n_dyads':n,**measured(mat,pms),
                 'ci_low':float(cis[key][0]),'ci_high':float(cis[key][1])}
            rows.append(row)
        for marker in MARKERS:
            for trim in TRIMS:
                for film1,film2 in [('Comedy','Audio'),('Comedy','Horror'),('Horror','Audio')]:
                    key1=(version,marker,film1,trim);key2=(version,marker,film2,trim)
                    diffmat=data[key1]-data[key2]
                    row={'version':version,'marker':marker,'trim_s':trim,
                         'comparison':f'{film1}-{film2}',**measured(diffmat,pms)}
                    contrastboot=boot[:,keys.index(key1)]-boot[:,keys.index(key2)]
                    row['ci_low'],row['ci_high']=map(float,np.percentile(contrastboot,[2.5,97.5]))
                    contrasts.append(row)
    df=pd.DataFrame(rows);dc=pd.DataFrame(contrasts)
    for _,g in df.groupby(['version','marker','trim_s']):
        df.loc[g.index,'p_FDR_3films']=multipletests(g.p_two,method='fdr_bh')[1]
    for _,g in df.groupby(['version','trim_s']):
        df.loc[g.index,'p_FDR_6markers_films']=multipletests(g.p_two,method='fdr_bh')[1]
    for _,g in df.groupby(['version','marker']):
        df.loc[g.index,'p_FDR_12thresholds']=multipletests(g.p_two,method='fdr_bh')[1]
    for _,g in df.groupby(['version']):
        df.loc[g.index,'p_FDR_24all']=multipletests(g.p_two,method='fdr_bh')[1]
    for _,g in dc.groupby(['version','marker','trim_s']):
        dc.loc[g.index,'p_FDR_3contrasts']=multipletests(g.p_two,method='fdr_bh')[1]
    for _,g in dc.groupby(['version','trim_s']):
        dc.loc[g.index,'p_FDR_6joint']=multipletests(g.p_two,method='fdr_bh')[1]
    # descriptive pooled rows ('all films', outside every FDR family): mean of the three film estimates, and the
    # same mean over the bootstrap draws of each version
    pooled=[]
    for version in VERSIONS:
        a,b=ppl(version);n=len(a);sub={k:v for k,v in data.items() if k[0]==version}
        cis,boot,keys=bootstrap_many(sub,a,args.nboot,20261129+n)
        for marker in MARKERS:
            for trim in TRIMS:
                g=df[(df.version==version)&(df.marker==marker)&(df.trim_s==trim)]
                pb=np.mean([boot[:,keys.index((version,marker,f,trim))] for f in F],axis=0)
                pooled.append({'version':version,'marker':marker,'film':'all films','trim_s':trim,'n_dyads':n,
                               'real':g.real.mean(),'pseudo':g.pseudo.mean(),'delta':g.delta.mean(),
                               'ci_low':float(np.percentile(pb,2.5)),'ci_high':float(np.percentile(pb,97.5))})
    pd.concat([df,pd.DataFrame(pooled)],ignore_index=True).to_csv(OUT/'Q2_Official_PyWavelets25Hz.csv',index=False)
    dc.to_csv(OUT/'Direct_Stimulus_Contrasts25Hz.csv',index=False)
    (OUT/'PROVENANCE.json').write_text(json.dumps({'library':'PyWavelets','version':ver,'sample_rate_hz':25,
            'n_scales':64,'band_hz':[0.02,0.1],'windows_seconds':50,'trims_s':TRIMS,
            'nperm':args.nperm,'nboot':args.nboot,'completion':'complete, all channels passed'},indent=2))
    print('OFFICIAL COMPLETED',df.shape,dc.shape)
    print(df[(df.version=='clean88')&(df.trim_s==60)][['marker','film','delta','ci_low','ci_high','p_two','p_FDR_3films']].to_string(index=False))

if __name__=='__main__':main()
