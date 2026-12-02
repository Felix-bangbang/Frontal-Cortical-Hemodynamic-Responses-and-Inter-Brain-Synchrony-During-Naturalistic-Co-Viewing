import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import sys,itertools,zipfile
import numpy as np,pandas as pd
from scipy import stats
ROOT=Path(__file__).parent; sys.path.insert(0,str(ROOT/'batch05'));import run_batch05 as u
P=ROOT.parent; NR=P/'01_native25'; SR=P/'02_spatial25'; O=ROOT/'updated_results';O.mkdir(exist_ok=True)
N=100000;B=20000;rng=np.random.default_rng(20261125);F=['Audio','Comedy','Horror'];MKS=['hbo','hbr'];T=[0,30,60,120];groups=['friend','stranger']
ppl={v:pd.read_csv(NR/'metadata'/f) for v,f in [('raw92','participants_sorted.csv'),('clean88','participants_motion_88.csv')]}; A={v:x[x.role=='A'].reset_index(drop=True) for v,x in ppl.items()};ids={v:a.dyad.to_numpy(str) for v,a in A.items()};gg={v:a.group.to_numpy() for v,a in A.items()};oo={v:a.latin.to_numpy() for v,a in A.items()};ix44=np.array([list(ids['raw92']).index(d) for d in ids['clean88']]);good=np.load(NR/'metadata/good_92x24.npy'); assert np.array_equal(good,np.load(SR/'metadata/good_92x24.npy'));assert ppl['raw92'].id.equals(pd.read_csv(SR/'metadata/participants_sorted.csv').id)
mask={'raw92':good,'clean88':good[[list(ppl['raw92'].id).index(i) for i in ppl['clean88'].id]]};audit=[];native={};extra={};rest={};motion={};diff=[]
def check(paths,key,v,merged,kind,label,nfeat,imu=False):
 a=mask[v][ppl[v].role=='A'];b=mask[v][ppl[v].role=='B']; n=len(a)
 if imu:a=np.ones((n,5),bool);b=a
 counts=a.astype(int)@b.astype(int).T;tot=np.zeros((nfeat,n,n));c=np.zeros((n,n),int)
 for ch,path in enumerate(paths):
  with np.load(path,allow_pickle=False) as z:
   x=z[key];exp=a[:,ch,None]&b[None,:,ch];assert x.shape==(nfeat,n,n) and np.array_equal(np.isfinite(x),np.broadcast_to(exp,x.shape)),str(path)
   if 'rate' in z:assert z['rate'].item()==25
   if 'dyads' in z:assert np.array_equal(z['dyads'],ids[v])
   tot+=np.nan_to_num(x);c+=exp
 assert np.array_equal(c,counts);mat=tot/c[None];err=float(np.max(np.abs(mat-merged)));assert err<1e-6,(label,err);audit.append(dict(module=kind,label=label,n_dyads=n,n_files=len(paths),min_shared_channels=c.min(),max_shared_channels=c.max(),max_reaggregation_error=err));return mat
for v,m,f in itertools.product(ppl,MKS,F):
 z=np.load(NR/'official_results'/f'{v}_{m}_{f}_matrix_25Hz.npz',allow_pickle=True);assert np.array_equal(z['dyads'],ids[v]);native[v,m,f]=check([NR/'channel'/f'{f}_{m}_{v}_ch{k:02}.npz' for k in range(24)],'wtc',v,z['wtc'],'native',f'{v}_{m}_{f}',4)
 z=np.load(NR/'extra25_results'/f'phase_{f}_{m}_{v}_25Hz.npz');extra[v,m,f]=check([NR/'extra25_channels'/f'phase_{f}_{m}_{v}_ch{k:02}.npz' for k in range(24)],'matrix',v,z['matrix'],'phase',f'{v}_{m}_{f}',19);assert np.max(abs(extra[v,m,f][7:].sum(axis=0)-1))<5e-6
sp=np.load(SR/'results/WTC_official_25Hz/Q2_matrices.npz');snames=['full_50s','full_100s','full_150s','full_block']; a=good[ppl['raw92'].role=='A'];b=good[ppl['raw92'].role=='B'];counts=a.astype(int)@b.astype(int).T
for m,f,v in itertools.product(MKS,F,['raw','gsr','pc1','sub08']):
 total=np.zeros((4,46,46));
 for k in range(24):
  with np.load(SR/'wtc_channels'/f'official_25Hz_{f}_{m}_{v}_ch{k:02}.npz') as z:
   x=z['wtc'];assert np.array_equal(np.isfinite(x),np.broadcast_to(a[:,k,None]&b[None,:,k],x.shape)); assert z['rate'].item()==25 and z['backend'].item()=='official' and np.array_equal(z['dyads'],ids['raw92']);total+=np.nan_to_num(x)
 mat=total/counts[None];errors=[np.max(abs(mat[i]-sp[f'{f}_{m}_{v}_{s}'])) for i,s in enumerate(snames) if f'{f}_{m}_{v}_{s}' in sp];assert max(errors)<1e-6;audit.append(dict(module='spatial',label=f'{v}_{m}_{f}',n_dyads=46,n_files=24,min_shared_channels=counts.min(),max_shared_channels=counts.max(),max_reaggregation_error=max(errors)))
 if v=='raw':
  d=mat[0]-native['raw92',m,f][0];diff.append(dict(marker=m,film=f,mae=abs(d).mean(),max_abs=abs(d).max(),effect_difference=u.delta(d)))
blocks=['Rest1','Film1','Talk1','Film2','Talk2','Film3','Rest2']
for m,f in itertools.product(MKS,blocks):
 z=np.load(NR/'extra25_results'/f'rest_{f}_{m}_raw92_25Hz.npz');rest[m,f]=check([NR/'extra25_channels'/f'rest_{f}_{m}_raw92_ch{k:02}.npz' for k in range(24)],'matrix','raw92',z['matrix'],'rest',f'{m}_{f}',1)[0]
for f in F:
 z=np.load(NR/'extra25_results'/f'motion_{f}_imu_clean88_25Hz.npz');motion[f]=check([NR/'extra25_channels'/f'motion_{f}_imu_clean88_ch{k:02}.npz' for k in range(5)],'matrix','clean88',z['matrix'],'motion',f,4,True)
pd.DataFrame(audit).to_csv(O/'Matrix_Integrity_Audit.csv',index=False);pd.DataFrame(diff).to_csv(O/'Native_vs_Spatial_Raw_25Hz.csv',index=False);print('VERIFIED',len(audit),sum(x['n_files'] for x in audit),flush=True)
# Permutation and bootstrap routines. Same permutation across conditions preserves participant dependence.
perm={n:u.derange(n,np.random.default_rng(20261125+n)) for n in [23,44,46]};w={v:u.weights(g,rng) for v,g in gg.items()};wl={v:u.weights(np.array([f'{g}_{o}' for g,o in zip(gg[v],oo[v])]),rng) for v in ppl};lp={}
for v,order in oo.items():
 lp[v]=np.empty((N,len(order)),np.int16)
 for o in np.unique(order):
  ix=np.flatnonzero(order==o);lp[v][:,ix]=ix[u.derange(len(ix),rng)]
def md(M,order,weights=None):
 elig=(order[:,None]==order[None,:])&~np.eye(len(M),dtype=bool);m=np.where(elig,M,0.);d=np.diag(M)
 if weights is None:return d.mean()-(m.sum(1)/elig.sum(1)).mean()
 den=weights@elig.T;ok=den>0;row=np.divide(weights@m.T,den,out=np.zeros_like(den),where=ok);return weights@d/weights.sum(1)-(weights*row).sum(1)/(weights*ok).sum(1)
def test(M,p,W=None,order=None):
 n=len(M);real=np.diag(M).mean();d=u.delta(M) if order is None else md(M,order);nu=M[np.arange(n),p].mean(1);r=dict(n_dyads=n,real=real,pseudo=real-d,delta=d,p_two=u.p_two(nu,real),p_one_greater=(1+(nu>=real).sum())/(N+1),p_two_centered=(1+(abs(nu-nu.mean())>=abs(real-nu.mean())).sum())/(N+1));
 if W is not None:
  bs=u.delta(M,W) if order is None else md(M,order,W);r['ci_low'],r['ci_high']=np.quantile(bs,[.025,.975])
 return r
def save(name,rows,by=None,joint=None):
 d=pd.DataFrame(rows)
 if by:d['q_fdr']=d.groupby(by).p_two.transform(u.bh)
 if joint:d['q_joint']=d.groupby(joint).p_two.transform(u.bh)
 d.to_csv(O/(name+'.csv'),index=False,float_format='%.10g');return d
# Batch 2: negative controls, matched same-stimulus and session-position comparisons.
LAT={1:['Comedy','Audio','Horror'],2:['Comedy','Horror','Audio'],3:['Horror','Comedy','Audio'],4:['Audio','Comedy','Horror'],5:['Horror','Audio','Comedy'],6:['Audio','Horror','Comedy']};v='raw92';order=oo[v];G=gg[v];W=w[v];WF=W[:,G=='friend'];WS=W[:,G=='stranger'];R=[];base=[];shift=[]
for m in MKS:
 for b in blocks:
  mat=rest[m,b]
  if not b.startswith('Film'):R.append(dict(marker=m,block=b,null='unrestricted',**test(mat,perm[46],W)))
  R.append(dict(marker=m,block=b,null='order_matched',**test(mat,lp[v],wl[v],order)))
 for f in F:
  mat=np.full((46,46),np.nan)
  for k in LAT:
   ii=np.flatnonzero(order==k);mat[np.ix_(ii,ii)]=rest[m,'Film'+str(LAT[k].index(f)+1)][np.ix_(ii,ii)]
  for b in ['Rest1','Rest2']:base.append(dict(marker=m,film=f,baseline=b,**test(mat-rest[m,b],lp[v],wl[v],order)))
 for a,b in [(1,2),(1,3),(2,3)]:
  mat=rest[m,f'Film{b}']-rest[m,f'Film{a}'];x=np.diag(mat);aa=x[G=='friend'];bb=x[G=='stranger'];bs=WF@aa/23-WS@bb/23;shift.append(dict(marker=m,comparison=f'Film{b}-Film{a}',**test(mat,lp[v],wl[v],order),group_delta=aa.mean()-bb.mean(),group_ci_low=np.quantile(bs,.025),group_ci_high=np.quantile(bs,.975),group_p=stats.mannwhitneyu(aa,bb).pvalue,real_ci_low=np.quantile(wl[v]@x/wl[v].sum(1),.025),real_ci_high=np.quantile(wl[v]@x/wl[v].sum(1),.975),real_p_wilcoxon=stats.wilcoxon(x).pvalue))
r=pd.DataFrame(R);r['family']=np.where(r.block.str.startswith('Film'),'film_slots','nonfilm');r['q_fdr']=r.groupby(['marker','null','family']).p_two.transform(u.bh);r.to_csv(O/'Rest_Talk_Slots_25Hz.csv',index=False);save('Film250_vs_Rest_25Hz',base,['marker','baseline'],['baseline']);sh=save('Film250_Session_Shift_25Hz',shift,['marker']);sh['group_q_fdr']=sh.groupby('marker').group_p.transform(u.bh);sh['real_q_fdr']=sh.groupby('marker').real_p_wilcoxon.transform(u.bh);sh.to_csv(O/'Film250_Session_Shift_25Hz.csv',index=False);print('BATCH2 updated',flush=True)
# Batch1: order restricted inference, within groups and direct group comparison.
lrows=[];grp=[];inter=[];shuf=np.argsort(rng.random((N,46)),axis=1)[:,:23];L=np.zeros((N,46));np.put_along_axis(L,shuf,1,axis=1)
for m in MKS:
 for f in F:
  mat=native[v,m,f][0];lrows.append(dict(marker=m,type='Q2',label=f,**test(mat,lp[v],wl[v],order)));est=[];bs=[]
  for g,ww in zip(groups,[WF,WS]):
   ii=np.flatnonzero(G==g);sub=mat[np.ix_(ii,ii)];d=test(sub,perm[23],ww);grp.append(dict(marker=m,film=f,group=g,**d));est.append(d['delta']);bs.append(u.delta(sub,ww))
  d=est[0]-est[1];nu=u.delta(mat,L)-u.delta(mat,1-L);ci=np.quantile(bs[0]-bs[1],[.025,.975]);inter.append(dict(marker=m,film=f,friend_delta=est[0],stranger_delta=est[1],delta=d,ci_low=ci[0],ci_high=ci[1],p_two=(1+(abs(nu-nu.mean())>=abs(d-nu.mean())).sum())/(N+1)))
 for a,b in [('Comedy','Audio'),('Comedy','Horror'),('Horror','Audio')]:lrows.append(dict(marker=m,type='contrast',label=f'{a}-{b}',**test(native[v,m,a][0]-native[v,m,b][0],lp[v],wl[v],order)))
save('Q2_Latin_Matched_25Hz',lrows,['marker','type'],['type']);save('Q2_Within_Familiarity_25Hz',grp,['marker','group'],['group']);save('Q2_Familiarity_Interaction_25Hz',inter,['marker']);print('BATCH1 updated',flush=True)
# Batch3: motion coupling adjustment, refit slopes within cluster bootstrap.
v='clean88';ww=w[v];ones=np.ones((44,44));
def bc(x,y):
 z=x*y;d=np.diag(z).copy();np.fill_diagonal(z,0);return ww@d+np.einsum('bi,ij,bj->b',ww,z,ww,optimize=True)
den=bc(ones,ones);cr=[];un=[];mo=[]
for f,i in itertools.product(F,range(4)):
 X=motion[f][i];mo.append(dict(film=f,trim_s=T[i],**test(X,perm[44],ww)))
 for m in MKS:
  Y=native['raw92',m,f][i][np.ix_(ix44,ix44)];un.append(dict(marker=m,film=f,trim_s=T[i],**test(Y,perm[44],ww)));slope=np.polyfit(X.ravel(),Y.ravel(),1)[0];Z=Y-slope*(X-X.mean());sx=bc(X,ones);sy=bc(Y,ones);bs=(bc(X,Y)-sx*sy/den)/(bc(X,X)-sx*sx/den);bd=u.delta(Y,ww)-bs*u.delta(X,ww);ci=np.quantile(bd,[.025,.975]);cr.append(dict(marker=m,film=f,trim_s=T[i],**test(Z,perm[44]),slope=slope,ci_low=ci[0],ci_high=ci[1]))
cdf=save('Motion_Coupling_Adjusted_25Hz',cr,['marker','trim_s'],['trim_s']);cdf['q_all24']=u.bh(cdf.p_two);cdf.to_csv(O/'Motion_Coupling_Adjusted_25Hz.csv',index=False);save('IMU_RealPseudo_25Hz',mo,['trim_s']);save('Q2_Unadjusted44_25Hz',un,['marker','trim_s'],['trim_s']);print('BATCH3 updated',flush=True)
# Batch5 circular phase, raw92 and clean88, with same-size pseudo dyads.
ph=[];phase_metrics=[];pfam=[]
for v,m,f in itertools.product(ppl,MKS,F):
 D=extra[v,m,f];n=D.shape[1];W=w[v];G=gg[v];z=np.exp(1j*np.arctan2(D[1],D[0]));rd=np.diag(z);r=rd.mean();nu=z[np.arange(n),perm[n]].mean(1);R=abs(r);V=r.real;rb=W@rd/n;ang=np.angle(r);aci=np.degrees(ang+np.quantile(np.angle(rb*np.exp(-1j*ang)),[.025,.975]));rci=np.quantile(abs(rb),[.025,.975]);ray=np.exp(-n*R*R)*(1+(2*n*R*R-(n*R*R)**2)/(4*n)-(24*n*R*R-132*(n*R*R)**2+76*(n*R*R)**3-9*(n*R*R)**4)/(288*n*n));cv=test(z.real,perm[n],W)
 ph.append(dict(version=v,marker=m,film=f,n_dyads=n,angle_deg=np.degrees(ang),angle_ci_low=aci[0],angle_ci_high=aci[1],Rbar=R,R_ci_low=rci[0],R_ci_high=rci[1],rayleigh_p=np.clip(ray,0,1),vtest_p=stats.norm.sf(np.sqrt(2*n)*V),matched_pseudo_R_mean=abs(nu).mean(),R_p_two=u.p_two(abs(nu),R),**{f'cos_{k}':x for k,x in cv.items() if k!='n_dyads'}))
 for name,mat in [('in_phase',D[2]),('anti_phase',D[3]),('a_leads',D[4]),('b_leads',D[5]),('lag_s',D[6]),('phase_consistency',np.hypot(D[0],D[1]))]:
  phase_metrics.append(dict(version=v,marker=m,film=f,measure=name,**test(mat,perm[n],W)));a=np.diag(mat)[G=='friend'];b=np.diag(mat)[G=='stranger'];bs=W[:,G=='friend']@a/len(a)-W[:,G=='stranger']@b/len(b);pfam.append(dict(version=v,marker=m,film=f,measure=name,delta=a.mean()-b.mean(),ci_low=np.quantile(bs,.025),ci_high=np.quantile(bs,.975),p_two=stats.mannwhitneyu(a,b).pvalue))
pdph=pd.DataFrame(ph)
for c in ['rayleigh_p','vtest_p','R_p_two','cos_p_two']:
 pdph[c+'_q3']=pdph.groupby(['version','marker'])[c].transform(u.bh);pdph[c+'_q6']=pdph.groupby('version')[c].transform(u.bh)
pdph.to_csv(O/'Q4_25Hz_Rayleigh_MatchedPseudo_Motion.csv',index=False);save('Q4_25Hz_Phase_Contrasts',phase_metrics,['version','marker']);save('Q4_25Hz_Phase_Familiarity',pfam,['version','marker']);print('PHASE updated',flush=True)
# Reuse original Batch05 statistical code with the returned official matrices.
b5=ROOT/'batch05';(b5/'inputs').mkdir(parents=True,exist_ok=True);(b5/'results').mkdir(exist_ok=True)
import shutil
shutil.copy2(P.parent/'analysis'/'results'/'quality.csv',b5/'inputs'/'quality.csv');shutil.copy2(NR/'metadata'/'good_92x24.npy',b5/'inputs'/'good_92x24.npy')  # quality.csv: analysis/write_quality.py
assert np.array_equal(np.load(b5/'inputs/good_92x24.npy'),good)
d={'dyads46':ids['raw92'],'dyads44':ids['clean88']}
for m,f in itertools.product(MKS,F):
 name='HbO' if m=='hbo' else 'HbR';D=extra['raw92',m,f];d.update({f'{name}_{f}_full':native['raw92',m,f][0],f'{name}_{f}_imu_raw0':native['raw92',m,f][0][np.ix_(ix44,ix44)],f'{name}_{f}_imu_clean0':native['clean88',m,f][0],f'{name}_{f}_imu_clean60':native['clean88',m,f][2],f'{name}_{f}_phase':np.arctan2(D[1],D[0])})
np.savez_compressed(b5/'inputs/matrices.npz',**d)
print('READY batch5 refresh',flush=True)
