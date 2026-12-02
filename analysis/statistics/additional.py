import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import itertools,sys
import numpy as np,pandas as pd
from scipy import stats
R=Path(__file__).resolve().parent;sys.path.insert(0,str(R));import run_batch05 as u
META=R.parent/'metadata';NR=R.parent/'results'/'native25';O=R.parent/'results'/'statistics'/'updated_results'; F=['Audio','Comedy','Horror'];MKS=['hbo','hbr'];T=[0,30,60,120];
A=pd.read_csv(META/'participants_sorted.csv').query('role=="A"').reset_index(drop=True);A44=pd.read_csv(META/'participants_motion_88.csv').query('role=="A"').reset_index(drop=True);ids=A.dyad.to_numpy();idx44=np.array([list(ids).index(i) for i in A44.dyad]);N=1000000; raw={};clean={};mot={};rest={};rng=np.random.default_rng(20261126)
for m,f in itertools.product(MKS,F):
 raw[m,f]=np.load(NR/'official_results'/f'raw92_{m}_{f}_matrix_25Hz.npz')['wtc'];clean[m,f]=np.load(NR/'official_results'/f'clean88_{m}_{f}_matrix_25Hz.npz')['wtc']
for f in F:mot[f]=np.load(NR/'extra25_results'/f'motion_{f}_imu_clean88_25Hz.npz')['matrix']
for m,b in itertools.product(MKS,['Rest1','Rest2','Film1','Film2','Film3']):rest[m,b]=np.load(NR/'extra25_results'/f'rest_{b}_{m}_raw92_25Hz.npz')['matrix'][0]
# Q3 across full and trimmed and motion versions, stratified intact dyad bootstrap.
rows=[];pool={};W={46:u.weights(A.group.to_numpy(),rng),44:u.weights(A44.group.to_numpy(),rng)}
for m,f,i in itertools.product(MKS,F,range(4)):
 Y=raw[m,f][i][np.ix_(idx44,idx44)];X=mot[f][i];Z=Y-np.polyfit(X.ravel(),Y.ravel(),1)[0]*(X-X.mean())
 for v,mat in [('raw92',raw[m,f][i]),('raw44',Y),('own_motion44',clean[m,f][i]),('coupling44',Z)]:
  n=len(mat);g=(A if n==46 else A44).group.to_numpy();x=np.diag(mat);a=x[g=='friend'];b=x[g=='stranger'];w=W[n];bs=w[:,g=='friend']@a/len(a)-w[:,g=='stranger']@b/len(b)
  if v=='coupling44':
   # refit slope on each bootstrapped pair matrix as in Q2; use mean diagonal contrasts.
   def bc(x,y):
    p=x*y;d=np.diag(p).copy();np.fill_diagonal(p,0);return w@d+np.einsum('bi,ij,bj->b',w,p,w,optimize=True)
   one=np.ones_like(X);den=bc(one,one);sx=bc(X,one);sy=bc(Y,one);slope=(bc(X,Y)-sx*sy/den)/(bc(X,X)-sx*sx/den);dy=w[:,g=='friend']@np.diag(Y)[g=='friend']/len(a)-w[:,g=='stranger']@np.diag(Y)[g=='stranger']/len(b);dx=w[:,g=='friend']@np.diag(X)[g=='friend']/len(a)-w[:,g=='stranger']@np.diag(X)[g=='stranger']/len(b);bs=dy-slope*dx
  pool.setdefault((m,v,i),[]).append((x,g,bs))
  s=stats.mannwhitneyu(a,b,alternative='two-sided');ci=np.quantile(bs,[.025,.975]);cb=np.quantile(bs,[.05/6,1-.05/6]);rows.append(dict(marker=m,film=f,version=v,trim_s=T[i],n_dyads=n,friend_mean=a.mean(),stranger_mean=b.mean(),friend_median=np.median(a),stranger_median=np.median(b),delta=a.mean()-b.mean(),rank_biserial=2*s.statistic/(len(a)*len(b))-1,ci_low=ci[0],ci_high=ci[1],ci_low_bonf3=cb[0],ci_high_bonf3=cb[1],p_two=s.pvalue))
d=pd.DataFrame(rows);d['q_fdr']=d.groupby(['marker','version','trim_s']).p_two.transform(u.bh);d['q_joint']=d.groupby(['version','trim_s']).p_two.transform(u.bh)
# descriptive pooled rows ('all films', outside the FDR families): each dyad's mean over the three films; bootstrap
# of the mean of the three film differences over the same resamples. ci_*_bonf3: 98.33% (three-test Bonferroni).
prow=[]
for (m,v,i),parts in pool.items():
 x=np.mean([q[0] for q in parts],axis=0);g=parts[0][1];a=x[g=='friend'];b=x[g=='stranger'];bs=np.mean([q[2] for q in parts],axis=0);s=stats.mannwhitneyu(a,b,alternative='two-sided');ci=np.quantile(bs,[.025,.975]);cb=np.quantile(bs,[.05/6,1-.05/6])
 prow.append(dict(marker=m,film='all films',version=v,trim_s=T[i],n_dyads=len(x),friend_mean=a.mean(),stranger_mean=b.mean(),friend_median=np.median(a),stranger_median=np.median(b),delta=a.mean()-b.mean(),rank_biserial=2*s.statistic/(len(a)*len(b))-1,ci_low=ci[0],ci_high=ci[1],ci_low_bonf3=cb[0],ci_high_bonf3=cb[1],p_two=s.pvalue))
pd.concat([d,pd.DataFrame(prow)],ignore_index=True).to_csv(O/'Q3_Familiarity_All_Motion_Trim_25Hz.csv',index=False)
# Channel-wise Q3, 72 tests per marker for untrimmed full raw and 44-dyad motion residuals.
rows=[]
for v,m,f,ch in itertools.product(['raw92','clean88'],MKS,F,range(24)):
 mat=np.load(NR/'channel'/f'{f}_{m}_{v}_ch{ch:02}.npz')['wtc'][0];g=(A if v=='raw92' else A44).group.to_numpy();x=np.diag(mat);a=x[(g=='friend')&np.isfinite(x)];b=x[(g=='stranger')&np.isfinite(x)];s=stats.mannwhitneyu(a,b,alternative='two-sided');rows.append(dict(marker=m,film=f,version=v,channel=ch+1,n_friend=len(a),n_stranger=len(b),delta=a.mean()-b.mean(),p_two=s.pvalue))
d=pd.DataFrame(rows);d['q_fdr72']=d.groupby(['marker','version']).p_two.transform(u.bh);d.to_csv(O/'Q3_Channel_Level_25Hz.csv',index=False)
# Independent 1,000,000-rematch precision check. Retain 100k primary results; this is not a new selection rule.
# Test all three conditions/contrasts per listed family, not just those near alpha.
lat={1:['Comedy','Audio','Horror'],2:['Comedy','Horror','Audio'],3:['Horror','Comedy','Audio'],4:['Audio','Comedy','Horror'],5:['Horror','Audio','Comedy'],6:['Audio','Horror','Comedy']};order=A.latin.to_numpy(); matrices={}
for m in MKS:
 for f in F:
  matrices['unrestricted46','rawQ2',m,f]=raw[m,f][0];matrices['unrestricted44','clean60',m,f]=clean[m,f][2]
  film=np.full((46,46),np.nan)
  for j in lat:
   idx=np.flatnonzero(order==j);film[np.ix_(idx,idx)]=rest[m,'Film'+str(lat[j].index(f)+1)][np.ix_(idx,idx)]
  for b in ['Rest1','Rest2']:matrices['matched46','film250_minus_'+b,m,f]=film-rest[m,b]
 for a,b in [('Comedy','Audio'),('Comedy','Horror'),('Horror','Audio')]:matrices['unrestricted46','raw_direct',m,a+'-'+b]=raw[m,a][0]-raw[m,b][0]
# generate vectorized derangements in bounded batches, common across families/markers.
def derange(n,k):
 out=[];total=0
 while total<k:
  a=np.argsort(rng.random((max(1000,3*(k-total)),n)),axis=1);a=a[(a!=np.arange(n)).all(1)][:k-total];out.append(a.astype('int16'));total+=len(a)
 return np.concatenate(out)
rows=[]
for key in ['unrestricted46','unrestricted44','matched46']:
 sel={k:v for k,v in matrices.items() if k[0]==key};klist=list(sel);n=len(next(iter(sel.values())));obs=np.array([np.diag(sel[k]).mean() for k in klist]);hi=np.zeros(len(klist),int);lo=hi.copy()
 for j in range(0,N,20000):
  k=min(20000,N-j)
  if key=='matched46':
   p=np.empty((k,n),np.int16)
   for o in np.unique(order):
    ix=np.flatnonzero(order==o);p[:,ix]=ix[derange(len(ix),k)]
  else:p=derange(n,k)
  for i,ky in enumerate(klist):
   nu=sel[ky][np.arange(n),p].mean(1);hi[i]+=(nu>=obs[i]).sum();lo[i]+=(nu<=obs[i]).sum()
 for i,ky in enumerate(klist):
  tail=(min(hi[i],lo[i])+1)/(N+1);p2=min(1,2*tail);se=2*np.sqrt(tail*(1-tail)/(N+1));rows.append(dict(null=key,family=ky[1],marker=ky[2],condition=ky[3],n_perm=N,p_two=p2,p_one_greater=(hi[i]+1)/(N+1),MC_se_p_two=se,tail_count=min(hi[i],lo[i])))
 print('precision check',key,flush=True)
d=pd.DataFrame(rows);d['q_fdr3']=d.groupby(['family','marker']).p_two.transform(u.bh);d['q_fdr6']=d.groupby('family').p_two.transform(u.bh);d['q_fdr3_one_greater']=d.groupby(['family','marker']).p_one_greater.transform(u.bh);d.to_csv(O/'Monte_Carlo_1million_Precision_Check.csv',index=False)
print(d[(d.condition=='Comedy')|(d.condition=='Comedy-Horror')].to_string(index=False))
