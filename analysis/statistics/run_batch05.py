#!/usr/bin/env python3
"""Reviewer revision batch 05: effect uncertainty (jackknife / Welch SE and t intervals), TOST equivalence margins,
Bayes factors, power sensitivity and signal quality. Inputs (results/statistics/batch05_inputs/) are written by refresh.py
and analysis/write_quality.py; no SNIRF needed.
All secondary analyses are post hoc. No independent pseudo-pair inference.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'; os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats, optimize, integrate
R=Path(__file__).resolve().parents[1]/'results'/'statistics'; I=R/'batch05_inputs'; O=R/'batch05'; O.mkdir(parents=True,exist_ok=True)
SEED=20261124; NPERM=100000; NBOOT=20000
FILMS=['Audio','Comedy','Horror']; MARKERS=['HbO','HbR']; MARGINS=[.0025,.005,.01,.02]; TAUS=[.005,.01,.02]
def bh(p):
 p=np.asarray(p); order=np.argsort(p); q=np.empty_like(p,dtype=float); q[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1]);return q

def derange(n,rng):
 a=[];k=0
 while k<NPERM:
  z=np.argsort(rng.random((min(50000,max(5000,3*(NPERM-k))),n)),axis=1);z=z[(z!=np.arange(n)).all(axis=1)][:NPERM-k].astype('int16');a.append(z);k+=len(z)
 return np.concatenate(a)
def weights(group,rng):
 n=len(group); w=np.zeros((NBOOT,n))
 for g in np.unique(group):
  j=np.flatnonzero(group==g); w[:,j]=rng.multinomial(len(j),np.repeat(1/len(j),len(j)),NBOOT)
 return w

def delta(M,w=None):
 n=len(M); off=M.copy(); np.fill_diagonal(off,0)
 if w is None:return np.diag(M).mean()-off.sum()/(n*(n-1))
 w=np.atleast_2d(w);den=w.sum(1)**2-(w*w).sum(1)
 return (w@np.diag(M))/w.sum(1)-np.einsum('bi,ij,bj->b',w,off,w,optimize=True)/den

def q2_se(M,group):
 # Stratified delete-one jackknife: keep total weight in each original familiarity stratum fixed.
 n=len(M); var=0.; comp=[]
 for g in np.unique(group):
  ix=np.flatnonzero(group==g); k=len(ix); W=np.ones((k,n)); W[:,ix]=k/(k-1); W[np.arange(k),ix]=0
  a=delta(M,W); v=(k-1)/k*np.sum((a-a.mean())**2);var+=v;comp.append((v,k-1))
 df=var**2/sum(v*v/k for v,k in comp)
 return np.sqrt(var),df

def q3_stats(x,group):
 a=x[group=='friend'];b=x[group=='stranger']; va=a.var(ddof=1)/len(a);vb=b.var(ddof=1)/len(b); se=np.sqrt(va+vb);df=(va+vb)**2/(va**2/(len(a)-1)+vb**2/(len(b)-1));sp=np.sqrt(((len(a)-1)*a.var(ddof=1)+(len(b)-1)*b.var(ddof=1))/(len(a)+len(b)-2));d=a.mean()-b.mean();return d,se,df,sp,a,b

def mde_t(se,df,alpha,power):
 c=stats.t.ppf(1-alpha/2,df)
 # Integrate conditional normal tails over the chi-square denominator; avoids
 # platform-dependent NaNs in scipy noncentral-t at fractional Welch df.
 nodes,weights=np.polynomial.legendre.leggauss(128); k=c*np.sqrt(stats.chi2.ppf((nodes+1)/2,df)/df)
 def f(x):return np.dot(weights/2,stats.norm.cdf(-k-x)+stats.norm.sf(k-x))-power
 return optimize.brentq(f,0,8)*se

def jzs_bf(a,b,r):
 # Normal equal-variance two-sample JZS t model, centered Cauchy prior on standardized difference.
 t=stats.ttest_ind(a,b,equal_var=True).statistic;df=len(a)+len(b)-2;neff=len(a)*len(b)/(len(a)+len(b))
 # Substitute z~half-normal and g=r^2/z^2, exactly InvGamma(1/2,r^2/2).
 def f(z):
  if z<=0:return 0.
  v=1+neff*r*r/z**2
  return np.sqrt(2/np.pi)*np.exp(-z*z/2-0.5*np.log(v)+(df+1)/2*(np.log1p(t*t/df)-np.log1p(t*t/(df*v))))
 return integrate.quad(f,0,np.inf,epsabs=1e-10)[0]

def approx_bf(est,se,tau):
 return np.exp(-.5*np.log1p((tau/se)**2)+.5*(est/se)**2*(tau*tau/(tau*tau+se*se)))

def student_summary_bf(est,se,df,tau):
 # Sensitivity model: fixed-scale Student t summary likelihood, normal prior on effect.
 # It is not a full Bayesian model of the participant-pair matrix.
 z=est/se; base=stats.t.logpdf(z,df)
 def f(u): return np.exp(stats.norm.logpdf(u)+stats.t.logpdf(z-u*tau/se,df)-base)
 return integrate.quad(f,-10,10,epsabs=1e-10,points=[max(-9.9,min(9.9,est/tau))])[0]

def tost(est,se,df,m):
 return max(stats.t.sf((est+m)/se,df),stats.t.cdf((est-m)/se,df))

def ci(est,se,df,level):
 v=stats.t.ppf((1+level)/2,df)*se; return est-v,est+v

def p_two(null,obs):
 return min(1,2*min((1+(null>=obs).sum())/(len(null)+1),(1+(null<=obs).sum())/(len(null)+1)))

def power_shift(null,alpha,power):
 # Conditional fixed-matrix shift sensitivity; assumes location shift, unchanged null spread.
 e=np.sort(null-null.mean());lo,hi=np.quantile(e,[alpha/2,1-alpha/2]);n=len(e)
 def prob(d):return (np.searchsorted(e,lo-d,side='right')+n-np.searchsorted(e,hi-d,side='left'))/n
 low,high=0.,max(.1,10*e.std())
 for _ in range(50):
  mid=(low+high)/2
  if prob(mid)<power:low=mid
  else:high=mid
 return high,lo,hi

def main():
 src=np.load(I/'matrices.npz'); allids=src['dyads46']; ids44=src['dyads44']; assert len(allids)==46 and len(ids44)==44
 rg=np.random.default_rng(SEED); perms={n:derange(n,rg) for n in [46,44]}; ws={}; gs={}
 for ids in [allids,ids44]:
  n=len(ids);gs[n]=np.array([s.split('_')[0] for s in ids]);assert np.sum(gs[n]=='friend')==n//2;ws[n]=weights(gs[n],rg)
 rows=[];eq=[];bf=[];powrows=[]
 specs=['full','imu_raw0','imu_clean0','imu_clean60']
 for spec in specs:
  n=46 if spec=='full' else 44;g=gs[n];w=ws[n];pi=perms[n];ar=np.arange(n)
  for mk in MARKERS:
   for film in FILMS:
    key=f'{mk}_{film}_{spec}';M=src[key]; assert M.shape==(n,n) and np.isfinite(M).all()
    rate='official PyWavelets 1.8.0 25 Hz'
    null=M[ar,pi].mean(1);real=np.diag(M).mean(); pseudo=M[~np.eye(n,dtype=bool)].mean()
    for Q in ['Q2','Q3']:
     if Q=='Q2':
      est=delta(M);se,df=q2_se(M,g);sd=np.nan;a=b=None
     else:
      est,se,df,sd,a,b=q3_stats(np.diag(M),g)
     l90,h90=ci(est,se,df,.90);l96,h96=ci(est,se,df,1-2*.05/3);l98,h98=ci(est,se,df,1-2*.05/6)
     base=dict(question=Q,marker=mk,condition=film,specification=spec,n_dyads=n,source_rate=rate)
     rows.append(dict(**base,delta=est,se=se,df=df,ci90_t_low=l90,ci90_t_high=h90,ci96_667_t_low=l96,ci96_667_t_high=h96,ci98_333_t_low=l98,ci98_333_t_high=h98,min_margin_90=max(abs(l90),abs(h90)),min_margin_bonf3=max(abs(l96),abs(h96)),min_margin_bonf6=max(abs(l98),abs(h98)),pooled_sd=sd))
     for m in MARGINS:
      p0=tost(est,se,df,m); eq.append(dict(**base,margin=m,p_tost=p0,p_bonf3=min(1,3*p0),p_bonf6=min(1,6*p0),equivalent_nominal=p0<.05,equivalent_bonf3=p0<.05/3,equivalent_bonf6=p0<.05/6))
     for tau in TAUS:
      f=approx_bf(est,se,tau); bf.append(dict(**base,model='Gaussian summary likelihood, normal raw-effect prior',prior_scale=tau,prior_units='transformed WTC',BF10=f,BF01=1/f))
      if Q=='Q2':
       for model,val in [('Student-t summary likelihood, normal raw-effect prior',student_summary_bf(est,se,df,tau)),('Conditional fixed-matrix Gaussian shift, normal raw-effect prior',approx_bf(est,null.std(ddof=1),tau))]:
        bf.append(dict(**base,model=model,prior_scale=tau,prior_units='transformed WTC',BF10=val,BF01=1/val))
     if Q=='Q3':
      for r in [.5,np.sqrt(.5),1.]:
       f=jzs_bf(a,b,r);bf.append(dict(**base,model='JZS independent groups, equal variance',prior_scale=r,prior_units='standardized effect (Cauchy)',BF10=f,BF01=1/f))
     for family,alpha in [('single',.05),('Bonferroni3',.05/3),('Bonferroni6',.05/6)]:
      for power in [.8,.9]:
       md=mde_t(se,df,alpha,power);powrows.append(dict(**base,method='t approximation using design-scale SE; fixed variance',family=family,alpha=alpha,power=power,MDE=md,standardized_MDE=md/sd if Q=='Q3' else np.nan))
       if Q=='Q2':
        md,lo,hi=power_shift(null,alpha,power);powrows.append(dict(**base,method='conditional fixed-matrix rematching location shift',family=family,alpha=alpha,power=power,MDE=md,standardized_MDE=np.nan,null_low=lo,null_high=hi))
 res=pd.DataFrame(rows)
 for name,val in [('Effect_Uncertainty',res),('TOST_Margin_Sensitivity',pd.DataFrame(eq)),('Bayes_Factor_Sensitivity',pd.DataFrame(bf)),('Power_Sensitivity',pd.DataFrame(powrows))]:val.to_csv(O/(name+'.csv'),index=False,float_format='%.10g')
 # quality: whole session masks constant across conditions, inference at dyad level.
 q=pd.read_csv(I/'quality.csv').sort_values('id');mask=q.filter(regex=r'^sci_[0-9]+_').to_numpy()>=.70; assert (mask.sum(1)==q.channels_kept).all(); assert np.array_equal(mask,np.load(I/'good_92x24.npy'))
 q['dyad']=q.id.str[:-2]; dy=q.groupby('dyad',sort=True).agg(group=('group','first'),latin=('latin','first'),mean_retained=('channels_kept','mean'),mean_sci_median=('sci_median','mean')).reset_index();assert list(dy.dyad)==list(allids)
 A=mask[q.role=='A'];B=mask[q.role=='B'];counts=A.astype(int)@B.astype(int).T;dy['matched_channels']=counts.diagonal();dy['imu_usable']=dy.dyad.isin(ids44);dy.to_csv(O/'Quality_Dyad_Level.csv',index=False);q[['id','dyad','group','role','latin','channels_kept','sci_median']].to_csv(O/'Quality_Participant_Level.csv',index=False)
 def describe(x):return dict(n=len(x),mean=np.mean(x),sd=np.std(x,ddof=1),median=np.median(x),q1=np.quantile(x,.25),q3=np.quantile(x,.75),min=np.min(x),max=np.max(x))
 summ=[]
 for group in ['friend','stranger','all']:
  Q=q if group=='all' else q[q.group==group]; D=dy if group=='all' else dy[dy.group==group]
  for m,x in [('participant retained channels',Q.channels_kept),('participant median SCI',Q.sci_median),('real dyad shared channels',D.matched_channels)]:summ.append(dict(group=group,measure=m,**describe(x)))
  summ.append(dict(group=group,measure='participant fully retained 24 channels',n=len(Q),mean=np.mean(Q.channels_kept==24),min=np.nan,max=np.nan))
  summ.append(dict(group=group,measure='real dyad usable IMU',n=len(D),mean=D.imu_usable.mean()))
 summ.append(dict(group='all',measure='pseudo pair shared channels (descriptive)',**describe(counts[~np.eye(46,dtype=bool)])))
 pd.DataFrame(summ).to_csv(O/'Quality_Summary.csv',index=False)
 # quality group comparisons: use one dyad average, permute group labels; no duplicated participant independence.
 w=ws[46]  # 46-dyad familiarity weights for the group-difference CIs
 labels=np.argsort(rg.random((NPERM,46)),axis=1)[:,:23]; test=[]
 for col in ['mean_retained','mean_sci_median','matched_channels']:
  x=dy[col].to_numpy();a=x[gs[46]=='friend'];b=x[gs[46]=='stranger'];d=a.mean()-b.mean();nul=2*x[labels].mean(1)-2*x.mean();p=(1+(np.abs(nul)>=abs(d)-1e-12).sum())/(NPERM+1);boot=w[:,gs[46]=='friend']@a/23-w[:,gs[46]=='stranger']@b/23;lo,hi=np.quantile(boot,[.025,.975]);test.append(dict(measure=col,friend_mean=a.mean(),stranger_mean=b.mean(),difference=d,ci95_low=lo,ci95_high=hi,p=p))
 tests=pd.DataFrame(test);tests['p_fdr3']=bh(tests.p);tests.to_csv(O/'Quality_Group_Comparisons.csv',index=False)
 orders={1:'Comedy / Audio / Horror',2:'Comedy / Horror / Audio',3:'Horror / Comedy / Audio',4:'Audio / Comedy / Horror',5:'Horror / Audio / Comedy',6:'Audio / Horror / Comedy'}
 order=dy.groupby(['latin','group']).size().unstack(fill_value=0).reset_index();order['order']=order.latin.map(orders);order['imu_friend']=order.latin.map(dy[dy.imu_usable & (dy.group=='friend')].groupby('latin').size()).fillna(0).astype(int);order['imu_stranger']=order.latin.map(dy[dy.imu_usable & (dy.group=='stranger')].groupby('latin').size()).fillna(0).astype(int);order.to_csv(O/'Latin_Square_Distribution.csv',index=False)
 print('Main estimates\n',res[res.specification=='full'][['question','marker','condition','delta','se','ci90_t_low','ci90_t_high','min_margin_bonf3']].to_string(index=False));print('quality\n',tests.to_string(index=False))
if __name__=='__main__':main()
