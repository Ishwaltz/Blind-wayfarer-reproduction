"""Regenerate aggregate CSV tables and measured Matplotlib figures from saved data."""
import os
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,math,itertools
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle,Polygon
from runner import OUT,CONFIG,atomic_json
BINS=['0–30','30–60','60–90','90–180'];CATS=['corner','non_corner'];ALGS=['forest_pledge','levy_walk']
COLORS={'corner':'#cc642d','non_corner':'#2465a6'}
LABELS={'corner':'Corner','non_corner':'Non-corner','forest_pledge':'Forest-Pledge','levy_walk':'Lévy walk'}
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':180})
TABLE=OUT/'tables';FIG=OUT/'figures'

def save(fig,name,note):
 fig.text(.02,.012,note,fontsize=8,va='bottom',color='#444')
 fig.tight_layout(rect=(0,.075,1,.95))
 for ext in ['png','pdf']:fig.savefig(FIG/f'{name}.{ext}')
 plt.close(fig)

def aggregates(r,u,e):
 rng=np.random.default_rng(CONFIG['offline_seed']);weights=rng.multinomial(500,np.ones(500)/500,size=1000)
 rows=[]
 for protocol in CONFIG['protocols']:
  for radius in [8,16,24]:
   for alg in ALGS:
    for cat in CATS+['ambiguous']:
     for bin_ in BINS:
      q=u[(u.protocol==protocol)&(u.radius_px==radius)&(u.algorithm==alg)&(u.category==cat)&(u.angle_bin==bin_)]
      missed=q.status.eq('missed').sum();used=q.status.eq('used').sum();resolved=missed+used
      gr=q.assign(miss=q.status.eq('missed').astype(int),resolved=q.status.isin(['missed','used']).astype(int)).groupby('layout')[['miss','resolved']].sum().reindex(range(500),fill_value=0)
      numerator=weights@gr['miss'].to_numpy();denominator=weights@gr['resolved'].to_numpy()
      vals=np.divide(numerator,denominator,out=np.full(1000,np.nan),where=denominator>0)
      ci=np.nanquantile(vals,[.025,.975]) if np.any(denominator>0) else [np.nan,np.nan]
      rows.append(dict(protocol=protocol,radius_px=radius,algorithm=alg,category=cat,angle_bin=bin_,eligible=len(q),missed=int(missed),used=int(used),resolved=int(resolved),
       censored=int(q.status.eq('censored').sum()),ambiguous_geometry=int(q.status.eq('ambiguous_geometry').sum()),miss_fraction=missed/resolved if resolved else np.nan,ci_low=ci[0],ci_high=ci[1],
       simulations=1000,layouts=500,later_used=int(q.initially_missed_used_later.sum()),never_used=int(q.never_used.sum())))
 summary=pd.DataFrame(rows);summary.to_csv(TABLE/'gap_summary.csv',index=False)
 ep=e.groupby(['protocol','radius_px','algorithm','category','angle_bin','status']).size().rename('episodes').reset_index();ep.to_csv(TABLE/'episode_summary.csv',index=False)
 base=[]
 for (protocol,alg),q in r.groupby(['protocol','algorithm']):
  s=q[q.success]
  base.append(dict(protocol=protocol,algorithm=alg,n=len(q),successes=len(s),failures=len(q)-len(s),destination=int(q.termination.eq('destination_line').sum()),boundary=int(q.termination.eq('boundary_exit').sum()),
   iteration_limit=int(q.termination.eq('iteration_limit').sum()),path_cap=int(q.termination.eq('path_cap').sum()),success_fraction=len(s)/len(q),mean_success_path_m=s.paper_convention_path_m.mean(),sd_success_path_m=s.paper_convention_path_m.std(),
   mean_raw_success_m=s.raw_travel_m.mean(),mean_boundary_adjustment_m=s.boundary_adjustment_px.mean()*.05,invalid_footprint_runs=int(q.invalid_footprint_rows.gt(0).sum())))
 baseline=pd.DataFrame(base);baseline.to_csv(TABLE/'baseline_summary.csv',index=False)
 return summary,baseline

def early_models(r,e):
 features=[]
 for radius in [8,16,24]:
  ev=e[(e.protocol=='frozen_geometry')&(e.radius_px==radius)&e.category.isin(CATS)&(e.start_iteration<1000)]
  first=ev.sort_values('start_row').drop_duplicates(['run_id','gap_id'])
  resolved=ev[(ev.end_iteration<1000)&ev.status.isin(['used','missed'])].sort_values('start_row').drop_duplicates(['run_id','gap_id'])
  f=r[r.protocol=='frozen_geometry'].copy()
  for cat in CATS:
   eligible=first[first.category==cat].groupby('run_id').size()
   missed=resolved[(resolved.category==cat)&resolved.status.eq('missed')].groupby('run_id').size()
   f[cat+'_eligible']=f.run_id.map(eligible).fillna(0);f[cat+'_missed']=f.run_id.map(missed).fillna(0)
  f['radius_px']=radius;features.append(f)
 feat=pd.concat(features);feat.to_csv(TABLE/'early_features.csv',index=False)
 rng=np.random.default_rng(781232);rows=[]
 for radius in [8,16,24]:
  f=feat[(feat.radius_px==radius)&feat.success&feat.early_complete].copy();f['levy']=f.algorithm.eq('levy_walk').astype(float);f['early_y_m']=f.early_y*.05
  cols=['corner_missed','non_corner_missed','corner_eligible','non_corner_eligible','levy','early_travel_m','early_y_m']
  # Within-layout transformation removes fixed physical geometry and obstacle burden.
  x=f[cols].to_numpy(float);y=f.subsequent_excess_m.to_numpy(float)
  codes=f.layout.to_numpy();groups=np.unique(codes);xx=[];xy=[]
  residual_x=np.zeros_like(x);residual_y=np.zeros_like(y)
  for g in groups:
   ii=np.where(codes==g)[0];a=x[ii]-x[ii].mean(0);b=y[ii]-y[ii].mean()
   residual_x[ii]=a;residual_y[ii]=b;xx.append(a.T@a);xy.append(a.T@b)
  xx=np.asarray(xx);xy=np.asarray(xy);coef=np.linalg.lstsq(xx.sum(0),xy.sum(0),rcond=None)[0]
  boot=[]
  for _ in range(1000):
   w=rng.multinomial(len(groups),np.full(len(groups),1/len(groups)))
   boot.append(np.linalg.lstsq(np.einsum('g,gij->ij',w,xx),np.einsum('g,gi->i',w,xy),rcond=None)[0])
  boot=np.asarray(boot);ci=np.quantile(boot,[.025,.975],axis=0)
  for j,col in enumerate(cols):
   rows.append(dict(radius_px=radius,term=col,estimate=coef[j],ci_low=ci[0,j],ci_high=ci[1,j],n=len(f),layouts=len(groups),informative_layouts=sum((codes==g).sum()>1 for g in groups),
    exclusions_early_success=int(((feat.radius_px==radius)&feat.success&~feat.early_complete).sum()),exclusions_failure=int(((feat.radius_px==radius)&~feat.success).sum()),
    early_corner_missed=int(f.corner_missed.sum()),early_non_corner_missed=int(f.non_corner_missed.sum()),design_rank=int(np.linalg.matrix_rank(xx.sum(0)))))
  if radius==16:
   for j,cat in enumerate(CATS):
    others=np.delete(residual_x,j,axis=1);xr=residual_x[:,j]-others@np.linalg.lstsq(others,residual_x[:,j],rcond=None)[0]
    yr=residual_y-others@np.linalg.lstsq(others,residual_y,rcond=None)[0]
    f[cat+'_adjusted_miss']=xr;f[cat+'_adjusted_excess']=yr
   f.to_csv(TABLE/'early_adjusted.csv',index=False)
 models=pd.DataFrame(rows);models.to_csv(TABLE/'early_models.csv',index=False)
 return feat,models

def main_figures(s,r,u,models):
 q=s[(s.protocol=='frozen_geometry')&(s.radius_px==16)&s.category.isin(CATS)]
 fig,axs=plt.subplots(1,2,figsize=(12,5.3),sharey=True)
 for ax,alg in zip(axs,ALGS):
  for k,cat in enumerate(CATS):
   z=q[(q.algorithm==alg)&(q.category==cat)].set_index('angle_bin').reindex(BINS);x=np.arange(4)+(k-.5)*.36
   bars=ax.bar(x,z.missed,width=.34,color=COLORS[cat],label=LABELS[cat])
   for b,miss,eligible in zip(bars,z.missed,z.eligible):ax.text(b.get_x()+b.get_width()/2,b.get_height()+2,f'{miss}\nE={eligible}',ha='center',fontsize=8)
  ax.set_xticks(range(4),[b+'°' for b in BINS]);ax.set_xlabel('Entrance bearing relative to goal heading');ax.set_title(f'{LABELS[alg]} · 1,000 runs');ax.legend(frameon=False);ax.margins(y=.24)
 axs[0].set_ylabel('Unique nearby gaps first resolved as missed')
 fig.suptitle('Nearby missed passages: corner versus non-corner',fontsize=15)
 save(fig,'01_missed_counts','Data: saved fixed-geometry simulations; 500 layouts × 2 trials × 2 methods = 2,000 runs; 8,100-iteration horizon.\nRadius 16 px = 0.8 m. One gap per run, first resolved encounter. E = all eligible unique gaps; ambiguous/censored excluded from missed counts.')
 fig,axs=plt.subplots(1,2,figsize=(12,5.5),sharey=True)
 for ax,alg in zip(axs,ALGS):
  for k,cat in enumerate(CATS):
   z=q[(q.algorithm==alg)&(q.category==cat)].set_index('angle_bin').reindex(BINS);x=np.arange(4)+(k-.5)*.17
   y=z.miss_fraction.to_numpy();lo=z.ci_low.to_numpy();hi=z.ci_high.to_numpy()
   ax.errorbar(x,y,yerr=[np.maximum(0,y-lo),np.maximum(0,hi-y)],fmt='o-',capsize=3,color=COLORS[cat],label=LABELS[cat])
   for xx,yy,n in zip(x,y,z.resolved):ax.annotate(f'n={n}',(xx,yy),xytext=(0,10 if k else -17),textcoords='offset points',ha='center',fontsize=8)
  cz=q[q.algorithm==alg];ax.set_title(f'{LABELS[alg]} · C={cz.censored.sum()}, A={cz.ambiguous_geometry.sum()}');ax.set_xticks(range(4),[b+'°' for b in BINS]);ax.set_ylim(-.08,1.12);ax.legend(frameon=False);ax.set_xlabel('First eligible entrance bearing')
 axs[0].set_ylabel('Missed / resolved unique gaps')
 fig.suptitle('Miss fractions with 95% layout-bootstrap intervals',fontsize=15)
 save(fig,'02_miss_fractions','Data: same 2,000 controlled runs, 16-px radius and 8,100-iteration horizon. n = used + missed; C = censored; A = physical-geometry ambiguity.\nGeometrically ambiguous gap categories are separately tabulated. Bootstrap resamples all 500 layouts, preserving algorithms and stochastic trials.')
 primary=u[(u.protocol=='frozen_geometry')&(u.radius_px==16)&u.category.isin(CATS)&u.status.eq('missed')]
 fig,axs=plt.subplots(1,2,figsize=(12,5),sharey=True)
 for ax,cat in zip(axs,CATS):
  for bin_,color in zip(BINS,['#225ea8','#41b6c4','#e5a72c','#ad494a']):
   v=primary[(primary.category==cat)&(primary.angle_bin==bin_)].euclidean_entrance_px*.05
   ax.hist(v,bins=np.linspace(0,.8,9),histtype='step',lw=2,label=f'{bin_}° (n={len(v)})',color=color)
  ax.set_title(LABELS[cat]);ax.set_xlabel('Euclidean distance to accessible entrance (m)');ax.legend(frameon=False,fontsize=9);ax.set_xlim(0,.8)
 axs[0].set_ylabel('Missed unique opportunities');fig.suptitle('How near were the missed passages?',fontsize=15)
 save(fig,'03_proximity','Data: first eligible state of first resolved missed encounter; 2,000 controlled runs; primary radius 16 px (0.8 m).\nEach observation also has a certified nominal approach ≤32 px (1.6 m); Euclidean proximity alone does not qualify a gap.')
 adjusted=pd.read_csv(TABLE/'early_adjusted.csv');fig,axs=plt.subplots(1,3,figsize=(15,5))
 for ax,cat in zip(axs[:2],CATS):
  xx=adjusted[cat+'_adjusted_miss'];yy=adjusted[cat+'_adjusted_excess']
  ax.scatter(xx,yy,s=13,alpha=.35,color=COLORS[cat],edgecolors='none')
  coef=models[(models.radius_px==16)&models.term.eq(cat+'_missed')].iloc[0]
  grid=np.array([xx.min(),xx.max()]);ax.plot(grid,grid*coef.estimate,c=COLORS[cat],lw=2)
  ax.set_title(f'{LABELS[cat]}: {coef.estimate:.1f} m / early miss\n95% CI [{coef.ci_low:.1f}, {coef.ci_high:.1f}]');ax.set_xlabel('Early miss count, adjusted for covariates');ax.set_ylabel('Subsequent excess travel, adjusted (m)')
 for k,cat in enumerate(CATS):
  z=models[models.term.eq(cat+'_missed')].sort_values('radius_px');y=np.arange(3)+(k-.5)*.14
  axs[2].errorbar(z.estimate,y,xerr=[np.maximum(0,z.estimate-z.ci_low),np.maximum(0,z.ci_high-z.estimate)],fmt='o',capsize=3,color=COLORS[cat],label=LABELS[cat])
 axs[2].axvline(0,color='gray',ls='--');axs[2].set_yticks(range(3),['0.4 m','0.8 m','1.2 m']);axs[2].set_xlabel('Adjusted association (m / early miss)');axs[2].set_ylabel('Proximity radius');axs[2].legend(frameon=False)
 coef=models[(models.radius_px==16)&models.term.eq('corner_missed')].iloc[0]
 fig.suptitle('Early opportunities and subsequent path inefficiency',fontsize=15)
 save(fig,'04_early_inefficiency',f'Data: {coef.n} successful runs still active at iteration 1,000, from {coef.layouts} layouts; excluded {coef.exclusions_early_success} early successes and {coef.exclusions_failure} failures.\nControls: layout fixed effects, method, eligible counts by category, early travel, remaining goal-line distance. Excess uses straight-line lower bound; 1,000 layout bootstraps. Association only.')
 # Baseline means and outcome bars, explicitly independent replication.
 fig,axs=plt.subplots(1,2,figsize=(12,5.4));positions=[];data=[];names=[]
 for p,tag in [('coupled_public_init','Coupled'),('frozen_geometry','Frozen')]:
  for alg in ALGS:
   v=r[(r.protocol==p)&(r.algorithm==alg)];data.append(v.loc[v.success,'paper_convention_path_m']);names.append(f'{tag}\n{LABELS[alg]}')
   positions.append((len(v[v.success]),len(v[~v.success])))
 axs[0].boxplot(data,tick_labels=names,showfliers=False);axs[0].axhline(37.5,color='gray',ls='--',label='Start-to-line lower bound 37.5 m');axs[0].set_ylabel('Successful path, with exit adjustment (m)');axs[0].legend(fontsize=8)
 success=np.array([x[0] for x in positions]);fail=np.array([x[1] for x in positions]);x=np.arange(4)
 axs[1].bar(x,success,color='#4e8771',label='Escape');axs[1].bar(x,fail,bottom=success,color='#bc6864',label='Iteration limit')
 for i,(ss,ff) in enumerate(positions):axs[1].text(i,500,f'{ss} success\n{ff} failure',ha='center',color='white',fontsize=9)
 axs[1].set_xticks(x,names);axs[1].set_ylabel('Runs (1,000 per bar)');axs[1].legend(frameon=False)
 fig.suptitle('Independent replication of the two available methods',fontsize=15)
 save(fig,'06_baseline','Data: 4,000 primary runs, 500 layouts × 2 trials per protocol/method; fixed 8,100 controller iterations, NOT a 90-second reproduction.\nPaths exclude failures and include remaining goal-line distance on side/bottom exits. Paper means: Forest-Pledge 81.3 ± 29.3 m; Lévy walk 247.5 ± 223.7 m.')
 # Radius sensitivity.
 fig,axs=plt.subplots(1,2,figsize=(11,4.8))
 for ax,alg in zip(axs,ALGS):
  for cat in CATS:
   z=s[(s.protocol=='frozen_geometry')&(s.algorithm==alg)&s.category.eq(cat)].groupby('radius_px')[['missed','eligible']].sum()
   ax.plot(z.index*.05,z.missed,'o-',color=COLORS[cat],label=LABELS[cat])
   for rr,v in z.iterrows():ax.annotate(f'E={v.eligible}',(rr*.05,v.missed),xytext=(3,7),textcoords='offset points',fontsize=8)
  ax.set_title(LABELS[alg]);ax.set_xlabel('Offline approach radius (m)');ax.set_ylabel('Missed unique gaps');ax.legend(frameon=False)
 fig.suptitle('Sensitivity to one, two, and three rover widths',fontsize=15)
 save(fig,'08_radius_sensitivity','Data: 2,000 controlled runs; same portal catalog, actions and 8,100-iteration horizon. E = eligible unique gaps including unresolved cases.\nCounts are conservative verified opportunities; noncertified narrow or indirect approaches remain outside the catalog of eligible encounters.')


def trajectories(r,u):
 primary=u[(u.protocol=='frozen_geometry')&(u.radius_px==16)&u.category.isin(CATS)]
 counts=primary.groupby('run_id').size();sel=[]
 for alg in ALGS:
  rr=r[(r.protocol=='frozen_geometry')&r.success&r.algorithm.eq(alg)].copy();rr['opps']=rr.run_id.map(counts).fillna(0)
  # Typical: closest to median successful length, tie by run ID; illustrative corner: nearest median among corner-eligible.
  rr['deviation']=(rr.paper_convention_path_m-rr.paper_convention_path_m.median()).abs()
  typical=rr.sort_values(['deviation','run_id']).iloc[0];sel.append((typical,'Typical successful path'))
  ids=set(primary[(primary.algorithm==alg)&primary.category.eq('corner')].run_id)
  corner=rr[rr.run_id.isin(ids)].sort_values(['deviation','run_id']).iloc[0];sel.append((corner,'Corner-eligible example'))
 fig,axs=plt.subplots(2,2,figsize=(12,12));selection=[]
 for ax,(m,label) in zip(axs.flat,sel):
  d=json.loads((OUT/'runs'/m.run_id/'gap_audit.json').read_text());geom=json.loads((OUT/'runs'/m.run_id/'geometry.json').read_text());st=np.load(OUT/'runs'/m.run_id/'movement.npz')['states']
  walls=np.load(OUT/geom['wall_path'])['wall'];ax.imshow(walls,cmap='Greys',vmin=0,vmax=1)
  for (x,y),rad,*_ in geom['trees']:ax.add_patch(Circle((x,y),rad,color='#555'))
  ax.plot(st[:,2],st[:,3],c='#679283',lw=.8,alpha=.8,label='Executed path')
  op=primary[primary.run_id==m.run_id]
  for _,g in op.iterrows():
   a=np.array(json.loads(g.portal_a));b=np.array(json.loads(g.portal_b));col={'used':'#14855f','missed':'#ce4b38','censored':'#997936','ambiguous_geometry':'#998bb5'}[g.status]
   ax.plot([a[0],b[0]],[a[1],b[1]],color=col,lw=2.5);mid=(a+b)/2;ax.text(*mid,g.category[0].upper(),color=col,fontsize=8)
  if len(op):
   g=op.sort_values(['start_row','gap_id']).iloc[0];x,y,angle=g.rover_x,g.rover_y,g.rover_angle
   ax.add_patch(Circle((x,y),16,fill=False,color='#323846',lw=1.3));rad=np.deg2rad(angle);rot=np.array([[np.cos(rad),np.sin(rad)],[-np.sin(rad),np.cos(rad)]])
   pts=np.array([[-4,-4],[-4,4],[4,4],[4,-4]])@rot.T+[x,y];ax.add_patch(Polygon(pts,fc='#192b4d'))
  ax.scatter([500],[750],marker='*',s=70,c='#bb2222');ax.annotate('Goal direction',xy=(80,50),xytext=(80,180),arrowprops={'arrowstyle':'->'},fontsize=9,ha='center')
  ax.set_xlim(0,1000);ax.set_ylim(1000,0);ax.set_title(f'{LABELS[m.algorithm]} · layout {m.layout}, trial {m.trial}\n{label}; path {m.paper_convention_path_m:.1f} m');ax.set_xlabel('x (pixels)');ax.set_ylabel('y (pixels)')
  selection.append(dict(run_id=m.run_id,rule=label))
 fig.suptitle('Reproducibly selected trajectories and local opportunities',fontsize=15)
 save(fig,'05_annotated_trajectories','Data: four selected runs from 2,000 controlled runs; 16-px proximity circle and square rover shown at first eligible state.\nGap colors: green used, red missed, purple physical ambiguity, gold censored. C = corner; N = non-corner. Typical = nearest median successful path per method.')
 pd.DataFrame(selection).to_csv(TABLE/'trajectory_selection.csv',index=False)


def supplemental():
 # Measured oracle comparisons; includes nonimproving and failed access attempts.
 p=TABLE/'counterfactual.csv'
 if p.exists():
  c=pd.read_csv(p)
  cfrows=[]
  for cat in CATS:
   cq=c[(c.category==cat)&(c.selection_status=='executed')]
   paired=cq[cq.original_success.eq(True)&cq.alternative_success.eq(True)]
   for criterion in ['all_executed_both_success','verified_access_both_success']:
    z=paired if criterion.startswith('all') else paired[paired.portal_reached.eq(True)&paired.physical_access_valid.eq(True)]
    gr=z.groupby('layout').delta_path_m.agg(['sum','count']);vals=[]
    # Exact layout bootstrap for these small declared samples, avoiding unstable Monte Carlo quantiles.
    for ix in itertools.product(range(len(gr)),repeat=len(gr)):
     b=gr.iloc[list(ix)];vals.append(b['sum'].sum()/b['count'].sum())
    lo,hi=np.quantile(vals,[.025,.975])
    cfrows.append(dict(category=cat,criterion=criterion,pairs=len(z),layouts=len(gr),mean_delta_m=z.delta_path_m.mean(),ci_low=lo,ci_high=hi,improved=int((z.delta_path_m<0).sum()),worsened=int((z.delta_path_m>0).sum()),failure_to_success=int((cq.original_success.eq(False)&cq.alternative_success.eq(True)).sum()),success_to_failure=int((cq.original_success.eq(True)&cq.alternative_success.eq(False)).sum())))
  pd.DataFrame(cfrows).to_csv(TABLE/'counterfactual_summary.csv',index=False)
  q=c[(c.selection_status=='executed')&c.original_success.eq(True)&c.alternative_success.eq(True)&c.delta_path_m.notna()].copy()
  fig,axs=plt.subplots(1,2,figsize=(13,5.8));cases=list(q.case.unique())
  for k,case in enumerate(cases):
   z=q[q.case==case];color=COLORS[z.category.iloc[0]];y=k+np.linspace(-.12,.12,len(z))
   axs[0].scatter(z.delta_path_m,y,color=color,marker='o',s=40)
   failed=z[~(z.portal_reached.eq(True)&z.physical_access_valid.eq(True))]
   if len(failed):axs[0].scatter(failed.delta_path_m,np.full(len(failed),k),marker='x',c='black',s=65)
  axs[0].axvline(0,color='gray',ls='--');axs[0].set_yticks(range(len(cases)),[x.replace('forest_pledge','FP').replace('levy_walk','LW').replace('non_corner','noncorner').replace('_',' ') for x in cases],fontsize=8);axs[0].set_xlabel('Alternative − original total path (m)\nNegative favors intervention')
  ex=c[c.selection_status=='executed'];outcomes=pd.crosstab(ex.original_success,ex.alternative_success).reindex(index=[False,True],columns=[False,True],fill_value=0)
  im=axs[1].imshow(outcomes,cmap='Blues');axs[1].set_xticks([0,1],['Fail','Success']);axs[1].set_yticks([0,1],['Fail','Success']);axs[1].set_xlabel('Alternative outcome');axs[1].set_ylabel('Original outcome')
  for i in range(2):
   for j in range(2):axs[1].text(j,i,str(outcomes.iloc[i,j]),ha='center',va='center',color='black')
  fig.suptitle('Offline oracle diagnostic: measured continuation differences',fontsize=15)
  save(fig,'07_counterfactual',f'Data: {c.case.nunique()} declared cases; {len(ex)} stochastic comparisons. Left shows {len(q)} both-success pairs, including unsuccessful access (×).\nSelection: first run ID per method/category/angle bin among missed opportunities; next-iteration feasibility rechecked. Costs include approach, turns/probes and crossing; original controller resumes.')
 # Horizon data (derive 4050 from exact saved prefix, plus actual 16200 reruns).
 rows=[]
 for f in sorted((OUT/'runs').glob('frozen_geometry*/metrics.json')):
  m=json.loads(f.read_text());rows.append(m)
  if m['horizon_iterations']==8100:
   half=m.copy();half['horizon_iterations']=4050
   if m['iterations']>4050:
    half.update(success=False,termination='iteration_limit',paper_convention_path_m=None)
   rows.append(half)
 h=pd.DataFrame(rows);h.to_csv(TABLE/'horizon_runs.csv',index=False)
 hs=h.groupby(['algorithm','horizon_iterations']).agg(n=('run_id','size'),success=('success','sum'),mean_success_path_m=('paper_convention_path_m','mean')).reset_index();hs.to_csv(TABLE/'horizon_summary.csv',index=False)
 fig,axs=plt.subplots(1,2,figsize=(11,4.6))
 for alg,col in zip(ALGS,['#407d65','#9464a8']):
  z=hs[hs.algorithm==alg].sort_values('horizon_iterations');axs[0].plot(z.horizon_iterations,z.success/z.n,'o-',label=LABELS[alg],color=col);axs[1].plot(z.horizon_iterations,z.mean_success_path_m,'o-',label=LABELS[alg],color=col)
 axs[0].set_ylabel('Escape fraction');axs[1].set_ylabel('Mean successful path (m)')
 for ax in axs:ax.set_xlabel('Controller-iteration budget');ax.legend(frameon=False)
 fig.suptitle('Evaluation horizon materially changes what is observed',fontsize=14)
 save(fig,'09_horizon_sensitivity','Data: fixed full geometry, 500 layouts × 2 trials per method at each horizon. 4,050 results use exact primary-run prefixes; 16,200 are executed reruns.\nThe iteration budget is not calibrated as an exact wall-time experiment. Failure paths are excluded from successful path means.')

def main():
 r=pd.read_csv(TABLE/'runs.csv');u=pd.read_csv(TABLE/'unique_gaps.csv');e=pd.read_csv(TABLE/'encounters.csv')
 s,b=aggregates(r,u,e);feat,models=early_models(r,e);main_figures(s,r,u,models);trajectories(r,u);supplemental()
 print(b.to_string(index=False));print(models[models.term.isin(['corner_missed','non_corner_missed'])].to_string(index=False))
if __name__=='__main__':main()
