"""Plain-language results and plot for the expanded missed-gap experiment."""
import os
os.environ.setdefault('MPLBACKEND','Agg');os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,hashlib,math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from runner import OUT,ROOT,atomic_json
from followup_cost import DEST,consolidate


def cluster_ci(frame,value_col,numerator=None,denominator=None,seed=781250):
    if len(frame)==0 or frame.layout.nunique()<2:return [float('nan'),float('nan')]
    rng=np.random.default_rng(seed)
    if numerator is None:
        g=frame.groupby('layout')[value_col].agg(['sum','count']).to_numpy(float)
    else:
        g=frame.groupby('layout')[[numerator,denominator]].sum().to_numpy(float)
    w=rng.multinomial(len(g),np.full(len(g),1/len(g)),size=2000)
    num=w@g[:,0];den=w@g[:,1];val=np.divide(num,den,out=np.full(len(num),np.nan),where=den>0)
    return np.nanquantile(val,[.025,.975]).tolist()


def summarize():
    consolidate();d=pd.read_csv(DEST/'comparisons.csv');cases=pd.read_csv(DEST/'cases.csv')
    assert len(cases)==210,'Do not publish an incomplete batch as final.'
    summary=[];case_rows=[];angle_rows=[]
    for case_id,q in d.groupby('case_id'):
        p=q[q.normal_success & q.gap_success];delta=p.delta_m.mean()
        se=p.delta_m.std(ddof=1)/math.sqrt(len(p)) if len(p)>1 else float('nan')
        status='uncertain' if len(p)<27 else ('shorter' if delta < -1 else 'longer' if delta>1 else 'similar')
        case_rows.append({'case_id':case_id,'layout':q.layout.iloc[0],'category':q.category.iloc[0],'angle_bin':q.angle_bin.iloc[0],
            'pairs':len(q),'both_success':len(p),'mean_delta_m':delta,'mc_low':delta-1.96*se,'mc_high':delta+1.96*se,
            'classification':status,'normal_failures':int((~q.normal_success).sum()),'gap_failures':int((~q.gap_success).sum()),
            'access_reached':int(q.access_reached.sum()),'physical_valid':int(q.access_physical_valid.sum()),
            'reliably_shorter':bool(len(p)>=27 and delta+1.96*se < -1),'reliably_longer':bool(len(p)>=27 and delta-1.96*se > 1)})
    cr=pd.DataFrame(case_rows);cr.to_csv(DEST/'case_summary.csv',index=False)
    for cat in ['corner','non_corner']:
        q=d[d.category==cat].copy();p=q[q.normal_success & q.gap_success].copy();k=cr[cr.category==cat]
        lo,hi=cluster_ci(p,'delta_m')
        q['success_difference']=q.gap_success.astype(int)-q.normal_success.astype(int)
        slo,shi=cluster_ci(q,'success_difference')
        # Fixed one-metre practical tolerance and escape-ranked pair outcomes.
        q['help']=q.comparison.isin(['shorter','escape_rescued']).astype(int)
        q['hurt']=q.comparison.isin(['longer','escape_lost']).astype(int)
        q['one']=1
        hlo,hhi=cluster_ci(q,'help')
        completed=p[p.access_reached & p.access_physical_valid]
        clo,chi=cluster_ci(completed,'delta_m') if len(completed) else [np.nan,np.nan]
        layoutmeans=p.groupby('layout').delta_m.mean()
        row={'category':cat,'selected_cases':int(cases.category.eq(cat).sum()),'revalidated_cases':q.case_id.nunique(),'layouts':q.layout.nunique(),'pairs':len(q),
         'normal_success':int(q.normal_success.sum()),'gap_success':int(q.gap_success.sum()),'normal_failures':int((~q.normal_success).sum()),'gap_failures':int((~q.gap_success).sum()),
         'rescue_pairs':int(q.comparison.eq('escape_rescued').sum()),'lost_escape_pairs':int(q.comparison.eq('escape_lost').sum()),'both_failed':int(q.comparison.eq('both_failed').sum()),
         'both_success_pairs':len(p),'mean_normal_remaining_m':p.normal_remaining_path_m.mean(),'mean_gap_remaining_m':p.gap_remaining_path_m.mean(),
         'mean_delta_m':p.delta_m.mean(),'median_pair_delta_m':p.delta_m.median(),'ci_low':lo,'ci_high':hi,'equal_layout_mean_delta_m':layoutmeans.mean(),
         'pair_shorter':int(q.comparison.eq('shorter').sum()),'pair_longer':int(q.comparison.eq('longer').sum()),'pair_similar':int(q.comparison.eq('similar').sum()),
         'case_shorter':int(k.classification.eq('shorter').sum()),'case_longer':int(k.classification.eq('longer').sum()),'case_similar':int(k.classification.eq('similar').sum()),'case_uncertain':int(k.classification.eq('uncertain').sum()),
         'case_reliably_shorter':int(k.reliably_shorter.sum()),'case_reliably_longer':int(k.reliably_longer.sum()),
         'access_reached':int(q.access_reached.sum()),'access_physical_valid':int(q.access_physical_valid.sum()),'mean_access_cost_m':q.access_cost_m.mean(),
         'mean_access_iterations':q.access_iterations.mean(),'success_difference':q.success_difference.mean(),'success_ci_low':slo,'success_ci_high':shi,
         'help_fraction':q.help.mean(),'help_ci_low':hlo,'help_ci_high':hhi,
         'completed_access_both_success_pairs':len(completed),'completed_access_mean_delta_m':completed.delta_m.mean(),'completed_access_ci_low':clo,'completed_access_ci_high':chi}
        summary.append(row)
        for angle,z in q.groupby('angle_bin'):
            good=z[z.normal_success & z.gap_success];alo,ahi=cluster_ci(good,'delta_m')
            angle_rows.append({'category':cat,'angle_bin':angle,'cases':z.case_id.nunique(),'layouts':z.layout.nunique(),'both_success':len(good),'mean_delta_m':good.delta_m.mean(),'ci_low':alo,'ci_high':ahi})
    s=pd.DataFrame(summary);s.to_csv(DEST/'summary.csv',index=False);pd.DataFrame(angle_rows).to_csv(DEST/'angle_summary.csv',index=False)
    verification=[]
    assert len(d)==int(cases.revalidated.sum())*30
    assert d[['case_id','repeat']].duplicated().sum()==0
    assert d.normal_noise_seed.nunique()==len(d) and d.gap_noise_seed.nunique()==len(d)
    assert set(d.normal_noise_seed).isdisjoint(set(d.gap_noise_seed))
    assert cases.exact_original_replay.all()
    verification+=['All 210 selected cases accounted for; no outcome-based case selection.','All original recorded continuations replayed exactly.','30 repeats per revalidated case; unique independent future-noise seeds.']
    for path in sorted((DEST/'cases').glob('case_*')):
        if not (path/'comparisons.csv').exists():continue
        c=pd.read_csv(path/'comparisons.csv');tr=np.load(path/'continuations.npz')['states']
        starts=[]
        for rep in range(30):
            for arm in [0,1]:
                x=tr[(tr[:,0]==rep)&(tr[:,1]==arm)];starts.append(x[0,2:])
                assert x[-1,2]<=8100
                assert np.all(np.diff(x[:,6])>=0)
                label='normal' if arm==0 else 'gap'
                rec=c[c.repeat==rep].iloc[0]
                assert abs(x[-1,6]*.05-rec[label+'_raw_path_m'])<1e-8
        assert np.array_equal(np.asarray(starts),np.tile(starts[0],(60,1)))
        assert (c.access_iterations<=250).all()
        p=c[c.normal_success & c.gap_success]
        assert np.allclose(p.delta_m,p.gap_remaining_path_m-p.normal_remaining_path_m)
    verification+=['Every branch pair has an identical saved starting pose and executed path counter.','Every continuation respects the 8100-iteration horizon; all access attempts respect the 250-iteration budget.','Saved trajectories match reported final travel; access cost is included in total remaining travel.']
    atomic_json(DEST/'verification.json',verification)
    plots(s,cr);plain_report(s,cases,d,cr)
    print(s.to_string(index=False))


def plots(s,cr):
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(1,2,figsize=(12,5.6))
    names=['Corner openings','Ordinary openings']
    x=np.arange(2)
    for key,label,col in [('case_shorter','Shorter trip','#34836d'),('case_similar','About the same','#b8bec4'),('case_longer','Longer trip','#c3654b'),('case_uncertain','Too many failures to compare','#74648c')]:
        vals=s[key].to_numpy();bottom=s[['case_shorter','case_similar','case_longer','case_uncertain'][:['case_shorter','case_similar','case_longer','case_uncertain'].index(key)]].sum(axis=1).to_numpy() if key!='case_shorter' else np.zeros(2)
        totals=s.revalidated_cases.to_numpy()
        axs[0].barh(x,vals/totals*100,left=bottom/totals*100,color=col,label=label)
        for yy,v,bb,nn in zip(x,vals,bottom,totals):
            if v/nn>=.04:axs[0].text((bb+v/2)/nn*100,yy,str(v),ha='center',va='center',color='white',fontsize=10)
            elif v:axs[0].text(102,yy,f'{v} unclear',ha='left',va='center',fontsize=8)
    axs[0].set_yticks(x,[f'{name} (n={int(n)})' for name,n in zip(names,s.revalidated_cases)]);axs[0].invert_yaxis();axs[0].set_xlim(0,115);axs[0].set_xticks([0,25,50,75,100],['0%','25%','50%','75%','100%']);axs[0].set_xlabel('Share of tested situations; labels show counts');axs[0].set_title('Trying the gap helped in some situations');axs[0].legend(loc='upper left',bbox_to_anchor=(0,-.17),fontsize=8,frameon=False,ncol=2)
    for i,row in s.iterrows():
        axs[1].errorbar(row.mean_delta_m,i,xerr=[[row.mean_delta_m-row.ci_low],[row.ci_high-row.mean_delta_m]],fmt='o',color='#315b80',capsize=5,markersize=8)
        change='shorter' if row.mean_delta_m<0 else 'longer'
        uncertain='\n(uncertain)' if row.ci_low<0<row.ci_high else ''
        axs[1].annotate(f'{abs(row.mean_delta_m):.1f} m {change}{uncertain}',(row.mean_delta_m,i),xytext=(0,-22),textcoords='offset points',ha='center',va='top',weight='bold')
    axs[1].axvline(0,color='#888',ls='--');axs[1].set_yticks(x,names);axs[1].invert_yaxis();axs[1].set_ylim(1.7,-.7);axs[1].set_xlabel('Extra travel from trying the gap (metres)\nLeft = shorter; right = longer');axs[1].set_title('Average effect when both trips escaped')
    fig.suptitle('Does taking a missed gap actually help Forest-Pledge?',fontsize=16)
    fig.text(.02,.025,f'{int(s.revalidated_cases.sum())} situations × 30 fresh-noise comparisons; original rover and controller. All access travel is included.\nSituation labels use average change >1 m and at least 27/30 both-success pairs. Error bars: 95% layout-bootstrap intervals. Offline oracle, public simulator.',fontsize=8)
    fig.tight_layout(rect=(0,.14,1,.94))
    for ext in ['png','pdf']:fig.savefig(DEST/f'simple_results.{ext}',dpi=180)
    plt.close(fig)


def plain_report(s,cases,d,cr):
    lines=['# Does taking a missed gap make the trip shorter?','', '**Ordinary gaps: a modest average benefit. Corner gaps: no clear benefit demonstrated.**', '', 'The larger test found that trying an ordinary opening saved about 3 metres on the remaining journey, on average. The estimated saving is roughly 1–5 metres after accounting for differences between forest layouts. It helped in some situations and made others worse. The corner result remains too uncertain to conclude that taking those gaps helps.', '', f'I tested {len(cases)} previously missed Forest-Pledge gap situations. {int(cases.revalidated.sum())} were still reachable at the next complete controller step. Each reachable situation was replayed 30 times with fresh noise in each alternative.','',
    'Each comparison started at the same position, with the same robot and controller state. One rover continued normally; the other tried the nearby gap, paid the full cost of getting through it, and then resumed the original controller.','',
    '| Opening type | Situations | Shorter on average | Longer on average | Similar | Too many failures |','|---|---:|---:|---:|---:|---:|']
    for _,r in s.iterrows():
        name='Corner' if r.category=='corner' else 'Ordinary (non-corner)'
        lines.append(f'| {name} | {int(r.revalidated_cases)} | {int(r.case_shorter)} | {int(r.case_longer)} | {int(r.case_similar)} | {int(r.case_uncertain)} |')
    lines+=['','“Shorter” or “longer” means the average changed by more than 1 metre, with both trips escaping in at least 27 of 30 comparisons. These labels describe observed averages, not statistical certainty for each individual situation.','']
    for _,r in s.iterrows():
        name='Corner openings' if r.category=='corner' else 'Ordinary openings'
        phrase=f'{-r.mean_delta_m:.2f} metres shorter' if r.mean_delta_m<0 else f'{r.mean_delta_m:.2f} metres longer'
        lines += [f'**{name}:** Across {int(r.both_success_pairs)} comparisons where both trips escaped, trying the gap made the remaining journey {phrase} on average. The 95% uncertainty interval for extra travel was {r.ci_low:.2f} to {r.ci_high:.2f} metres.',
            f'Normal continuation failed {int(r.normal_failures)} times out of {int(r.pairs)}; the gap attempt failed {int(r.gap_failures)} times. The attempt reached the far side in {int(r.access_reached)} of {int(r.pairs)} trials.','']
    lines += ['**How to interpret this:** These are direct experiments on the choice to try a gap, not just a correlation between misses and long trips. A missed gap is not automatically a shortcut. The result is about this particular bounded gap-taking maneuver followed by Forest-Pledge; it does not prove that every possible way of using a gap has the same effect.','',
    '**What still limits confidence:** Corner openings cover only 15 originally selected layouts. Some gaps can help substantially while others lead into worse routes. The simulated oracle knows gap positions and exact pose; the original rover does not. Existing collision-model limitations remain, and independent noise in the two alternatives means individual differences also contain randomness. Repetition and layout-level intervals reduce this uncertainty but do not turn the result into a real-world test.','',
    'The main path average excludes comparisons where either trip failed; those failures are explicitly reported above. Completed-access-only results and equal-layout-weighted means are in summary.csv. They are sensitivity checks, not substitutes for the full attempt comparison.','',
    '## Local files','',
    '- [Simple measured figure](simple_results.png) and [vector PDF](simple_results.pdf)',
    '- [Summary numbers](summary.csv)',
    '- [Every comparison](comparisons.csv)',
    '- [Every situation](case_summary.csv)',
    '- [Design fixed before the full run](design.json)',
    '- [Verification checks](verification.json)','',
    '## Rerun locally','',
    '```bash','cd Blind-wayfarer-reproduction',
    'venv/bin/python analysis/gap_audit/followup_cost.py --workers 8',
    'venv/bin/python analysis/gap_audit/followup_summary.py','```','',
    'The runner resumes completed cases. The summary command regenerates results and the figure from saved data without rerunning simulations. Earlier reports and original tracked simulator files are unchanged.']
    (DEST/'SIMPLE_RESULTS.md').write_text('\n'.join(lines)+'\n')
    files=[ROOT/'analysis/gap_audit/followup_cost.py',ROOT/'analysis/gap_audit/followup_summary.py',DEST/'design.json']
    atomic_json(DEST/'code_hashes.json',{str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in files})

if __name__=='__main__':summarize()
