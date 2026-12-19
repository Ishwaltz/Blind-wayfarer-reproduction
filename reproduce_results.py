"""Reconstruct Table 1, horizon sensitivity and missed-gap replay statistics."""
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
import numpy as np
os.environ.setdefault('MPLBACKEND','Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent;REF=ROOT/'results/reference';OUT=ROOT/'results/reproduced'

def rows(path):
    with path.open(newline='') as stream:return list(csv.DictReader(stream))
def truth(value):return str(value).lower()=='true'
def write_csv(path,data):
    with path.open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(data[0]));writer.writeheader();writer.writerows(data)

def main():
    OUT.mkdir(parents=True,exist_ok=True);checks=[]
    data=rows(REF/'tables/runs.csv');table=[]
    for protocol,label in [('coupled_public_init','Trees moved (main test)'),('frozen_geometry','Trees kept in place')]:
        group=[r for r in data if r['protocol']==protocol and r['algorithm']=='forest_pledge']
        success=[r for r in group if truth(r['success'])];paths=[float(r['paper_convention_path_m']) for r in success]
        table.append(dict(experiment=label,trials=len(group),arrivals=sum(r['termination']=='destination_line' for r in group),
            other_exits=sum(r['termination']=='boundary_exit' for r in group),timeouts=sum(r['termination']=='iteration_limit' for r in group),
            escapes=len(success),escape_rate_percent=100*len(success)/len(group),mean_path_m=float(np.mean(paths)),sd_path_m=float(np.std(paths,ddof=1)),
            possible_overlap_runs=sum(int(r['invalid_footprint_rows'])>0 for r in group)))
    write_csv(OUT/'table_1.csv',table)
    for r,expected in zip(table,[(967,30,3,997,80.78,27.35),(966,30,4,996,80.88,28.52)]):
        computed=(r['arrivals'],r['other_exits'],r['timeouts'],r['escapes'],round(r['mean_path_m'],2),round(r['sd_path_m'],2))
        checks.append(dict(item='Table 1: '+r['experiment'],matched=computed==expected,computed=computed,report=expected))
    horizon=rows(REF/'tables/horizon_runs.csv');sensitivity=[]
    for alg in ['forest_pledge','levy_walk']:
        for limit in [4050,8100,16200]:
            group=[r for r in horizon if r['algorithm']==alg and int(r['horizon_iterations'])==limit]
            sensitivity.append(dict(algorithm=alg,horizon=limit,trials=len(group),escapes=sum(truth(r['success']) for r in group)))
    write_csv(OUT/'horizon_sensitivity.csv',sensitivity)
    checks.append(dict(item='Horizon sensitivity',matched=[r['escapes'] for r in sensitivity[:3]]==[995,996,997]))
    levy=[r for r in data if r['algorithm']=='levy_walk' and r['protocol']=='coupled_public_init']
    successes=[r for r in levy if truth(r['success'])]
    levy_result=dict(trials=len(levy),escapes=len(successes),timeouts=sum(r['termination']=='iteration_limit' for r in levy),mean_path_m=float(np.mean([float(r['paper_convention_path_m']) for r in successes])))
    (OUT/'levy_reproduction.json').write_text(json.dumps(levy_result,indent=2))
    checks.append(dict(item='Lévy walk',matched=(levy_result['escapes'],levy_result['timeouts'],round(levy_result['mean_path_m'],2))==(334,666,67.16)))
    gaps=rows(REF/'followup_gap_cost/comparisons.csv');gap_rows=[]
    for category in ['corner','non_corner']:
        group=[r for r in gaps if r['category']==category]
        paired=[r for r in group if truth(r['normal_success']) and truth(r['gap_success'])]
        clusters=defaultdict(list)
        for row in paired:clusters[int(row['layout'])].append(float(row['delta_m']))
        aggregate=np.array([[sum(v),len(v)] for _,v in sorted(clusters.items())])
        rng=np.random.default_rng(781250);weights=rng.multinomial(len(aggregate),np.full(len(aggregate),1/len(aggregate)),size=2000)
        ci=np.quantile((weights@aggregate[:,0])/(weights@aggregate[:,1]),[.025,.975])
        gap_rows.append(dict(category=category,situations=len({r['case_id'] for r in group}),trials=len(group),paired_escapes=len(paired),
            path_change_m=float(np.mean([float(r['delta_m']) for r in paired])),ci_low_m=float(ci[0]),ci_high_m=float(ci[1])))
    write_csv(OUT/'gap_replays.csv',gap_rows)
    for row,expected in zip(gap_rows,[(15,441,5.56,-7.98,17.66),(194,5806,-3.01,-5.32,-.92)]):
        computed=(row['situations'],row['paired_escapes'],round(row['path_change_m'],2),round(row['ci_low_m'],2),round(row['ci_high_m'],2))
        checks.append(dict(item='Gap replays: '+row['category'],matched=computed==expected,computed=computed,report=expected))
    checks.append(dict(item='Full-footprint possible overlap count',matched=table[0]['possible_overlap_runs']==967))
    fig,ax=plt.subplots(figsize=(7,3.6));x=np.arange(2)
    mean=np.array([r['path_change_m'] for r in gap_rows]);lo=np.array([r['ci_low_m'] for r in gap_rows]);hi=np.array([r['ci_high_m'] for r in gap_rows])
    ax.errorbar(x,mean,yerr=[mean-lo,hi-mean],fmt='o',capsize=5);ax.axhline(0,color='grey',lw=1)
    ax.set_xticks(x,['Corner openings','Non-corner openings']);ax.set_ylabel('Gap attempt minus normal path (m)')
    ax.set_title('Paired escapes; 95% layout bootstrap intervals');fig.tight_layout();fig.savefig(ROOT/'figures/gap_replays.png',dpi=180);plt.close(fig)
    (OUT/'verification.json').write_text(json.dumps(checks,indent=2))
    if not all(c['matched'] for c in checks):raise AssertionError('Report discrepancy; inspect results/reproduced/verification.json.')
    print('Table 1, horizon sensitivity, Lévy results and gap-replay estimates matched.')

if __name__=='__main__':
    main()
    import subprocess, sys
    subprocess.run([sys.executable, str(ROOT/'src/audit_inset.py')], check=True)
