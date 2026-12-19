"""All missed Forest-Pledge opportunities: repeated local oracle access experiment.
A separate follow-up; earlier results and original simulator files are unchanged.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import json,math,gzip,pickle,copy,random,time,argparse
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from runner import OUT,make_sim,ForestPledgeAgent,snapshot,rng_digest,atomic_json
from gaps import build_catalog,candidate_maneuver
from audit_events import footprint_collision
from counterfactual import restore,step_agent,termination
DEST=OUT/'followup_gap_cost'
DESIGN=json.loads((DEST/'design.json').read_text())


def reset(sim,agent,state,seed=None):
    sim.__dict__.update(copy.deepcopy(state['sim']));sim.trajectory=[]
    agent.__dict__.update(copy.deepcopy(state['agent']))
    if seed is None:
        random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
    else:
        random.seed(seed);np.random.seed(seed)


def state_row(sim,it,rep,arm):
    return [rep,arm,it,sim.robot_x,sim.robot_y,sim.robot_angle,sim.path_length]


def finish(sim,it,initial):
    reason=termination(sim,it)
    if reason is None:raise AssertionError('finish requires termination')
    success=reason in ['destination_line','boundary_exit']
    adjustment=max(0,int(sim.robot_y)) if reason=='boundary_exit' else 0
    return {'success':success,'termination':reason,'total_path_m':(sim.path_length+adjustment)*.05 if success else None,
            'remaining_path_m':(sim.path_length-initial+adjustment)*.05 if success else None,
            'raw_path_m':sim.path_length*.05,'iterations':it,'final_x':sim.robot_x,'final_y':sim.robot_y,'final_angle':sim.robot_angle,'rng_digest':rng_digest()}


def continuation(sim,agent,it,initial,rows=None,rep=0,arm=0):
    while not termination(sim,it):
        step_agent(agent);it+=1
        if rows is not None:rows.append(state_row(sim,it,rep,arm))
    return finish(sim,it,initial)


def swept_valid(walls,trees,before,after):
    da=(after[2]-before[2]+180)%360-180
    count=max(1,int(math.ceil(max(math.hypot(after[0]-before[0],after[1]-before[1])/.25,abs(da)/.5))))
    for j in range(count+1):
        t=j/count
        if footprint_collision(walls,trees,before[0]+(after[0]-before[0])*t,before[1]+(after[1]-before[1])*t,before[2]+da*t,.16):return False
    return True


def attempt(sim,agent,start_it,initial,cert,walls,trees,rep,rows):
    it=start_it;phase=0;reached=False;valid=True;turns=0;probes=0;reason='access_budget';history=[]
    for k in range(DESIGN['maximum_intervention_iterations']):
        if termination(sim,it):reason='run_terminated';break
        goal=cert[4:6] if phase==0 else cert[6:8]
        if math.hypot(goal[0]-sim.robot_x,goal[1]-sim.robot_y)<=1.2:
            if phase==0:phase=1;goal=cert[6:8]
            else:reached=True;reason='crossed';break
        before=(sim.robot_x,sim.robot_y,sim.robot_angle)
        collision=sim.collision_check();probes+=1;it+=1
        desired=math.degrees(math.atan2(-(goal[1]-sim.robot_y),goal[0]-sim.robot_x))
        diff=(desired-sim.robot_angle+180)%360-180
        if abs(diff)>1.2:
            if diff>0:sim.rotate_left(wp_flag=True)
            else:sim.rotate_right(wp_flag=True)
            turns+=1;action=1
        elif collision[0]!='None':
            action=3;reason='sensed_collision'
        else:
            sim.move_forward();action=2
        after=(sim.robot_x,sim.robot_y,sim.robot_angle)
        valid=valid and swept_valid(walls,trees,before,after)
        rows.append(state_row(sim,it,rep,1))
        history.append([rep,it,phase,action,*after,sim.path_length,valid])
        if not valid:reason='physical_discrepancy';break
        if action==3:break
    access_cost=(sim.path_length-initial)*.05
    # Check exit after the final permitted action, as well as before actions.
    if phase==1 and math.hypot(cert[6]-sim.robot_x,cert[7]-sim.robot_y)<=1.2:
        reached=True;reason='crossed' if valid else 'physical_discrepancy'
    details={'access_reached':reached,'access_physical_valid':valid,'access_reason':reason,'access_cost_m':access_cost,'access_iterations':it-start_it,'turn_primitives':turns,'probe_calls':probes}
    outcome=continuation(sim,agent,it,initial,rows,rep,1)
    return details,outcome,history


def case_run(record):
    index=int(record['case_index']);case_id=f'case_{index:03d}';dest=DEST/'cases'/case_id
    if (dest/'complete.json').exists():return json.loads((dest/'complete.json').read_text())
    started=time.perf_counter();dest.mkdir(exist_ok=True)
    run_id=record['run_id'];path=OUT/'runs'/run_id;m=json.loads((path/'metrics.json').read_text())
    trace=np.load(path/'movement.npz')['states']
    row=int(np.where((np.arange(len(trace))>=record['start_row'])&(trace[:,1]==8))[0][0]);target_it=int(trace[row,0])+1
    with gzip.open(path/'checkpoints.pkl.gz','rb') as f:checkpoints=pickle.load(f)
    cp=max((x for x in checkpoints if x['iteration']<=target_it),key=lambda x:x['iteration'])
    sim,agent=restore(m,cp)
    for _ in range(cp['iteration'],target_it):step_agent(agent)
    assert np.allclose([sim.robot_x,sim.robot_y,sim.robot_angle,sim.path_length],trace[row,[2,3,4,5]],rtol=0,atol=1e-10)
    saved=snapshot(sim,agent,target_it);initial=sim.path_length
    with gzip.open(dest/'initial_state.pkl.gz','wb') as f:pickle.dump(saved,f)
    original=continuation(sim,agent,target_it,initial)
    assert original['rng_digest']==m['rng_digest'] and original['raw_path_m']==m['raw_travel_m']
    geometry=json.loads((path/'geometry.json').read_text());catalog,occ,dt=build_catalog(m['layout'],geometry)
    gap=next(g for g in catalog if g['gap_id']==record['gap_id'])
    walls=np.load(OUT/geometry['wall_path'])['wall'];trees=np.asarray([[*t[0],t[1]] for t in geometry['trees']],float)
    reset(sim,agent,saved)
    ok,cert=candidate_maneuver(dt,np.array([sim.robot_x,sim.robot_y,sim.robot_angle]),np.array(gap['a']),np.array(gap['b']),16.)
    meta={**record,'case_id':case_id,'target_iteration':target_it,'exact_original_replay':True,'initial_path_m':initial*.05,'revalidated':bool(ok),'certificate':cert.tolist()}
    atomic_json(dest/'case.json',meta)
    if not ok:
        result={'case_id':case_id,'status':'not_feasible_at_iteration_boundary','seconds':time.perf_counter()-started};atomic_json(dest/'complete.json',result);return result
    results=[];rows=[];access=[]
    for rep in range(30):
        seed=13000000+index*1000+rep*2
        reset(sim,agent,saved,seed);rows.append(state_row(sim,target_it,rep,0))
        normal=continuation(sim,agent,target_it,initial,rows,rep,0)
        reset(sim,agent,saved,seed+1);rows.append(state_row(sim,target_it,rep,1))
        details,alternative,history=attempt(sim,agent,target_it,initial,cert,walls,trees,rep,rows);access+=history
        both=normal['success'] and alternative['success']
        delta=alternative['remaining_path_m']-normal['remaining_path_m'] if both else None
        if both:
            comparison='shorter' if delta < -1 else 'longer' if delta>1 else 'similar'
        elif alternative['success']:comparison='escape_rescued'
        elif normal['success']:comparison='escape_lost'
        else:comparison='both_failed'
        rec={'case_id':case_id,'case_index':index,'run_id':run_id,'gap_id':record['gap_id'],'layout':m['layout'],'trial':m['trial'],'category':record['category'],'angle_bin':record['angle_bin'],
             'repeat':rep,'normal_noise_seed':seed,'gap_noise_seed':seed+1,'comparison':comparison,'delta_m':delta,**details}
        rec.update({'normal_'+k:v for k,v in normal.items()});rec.update({'gap_'+k:v for k,v in alternative.items()});results.append(rec)
    pd.DataFrame(results).to_csv(dest/'comparisons.csv',index=False)
    np.savez_compressed(dest/'continuations.npz',states=np.asarray(rows),columns=np.array(['repeat','arm','iteration','x','y','angle','path_px']))
    np.savez_compressed(dest/'access.npz',states=np.asarray(access),columns=np.array(['repeat','iteration','phase','action','x','y','angle','path_px','physical_valid']))
    result={'case_id':case_id,'status':'complete','category':record['category'],'repeats':30,'seconds':time.perf_counter()-started}
    atomic_json(dest/'complete.json',result);return result


def records():
    u=pd.read_csv(OUT/'tables/unique_gaps.csv')
    selected=u[(u.algorithm=='forest_pledge')&(u.protocol=='frozen_geometry')&(u.radius_px==16)&u.status.eq('missed')&u.category.isin(['corner','non_corner'])].sort_values(['run_id','start_row','gap_id']).reset_index(drop=True)
    assert len(selected)==210
    selected['case_index']=np.arange(len(selected));selected.to_csv(DEST/'selection.csv',index=False)
    return selected.to_dict('records')


def consolidate():
    frames=[];meta=[]
    for path in sorted((DEST/'cases').glob('case_*')):
        if (path/'complete.json').exists():
            meta.append(json.loads((path/'case.json').read_text()))
            if (path/'comparisons.csv').exists():frames.append(pd.read_csv(path/'comparisons.csv'))
    if frames:pd.concat(frames).to_csv(DEST/'comparisons.csv',index=False)
    pd.DataFrame(meta).to_csv(DEST/'cases.csv',index=False)


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=8);ap.add_argument('--pilot',action='store_true');ap.add_argument('--consolidate',action='store_true');args=ap.parse_args()
    if args.consolidate:consolidate();return
    tasks=records()
    if args.pilot:
        tasks=[next(x for x in tasks if x['category']=='corner'),next(x for x in tasks if x['category']=='non_corner')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(case_run,t) for t in tasks]
        for n,f in enumerate(as_completed(futures),1):
            result=f.result();print(f'{n}/{len(tasks)} {json.dumps(result)}',flush=True)
    consolidate()
if __name__=='__main__':main()
