"""Declared-sample offline oracle interventions, with exact checkpoint replay.
Never imported by the original or primary baseline runs.
"""
import json,math,gzip,pickle,random,copy
from pathlib import Path
import numpy as np
import pandas as pd
from runner import OUT,make_sim,ForestPledgeAgent,LevyWalkAgent,snapshot,rng_digest,atomic_json
from gaps import build_catalog,candidate_maneuver
from audit_events import footprint_collision

def restore(m,checkpoint):
 sim,gh,seed=make_sim(int(m['layout']),int(m['trial']),m['protocol'])
 agent=(ForestPledgeAgent if m['algorithm']=='forest_pledge' else LevyWalkAgent)(sim)
 sim.__dict__.update(copy.deepcopy(checkpoint['sim']));sim.trajectory=[]
 agent.__dict__.update(copy.deepcopy(checkpoint['agent']))
 random.setstate(checkpoint['python_rng']);np.random.set_state(checkpoint['numpy_rng'])
 return sim,agent

def step_agent(agent):
 (agent.ForestPledge if isinstance(agent,ForestPledgeAgent) else agent.LevyWalk)()

def termination(sim,it,horizon=8100):
 if sim.robot_y<0:return 'destination_line'
 if sim.robot_x<0 or sim.robot_x>1000 or sim.robot_y>1000:return 'boundary_exit'
 if int(sim.path_length)>20000:return 'path_cap'
 if it>=horizon:return 'iteration_limit'
 return None

def continuation(sim,agent,it):
 while it<8100:
  step_agent(agent);it+=1
  reason=termination(sim,it)
  if reason:break
 else:reason='iteration_limit'
 success=reason in ['destination_line','boundary_exit']
 cost=(sim.path_length+(max(0,int(sim.robot_y)) if reason=='boundary_exit' else 0))*.05 if success else None
 return dict(success=success,termination=reason,path_m=cost,raw_m=sim.path_length*.05,iterations=it,rng_digest=rng_digest(),final_x=sim.robot_x,final_y=sim.robot_y,final_angle=sim.robot_angle)

def main():
 unique=pd.read_csv(OUT/'tables'/'unique_gaps.csv');runs=pd.read_csv(OUT/'tables'/'runs.csv').set_index('run_id')
 pool=unique[(unique.protocol=='frozen_geometry')&(unique.radius_px==16)&(unique.status=='missed')&unique.category.isin(['corner','non_corner'])]
 selected=pool.sort_values(['run_id','start_row']).groupby(['algorithm','category','angle_bin'],sort=True).head(1)
 selected.to_csv(OUT/'tables'/'counterfactual_selected.csv',index=False)
 results=[];root=OUT/'counterfactual';root.mkdir(exist_ok=True)
 for idx,e in selected.iterrows():
  run_id=e.run_id;m=runs.loc[run_id].to_dict();m['run_id']=run_id
  path=OUT/'runs'/run_id;trace=np.load(path/'movement.npz')['states']
  # Intervene only at a completed-controller-iteration boundary and recheck feasibility.
  candidate_rows=np.where((np.arange(len(trace))>=int(e.start_row))&(trace[:,1]==8))[0]
  row=int(candidate_rows[0]);target_it=int(trace[row,0])+1
  with gzip.open(path/'checkpoints.pkl.gz','rb') as f:checkpoints=pickle.load(f)
  cp=max((s for s in checkpoints if s['iteration']<=target_it),key=lambda s:s['iteration'])
  sim,agent=restore(m,cp)
  for it in range(cp['iteration'],target_it):step_agent(agent)
  assert np.allclose([sim.robot_x,sim.robot_y,sim.robot_angle,sim.path_length],trace[row,[2,3,4,5]],rtol=0,atol=1e-10)
  saved=snapshot(sim,agent,target_it)
  case=f'{e.algorithm}_{e.category}_{e.angle_bin.replace("–","-")}'
  with gzip.open(root/(case+'_state.pkl.gz'),'wb') as f:pickle.dump(saved,f)
  baseline=continuation(sim,agent,target_it)
  assert baseline['rng_digest']==m['rng_digest'] and baseline['raw_m']==m['raw_travel_m']
  geometry=json.loads((path/'geometry.json').read_text());catalog,occ,dt=build_catalog(int(m['layout']),geometry)
  gap=next(g for g in catalog if g['gap_id']==e.gap_id)
  walls=np.load(OUT/geometry['wall_path'])['wall'];trees=np.asarray([[*t[0],t[1]] for t in geometry['trees']],float)
  sim,agent=restore(m,saved)
  ok,cert=candidate_maneuver(dt,np.array([sim.robot_x,sim.robot_y,sim.robot_angle]),np.array(gap['a']),np.array(gap['b']),16.)
  if not ok:
   results.append(dict(case=case,run_id=run_id,category=e.category,algorithm=e.algorithm,angle_bin=e.angle_bin,layout=int(m['layout']),selection_status='not_feasible_at_next_iteration_boundary',replay_exact=True));continue
  # Three repeated stochastic continuations. Replicate zero preserves the exact recorded state;
  # others fork fresh declared RNG seeds at that state for both arms (draw consumption can differ).
  for rep in range(3):
   state=copy.deepcopy(saved)
   if rep:
    seed=900000+int(m['layout'])*100+int(idx%10)*3+rep
    r=random.Random(seed);n=np.random.RandomState(seed)
    state['python_rng']=r.getstate();state['numpy_rng']=n.get_state()
   sim,agent=restore(m,state);a=continuation(sim,agent,target_it)
   sim,agent=restore(m,state);it=target_it;initial=sim.path_length;turns=0;probes=0;reached=False;valid=True;history=[];phase=0
   for k in range(250):
    goal=cert[4:6] if phase==0 else cert[6:8]
    if math.hypot(goal[0]-sim.robot_x,goal[1]-sim.robot_y)<=1.2:
     if phase==0:phase=1;goal=cert[6:8]
     else:reached=True;break
    before=(sim.robot_x,sim.robot_y,sim.robot_angle)
    collision=sim.collision_check();probes+=1;it+=1
    desired=math.degrees(math.atan2(-(goal[1]-sim.robot_y),goal[0]-sim.robot_x))
    diff=(desired-sim.robot_angle+180)%360-180
    if abs(diff)>1.2:
     if diff>0:sim.rotate_left(wp_flag=True)
     else:sim.rotate_right(wp_flag=True)
     turns+=1;action='turn'
    else:
     if collision[0]!='None':break
     sim.move_forward();action='forward'
    after=(sim.robot_x,sim.robot_y,sim.robot_angle)
    da=(after[2]-before[2]+180)%360-180
    n=max(1,int(math.ceil(max(math.hypot(after[0]-before[0],after[1]-before[1])/.25,abs(da)/.5))))
    for j in range(n+1):
     t=j/n
     if footprint_collision(walls,trees,before[0]+(after[0]-before[0])*t,before[1]+(after[1]-before[1])*t,before[2]+da*t,.16):valid=False
    history.append([it,*after,sim.path_length,phase,action])
    if not valid or termination(sim,it):break
   access_cost=(sim.path_length-initial)*.05;access_iterations=it-target_it
   if termination(sim,it):
    reason=termination(sim,it);b=dict(success=reason in ['destination_line','boundary_exit'],termination=reason,path_m=None,raw_m=sim.path_length*.05,iterations=it,rng_digest=rng_digest())
   else:b=continuation(sim,agent,it)
   delta=b['path_m']-a['path_m'] if a['success'] and b['success'] and b['path_m'] is not None else None
   rec=dict(case=case,run_id=run_id,category=e.category,algorithm=e.algorithm,angle_bin=e.angle_bin,layout=int(m['layout']),replicate=rep,selection_status='executed',replay_exact=True,
    start_iteration=target_it,initial_path_m=initial*.05,access_cost_m=access_cost,access_iterations=access_iterations,turn_primitives=turns,probe_calls=probes,portal_reached=reached,physical_access_valid=valid,
    original_success=a['success'],alternative_success=b['success'],original_termination=a['termination'],alternative_termination=b['termination'],original_path_m=a['path_m'],alternative_path_m=b['path_m'],delta_path_m=delta,
    original_raw_m=a['raw_m'],alternative_raw_m=b['raw_m'],identical_final_rng=a['rng_digest']==b['rng_digest'])
   results.append(rec)
   pd.DataFrame(history,columns=['iteration','x','y','angle','path_px','phase','action']).to_csv(root/f'{case}_rep{rep}_access.csv',index=False)
   print(json.dumps(rec),flush=True)
  pd.DataFrame(results).to_csv(OUT/'tables'/'counterfactual.csv',index=False)
 pd.DataFrame(results).to_csv(OUT/'tables'/'counterfactual.csv',index=False)
if __name__=='__main__':main()
