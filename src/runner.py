"""Local evaluation wrapper. Original controller and motion methods are imported unchanged."""
import os
os.environ.setdefault('SDL_VIDEODRIVER','dummy')
os.environ.setdefault('SDL_AUDIODRIVER','dummy')
os.environ.setdefault('MPLBACKEND','Agg')
os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT','1')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import sys, json, math, time, random, hashlib, pickle, gzip, argparse, platform, subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/reruns'
sys.path.insert(0,str(ROOT/'.upstream/simulator'))
import matplotlib.pyplot as plt
import pygame
import maze_generator
from abstract_forest_simulation import RobotSimulation
from forest_pledge import ForestPledgeAgent
from levy_walk import LevyWalkAgent
CONFIG=json.loads((ROOT/'configs/experiment.json').read_text())
COMMIT='ecd1764bcbc4888c280a1c62b4cf1b4c4bb1ab62'
ACTIONS=['collision_check','move_forward','move_backward','rotate_right','rotate_left','recovery_left','recovery_right']
LOG_COLUMNS=['iteration','action','x','y','angle','path_px','agent_state','angle_counter','waypoint','distance_traveled','collision_code']

def atomic_json(path,obj):
    path=Path(path); tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)); tmp.replace(path)

def rng_digest():
    return hashlib.sha256(pickle.dumps((random.getstate(),np.random.get_state()))).hexdigest()

class FastLookupSimulation(RobotSimulation):
    """Only replace a linear grid search by equivalent exact pixel membership."""
    def create_obstacles(self,image):
        a=pygame.surfarray.array3d(image)
        self.lookup={}
        for color,flag,attr in [((0,0,0),0,'obstacles'),((0,0,1),1,'obstacles_pos'),((0,0,2),-1,'obstacles_neg')]:
            xy=np.argwhere(np.all(a==color,axis=2))
            pts=set(map(tuple,xy.tolist())); setattr(self,attr,pts)
            self.lookup.update({p:flag for p in pts})
        return self.obstacles
    def is_obstacle(self,position):
        sign=self.lookup.get((int(position[0]),int(position[1])))
        return [False,0] if sign is None else [True,sign]

def generate_map(layout):
    d=OUT/'geometry'/f'layout_{layout:04d}'; d.mkdir(parents=True,exist_ok=True)
    if (d/'metadata.json').exists(): return d
    random.seed(layout); np.random.seed(layout)
    maze_generator.plot_recursive_lines()
    fig=plt.gcf(); ax=plt.gca(); fig.canvas.draw()
    lines=[]
    for line in ax.lines:
        if line.get_color() in ['w-','w','white']: continue
        if line.get_linewidth()!=5: continue
        pts=np.column_stack([line.get_xdata(),line.get_ydata()])
        pix=ax.transData.transform(pts); pix[:,1]=fig.canvas.get_width_height()[1]-pix[:,1]
        lines.append({'data':pts.tolist(),'pixels':pix.tolist(),'color':line.get_color()})
    fig.savefig(d/'map.png'); plt.close(fig)
    a=np.asarray(Image.open(d/'map.png').convert('RGB'))
    wall=((a[:,:,0]==0)&(a[:,:,1]==0)&(a[:,:,2]<=2))
    np.savez_compressed(d/'walls.npz',wall=wall)
    atomic_json(d/'metadata.json',{'layout':layout,'env_seed':layout,'segments':lines,'axes_pixels':[127.5,120,897.5,890], 'wall_sha256':hashlib.sha256(wall.tobytes()).hexdigest()})
    return d

def make_sim(layout,trial,protocol,original=False):
    d=generate_map(layout)
    noise=100000+2*layout+trial
    random.seed(noise); np.random.seed(noise)
    cls=RobotSimulation if original else FastLookupSimulation
    sim=cls(image_path=str(d/'map.png'),render=False)
    if protocol=='frozen_geometry':
        saved=random.getstate()
        random.seed(200000+layout)
        sim.random_obstacles=[]; sim.generate_standing_trees()
        random.setstate(saved)
    trees=sim.random_obstacles
    wall_hash=json.loads((d/'metadata.json').read_text())['wall_sha256']
    geometry=hashlib.sha256((wall_hash+json.dumps(trees)).encode()).hexdigest()
    return sim,geometry,noise

def snapshot(sim,agent,iteration):
    static={'lookup','obstacles','obstacles_pos','obstacles_neg','walls','grid','grid_pos','grid_neg','clock','win','trajectory'}
    return {'iteration':iteration,'sim':{k:v for k,v in sim.__dict__.items() if k not in static and k not in ACTIONS},
            'agent':{k:v for k,v in agent.__dict__.items() if k!='sim'},'python_rng':random.getstate(),'numpy_rng':np.random.get_state()}

def run_one(task,record=True,original=False,save=True,pace=False,render=False):
    layout,trial,alg,protocol,horizon=task
    run_id=f'{protocol}_e{layout:04d}_t{trial}_{alg}_h{horizon}'
    dest=OUT/'runs'/run_id
    if save and (dest/'metrics.json').exists(): return json.loads((dest/'metrics.json').read_text())
    sim,geometry,noise=make_sim(layout,trial,protocol,original)
    if render:
        sim.render=True; sim.win=pygame.display.set_mode((sim.WIDTH,sim.HEIGHT))
    agent=(ForestPledgeAgent if alg=='forest_pledge' else LevyWalkAgent)(sim)
    step=agent.ForestPledge if alg=='forest_pledge' else agent.LevyWalk
    logs=[]; decisions=[]; checkpoints=[]; it=-1
    def row(code,collision=0):
        return [it,code,sim.robot_x,sim.robot_y,sim.robot_angle,sim.path_length,agent.state,sim.angle_counter,int(sim.waypoint_flag),sim.distance_traveled,collision]
    if record:
        logs.append(row(0))
        for code,name in enumerate(ACTIONS,1):
            method=getattr(sim,name)
            def wrapper(*args,_method=method,_code=code,**kwargs):
                result=_method(*args,**kwargs)
                collision=0 if _code!=1 else {'None':0,'left':1,'right':2,'front':3}[result[0]]
                logs.append(row(_code,collision))
                return result
            setattr(sim,name,wrapper)
    started=time.perf_counter(); reason='iteration_limit'
    for it in range(horizon):
        if record and it%1000==0: checkpoints.append(snapshot(sim,agent,it))
        step()
        if record:
            logs.append(row(8)); decisions.append([agent.state,int(sim.waypoint_flag),sim.angle_counter])
        if render: sim._render()
        if pace: sim.clock.tick(90)
        if sim.robot_y<0: reason='destination_line'; break
        if sim.robot_x<0 or sim.robot_x>sim.WIDTH or sim.robot_y>sim.HEIGHT: reason='boundary_exit'; break
        if sim.get_path_length()>20000: reason='path_cap'; break
        if pace and time.perf_counter()-started>90: reason='wall_clock_timeout'; break
    elapsed=time.perf_counter()-started
    success=reason in ['destination_line','boundary_exit']
    adjust=max(0,int(sim.robot_y)) if reason=='boundary_exit' else 0
    result={'run_id':run_id,'algorithm':alg,'protocol':protocol,'layout':layout,'trial':trial,'env_seed':layout,'noise_seed':noise,
            'tree_seed':(200000+layout if protocol=='frozen_geometry' else noise),'geometry_id':geometry,'commit':COMMIT,
            'horizon_iterations':horizon,'iterations':it+1,'termination':reason,'success':success,
            'raw_travel_px':sim.path_length,'boundary_adjustment_px':adjust,'paper_convention_path_m':(int(sim.path_length)+adjust)*.05 if success else None,
            'raw_travel_m':sim.path_length*.05,'final_x':sim.robot_x,'final_y':sim.robot_y,'final_angle':sim.robot_angle,
            'rng_digest':rng_digest(),'immobilization_events':len(sim.prob_stuck),'wall_seconds':elapsed,'paced':pace,'rendered':render}
    trace=np.asarray(logs,dtype=np.float64) if record else np.asarray(sim.trajectory)
    if save:
        dest.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(dest/'movement.npz',states=trace,columns=np.array(LOG_COLUMNS),decisions=np.asarray(decisions),stuck=np.asarray(sim.prob_stuck))
        with gzip.open(dest/'checkpoints.pkl.gz','wb') as f: pickle.dump(checkpoints,f)
        atomic_json(dest/'geometry.json',{'geometry_id':geometry,'wall_path':str((OUT/'geometry'/f'layout_{layout:04d}'/'walls.npz').relative_to(OUT)),'trees':sim.random_obstacles})
        atomic_json(dest/'metrics.json',result)
    pygame.quit()
    if not save: return result,trace,sim,agent
    return result

def validate():
    checks=[]
    for alg in CONFIG['algorithms']:
      for layout in [0,2,11]:
        task=(layout,0,alg,'coupled_public_init',600)
        a,ta,sa,aa=run_one(task,record=False,original=True,save=False)
        b,tb,sb,ab=run_one(task,record=True,original=True,save=False)
        c,tc,sc,ac=run_one(task,record=True,original=False,save=False)
        keys=['raw_travel_px','final_x','final_y','final_angle','rng_digest','iterations','termination']
        assert all(a[k]==b[k]==c[k] for k in keys),(task,a,b,c)
        assert sa.trajectory==sb.trajectory==sc.trajectory
        assert np.array_equal(tb,tc)
        assert {k:v for k,v in aa.__dict__.items() if k!='sim'}=={k:v for k,v in ab.__dict__.items() if k!='sim'}
        # Sum every movement primitive, not pre-action per-iteration trajectory.
        assert abs(np.linalg.norm(np.diff(tb[:,2:4],axis=0),axis=1).sum()-b['raw_travel_px'])<1e-7
        checks.append({'task':task,'recorder_rng_trajectory_decisions':'identical','lookup_acceleration':'identical','movement_sum':'matches','seconds_fast':c['wall_seconds']})
    atomic_json(OUT/'audit'/'invariance.json',checks)
    print(json.dumps(checks,indent=2),flush=True)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--validate',action='store_true'); ap.add_argument('--maps',type=int,default=0)
    ap.add_argument('--layouts',type=int,default=500); ap.add_argument('--start',type=int,default=0); ap.add_argument('--workers',type=int,default=8)
    ap.add_argument('--protocol',default='both'); ap.add_argument('--horizon',type=int,default=8100); ap.add_argument('--paced',action='store_true'); ap.add_argument('--render',action='store_true')
    args=ap.parse_args()
    if args.validate: validate(); return
    if args.maps:
      for i in range(args.maps): generate_map(i)
      return
    protocols=CONFIG['protocols'] if args.protocol=='both' else [args.protocol]
    # Generate maps before dispatch to ensure shared paths are read-only for workers.
    for i in range(args.start,args.start+args.layouts): generate_map(i)
    tasks=[(i,t,a,p,args.horizon) for p in protocols for i in range(args.start,args.start+args.layouts) for t in range(2) for a in CONFIG['algorithms']]
    manifest=[{'layout':x[0],'trial':x[1],'algorithm':x[2],'protocol':x[3],'horizon':x[4],'env_seed':x[0],'noise_seed':100000+2*x[0]+x[1],'tree_seed':200000+x[0] if x[3]=='frozen_geometry' else 100000+2*x[0]+x[1]} for x in tasks]
    atomic_json(OUT/'audit'/f'manifest_{args.protocol}_{args.start}_{args.layouts}_h{args.horizon}.json',manifest)
    if args.paced:
        for task in tasks: print(json.dumps(run_one(task,pace=True,render=args.render)),flush=True)
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures={pool.submit(run_one,t):t for t in tasks}
        for n,f in enumerate(as_completed(futures),1):
            r=f.result()
            if n%20==0 or n<5: print(f'{n}/{len(tasks)} {r["run_id"]} {r["termination"]} {r["raw_travel_m"]:.2f}m {r["wall_seconds"]:.2f}s',flush=True)
if __name__=='__main__': main()
