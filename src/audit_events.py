"""Offline pass over saved baseline logs; no simulator/controller feedback."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import argparse,json,math
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor,as_completed
import numpy as np
import pandas as pd
from numba import njit
from runner import OUT,CONFIG,atomic_json
from gaps import build_catalog,candidate_maneuver,crossing_rows,BODY_RADIUS,clearance_at

@njit(cache=True)
def footprint_collision(wall,trees,x,y,angle,padding=0.):
    c=math.cos(math.radians(angle));s=math.sin(math.radians(angle));half=4.+padding
    extent=half*(abs(c)+abs(s))
    xmin=max(0,int(math.floor(x-extent-1)));xmax=min(999,int(math.ceil(x+extent)))
    ymin=max(0,int(math.floor(y-extent-1)));ymax=min(999,int(math.ceil(y+extent)))
    bound=half+.5*(abs(c)+abs(s))
    for iy in range(ymin,ymax+1):
      for ix in range(xmin,xmax+1):
       if wall[iy,ix]:
        dx=ix+.5-x;dy=iy+.5-y
        if abs(dx)<=extent+.5 and abs(dy)<=extent+.5 and abs(dx*c-dy*s)<=bound and abs(dx*s+dy*c)<=bound:return True
    for j in range(len(trees)):
      dx=trees[j,0]-x;dy=trees[j,1]-y
      qx=max(abs(dx*c-dy*s)-half,0.);qy=max(abs(dx*s+dy*c)-half,0.)
      if qx*qx+qy*qy<trees[j,2]**2:return True
    return False

@njit(cache=True)
def invalid_motion(states,wall,trees,dt):
    invalid=np.zeros(len(states),np.int8)
    for i in range(len(states)):
      x,y,a=states[i,2],states[i,3],states[i,4]
      if clearance_at(dt,x,y)>10:continue
      if footprint_collision(wall,trees,x,y,a):invalid[i]=1;continue
      if i==0:continue
      ox,oy,oa=states[i-1,2],states[i-1,3],states[i-1,4]
      dist=math.hypot(x-ox,y-oy);da=(a-oa+180)%360-180
      # Swept-square check, sampled ≤0.25px/0.5deg; 0.16px inflation covers between samples.
      steps=max(1,int(math.ceil(max(dist/.25,abs(da)/.5))))
      for k in range(steps+1):
        t=k/steps
        if footprint_collision(wall,trees,ox+(x-ox)*t,oy+(y-oy)*t,oa+da*t,.16):invalid[i]=1;break
    return invalid

@njit(cache=True)
def scan_gap(states,dt,a,b,radius,invalid):
    crosses=crossing_rows(states,a,b)
    # Episode records: start row,end row,status(1used,2missed,3censored,4ambiguous), first certificate, crossing row.
    episodes=[];active=False;last_valid=-1;start=0;bad=False;used=False;crossrow=-1;first=np.zeros(12)
    vx,vy=b[0]-a[0],b[1]-a[1];L=math.hypot(vx,vy);ux,uy=vx/L,vy/L
    for i in range(len(states)):
      x,y=states[i,2],states[i,3]
      if active:
        if invalid[i] and not used:bad=True
        if crosses[i] and not used:
          used=True;crossrow=i
      s=(x-a[0])*ux+(y-a[1])*uy;d=(x-a[0])*(-uy)+(y-a[1])*ux
      allowed=radius+4 if active else radius
      near=(-allowed<=s<=L+allowed and abs(d)<=allowed+8)
      ok=False;cert=np.zeros(12)
      if near:
        ok,cert=candidate_maneuver(dt,states[i,2:5],a,b,allowed)
      if ok:
        if not active:
          start=i;first=cert;active=True;bad=False;used=False;crossrow=-1
        last_valid=i
      elif active and states[i,0]-states[last_valid,0]>=10:
        episodes.append((start,i,4 if bad else (1 if used else 2),first.copy(),crossrow));active=False;last_valid=-1
    if active:episodes.append((start,len(states)-1,4 if bad else (1 if used else 3),first.copy(),crossrow))
    return episodes,crosses

def process_run(path):
    path=Path(path);target=path/'gap_audit.json'
    if target.exists():
      cached=json.loads(target.read_text())
      if cached.get('version')==3:return cached['summary']
    metrics=json.loads((path/'metrics.json').read_text());geometry=json.loads((path/'geometry.json').read_text())
    states=np.load(path/'movement.npz')['states']
    catalog,occ,dt=build_catalog(metrics['layout'],geometry)
    walls=np.load(OUT/geometry['wall_path'])['wall']
    trees=np.asarray([[*t[0],t[1]] for t in geometry['trees']],dtype=float)
    invalid=invalid_motion(states,walls,trees,dt)
    events=[];unique=[]
    for gap in catalog:
      if not gap['certified'] or gap['category'] in ['map_edge','artificial_start']:continue
      a,b=np.array(gap['a']),np.array(gap['b'])
      for radius in [8,16,24]:
        episodes,crosses=scan_gap(states,dt,a,b,float(radius),invalid)
        gap_events=[]
        for episode,(start,end,status,cert,crossrow) in enumerate(episodes):
          first=states[start];bearing=(math.degrees(math.atan2(-(cert[5]-first[3]),cert[4]-first[2]))-90+180)%360-180
          absolute=abs(bearing);binid=min(3,int(absolute//30)) if absolute<90 else 3
          status_name={1:'used',2:'missed',3:'censored',4:'ambiguous_geometry'}[status]
          ev={'run_id':metrics['run_id'],'algorithm':metrics['algorithm'],'protocol':metrics['protocol'],'layout':metrics['layout'],'trial':metrics['trial'],'commit':metrics['commit'],
          'env_seed':metrics['env_seed'],'noise_seed':metrics['noise_seed'],'tree_seed':metrics['tree_seed'],'geometry_id':metrics['geometry_id'],
          'gap_id':gap['gap_id'],'encounter_id':f'{gap["gap_id"]}_r{radius}_ep{episode:03d}','category':gap['category'],'classification_reason':gap['reason'],
          'radius_px':radius,'radius_m':radius*.05,'clearance_px':float(cert[9]),'portal_a':gap['a'],'portal_b':gap['b'],
          'entrance_x':float(cert[4]),'entrance_y':float(cert[5]),'exit_x':float(cert[6]),'exit_y':float(cert[7]),
          'start_row':int(start),'end_row':int(end),'start_iteration':int(first[0]),'end_iteration':int(states[end,0]),'rover_x':float(first[2]),'rover_y':float(first[3]),'rover_angle':float(first[4]),
          'euclidean_entrance_px':float(cert[0]),'approach_travel_px':float(cert[1]),'maneuver_travel_px':float(cert[2]),'maneuver_turn_2deg_count':int(cert[3]),'local_feasible':True,
          'signed_bearing_deg':bearing,'absolute_bearing_deg':absolute,'angle_bin':['0–30','30–60','60–90','90–180'][binid],
          'crossing_heading_deg':math.degrees(math.atan2(-(cert[7]-cert[5]),cert[6]-cert[4]))%360,'crossing_goal_progress_px':float(cert[5]-cert[7]),
          'status':status_name,'later_use':bool(np.any(crosses[end+1:])), 'termination':metrics['termination'],'crossing_row':int(crossrow)}
          events.append(ev);gap_events.append(ev)
        if gap_events:
          for e in gap_events:
            e['later_use']=any(other['status']=='used' and other['crossing_row']>e['end_row'] for other in gap_events)
          resolved=[e for e in gap_events if e['status'] in ['used','missed']]
          chosen=resolved[0] if resolved else gap_events[0]
          unique.append({**chosen,'episodes':len(gap_events),'first_resolved':bool(resolved),'ever_used':any(e['status']=='used' for e in gap_events),
              'any_censored':any(e['status']=='censored' for e in gap_events),'any_ambiguous':any(e['status']=='ambiguous_geometry' for e in gap_events),
              'initially_missed_used_later':bool(resolved and resolved[0]['status']=='missed' and any(e['status']=='used' for e in gap_events)),
              'never_used':not any(e['status']=='used' for e in gap_events)})
    idx=np.where(states[:,0]<=999)[0]
    early=states[idx[-1]] if len(idx) else states[0]
    summary={'run_id':metrics['run_id'],'layout':metrics['layout'],'invalid_footprint_rows':int(invalid.sum()),'logged_rows':len(states),
       'early_travel_m':float(early[5]*.05),'early_y':float(early[3]),'early_angle':float(early[4]),'early_complete':metrics['iterations']>1000,
       'subsequent_travel_m':float((metrics['raw_travel_px']-early[5])*.05),
       'subsequent_excess_m':float((metrics['raw_travel_px']-early[5]+metrics['boundary_adjustment_px']-max(0,early[3]))*.05) if metrics['success'] and metrics['iterations']>1000 else None,
       'wall_pixels':int(walls.sum()),'eligible_unique_primary':sum(e['radius_px']==16 for e in unique), 'events':len(events)}
    np.savez_compressed(path/'physical_validation.npz',invalid_rows=invalid)
    atomic_json(target,{'version':3,'summary':summary,'gaps':catalog,'events':events,'unique':unique})
    return summary

def consolidate(paths):
    metrics=[];summaries=[];gaps={};events=[];uni=[]
    for path in paths:
      if not (path/'gap_audit.json').exists():continue
      m=json.loads((path/'metrics.json').read_text());d=json.loads((path/'gap_audit.json').read_text())
      metrics.append(m);summaries.append(d['summary']);events+=d['events'];uni+=d['unique']
      for g in d['gaps']:gaps[g['gap_id']]=g
    pd.DataFrame(metrics).merge(pd.DataFrame(summaries),on=['run_id','layout']).to_csv(OUT/'tables'/'runs.csv',index=False)
    pd.DataFrame(events).to_csv(OUT/'tables'/'encounters.csv',index=False)
    pd.DataFrame(uni).to_csv(OUT/'tables'/'unique_gaps.csv',index=False)
    pd.DataFrame(gaps.values()).to_csv(OUT/'tables'/'gaps.csv',index=False)
    print(f'Saved {len(metrics)} runs, {len(gaps)} physical portal records, {len(events)} encounter records, {len(uni)} unique run/gap/radius records.',flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workers',type=int,default=8);ap.add_argument('--limit',type=int);ap.add_argument('--consolidate',action='store_true');args=ap.parse_args()
    paths=sorted(p.parent for p in (OUT/'runs').glob('*_h8100/metrics.json'))
    if args.limit:paths=paths[:args.limit]
    if not args.consolidate:
      with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(process_run,p) for p in paths]
        for n,f in enumerate(as_completed(futures),1):
          r=f.result()
          if n%50==0 or n<5:print(f'{n}/{len(paths)} {r["run_id"]} {r["events"]} events',flush=True)
    consolidate(paths)
if __name__=='__main__':main()
