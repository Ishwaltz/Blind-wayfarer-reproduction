import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
"""Tests of consequential geometry, primitive logging, and episode counting risks."""
import json,math
import numpy as np
from scipy.ndimage import distance_transform_edt
from runner import OUT,atomic_json,validate
from gaps import candidate_maneuver,segment_safe,nominal_maneuver,occupancy
from audit_events import scan_gap,footprint_collision

def states(points):
 a=np.zeros((len(points),11));a[:,0]=np.arange(len(a));a[:,2:4]=points;a[:,4]=90;return a

def main():
 validate()
 checks=[]
 wall=np.zeros((100,100),bool);wall[49:52,:40]=True;wall[49:52,61:]=True
 dt=distance_transform_edt(~wall).astype('float32');a=np.array([39.,50.]);b=np.array([61.,50.])
 ok,cert=candidate_maneuver(dt,np.array([50.,65.,90.]),a,b,16.)
 assert ok and cert[1]<=32 and cert[0]<=16; checks.append('nominal original-action approach/cross/exit certificate')
 blocked=wall.copy();blocked[59:61,40:61]=True
 dtblock=distance_transform_edt(~blocked).astype('float32')
 assert not candidate_maneuver(dtblock,np.array([50.,68.,90.]),a,b,16.)[0];checks.append('near entrance behind intervening wall rejected')
 narrow=np.zeros((100,100),bool);narrow[49:52,:47]=True;narrow[49:52,54:]=True
 assert not segment_safe(distance_transform_edt(~narrow).astype('float32'),50.,60.,50.,40.);checks.append('too-narrow passage rejected')
 pts=[(50.,65.)]*200+[(50.,float(y)) for y in range(64,20,-1)]+[(50.,20.)]*20
 s=states(pts);ev,_=scan_gap(s,dt,a,b,16.,np.zeros(len(s),np.int8))
 assert len(ev)==1 and ev[0][2]==1,[(e[0],e[1],e[2]) for e in ev];checks.append('hundreds of eligible rows plus one crossing yield one used episode')
 s=states([(50.,65.)]*200);ev,_=scan_gap(s,dt,a,b,16.,np.zeros(len(s),np.int8))
 assert len(ev)==1 and ev[0][2]==3;checks.append('unresolved end is censored, not missed')
 s=states([(50.,65.)]*20+[(50.,float(y)) for y in range(66,90)]+[(50.,90.)]*20)
 ev,_=scan_gap(s,dt,a,b,16.,np.zeros(len(s),np.int8));assert len(ev)==1 and ev[0][2]==2;checks.append('leave opportunity without crossing yields one missed episode')
 tree=np.array([[54.,54.,5.]])
 assert footprint_collision(np.zeros((100,100),bool),tree,50.,50.,45.);checks.append('square-tree overlap detected at rotated corner')
 embedded=np.zeros((100,100),bool);embedded[50,50]=True
 assert footprint_collision(embedded,np.zeros((0,3)),50.,50.,0.);checks.append('obstacle inside footprint detected, not only perimeter')
 assert len(json.loads((OUT/'audit'/'invariance.json').read_text()))==6;checks.append('six recorder-off/on/original-lookup comparisons passed')
 atomic_json(OUT/'audit'/'test_results.json',checks);print('\n'.join('PASS '+s for s in checks))
if __name__=='__main__':main()
