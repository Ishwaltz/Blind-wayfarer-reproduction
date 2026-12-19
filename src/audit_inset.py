"""Reconstructed 5 cm inset check on the archived flagged primitive endpoints.

At 0.05 m/pixel, the 8×8 pixel body shrinks to 6×6. Candidate poses come from
the original full-size audit; a smaller footprint cannot overlap at a pose
where the larger footprint was clear. This does not validate swept clearance.
"""
import csv
import json
from pathlib import Path
import numpy as np
from footprint import footprint_collision

ROOT=Path(__file__).resolve().parents[1]

def main():
    source=ROOT/'results/reference/collision';catalog=json.loads((source/'catalog.json').read_text())
    rows=[];walls={}
    for row in catalog:
        layout=row['layout']
        if layout not in walls:walls[layout]=np.load(source/'walls'/f'layout_{layout:04d}.npz')['wall']
        trees=np.array([[t[0][0],t[0][1],t[1]] for t in row['trees']],float)
        poses=np.load(source/(row['run_id']+'.npz'))['poses']
        hit=None
        for x,y,angle in poses:
            if footprint_collision(walls[layout],trees,x,y,angle,-1.):hit=(float(x),float(y),float(angle));break
        rows.append(dict(run_id=row['run_id'],inset_overlap=hit is not None,first_x=None if hit is None else hit[0],first_y=None if hit is None else hit[1],first_angle=None if hit is None else hit[2]))
    out=ROOT/'results/reproduced';out.mkdir(parents=True,exist_ok=True)
    with (out/'inset_collision_audit.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    count=sum(r['inset_overlap'] for r in rows)
    result=dict(original_flagged_runs=len(catalog),inset_overlap_runs=count,reported_count=103,matched=count==103,
        analysis='Reconstructed endpoint test using the archived full-footprint intersection function with padding=-1 pixel.')
    (out/'inset_collision_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result))
    if not result['matched']:raise AssertionError('Inset-footprint count differs from report; see saved verification.')

if __name__=='__main__':main()
