"""Replay the original reproduction protocols on the frozen saved forests."""
import argparse
import csv
import json
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))
from upstream import ensure_upstream

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    mode=parser.add_mutually_exclusive_group(required=True);mode.add_argument('--quick',action='store_true');mode.add_argument('--full',action='store_true')
    parser.add_argument('--workers',type=int,default=4);args=parser.parse_args()
    ensure_upstream()
    from runner import run_one,OUT,CONFIG,atomic_json
    for folder in ['runs','geometry','audit','tables','figures','followup_gap_cost']:(OUT/folder).mkdir(parents=True,exist_ok=True)
    if args.quick:
        shutil.copytree(ROOT/'data/demo/geometry',OUT/'geometry',dirs_exist_ok=True)
    required=[0,2,11] if args.quick else range(500)
    if any(not (OUT/'geometry'/f'layout_{i:04d}'/'metadata.json').exists() for i in required):
        raise SystemExit('Download the saved environments first: python download_assets.py')
    reference={r['run_id']:r for r in csv.DictReader((ROOT/'results/reference/tables/runs.csv').open())}
    tasks=[(i,t,a,p,8100) for i in required for t in ([0] if args.quick else [0,1]) for a in CONFIG['algorithms'] for p in CONFIG['protocols']]
    records=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(run_one,tasks):
            saved=reference[result['run_id']]
            for field in ['termination','iterations','raw_travel_px','final_x','final_y','final_angle']:
                value=result[field];expected=saved[field]
                assert (value==expected if isinstance(value,str) else abs(value-float(expected))<1e-9),(result['run_id'],field,value,expected)
            records.append(result)
    atomic_json(OUT/'verification.json',{'exact_saved_replays':len(records),'full_training_rerun':False,'records':records})
    if args.full:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(run_one,[(i,t,a,'frozen_geometry',16200) for i in range(500) for t in [0,1] for a in CONFIG['algorithms']]))
        import subprocess
        # Follow the archived order: collision/gap audit, aggregation, then gap continuations.
        for script in ['audit_events.py','analyze.py','counterfactual.py']:
            subprocess.run([sys.executable,str(ROOT/'src'/script)],check=True)
        shutil.copyfile(ROOT/'results/reference/followup_gap_cost/design.json',OUT/'followup_gap_cost/design.json')
        for script in ['followup_cost.py','followup_summary.py']:
            subprocess.run([sys.executable,str(ROOT/'src'/script)],check=True)
    print(f'{len(records)} baseline runs matched the archived original outputs.')

if __name__=='__main__':main()
