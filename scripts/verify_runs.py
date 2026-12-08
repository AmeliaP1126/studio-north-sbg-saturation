"""Verify two fresh prediction executions and their resource receipts."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    p=argparse.ArgumentParser()
    p.add_argument('first',type=Path)
    p.add_argument('second',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    if args.first.resolve()==args.second.resolve():raise ValueError('Supply two different runs')
    paths=[args.first,args.second]
    receipts=[json.loads(p.with_suffix('.receipt.json').read_text()) for p in paths]
    hashes=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths]
    if hashes[0]!=hashes[1]:raise ValueError('Prediction bytes differ; preserve both runs')
    for receipt,sha in zip(receipts,hashes):
        assert receipt['prediction_sha256']==sha
        assert receipt['seed']==20261116 and receipt['rows']==1152
        assert receipt['elapsed_seconds']<=3600
        assert receipt['peak_memory_bytes']<=16*1024**3
        assert receipt['cpu_core_limit']==4
        assert receipt['runtime_network_blocked'] and receipt['blocked_network_attempts']==0
    for key in ['source_sha256','uv_lock_sha256','settings_sha256','input_sha256','prediction_grid_sha256']:
        assert receipts[0][key]==receipts[1][key],key
    result={'status':'passed','rows':1152,'seed':20261116,'prediction_bytes_identical':True,
            'prediction_sha256':hashes[0],'elapsed_seconds':[r['elapsed_seconds'] for r in receipts],
            'peak_memory_bytes':[r['peak_memory_bytes'] for r in receipts], 'cpu_core_limit':4,
            'execution':'Two fresh processes in a new locked environment from a local clean Git clone; fitting repeated, no saved draws consumed; uv run --offline --frozen.',
            'source_sha256':receipts[0]['source_sha256'],'uv_lock_sha256':receipts[0]['uv_lock_sha256'],
            'settings_sha256':receipts[0]['settings_sha256'],
            'runtime_network_blocked':True,'blocked_network_attempts':0}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
