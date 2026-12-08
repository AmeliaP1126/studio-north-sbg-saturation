"""Optional preparation only. Prediction itself never uses the network."""
import argparse
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT=Path(__file__).resolve().parents[1]


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--destination',type=Path,default=Path('data'))
    args=p.parse_args()
    provenance=json.loads((ROOT/'provenance.json').read_text())
    base='https://raw.githubusercontent.com/longxiutian/customer-economics-lab/'+provenance['upstream_commit']+'/'
    for relative, expected in provenance['public_input_hashes'].items():
        target=args.destination/relative.removeprefix('data/') if relative.startswith('data/') else args.destination/'reference'/relative
        if target.exists():
            body=target.read_bytes()
        else:
            request=urllib.request.Request(base+relative,headers={'User-Agent':'Studio-North-FAQ8'})
            with urllib.request.urlopen(request,timeout=60) as response:body=response.read()
        if hashlib.sha256(body).hexdigest()!=expected:
            raise ValueError('Hash mismatch; preserve existing files and investigate: '+relative)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.write_bytes(body)
        print(str(target))


if __name__=='__main__':main()
