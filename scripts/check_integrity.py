"""Check accounting, future-data isolation, official validator and source hashes."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from main import load_tables, validate_output
from data_pipeline import observed_panel
from vendor.reference_challenge import validate_predictions
import pandas as pd


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--predictions',type=Path)
    parser.add_argument('--output',type=Path,default=ROOT/'validation/integrity.json')
    args=parser.parse_args()
    tables=load_tables(args.data_dir,json.loads((ROOT/'submission-contract.json').read_text()))
    panel=observed_panel(tables,'2025-12')
    dec=panel[panel.calendar_month.eq('2025-12-01')]
    assert int(panel.groupby(['cohort_month','channel','primary_need']).n_acquired.first().sum())==5703
    assert int(dec.n_retained.sum())==3007
    assert round(dec.contribution.sum())==99473
    # Poison all after-origin economic outcomes and prove reconstructed inputs do not change.
    altered={k:v.copy(deep=True) for k,v in tables.items()}
    cutoff=pd.Timestamp('2025-07-01',tz='UTC')
    future=pd.to_datetime(altered['transactions'].occurred_at,utc=True,format='mixed')>=cutoff
    for col in ['gross_amount','discount_amount','refund_amount','variable_cost']:
        altered['transactions'].loc[future,col]=987654321.
    future_period=pd.to_datetime(altered['subscription_periods'].renewal_due_at,utc=True,format='mixed')>=cutoff
    altered['subscription_periods'].loc[future_period,'renewal_outcome']='paid'
    pd.testing.assert_frame_equal(observed_panel(tables,'2025-06'),observed_panel(altered,'2025-06'))
    result={'observed_customers':5703,'december_retained':int(dec.n_retained.sum()),
            'december_contribution':float(dec.contribution.sum()),'future_outcome_poisoning_test':'passed'}
    if args.predictions:
        pred=pd.read_csv(args.predictions); grid=pd.read_csv(ROOT/'prediction_grid.csv')
        validate_output(pred,grid)
        validate_predictions(pred,grid)
        result.update(official_validator='passed',rows=len(pred),prediction_sha256=hashlib.sha256(args.predictions.read_bytes()).hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
