"""Reproduce both 12-month historical comparisons using observed-only inputs."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from runtime_limits import configure
configure()
import numpy as np,pandas as pd
from main import load_tables
from data_pipeline import observed_panel,historical_grid
from sbg_saturation import fit_revenue,forecast
from vendor import reference_model as reference
from vendor.reference_challenge import score_predictions


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--data-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args=parser.parse_args()
    if args.output_dir.exists():raise ValueError('Use a new output directory; preserve earlier experiments')
    args.output_dir.mkdir(parents=True)
    tables=load_tables(args.data_dir,json.loads((ROOT/'submission-contract.json').read_text()))
    full=observed_panel(tables,'2025-12');scores=[]
    for origin in ['2024-09','2024-12']:
        panel=observed_panel(tables,origin)
        grid=historical_grid(panel,12).sort_values(reference.KEYS+['age_month']).reset_index(drop=True)
        truth=grid.merge(full,on=reference.KEYS+['calendar_month','age_month','n_acquired'],validate='one_to_one')
        print('Fit origin '+origin,flush=True)
        draws,diagnostic=reference._posterior(reference._validate(panel),20261216,3000)
        if diagnostic['max_r_hat']>1.05 or diagnostic['min_ess']<100 or diagnostic['divergences']:
            raise RuntimeError('Reference MCMC diagnostics failed')
        revenue,revenue_diagnostic=fit_revenue(panel,20261216)
        candidate=forecast(panel,grid,draws,revenue)
        baseline=grid.copy()
        for key,g in grid.groupby(reference.KEYS):
            last=panel[(panel.cohort_month==key[0])&(panel.channel==key[1])&(panel.primary_need==key[2])].iloc[-1]
            ages=g.age_month.astype(int).tolist()
            counts,gross=reference._future(draws,last,ages,float(last.n_retained))
            nr,cr=reference._economic_ratios(panel,last,ages)
            baseline.loc[g.index,'predicted_retained']=counts.mean(axis=0)
            baseline.loc[g.index,'predicted_net_revenue']=gross.mean(axis=0)*nr
            baseline.loc[g.index,'predicted_contribution']=gross.mean(axis=0)*cr
        assert np.array_equal(candidate.predicted_retained,baseline.predicted_retained)
        for name,pred in [('baseline',baseline),('saturation',candidate)]:
            pred.to_csv(args.output_dir/f'{origin}-{name}.csv',index=False)
            for label,lo,hi in [('all',1,100),('age1-5',1,5),('age6-11',6,11),('age12-17',12,17),('age18plus',18,100)]:
                filt=lambda df:df[df.age_month.between(lo,hi)]
                scores.append(dict(origin=origin,model=name,slice=label,**score_predictions(filt(pred),filt(truth),filt(grid))))
            for recent in [3,6]:
                selected=sorted(grid.cohort_month.unique())[-recent:]
                filt=lambda df:df[df.cohort_month.isin(selected)]
                scores.append(dict(origin=origin,model=name,slice=f'recent{recent}',**score_predictions(filt(pred),filt(truth),filt(grid))))
        diagnostic.pop('parameter_summary',None)
        (args.output_dir/f'{origin}-diagnostics.json').write_text(json.dumps({'reference':diagnostic,'revenue':revenue_diagnostic},indent=2))
    pd.DataFrame(scores).to_csv(args.output_dir/'scores.csv',index=False)
    print(pd.DataFrame(scores)[['origin','model','slice','contribution_wape']].to_string(index=False))


if __name__=='__main__':main()
