"""Original sBG retention with an asymptotically flat Gamma revenue age effect."""
import numpy as np
import pandas as pd
from vendor import reference_model as reference


def fit_revenue(panel, seed):
    import jax
    import jax.numpy as jnp
    import numpyro
    import numpyro.distributions as dist
    from numpyro.infer import MCMC, NUTS
    from numpyro.diagnostics import summary
    numpyro.enable_x64()
    r=panel[(panel.n_retained>0)&(panel.gross_payment_revenue>0)]
    x=reference._features(r)
    age=r.age_month.to_numpy(float)
    alive=r.n_retained.to_numpy(float)
    gross=r.gross_payment_revenue.to_numpy(float)/100

    def specification():
        beta=numpyro.sample('revenue_beta',dist.Normal(jnp.array([-.5,.1,0.,0.,0.,0.]),.8).to_event(1))
        shape=numpyro.sample('revenue_shape',dist.LogNormal(jnp.log(4.),.8))
        tau=numpyro.sample('age_tau',dist.LogNormal(jnp.log(12.),.7))
        design=jnp.asarray(x).at[:,1].set(-jnp.expm1(-jnp.asarray(age)/tau))
        mean=jnp.exp(design@beta)
        numpyro.sample('revenue',dist.Gamma(jnp.asarray(alive)*shape,shape/mean),obs=jnp.asarray(gross))

    initial_x=x.copy()
    initial_x[:,1]=-np.expm1(-age/12)
    beta_initial=np.linalg.lstsq(initial_x,np.log(gross/alive),rcond=None)[0]
    initial={'revenue_beta':jnp.asarray(beta_initial),'revenue_shape':jnp.asarray(4.),'age_tau':jnp.asarray(12.)}
    sampler=MCMC(NUTS(specification,target_accept_prob=.95,
                     init_strategy=reference._dispersed_initial_strategy(initial)),
                 num_warmup=1000,num_samples=1000,num_chains=4,
                 chain_method='sequential',progress_bar=False)
    sampler.run(jax.random.PRNGKey(seed))
    chained={k:np.asarray(v) for k,v in sampler.get_samples(group_by_chain=True).items()}
    stats=summary(chained)
    diagnostic={'max_r_hat':max(float(np.max(s['r_hat'])) for s in stats.values()),
                'min_ess':min(float(np.min(s['n_eff'])) for s in stats.values()),
                'divergences':int(np.asarray(sampler.get_extra_fields()['diverging']).sum()),
                'chains':4,'warmup_per_chain':1000,'samples_per_chain':1000}
    if diagnostic['max_r_hat']>1.05 or diagnostic['min_ess']<100 or diagnostic['divergences']:
        raise RuntimeError('Saturating revenue MCMC diagnostics failed: '+str(diagnostic))
    flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in chained.items()}
    if any(not np.isfinite(v).all() for v in flat.values()):
        raise RuntimeError('Nonfinite revenue posterior')
    diagnostic['tau_p05_median_p95']=np.quantile(flat['age_tau'],[.05,.5,.95]).tolist()
    indices=np.linspace(0,3999,400,dtype=int)
    return {k:v[indices] for k,v in flat.items()},diagnostic


def forecast(panel, grid, retention_draws, revenue_draws, *, margin_model=None):
    from smooth_margin import SmoothMargin
    if margin_model is None:
        margin_model=SmoothMargin(panel)
    result=grid.sort_values(reference.KEYS+['age_month']).reset_index(drop=True).copy()
    for key,g in result.groupby(reference.KEYS,sort=True):
        history=panel[(panel.cohort_month==key[0])&(panel.channel==key[1])&(panel.primary_need==key[2])]
        last=history.iloc[-1]
        ages=g.age_month.astype(int).tolist()
        if ages!=list(range(int(last.age_month)+1,int(last.age_month)+1+len(ages))):
            raise ValueError('Forecast ages must continue from the observation origin')
        if not (g.n_acquired==last.n_acquired).all() or not (g.origin_retained==last.n_retained).all():
            raise ValueError('Grid exposures differ from observed history')
        retained,_=reference._future(retention_draws,last,ages,float(last.n_retained))
        expected_count=retained.mean(axis=0)
        rows=pd.DataFrame([{**last.to_dict(),'age_month':a} for a in ages])
        x=reference._features(rows)
        x[:,1]=0
        eta=revenue_draws['revenue_beta']@x.T
        eta+=revenue_draws['revenue_beta'][:,1,None]*(-np.expm1(-np.asarray(ages)[None,:]/revenue_draws['age_tau'][:,None]))
        arpu=(100*np.exp(eta)).mean(axis=0)
        net_ratio,_=reference._economic_ratios(panel,last,ages)
        contribution_ratio=margin_model.predict(last.channel,last.primary_need,ages)
        if (net_ratio<0).any() or (contribution_ratio<0).any() or (contribution_ratio>net_ratio).any():
            raise ValueError('Unsupported economic ratios; no silent clipping')
        result.loc[g.index,'predicted_retained']=expected_count
        result.loc[g.index,'predicted_net_revenue']=expected_count*arpu*net_ratio
        result.loc[g.index,'predicted_contribution']=expected_count*arpu*contribution_ratio
    return result
