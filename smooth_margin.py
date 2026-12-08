"""Prespecified smooth renewal contribution/gross ratios and constant tails."""
import numpy as np
from scipy.special import expit, logit
from scipy.optimize import minimize


class SmoothMargin:
    def __init__(self, panel):
        self.curves={}
        self.diagnostics=[]
        for segment,group in panel.groupby(['channel','primary_need'],sort=True):
            observed=group[group.age_month>=1].groupby('age_month')[['gross_payment_revenue','contribution']].sum()
            observed=observed[observed.gross_payment_revenue>0]
            if observed.empty or not np.array_equal(observed.index,np.arange(1,int(observed.index.max())+1)):
                raise ValueError('Need consecutive observed renewal ages in every segment')
            ratios=(observed.contribution/observed.gross_payment_revenue).to_numpy()
            if ((ratios<=0)|(ratios>=1)).any():
                raise ValueError('Unsupported observed contribution ratios; no clipping')
            weights=observed.gross_payment_revenue.to_numpy()/100
            pooled=float(observed.contribution.sum()/observed.gross_payment_revenue.sum())
            center=logit(pooled);length=len(observed)
            differences=np.diff(np.eye(length),n=2,axis=0)
            penalty=100.*differences.T@differences+.1*np.eye(length)
            def objective(b):
                return np.sum(weights*(np.logaddexp(0,b)-ratios*b))+50*np.sum((differences@b)**2)+.05*np.sum((b-center)**2)
            def gradient(b):
                return weights*(expit(b)-ratios)+penalty@b-.1*center
            def hessian(b):
                q=expit(b)
                return np.diag(weights*q*(1-q))+penalty
            result=minimize(objective,np.full(length,center),jac=gradient,hess=hessian,
                            method='trust-exact',options={'gtol':1e-8,'maxiter':500})
            maximum_gradient=float(np.max(abs(gradient(result.x))))
            if not np.isfinite(result.x).all() or maximum_gradient>1e-6:
                raise RuntimeError('Contribution curve fit failed: '+str(result.message))
            self.curves[segment]=expit(result.x)
            self.diagnostics.append({'channel':segment[0],'primary_need':segment[1],
                                     'max_observed_renewal_age':length,
                                     'maximum_gradient':maximum_gradient,
                                     'converged':True})

    def predict(self, channel, primary_need, ages):
        ages=np.asarray(ages,dtype=int)
        if (ages<1).any():raise ValueError('Renewal forecasts must have positive age')
        fitted=self.curves[(channel,primary_need)]
        return fitted[np.minimum(ages,len(fitted))-1]
