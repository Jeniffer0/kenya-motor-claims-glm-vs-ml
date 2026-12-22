"""Numerical checks of the exposure treatment before use (Appendix E)."""
import numpy as np, pandas as pd, sklearn, xgboost as xgb, statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
rng=np.random.default_rng(1); n=2000
x=rng.normal(size=(n,2)); v=rng.integers(100,50000,n).astype(float)
lam=np.exp(-2+0.4*x[:,0]-0.3*x[:,1]); y=rng.poisson(v*lam).astype(float)
# 1) XGBoost with base_margin vs Poisson GLM: a depth-1 stump model with many rounds is not a GLM,
#    so the check uses gblinear, which fits the same log-linear Poisson model.
m=xgb.XGBRegressor(objective='count:poisson',booster='gblinear',n_estimators=3000,learning_rate=0.5,reg_lambda=0,reg_alpha=0)
m.fit(x,y,base_margin=np.log(v))
g=sm.GLM(y,sm.add_constant(x),family=sm.families.Poisson(),offset=np.log(v)).fit()
pm=m.predict(x,base_margin=np.log(v)); pg=g.predict(sm.add_constant(x),offset=np.log(v))
print('xgboost',xgb.__version__,'max rel diff XGB(gblinear)+base_margin vs Poisson GLM: %.2e'%np.max(np.abs(pm/pg-1)))
# also: omitting base_margin at prediction changes predictions (shows it must be supplied)
print('  mean ratio pred without/with base_margin: %.4f'%np.mean(m.predict(x)/pm))
# 2) scikit-learn Poisson criterion with exposure weights: leaf value = sum(y)/sum(v)
t=DecisionTreeRegressor(criterion='poisson',max_depth=2,min_samples_leaf=50).fit(x,y/v,sample_weight=v)
leaf=t.apply(x); err=max(abs(t.predict(x[leaf==l])[0]-y[leaf==l].sum()/v[leaf==l].sum()) for l in np.unique(leaf))
print('sklearn',sklearn.__version__,'max |leaf value - sum(claims)/sum(vehicles)|: %.2e'%err)
r=RandomForestRegressor(n_estimators=5,criterion='poisson',random_state=0).fit(x,y/v,sample_weight=v); print('  RandomForestRegressor(criterion="poisson") accepted')
