"""Model definitions for Exercise A. Every model exposes fit(df) and predict(df).
Frequency models predict expected claim counts; amount models predict the expected
average claim amount (KES)."""
import numpy as np, pandas as pd, warnings
from scipy.optimize import minimize
from scipy.special import gammaln
import statsmodels.api as sm
from sklearn.ensemble import RandomForestRegressor
import xgboost as xgb
from glum import GeneralizedLinearRegressor
warnings.filterwarnings('ignore')

TYPES = ['Death', 'Personal Injuries', 'Accidental Damage', 'Fire', 'Theft', 'Property Damage', 'Own Damage', 'Other']
CONT = ['year_c', 'log_size', 'share_private', 'share_commercial', 'log_si_pv']
SEED = 20261221

def design(df, use_year=True, use_si=True, stats=None, dummies=True):
    d = pd.DataFrame(index=df.index)
    for t in TYPES[1:] if dummies else TYPES:
        d['ct_' + t] = (df.claim_type.astype(str) == t).astype(float)
    d['year_c'] = df.year - 2023.0
    for c in ['log_size', 'share_private', 'share_commercial', 'log_si_pv']:
        d[c] = df[c].astype(float)
    if not use_year: d = d.drop(columns='year_c')
    if not use_si: d = d.drop(columns='log_si_pv')
    cont = [c for c in CONT if c in d]
    if stats is None:
        stats = {}
        if 'log_si_pv' in d:
            # data-quality check on sum insured per vehicle: cap at Tukey's fences (log scale),
            # computed on the training data only
            q1, q3 = d.log_si_pv.quantile([0.25, 0.75])
            stats['si_fence'] = (q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1))
    if 'log_si_pv' in d:
        d['log_si_pv'] = d.log_si_pv.clip(*stats['si_fence'])
    if not any(c in stats for c in cont):
        stats.update({c: (d[c].mean(), d[c].std() or 1.0) for c in cont})
    for c in cont:
        d[c] = (d[c] - stats[c][0]) / stats[c][1]
    return d, stats

class Base:
    def __init__(self, use_year=True, use_si=True, **kw):
        self.use_year, self.use_si, self.kw = use_year, use_si, kw
    def X(self, df, fit=False, dummies=True):
        if fit:
            X, self.stats = design(df, self.use_year, self.use_si, dummies=dummies)
        else:
            X, _ = design(df, self.use_year, self.use_si, self.stats, dummies=dummies)
        return X

# ---------------------------------------------------------------- frequency models
class PoissonGLM(Base):
    name = 'Poisson GLM'; family = 'GLM'
    def fit(self, df):
        X = sm.add_constant(self.X(df, True), has_constant='add')
        self.res = sm.GLM(df.claims.values, X, family=sm.families.Poisson(), offset=np.log(df.vehicles.values)).fit()
        return self
    def predict(self, df):
        X = sm.add_constant(self.X(df), has_constant='add')
        return np.exp(X.values @ self.res.params.values + np.log(df.vehicles.values))

class NegBinGLM(Base):
    name = 'Negative binomial GLM'; family = 'GLM'
    def fit(self, df):
        X = sm.add_constant(self.X(df, True), has_constant='add')
        m = sm.NegativeBinomial(df.claims.values, X, exposure=df.vehicles.values, loglike_method='nb2')
        start = None
        try:
            p = sm.GLM(df.claims.values, X, family=sm.families.Poisson(), offset=np.log(df.vehicles.values)).fit().params.values
            start = np.append(p, 0.5)
        except Exception: pass
        self.res = m.fit(start_params=start, method='bfgs', maxiter=2000, disp=0)
        self.alpha = float(self.res.params.iloc[-1])
        return self
    def predict(self, df):
        X = sm.add_constant(self.X(df), has_constant='add')
        return np.exp(X.values @ self.res.params.values[:-1] + np.log(df.vehicles.values))

class ENetPoisson(Base):
    name = 'Elastic-net Poisson GLM'; family = 'GLM'
    grid = [dict(alpha=a, l1_ratio=r) for a in (1e-4, 1e-3, 1e-2, 1e-1, 1.0) for r in (0.1, 0.5, 0.9)]
    def fit(self, df):
        X = self.X(df, True)
        self.m = GeneralizedLinearRegressor(family='poisson', alpha=self.kw.get('alpha', 1e-3),
                                            l1_ratio=self.kw.get('l1_ratio', 0.5), max_iter=1000)
        self.m.fit(X.values, df.claims.values, offset=np.log(df.vehicles.values))
        return self
    def predict(self, df):
        return self.m.predict(self.X(df).values, offset=np.log(df.vehicles.values))

class RFPoisson(Base):
    name = 'Random forest'; family = 'ML'
    grid = [dict(min_samples_leaf=l, max_features=f) for l in (5, 20) for f in (0.5, 1.0)]
    def fit(self, df):
        X = self.X(df, True, dummies=False)
        self.m = RandomForestRegressor(n_estimators=300, criterion='poisson', max_depth=6,
                                       min_samples_leaf=self.kw.get('min_samples_leaf', 5),
                                       max_features=self.kw.get('max_features', 0.5),
                                       random_state=SEED, n_jobs=2)
        self.m.fit(X.values, (df.claims / df.vehicles).values, sample_weight=df.vehicles.values)
        return self
    def predict(self, df):
        return self.m.predict(self.X(df, dummies=False).values) * df.vehicles.values

class XGBPoisson(Base):
    name = 'XGBoost'; family = 'ML'
    grid = [dict(max_depth=d, n_estimators=n) for d in (2, 4) for n in (100, 300)]
    def fit(self, df):
        X = self.X(df, True, dummies=False)
        self.m = xgb.XGBRegressor(objective='count:poisson', learning_rate=0.05, subsample=0.8,
                                  colsample_bytree=0.8, max_depth=self.kw.get('max_depth', 3),
                                  n_estimators=self.kw.get('n_estimators', 200), random_state=SEED, n_jobs=2)
        # fixed margin = log exposure + log of the overall training claim rate, so boosting
        # starts from the market average rate (the constant is part of every prediction)
        self.c = float(np.log(df.claims.sum() / df.vehicles.sum()))
        self.m.fit(X.values, df.claims.values, base_margin=np.log(df.vehicles.values) + self.c)
        return self
    def predict(self, df):
        return self.m.predict(self.X(df, dummies=False).values, base_margin=np.log(df.vehicles.values) + self.c)

# ---------------------------------------------------------------- amount models
class GammaGLM(Base):
    name = 'Gamma GLM'; family = 'GLM'
    def fit(self, df):
        X = sm.add_constant(self.X(df, True), has_constant='add')
        self.res = sm.GLM(df.avg_amount.values, X, family=sm.families.Gamma(sm.families.links.Log()),
                          var_weights=df.claims.values).fit()
        return self
    def predict(self, df):
        X = sm.add_constant(self.X(df), has_constant='add')
        return np.exp(X.values @ self.res.params.values)

class RFAmount(Base):
    name = 'Random forest'; family = 'ML'
    grid = RFPoisson.grid
    def fit(self, df):
        X = self.X(df, True, dummies=False)
        self.m = RandomForestRegressor(n_estimators=300, max_depth=6, min_samples_leaf=self.kw.get('min_samples_leaf', 5),
                                       max_features=self.kw.get('max_features', 0.5), random_state=SEED, n_jobs=2)
        self.m.fit(X.values, df.avg_amount.values, sample_weight=df.claims.values)
        return self
    def predict(self, df):
        return np.maximum(self.m.predict(self.X(df, dummies=False).values), 1.0)

class XGBGamma(Base):
    name = 'XGBoost'; family = 'ML'
    grid = XGBPoisson.grid
    def fit(self, df):
        X = self.X(df, True, dummies=False)
        self.m = xgb.XGBRegressor(objective='reg:gamma', learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                                  max_depth=self.kw.get('max_depth', 3), n_estimators=self.kw.get('n_estimators', 200),
                                  random_state=SEED, n_jobs=2,
                                  base_score=float(np.average(df.avg_amount, weights=df.claims)))
        self.m.fit(X.values, df.avg_amount.values, sample_weight=df.claims.values)
        return self
    def predict(self, df):
        return self.m.predict(self.X(df, dummies=False).values)

# ---------------------------------------------------------------- credibility (random insurer intercept)
class RandomInterceptGLM(Base):
    """GLM with a normal random insurer intercept, fitted by maximum Laplace-approximated
    likelihood. kind='poisson' (counts, log-vehicles offset) or 'gamma' (average amount,
    claim-count weights). Seen insurers use their conditional modes; unseen insurers get the
    population-average prediction exp(eta + sigma^2/2)."""
    family = 'Credibility'
    def __init__(self, kind='poisson', **kw):
        super().__init__(**kw); self.kind = kind
        self.name = 'Credibility GLM (random insurer effect)'
    def _parts(self, df, X):
        g = pd.factorize(df.insurer)[0]
        return g, X
    def _modes(self, eta, y, w, g, G, s2, phi):
        u = np.zeros(G)
        for _ in range(200):
            if self.kind == 'poisson':
                mu = np.exp(eta + u[g])
                d1 = np.bincount(g, y - mu, G) - u / s2
                d2 = -np.bincount(g, mu, G) - 1 / s2
            else:
                k = w / phi; r = y * np.exp(-(eta + u[g]))
                d1 = np.bincount(g, k * (r - 1), G) - u / s2
                d2 = -np.bincount(g, k * r, G) - 1 / s2
            step = np.clip(d1 / d2, -2.0, 2.0); u = u - step   # damped Newton
            if np.abs(step).max() < 1e-10: break
        return u, -d2
    def _ll_obs(self, eta, u, y, w, g, G, phi):
        if self.kind == 'poisson':
            mu = np.exp(eta + u[g]); l = y * np.log(mu) - mu - gammaln(y + 1)
        else:
            k = w / phi; mu = np.exp(eta + u[g])
            l = k * np.log(k * y / mu) - k * y / mu - np.log(y) - gammaln(k)
        return np.bincount(g, l, G)
    def _negll(self, th, X, off, y, w, g, G):
        p = X.shape[1]; b = th[:p]; s2 = np.exp(2 * th[p]); phi = np.exp(th[p + 1]) if self.kind == 'gamma' else 1.0
        eta = X @ b + off
        u, H = self._modes(eta, y, w, g, G, s2, phi)
        ll = self._ll_obs(eta, u, y, w, g, G, phi) - u ** 2 / (2 * s2) - 0.5 * np.log(s2 * H)
        return -ll.sum()
    def fit(self, df):
        X = sm.add_constant(self.X(df, True), has_constant='add')
        if self.kind == 'poisson':
            y, w, off = df.claims.values.astype(float), np.ones(len(df)), np.log(df.vehicles.values)
            b0 = sm.GLM(y, X, family=sm.families.Poisson(), offset=off).fit().params.values
            th0 = np.append(b0, np.log(0.5))
        else:
            y, w, off = df.avg_amount.values, df.claims.values.astype(float), np.zeros(len(df))
            r0 = sm.GLM(y, X, family=sm.families.Gamma(sm.families.links.Log()), var_weights=w).fit()
            th0 = np.r_[r0.params.values, np.log(0.5), np.log(r0.scale)]
        self.ins, g = np.unique(df.insurer.values, return_inverse=True); G = len(self.ins)
        Xv = X.values
        args = (Xv, off, y, w, g, G)
        # quasi-Newton fit, then a derivative-free polish; keep the best optimum found
        r1 = minimize(self._negll, th0, args=args, method='L-BFGS-B')
        r2 = minimize(self._negll, r1.x, args=args, method='Nelder-Mead', options=dict(maxiter=20000, maxfev=20000, xatol=1e-6, fatol=1e-6))
        r3 = minimize(self._negll, r2.x, args=args, method='L-BFGS-B')
        r = min([r1, r2, r3], key=lambda z: z.fun)
        th = r.x; p = Xv.shape[1]; self.negll = r.fun
        self.b = th[:p]; self.s2 = np.exp(2 * th[p]); self.phi = np.exp(th[p + 1]) if self.kind == 'gamma' else 1.0
        self.u, _ = self._modes(Xv @ self.b + off, y, w, g, G, self.s2, self.phi)
        self.ueff = dict(zip(self.ins, self.u)); self.converged = r.success
        return self
    def predict(self, df):
        X = sm.add_constant(self.X(df), has_constant='add').values
        eta = X @ self.b + (np.log(df.vehicles.values) if self.kind == 'poisson' else 0)
        u = np.array([self.ueff.get(i, np.nan) for i in df.insurer.values])
        return np.where(np.isnan(u), np.exp(eta + self.s2 / 2), np.exp(eta + np.nan_to_num(u)))

FREQ = {'Poisson GLM': PoissonGLM, 'Negative binomial GLM': NegBinGLM, 'Elastic-net Poisson GLM': ENetPoisson,
        'Random forest': RFPoisson, 'XGBoost': XGBPoisson}
AMT = {'Gamma GLM': GammaGLM, 'Random forest': RFAmount, 'XGBoost': XGBGamma}

# ---------------------------------------------------------------- metrics
def pois_dev(y, mu):
    mu = np.maximum(mu, 1e-12)
    t = np.where(y > 0, y * np.log(np.where(y > 0, y, 1) / mu), 0.0)
    return 2 * (t - (y - mu))
def gamma_dev(y, mu, w):
    mu = np.maximum(mu, 1e-12)
    return 2 * w * ((y - mu) / mu - np.log(y / mu))
