"""Descriptive analysis, overdispersion tests, GLM fits, interpretation (SHAP),
isolation-forest review flags, stability checks and loss ratios (Exercise B, descriptive)."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd, json, pickle, warnings
import statsmodels.api as sm
from scipy import stats
from sklearn.ensemble import IsolationForest
import shap
from build_data import dataset
from models import *
from evaluate import inner_select
warnings.filterwarnings('ignore')
D = os.path.join(ROOT, 'results') + '/'
OUT = {}

# ------------------------------------------------------------------ descriptive
c = pd.read_csv(D + 'insurer_year_classified.csv')
a = dataset('base')
iy = a.drop_duplicates(['year', 'insurer'])
tot = a.groupby('year').agg(claims=('claims', 'sum'), amount=('amount', 'sum'))
veh = iy.groupby('year').vehicles.sum()
OUT['desc_year'] = pd.DataFrame({'insurers': iy.groupby('year').size(), 'vehicles': veh, 'claims': tot.claims,
                                 'claims_per_vehicle': tot.claims / veh}).reset_index().to_dict('records')
ty = a.groupby('claim_type', observed=True).agg(claims=('claims', 'sum'), zero_share=('claims', lambda s: (s == 0).mean()))
ty['share'] = ty.claims / ty.claims.sum()
am = a[a.avg_amount.notna()]
ty['median_avg_amount'] = am.groupby('claim_type', observed=True).avg_amount.median()
ty['records_with_amount'] = am.groupby('claim_type', observed=True).size()
OUT['desc_type'] = ty.reset_index().to_dict('records')
OUT['records'] = dict(records=len(a), insurer_years=len(iy), insurers=a.insurer.nunique(), amount_records=len(am),
                      all4=int((iy.groupby('insurer').year.nunique() == 4).sum()),
                      zero_records=int((a.claims == 0).sum()))

# ------------------------------------------------------------------ overdispersion (training years)
tr = a[a.year < 2025]
X = sm.add_constant(design(tr)[0], has_constant='add')
pg = sm.GLM(tr.claims.values, X, family=sm.families.Poisson(), offset=np.log(tr.vehicles.values)).fit()
mu = pg.mu; y = tr.claims.values
pearson = float(((y - mu) ** 2 / mu).sum() / pg.df_resid)
aux = ((y - mu) ** 2 - y) / mu
ct = sm.OLS(aux, mu).fit()            # Cameron and Trivedi (1990): H1 var = mu + alpha mu^2
nb = NegBinGLM().fit(tr)
lr = 2 * (nb.res.llf - pg.llf); p_lr = 0.5 * stats.chi2.sf(lr, 1)
OUT['overdispersion'] = dict(n=len(tr), pearson_ratio=pearson, ct_alpha=float(ct.params[0]), ct_t=float(ct.tvalues[0]),
                             ct_p=float(ct.pvalues[0]), lr=float(lr), lr_p=float(p_lr), nb_alpha=nb.alpha,
                             aic_poisson=float(pg.aic), aic_nb=float(nb.res.aic))

# ------------------------------------------------------------------ GLM fits on all base data (interpretation)
X, st = design(a); Xc = sm.add_constant(X, has_constant='add')
nbf = NegBinGLM().fit(a)
gm = GammaGLM().fit(am)
def coef_table(res, drop_last=False):
    p = res.params; se = res.bse
    if drop_last: p, se = p.iloc[:-1], se.iloc[:-1]
    return pd.DataFrame({'coef': p.values, 'se': se.values, 'rr': np.exp(p.values), 'p': res.pvalues.values[:len(p)]}, index=p.index)
OUT['nb_coef'] = coef_table(nbf.res, True).reset_index().to_dict('records')
OUT['gamma_coef'] = coef_table(gm.res).reset_index().to_dict('records')
OUT['gamma_scale'] = float(gm.res.scale)
OUT['si_fence_kes'] = [float(np.exp(x)) for x in st['si_fence']]

# predictor-group importance for GLMs: drop-in-log-likelihood (NB) / drop-in-deviance F (Gamma)
groups = {'Claim type': [k for k in X.columns if k.startswith('ct_')], 'Year': ['year_c'], 'Insurer size': ['log_size'],
          'Motor class mix': ['share_private', 'share_commercial'], 'Sum insured per vehicle': ['log_si_pv']}
imp_glm = {}
for gname, cols in groups.items():
    Xr = Xc.drop(columns=cols)
    # quasi-Poisson F statistic: drop in Poisson deviance per df, scaled by the Pearson dispersion
    pf = sm.GLM(a.claims.values, Xc, family=sm.families.Poisson(), offset=np.log(a.vehicles.values)).fit()
    phi = float((pf.resid_pearson ** 2).sum() / pf.df_resid)
    pr_ = sm.GLM(a.claims.values, Xr, family=sm.families.Poisson(), offset=np.log(a.vehicles.values)).fit()
    lrs = (pr_.deviance - pf.deviance) / len(cols) / phi
    Xa = sm.add_constant(design(am, stats=st)[0], has_constant='add').drop(columns=cols)
    g2 = sm.GLM(am.avg_amount.values, Xa, family=sm.families.Gamma(sm.families.links.Log()), var_weights=am.claims.values).fit()
    F = (g2.deviance - gm.res.deviance) / len(cols) / gm.res.scale
    imp_glm[gname] = dict(freq_lr=float(lrs), freq_df=len(cols), freq_p=float(stats.f.sf(lrs, len(cols), pf.df_resid)),
                          amt_F=float(F), amt_p=float(stats.f.sf(F, len(cols), gm.res.df_resid)))
OUT['glm_importance'] = imp_glm

# residual diagnostics data
OUT['_diag'] = dict(nb_fit=np.log(nbf.predict(a)).tolist(), nb_pearson=((a.claims - nbf.predict(a)) / np.sqrt(nbf.predict(a) + nbf.alpha * nbf.predict(a) ** 2)).tolist(),
                    g_fit=np.log(gm.res.mu).tolist(), g_pearson2=(gm.res.resid_pearson ** 2).tolist())

# ------------------------------------------------------------------ SHAP for the tuned ML models
def shap_groups(kind, data):
    sel = inner_select(data, kind, {})
    out = {}
    for name in ['Random forest', 'XGBoost']:
        M = (FREQ if kind == 'freq' else AMT)[name]
        m = M(**sel['tuned'][name]).fit(data)
        Xd = m.X(data, dummies=False)
        sv = shap.TreeExplainer(m.m).shap_values(Xd.values)
        s = pd.DataFrame(np.abs(sv), columns=Xd.columns).mean()
        g = {'Claim type': s[[k for k in s.index if k.startswith('ct_')]].sum(), 'Year': s.get('year_c', 0),
             'Insurer size': s['log_size'], 'Motor class mix': s['share_private'] + s['share_commercial'],
             'Sum insured per vehicle': s.get('log_si_pv', 0)}
        out[name] = {k: float(v) for k, v in g.items()}
    return out, sel['tuned']
OUT['shap_freq'], OUT['tuned_full_freq'] = shap_groups('freq', a)
OUT['shap_amt'], OUT['tuned_full_amt'] = shap_groups('amt', am)
def rank_agree(sh, key):
    gl = pd.Series({k: v[key] for k, v in imp_glm.items()})
    out = {}
    for m, v in sh.items():
        r = stats.spearmanr(gl.reindex(list(v)).values, pd.Series(v).values)
        out[m] = dict(rho=float(r.statistic), p=float(r.pvalue))
    return out
OUT['rank_agree_freq'] = rank_agree(OUT['shap_freq'], 'freq_lr')
OUT['rank_agree_amt'] = rank_agree(OUT['shap_amt'], 'amt_F')

# ------------------------------------------------------------------ isolation forest (review flags only)
f = iy.copy()
f = f.merge(a.groupby(['year', 'insurer']).agg(cl=('claims', 'sum'), amt=('amount', 'sum')).reset_index(), on=['year', 'insurer'])
F = pd.DataFrame({'log_veh': np.log(f.vehicles), 'log_rate': np.log1p(f.cl) - np.log(f.vehicles),
                  'log_avg': np.log1p(f.amt) - np.log1p(f.cl), 'log_si_pv': f.log_si_pv, 'log_size': f.log_size,
                  'psv': 1 - f.share_private - f.share_commercial})
iso = IsolationForest(n_estimators=500, contamination='auto', random_state=20261221).fit(F)
f['flag'] = iso.predict(F) == -1
OUT['iso_flags'] = f[f.flag][['year', 'insurer']].to_dict('records')

# ------------------------------------------------------------------ stability across data versions
stab = {}
for v in ['base', 'extended', 'corrected']:
    d = dataset(v); dm = d[d.avg_amount.notna()]
    m = PoissonGLM().fit(d)
    stab[v] = dict(rate=pd.Series(m.predict(d) / d.vehicles.values, index=pd.MultiIndex.from_frame(d[['year', 'insurer', 'claim_type']].astype(str))),
                   shap=shap_groups('freq', d)[0])
def sp(a_, b_):
    j = a_.index.intersection(b_.index); return float(stats.spearmanr(a_[j], b_[j]).statistic), len(j)
OUT['stability'] = {f'{x}_vs_{y}': dict(rate_rho=sp(stab[x]['rate'], stab[y]['rate'])[0], n=sp(stab[x]['rate'], stab[y]['rate'])[1],
                                         shap_rho_xgb=float(stats.spearmanr(pd.Series(stab[x]['shap']['XGBoost']), pd.Series(stab[y]['shap']['XGBoost'])).statistic),
                                         shap_rho_rf=float(stats.spearmanr(pd.Series(stab[x]['shap']['Random forest']), pd.Series(stab[y]['shap']['Random forest'])).statistic))
                    for x, y in [('base', 'extended'), ('base', 'corrected')]}
OUT['stability_shap'] = {v: stab[v]['shap'] for v in stab}

# ------------------------------------------------------------------ Exercise B (descriptive): loss ratios
r = pd.read_csv(D + 'insurer_year_raw.csv')
rows = []
for cls in ['private', 'commercial', 'psv']:
    g = r.groupby('year').agg(gdp=(f'gdp_{cls}', 'sum'), nep=(f'net_earned_{cls}', 'sum'), inc=(f'incurred_{cls}', 'sum'), uw=(f'uw_result_{cls}', 'sum'),
                              comm=(f'commission_{cls}', 'sum'), exp=(f'expenses_{cls}', 'sum'))
    for y_, x in g.iterrows():
        sub = r[r.year == y_]; ne = sub[f'net_earned_{cls}']; inc = sub[f'incurred_{cls}']
        ok = ne > 0; lr_i = (inc[ok] / ne[ok])
        rows.append(dict(cls=cls, year=y_, gdp=x.gdp, net_earned=x.nep, incurred=x.inc, uw=x.uw, lr=x.inc / x.nep,
                         combined=(x.inc + x.comm + x.exp) / x.nep, n_ins=int(ok.sum()), median_lr=float(lr_i[lr_i >= 0].median()),
                         share_over_100=float((lr_i > 1).mean()), n_neg=int((lr_i < 0).sum()), n_zero_inc=int(((inc == 0) & ok).sum()),
                         n_ne_nonpos=int((~ok & ((sub[f'gdp_{cls}'] != 0) | (inc != 0))).sum())))
LR = pd.DataFrame(rows); OUT['loss_ratios'] = LR.to_dict('records')
allm = r.groupby('year')[['gdp', 'net_earned', 'incurred', 'uw_result', 'commission', 'expenses']].sum()
allm['lr'] = allm.incurred / allm.net_earned; OUT['motor_total'] = allm.reset_index().to_dict('records')

# exposure repeats: vehicles insured identical to the previous year's (insurer-years in the claims tables)
cc = c.sort_values(['insurer', 'year']); cc['prev_veh'] = cc.groupby('insurer').vehicles.shift(); cc['prev_year'] = cc.groupby('insurer').year.shift()
rep = cc[(cc.vehicles > 0) & (cc.vehicles == cc.prev_veh) & (cc.year - cc.prev_year == 1)]
OUT['vehicle_repeats'] = rep[['year', 'insurer', 'vehicles', 'cls']].to_dict('records')
# PSV 2025: largest contributors to the change in incurred claims
ps = r.pivot_table(index='insurer', columns='year', values='incurred_psv', aggfunc='sum').fillna(0)
OUT['psv_incurred_change_2025'] = (ps[2025] - ps[2024]).sort_values().head(5).to_dict()
OUT['psv_negative_2025'] = r[(r.year == 2025) & (r.incurred_psv < 0)][['insurer', 'incurred_psv', 'net_earned_psv']].to_dict('records')
json.dump(OUT, open(D + 'analysis.json', 'w'), default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o), indent=1)
print(json.dumps({k: v for k, v in OUT.items() if not k.startswith('_')}, default=str, indent=1)[:12000])
