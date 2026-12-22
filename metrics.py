"""Score the validation results and test the hypotheses."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd, pickle
from scipy import stats
from models import pois_dev, gamma_dev
D = os.path.join(ROOT, 'results') + '/'
SEED = 20261221
CANDS = {'freq': ['Poisson GLM', 'Negative binomial GLM', 'Elastic-net Poisson GLM', 'Random forest', 'XGBoost', 'Credibility'],
         'amt': ['Gamma GLM', 'Random forest', 'XGBoost', 'Credibility']}

def rec_loss(kind, te, p):
    return pois_dev(te.claims.values, p) if kind == 'freq' else gamma_dev(te.avg_amount.values, p, te.claims.values)

def insurer_table(kind, te, pr, cols):
    """Per-insurer summed deviance for each model plus the scaling base
    (vehicles insured for frequency, claims for amounts)."""
    t = pd.DataFrame({'insurer': te.insurer.values})
    for c in cols: t[c] = rec_loss(kind, te, pr[c].values)
    g = t.groupby('insurer').sum()
    if kind == 'freq':
        base = te.drop_duplicates(['insurer', 'year']).groupby('insurer').vehicles.sum()
    else:
        base = te.groupby('insurer').claims.sum()
    return g, base.reindex(g.index)

def score(kind, te, pr):
    rows = []
    y = te.claims.values if kind == 'freq' else te.avg_amount.values
    for c in CANDS[kind]:
        p = pr[c].values
        if np.isnan(p).any(): continue
        dev = rec_loss(kind, te, p)
        g, base = insurer_table(kind, te, pr, [c])
        if kind == 'freq':
            calib = p.sum() / y.sum(); err = p - y
        else:
            calib = (p * te.claims.values).sum() / te.amount.values.sum(); err = p - y
        rows.append(dict(model=c, pooled_dev=dev.sum(), scaled_eq=(g[c] / base).mean(),
                         rmse=np.sqrt(np.mean(err ** 2)), mae=np.mean(np.abs(err)), calib=calib))
    return pd.DataFrame(rows).set_index('model')

def h01(kind, te, pr, B=2000, seed=SEED):
    g, base = insurer_table(kind, te, pr, ['Best GLM', 'Best ML'])
    d = (g['Best GLM'] - g['Best ML']).values; G = g['Best GLM'].values
    rng = np.random.default_rng(seed); n = len(d)
    idx = rng.integers(0, n, size=(B, n))
    bd = d[idx].sum(1); brel = bd / G[idx].sum(1)
    sd = (g['Best GLM'] - g['Best ML']) / base
    w = stats.wilcoxon(sd.values) if n >= 6 else None
    return dict(n_insurers=n, diff=d.sum(), ci=np.percentile(bd, [2.5, 97.5]), rel=d.sum() / G.sum(),
                rel_ci=np.percentile(brel, [2.5, 97.5]), wilcoxon_p=None if w is None else w.pvalue,
                ml_better_insurers=int((d > 0).sum()), scaled_diff=sd)

def size_groups():
    c = pd.read_csv(D + 'insurer_year_classified.csv'); c = c[c.base]
    s = c.groupby('insurer').gdp.mean()
    return pd.qcut(s.rank(method='first'), 3, labels=['Small', 'Medium', 'Large'])

def h02(kind, te, pr, B=2000, seed=SEED):
    grp = size_groups()
    out = {}
    for c in ['Best GLM', 'Best ML']:
        g, base = insurer_table(kind, te, pr, [c])
        e = (g[c] / base).rename('e').to_frame().join(grp.rename('size'))
        samples = [e[e['size'] == s].e.values for s in ['Small', 'Medium', 'Large']]
        kw = stats.kruskal(*samples)
        rng = np.random.default_rng(seed); ci = {}
        for s, v in zip(['Small', 'Medium', 'Large'], samples):
            b = v[rng.integers(0, len(v), size=(B, len(v)))].mean(1)
            ci[s] = (v.mean(), np.median(v), *np.percentile(b, [2.5, 97.5]), len(v))
        out[c] = dict(kw_H=kw.statistic, kw_p=kw.pvalue, groups=ci)
    return out

def selection(res):
    s = res['sel']
    return dict(chosen_glm=[x['best_glm'] for x in s], chosen_ml=[x['best_ml'] for x in s],
                inner_glm=sum([x['fold_glm'] for x in s], []), inner_ml=sum([x['fold_ml'] for x in s], []),
                tuned=[x['tuned'] for x in s], cvdev=[x['cvdev'] for x in s])

def summarise(tag='base', verbose=True):
    res = pickle.load(open(D + f'res_{tag}.pkl', 'rb'))
    out = {}
    for (kind, des), r in res.items():
        te, pr = r['test'], r['pred']
        if des == 'T':
            parts = {'seen': te.seen.values, 'entrants': ~te.seen.values}
        else:
            parts = {'all': np.ones(len(te), bool)}
        for part, m in parts.items():
            if m.sum() == 0: continue
            t, p = te[m], pr[m]
            o = dict(n_records=len(t), n_insurers=t.insurer.nunique(), n_insurer_years=t.groupby(['insurer', 'year']).ngroups,
                     scores=score(kind, t, p), h01=h01(kind, t, p))
            if des == 'G' or part == 'seen': o['h02'] = h02(kind, t, p)
            out[(kind, des, part)] = o
        out[(kind, des, 'selection')] = selection(r)
        out[(kind, des, 'cred_s2')] = r['cred_s2']
    if verbose:
        for k, v in out.items():
            if k[2] in ('selection', 'cred_s2'):
                if k[2] == 'selection':
                    print(k, 'GLM chosen', v['chosen_glm'], '| ML chosen', v['chosen_ml'])
                    print('    inner GLM winners', pd.Series(v['inner_glm']).value_counts().to_dict(), '| inner ML', pd.Series(v['inner_ml']).value_counts().to_dict())
                continue
            print('\n==', k, 'records', v['n_records'], 'insurers', v['n_insurers'], 'insurer-years', v['n_insurer_years'])
            print(v['scores'].round(4).to_string())
            h = v['h01']
            print('H01: GLM-ML pooled dev diff %.0f CI [%.0f, %.0f]; rel %.3f CI [%.3f, %.3f]; Wilcoxon p=%s; ML better for %d/%d insurers' % (
                h['diff'], *h['ci'], h['rel'], *h['rel_ci'], None if h['wilcoxon_p'] is None else round(h['wilcoxon_p'], 4), h['ml_better_insurers'], h['n_insurers']))
            if 'h02' in v:
                for m, x in v['h02'].items():
                    print('H02', m, 'KW H=%.2f p=%.3f' % (x['kw_H'], x['kw_p']), {s: tuple(round(z, 4) for z in g[:4]) + (g[4],) for s, g in x['groups'].items()})
    return out

if __name__ == '__main__':
    import sys
    pd.set_option('display.width', 200)
    summarise(sys.argv[1] if len(sys.argv) > 1 else 'base')
