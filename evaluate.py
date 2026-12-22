"""Validation designs for Exercise A.
Design T: temporal holdout (train 2022-2024, test 2025).
Design G: insurer-grouped 5-fold cross-validation (outer), with selection inside each training split.
In both, hyperparameters and the best GLM / best ML model are chosen by insurer-grouped
5-fold CV inside the training data only; held-out outcomes are never used for selection."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import numpy as np, pandas as pd, pickle, sys, warnings, itertools
from sklearn.model_selection import GroupKFold
from models import *
from build_data import dataset
warnings.filterwarnings('ignore')
SEED = 20261221

def folds(df, k=5, seed=SEED):
    return list(GroupKFold(n_splits=k, shuffle=True, random_state=seed).split(df, groups=df.insurer))

def loss(kind, d, p):
    if kind == 'freq': return pois_dev(d.claims.values, p)
    return gamma_dev(d.avg_amount.values, p, d.claims.values)

def safe_fit_predict(M, kw, tr, te, opts):
    try:
        p = M(**kw, **opts).fit(tr).predict(te)
        if not np.all(np.isfinite(p)): raise ValueError
        return p
    except Exception:
        return None

def inner_select(train, kind, opts, seed=SEED):
    """Tune each candidate and choose best GLM and best ML on training data only."""
    lib = FREQ if kind == 'freq' else AMT
    fl = folds(train, 5, seed + 1)
    tuned, cvdev, fold_dev = {}, {}, {}
    for name, M in lib.items():
        best = None
        for kw in getattr(M, 'grid', [{}]):
            per_fold = []
            for tr, va in fl:
                p = safe_fit_predict(M, kw, train.iloc[tr], train.iloc[va], opts)
                per_fold.append(np.inf if p is None else loss(kind, train.iloc[va], p).sum())
            tot = float(np.sum(per_fold))
            if best is None or tot < best[0]: best = (tot, kw, per_fold)
        cvdev[name], tuned[name], fold_dev[name] = best[0], best[1], best[2]
    glms = [n for n in lib if lib[n].family == 'GLM']; mls = [n for n in lib if lib[n].family == 'ML']
    best_glm = min(glms, key=lambda n: cvdev[n]); best_ml = min(mls, key=lambda n: cvdev[n])
    # selection variability across inner folds
    fold_glm = [min(glms, key=lambda n: fold_dev[n][i]) for i in range(len(fl))]
    fold_ml = [min(mls, key=lambda n: fold_dev[n][i]) for i in range(len(fl))]
    return dict(tuned=tuned, cvdev=cvdev, best_glm=best_glm, best_ml=best_ml, fold_glm=fold_glm, fold_ml=fold_ml)

def fit_all(train, test, kind, opts, sel):
    lib = FREQ if kind == 'freq' else AMT
    out = pd.DataFrame(index=test.index)
    for name, M in lib.items():
        p = safe_fit_predict(M, sel['tuned'][name], train, test, opts)
        out[name] = np.nan if p is None else p
    import time; t0 = time.time()
    cred = RandomInterceptGLM('poisson' if kind == 'freq' else 'gamma', **opts).fit(train)
    print('   cred fit %.1fs s2=%.3f' % (time.time() - t0, cred.s2), flush=True)
    out['Credibility'] = cred.predict(test)
    out['Best GLM'] = out[sel['best_glm']]; out['Best ML'] = out[sel['best_ml']]
    return out, cred

def run(version='base', use_year=True, use_si=True, drop2022=False, tag=None):
    opts = dict(use_year=use_year, use_si=use_si)
    a = dataset(version)
    if drop2022: a = a[a.year > 2022].reset_index(drop=True)
    res = {}
    for kind in ('freq', 'amt'):
        d = a if kind == 'freq' else a[a.avg_amount.notna()].reset_index(drop=True)
        # Design T
        tr = d[d.year < 2025]; te = d[d.year == 2025].copy()
        import time; t0 = time.time()
        sel = inner_select(tr, kind, opts); print(kind, 'T select %.1fs' % (time.time() - t0), flush=True)
        pr, cred = fit_all(tr, te, kind, opts, sel)
        te['seen'] = te.insurer.isin(tr.insurer.unique())
        res[(kind, 'T')] = dict(test=te, pred=pr, sel=[sel], cred_s2=cred.s2)
        # Design G
        preds, tests, sels, s2 = [], [], [], []
        for k, (itr, ite) in enumerate(folds(d, 5, SEED)):
            tr, te = d.iloc[itr], d.iloc[ite].copy()
            sel = inner_select(tr, kind, opts, SEED + 10 * (k + 1))
            pr, cred = fit_all(tr, te, kind, opts, sel)
            te['fold'] = k; preds.append(pr); tests.append(te); sels.append(sel); s2.append(cred.s2)
        res[(kind, 'G')] = dict(test=pd.concat(tests), pred=pd.concat(preds), sel=sels, cred_s2=s2)
    tag = tag or version
    pickle.dump(res, open(os.path.join(ROOT, 'results', f'res_{tag}.pkl'), 'wb'))
    return res

if __name__ == '__main__':
    cfg = {'base': dict(), 'extended': dict(version='extended'), 'corrected': dict(version='corrected'),
           'noyear': dict(use_year=False), 'nosi': dict(use_si=False), 'no2022': dict(drop2022=True), 'noequal': dict(version='noequal')}
    for tag in sys.argv[1:]:
        run(tag=tag, **cfg[tag]); print('done', tag, flush=True)
