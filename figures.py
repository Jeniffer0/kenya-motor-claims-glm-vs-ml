"""Figures 2 to 8 and Figure D1 of the dissertation (greyscale). Figure 1 is drawn by fig1.py."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import json, pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from build_data import dataset
from metrics import summarise, insurer_table
D = os.path.join(ROOT, 'results') + '/'; F = os.path.join(ROOT, 'figures') + '/'
import os; os.makedirs(F, exist_ok=True)
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Liberation Sans', 'DejaVu Sans'],
                     'font.size': 10, 'axes.edgecolor': 'black', 'axes.linewidth': 0.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'savefig.dpi': 220, 'savefig.bbox': 'tight'})
GREYS = ['#000000', '#404040', '#737373', '#a6a6a6', '#d9d9d9', '#ffffff']
HATCH = ['', '//', '..', 'xx', '\\\\', '']
A = json.load(open(D + 'analysis.json'))

# Figure 2: classification of insurer records by year
c = pd.read_csv(D + 'insurer_year_classified.csv')
grp = {'No issues found': 'Base case', 'Zero claims with vehicles': 'Base case', 'Anomaly': 'Base case',
       'Potential non-writer': 'No motor business reported', 'Potentially incomplete return': 'Incomplete or erroneous',
       'Probable error': 'Incomplete or erroneous', 'Extreme value': 'Incomplete or erroneous', 'Extreme ratio': 'Incomplete or erroneous',
       'Non-integer counts': 'Unresolved (non-integer counts)'}
t = pd.crosstab(c.year, c.cls.map(grp))[['Base case', 'Unresolved (non-integer counts)', 'Incomplete or erroneous', 'No motor business reported']]
fig, ax = plt.subplots(figsize=(6.2, 3.2)); bottom = np.zeros(len(t))
for i, col in enumerate(t.columns):
    ax.bar(t.index.astype(str), t[col], bottom=bottom, color=GREYS[[1, 3, 2, 4][i]], edgecolor='black', linewidth=0.6, label=col, width=0.6)
    for x, (b, v) in enumerate(zip(bottom, t[col])):
        if v > 0: ax.text(x, b + v / 2, str(v), ha='center', va='center', fontsize=8, color='white' if i in (0, 2) else 'black')
    bottom += t[col].values
ax.set_ylabel('Insurers listed'); ax.legend(frameon=False, fontsize=8, loc='upper left', bbox_to_anchor=(1, 1))
fig.savefig(F + 'figure2_classification.png'); plt.close(fig)

# Figure 3: reported claims per vehicle by claim type (insurer-years, base case)
a = dataset('base'); a['rate'] = a.claims / a.vehicles
types = list(a.claim_type.cat.categories)
fig, ax = plt.subplots(figsize=(6.2, 3.3))
data = [np.log10(a[a.claim_type == t].rate + 1e-5).values for t in types]
ax.boxplot(data, widths=0.55, patch_artist=True, boxprops=dict(facecolor=GREYS[4], color='black'),
           medianprops=dict(color='black', linewidth=1.4), whiskerprops=dict(color='black'), capprops=dict(color='black'),
           flierprops=dict(marker='o', markersize=2.5, markerfacecolor='black', markeredgecolor='black'))
ax.set_xticks(range(1, 9)); ax.set_xticklabels([t.replace(' ', '\n') for t in types], fontsize=8)
ax.set_yticks([-5, -4, -3, -2, -1, 0]); ax.set_yticklabels(['0', '0.0001', '0.001', '0.01', '0.1', '1'])
ax.set_ylabel('Claims per vehicle insured (log scale)')
fig.savefig(F + 'figure3_claims_per_vehicle.png'); plt.close(fig)

# Figure 4: motor loss ratio by class and year
LR = pd.DataFrame(A['loss_ratios'])
fig, ax = plt.subplots(figsize=(6.2, 3.0))
for i, (cls, lab) in enumerate([('private', 'Motor private'), ('commercial', 'Motor commercial'), ('psv', 'Motor PSV')]):
    s = LR[LR.cls == cls].sort_values('year')
    ax.plot(s.year, 100 * s.lr, marker=['o', 's', '^'][i], color=GREYS[i], linestyle=['-', '--', ':'][i], label=lab)
mt = pd.DataFrame(A['motor_total'])
ax.plot(mt.year, 100 * mt.lr, color='black', linewidth=2.2, label='All motor')
ax.axhline(100, color='black', linewidth=0.6, linestyle='-.'); ax.set_xticks([2022, 2023, 2024, 2025])
ax.set_ylabel('Net incurred / net earned (%)'); ax.legend(frameon=False, fontsize=8, ncol=2)
fig.savefig(F + 'figure4_loss_ratios.png'); plt.close(fig)

# Figure 5: relative pooled deviance by model and design (relative to best GLM)
S = summarise('base', verbose=False)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0), sharey=False)
for ax, kind, title in [(axes[0], 'freq', 'Claim frequency'), (axes[1], 'amt', 'Average claim amount')]:
    labs, vals = [], []
    for des, part, lab in [('T', 'seen', '2025 holdout'), ('G', 'all', 'Unseen insurers')]:
        sc = S[(kind, des, part)]['scores']; ref = sc.loc['Gamma GLM' if kind == 'amt' else S[(kind, des, 'selection')]['chosen_glm'][0], 'pooled_dev'] if False else None
    models = [m for m in S[(kind, 'T', 'seen')]['scores'].index if m != 'Credibility']
    x = np.arange(len(models)); w = 0.38
    for j, (des, part, lab) in enumerate([('T', 'seen', '2025 holdout (seen insurers)'), ('G', 'all', 'Unseen insurers (grouped CV)')]):
        sc = S[(kind, des, part)]['scores']
        base = sc.loc['Poisson GLM' if kind == 'freq' else 'Gamma GLM', 'pooled_dev']
        ax.bar(x + (j - 0.5) * w, sc.loc[models, 'pooled_dev'] / base, w, color=GREYS[[1, 4][j]], edgecolor='black', linewidth=0.6, label=lab)
    ax.axhline(1, color='black', linewidth=0.6)
    ax.set_xticks(x); ax.set_xticklabels([m.replace(' GLM', '\nGLM').replace('Negative binomial', 'Neg.\nbinomial').replace('Elastic-net Poisson', 'Elastic-net\nPoisson').replace('Random forest', 'Random\nforest') for m in models], fontsize=7)
    ax.set_title(title, fontsize=10)
axes[0].set_ylabel('Pooled deviance relative to\n' + 'Poisson / Gamma GLM')
axes[1].legend(frameon=False, fontsize=7, loc='upper left')
fig.tight_layout(); fig.savefig(F + 'figure5_relative_deviance.png'); plt.close(fig)

# Figure 6: bootstrap distributions of the GLM minus ML pooled deviance difference (relative)
from metrics import h01
res = pickle.load(open(D + 'res_base.pkl', 'rb'))
fig, axes = plt.subplots(2, 2, figsize=(6.4, 4.4))
rng = np.random.default_rng(20261221)
for i, kind in enumerate(['freq', 'amt']):
    for j, (des, lab) in enumerate([('T', '2025 holdout (seen insurers)'), ('G', 'Unseen insurers')]):
        r = res[(kind, des)]; te, pr = r['test'], r['pred']
        if des == 'T': m = te.seen.values; te, pr = te[m], pr[m]
        g, _ = insurer_table(kind, te, pr, ['Best GLM', 'Best ML'])
        d = (g['Best GLM'] - g['Best ML']).values; G = g['Best GLM'].values
        idx = np.random.default_rng(20261221).integers(0, len(d), size=(2000, len(d)))
        b = 100 * d[idx].sum(1) / G[idx].sum(1)
        ax = axes[i, j]; ax.hist(b, bins=40, color=GREYS[3], edgecolor='black', linewidth=0.4)
        lo, hi = np.percentile(b, [2.5, 97.5])
        for v in (lo, hi): ax.axvline(v, color='black', linestyle='--', linewidth=0.8)
        ax.axvline(0, color='black', linewidth=1.2)
        ax.set_title(('Frequency: ' if kind == 'freq' else 'Average amount: ') + lab, fontsize=8.5)
        ax.set_xlabel('GLM minus ML deviance (% of GLM deviance)', fontsize=8); ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(F + 'figure6_bootstrap.png'); plt.close(fig)

# Figure 8: interpretation: GLM importance vs SHAP (frequency and amount)
fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.0))
for ax, kind, key, title in [(axes[0], 'freq', 'freq_lr', 'Claim frequency'), (axes[1], 'amt', 'amt_F', 'Average claim amount')]:
    gl = pd.Series({k: v[key] for k, v in A['glm_importance'].items()})
    sh = pd.DataFrame(A['shap_' + kind])
    order = gl.sort_values().index
    y = np.arange(len(order)); w = 0.27
    ax.barh(y + w, (gl / gl.sum())[order], w, color=GREYS[0], label='GLM (share of F statistic)')
    ax.barh(y, (sh['Random forest'] / sh['Random forest'].sum())[order], w, color=GREYS[2], label='Random forest (share of mean |SHAP|)')
    ax.barh(y - w, (sh['XGBoost'] / sh['XGBoost'].sum())[order], w, color=GREYS[4], edgecolor='black', linewidth=0.5, label='XGBoost (share of mean |SHAP|)')
    ax.set_yticks(y); ax.set_yticklabels(order, fontsize=8); ax.set_title(title, fontsize=10); ax.tick_params(axis='x', labelsize=7)
    ax.set_xlabel('Share of total importance', fontsize=8)
axes[1].set_yticklabels([])
h, l = axes[0].get_legend_handles_labels(); fig.legend(h, l, frameon=False, fontsize=7, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.06))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig(F + 'figure8_importance.png'); plt.close(fig)

# Figure D1: GLM residual diagnostics
dg = A['_diag']
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.8))
axes[0].scatter(dg['nb_fit'], dg['nb_pearson'], s=5, color='black', alpha=0.6); axes[0].axhline(0, color='black', linewidth=0.6)
axes[0].set_xlabel('Log fitted claims (negative binomial GLM)', fontsize=8); axes[0].set_ylabel('Pearson residual', fontsize=8)
axes[1].scatter(dg['g_fit'], dg['g_pearson2'], s=5, color='black', alpha=0.6); axes[1].set_yscale('log')
axes[1].set_xlabel('Log fitted average amount (Gamma GLM)', fontsize=8); axes[1].set_ylabel('Squared Pearson residual (log scale)', fontsize=8)
for ax in axes: ax.tick_params(labelsize=7)
fig.tight_layout(); fig.savefig(F + 'figureD1_residuals.png'); plt.close(fig)

# Figure 7: scaled insurer-level error by size group (unseen-insurer design)
from metrics import size_groups
grp = size_groups()
fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.9))
for ax, kind, title, ylab in [(axes[0], 'freq', 'Claim frequency', 'Deviance per vehicle insured'), (axes[1], 'amt', 'Average claim amount', 'Deviance per claim')]:
    r = res[(kind, 'G')]; g, base = insurer_table(kind, r['test'], r['pred'], ['Best GLM', 'Best ML'])
    e = g.div(base, axis=0).join(grp.rename('size'))
    pos = []; data = []
    for i, s in enumerate(['Small', 'Medium', 'Large']):
        for j, m in enumerate(['Best GLM', 'Best ML']):
            data.append(e[e['size'] == s][m].values); pos.append(i * 3 + j)
    bp = ax.boxplot(data, positions=pos, widths=0.8, patch_artist=True, medianprops=dict(color='black'),
                    flierprops=dict(marker='o', markersize=2.5, markerfacecolor='black'))
    for k, b in enumerate(bp['boxes']): b.set_facecolor(GREYS[[2, 4][k % 2]]); b.set_edgecolor('black')
    ax.set_xticks([0.5, 3.5, 6.5]); ax.set_xticklabels(['Small', 'Medium', 'Large'], fontsize=8); ax.set_yscale('log')
    ax.set_title(title, fontsize=10); ax.set_ylabel(ylab + ' (log scale)', fontsize=8); ax.tick_params(labelsize=7)
from matplotlib.patches import Patch
axes[1].legend(handles=[Patch(facecolor=GREYS[2], edgecolor='black', label='Selected GLM'), Patch(facecolor=GREYS[4], edgecolor='black', label='Selected ML')], frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(F + 'figure7_error_by_size.png'); plt.close(fig)
print('figures written')
