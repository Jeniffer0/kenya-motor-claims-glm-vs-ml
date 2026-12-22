import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import pandas as pd, numpy as np, json
from metrics import summarise
rows=[]
for tag in ['base','extended','corrected','noyear','nosi','no2022','noequal']:
    S=summarise(tag,verbose=False)
    for kind in ['freq','amt']:
        for des,part in [('T','seen'),('G','all')]:
            o=S[(kind,des,part)]; sc=o['scores']; h=o['h01']; sel=S[(kind,des,'selection')]
            rows.append(dict(tag=tag,kind=kind,design=des,n_ins=o['n_insurers'],n_rec=o['n_records'],
                glm=' / '.join(sorted(set(sel['chosen_glm']))),ml=' / '.join(sorted(set(sel['chosen_ml']))),
                dev_glm=float(sc.loc[sc.index!='Credibility'].pooled_dev.min()) if False else None,
                rel=h['rel'],lo=h['rel_ci'][0],hi=h['rel_ci'][1],wil=h['wilcoxon_p'],mlbetter=f"{h['ml_better_insurers']}/{h['n_insurers']}",
                cred_vs_glm=float(sc.loc['Credibility','pooled_dev']/sc.loc['Poisson GLM' if kind=='freq' else 'Gamma GLM','pooled_dev']),
                calib_glm=None, h02_glm_p=o['h02']['Best GLM']['kw_p'], h02_ml_p=o['h02']['Best ML']['kw_p']))
            if tag=='base':
                sc.to_csv(os.path.join(ROOT, 'results', f'scores_{kind}_{des}.csv'))
df=pd.DataFrame(rows); df.to_csv(os.path.join(ROOT, 'results', 'sensitivity.csv'),index=False)
pd.set_option('display.width',250); print(df.drop(columns=['dev_glm','calib_glm']).round(3).to_string())
