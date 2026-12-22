"""Build Dataset A (insurer x claim type x year) for the data versions used in the study."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import pandas as pd, numpy as np
D=os.path.join(ROOT, 'results') + '/'
TYPES=['Death','Personal Injuries','Accidental Damage','Fire','Theft','Property Damage','Own Damage','Other']

def insurer_features(c):
    f=c[['year','insurer','name','vehicles','claims','amount','sum_insured','gdp','gdp_private','gdp_commercial','gdp_psv','cls']].copy()
    g=f.gdp.where(f.gdp>0)
    f['log_size']=np.log(g)
    f['share_private']=f.gdp_private/g; f['share_commercial']=f.gdp_commercial/g
    si=(f.sum_insured/f.vehicles).where((f.sum_insured>0)&(f.vehicles>0))
    f['log_si_pv']=np.log(si)
    return f

def dataset(version='base'):
    """version: 'base' (verified base case), 'extended' (base + plausibly valid unresolved
    records: non-integer counts rounded), 'corrected' (base with verifiable fixes and
    copy-forward rows removed)."""
    c=pd.read_csv(D+'insurer_year_classified.csv'); ct=pd.read_csv(D+'claim_type_raw.csv')
    keep={'base':['No issues found','Zero claims with vehicles','Anomaly'],
          'extended':['No issues found','Zero claims with vehicles','Anomaly','Non-integer counts'],
          'corrected':['No issues found','Zero claims with vehicles','Anomaly'],
          'noequal':['No issues found','Zero claims with vehicles','Anomaly']}[version]
    c=c[c.cls.isin(keep)]
    ct=ct.copy()
    if version=='corrected':
        # verifiable fix: Kenya Orient 2022 Death cell is the letter 'g'; the row total implies 523
        m=(ct.year==2022)&(ct.insurer=='KENYAORIENT')&(ct.claim_type=='Death'); ct.loc[m,'claims']=523.0
        cf=pd.read_csv(D+'copy_forward.csv')
        c=c.merge(cf,on=['year','insurer'],how='left',indicator=True)
        c=c[c._merge=='left_only'].drop(columns='_merge')
    if version=='noequal':
        # post hoc: drop insurer-years whose vehicles insured exactly equal their claims
        c=c[~((c.vehicles>0)&(c.vehicles==c.claims))]
    f=insurer_features(c)
    a=ct.merge(f[['year','insurer','vehicles','log_size','share_private','share_commercial','log_si_pv','gdp']],on=['year','insurer'])
    a=a[a.claims.notna()].copy()
    if version=='extended': a['claims']=a.claims.round()
    a['claim_type']=pd.Categorical(a.claim_type,categories=TYPES)
    a['avg_amount']=(a.amount/a.claims).where((a.claims>0)&(a.amount>0))
    return a.reset_index(drop=True)

if __name__=='__main__':
    # copy-forward check: an insurer-year whose eight claim-type counts exactly repeat its
    # previous year's counts (with at least 100 claims)
    ct=pd.read_csv(D+'claim_type_raw.csv'); c=pd.read_csv(D+'insurer_year_classified.csv')
    w=ct.pivot_table(index=['insurer','year'],columns='claim_type',values='claims',aggfunc='first').reset_index()
    rows=[]
    for ins,g in w.groupby('insurer'):
        g=g.sort_values('year')
        for i in range(1,len(g)):
            a=g.iloc[i][TYPES].astype(float).fillna(-1).values; b=g.iloc[i-1][TYPES].astype(float).fillna(-1).values
            if g.iloc[i].year-g.iloc[i-1].year==1 and (a==b).all() and a.clip(0).sum()>=100:
                rows.append(dict(year=int(g.iloc[i].year),insurer=ins,repeats=int(g.iloc[i-1].year)))
    cf=pd.DataFrame(rows); cf.to_csv(D+'copy_forward.csv',index=False)
    print('copy-forward rows:'); print(cf.merge(c[['year','insurer','cls','vehicles']],on=['year','insurer']))
    for v in ['base','extended','corrected']:
        a=dataset(v)
        print(v,len(a),'records',a.groupby(['year','insurer']).ngroups,'insurer-years',a.insurer.nunique(),'insurers',
              'positive amount records',a.avg_amount.notna().sum())
    a=dataset('base')
    print(a[['log_size','share_private','log_si_pv']].isna().groupby(a.year).sum())
    print(a.drop_duplicates(['year','insurer'])[['log_si_pv']].describe())
