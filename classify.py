"""Apply the Appendix A (Table A1) classification rules to each insurer-year."""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import pandas as pd, numpy as np
D=os.path.join(ROOT, 'results') + '/'
iy=pd.read_csv(D+'insurer_year_raw.csv'); ct=pd.read_csv(D+'claim_type_raw.csv')
c=iy[~iy.not_in_claims_table].copy()
frac=ct.assign(f=lambda d: (d.claims.notna()) & ((d.claims-d.claims.round()).abs()>1e-9)).groupby(['year','insurer']).f.any()
c=c.merge(frac.rename('frac_type'),on=['year','insurer'],how='left')
def cls(r):
    v=r.vehicles if pd.notna(r.vehicles) else 0.0
    n=r.claims if pd.notna(r.claims) else 0.0
    if v==0 and n==0:
        return 'Potential non-writer' if r.gdp<=0 else 'Potentially incomplete return'
    if v==0 and n>0: return 'Probable error'
    if v>5e6: return 'Extreme value'
    if n/v>5: return 'Extreme ratio'
    nonint=r.frac_type or abs(v-round(v))>1e-9 or abs(n-round(n))>1e-9
    if nonint: return 'Non-integer counts'
    if n==0: return 'Zero claims with vehicles'
    if n/v>1: return 'Anomaly'
    return 'No issues found'
c['cls']=c.apply(cls,axis=1)
order=['Potential non-writer','Potentially incomplete return','Probable error','Extreme value','Extreme ratio','Non-integer counts','Zero claims with vehicles','Anomaly','No issues found']
tab=pd.crosstab(c.cls,c.year).reindex(order).fillna(0).astype(int)
tab.loc['Insurers listed']=c.groupby('year').size()
c['base']=c.cls.isin(['No issues found','Zero claims with vehicles','Anomaly'])
tab.loc['Base case']=c.groupby('year').base.sum()
print(tab)
b=c[c.base]
print(b.groupby('year').agg(veh=('vehicles','sum'),cl=('claims','sum')))
print('insurer-years',c.base.sum(),'insurers',b.insurer.nunique(),'all four',(b.groupby('insurer').year.nunique()==4).sum())
c.to_csv(D+'insurer_year_classified.csv',index=False)
