import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import pandas as pd, numpy as np
D=os.path.join(ROOT, 'results') + '/'
c=pd.read_csv(D+'insurer_year_raw.csv'); c=c[~c.not_in_claims_table]
k=pd.read_csv(D+'insurer_year_classified.csv'); b=k[k.base]
r=pd.read_csv(D+'insurer_year_raw.csv')
out=pd.DataFrame({
 'table_amount_total_KESbn': c.groupby('year').amount.sum()/1e9,
 'revenue_incurred_total_KESbn': r.groupby('year').incurred.sum()/1e6,
 'median_SI_per_vehicle_base_KES': (b.sum_insured/b.vehicles).groupby(b.year).median(),
})
out['ratio_amount_to_incurred']=out.iloc[:,0]/out.iloc[:,1]
print(out.round(3))
# 2025 if read as shillings instead
print('2025 median avg amount if shillings:', 266057/1000)

# Table D9: claim-amount table totals against the motor columns of the IRA's
# net paid and net incurred claims tables (all classes of general business)
import openpyxl, warnings
from extract import FILES, find_sheet, num
warnings.filterwarnings('ignore')
rows = []
for year, f in FILES.items():
    wb = openpyxl.load_workbook(os.path.join(ROOT, 'data', f), read_only=True, data_only=True)
    out = {'year': year, 'claim_amount_tables_KESbn': c[c.year == year].amount.sum() / 1e9}
    for lab, pat in [('net_paid_KESbn', r'NET PAID CLAIMS UNDER GENERAL'), ('net_incurred_KESbn', r'NET INCURRED CLAIMS UNDER GENERAL')]:
        t = list(wb[find_sheet(wb, pat)[0]].iter_rows(values_only=True))
        h = next(i for i, r in enumerate(t) if r and any(str(x).strip().upper().startswith('MOTOR') for x in r if x))
        idx = [j for j, x in enumerate(t[h]) if x and str(x).strip().upper().startswith('MOTOR')]
        tot = next(r for r in t[h + 1:] if r and any(str(x).strip().upper() == 'TOTAL' for x in r[:2] if x))
        out[lab] = sum(num(tot[j]) or 0 for j in idx) / 1e6     # tables are in KES thousands
    rows.append(out)
print(pd.DataFrame(rows).round(1).to_string(index=False))
