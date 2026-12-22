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
