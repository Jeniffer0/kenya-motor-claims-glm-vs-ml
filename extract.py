"""Extract and harmonise IRA motor statistics, 2022-2025.

Outputs (in results/):
  insurer_year.csv  one row per insurer and year: vehicles insured, total claims,
                    total amount (KES), sum insured (KES), motor revenue-account
                    fields (KES thousands), raw name, classification
  claim_type.csv    one row per insurer, year and claim type: claims, amount (KES)
"""
import os
ROOT = os.path.dirname(os.path.abspath(__file__))
import openpyxl, re, warnings, sys
import pandas as pd
warnings.filterwarnings('ignore')
D = ROOT + '/'
FILES = {2022: 'IRA_Kenya_Annual_Statistics_2022.xlsm', 2023: 'IRA_Kenya_Annual_Statistics_2023.xlsx',
         2024: 'IRA_Kenya_Annual_Statistics_2024.xlsx', 2025: 'IRA_Kenya_Annual_Statistics_2025.xlsx'}
# amount units of the claim-amount tables (multiplier to KES).
# 2022 and 2023: shillings. 2024: thousands. 2025: provisionally thousands (see unit check).
AMT_MULT = {2022: 1.0, 2023: 1.0, 2024: 1000.0, 2025: 1000.0}
TYPES = ['Death', 'Personal Injuries', 'Accidental Damage', 'Fire', 'Theft',
         'Property Damage', 'Own Damage', 'Other']

def num(x):
    if x is None: return None
    if isinstance(x, (int, float)): return float(x)
    s = str(x).strip().replace(',', '')
    if s in ('', '-', '#VALUE!', '#DIV/0!'): return None
    try: return float(s)
    except ValueError: return None  # e.g. stray letters such as 'g'

# canonical insurer keys: names change slightly between years
ALIASES = {
    'AFRICANMERCHANTASSURANCE': 'AFRICA MERCHANT', 'AFRICAMERCHANTASSURANCE': 'AFRICA MERCHANT',
    'APAINSURANCECOMPANY': 'APA', 'APAINSURANCELIMITED': 'APA',
    'CANNONGENERALINSURANCEKLIMITED': 'CANNON', 'CANNONGENERALINSURANCE': 'CANNON',
    'HERITAGEINSURANCECOMPANY': 'HERITAGE', 'THEHERITAGEINSURANCECOMPANY': 'HERITAGE',
    'INTRAAFRICAASSURANCE': 'INTRA AFRICA',
    'JUBILEEGENERALINSURANCE': 'JUBILEE ALLIANZ', 'JUBILEEALLIANZGENERALINSURANCE': 'JUBILEE ALLIANZ',
    'PIONEERGENERALINSURANCECOMPANY': 'PIONEER', 'PIONEERINSURANCECOMPANY': 'PIONEER',
}
def key(name):
    k = re.sub(r'[^A-Z]', '', str(name).upper())
    if k in ALIASES: return ALIASES[k]
    k2 = re.sub(r'(INSURANCECOMPANY|INSURANCELIMITED|ASSURANCECOMPANY|GENERALINSURANCE|INSURANCE|ASSURANCE|COMPANY|LIMITED|^THE)', '', k)
    return k2 or k

def find_sheet(wb, pattern):
    hits = []
    for n in wb.sheetnames:
        ws = wb[n]
        for r in ws.iter_rows(min_row=1, max_row=4, values_only=True):
            t = ' '.join(str(c) for c in r if c)
            if re.search(pattern, t, re.I) and 'TEMPLATE' not in t.upper():
                hits.append(n); break
    return hits

def insurer_rows(ws, ncol):
    out = []
    for r in ws.iter_rows(values_only=True, max_col=ncol):
        name = r[1]
        if name is None: continue
        u = str(name).strip().upper()
        if u in ('COMPANY', 'INSURERS') or u.startswith('APPENDIX'): continue
        if u in ('TOTAL', 'REINSURERS'): break
        out.append(r)
    return out

def extract(year):
    wb = openpyxl.load_workbook(D + 'data/' + FILES[year], read_only=True, data_only=True)
    y = str(year)
    sc = [s for s in find_sheet(wb, r'CLAIM NUMBERS UNDER MOTOR') ]
    sa = [s for s in find_sheet(wb, r'CLAIM AMOUNTS UNDER MOTOR') ]
    assert len(sc) == 1 and len(sa) == 1, (year, sc, sa)
    rev = {}
    for cls, pat in [('private', r'MOTOR PRIVATE BUSINESS REVENUE'), ('commercial', r'MOTOR COMMERCIAL BUSINESS REVENUE'), ('psv', r'MOTOR PSV BUSINESS REVENUE')]:
        s = find_sheet(wb, pat + r'.*' + y)
        assert len(s) == 1, (year, cls, s)
        rev[cls] = s[0]
    recs, types = {}, []
    for r in insurer_rows(wb[sc[0]], 12):
        k = key(r[1])
        recs[k] = dict(year=year, insurer=k, name=str(r[1]).strip(), vehicles=num(r[2]),
                       claims=num(r[11]), bad_cell=any(isinstance(c, str) and num(c) is None and c.strip() not in ('-', '') for c in r[2:12]),
                       all_blank=all(num(c) is None for c in r[2:12]), not_in_claims_table=False)
        for j, t in enumerate(TYPES):
            types.append(dict(year=year, insurer=k, claim_type=t, claims=num(r[3 + j])))
    amt = {}
    for r in insurer_rows(wb[sa[0]], 12):
        k = key(r[1]); m = AMT_MULT[year]
        amt[k] = dict(sum_insured=None if num(r[2]) is None else num(r[2]) * m,
                      amount=None if num(r[11]) is None else num(r[11]) * m,
                      types=[None if num(r[3 + j]) is None else num(r[3 + j]) * m for j in range(8)])
    for t in types:
        a = amt.get(t['insurer'])
        t['amount'] = a['types'][TYPES.index(t['claim_type'])] if a else None
    for k, rec in recs.items():
        a = amt.get(k, {})
        rec['sum_insured'] = a.get('sum_insured'); rec['amount'] = a.get('amount'); rec['in_amount_table'] = k in amt
    # revenue accounts (KES thousands)
    cols = {'gdp': 2, 'net_written': 5, 'net_earned': 10, 'incurred': 11, 'commission': 12, 'expenses': 13, 'uw_result': 14, 'outward_ri': 4}
    for cls, s in rev.items():
        for r in insurer_rows(wb[s], 17):
            k = key(r[1])
            if k not in recs:
                recs[k] = dict(year=year, insurer=k, name=str(r[1]).strip(), vehicles=None, claims=None,
                               bad_cell=False, all_blank=True, sum_insured=None, amount=None, in_amount_table=False, not_in_claims_table=True)
            for c, j in cols.items():
                recs[k][f'{c}_{cls}'] = num(r[j]) or 0.0
    return pd.DataFrame(recs.values()), pd.DataFrame(types)

if __name__ == '__main__':
    iy, ct = [], []
    for y in FILES:
        a, b = extract(y); iy.append(a); ct.append(b)
    iy = pd.concat(iy, ignore_index=True); ct = pd.concat(ct, ignore_index=True)
    iy['not_in_claims_table'] = iy['not_in_claims_table'].astype(bool)
    for c in ['gdp', 'net_written', 'net_earned', 'incurred', 'commission', 'expenses', 'uw_result', 'outward_ri']:
        iy[c] = iy[[f'{c}_{k}' for k in ('private', 'commercial', 'psv')]].fillna(0).sum(axis=1)
    import os; os.makedirs(D + 'results', exist_ok=True)
    iy.to_csv(D + 'results/insurer_year_raw.csv', index=False); ct.to_csv(D + 'results/claim_type_raw.csv', index=False)
    print(iy.groupby('year').agg(rows=('insurer', 'size'), in_claims=('not_in_claims_table', lambda s: (~s).sum())))
