import pandas as pd, numpy as np
import os
F=os.environ.get('SURV_CSV','Surv_at_Sign.csv')   # path to the uploaded Spotrac file
def money(s):
    if pd.isna(s): return np.nan
    s=str(s).strip().replace('$','').replace(',','').replace(' ','')
    if s in('','-','NA'): return np.nan
    neg=s.startswith('(') and s.endswith(')')
    s=s.strip('()')
    try: v=float(s)
    except: return np.nan
    return -v if neg else v
def load():
    df=pd.read_csv(F, na_values=['#VALUE!'])
    for k in range(1,8):
        for c in ['BaseSal','CapHit','SignBonus','OtherBonus','DeadCap']:
            raw=df[f'Y{k}{c}']
            df[f'Y{k}{c}']=raw.map(money)
            bad=raw.notna() & df[f'Y{k}{c}'].isna()
            if bad.any(): print('unparsed',k,c,raw[bad].unique()[:10], bad.sum())
    return df
