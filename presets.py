"""Sample-based fill-in values for the tool (quartiles and typical contract shapes). Output: site/presets.json"""
import os, sys, json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from feats import *
df=contracts(); TR=['av_prior','av_lt','app_prior','app_lt','gs_prior','gs_lt']
def q(d): return {c:[round(float(d[c].quantile(p)),4) for p in (.25,.5,.75)] for c in TR}
out={'track':{'ALL':dict(n=int(len(df)),**q(df))}}
for p in POS_LEVELS:
    d=df[df.pos==p]; out['track'][p]=dict(n=int(len(d)),**q(d))
out['context']={'prior_pct':float(df.prior_pct.median()),'from_start':float(df.FROM_START.median())}
shape={}
for n in (2,3,4,5):
    d=df[df.YRS==n]; tot=sum(d[f'Y{k}CapHit'] for k in range(1,n+1))
    w=np.array([(d[f'Y{k}CapHit']/tot).median() for k in range(1,n+1)]); w=w/w.sum()
    r=[float((d[f'Y{k}DeadCap']/d[f'Y{k}CapHit']).median()) for k in range(1,n+1)]
    b=float((sum(d[f'Y{k}SignBonus'] for k in range(1,n+1))/tot).median())
    shape[n]={'n':int(len(d)),'cap_share':[round(float(x),4) for x in w],'dead_ratio':[round(x,4) for x in r],'bonus_share':round(b,4)}
out['shape']=shape
# file's own caps 2011-2018; later seasons from NFL.com salary cap page (not in the uploaded file)
out['caps']={**{int(y):float(c)/1e6 for y,c in df.groupby('Year').sal_cap.first().items()},2019:188.2,2020:198.2,2021:182.5,2022:208.2,2023:224.8,2024:255.4,2025:279.2,2026:301.2}
json.dump(out,open('site/presets.json','w'),indent=0)
print(json.dumps(out['track']['ALL']),out['track']['QB'],out['track']['ST'],out['context'],json.dumps(shape,indent=0)[:900],out['caps'])
