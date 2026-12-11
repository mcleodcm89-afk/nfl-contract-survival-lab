import numpy as np, pandas as pd
from load import load
DRAFT_ORD={'T10':1,'LATE1':2,'EARLY2':3,'LATE2':4,'THIRD':5,'FOURTH':6,'FIFTH':7,'SIXTH':8,'SEVENTH':9,'UD':10}
POSMAP={'K':'ST','P':'ST','LS':'ST'}
POS_LEVELS=['DB','DE','DT','FB','IOL','LB','QB','RB','ST','T','TE','WR']
KMAX=5
STATIC=['age','exp','draft_ord','av_prior','av_lt','app_prior','app_lt','gs_prior','gs_lt','new_tm','new_hc','prior_pct','late_sign','yrs','aav_pct','bonus_share','gtd_share']
TV=['k','yrs_left','cap_k','dead_k','save_k','dead_ratio_k']
def contracts():
    df=load()
    df=df[df.full_name!='Cary Williams'].reset_index(drop=True)   # Y2 dead cap = $333,333,334 (data-entry error)
    df['pos']=df.CAT.replace(POSMAP)
    return df
def static_row(df):
    o=pd.DataFrame(index=df.index)
    o['age']=df.AGE; o['exp']=df.EXP; o['draft_ord']=df.DRAFT_POS.map(DRAFT_ORD)
    for c in ['av_prior','av_lt','app_prior','app_lt','gs_prior','gs_lt','new_tm','new_hc','prior_pct']: o[c]=df[c]
    o['late_sign']=np.log1p(df.FROM_START.clip(lower=0))
    o['yrs']=df.YRS
    tot=sum(df[f'Y{k}CapHit'].fillna(0) for k in range(1,8))
    o['aav_pct']=100*tot/df.YRS/df.sal_cap
    o['bonus_share']=sum(df[f'Y{k}SignBonus'].fillna(0) for k in range(1,8))/tot
    o['gtd_share']=(df.Y1DeadCap/tot).clip(upper=1)
    return o
def tv_row(df,k):
    o=pd.DataFrame(index=df.index)
    cap=df[f'Y{k}CapHit']; dead=df[f'Y{k}DeadCap']
    o['k']=k; o['yrs_left']=df.YRS-k
    o['cap_k']=100*cap/df.sal_cap; o['dead_k']=100*dead/df.sal_cap
    o['save_k']=100*(cap-dead)/df.sal_cap
    o['dead_ratio_k']=(dead/cap).clip(upper=3)
    return o
def person_period(df):
    S=static_row(df); parts=[]
    for k in range(1,KMAX+1):
        m=(df.YRS>=k)&(df.YRS_MET>=k-1)
        p=pd.concat([S[m],tv_row(df[m],k)],axis=1)
        p['pos']=df.pos[m]; p['cid']=df.index[m]; p['pid']=df.playerid[m]
        p['y']=((df.YRS_MET[m]==k-1)&(df.event[m]==1)).astype(int)
        parts.append(p)
    return pd.concat(parts,ignore_index=True)

def full_grid(df):
    """every contract-year k<=min(YRS,KMAX) for every contract (all covariates are known at signing)"""
    S=static_row(df); parts=[]
    for k in range(1,KMAX+1):
        m=(df.YRS>=k)
        p=pd.concat([S[m],tv_row(df[m],k)],axis=1)
        p['pos']=df.pos[m]; p['cid']=df.index[m]; p['pid']=df.playerid[m]
        p['atrisk']=(df.YRS_MET[m]>=k-1).astype(int)
        p['y']=((df.YRS_MET[m]==k-1)&(df.event[m]==1)).astype(int)
        p['surv']=(df.YRS_MET[m]>=k).astype(int)   # observed: completed year k
        parts.append(p)
    return pd.concat(parts,ignore_index=True)
