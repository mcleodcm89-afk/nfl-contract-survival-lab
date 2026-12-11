"""Reproducible analysis for the NFL contract survival tool.
Input : Surv_at_Sign.csv (hand-collected Spotrac data). Output: site/model.json, site/contracts.json
Run   : python3 analysis.py      (numpy, pandas, scikit-learn; all seeds fixed)"""
import os, sys, json, warnings; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd, sklearn
from feats import *
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, log_loss
df=contracts(); G=full_grid(df); AR=G[G.atrisk==1]
NUM=['age','exp','draft_ord','av_prior','av_lt','app_prior','app_lt','gs_prior','gs_lt','new_tm','new_hc','prior_pct','late_sign','yrs','aav_pct','bonus_share','gtd_share','cap_k','dead_k','dead_ratio_k']
KD=[f'k{k}' for k in range(2,KMAX+1)]; PD_=[f'pos_{p}' for p in POS_LEVELS[1:]]
TF=NUM+['k','yrs_left','save_k']+[f'pos_{p}' for p in POS_LEVELS]
C=1.0; GB=dict(n_estimators=100,max_depth=3,learning_rate=0.03,subsample=0.8,min_samples_leaf=20,random_state=0)
def dummies(d):
    X=pd.DataFrame(index=d.index)
    for k in range(2,KMAX+1): X[f'k{k}']=(d.k==k).astype(float)
    for p in POS_LEVELS[1:]: X[f'pos_{p}']=(d.pos==p).astype(float)
    return X
def fit_logit(d):
    """returns raw-scale coefficients: intercept, NUM, k dummies, position dummies"""
    sc=StandardScaler().fit(d[NUM]); X=np.hstack([sc.transform(d[NUM]),dummies(d).values])
    m=LogisticRegression(C=C,max_iter=10000,tol=1e-8).fit(X,d.y)
    b=m.coef_[0].copy(); nb=len(NUM); braw=b[:nb]/sc.scale_
    return np.concatenate([[m.intercept_[0]-np.sum(braw*sc.mean_)],braw,b[nb:]]), b[:nb]
def lin_X(d): return np.hstack([np.ones((len(d),1)),d[NUM].values.astype(float),dummies(d).values])
def pred_logit(coef,d): return 1/(1+np.exp(-lin_X(d)@coef))
def X_tree(d):
    X=d[NUM+['k','yrs_left','save_k']].copy()
    for p in POS_LEVELS: X[f'pos_{p}']=(d.pos==p).astype(float)
    return X[TF]
def fit_gbm(d): return GradientBoostingClassifier(**GB).fit(X_tree(d),d.y)
class Life:
    def fit(s,d): s.t=d.groupby(['k','yrs']).y.mean(); s.g=d.groupby('k').y.mean(); return s
    def predict(s,d):
        v=s.t.reindex(pd.MultiIndex.from_frame(d[['k','yrs']])).values
        return np.where(np.isnan(v),s.g.reindex(d.k).values,v)

# ---------- 1. cross-validation (5-fold, grouped by player, 5 repeats) ----------
REP=5; oof={m:np.zeros((REP,len(G))) for m in ['life','logit','gbm']}
for r in range(REP):
    u=np.sort(G.pid.unique()); f=G.pid.map(dict(zip(u,np.random.RandomState(100+r).permutation(len(u))%5))).values
    for j in range(5):
        tr=G[(f!=j)&(G.atrisk==1)]; te=G[f==j]
        oof['life'][r,f==j]=Life().fit(tr).predict(te)
        oof['logit'][r,f==j]=pred_logit(fit_logit(tr)[0],te)
        oof['gbm'][r,f==j]=fit_gbm(tr).predict_proba(X_tree(te))[:,1]
def surv_tab(p,K):
    t=G.assign(s=1-p); t=t[t.k<=K]; S=t.groupby('cid').s.prod(); n=t.groupby('cid').size(); S=S[n==K]
    return S, G[G.k==K].set_index('cid').surv.reindex(S.index)
cv={}; ar=G.atrisk.values==1
for m,P in oof.items():
    r={'logloss':float(np.mean([log_loss(G.y[ar],p[ar].clip(1e-4,1-1e-4)) for p in P])),'auc_hazard':float(np.mean([roc_auc_score(G.y[ar],p[ar]) for p in P])),'by_year':[]}
    for K in range(1,KMAX+1):
        b=[];a=[]
        for p in P:
            S,o=surv_tab(p,K); b.append(np.mean((S-o)**2)); a.append(roc_auc_score(o,S))
        r['by_year'].append({'k':K,'n':int(len(o)),'observed':float(o.mean()),'brier':float(np.mean(b)),'auc':float(np.mean(a))})
    cv[m]=r
# calibration of out-of-fold logit predictions (pooled over repeats), quintiles of predicted survival
calib=[]
for K in (1,2,3):
    S=pd.concat([surv_tab(p,K)[0] for p in oof['logit']]); o=pd.concat([surv_tab(p,K)[1] for p in oof['logit']])
    q=pd.qcut(S,5,labels=False,duplicates='drop')
    for b in sorted(q.unique()): calib.append({'k':K,'bin':int(b),'pred':float(S[q==b].mean()),'obs':float(o[q==b].mean()),'n':int((q==b).sum()/REP)})

# ---------- 2. final fits on all data ----------
coef,bstd=fit_logit(AR); gbm=fit_gbm(AR)
names=['intercept']+NUM+KD+PD_
# cluster bootstrap by player (B=300)
B=300; rng=np.random.RandomState(2026); u=np.sort(AR.pid.unique()); idx={p:np.flatnonzero(AR.pid.values==p) for p in u}; boot=[]
for b in range(B):
    s=np.concatenate([idx[p] for p in rng.choice(u,len(u),replace=True)]); boot.append(fit_logit(AR.iloc[s])[0])
boot=np.array(boot)
def tree_json(est):
    t=est.tree_
    return {'f':t.feature.tolist(),'t':[float(x) for x in t.threshold],'l':t.children_left.tolist(),'r':t.children_right.tolist(),'v':[float(x) for x in t.value[:,0,0]]}
p0=AR.y.mean(); init=float(np.log(p0/(1-p0)))
raw=init+GB['learning_rate']*sum(e[0].predict(X_tree(AR).values) for e in gbm.estimators_)
assert np.allclose(1/(1+np.exp(-raw)),gbm.predict_proba(X_tree(AR))[:,1],atol=1e-9)
lt=AR.groupby(['yrs','k']).y.agg(['size','sum']).reset_index()
model={'meta':{'n_contracts':int(len(df)),'n_players':int(df.playerid.nunique()),'n_contract_years':int(len(AR)),'n_releases':int(AR.y.sum()),
               'years':[int(df.Year.min()),int(df.Year.max())],'kmax':KMAX,'sklearn':sklearn.__version__,'C':C,'gbm_params':GB,'boot_B':B},
 'pos_levels':POS_LEVELS,'draft_levels':list(DRAFT_ORD),
 'logit':{'names':names,'coef':coef.tolist(),'std_coef':dict(zip(NUM,bstd.tolist())),'boot':np.round(boot,7).tolist()},
 'gbm':{'features':TF,'init':init,'lr':GB['learning_rate'],'trees':[tree_json(e[0]) for e in gbm.estimators_],
        'importance':dict(zip(TF,gbm.feature_importances_.round(5).tolist()))},
 'life':[{'yrs':int(a),'k':int(b),'n':int(c),'events':int(d)} for a,b,c,d in lt.values],
 'life_k':[{'k':int(k),'n':int(n),'events':int(e)} for k,(n,e) in AR.groupby('k').y.agg(['size','sum']).iterrows()],
 'ranges':{c:{'min':float(AR[c].min()),'p05':float(AR[c].quantile(.05)),'mean':float(AR[c].mean()),'p95':float(AR[c].quantile(.95)),'max':float(AR[c].max())} for c in NUM},
 'pos_n':{p:int((df.pos==p).sum()) for p in POS_LEVELS},
 'cv':cv,'calib':calib}
import os; os.makedirs('site',exist_ok=True)
json.dump(model,open('site/model.json','w'),separators=(',',':'))
# ---------- 3. contracts for the "load a real contract" list + parity test ----------
S=static_row(df); rows=[]
for i,r in df.iterrows():
    n=int(r.YRS)
    rows.append({'id':int(i),'name':r.full_name,'year':int(r.Year),'team':r.TO,'pos':r.POS,'grp':r.pos,'age':int(r.AGE),'exp':int(r.EXP),'draft':r.DRAFT_POS,
      'av_prior':float(r.av_prior),'av_lt':round(float(r.av_lt),4),'app_prior':float(r.app_prior),'app_lt':float(r.app_lt),'gs_prior':float(r.gs_prior),'gs_lt':float(r.gs_lt),
      'new_tm':int(r.new_tm),'new_hc':int(r.new_hc),'prior_pct':float(r.prior_pct),'from_start':int(r.FROM_START),'sal_cap':int(r.sal_cap),'yrs':n,
      'cap':[float(r[f'Y{k}CapHit']) for k in range(1,n+1)],'dead':[float(r[f'Y{k}DeadCap']) for k in range(1,n+1)],
      'bonus':float(sum(r[f'Y{k}SignBonus'] for k in range(1,n+1))),'met':int(r.YRS_MET),'event':int(r.event)})
open('site/contracts.json','w').write('[\n'+',\n'.join(json.dumps(r,separators=(',',':')) for r in rows)+'\n]\n')
G.assign(h_logit=pred_logit(coef,G),h_gbm=gbm.predict_proba(X_tree(G))[:,1])[['cid','k','h_logit','h_gbm']].to_csv('parity_python.csv',index=False)
# ---------- report ----------
pd.set_option('display.width',200)
print(json.dumps(model['meta'])); print(pd.DataFrame({'raw':coef},index=names).round(4).T.to_string())
print(pd.Series(bstd,NUM).round(3).sort_values().to_string())
lo,hi=np.percentile(boot,[5,95],axis=0); print(pd.DataFrame({'coef':coef,'lo':lo,'hi':hi},index=names).round(3).to_string())
print(pd.Series(model['gbm']['importance']).sort_values(ascending=False).head(12))
for m in cv: print(m,round(cv[m]['logloss'],4),round(cv[m]['auc_hazard'],4),[(x['k'],x['n'],round(x['observed'],3),round(x['brier'],4),round(x['auc'],3)) for x in cv[m]['by_year']])
print(pd.DataFrame(calib).round(3).to_string())
print(os.path.getsize('site/model.json'),os.path.getsize('site/contracts.json'))
