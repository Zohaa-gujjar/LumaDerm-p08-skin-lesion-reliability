"""Independent re-computation of the headline test results, numpy only.

Uses the saved raw logits in results/test/ and NOT final_analysis.py or reliability.py, so a bug
there would show up here. The parts marked exploratory were added AFTER the test run; they change
no decision. Run:  python verify_test_results.py > results/test_analysis/verification.txt
"""
import numpy as np,yaml,json,pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import roc_auc_score
from scipy.optimize import minimize_scalar
sm=lambda z:(lambda e:e/e.sum(1,keepdims=True))(np.exp(z-z.max(1,keepdims=True)))
c=yaml.safe_load(open('configs/final_system.yaml')); y=np.load('results/test/labels.npy').astype(int); M=[0,2,3]; mal=np.isin(y,M)
L=lambda r:sm(np.load(f'results/test/{r}.npy').astype(float))
b3=[L(f'B3_seed{s}') for s in range(5)]; m=np.mean(b3,0); f=sm(np.log(m)/c['temperature']); p=f.argmax(1)
bal=lambda p,y:np.mean([(p[y==k]==k).mean() for k in np.unique(y)])
print('counts',np.bincount(y)); print('final acc %.4f bal %.4f errors %d'%((p==y).mean(),bal(p,y),(p!=y).sum()))
def dec(f,tm,tc):
    s=f[:,M].sum(1); a=f.argmax(1); sus=(s>=tm)|np.isin(a,M); d=~sus&(f.max(1)<tc); return sus,d,~sus&~d
sus,d,au=dec(f,c['tau_malignant'],c['tau_conf'])
print('caught',(sus&mal).sum(),'deferred cancers',(d&mal).sum(),'cleared',(au&mal).sum(),'of',mal.sum(),'| flagged',sus.sum(),'PPV %.3f'%(mal[sus].mean()),'| false alarms',(sus&~mal).sum(),'of',(~mal).sum(),'| deferred',d.sum(),'auto',au.sum(),'auto acc %.4f'%(p[au]==y[au]).mean())
print('cleared by class',np.bincount(y[au&mal],minlength=4),'argmax benign cancers',(mal&~np.isin(p,M)).sum())
print('flag recall by class',[(k,round(sus[y==k].mean(),3)) for k in M],'cancer rate among auto %.4f'%mal[au].mean())
S=f>=1-c['conformal_q_lac']; print('LAC cov',S[np.arange(len(y)),y].mean())
mel_sets=S[y==0]; print('true mel: wrong argmax but mel in set',((p[y==0]!=0)&mel_sets[:,0]).sum())
# flag built the same way for other models (exploratory)
yv=np.load('results/B3_seed0/labels.npy').astype(int)
def build(v,t):
    T=minimize_scalar(lambda lt:-np.log(np.clip(sm(np.log(np.clip(v,1e-12,1))/np.exp(lt))[np.arange(len(yv)),yv],1e-12,1)).mean(),bounds=(-3,3),method='bounded').x
    g=lambda q:sm(np.log(np.clip(q,1e-12,1))/np.exp(T)); V,Q=g(v),g(t); ms=np.sort(V[np.isin(yv,M)][:,M].sum(1)); tm=ms[3]
    s=(Q[:,M].sum(1)>=tm)|np.isin(Q.argmax(1),M); return round(float(np.exp(T)),3),round(float(tm),3),round(s[mal].mean(),3),round(s[~mal].mean(),3),round(roc_auc_score(mal,Q[:,M].sum(1)),3)
V=lambda r:sm(np.load(f'results/{r}/val_logits.npy').astype(float))
print('flag (T,tau,recall,false alarm,AUROC):')
for r in ['B0_seed0','B0_seed1','B0_seed2']+[f'B3_seed{s}' for s in range(5)]+['B3_vit_seed0']: print('  ',r,build(V(r),L(r)))
print('   ensemble',build(np.mean([V(f'B3_seed{s}') for s in range(5)],0),m))
# vit vs final
vit=L('B3_vit_seed0').argmax(1); rng=np.random.default_rng(0); D=[]
for i in rng.integers(0,len(y),(1000,len(y))): D.append((bal(p[i],y[i])-bal(vit[i],y[i]),(p[i]==y[i]).mean()-(vit[i]==y[i]).mean()))
print('final-ViT bal',bal(p,y)-bal(vit,y),np.percentile(np.array(D)[:,0],[2.5,97.5]),'acc',np.percentile(np.array(D)[:,1],[2.5,97.5]))
# difficult subset
b0=np.mean([L(f'B0_seed{s}') for s in range(3)],0); tr=b0[np.arange(len(y)),y]; o=b0.copy(); o[np.arange(len(y)),y]=-1
Df=(b0.argmax(1)!=y)|(tr-o.max(1)<.2); print('difficult',Df.sum(),'easy per class',np.bincount(y[~Df],minlength=7))
bi=[L(f'B0_indep_seed{s}').argmax(1) for s in (3,4)]
for n,k in (('difficult',Df),('easy',~Df)): print(n,'indep acc',np.mean([(q[k]==y[k]).mean() for q in bi]),'final',(p[k]==y[k]).mean(),'errors',(p[k]!=y[k]).sum())
# classes split: net gains in images
print('overall bal: B0_indep',np.mean([bal(q,y) for q in bi]),'per class',np.mean([[ (q[y==k]==k).mean() for k in range(7)] for q in bi],0).round(3))
# border
b=np.load('results/test_analysis/border_share.npy'); e=p!=y; hi=b>json.load(open('results/test_analysis/border_attention.json'))['uniform_reference']
t=[[ (hi&e).sum(),(~hi&e).sum()],[(hi&~e).sum(),(~hi&~e).sum()]]; print('border table',t,'fisher',fisher_exact(t)); print('high-border err rate',e[hi].mean(),'others',e[~hi].mean(),'classes hi',np.bincount(y[hi],minlength=7),'err hi true',np.bincount(y[hi&e],minlength=7))
print('cleared cancers conf',np.sort(f.max(1)[au&mal])[::-1].round(2))
print('always-nv acc',(y==1).mean()); w=[L(f'B1_wce_seed{s}').argmax(1) for s in range(3)]

# mutual information and MC dropout on top of the ensemble (exploratory)
H = lambda q: -(q * np.log(np.clip(q, 1e-12, 1))).sum(-1)
def aurc(conf, ok):
    e = (~ok[np.argsort(-conf, kind='stable')]).astype(float); return (np.cumsum(e) / np.arange(1, len(e) + 1)).mean()
Q = [np.load(f'results/test/B3_seed{s}_mcd.npy').astype(float) for s in range(5)]
mi = H(m) - H(np.array(b3)).mean(0); okm = m.argmax(1) == y; a = np.mean([q.mean(0) for q in Q], 0)
print('ensemble AURC msp %.4f, by mutual information %.4f' % (aurc(m.max(1), okm), aurc(-mi, okm)))
print('mean MI: ensemble %.4f, MC dropout %.4f' % (mi.mean(), np.mean([(H(q.mean(0)) - H(q).mean(0)).mean() for q in Q])))
print('MC dropout on all five networks: AURC %.4f' % aurc(a.max(1), a.argmax(1) == y))
