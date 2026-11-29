"""Group-aware evaluation without scipy/sklearn; no test-fold hyperparameter selection."""
import math
import numpy as np


def group_folds(groups,k=5,seed=42):
    groups=np.asarray(groups);unique=np.unique(groups)
    if len(unique)<k:raise ValueError('Not enough independent conversations')
    rng=np.random.default_rng(seed);rng.shuffle(unique)
    return [np.flatnonzero(np.isin(groups,u)) for u in np.array_split(unique,k)]


def ridge_fit_predict(X,y,Xtest,alpha):
    mu=X.mean(0);sd=X.std(0);sd[sd<1e-10]=1
    A=np.column_stack([(X-mu)/sd,np.ones(len(X))])
    B=np.column_stack([(Xtest-mu)/sd,np.ones(len(Xtest))])
    penalty=alpha*np.eye(A.shape[1]);penalty[-1,-1]=0
    beta=np.linalg.solve(A.T@A+penalty,A.T@y)
    return B@beta


def nested_ridge(X,y,groups,alphas=(.01,.1,1.,10.,100.),k=5,seed=42):
    """Choose alpha exclusively within each outer TRAIN fold."""
    X,y,groups=np.asarray(X),np.asarray(y),np.asarray(groups)
    oof=np.full(len(y),np.nan);selected=[]
    for te in group_folds(groups,k,seed):
        tr=np.setdiff1d(np.arange(len(y)),te)
        inner=group_folds(groups[tr],min(4,len(np.unique(groups[tr]))),seed)
        sse=[]
        for alpha in alphas:
            score=0
            for va_rel in inner:
                fit_rel=np.setdiff1d(np.arange(len(tr)),va_rel)
                pred=ridge_fit_predict(X[tr[fit_rel]],y[tr[fit_rel]],X[tr[va_rel]],alpha)
                score+=float(((y[tr[va_rel]]-pred)**2).sum())
            sse.append(score)
        alpha=alphas[int(np.argmin(sse))];selected.append(float(alpha))
        oof[te]=ridge_fit_predict(X[tr],y[tr],X[te],alpha)
    r2=1-float(((y-oof)**2).sum()/((y-y.mean())**2).sum())
    return dict(r2=r2,selected_alphas=selected,predictions=oof.tolist())


def cluster_bootstrap_difference(correct_a,correct_b,groups,n=2000,seed=42):
    groups=np.asarray(groups);d=np.asarray(correct_a,float)-np.asarray(correct_b,float)
    unique,inv=np.unique(groups,return_inverse=True)
    sizes=np.bincount(inv);sums=np.bincount(inv,weights=d)
    rng=np.random.default_rng(seed);draws=[]
    for _ in range(n):
        idx=rng.integers(0,len(unique),len(unique));draws.append(sums[idx].sum()/sizes[idx].sum())
    return dict(difference=float(d.mean()),ci95=np.quantile(draws,[.025,.975]).tolist(),conversations=len(unique))


def mcnemar_exact(pred_a,pred_b,y):
    a=np.asarray(pred_a)==y;b=np.asarray(pred_b)==y
    n01=int((~a&b).sum());n10=int((a&~b).sum());n=n01+n10
    if not n:return dict(n01=0,n10=0,p=1.)
    tail=sum(math.exp(math.lgamma(n+1)-math.lgamma(j+1)-math.lgamma(n-j+1)-n*math.log(2))
             for j in range(min(n01,n10)+1))
    return dict(n01=n01,n10=n10,p=min(1.,2*tail),note='Turn-level descriptive test; cluster CI is primary')
