"""Source-only translation of adj_causal()/adj_causal_w() from the authors' repository."""
import numpy as np
from scipy.stats import f


def lag_pairs(raw, mean, sd, endpoints):
    """150 lag-one transitions from pure-class consecutive source training rows.

    Short GSHP alarm episodes are joined at the regression stage. Every actual
    lagged pair stays within a single episode. The original uses one TE episode.
    """
    ordered = np.sort(endpoints)
    episodes = np.split(ordered, np.flatnonzero(np.diff(ordered) != 1)+1)
    pairs, remaining = [], 150
    for rows in episodes:
        if len(rows)<7:
            continue
        x = (raw[rows].astype(np.float64)-mean)/sd
        smoothed = (x[:-2]+x[1:-1]+x[2:])/3
        delta = np.diff(smoothed,axis=0)
        series = np.hstack((smoothed[2:-1], (delta[:-2]+delta[1:-1]+delta[2:])/3))
        take = min(remaining,len(series)-1)
        pairs.append((series[:take],series[1:take+1]))
        remaining -= take
        if remaining == 0:
            break
    if remaining:
        raise ValueError("Need 150 in-episode lag pairs for graph fitting")
    return tuple(np.concatenate(items) for items in zip(*pairs))


def granger(response, own_lag, other_lag):
    """Same lag-one nested OLS/SSR F test as statsmodels, with a neutral result
    for rank-deficient and constant channels for which an F test is undefined.
    """
    base = np.stack((np.ones_like(own_lag),own_lag),axis=1)
    expanded = np.column_stack((base,other_lag))
    b,_,rb,_=np.linalg.lstsq(base,response,rcond=None)
    ex,_,re,_=np.linalg.lstsq(expanded,response,rcond=None)
    rss=np.square(response-expanded@ex).sum()
    restricted=np.square(response-base@b).sum()
    if rb!=2 or re!=3 or rss <= np.finfo(float).eps*max(1,np.square(response-response.mean()).sum()):
        return 0.,1.,False
    ff=max(0.,(restricted-rss)/rss*(len(response)-3))
    return ff, float(f.sf(ff,1,len(response)-3)),True


def fit_graph(raw, train, mean, sd, aux=19):
    labels=train["label"]
    paired=[lag_pairs(raw,mean,sd,train["endpoint"][labels==c]) for c in range(6)]
    previous=np.vstack([v[0] for v in paired[1:]])
    current=np.vstack([v[1] for v in paired[1:]])
    d=previous.shape[1]
    ground=2*d
    total=ground+6+aux
    p_inter=np.empty((d,d))
    stat_inter=np.empty((d,d))
    p_class=np.ones((6+aux,d))
    stat_class=np.ones_like(p_class)
    undef_inter=undef_class=0
    for row in range(d):
        for col in range(d):
            ff,p,valid=granger(current[:,row],previous[:,row],previous[:,col])
            p_inter[row,col],stat_inter[row,col]=p,1-abs(ff)
            undef_inter+=int(not valid)
    for c in range(1,6):
        for j in range(d):
            ff,p,valid=granger(paired[c][1][:,j],paired[c][0][:,j],paired[0][0][:,j])
            p_class[c,j],stat_class[c,j]=p,abs(ff)
            undef_class+=int(not valid)
    # Authors use p < threshold in IA, p > threshold in IF1. The latter
    # captures dissimilarity from the normal reference in their public code.
    mask=np.zeros((total,total),dtype="f4")
    weights=np.zeros_like(mask)
    mask[:ground,:ground]=np.tile(p_inter<1e-7,(2,2))
    pos,neg=np.maximum(stat_inter,0), np.maximum(-stat_inter,0)
    weights[:ground,:ground]=np.block([[pos,neg],[neg,pos]])
    mask[ground:,:ground]=np.tile(p_class>0.1,(1,2))
    weights[ground:,:ground]=np.tile(stat_class,(1,2))
    for m in (mask,weights):
        m[ground:ground+6,ground:ground+6]=np.eye(6)
        m[ground+6:,ground+6:]=1
    audit=dict(strategy="FIGNN-C, Table V/VI and authors' adj_causal/adj_causal_w",
               source_only=True,lag=1,source_pairs_per_class=150,interaction_p_lt=1e-7,
               class_reference_p_gt=0.1,degenerate_interaction_tests=undef_inter,
               degenerate_class_tests=undef_class)
    return mask, weights, audit
