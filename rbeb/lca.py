"""Latent class cross-check of the recall estimate (Hui-Walter design; Extended Data Fig. 3c).

Population per city: cells built in 2016 and 2017. Three binary removal tests: O (building maps), R (Sentinel-1 drop beyond
the q-th percentile), S (Sentinel-2 NIR+SWIR brightening beyond the (100-q)-th percentile). Two latent classes; prevalence
per city; sensitivity and specificity per test, shared across cities or per region; optional R-S dependence.
Fit by maximum likelihood on the 8 test-pattern counts per city. Writes results/lca.json."""
import json

import numpy as np
from scipy.optimize import minimize

from .common import cities, city_dir, log, results_dir

PAT = np.array([[o, r, s] for o in (0, 1) for r in (0, 1) for s in (0, 1)])   # 8 patterns


def counts(c, q=1.0):
    X = np.load(city_dir(c) / f'refs_q{q}.npz')['X'].astype(int)
    return [int(((X == p).all(1)).sum()) for p in PAT]


def pattern_probs(theta, groups_of_city, ncity, ngroup, dep):
    """theta: logit prevalence per city, then per group: logit Se(O,R,S), logit Sp(O,R,S), then optional dep terms."""
    sig = lambda x: 1 / (1 + np.exp(-x))
    pi = sig(theta[:ncity]); k = ncity
    se = sig(theta[k:k + 3 * ngroup]).reshape(ngroup, 3); k += 3 * ngroup
    sp = sig(theta[k:k + 3 * ngroup]).reshape(ngroup, 3); k += 3 * ngroup
    out = np.zeros((ncity, 8)); P1 = np.zeros((ncity, 8)); P0 = np.zeros((ncity, 8))
    for c in range(ncity):
        g = groups_of_city[c]; a, b = se[g], sp[g]
        p1 = np.prod(np.where(PAT == 1, a, 1 - a), 1); p0 = np.prod(np.where(PAT == 1, 1 - b, b), 1)
        if dep:
            # covariance between R and S within each class, bounded so probabilities stay valid
            c1 = sig(theta[k]) * (min(a[1], a[2]) - a[1] * a[2]); c0 = sig(theta[k + 1]) * (min(b[1], b[2]) - b[1] * b[2])
            sgn = np.where(PAT[:, 1] == PAT[:, 2], 1, -1)
            p1 = p1 + sgn * c1 * np.where(PAT[:, 0] == 1, a[0], 1 - a[0])
            p0 = p0 + sgn * c0 * np.where(PAT[:, 0] == 1, 1 - b[0], b[0])
        out[c] = pi[c] * p1 + (1 - pi[c]) * p0; P1[c] = p1; P0[c] = p0
    pattern_probs.last = (P1, P0)
    return out, pi, se, sp


def fit(counts, groups_of_city=None, dep=False, seed=0):
    counts = np.asarray(counts, float); ncity = len(counts)
    if groups_of_city is None: groups_of_city = np.zeros(ncity, int)
    ngroup = int(max(groups_of_city)) + 1
    def nll(th):
        p, *_ = pattern_probs(th, groups_of_city, ncity, ngroup, dep)
        return -(counts * np.log(np.clip(p, 1e-300, 1))).sum()
    rng = np.random.default_rng(seed); best = None
    for trial in range(6):
        th0 = np.concatenate([np.full(ncity, -5.0) + rng.normal(0, .3, ncity),
                              np.tile([0.0, 0.5, 0.5], ngroup) + rng.normal(0, .5, 3 * ngroup),
                              np.tile([4.0, 3.0, 3.0], ngroup) + rng.normal(0, .3, 3 * ngroup),
                              ([0.0, 0.0] if dep else [])])
        r = minimize(nll, th0, method='L-BFGS-B', options=dict(maxiter=5000))
        if best is None or r.fun < best.fun: best = r
    p, pi, se, sp = pattern_probs(best.x, groups_of_city, ncity, ngroup, dep); P1, P0 = pattern_probs.last
    post = pi[:, None] * P1 / np.clip(p, 1e-300, None)
    exp = p * counts.sum(1, keepdims=True)
    g2 = 2 * np.nansum(np.where(counts > 0, counts * np.log(counts / exp), 0))
    npar = len(best.x)
    return dict(nll=best.fun, aic=2 * best.fun + 2 * npar, npar=npar, G2=g2, df=ncity * 7 - npar,
                pi=pi, se=se, sp=sp, expected=exp, post=post, P1=P1, P0=P0)




def run(slugs, nboot=10):
    reg = cities().set_index('slug').region; R = sorted(set(reg[c] for c in slugs)); g = np.array([R.index(reg[c]) for c in slugs])
    C = np.array([counts(c) for c in slugs]); out = {'regions': R}
    summ = lambda m: dict(aic=float(m['aic']), G2=float(m['G2']), df=int(m['df']), se=np.round(m['se'], 4).tolist(), sp=np.round(m['sp'], 5).tolist())
    for name, kw in (('shared, independent', {}), ('shared, R-S dependence', dict(dep=True)), ('per-region, independent', dict(groups_of_city=g)),
                     ('per-region, R-S dependence', dict(groups_of_city=g, dep=True))):
        out[name] = summ(fit(C, **kw)); log('LCA', name, out[name]['se'])
    rng = np.random.default_rng(0); B = []
    for b in range(nboot):
        ii = rng.integers(0, len(slugs), len(slugs)); m = fit(C[ii], dep=True, seed=b); B.append(np.concatenate([m['se'][0], m['sp'][0]]))
    out['bootstrap_se_sp_95'] = np.percentile(np.array(B), [2.5, 97.5], 0).tolist()
    json.dump(out, open(results_dir() / 'lca.json', 'w'), indent=1)
    return out
