"""Location of removal (Methods eq. 7, Fig. 4, Extended Data Fig. 9).

Case-control sample per core: every detected removal (2018-2022) and up to 25,000 built cells that were not removed,
with sampling weights restoring population proportions. Weighted logistic regression with city fixed effects, fitted
separately for informal settlements and other neighbourhoods, for radar-confirmed removal (y) and all detected removal
(yo); city bootstrap. Response curves are observed / expected removals in bins, where the expected count is each cell's
city-and-type baseline rate. Writes results/location_*.json|csv and data/derived/location_sample.parquet."""
import json

import numpy as np
import pandas as pd

from .common import cfg, cities, city_dir, data_dir, log, results_dir
from .labels import features, NAMES
from . import labels as LB

VARS = ['ldc', 'h', 'hgap', 'fnb', 'lroad', 'lrail', 'lwater', 'slope']
LABELS = dict(ldc='distance to centre (log)', h='own height', hgap='height gap to 525 m neighbourhood', fnb='neighbourhood built share',
              lroad='distance to main road, 2017 (log)', lrail='distance to railway, 2017 (log)', lwater='distance to water (log)', slope='slope')


def city_sample(c, n0=25000, seed=1):
    X, built = features(c); names = LB.NAMES; n = int(np.sqrt(len(built)))
    lab = np.load(city_dir(c) / 'label.npz')['label']; e = np.load(city_dir(c) / 'events.npz'); cls, yr, passed = e['cls'], e['yr'], e['passed']
    cv = np.load(city_dir(c) / 'cov.npz')
    rr, cc = np.divmod(np.arange(n * n), n); dc = np.hypot(rr - n / 2, cc - n / 2) * .025          # km from core centre
    pop = built & (lab >= 0)
    rem = np.isin(cls, (3, 4)) & np.isin(yr, cfg()['detection']['removal_years'])
    col = lambda k: X[:, names.index(k)]
    D = pd.DataFrame(dict(ldc=np.log(dc + .1), h=col('h'), hgap=col('h_21') - col('h'), fnb=col('f_21'),
                          lroad=np.log(cv['d_major_pre'].ravel() + 25), lrail=np.log(cv['d_rail_pre'].ravel() + 25),
                          lwater=np.log(cv['d_water'].ravel() + 25), slope=cv['slope'].ravel(),
                          near_infra=np.minimum(np.minimum(cv['d_major'].ravel(), cv['d_rail'].ravel()), cv['d_second'].ravel()) <= 50,
                          dep=lab, y=rem & passed & pop, yo=rem & pop))[pop]
    out = []
    for s in (0, 1):
        d = D[D.dep == s]
        if len(d) < 2000: continue
        ev = d[d.yo]; ne = d[~d.yo]; k = min(n0, len(ne)); ne = ne.sample(k, random_state=seed)
        out += [ev.assign(w=1.0), ne.assign(w=len(d[~d.yo]) / k)]
    return pd.concat(out).assign(city=c)


def sample(slugs):
    f = data_dir() / 'derived' / 'location_sample.parquet'
    if f.exists(): return pd.read_parquet(f)
    reg = cities().set_index('slug').region
    S = pd.concat([city_sample(c).assign(region=reg[c]) for c in slugs], ignore_index=True)
    f.parent.mkdir(exist_ok=True); S.to_parquet(f); return S


def _fit(d, ycol, cid):
    from sklearn.linear_model import LogisticRegression
    k = cid.max() + 1; Dm = np.zeros((len(d), k), np.float32); Dm[np.arange(len(d)), cid] = 1
    X = np.hstack([d[VARS].values, Dm]); y = d[ycol].values.astype(int)
    if y.sum() < 20: return np.full(len(VARS), np.nan)
    m = LogisticRegression(C=50, max_iter=300, fit_intercept=False).fit(X, y, sample_weight=d.w.values)
    return m.coef_[0][:len(VARS)]


def fit(S, nboot=120, thin=6000, seed=0):
    rng = np.random.default_rng(seed)
    ne = S[~S.yo]; parts = []
    for _, d in ne.groupby(['city', 'dep']):                  # thin non-removed cells further, keeping weights consistent
        k = min(len(d), thin); parts.append(d.sample(k, random_state=1).assign(w=d.w.iloc[0] * len(d) / k))
    S = pd.concat([S[S.yo]] + parts, ignore_index=True)
    mu, sd = S[VARS].mean(), S[VARS].std(); S[VARS] = ((S[VARS] - mu) / sd).astype(np.float32)
    codes = {c: i for i, c in enumerate(S.city.unique())}; groups = {c: g for c, g in S.groupby('city')}; cl = list(groups)
    res = {}
    for ycol in ('y', 'yo'):
        pt = {s: _fit(S[S.dep == s], ycol, S[S.dep == s].city.map(codes).values) for s in (0, 1)}
        B = {0: [], 1: []}
        for _ in range(nboot):
            d = pd.concat([groups[c].assign(cid=i) for i, c in enumerate(rng.choice(cl, len(cl)))])
            for s in (0, 1): B[s].append(_fit(d[d.dep == s], ycol, d[d.dep == s].cid.values))
        B = {s: np.array(B[s]) for s in (0, 1)}; res[ycol] = {}
        for j, v in enumerate(VARS):
            res[ycol][v] = dict(other=float(pt[0][j]), ci_other=np.nanpercentile(B[0][:, j], [2.5, 97.5]).tolist(),
                                dep=float(pt[1][j]), ci_dep=np.nanpercentile(B[1][:, j], [2.5, 97.5]).tolist(),
                                diff=float(pt[1][j] - pt[0][j]), ci_diff=np.nanpercentile(B[1][:, j] - B[0][:, j], [2.5, 97.5]).tolist())
        log('location model', ycol, {v: (round(res[ycol][v]['other'], 2), round(res[ycol][v]['dep'], 2)) for v in VARS})
    return res, mu, sd


def near_infra(S, nboot=300, seed=0):
    """Share of radar-confirmed removed cells within 50 m of a main/secondary road or railway, against all built cells."""
    rng = np.random.default_rng(seed); out = {}
    for s in (0, 1):
        d = S[S.dep == s].assign(wn=lambda x: x.w * x.near_infra, yn=lambda x: x.y & x.near_infra)
        g = d.groupby('city').agg(ny=('y', 'sum'), nyn=('yn', 'sum'), w=('w', 'sum'), wn=('wn', 'sum'))
        st = lambda w: ((w @ g.nyn) / max(w @ g.ny, 1), (w @ g.wn) / (w @ g.w))
        a, b0 = st(np.ones(len(g))); B = []
        for _ in range(nboot):
            w = np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g)).astype(float); x, y = st(w); B.append(x / y)
        out[s] = dict(removed=float(a), all_built=float(b0), ratio=float(a / b0), ci_ratio=np.nanpercentile(B, [2.5, 97.5]).tolist(), n=int(g.ny.sum()))
    return out


def response_curves(S, nboot=300, seed=7):
    """Observed / expected radar-confirmed removals by bins of distance and height gap (Fig. 4a-f)."""
    rng = np.random.default_rng(seed); S = S.copy(); S['wy'] = S.w * S.y
    base = (S.groupby(['city', 'dep']).wy.sum() / S.groupby(['city', 'dep']).w.sum()).rename('p').reset_index()
    S = S.merge(base, on=['city', 'dep']); S['wp'] = S.w * S.p
    de = np.log(np.array([0, 100, 250, 500, 1000, 2000, 4000, 1e7]) + 25); he = np.array([-1e3, -4, -2, -1, 0, 1, 2, 4, 1e3]); R = {}
    for v, edges in (('lroad', de), ('lrail', de), ('lwater', de), ('hgap', he)):
        S['b'] = np.digitize(S[v], edges[1:-1])
        for s in (0, 1):
            g = S[S.dep == s].groupby(['city', 'b'])[['wy', 'wp']].sum().unstack(fill_value=0); WY, WP = g['wy'].values, g['wp'].values
            bs = np.array([WY[i].sum(0) / WP[i].sum(0) for i in rng.integers(0, len(WY), (nboot, len(WY)))])
            nb = S[S.dep == s].groupby('b').y.sum().reindex(g['wy'].columns).fillna(0).values
            R[f'{v}|{s}'] = dict(b=list(map(int, g['wy'].columns)), edges=edges.tolist(), est=(WY.sum(0) / WP.sum(0)).tolist(),
                                 lo=np.percentile(bs, 2.5, 0).tolist(), hi=np.percentile(bs, 97.5, 0).tolist(), n=nb.tolist())
    S['dl'] = np.minimum(S.lroad, S.lrail); e1 = np.log(np.array([0, 100, 300, 1000, 3000, 1e7]) + 25); e2 = np.array([-1e3, -3, -1, 1, 3, 1e3])
    S['i'] = np.digitize(S.dl, e1[1:-1]); S['j'] = np.digitize(S.hgap, e2[1:-1]); H2 = {}
    for s in (0, 1):
        g = S[S.dep == s].groupby(['j', 'i'])[['wy', 'wp', 'y']].sum()
        H2[str(s)] = dict(rr=(g.wy / g.wp).unstack().values.tolist(), n=g.y.unstack().values.tolist())
    return dict(resp=R, risk2d=H2)


def run(slugs, nboot=120):
    R = results_dir(); S = sample(slugs); log('location sample', len(S), 'rows')
    res, mu, sd = fit(S.copy(), nboot)
    out = dict(results=res, near_infra=near_infra(S), mean=mu.to_dict(), sd=sd.to_dict(), labels=LABELS)
    json.dump(out, open(R / 'location_model.json', 'w'), indent=1, default=float)
    json.dump(response_curves(S), open(R / 'location_response.json', 'w'), default=float)
    log('near infrastructure (50 m):', out['near_infra'])
    return out
