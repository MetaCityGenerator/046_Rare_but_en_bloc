"""What happens to removed land (Fig. 5, Extended Data Fig. 10).

1. State in 2023 of each removed cell (2018-2022), weighted by its probability of being a true removal (S1, r = 0.65):
   rebuilt taller (mean height >= 3 m above the pre-removal mean), rebuilt similar, vegetated (still empty, NDVI up by
   >= 0.05) or bare. Patch shape (corridor / areal / small) of 8-connected removal patches.
2. Share rebuilt by year of removal (radar-confirmed removals).
3. Heights of new and removed buildings (radar-confirmed, after removing the city-wide yearly median shift of stable
   cells), by the label of the surrounding 250-m block; the same with Sentinel-1 VV level as an independent check.
4. Same-block height change (blocks with >= 2 removed and >= 2 new radar-confirmed cells) and rebuilt-in-place gain.
Writes results/aftermath_*.json|csv and data/derived/heights.parquet."""
import json

import numpy as np
import pandas as pd
from scipy import ndimage

from .analysis import cell_weights
from .common import cfg, cities, city_dir, data_dir, log, results_dir
from .detect import YEARS, dvv

YRS = cfg()['detection']['removal_years']; K = cfg()['grid']['cell_k']


def _cell_heights(c):
    z = np.load(city_dir(c) / 'obt.npz'); P = z['P']; H = z['H'].astype(np.float32); T, N, _ = P.shape; n = N // K
    Hb = np.where(P >= 100, H, np.nan).reshape(T, n, K, n, K)
    with np.errstate(all='ignore'): Hc = np.nanmean(Hb, axis=(2, 4)).reshape(T, -1)
    F = (P.astype(np.float32) / 200).reshape(T, n, K, n, K).mean((2, 4)).reshape(T, -1)
    return F, Hc


def blocklab(lab, k=10):
    """Label of the surrounding 250-m block (majority of labelled cells; 3 x 3 blocks if the block has < 5)."""
    n = int(np.sqrt(lab.size)); pl = lab.reshape(n, n).astype(float); ok = np.isin(pl, (0, 1)); d = (pl == 1) & ok; m = n // k
    nd = d.reshape(m, k, m, k).sum((1, 3)).astype(float); nk = ok.reshape(m, k, m, k).sum((1, 3)).astype(float)
    nd3 = ndimage.uniform_filter(nd, 3, mode='constant') * 9; nk3 = ndimage.uniform_filter(nk, 3, mode='constant') * 9
    out = np.where(nk >= 5, nd / np.maximum(nk, 1) >= .5, np.where(nk3 >= 5, nd3 / np.maximum(nk3, 1) >= .5, -1)).astype(int)
    return np.kron(out, np.ones((k, k), int)).ravel()


def city(c, region, rng):
    cd = city_dir(c); F, Hc = _cell_heights(c); n = int(np.sqrt(F.shape[1]))
    e = np.load(cd / 'events.npz'); cls, yr, passed, evaluable = e['cls'], e['yr'].astype(int), e['passed'], e['evaluable']
    VV = np.load(cd / 's1.npz')['VV']; VV = VV.reshape(len(VV), -1)
    R2 = np.load(cd / 's2.npz')['R']; R2 = R2.reshape(R2.shape[0], R2.shape[1], -1)
    ndvi = (R2[:, 2] - R2[:, 1]) / np.maximum(R2[:, 2] + R2[:, 1], 1)
    lab = np.load(cd / 'label.npz')['label']; blab = blocklab(lab)
    ev = np.where(np.isin(cls, (3, 4)) & np.isin(yr, YRS))[0]
    ps, ok = passed[ev], evaluable[ev]; f = ps[ok].mean() if ok.any() else np.nan
    w = cell_weights(ps, ok, f, cfg()['correction']['r_sens']['mid'])
    t = yr[ev] - YEARS[0]
    with np.errstate(all='ignore'):
        hpre = np.array([np.nanmean(Hc[max(tt - 2, 0):tt, i]) for tt, i in zip(t, ev)])
        hpost = np.nanmean(Hc[-2:, ev], 0)
        dn = np.nanmean(ndvi[-2:, ev], 0) - np.array([np.nanmean(ndvi[max(tt - 2, 0):tt, i]) for tt, i in zip(t, ev)])
    reb = cls[ev] == 4
    state = np.where(reb, np.where(hpost >= hpre + 3, 'rebuilt_taller', 'rebuilt_similar'), np.where(dn >= .05, 'empty_green', 'empty_bare'))
    m = np.zeros(n * n, bool); m[ev] = True; L, _ = ndimage.label(m.reshape(n, n), np.ones((3, 3))); L = L.ravel(); sizes = np.bincount(L)
    geom = np.full(len(ev), 'small', object)
    for lid in np.unique(L[ev]):
        if lid == 0 or sizes[lid] < cfg()['events']['corridor_min_cells']: continue
        idx = np.where(L[ev] == lid)[0]; rr, cc = np.divmod(ev[idx], n)
        e2 = np.linalg.eigvalsh(np.cov(np.stack([rr, cc]).astype(float)) + 1e-6 * np.eye(2))
        geom[idx] = 'corridor' if np.sqrt(e2[1] / max(e2[0], 1e-6)) >= cfg()['events']['corridor_elongation'] else 'areal'
    rows = []
    for s in (0, 1):
        k = lab[ev] == s
        if not k.any(): continue
        o = dict(city=c, region=region, stratum=s, w_total=w[k].sum())
        for cat in ('rebuilt_taller', 'rebuilt_similar', 'empty_green', 'empty_bare'): o[cat] = w[k & (state == cat)].sum()
        for g in ('corridor', 'areal', 'small'): o['geom_' + g] = w[k & (geom == g)].sum()
        o['dh_rebuilt_med'] = float(np.nanmedian((hpost - hpre)[k & reb])) if (k & reb).sum() > 5 else np.nan
        o['n_rebuilt'] = int((k & reb).sum())
        rows.append(o)
    # rebuilt share by removal year (radar-confirmed)
    rby = np.zeros((2, len(YRS), 2))
    for s in (0, 1):
        for j, y in enumerate(YRS):
            mm = passed & (yr == y) & (lab == s); rby[s, j] = [(mm & (cls == 4)).sum(), (mm & np.isin(cls, (3, 4))).sum()]
    # heights of new vs removed (common-mode height shift of stable cells removed)
    st = np.where(cls == 1)[0]
    with np.errstate(all='ignore'): cm = np.nanmedian(Hc[:, st], 1)
    H = Hc - (cm - np.nanmean(cm))[:, None]
    stv = rng.choice(st, min(cfg()['s1']['stable_sample'], len(st)), replace=False)
    with np.errstate(all='ignore'): vst = np.nanmean(VV[:, stv])
    rr_, cc_ = np.divmod(np.arange(n * n), n); blk = (rr_ // 10) * (n // 10) + cc_ // 10
    hrows = []
    for code, kind in ((3, 'rem'), (2, 'new')):
        for y in YRS:
            ii = np.where((cls == code) & (yr == y))[0]
            if len(ii) == 0: continue
            tt = y - YEARS[0]; d = dvv(VV, y, ii); ref = dvv(VV, y, stv)
            conf = (d < np.nanpercentile(ref, 10)) if kind == 'rem' else (d > np.nanpercentile(ref, 90))
            with np.errstate(all='ignore'):
                h = np.nanmean(H[tt - 2:tt, ii], 0) if kind == 'rem' else np.nanmean(H[tt:tt + 2, ii], 0)
                vv = (np.nanmean(VV[tt - 2:tt, ii], 0) if kind == 'rem' else np.nanmean(VV[tt:tt + 2, ii], 0)) - vst
            hrows.append(pd.DataFrame(dict(city=c, kind=kind, year=y, conf=conf & np.isfinite(d), h=h, vv=vv, blk=blk[ii], dep=blab[ii], dep_cell=lab[ii])))
    # rebuilt in place against stable cells over the same years
    c4 = []
    for y in YRS[:3]:
        ii = np.where((cls == 4) & (yr == y))[0]
        if len(ii) < 5: continue
        tt = y - YEARS[0]
        with np.errstate(all='ignore'):
            dh = np.nanmean(H[-2:, ii], 0) - np.nanmean(H[tt - 2:tt, ii], 0); ctl = np.nanmean(np.nanmean(H[-2:, stv], 0) - np.nanmean(H[tt - 2:tt, stv], 0))
        c4.append(pd.DataFrame(dict(city=c, dh=dh - ctl, dep=lab[ii])))
    return rows, rby, pd.concat(hrows, ignore_index=True) if hrows else None, pd.concat(c4) if c4 else None


CATS = ['rebuilt_taller', 'rebuilt_similar', 'empty_green', 'empty_bare', 'geom_corridor', 'geom_areal', 'geom_small']


def _boot(d, fn, B, rng):
    g = {c: x for c, x in d.groupby('city')}; cl = list(g)
    return np.nanpercentile([fn(pd.concat([g[c].assign(city=f'{c}_{i}') for i, c in enumerate(rng.choice(cl, len(cl)))])) for _ in range(B)], [2.5, 97.5])


def run(slugs, nboot=1000):
    R = results_dir(); reg = cities().set_index('slug').region; rng = np.random.default_rng(7)
    rows, RBY, HR, C4 = [], np.zeros((2, len(YRS), 2)), [], []
    for c in slugs:
        r, rby, h, c4 = city(c, reg[c], rng); rows += r; RBY += rby
        if h is not None: HR.append(h)
        if c4 is not None: C4.append(c4)
        log('aftermath', c)
    df = pd.DataFrame(rows); df.to_csv(R / 'aftermath_city.csv', index=False)
    shares = lambda v: {k: float(v[k].sum() / v.w_total.sum()) for k in CATS}
    summ = {}
    for key, v in [('All', df)] + list(df.groupby('region')):
        summ[key] = {('deprived' if s else 'other'): shares(v[v.stratum == s]) for s in (0, 1) if (v.stratum == s).any()}
    cl = df.city.unique(); B = []
    for _ in range(nboot):
        d = pd.concat([df[df.city == x] for x in rng.choice(cl, len(cl))]); s0, s1 = shares(d[d.stratum == 0]), shares(d[d.stratum == 1])
        B.append([s1[k] - s0[k] for k in CATS])
    B = np.array(B); summ['diff_deprived_minus_other_95'] = {k: np.round(np.percentile(B[:, i], [2.5, 50, 97.5]), 4).tolist() for i, k in enumerate(CATS)}
    summ['rebuilt_by_year'] = dict(years=YRS, counts=RBY.tolist())
    # city comparisons (rebuilt / bare share by city, deprived vs other)
    g = df.assign(reb=(df.rebuilt_taller + df.rebuilt_similar) / df.w_total, bare=df.empty_bare / df.w_total)
    p = g[g.w_total > 30].pivot(index='city', columns='stratum', values=['reb', 'bare']).dropna()
    summ['cities_compared'] = int(len(p)); summ['cities_dep_more_bare'] = int((p['bare'][1] > p['bare'][0]).sum())
    summ['cities_dep_less_rebuilt'] = int((p['reb'][1] < p['reb'][0]).sum())
    json.dump(summ, open(R / 'aftermath_summary.json', 'w'), indent=1)
    X = pd.concat(HR, ignore_index=True); X = X[X.dep >= 0]
    (data_dir() / 'derived').mkdir(exist_ok=True); X.to_parquet(data_dir() / 'derived' / 'heights.parquet')
    res = {}
    for tag, d in (('S1-confirmed', X[X.conf]), ('all detected', X)):
        for s, nm in ((None, 'all'), (0, 'other'), (1, 'deprived')):
            ds = d if s is None else d[d.dep == s]
            for col in ('h', 'vv'):
                # per-city sums and counts, so the city bootstrap resamples small arrays
                g = ds.dropna(subset=[col]).groupby(['city', 'kind'])[col].agg(['sum', 'count']).unstack('kind', fill_value=0)
                Sn, Nn, Sr, Nr = (g[(a, k)].values if (a, k) in g.columns else np.zeros(len(g)) for a, k in
                                  (('sum', 'new'), ('count', 'new'), ('sum', 'rem'), ('count', 'rem')))
                fn = lambda w: (w @ Sn) / max(w @ Nn, 1) - (w @ Sr) / max(w @ Nr, 1)
                B = []
                for _ in range(1000):
                    w = np.bincount(rng.integers(0, len(g), len(g)), minlength=len(g)).astype(float); B.append(fn(w))
                one = np.ones(len(g))
                res[f'{tag}|{nm}|{col}'] = dict(diff=float(fn(one)), ci=np.nanpercentile(B, [2.5, 97.5]).tolist(), new=float(Sn.sum() / max(Nn.sum(), 1)),
                                                rem=float(Sr.sum() / max(Nr.sum(), 1)), n_new=int(Nn.sum()), n_rem=int(Nr.sum()))
    # same 250-m block: blocks with >= 2 removed and >= 2 new radar-confirmed cells
    d = X[X.conf]; a = d.groupby(['city', 'blk', 'kind']).agg(h=('h', 'mean'), y=('year', 'mean'), n=('h', 'size')).unstack('kind')
    a = a[(a[('n', 'rem')] >= 2) & (a[('n', 'new')] >= 2)]
    bp = pd.DataFrame(dict(city=a.index.get_level_values(0), blk=a.index.get_level_values(1), dh=(a[('h', 'new')] - a[('h', 'rem')]).values,
                           dy=(a[('y', 'new')] - a[('y', 'rem')]).values))
    bp.to_parquet(data_dir() / 'derived' / 'block_pairs.parquet')
    res['same_block'] = dict(n_blocks=len(bp), dh=float(bp.dh.mean()), ci=_boot(bp, lambda x: x.dh.mean(), 1000, rng).tolist(),
                             share_pos=float((bp.dh > 0).mean()))
    C4 = pd.concat(C4, ignore_index=True).dropna()
    res['rebuilt_in_place'] = dict(n=len(C4), dh=float(C4.dh.mean()), median=float(C4.dh.median()),
                                   ci=_boot(C4, lambda x: x.dh.mean(), 1000, rng).tolist())
    json.dump(res, open(R / 'aftermath_heights.json', 'w'), indent=1, default=float)
    log('aftermath: removed land empty in 2023', {k: round(1 - v['rebuilt_taller'] - v['rebuilt_similar'], 3) for k, v in summ['All'].items()},
        '| new - removed height (S1)', round(res['S1-confirmed|all|h']['diff'], 2))
    return summ, res
