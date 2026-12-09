"""Removal detection on 25 m cells and the independent Sentinel-1 / Sentinel-2 tests (per city).

Writes data/cities/<slug>/events.npz  cls, yr (trajectory class and event year per cell), passed (S1 confirmation),
                                     evaluable (finite dVV), f (city S1 confirmation share)
       data/cities/<slug>/refs_q<q>.npz idx (cells built 2016-17 with valid S1 and S2), X = [O, R, S], Oy, Ry, Sy
       data/cities/<slug>/quality.json  built area, alternating share, S1 coverage (selection criteria)

Trajectory classes: 0 stable empty, 1 stable built, 2 new, 3 removed, 4 removed and rebuilt, 5 temporary, 9 alternating.
"""
import json

import warnings

import numpy as np

warnings.filterwarnings('ignore', category=RuntimeWarning)
from .common import cfg, city_dir, log

YEARS = np.array(cfg()['grid']['years'])
D = cfg()['detection']


def coverage(slug):
    """Building coverage F (T, n, n) of 25 m cells from the 6.25 m presence."""
    z = np.load(city_dir(slug) / 'obt.npz'); P = z['P'].astype(np.float32) / 200; T, N, _ = P.shape; k = cfg()['grid']['cell_k']
    return P.reshape(T, N // k, k, N // k, k).mean((2, 4))


def hyst(F, hi=D['hyst_hi'], lo=D['hyst_lo']):
    S = np.zeros(F.shape, bool); S[0] = F[0] >= (hi + lo) / 2
    for t in range(1, len(F)): S[t] = np.where(F[t] >= hi, True, np.where(F[t] <= lo, False, S[t - 1]))
    return S


def built_states(slug):
    F = coverage(slug); return hyst(F).reshape(len(F), -1)


def built_2016_17(slug):
    S = built_states(slug); return S[0] & S[1]


def _runs(b):
    out = []; v = b[0]; n = 1
    for x in b[1:]:
        if x == v: n += 1
        else: out.append((v, n)); v = x; n = 1
    out.append((v, n)); return out


def classify(S):
    """S: (T, n) bool -> class per cell and event year (first empty year for removals, first built year for new)."""
    T, n = S.shape; code = np.zeros(n, np.int32)
    for t in range(T): code |= (S[t].astype(np.int32) << (T - 1 - t))
    lut_c = np.zeros(2 ** T, np.int8); lut_y = np.zeros(2 ** T, np.int16)
    for c in range(2 ** T):
        b = np.array([(c >> (T - 1 - t)) & 1 for t in range(T)], bool); r = _runs(b)
        vals = [v for v, _ in r]; lens = [l for _, l in r]
        if len(r) == 1: lut_c[c] = 1 if vals[0] else 0
        elif len(r) == 2 and min(lens) >= 2: lut_c[c] = 2 if not vals[0] else 3; lut_y[c] = YEARS[lens[0]]
        elif len(r) == 3 and vals[0] and min(lens) >= 2: lut_c[c] = 4; lut_y[c] = YEARS[lens[0]]
        elif len(r) == 3 and not vals[0] and min(lens) >= 2: lut_c[c] = 5
        else: lut_c[c] = 9
    return lut_c[code], lut_y[code]


def dvv(VV, y, idx):
    """Mean VV of years y, y+1 minus mean of y-2, y-1 for cells idx; VV is (T, ncell)."""
    k = int(np.where(YEARS == y)[0][0])
    with np.errstate(all='ignore'):
        return np.nanmean(VV[k:min(k + 2, len(YEARS))][:, idx], 0) - np.nanmean(VV[max(k - 2, 0):k][:, idx], 0)


def events(slug):
    f = city_dir(slug) / 'events.npz'
    if f.exists(): return f
    S = built_states(slug); cls, yr = classify(S)
    VV = np.load(city_dir(slug) / 's1.npz')['VV']; VV = VV.reshape(len(VV), -1)
    rng = np.random.default_rng(0)
    stable = np.where(cls == 1)[0]; stable = rng.choice(stable, min(cfg()['s1']['stable_sample'], len(stable)), replace=False)
    passed = np.zeros(cls.shape, bool); evaluable = np.zeros(cls.shape, bool)
    for y in D['removal_years']:
        ev = np.where(np.isin(cls, (3, 4)) & (yr == y))[0]
        if len(ev) == 0: continue
        e = dvv(VV, y, ev); q = np.nanpercentile(dvv(VV, y, stable), 10)
        ok = np.isfinite(e); evaluable[ev[ok]] = True; passed[ev[ok & (e < q)]] = True
    rem = np.isin(cls, (3, 4)); f_s1 = passed[rem & evaluable].mean() if (rem & evaluable).any() else np.nan
    np.savez_compressed(f, cls=cls, yr=yr, passed=passed, evaluable=evaluable, f=f_s1)
    # selection criteria (Methods: built area > 20 km2, alternating < 8% of ever-built, S1 coverage >= 0.5)
    a = (cfg()['grid']['obt_res_m'] * cfg()['grid']['cell_k']) ** 2 / 1e6
    q = dict(built2016_km2=float(S[0].sum() * a), built2023_km2=float(S[-1].sum() * a),
             unstable_share=float((cls == 9).sum() / max(S.any(0).sum(), 1)),
             s1_coverage=float(np.isfinite(VV).mean()), s1_confirmation=float(f_s1),
             obt_removed_km2=float(rem.sum() * a), new_km2=float((cls == 2).sum() * a))
    (city_dir(slug) / 'quality.json').write_text(json.dumps(q, indent=1))
    log(slug, 'events:', {k: round(v, 3) for k, v in q.items()})
    return f


def refs(slug, q):
    """Independent radar (R) and optical (S) removal tests on cells built in 2016-17 (q-th percentile thresholds)."""
    f = city_dir(slug) / f'refs_q{q}.npz'
    if f.exists(): return f
    S = built_states(slug); pop = S[0] & S[1]
    e = np.load(city_dir(slug) / 'events.npz'); cls, yr = e['cls'], e['yr']; O = np.isin(cls, (3, 4))
    VV = np.load(city_dir(slug) / 's1.npz')['VV']; VV = VV.reshape(len(VV), -1)
    R2 = np.load(city_dir(slug) / 's2.npz')['R']; R2 = R2.reshape(R2.shape[0], R2.shape[1], -1)
    idx = np.where(pop)[0]; m = len(idx)
    Rt, St, Rv, Sv = (np.zeros(m, bool) for _ in range(4)); Ry = np.zeros(m, np.int16); Sy = np.zeros(m, np.int16)
    with np.errstate(all='ignore'):
        for y in D['removal_years']:
            t = int(np.where(YEARS == y)[0][0])
            d1 = np.nanmean(VV[t:t + 2, idx], 0) - np.nanmean(VV[t - 2:t, idx], 0); ok = np.isfinite(d1)
            if ok.sum() > 100:
                hit = ok & (d1 < np.nanpercentile(d1, q)); Ry[hit & ~Rt] = y; Rt |= hit; Rv |= ok
            d2 = np.nanmean(R2[t:t + 2][:, :, idx], 0) - np.nanmean(R2[t - 2:t][:, :, idx], 0); ok2 = np.all(np.isfinite(d2), 0)
            if ok2.sum() > 100:
                med = np.nanmedian(d2[:, ok2], 1, keepdims=True); mad = 1.4826 * np.nanmedian(np.abs(d2[:, ok2] - med), 1, keepdims=True)
                zz = (d2 - med) / mad; mag = (zz[2] + zz[3]) / np.sqrt(2); mag[~ok2] = np.nan   # NIR + SWIR1 brightening
                hit = ok2 & (mag > np.nanpercentile(mag, 100 - q)); Sy[hit & ~St] = y; St |= hit; Sv |= ok2
    valid = Rv & Sv
    np.savez_compressed(f, idx=idx[valid], X=np.stack([O[idx], Rt, St], 1)[valid], Oy=yr[idx][valid], Ry=Ry[valid], Sy=Sy[valid])
    return f


def run_city(slug):
    events(slug)
    for q in sorted(set(cfg()['correction']['q'].values())): refs(slug, q)
