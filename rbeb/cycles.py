"""Testing for a cycle of clearing and rebuilding (Supplementary Note 5, Supplementary Figs. 4-6).

Cells: three states (empty, low-rise <= 7 m, tall >= 10 m) and the cycle affinity A; validated on synthetic chains
built from observed noise (Nairobi, Cairo). The estimator failed the pre-registered criteria, so it is not applied to
the observed data.
Blocks (250 m): trajectories (F, V) of coverage and built volume per ground area, 2016-2021; signed (Levy) area A_b,
circulation index C = sum A_b / sum D_b (eq. S3-S4), with and without removal of the city-wide yearly drift; noise
reference, synthetic injections, observed blocks by type, region, city and selection.
Writes results/cycles_*.json and data/derived/{blocks_*.parquet, flow.npz, traj.npz}."""
import json

import numpy as np
import pandas as pd

from .common import cities, city_dir, data_dir, log, results_dir
from .detect import hyst

BLK = 40                                   # 40 x 6.25 m = 250 m


# ===================================================================== blocks
def blocks(c):
    f = city_dir(c) / 'blocks.npz'
    if f.exists(): return np.load(f)
    z = np.load(city_dir(c) / 'obt.npz'); P = z['P'] >= 100; H = z['H'].astype(np.float32); T, N, _ = P.shape; nb = N // BLK
    F = P.reshape(T, nb, BLK, nb, BLK).mean((2, 4)).reshape(T, -1).astype(np.float32)
    V = (P * H).reshape(T, nb, BLK, nb, BLK).mean((2, 4)).reshape(T, -1).astype(np.float32)
    e = np.load(city_dir(c) / 'events.npz'); cls, passed = e['cls'], e['passed']; n = int(np.sqrt(cls.size)); k = n // nb
    blk = lambda a: a.reshape(nb, k, nb, k).mean((1, 3)).ravel()
    lab = np.load(city_dir(c) / 'label.npz')['label']; VV = np.load(city_dir(c) / 's1.npz')['VV']
    with np.errstate(all='ignore'): d = np.nanmean(VV[4:6], 0) - np.nanmean(VV[0:2], 0)
    known = blk((lab >= 0).astype(np.float32))
    np.savez_compressed(f, F=F, V=V, stable=blk(np.isin(cls, (0, 1)).astype(np.float32)),
                        dvv=np.abs(blk(np.nan_to_num(d, nan=0.0).astype(np.float32))), known=known,
                        dep=blk((lab == 1).astype(np.float32)) / np.maximum(known, 1e-6),
                        nconf=blk((np.isin(cls, (3, 4)) & passed).astype(np.float32)) * k * k,
                        nobt=blk(np.isin(cls, (3, 4)).astype(np.float32)) * k * k)
    return np.load(f)


def area(F, V):
    """Signed area of each trajectory (closed by its chord) and the sum of |triangle areas| about its centroid."""
    Fn, Vn = np.roll(F, -1, 0), np.roll(V, -1, 0); A = .5 * (F * Vn - Fn * V).sum(0)
    f, v = F - F.mean(0), V - V.mean(0); fn, vn = np.roll(f, -1, 0), np.roll(v, -1, 0)
    return A, .5 * np.abs(f * vn - fn * v).sum(0)


class Blocks:
    """Block trajectories with or without removal of the city-wide yearly drift (median ratio of a random half of
    stable reference blocks to their own mean)."""

    def __init__(self, slugs, correct=True):
        self.slugs = slugs; self.correct = correct; self.half = {}; self.cache = {}

    def corrected(self, c, T1):
        if (c, T1) in self.cache: return self.cache[(c, T1)]
        b = blocks(c); F, V = b['F'][:T1].astype(np.float64), b['V'][:T1].astype(np.float64)
        if c not in self.half:
            F6 = b['F'][:6]; act = F6.max(0) >= .02
            isref = act & (b['stable'] >= .98) & (b['dvv'] < np.median(b['dvv'][act]))
            ii = np.where(isref)[0]; np.random.default_rng(sum(map(ord, c))).shuffle(ii)
            self.half[c] = (ii[:len(ii) // 2], ii[len(ii) // 2:])
        h1 = self.half[c][0]; h1 = h1[F[:, h1].mean(0) >= .05]
        if self.correct and len(h1) >= 30:
            a = np.median(F[:, h1] / F[:, h1].mean(0), 1); bb = np.median(V[:, h1] / np.maximum(V[:, h1].mean(0), 1e-9), 1)
            F, V = F / a[:, None], V / bb[:, None]
        self.cache[(c, T1)] = (F, V); return F, V

    def load(self, T1=6):
        reg = cities().set_index('slug').region; rows = []
        for c in self.slugs:
            b = blocks(c); F, V = self.corrected(c, T1); A, D = area(F, V); idx = np.arange(F.shape[1])
            rows.append(pd.DataFrame(dict(city=c, region=reg[c], A=A, D=D, fmax=F.max(0), stable=b['stable'], dvv=b['dvv'], known=b['known'],
                                          dep=b['dep'], nconf=b['nconf'], nobt=b['nobt'], dF=F[-1] - F[0], dV=V[-1] - V[0], idx=idx,
                                          half=np.isin(idx, self.half[c][1]).astype(int) + 2 * np.isin(idx, self.half[c][0]).astype(int))))
        return pd.concat(rows, ignore_index=True)


def C(d): return d.A.sum() / max(d.D.sum(), 1e-12)


def boot(d, fn, B, rng):
    """City bootstrap of C (fn=C) or of C(informal) - C(other) (fn='diff'), from per-city sums of A and D."""
    if fn == 'diff':
        g = d.groupby(['city', 'grp'])[['A', 'D']].sum().unstack('grp', fill_value=0)
        A0, D0, A1, D1 = (g[(k, t)].values if (k, t) in g.columns else np.zeros(len(g)) for k, t in (('A', 0), ('D', 0), ('A', 1), ('D', 1)))
        stat = lambda w: (w @ A1) / max(w @ D1, 1e-12) - (w @ A0) / max(w @ D0, 1e-12)
    else:
        g = d.groupby('city')[['A', 'D']].sum(); A_, D_ = g.A.values, g.D.values
        stat = lambda w: (w @ A_) / max(w @ D_, 1e-12)
    n = len(g)
    return np.array([stat(np.bincount(rng.integers(0, n, n), minlength=n).astype(float)) for _ in range(B)])


def validate(BL, df, rng, nsyn=200, own_half_only=True):
    """Noise reference and synthetic injections built from residual donors of reference blocks."""
    res = {}; ref = df[df.half == 1] if own_half_only else df[df.half > 0]
    cb = boot(ref, C, 1000, rng)
    res['noise_reference'] = dict(n_blocks=len(ref), C=C(ref), ci=np.percentile(cb, [2.5, 97.5]).tolist(), B_C=float(np.percentile(np.abs(cb), 97.5)))
    don = []
    for c in BL.slugs:
        ii = ref[ref.city == c].idx.values; Fc, Vc = BL.corrected(c, 6); F, V = Fc[:, ii], Vc[:, ii]; don.append(np.stack([F - F.mean(0), V - V.mean(0)]))
    don = np.concatenate(don, 2); T = 6; t = np.arange(T)

    def synth(kind, n=5000):
        F0 = rng.uniform(.05, .4, n); h0 = rng.uniform(4, 8, n); dF = rng.uniform(.05, .3, n)
        if kind == 'a':
            g = np.sort(rng.random((T, n)), 0); g = (g - g[0]) / (g[-1] - g[0]); F = F0 + dF * g; V = h0 * F
        elif kind == 'b':
            k = rng.integers(1, 4, n); F = F0 + dF * np.minimum(t[:, None] / k, 1); dV = rng.uniform(.3, 2, n)
            V = h0 * F + dV * np.clip((t[:, None] - k) / (T - 1 - k), 0, 1)
        else:
            k = rng.integers(1, 3, n); e = (t[:, None] >= k) & (t[:, None] < k + 2); r = t[:, None] >= k + 2
            F = np.where(e, .05 * F0, F0); V = np.where(e, .05 * F0 * h0, np.where(r, 2 * h0 * F0, h0 * F0))
        j = rng.integers(0, don.shape[2], n); A0, _ = area(F, V); A1, D1 = area(F + don[0][:, j], V + don[1][:, j])
        return A0.mean(), A1.mean(), A1.sum() / D1.sum()
    res['synthetic'] = {}; ok = True
    for kind in 'abc':
        R = np.array([synth(kind) for _ in range(nsyn)]); true, est, cc = R[:, 0].mean(), R[:, 1], R[:, 2]
        if kind == 'a':
            lo, hi = np.percentile(cc, [2.5, 97.5]); passed = bool(lo <= 0 <= hi); res['synthetic'][kind] = dict(C=float(cc.mean()), ci=[lo, hi], passed=passed)
        else:
            sign = float(np.mean(np.sign(est) == np.sign(true))); rel = float(abs(est.mean() - true) / abs(true)); passed = bool(sign >= .95 and rel < .2)
            res['synthetic'][kind] = dict(true=float(true), est=float(est.mean()), sign=sign, rel=rel, C=float(cc.mean()), passed=passed)
        ok &= passed
    res['validation_passed'] = bool(ok); return res


def report(res, name, d, rng, B=2000):
    b = boot(d, C, B, rng); ci = np.percentile(b, [2.5, 97.5])
    flips = np.array([(d.A.values * rng.choice([-1, 1], len(d))).sum() / d.D.sum() for _ in range(1000)])
    res[name] = dict(n=len(d), C=C(d), ci=ci.tolist(), flip_p=float((np.abs(flips) >= abs(C(d))).mean()), meanA=float(d.A.mean()),
                     share_pos=float((d.A > 0).mean()))


def blocks_test(slugs, seed=2026):
    R = results_dir(); rng = np.random.default_rng(seed); out = {}
    # without drift correction (all reference blocks as noise reference): biased
    B1 = Blocks(slugs, correct=False); d1 = B1.load(); d1 = d1[d1.fmax >= .02]
    out['without_correction'] = validate(B1, d1, rng, own_half_only=False)
    BL = Blocks(slugs); df = BL.load(); df = df[df.fmax >= .02].copy()
    res = validate(BL, df, rng)
    ch = df[df.half == 0].copy(); ch['grp'] = np.where(ch.known < .5, -1, (ch.dep >= .5).astype(int))
    report(res, 'all changing blocks', ch, rng); report(res, 'other', ch[ch.grp == 0], rng); report(res, 'informal', ch[ch.grp == 1], rng)
    d2 = ch[ch.grp >= 0]; bd = boot(d2, 'diff', 2000, rng)
    res['diff_informal_minus_other'] = dict(diff=C(d2[d2.grp == 1]) - C(d2[d2.grp == 0]), ci=np.percentile(bd, [2.5, 97.5]).tolist())
    report(res, 'blocks with confirmed removal', ch[ch.nconf >= 4], rng); report(res, 'blocks without removal', ch[ch.nobt == 0], rng)
    report(res, 'growing blocks', ch[ch.dF > .05], rng)
    for reg in sorted(ch.region.unique()): report(res, 'region: ' + reg, ch[ch.region == reg], rng, 500)
    pc = ch.groupby('city')[['A', 'D']].sum().pipe(lambda g: g.A / g.D.clip(lower=1e-12))
    res['per_city'] = dict(share_positive=float((pc > 0).mean()), median=float(pc.median()), n=len(pc), values=pc.to_dict())
    d8 = BL.load(8); d8 = d8[d8.fmax >= .02]; res['all_2016_2023'] = dict(C=C(d8))
    out['with_correction'] = res
    # selection on removal (Supplementary Fig. 5b)
    rob = {}
    for T1 in (6, 8):
        BL.cache.clear(); d = BL.load(T1); d = d[(d.fmax >= .02) & (d.half == 0)].copy(); d['grp'] = np.where(d.known < .5, -1, (d.dep >= .5).astype(int))
        for name, x in [('confirmed cells >= 1', d[d.nconf >= 1]), ('confirmed cells >= 4', d[d.nconf >= 4]), ('confirmed cells >= 16', d[d.nconf >= 16]),
                        ('confirmed cells >= 4, other', d[(d.nconf >= 4) & (d.grp == 0)]), ('confirmed cells >= 4, informal', d[(d.nconf >= 4) & (d.grp == 1)]),
                        ('removal in building maps, none confirmed by radar', d[(d.nobt >= 4) & (d.nconf == 0)]),
                        ('no removal, shrinking (dF < -0.02)', d[(d.nobt == 0) & (d.dF < -.02)]), ('no removal', d[d.nobt == 0])]:
            if len(x) < 50: continue
            b = boot(x, C, 1000, rng); p = x.groupby('city')[['A', 'D']].sum().pipe(lambda g: g.A / g.D.clip(lower=1e-12))
            rob[f'{T1}|{name}'] = dict(n=len(x), C=C(x), ci=np.percentile(b, [2.5, 97.5]).tolist(), cities_neg=float((p < 0).mean()), ncity=len(p))
    out['selection'] = rob
    # symmetric selection: blocks with >= 2 removed and >= 2 new radar-confirmed cells (from aftermath)
    f = data_dir() / 'derived' / 'block_pairs.parquet'
    if f.exists():
        BL.cache.clear(); d8 = BL.load(8); bp = pd.read_parquet(f)
        bp = bp.assign(bidx=bp.blk.map(lambda i: i))      # 250-m cell blocks and 250-m OBT blocks share the same index
        m = bp.merge(d8[['city', 'idx', 'A', 'D']], left_on=['city', 'bidx'], right_on=['city', 'idx'])
        b = boot(m, C, 1000, rng); out['symmetric_selection'] = dict(n=len(m), C=C(m), ci=np.percentile(b, [2.5, 97.5]).tolist())
    json.dump(out, open(R / 'cycles_blocks.json', 'w'), indent=1, default=float)
    # flow fields and median trajectories (Supplementary Fig. 6a-c)
    fe = np.linspace(0, .6, 13); ve = np.linspace(0, 4.2, 13); FL = {k: np.zeros((4, 12, 12)) for k in ('all', 'rem')}; TR = {'grow': [], 'rem': []}
    BL.cache.clear()
    for c in slugs:
        b = blocks(c); F, V = BL.corrected(c, 8); ok = np.isfinite(F).all(0) & np.isfinite(V).all(0) & (F[:6].max(0) >= .02)
        for k, msk in (('all', ok), ('rem', ok & (b['nconf'] >= 1))):
            f0, v0 = F[:-1, msk].ravel(), V[:-1, msk].ravel(); df_, dv = (F[1:, msk] - F[:-1, msk]).ravel(), (V[1:, msk] - V[:-1, msk]).ravel()
            i, j = np.digitize(f0, fe) - 1, np.digitize(v0, ve) - 1; q = (i >= 0) & (i < 12) & (j >= 0) & (j < 12)
            for a, val in enumerate((df_, dv, np.ones_like(df_), np.hypot(df_ / .6, dv / 4.2))): np.add.at(FL[k][a], (j[q], i[q]), val[q])
        TR['grow'].append(np.stack([F, V], -1)[:, ok & (b['nobt'] == 0) & (F[-1] - F[0] > .05)].transpose(1, 0, 2))
        TR['rem'].append(np.stack([F, V], -1)[:, ok & (b['nconf'] >= 4)].transpose(1, 0, 2))
    (data_dir() / 'derived').mkdir(exist_ok=True)
    np.savez_compressed(data_dir() / 'derived' / 'flow.npz', fe=fe, ve=ve, **FL)
    np.savez_compressed(data_dir() / 'derived' / 'traj.npz', **{k: np.concatenate(v) for k, v in TR.items()})
    df[['city', 'region', 'A', 'D', 'dep', 'known', 'nconf', 'nobt', 'dF', 'half', 'stable']].to_parquet(data_dir() / 'derived' / 'blocks.parquet')
    log('blocks: C all changing', round(res['all changing blocks']['C'], 3), res['all changing blocks']['ci'], 'validation', res['validation_passed'])
    return out


# ===================================================================== cells: three-state cycle affinity
def cell_series(c):
    z = np.load(city_dir(c) / 'obt.npz'); P = z['P'].astype(np.float32) / 200; H = z['H'].astype(np.float32); T, N, _ = P.shape; n = N // 4
    F = P.reshape(T, n, 4, n, 4).mean((2, 4)).reshape(T, -1)
    Hb = np.where(P >= .5, H, np.nan).reshape(T, n, 4, n, 4)
    with np.errstate(all='ignore'): Hc = np.nanmean(Hb, axis=(2, 4)).reshape(T, -1)
    return F, Hc


def classify3(F, Hc, hi=.5, lo=.15, hT=10., hL=7.):
    T, M = F.shape; B = hyst(F.reshape(T, M, 1), hi, lo).reshape(T, M)
    s = np.zeros((T, M), np.int8); prev = np.zeros(M, np.int8)
    for t in range(T):
        h = Hc[t]; cur = np.where(h >= hT, 2, np.where(h <= hL, 1, np.where(prev > 0, prev, 1))).astype(np.int8)
        cur = np.where(np.isnan(h), np.where(prev > 0, prev, 1), cur).astype(np.int8); s[t] = np.where(B[t], cur, 0); prev = s[t]
    return s


def counts(s, t0=0, t1=5):
    a, b = s[t0:t1], s[t0 + 1:t1 + 1]; return np.bincount((a.astype(np.int64) * 3 + b).ravel(), minlength=9).reshape(3, 3)


def affinity(n, a=.5):
    w = (n + a) / np.maximum(n.sum(1, keepdims=True), 1)
    return float(np.log(w[0, 1] * w[1, 2] * w[2, 0] / (w[1, 0] * w[2, 1] * w[0, 2])))


def cells_synth(donor_cities=('nairobi', 'cairo'), seed=2026, M=150_000, nrep=200):
    """Pre-registered synthetic validation of the cell-scale affinity estimator (Supplementary Fig. 4)."""
    rng = np.random.default_rng(seed); T = 6

    def donors(c):
        F, Hc = cell_series(c); F, Hc = F[:T], Hc[:T]; B = hyst(F.reshape(T, -1, 1), .5, .15).reshape(T, -1)
        se = np.where(~B.any(0))[0]; sb = np.where(B.all(0) & np.isfinite(Hc).all(0))[0]; hm = Hc[:, sb].mean(0)
        s0 = classify3(F, Hc)[0]
        return dict(Fe=F[:, se], Fb=F[:, sb], Hr=Hc[:, sb] - hm, hL=hm[hm <= 7], hT=hm[hm >= 10], p0=np.bincount(s0, minlength=3) / len(s0))

    def kernel(scale=1., build=1., A=0.):
        w = np.zeros((3, 3)); w[0, 1], w[1, 0], w[1, 2], w[2, 1], w[0, 2] = .02 * build, .004, .012, .004, .002
        w[2, 0] = w[1, 0] * w[2, 1] * w[0, 2] / (w[0, 1] * w[1, 2]); w *= scale; f = np.exp(A / 6)
        for i, j in ((0, 1), (1, 2), (2, 0)): w[i, j] *= f; w[j, i] /= f
        np.fill_diagonal(w, 0); np.fill_diagonal(w, 1 - w.sum(1)); return w

    def simulate(kernels, mix, D):
        typ = rng.choice(len(kernels), M, p=mix); s = np.zeros((T, M), np.int8); s[0] = rng.choice(3, M, p=D['p0'])
        cum = np.cumsum(np.stack(kernels), 2)
        for t in range(1, T): s[t] = (rng.random(M)[:, None] > cum[typ, s[t - 1]]).sum(1)
        de = rng.integers(0, D['Fe'].shape[1], M); db = rng.integers(0, D['Fb'].shape[1], M); hl = rng.choice(D['hL'], M); ht = rng.choice(D['hT'], M)
        F = np.where(s == 0, D['Fe'][:, de], D['Fb'][:, db]); H = np.where(s == 2, ht, hl) + D['Hr'][:, db]; H = np.where(s == 0, np.nan, H)
        return classify3(F.astype(np.float32), H.astype(np.float32))
    res = {}
    for c in donor_cities:
        D = donors(c); r = {}
        r['S0'] = [affinity(counts(simulate([kernel()], [1], D))) for _ in range(nrep)]
        het = [kernel(.3, 1.), kernel(1., 3.), kernel(3., .5)]
        r['S1'] = [affinity(counts(simulate(het, [.4, .4, .2], D))) for _ in range(nrep)]
        for A in (-2, -1, -.5, .5, 1, 2): r[f'S2_{A}'] = [affinity(counts(simulate([kernel(A=A)], [1], D))) for _ in range(nrep // 2)]
        res[c] = r; log('cell affinity synthetic', c, 'S0 median', round(float(np.median(r['S0'])), 2))
    B = max(np.percentile(np.abs(res[c][k]), 97.5) for c in res for k in ('S0', 'S1'))
    ok = all(np.mean(np.sign(res[c][f'S2_{A}']) == np.sign(A)) >= .9 and np.median(np.abs(np.array(res[c][f'S2_{A}']) - A)) < abs(A) / 2
             for c in res for A in (-2, -1, 1, 2))
    out = dict(B=float(B), passed=bool(ok), results=res)
    json.dump(out, open(results_dir() / 'cycles_cells_synthetic.json', 'w'), default=float)
    log('cell affinity: envelope', round(B, 2), 'passes criteria:', ok)
    return out


def run(slugs):
    cells_synth(); return blocks_test(slugs)
