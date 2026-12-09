"""Corrected removal rates, rate ratios, event sizes, large-event rates and proximity to infrastructure.

Per city, everything the pooled estimates need is reduced to small count arrays (CityStats). Pooled estimates and
their city-bootstrap intervals are then sums of these arrays with multinomial city weights, so every replicate
re-estimates the recall corrections as well as the rates.

Types: 0 other neighbourhoods, 1 informal settlements, 2 all cells (for city-level rates).
Bounds: lo pairs S1 sensitivity r = 0.8 with reference percentile q = 2; mid r = 0.65, q = 1; hi r = 0.5, q = 0.5.
"""
import json
from dataclasses import dataclass, field

import warnings

import numpy as np
import pandas as pd
from scipy import ndimage

warnings.filterwarnings('ignore', category=RuntimeWarning)
from .common import cfg, city_dir, cities, grid_for, log, parent, results_dir, data_dir
from .detect import built_states

C = cfg()['correction']; EV = cfg()['events']
TAGS = ['lo', 'mid', 'hi']; RS = [C['r_sens'][t] for t in TAGS]; QS = [C['q'][t] for t in TAGS]
BINS = np.array(EV['size_bins_cells']); NB = len(BINS) - 1
A25 = (cfg()['grid']['obt_res_m'] * cfg()['grid']['cell_k']) ** 2 / 1e4          # ha per cell (0.0625)
CLASS_EDGES = [int(round(h / A25)) for h in EV['class_edges_ha']]               # 16, 80 cells
CLASSES = ['lt1ha', '1to5ha', 'ge5ha']; NK = len(CLASSES)
NEAR = cfg()['covariates']['near_m']
FEATS = ['major', 'second', 'rail', 'transport', 'water']                       # transport = nearest of major/second/rail
NEARF = FEATS + ['majorpre', 'railpre']
METRICS = ['area', 'n_events', 'corridor_area'] + [f'{f}_{d}' for f in FEATS for d in NEAR] + \
          [f'{f}pre_{d}' for f in ('major', 'rail') for d in NEAR]
NM = len(METRICS)
YRS = cfg()['detection']['removal_years']; NY = cfg()['detection']['n_years_rate']
ST26 = np.ones((3, 3, 3), bool)


def size_bin(s): return np.clip(np.digitize(s, BINS) - 1, 0, NB - 1)


def size_class(s): return np.digitize(s, CLASS_EDGES)


def cell_weights(passed, evaluable, f, r):
    """Probability that a detected removal is true (Methods eq. 2)."""
    if not np.isfinite(f): return np.full(len(passed), np.nan)
    p = float(np.clip((f - .1) / (r - .1), 0, 1))
    w = np.where(~evaluable, p, np.where(passed, p * r / max(f, 1e-9), p * (1 - r) / max(1 - f, 1e-9)))
    return np.clip(w, 0, 1)


def event_posterior(k, m, f, r):
    """Posterior that an event is a true removal given k S1 confirmations among m evaluable cells (vectorised)."""
    prior = np.clip((np.asarray(f, float) - .1) / (r - .1), .01, .99); prior = np.where(np.isfinite(prior), prior, .5)
    ll1 = k * np.log(r) + (m - k) * np.log(1 - r); ll0 = k * np.log(.1) + (m - k) * np.log(.9)
    return 1 / (1 + (1 - prior) / prior * np.exp(np.clip(ll0 - ll1, -50, 50)))


def label3d(cells, years, n):
    V = np.zeros((len(YRS), n, n), bool); r, c = np.divmod(cells, n); V[years - YRS[0], r, c] = True
    L, k = ndimage.label(V, ST26); return L[years - YRS[0], r, c], k


def elongation(r, c):
    if len(r) < 3: return 1.0
    ev = np.sort(np.linalg.eigvalsh(np.cov(np.stack([r, c]).astype(float)) + np.eye(2) / 12))
    return float(np.sqrt(ev[1] / ev[0]))


@dataclass
class CityStats:
    slug: str
    region: str
    city: str = ''                             # parent city
    zone: str = 'core'                         # core or periphery
    expand: float = 1.0                        # n_eligible / n_sampled for tiles
    built: np.ndarray = field(default=None)    # (3,) km2 built 2016-17 by type; type 2 = all cells built in 2016
    pop: np.ndarray = field(default=None)      # (3,) residents of those cells (type 2: whole core)
    W: np.ndarray = field(default=None)        # (3 tags, 3 types, NK+1 classes) sum of cell weights (cells); class NK = all
    WP: np.ndarray = field(default=None)       # (3 tags, 3 types) sum of weight x residents
    rc: np.ndarray = field(default=None)       # (3 q, 3 types, 5) recall counts: n_ref, chance, o_pos, o0*N, N
    sr: np.ndarray = field(default=None)       # (3 q, 2 types, NB, 2 kinds obs/null, 2: n, o_pos) size-recall counts
    E: np.ndarray = field(default=None)        # (3 tags, 2 types, NB, NK, NM) event sums (weight x cells etc.)
    base: np.ndarray = field(default=None)     # (3 types, len(FEATS)+2, len(NEAR)) built km2 within distance
    f: np.ndarray = field(default=None)        # (3,) S1 confirmation share by type
    events: pd.DataFrame = field(default=None)


def city_stats(slug, region, zone='core', expand=1.0, label_source='pre'):
    """label_source: 'pre' (labels from building form before removal) or 'csmd' (the map made after removal)."""
    cd = city_dir(slug); g = grid_for(slug); n = g.n
    e = np.load(cd / 'events.npz'); cls, yr, passed, evaluable = e['cls'], e['yr'], e['passed'], e['evaluable']
    lab = np.load(cd / 'label.npz')['label'] if label_source == 'pre' else np.load(cd / 'csmd.npz')['label'].ravel().astype(np.int8)
    pop = np.load(cd / 'pop.npy').ravel(); cov = np.load(cd / 'cov.npz')
    S = built_states(slug); b1617 = S[0] & S[1]
    typ = [b1617 & (lab == 0), b1617 & (lab == 1), S[0]]
    cs = CityStats(slug, region, city=parent(slug), zone=zone, expand=expand)
    cs.built = np.array([m.sum() * A25 / 100 for m in typ])
    cs.pop = np.array([pop[typ[0]].sum(), pop[typ[1]].sum(), pop.sum()])   # all-cells rate: whole core population (as published)

    rem = np.where(np.isin(cls, (3, 4)) & np.isin(yr, YRS))[0]
    lt = lab[rem]; ev_ok = evaluable[rem]; ps = passed[rem]
    f_all = ps[ev_ok].mean() if ev_ok.any() else np.nan
    f = np.empty(3)
    for t in (0, 1):
        k = ev_ok & (lt == t); f[t] = ps[k].mean() if k.sum() >= 30 else f_all
    f[2] = f_all; cs.f = f

    # ------------------------------------------------------------- events (space-time connected removals)
    L, ne = label3d(rem, yr[rem].astype(int), n)
    size = np.bincount(L, minlength=ne + 1).astype(float)
    kp = np.bincount(L, weights=ps & ev_ok, minlength=ne + 1); me = np.bincount(L, weights=ev_ok, minlength=ne + 1)
    known = np.bincount(L, weights=lt >= 0, minlength=ne + 1); infm = np.bincount(L, weights=lt == 1, minlength=ne + 1)
    etype = np.where(known > 0, (infm / np.maximum(known, 1) >= .5).astype(int), -1)
    rr, cc = np.divmod(rem, n)
    # cell-level proximity indicators
    dist = {'major': cov['d_major'].ravel(), 'second': cov['d_second'].ravel(), 'rail': cov['d_rail'].ravel(),
            'water': cov['d_water'].ravel(), 'majorpre': cov['d_major_pre'].ravel(), 'railpre': cov['d_rail_pre'].ravel()}
    dist['transport'] = np.minimum(np.minimum(dist['major'], dist['second']), dist['rail'])
    near_cell = {f'{fe}_{d}': (dist[fe][rem] <= d) for fe in FEATS + ['majorpre', 'railpre'] for d in NEAR}
    near_ev = {k: np.bincount(L, weights=v, minlength=ne + 1) for k, v in near_cell.items()}
    # elongation per event (2-D footprint)
    order = np.argsort(L); bounds = np.searchsorted(L[order], np.arange(ne + 2))
    elong = np.ones(ne + 1)
    for i in np.where(size >= EV['corridor_min_cells'])[0]:
        if i == 0: continue
        sel = order[bounds[i]:bounds[i + 1]]; rc_ = np.unique(np.stack([rr[sel], cc[sel]], 1), axis=0)
        if len(rc_) >= EV['corridor_min_cells']: elong[i] = elongation(rc_[:, 0], rc_[:, 1])
    corridor = (size >= EV['corridor_min_cells']) & (elong >= EV['corridor_elongation'])
    yr_ev = np.zeros(ne + 1, int); yr_ev[L] = yr[rem]           # any year of the event (first written wins is fine)
    ids = np.arange(1, ne + 1)
    # prior from the S1 confirmation share of the event's type; unknown-type events use the city share
    fe_ = np.where(etype[ids] >= 0, f[np.clip(etype[ids], 0, 1)], f_all) if EV.get('prior', 'type') == 'type' else np.full(len(ids), f_all)
    # trials: evaluable cells (default) or all cells of the event, counting cells without radar data as not confirmed
    trials = size[ids] if EV.get('posterior_trials', 'evaluable') == 'all' else me[ids]
    W_ev = np.stack([event_posterior(kp[ids], trials, fe_, r) for r in RS])
    cs.events = pd.DataFrame(dict(unit=slug, city=parent(slug), zone=zone, expand=expand, region=region, event=ids, type=etype[ids], size=size[ids], n_eval=me[ids], k_pass=kp[ids],
                                  year=yr_ev[ids], elong=elong[ids], corridor=corridor[ids],
                                  w_lo=W_ev[0], w_mid=W_ev[1], w_hi=W_ev[2],
                                  **{f'near_{k}': near_ev[k][ids] / size[ids] for k in ('transport_50', 'transport_100', 'water_50', 'water_100')}))
    cs.E = np.zeros((3, 2, NB, NK, NM))
    sb, sk = size_bin(size[ids]), size_class(size[ids])
    for ti in range(3):
        for t in (0, 1):
            m = etype[ids] == t; w = W_ev[ti][m]
            vals = {'area': w * size[ids][m] * A25 / 100, 'n_events': w, 'corridor_area': w * size[ids][m] * corridor[ids][m] * A25 / 100}
            for k in near_ev: vals[k] = w * near_ev[k][ids][m] * A25 / 100
            for mi, mname in enumerate(METRICS):
                np.add.at(cs.E[ti, t, :, :, mi], (sb[m], sk[m]), vals[mname])

    # ------------------------------------------------------------- cell weights (Methods eq. 2), by type and event size class
    cls_cell = size_class(size[L])
    cs.W = np.zeros((3, 3, NK + 1)); cs.WP = np.zeros((3, 3))
    for ti, r in enumerate(RS):
        for t in range(3):
            m = (lt == t) if t < 2 else np.ones(len(rem), bool)
            w = cell_weights(ps[m], ev_ok[m], f[t], r)
            if np.isnan(w).all(): continue
            cs.W[ti, t, :NK] = np.bincount(cls_cell[m], weights=w, minlength=NK)[:NK] * A25 / 100
            cs.W[ti, t, NK] = w.sum() * A25 / 100; cs.WP[ti, t] = (w * pop[rem][m]).sum()

    # ------------------------------------------------------------- recall counts (Methods eq. 3) and size-dependent recall
    cs.rc = np.zeros((3, 3, 5)); cs.sr = np.zeros((3, 2, NB, 2, 2))
    for qi, q in enumerate(QS):
        d = np.load(cd / f'refs_q{q}.npz'); idx, X, Ry, Sy = d['idx'], d['X'], d['Ry'], d['Sy']; lb = lab[idx]
        for t in range(3):
            m = (lb == t) if t < 2 else np.ones(len(idx), bool); N = m.sum()
            if N == 0: continue
            same = m & X[:, 1] & X[:, 2] & (Ry == Sy)
            chance = sum(((Ry == y) & m).sum() * ((Sy == y) & m).sum() / N for y in YRS)
            nn = m & ~X[:, 1] & ~X[:, 2]
            cs.rc[qi, t] = [same.sum(), chance, X[same, 0].sum(), X[nn, 0].mean() * N if nn.any() else 0, N]
        shift = C['size_shift_cells']
        for kind in (0, 1):
            if kind:   # S2 alarms moved 1 km: keeps years and clustering, breaks true coincidences
                Sg = np.zeros(n * n, np.int16); Sg[idx] = np.where(X[:, 2], Sy, 0)
                Sy2 = np.roll(Sg.reshape(n, n), (shift, shift), (0, 1)).ravel()[idx]; S2 = Sy2 > 0
            else:
                Sy2, S2 = Sy, X[:, 2]
            ref = X[:, 1] & S2 & (Ry == Sy2) & (Ry >= YRS[0]) & (Ry <= YRS[-1])
            if ref.sum() == 0: continue
            Lr, _ = label3d(idx[ref], Ry[ref].astype(int), n); sz = np.bincount(Lr)[Lr]; bb = size_bin(sz)
            o = X[ref, 0]; st = lb[ref]
            for t in (0, 1):
                for j in range(NB):
                    sel = (bb == j) & (st == t); cs.sr[qi, t, j, kind] += [sel.sum(), o[sel].sum()]

    # ------------------------------------------------------------- baseline: built area within distance of lines
    cs.base = np.zeros((3, len(FEATS) + 2, len(NEAR)))
    for t in range(3):
        for fi, fe in enumerate(FEATS + ['majorpre', 'railpre']):
            for di, dd in enumerate(NEAR): cs.base[t, fi, di] = (typ[t] & (dist[fe] <= dd)).sum() * A25 / 100
    return cs


# ===================================================================== pooled estimators
def _ratio(a, b):
    return a / b if b > 1e-9 else np.nan


def _recall(cnt, floor=C['recall_floor']):
    n, ch, op, o0N, N = cnt
    if n <= 0 or N <= 0: return np.nan
    pur = max(1 - ch / n, 1e-3); o0 = o0N / N
    return float(np.clip((op / n - (1 - pur) * o0) / pur, floor, 1))


def _size_recall(sr):
    """sr: (NB, 2, 2) summed counts -> recall per size bin (NaN -> 1, clipped)."""
    out = np.ones(NB)
    for j in range(NB):
        (n_o, op), (n_n, on) = sr[j]
        if n_o <= 0: continue
        pur = 1 - n_n / n_o; o0 = on / n_n if n_n else 0
        if n_n == 0: r = op / n_o
        elif pur > .1: r = (op / n_o - (1 - pur) * o0) / pur
        else: continue
        out[j] = min(max(r, C['recall_floor']), 1)
    return out


SCOPES = ('core', 'periphery', 'whole')
TN = ('oth', 'inf', 'all')


class Pool:
    """Stacks CityStats of cores and peripheral tiles. Pooled estimates are weighted sums over units.

    Bootstrap weights are drawn per city and carried to the city's core and tiles. Recall corrections are re-estimated
    from unexpanded reference counts (regions for cores, all tiles together for the periphery); areas, residents and
    built area are expanded by n_eligible / n_sampled for tiles."""

    def __init__(self, stats):
        self.s = stats; self.units = [c.slug for c in stats]
        self.city = np.array([c.city for c in stats]); self.CITIES = sorted(set(self.city))
        self.cidx = np.array([self.CITIES.index(c) for c in self.city])
        self.zone = np.array([c.zone for c in stats]); self.expand = np.array([c.expand for c in stats], float)
        self.regions = np.array([c.region for c in stats]); self.REG = sorted(set(self.regions))
        self.city_region = {c.city: c.region for c in stats}
        self.rgroup = np.where(self.zone == 'core', self.regions, 'Periphery'); self.RG = sorted(set(self.rgroup))
        st = lambda a: np.stack([getattr(c, a) for c in stats])
        self.built, self.pop, self.W, self.WP, self.rc, self.sr, self.E, self.base = (st(a) for a in
                                                                                      ('built', 'pop', 'W', 'WP', 'rc', 'sr', 'E', 'base'))

    def unit_weights(self, wcity=None):
        wc = np.ones(len(self.s)) if wcity is None else wcity[self.cidx]
        return wc, wc * self.expand

    def recall_table(self, wc):
        """Recall by recall group (core regions, Periphery), q and type; sparse groups fall back to all cores."""
        core = (self.zone == 'core') * wc; allc = np.tensordot(core, self.rc, 1)
        out = {}
        for g in self.RG:
            rr = np.tensordot((self.rgroup == g) * wc, self.rc, 1); t = np.zeros((3, 3))
            for qi in range(3):
                for k in range(3):
                    use = rr[qi, k] if rr[qi, k, 0] >= C['min_ref_cells_region'] else allc[qi, k]
                    t[qi, k] = _recall(use)
            out[g] = t
        return out

    def size_recall(self, wc):
        """Size-dependent recall counts per zone; pooled over cores and tiles unless events.size_recall_by_zone is set
        (the peripheral reference alone is too sparse in the larger size bins)."""
        if EV.get('size_recall_by_zone', False):
            return {z: np.tensordot((self.zone == z) * wc, self.sr, 1) for z in ('core', 'periphery')}
        allz = np.tensordot(wc, self.sr, 1); return {'core': allz, 'periphery': allz}

    def estimate(self, wcity=None, rec=None, srec=None, scopes=SCOPES):
        """Pooled estimates for each scope. rec / srec fix the recall tables (for single-city estimates)."""
        wc, we = self.unit_weights(wcity)
        rec = self.recall_table(wc) if rec is None else rec
        srw = self.size_recall(wc) if srec is None else srec
        rho = np.stack([rec[g] for g in self.rgroup])                     # (units, 3q, 3t)
        with np.errstate(all='ignore'):
            Wr = np.where(self.W == 0, 0, self.W / rho[:, :, :, None])
            Pr = np.where(self.WP == 0, 0, self.WP / rho)
        # event sums corrected by size-dependent recall of the unit's zone
        Ec = np.zeros((len(self.s), 3, 2, NK, NM))
        for z in ('core', 'periphery'):
            m = self.zone == z
            if not m.any(): continue
            for ti in range(3):
                for t in range(2):
                    rs = _size_recall(srw[z][ti, t]); Ec[m, ti, t] = (self.E[m, ti, t] / rs[None, :, None, None]).sum(1)
        res = {'_recall': rec, '_size_recall': {z: [[_size_recall(srw[z][ti, t]).tolist() for t in range(2)] for ti in range(3)] for z in srw},
               '_srw': srw}
        for sc in scopes:
            m = (np.ones(len(self.s), bool) if sc == 'whole' else self.zone == sc) * we
            if m.sum() == 0: continue
            A = np.einsum('u,utkc->tkc', m, Wr); P = np.einsum('u,utk->tk', m, Pr)
            B = m @ self.built; PP = m @ self.pop; E = np.einsum('u,utkcm->tkcm', m, Ec); bw = np.tensordot(m, self.base, 1)
            self._fill(res, sc, A, P, B, PP, E, bw)
        return res

    def _fill(self, res, sc, A, P, B, PP, E, bw):
        pre = '' if sc == 'core' else f'{sc}|'   # core keys keep their old names
        for ti, tag in enumerate(TAGS):
            for t, tn in enumerate(TN):
                res[f'{pre}rate_pct_yr_{tn}_{tag}'] = 100 * A[ti, t, NK] / B[t] / NY
                res[f'{pre}per1000_yr_{tn}_{tag}'] = 1000 * P[ti, t] / PP[t] / NY
                res[f'{pre}people_yr_{tn}_{tag}'] = P[ti, t] / NY
                for k, kn in enumerate(CLASSES):
                    res[f'{pre}cellrate_ha_per_1000ha_yr_{tn}_{kn}_{tag}'] = 1000 * A[ti, t, k] / B[t] / NY
                res[f'{pre}cellrate_ha_per_1000ha_yr_{tn}_ge1ha_{tag}'] = 1000 * A[ti, t, 1:NK].sum() / B[t] / NY
            # labelled cells only (informal + other): the whole-city denominators of the published estimates
            res[f'{pre}rate_pct_yr_typed_{tag}'] = 100 * (A[ti, 0, NK] + A[ti, 1, NK]) / (B[0] + B[1]) / NY
            res[f'{pre}per1000_yr_typed_{tag}'] = 1000 * (P[ti, 0] + P[ti, 1]) / (PP[0] + PP[1]) / NY
            res[f'{pre}people_yr_typed_{tag}'] = (P[ti, 0] + P[ti, 1]) / NY
            res[f'{pre}share_people_inf_{tag}'] = P[ti, 1] / max(P[ti, 0] + P[ti, 1], 1e-12)
            res[f'{pre}RR_area_{tag}'] = _ratio(res[f'{pre}rate_pct_yr_inf_{tag}'], res[f'{pre}rate_pct_yr_oth_{tag}'])
            res[f'{pre}RR_people_{tag}'] = _ratio(res[f'{pre}per1000_yr_inf_{tag}'], res[f'{pre}per1000_yr_oth_{tag}'])
            for kn in CLASSES + ['ge1ha']:
                res[f'{pre}cellRR_{kn}_{tag}'] = _ratio(res[f'{pre}cellrate_ha_per_1000ha_yr_inf_{kn}_{tag}'],
                                                       res[f'{pre}cellrate_ha_per_1000ha_yr_oth_{kn}_{tag}'])
            for t, tn in enumerate(TN[:2]):
                Et = E[ti, t]; tot = max(Et[:, 0].sum(), 1e-12)
                for k, kn in enumerate(CLASSES):
                    res[f'{pre}rate_ha_per_1000ha_yr_{tn}_{kn}_{tag}'] = 1000 * Et[k, 0] / B[t] / NY
                    res[f'{pre}area_share_{tn}_{kn}_{tag}'] = Et[k, 0] / tot
                res[f'{pre}rate_ha_per_1000ha_yr_{tn}_ge1ha_{tag}'] = 1000 * Et[1:, 0].sum() / B[t] / NY
                res[f'{pre}rate_ha_per_1000ha_yr_{tn}_allsizes_{tag}'] = 1000 * tot / B[t] / NY
                res[f'{pre}area_share_{tn}_ge1ha_{tag}'] = Et[1:, 0].sum() / tot
                res[f'{pre}corridor_area_share_{tn}_{tag}'] = Et[:, METRICS.index('corridor_area')].sum() / tot
                for fi, fe in enumerate(NEARF):
                    for di, dd in enumerate(NEAR):
                        mi = METRICS.index(f'{fe}_{dd}'); base = bw[t, fi, di] / B[t]
                        res[f'{pre}near_{fe}_{dd}_built_{tn}'] = base
                        for gname, ks in (('lt1ha', [0]), ('ge1ha', [1, 2]), ('ge5ha', [2]), ('all', [0, 1, 2])):
                            sh = Et[ks, mi].sum() / max(Et[ks, 0].sum(), 1e-12)
                            res[f'{pre}near_{fe}_{dd}_{gname}_{tn}_{tag}'] = sh
                            res[f'{pre}enrich_{fe}_{dd}_{gname}_{tn}_{tag}'] = sh / base if base > 0 else np.nan
            for kn in CLASSES + ['ge1ha', 'allsizes']:
                res[f'{pre}ratio_{kn}_{tag}'] = _ratio(res[f'{pre}rate_ha_per_1000ha_yr_inf_{kn}_{tag}'],
                                                     res[f'{pre}rate_ha_per_1000ha_yr_oth_{kn}_{tag}'])
        res[f'{pre}built_km2'] = B.tolist(); res[f'{pre}pop'] = PP.tolist()

    def bootstrap(self, nboot=None, seed=None, within=None, scopes=SCOPES, rec=None, srec=None):
        """City bootstrap (cities resampled with their tiles); within = a region restricts resampling to its cities."""
        b = cfg()['bootstrap']; nboot = nboot or b['n']; rng = np.random.default_rng(b['seed'] if seed is None else seed)
        ii = np.arange(len(self.CITIES)) if within is None else \
            np.array([i for i, c in enumerate(self.CITIES) if self.city_region[c] == within])
        out = []
        for _ in range(nboot):
            w = np.zeros(len(self.CITIES)); np.add.at(w, rng.choice(ii, len(ii)), 1)
            r = self.estimate(w, rec=rec, srec=srec, scopes=scopes); out.append({k: v for k, v in r.items() if np.isscalar(v)})
        return pd.DataFrame(out)

    def region_weights(self, reg):
        return np.array([1.0 if self.city_region[c] == reg else 0.0 for c in self.CITIES])


def ci_table(point, boot, keys=None):
    keys = keys or [k for k, v in point.items() if np.isscalar(v)]
    rows = []
    for k in keys:
        v = boot[k].replace([np.inf, -np.inf], np.nan).dropna() if k in boot else pd.Series(dtype=float)
        rows.append(dict(metric=k, estimate=point[k], ci_lo=v.quantile(.025) if len(v) else np.nan,
                         ci_hi=v.quantile(.975) if len(v) else np.nan))
    return pd.DataFrame(rows)


# ===================================================================== power law (Methods eq. 6)
def alpha_hat(x, w, xmin):
    from scipy.optimize import minimize_scalar
    from scipy.special import zeta
    m = x >= xmin; x, w = x[m], w[m]
    if w.sum() <= 0: return np.nan
    fn = lambda a: -(np.sum(w * (-a * np.log(x))) - w.sum() * np.log(zeta(a, xmin)))
    return minimize_scalar(fn, bounds=(1.2, 5), method='bounded').x
