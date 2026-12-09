"""Pooled results (cores, periphery, whole urban centres), per-city tables, reproduction check and REPORT.md."""
import json

import numpy as np
import pandas as pd

from .analysis import CLASSES, NEAR, NEARF, SCOPES, TAGS, Pool, alpha_hat, ci_table, city_stats, size_bin
from .common import ROOT, cfg, cities, data_dir, log, parent, results_dir, tiles

# values reported in the manuscript (v3.5) for the reproduction check: (key in our results, published value, note)
MANUSCRIPT = [
    ('whole|rate_pct_yr_typed_mid', 0.19, 'removal rate, whole urban centres (%/yr)'),
    ('rate_pct_yr_typed_mid', 0.21, 'removal rate, cores (%/yr)'),
    ('whole|people_yr_typed_mid', 314000, 'residents of removed buildings per year'),
    ('whole|per1000_yr_typed_mid', 1.32, 'per 1,000 residents per year'),
    ('periphery_over_core_rate', 0.90, 'periphery / core removal rate per built area'),
    ('whole|RR_area_mid', 0.33, 'rate ratio informal / other, per built area, whole'),
    ('whole|RR_people_mid', 0.47, 'rate ratio per resident, whole'),
    ('RR_area_mid', 0.37, 'rate ratio per built area, cores'),
    ('periphery|RR_area_mid', 0.24, 'rate ratio per built area, periphery'),
    ('whole|share_people_inf_mid', 0.15, 'share of affected residents in informal settlements'),
    ('whole|per1000_yr_inf_mid', 0.7, 'informal residents affected per 1,000 per year'),
    ('whole|per1000_yr_oth_mid', 1.5, 'other residents affected per 1,000 per year'),
    ('whole|area_share_inf_ge1ha_mid', 0.31, 'share of removed area in events >= 1 ha, informal'),
    ('whole|area_share_oth_ge1ha_mid', 0.08, 'same, other'),
    ('whole|area_share_inf_ge5ha_mid', 0.17, 'share in events >= 5 ha, informal'),
    ('whole|area_share_oth_ge5ha_mid', 0.02, 'same, other'),
    ('whole|corridor_area_share_inf_mid', 0.11, 'share of removed area in corridors, informal'),
    ('whole|corridor_area_share_oth_mid', 0.03, 'same, other'),
    ('alpha_inf_xmin8', 2.1, 'tail exponent, informal (s_min 8, recall-corrected)'),
    ('alpha_oth_xmin8', 3.1, 'tail exponent, other'),
    ('recall_cores_mid', 0.43, 'recall of the building maps, cores'),
    ('recall_periphery_mid', 0.33, 'recall, periphery'),
    ('median_loco_auc', 0.82, 'classifier, median leave-one-city-out AUC'),
]


def build_pool(cores, tile_units=(), label_source='pre'):
    meta = cities().set_index('slug'); stats = []
    tm = pd.read_csv(ROOT / 'tiles_meta.csv').set_index('city') if (ROOT / 'tiles_meta.csv').exists() else None
    for s in list(cores) + list(tile_units):
        try:
            if '__t' in s: stats.append(city_stats(s, meta.loc[parent(s), 'region'], 'periphery', float(tm.loc[parent(s), 'expand'])))
            else: stats.append(city_stats(s, meta.loc[s, 'region'], label_source=label_source))
        except Exception as e:
            log('SKIP', s, type(e).__name__, str(e)[:200])
    log('units pooled', len(stats))
    return Pool(stats)


def _scalars(r): return {k: v for k, v in r.items() if np.isscalar(v)}


def add_derived(r):
    """Quantities built from several pooled estimates."""
    if 'periphery|rate_pct_yr_typed_mid' in r:
        r['periphery_over_core_rate'] = r['periphery|rate_pct_yr_typed_mid'] / r['rate_pct_yr_typed_mid']
        r['periphery_over_core_per1000'] = r['periphery|per1000_yr_typed_mid'] / r['per1000_yr_typed_mid']
    return r


def per_city(pool, point):
    """City estimates (core, expanded periphery, whole) with the pooled recall corrections."""
    q = {}
    for c in pool.CITIES:
        f = data_dir() / 'cities' / c / 'quality.json'
        q[c] = json.loads(f.read_text()) if f.exists() else {}
    rows = []
    for i, c in enumerate(pool.CITIES):
        w = np.zeros(len(pool.CITIES)); w[i] = 1
        r = pool.estimate(w, rec=point['_recall'], srec=point['_srw'])
        cs = pool.s[pool.units.index(c)]
        row = dict(city=c, region=pool.city_region[c], built_oth_km2=cs.built[0], built_inf_km2=cs.built[1],
                   s1_conf_all=cs.f[2], s1_conf_oth=cs.f[0], s1_conf_inf=cs.f[1],
                   n_tiles=int(((pool.city == c) & (pool.zone == 'periphery')).sum()), pop_core=cs.pop[2], pop_core_typed=cs.pop[0] + cs.pop[1])
        row.update(q[c])
        for k, v in r.items():
            if np.isscalar(v) and any(x in k for x in ('rate_', 'per1000_', 'RR_', 'ratio_', 'area_share_', 'people_yr')): row[k] = v
        rows.append(row)
    return pd.DataFrame(rows)


def powerlaw(pool, point, nboot=300, zone=None):
    ev = pd.concat([c.events for c in pool.s], ignore_index=True); ev = ev[ev.type >= 0]
    if zone: ev = ev[ev.zone == zone]
    sr = point['_size_recall']                           # zone -> [tag][type] -> recall per bin
    def fit(d, xmin, corr):
        out = {}
        for t in (0, 1):
            v = d[d.type == t]; x = v['size'].values.astype(float)
            rs = np.where(v.zone.values == 'core', np.array(sr['core'][1][t])[size_bin(x)],
                          np.array(sr.get('periphery', sr['core'])[1][t])[size_bin(x)]) if corr else 1
            w = v.w_mid.values * v.expand.values / rs; out[t] = alpha_hat(x, w, xmin)
        return out
    rows = []; rng = np.random.default_rng(0); groups = {c: g for c, g in ev.groupby('city')}; cl = list(groups)
    for corr in (True, False):
        for xmin in (2, 4, 8):
            pt = fit(ev, xmin, corr); B = []
            for _ in range(nboot):
                d = pd.concat([groups[c] for c in rng.choice(cl, len(cl))]); b = fit(d, xmin, corr); B.append([b[0], b[1], b[1] - b[0]])
            B = np.array(B); lo, hi = np.nanpercentile(B, [2.5, 97.5], 0)
            rows.append(dict(recall_corrected=corr, xmin=xmin, alpha_oth=pt[0], alpha_oth_lo=lo[0], alpha_oth_hi=hi[0],
                             alpha_inf=pt[1], alpha_inf_lo=lo[1], alpha_inf_hi=hi[1], diff=pt[1] - pt[0], diff_lo=lo[2], diff_hi=hi[2]))
    PLc = []
    rs = {(z, t): np.array(sr.get(z, sr['core'])[1][t]) for z in ('core', 'periphery') for t in (0, 1)}
    ev = ev.assign(wr=ev.w_mid.values * ev.expand.values / np.array([rs[(z, t)][b] for z, t, b in zip(ev.zone, ev.type, size_bin(ev['size'].values))]))
    for c, v in ev.groupby('city'):
        for s_ in (0, 1):
            u = v[v.type == s_]; x = u['size'].values.astype(float); w = u.wr.values
            if w.sum() < 60 or (x >= 2).sum() < 40: continue
            PLc.append(dict(city=c, stratum=s_, n_eff=w.sum(), alpha=alpha_hat(x, w, 2)))
    pd.DataFrame(PLc).to_csv(results_dir() / 'powerlaw_by_city.csv', index=False)
    return pd.DataFrame(rows), ev


def fmt(v, d=2):
    return '' if v is None or not np.isfinite(v) else f'{v:.{d}f}'


def _ci(C, k, d=2):
    return f"{fmt(C.loc[k, 'ci_lo'], d)}-{fmt(C.loc[k, 'ci_hi'], d)}" if k in C.index else ''


def large_rows(Cx, px, scope, region='all'):
    pre = '' if scope == 'core' else f'{scope}|'; out = []
    for k in CLASSES + ['ge1ha', 'allsizes']:
        for basis, rp, rat in (('cells (regional recall)', 'cellrate_ha_per_1000ha_yr', 'cellRR'),
                               ('events (size-dependent recall)', 'rate_ha_per_1000ha_yr', 'ratio')):
            if basis.startswith('cells') and k == 'allsizes': continue
            row = dict(scope=scope, region=region, size_class=k, basis=basis)
            for t in ('inf', 'oth'):
                m = f'{pre}{rp}_{t}_{k}_mid'; row[f'{t}_ha_per_1000ha_yr'] = Cx.loc[m, 'estimate']
                row[f'{t}_ci'] = _ci(Cx, m, 3); row[f'{t}_lo_bound'] = px[f'{pre}{rp}_{t}_{k}_lo']; row[f'{t}_hi_bound'] = px[f'{pre}{rp}_{t}_{k}_hi']
            m = f'{pre}{rat}_{k}_mid'; row['ratio_inf_oth'] = Cx.loc[m, 'estimate']; row['ratio_ci'] = _ci(Cx, m)
            row['ratio_lo_bound'] = px[f'{pre}{rat}_{k}_lo']; row['ratio_hi_bound'] = px[f'{pre}{rat}_{k}_hi']
            out.append(row)
    return out


def run(cores, tile_units=(), nboot=None):
    R = results_dir(); pool = build_pool(cores, tile_units)
    point = add_derived(pool.estimate()); boot = pool.bootstrap(nboot)
    boot = pd.DataFrame([add_derived(dict(r)) for _, r in boot.iterrows()])
    ci = ci_table(_scalars(point), boot); ci.to_csv(R / 'pooled_all_metrics.csv', index=False); C = ci.set_index('metric')

    # recall tables
    rows = []
    for g, t in point['_recall'].items():
        for qi, tag in enumerate(TAGS):
            rows.append(dict(group=g, bound=tag, q=cfg()['correction']['q'][tag], recall_other=t[qi, 0], recall_informal=t[qi, 1], recall_all=t[qi, 2]))
    pd.DataFrame(rows).to_csv(R / 'recall_by_group.csv', index=False)
    from .analysis import _recall
    wc, _ = pool.unit_weights()
    rec_zone = {z: _recall(np.tensordot((pool.zone == z) * wc, pool.rc, 1)[1, 2]) for z in ('core', 'periphery') if (pool.zone == z).any()}
    bins = cfg()['events']['size_bins_cells']; rows = []
    for z, v in point['_size_recall'].items():
        for ti, tag in enumerate(TAGS):
            for t, tn in enumerate(('other', 'informal')):
                for j in range(len(bins) - 1):
                    rows.append(dict(zone=z, bound=tag, type=tn, bin_cells=f'{bins[j]}-{bins[j + 1] - 1}', recall=v[ti][t][j]))
    pd.DataFrame(rows).to_csv(R / 'recall_by_size.csv', index=False)

    pc = per_city(pool, point); pc.to_csv(R / 'city_estimates.csv', index=False)
    keep = ['city', 'region', 'n_tiles'] + [c for c in pc.columns if ('rate_ha_per_1000ha_yr' in c or c.split('|')[-1].startswith('ratio_')) and c.endswith('_mid')]
    pc[keep].to_csv(R / 'large_events_by_city.csv', index=False)

    # large events: scopes, and by region for the whole urban centres
    scopes = [sc for sc in SCOPES if sc == 'core' or (pool.zone == 'periphery').any()]
    top = scopes[-1]                                   # 'whole' when tiles are present, else 'core'
    L = []
    for sc in scopes: L += large_rows(C, point, sc)
    nb = max(200, (nboot or cfg()['bootstrap']['n']) // 4)
    for reg in pool.REG:
        # regional estimates keep the recall corrections of the whole sample (regions for cores, all tiles for the periphery)
        fx = dict(rec=point['_recall'], srec=point['_srw'])
        pr = add_derived(pool.estimate(pool.region_weights(reg), scopes=(top,), **fx))
        br = pool.bootstrap(nboot=nb, within=reg, scopes=(top,), **fx)
        cr = ci_table(_scalars(pr), br).set_index('metric'); L += large_rows(cr, pr, top, reg)
    LS = pd.DataFrame(L); LS.to_csv(R / 'large_events_summary.csv', index=False)
    # key estimates by region and scope, with city-bootstrap intervals within the region
    keys = ['rate_pct_yr_typed', 'per1000_yr_typed', 'people_yr_typed', 'rate_pct_yr_inf', 'rate_pct_yr_oth', 'per1000_yr_inf', 'per1000_yr_oth',
            'people_yr_inf', 'people_yr_oth', 'RR_area', 'RR_people', 'share_people_inf', 'area_share_inf_ge1ha', 'area_share_oth_ge1ha',
            'corridor_area_share_inf', 'corridor_area_share_oth']
    rows = []
    for reg in pool.REG:
        pr = pool.estimate(pool.region_weights(reg), scopes=scopes, **fx); br = pool.bootstrap(nboot=nb, within=reg, scopes=scopes, **fx)
        cr = ci_table(_scalars(pr), br).set_index('metric')
        for sc in scopes:
            pre = '' if sc == 'core' else f'{sc}|'
            for k in keys:
                for tag in TAGS:
                    m = f'{pre}{k}_{tag}'
                    if m in cr.index: rows.append(dict(region=reg, scope=sc, metric=k, bound=tag, estimate=cr.loc[m, 'estimate'],
                                                       ci_lo=cr.loc[m, 'ci_lo'], ci_hi=cr.loc[m, 'ci_hi']))
    pd.DataFrame(rows).to_csv(R / 'region_estimates.csv', index=False)

    # proximity
    rows = []
    for sc in scopes:
        pre = '' if sc == 'core' else f'{sc}|'
        for fe in NEARF:
            for d in NEAR:
                for t in ('inf', 'oth'):
                    row = dict(scope=sc, feature=fe, within_m=d, type=t, built_share=point[f'{pre}near_{fe}_{d}_built_{t}'])
                    for gname in ('lt1ha', 'ge1ha', 'ge5ha', 'all'):
                        m = f'{pre}near_{fe}_{d}_{gname}_{t}_mid'; row[f'removed_{gname}'] = C.loc[m, 'estimate']; row[f'removed_{gname}_ci'] = _ci(C, m)
                        m = f'{pre}enrich_{fe}_{d}_{gname}_{t}_mid'; row[f'enrich_{gname}'] = C.loc[m, 'estimate']; row[f'enrich_{gname}_ci'] = _ci(C, m)
                    rows.append(row)
    PX = pd.DataFrame(rows); PX.to_csv(R / 'proximity_summary.csv', index=False)

    PL, ev = powerlaw(pool, point); PL.to_csv(R / 'powerlaw.csv', index=False)
    (data_dir() / 'derived').mkdir(exist_ok=True); ev.to_parquet(data_dir() / 'derived' / 'events_all.parquet')

    # reproduction check
    auc = pd.read_csv(R / 'labels_loco_auc.csv').auc.median() if (R / 'labels_loco_auc.csv').exists() else np.nan
    pl = PL[(PL.recall_corrected) & (PL.xmin == 8)].iloc[0]
    extra = {'alpha_inf_xmin8': pl.alpha_inf, 'alpha_oth_xmin8': pl.alpha_oth, 'recall_cores_mid': rec_zone['core'],
             'recall_periphery_mid': rec_zone['periphery'], 'median_loco_auc': auc}
    rec_zone.setdefault('periphery', np.nan)
    RC = pd.DataFrame([dict(metric=k, description=d, manuscript=v, reproduced=extra.get(k, point.get(k, np.nan)), ci=_ci(C, k))
                       for k, v, d in MANUSCRIPT])
    RC.to_csv(R / 'reproduction_check.csv', index=False)
    st = pd.read_csv(ROOT / 'reference' / 'Supplementary_Table_1.csv'); st = st[st.selected == True]
    st['slug'] = cities().set_index('city').loc[st.city, 'slug'].values
    cols = ['slug', 'built2016_km2', 'unstable_share', 's1_coverage', 's1_confirmation', 'removal_pct_yr_mid', 'per1000_yr_mid',
            'rate_ratio_informal_other_area']
    cmp = pc.merge(st[cols], left_on='city', right_on='slug', suffixes=('', '_paper'))
    cmp = cmp[['city', 'region', 'built2016_km2', 'built2016_km2_paper', 'unstable_share', 'unstable_share_paper', 's1_coverage',
               's1_coverage_paper', 's1_confirmation', 's1_confirmation_paper', 'rate_pct_yr_all_mid', 'removal_pct_yr_mid',
               'per1000_yr_all_mid', 'per1000_yr_mid', 'RR_area_mid', 'rate_ratio_informal_other_area']]
    cmp.to_csv(R / 'city_check_vs_supplementary_table.csv', index=False)
    label_sensitivity(cores, pool, point, R)
    recall_ci(pool, R, nboot or cfg()['bootstrap']['n'])
    json.dump({k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in point.items() if not k.startswith('_')},
              open(R / 'pooled_point.json', 'w'), indent=0, default=float)
    write_report(R, LS, PX, PL, RC, len(pool.CITIES), int((pool.zone == 'periphery').sum()))
    from .tables import supplementary_table_1
    supplementary_table_1()
    return pool, point, C


def label_sensitivity(cores, pool, point, R):
    """Rate ratios in the cores with the map made after removal (CSMD) instead of labels from before removal."""
    pc = build_pool(cores, label_source='csmd'); rows = []
    for lab_, P_ in (('pre', pool), ('csmd', pc)):
        pt_ = P_.estimate(scopes=('core',))
        for reg in ['All'] + P_.REG:
            w = None if reg == 'All' else P_.region_weights(reg)
            r = P_.estimate(w, scopes=('core',), rec=pt_['_recall'], srec=pt_['_srw']); rows.append(dict(label=lab_, region=reg, **{k: r[f'{k}_{t}'] for k in ('RR_area', 'RR_people') for t in ('mid',)}))
    pd.DataFrame(rows).to_csv(R / 'label_sensitivity.csv', index=False)
    pt = pc.estimate(scopes=('core',)); cr = []
    for i, c in enumerate(pc.CITIES):
        w = np.zeros(len(pc.CITIES)); w[i] = 1; r = pc.estimate(w, rec=pt['_recall'], srec=pt['_srw'], scopes=('core',))
        cr.append(dict(city=c, RR_area_csmd_mid=r['RR_area_mid'], RR_people_csmd_mid=r['RR_people_mid']))
    pd.DataFrame(cr).to_csv(R / 'city_rr_csmd.csv', index=False)


def recall_ci(pool, R, nboot):
    """Recall of the building maps (all cells) by zone and q, with city-bootstrap intervals."""
    from .analysis import _recall
    rng = np.random.default_rng(0); rows = []
    for z in ('core', 'periphery'):
        m = pool.zone == z
        if not m.any(): continue
        for qi, tag in enumerate(TAGS):
            est = _recall(np.tensordot(m * 1.0, pool.rc, 1)[qi, 2]); B = []
            for _ in range(nboot):
                w = np.zeros(len(pool.CITIES)); np.add.at(w, rng.integers(0, len(pool.CITIES), len(pool.CITIES)), 1)
                B.append(_recall(np.tensordot(m * w[pool.cidx], pool.rc, 1)[qi, 2]))
            rows.append(dict(zone=z, bound=tag, q=cfg()['correction']['q'][tag], recall=est, ci_lo=np.nanpercentile(B, 2.5), ci_hi=np.nanpercentile(B, 97.5)))
    pd.DataFrame(rows).to_csv(R / 'recall_by_zone.csv', index=False)


def write_report(R, LS, PX, PL, RC, ncity, ntile):
    t = [f'# Removal by event size, proximity and reproduction check\n\n{ncity} cities: 20 x 20 km cores and {ntile} sampled '
         '10 x 10 km peripheral tiles, expanded to whole urban centres. Central estimates use S1 sensitivity r = 0.65 and '
         'reference percentile q = 1; bounds pair r = 0.8 with q = 2 (lo) and r = 0.5 with q = 0.5 (hi). Intervals are '
         '2.5-97.5th percentiles of a city bootstrap that re-estimates the recall corrections in every replicate.\n']
    t.append('## Annual removed area per 1,000 ha of 2016-17 built area, by event size\n')
    t.append('Cell basis: each detected cell weighted by Methods eq. 2 and the regional recall, split by the size of the event it '
             'belongs to. Event basis: each event weighted by its posterior probability and by the inverse of size-dependent recall.\n')
    cols = ['scope', 'size_class', 'basis', 'inf_ha_per_1000ha_yr', 'inf_ci', 'oth_ha_per_1000ha_yr', 'oth_ci', 'ratio_inf_oth', 'ratio_ci',
            'ratio_lo_bound', 'ratio_hi_bound']
    t.append(LS[LS.region == 'all'][cols].to_markdown(index=False, floatfmt='.3f'))
    t.append('\n\n### Whole urban centres by region (cell basis)\n')
    r = LS[(LS.region != 'all') & LS.basis.str.startswith('cells')]
    t.append(r[['region', 'size_class', 'inf_ha_per_1000ha_yr', 'oth_ha_per_1000ha_yr', 'ratio_inf_oth', 'ratio_ci']].to_markdown(index=False, floatfmt='.3f'))
    t.append('\n\n## Share of corrected removed area within a distance of lines, against the share of built area\n')
    p = PX[PX.feature.isin(['transport', 'major', 'rail', 'water', 'majorpre', 'railpre']) & (PX.within_m == 50)]
    t.append(p[['scope', 'feature', 'type', 'built_share', 'removed_lt1ha', 'removed_ge1ha', 'removed_ge1ha_ci', 'enrich_lt1ha',
                'enrich_ge1ha', 'enrich_ge1ha_ci']].to_markdown(index=False, floatfmt='.2f'))
    t.append('\n\n## Event-size exponent (whole urban centres)\n'); t.append(PL.to_markdown(index=False, floatfmt='.2f'))
    t.append('\n\n## Reproduction check against the manuscript\n'); t.append(RC.to_markdown(index=False, floatfmt='.3f'))
    t.append('\n\nPer-city comparison with Supplementary Table 1: `city_check_vs_supplementary_table.csv`.\n')
    (R / 'REPORT.md').write_text('\n'.join(t), encoding='utf-8')
