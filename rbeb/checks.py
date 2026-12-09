"""Checks of the informal-settlement labels against outside evidence.

1. Documented clearances (Fig. 2f,g; Supplementary Table 2; Supplementary Fig. 1): share of detected removal cells in a
   box around each documented site that is labelled informal by the map made after removal (CSMD) and by our labels.
2. Official favela boundaries (Extended Data Fig. 5d): IBGE aglomerados subnormais 2019 in the cores of the four
   Brazilian cities; precision, recall and enrichment of our labels and of CSMD, and removal inside vs outside.
Writes results/documented_clearances.csv, results/ibge_check.json, results/ibge_check_city.csv."""
import json, zipfile

import numpy as np
import pandas as pd

from .common import city_dir, download, grid_for, log, raw_dir, results_dir
from .detect import built_states

# city, site, lon0, lon1, lat0, lat1, kind, documented years, sources (Supplementary Table 2)
SITES = [('nairobi', 'Mukuru kwa Njenga 2021 (road)', 36.872, 36.895, -1.322, -1.305, 'eviction'),
         ('nairobi', 'Kibera 2018 (bypass road)', 36.775, 36.800, -1.320, -1.305, 'eviction'),
         ('cairo', 'Maspero Triangle 2018', 31.229, 31.238, 30.049, 30.058, 'eviction'),
         ('cairo', 'Fustat / Batn al-Baqara 2020-22', 31.232, 31.246, 29.998, 30.022, 'eviction'),
         ('abidjan', 'Boribana / 4th bridge 2020-21', -4.075, -4.060, 5.328, 5.342, 'eviction'),
         ('bangkok', 'Tobacco factory -> Benjakitti park (formal)', 100.549, 100.561, 13.724, 13.736, 'formal')]


def site_mask(c, lo0, lo1, la0, la1):
    from pyproj import Transformer
    g = grid_for(c); tr = Transformer.from_crs(4326, g.epsg, always_xy=True)
    (xa, ya), (xb, yb) = tr.transform(lo0, la0), tr.transform(lo1, la1)
    c0, c1 = int((xa - g.x0) / g.cell), int((xb - g.x0) / g.cell); r0, r1 = int((g.y0 - yb) / g.cell), int((g.y0 - ya) / g.cell)
    m = np.zeros((g.n, g.n), bool); m[max(r0, 0):r1, max(c0, 0):c1] = True
    return m.ravel(), (r0, r1, c0, c1)


def documented():
    rows = []
    for c, name, lo0, lo1, la0, la1, kind in SITES:
        if not (city_dir(c) / 'label.npz').exists(): continue
        m, _ = site_mask(c, lo0, lo1, la0, la1)
        e = np.load(city_dir(c) / 'events.npz'); cls, yr = e['cls'], e['yr']
        cs = np.load(city_dir(c) / 'csmd.npz')['label'].ravel(); pl = np.load(city_dir(c) / 'label.npz')['label']
        ev = m & np.isin(cls, (3, 4)) & (cs >= 0)
        yrs = pd.Series(yr[ev]).value_counts(normalize=True).sort_index()
        rows.append(dict(city=c, site=name, kind=kind, n_removal_cells=int(ev.sum()),
                         csmd_informal=float((cs[ev] == 1).mean()) if ev.any() else np.nan,
                         pre_informal=float((pl[ev] == 1).mean()) if ev.any() else np.nan,
                         removal_years=';'.join(f'{int(y)}:{v:.2f}' for y, v in yrs.items())))
    df = pd.DataFrame(rows); df.to_csv(results_dir() / 'documented_clearances.csv', index=False); log(df.round(2).to_string()); return df


IBGE = ('https://geoftp.ibge.gov.br/organizacao_do_territorio/tipologias_do_territorio/aglomerados_subnormais/'
        'resultados_preliminares_2019/base_grafica_20200519_110000.zip')
BR = ['sao_paulo', 'rio_de_janeiro', 'belo_horizonte', 'recife']


def _ibge_polygons():
    import geopandas as gpd
    z = download(IBGE, raw_dir('ibge') / 'base_grafica_20200519_110000.zip'); d = raw_dir('ibge') / 'extracted'
    if not d.exists():
        zipfile.ZipFile(z).extractall(d)
        for inner in d.rglob('*.zip'): zipfile.ZipFile(inner).extractall(inner.parent)
    shp = [p for p in d.rglob('*.shp') if 'AGSN' in p.name.upper()]
    if not shp: raise FileNotFoundError('AGSN_2019 shapefile not found in the IBGE archive')
    return gpd.read_file(shp[0])


def ibge(nboot=1000, seed=1):
    from rasterio.features import rasterize
    from shapely.geometry import box
    ag = _ibge_polygons(); rows, cells = [], {}
    for c in BR:
        g = grid_for(c); S = built_states(c); built = S[0] & S[1]
        core = box(g.x0, g.y0 - g.L, g.x0 + g.L, g.y0); a = ag.to_crs(g.epsg); a = a[a.intersects(core)]
        fav = rasterize(((geom, 1) for geom in a.geometry), out_shape=(g.n, g.n), transform=g.transform(), fill=0, dtype='uint8').ravel().astype(bool) \
            if len(a) else np.zeros(g.n * g.n, bool)
        pre = np.load(city_dir(c) / 'label.npz')['label']; csmd = np.load(city_dir(c) / 'csmd.npz')['label'].ravel()
        e = np.load(city_dir(c) / 'events.npz'); rem = np.isin(e['cls'], (3, 4)) & (e['yr'] >= 2018) & (e['yr'] <= 2022); conf = rem & e['passed']
        m = built & (pre >= 0) & (csmd >= 0)
        cells[c] = dict(fav=fav[m], pre=pre[m] == 1, csmd=csmd[m] == 1, rem=rem[m], conf=conf[m])
        rows.append(dict(city=c, n_polygons=len(a), built_cells=int(m.sum())))

    def stats(d):
        f, p, s = d['fav'], d['pre'], d['csmd']
        out = dict(share_in_ibge=f.mean(), share_pre=p.mean(), share_csmd=s.mean(), precision_pre=f[p].mean(), recall_pre=p[f].mean(),
                   precision_csmd=f[s].mean(), recall_csmd=s[f].mean(), enrich_pre=f[p].mean() / f.mean(), enrich_csmd=f[s].mean() / f.mean())
        for k in ('rem', 'conf'):
            r = d[k]; out[f'rr_ibge_{k}'] = r[f].mean() / r[~f].mean(); out[f'rr_pre_{k}'] = r[p].mean() / r[~p].mean(); out[f'n_{k}_in_ibge'] = int(r[f].sum())
        return {k: float(v) for k, v in out.items()}
    for r in rows: r.update(stats(cells[r['city']]))
    pool = {k: np.concatenate([cells[c][k] for c in BR]) for k in cells[BR[0]]}
    summ = dict(pooled=stats(pool)); rng = np.random.default_rng(seed); B = []
    keys = ['precision_pre', 'recall_pre', 'enrich_pre', 'precision_csmd', 'recall_csmd', 'rr_ibge_rem', 'rr_ibge_conf']
    for _ in range(nboot):
        pick = rng.choice(BR, len(BR)); s_ = stats({k: np.concatenate([cells[c][k] for c in pick]) for k in pool}); B.append([s_[k] for k in keys])
    B = np.array(B); summ['bootstrap95'] = {k: np.nanpercentile(B[:, j], [2.5, 97.5]).tolist() for j, k in enumerate(keys)}
    pd.DataFrame(rows).to_csv(results_dir() / 'ibge_check_city.csv', index=False)
    json.dump(summ, open(results_dir() / 'ibge_check.json', 'w'), indent=1)
    log('IBGE check', {k: round(v, 3) for k, v in summ['pooled'].items()})
    return summ


def run():
    documented()
    try: ibge()
    except Exception as e: log('IBGE check failed:', type(e).__name__, str(e)[:200])
