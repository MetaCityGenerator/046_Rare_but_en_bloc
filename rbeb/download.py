"""Per-city inputs on the city grid. Every step writes one file in data/cities/<slug>/ and is skipped if it exists.

  obt.npz      Open Buildings 2.5D Temporal 2016-2023: P presence x200 (uint8, 6.25 m), H height m (uint8), V valid,
               count2017 buildings per 25 m cell
  s1.npz       Sentinel-1 RTC VV annual median (dB), one relative orbit
  s2.npz       Sentinel-2 L2A annual median of B02, B04, B08, B11 (reflectance x1e4, offset removed)
  pop.npy      GHS-POP R2023A 2015, residents per 25 m cell
  csmd.npz     CSMD segment predictions rasterised (prob, label, seg)
  cov.npz      distances to Overture major/secondary roads, rail, water; Copernicus DEM slope
"""
import json, os, re, warnings, zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

warnings.filterwarnings('ignore', message='All-NaN slice')
warnings.filterwarnings('ignore', message='Mean of empty slice')
from .common import cfg, city_dir, city_row, download, gdal_env, grid_for, http, http_json, log, raw_dir

YEARS = cfg()['grid']['years']
PC_STAC = 'https://planetarycomputer.microsoft.com/api/stac/v1/search'
PC_TOKEN = 'https://planetarycomputer.microsoft.com/api/sas/v1/token/'


# ===================================================================== Open Buildings 2.5D Temporal
OBT = 'https://storage.googleapis.com/open-buildings-temporal-data/'


def _manifest_index():
    f = raw_dir('obt') / 'manifest_index.json'
    if not f.exists():
        names, tok = [], None
        while True:
            url = 'https://storage.googleapis.com/storage/v1/b/open-buildings-temporal-data/o?prefix=v1/manifests/&maxResults=5000'
            d = http_json(url + (f'&pageToken={tok}' if tok else ''))
            names += [i['name'] for i in d.get('items', []) if i['name'].endswith('.json')]
            tok = d.get('nextPageToken')
            if not tok: break
        tmp = f.with_suffix(f'.{os.getpid()}.tmp'); tmp.write_text(json.dumps(names)); os.replace(tmp, f)
    return json.loads(f.read_text())


def _manifest(name):
    f = raw_dir('obt/manifests') / name.replace('/', '__')
    if f.exists():
        try: return json.loads(f.read_text())
        except ValueError: pass                      # partial file from an interrupted run
    b = http(OBT + name); tmp = f.with_suffix(f'.{os.getpid()}.tmp'); tmp.write_bytes(b); os.replace(tmp, f)
    return json.loads(b)


def _obt_tiles(epsg, year, box):
    out = []
    for m in [m for m in _manifest_index() if f'EPSG_{epsg}_{year}_06_30' in m]:
        d = _manifest(m); pre = d['uriPrefix'].replace('gs://open-buildings-temporal-data/', '')
        for ts in d['tilesets']:
            for s in ts['sources']:
                a = s['affineTransform']; w = s['dimensions']['width'] * a['scaleX']; h = s['dimensions']['height'] * -a['scaleY']
                if a['translateX'] < box[2] and a['translateX'] + w > box[0] and a['translateY'] - h < box[3] and a['translateY'] > box[1]:
                    out.append(pre + s['uris'][0])
    return sorted(set(out))


def _obt_read(uri, g, bands):
    """Read bands of one tile at g.res by overview averaging and place it on the city grid (nearest)."""
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.windows import from_bounds
    box, R = g.box, g.res
    with rasterio.Env(**gdal_env()):
        with rasterio.open('/vsicurl/' + OBT + uri) as s:
            b = (max(box[0], s.bounds.left), max(box[1], s.bounds.bottom), min(box[2], s.bounds.right), min(box[3], s.bounds.top))
            if b[0] >= b[2] or b[1] >= b[3]: return None
            w = from_bounds(*b, s.transform).round_offsets().round_lengths()
            oh, ow = max(1, int(w.height * s.res[0] / R)), max(1, int(w.width * s.res[0] / R))
            a = s.read(bands, window=w, out_shape=(len(bands), oh, ow), resampling=Resampling.average).astype(np.float32)
            wt = s.window_transform(w) * rasterio.Affine.scale(w.width / ow, w.height / oh); native = s.res[0]
    c0 = max(int(np.floor((b[0] - box[0]) / R)), 0); c1 = min(int(np.ceil((b[2] - box[0]) / R)), g.N)
    r0 = max(int(np.floor((box[3] - b[3]) / R)), 0); r1 = min(int(np.ceil((box[3] - b[1]) / R)), g.N)
    sub = g.transform(R) * rasterio.Affine.translation(c0, r0)
    out = np.full((len(bands), r1 - r0, c1 - c0), np.nan, np.float32)
    for k in range(len(bands)):
        reproject(np.where(a[k] < 0, np.nan, a[k]), out[k], src_transform=wt, src_crs=g.crs, dst_transform=sub, dst_crs=g.crs,
                  resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    return r0, c0, out, native


def obt(slug):
    f = city_dir(slug) / 'obt.npz'
    if f.exists(): return f
    g = grid_for(slug); T = len(YEARS)
    P = np.zeros((T, g.N, g.N), np.uint8); H = np.zeros_like(P); V = np.zeros((T, g.N, g.N), bool); C = None
    for k, yr in enumerate(YEARS):
        uris = _obt_tiles(g.epsg, yr, g.box); bands = [3, 2, 1] if yr == 2017 else [3, 2]   # presence, height, count
        acc = np.full((len(bands), g.N, g.N), np.nan, np.float32); native = 0.5
        with ThreadPoolExecutor(cfg()['download']['threads']) as ex:
            for o in ex.map(lambda u: _obt_read(u, g, bands), uris):
                if o is None: continue
                r0, c0, o, native = o; A = acc[:, r0:r0 + o.shape[1], c0:c0 + o.shape[2]]
                m = np.isnan(A[0]) & ~np.isnan(o[0]); A[:, m] = o[:, m]
        V[k] = ~np.isnan(acc[0])
        P[k] = np.clip(np.nan_to_num(acc[0]) * 200, 0, 200).astype(np.uint8)
        H[k] = np.clip(np.nan_to_num(acc[1]), 0, 255).astype(np.uint8)
        if yr == 2017:   # fractional count per native pixel -> buildings per 25 m cell
            cnt = np.nan_to_num(acc[2]) * (g.res / native) ** 2
            C = cnt.reshape(g.n, g.k, g.n, g.k).sum((1, 3)).astype(np.float32)
        log(slug, 'OBT', yr, len(uris), 'tiles, valid', round(float(V[k].mean()), 3))
    np.savez_compressed(f, P=P, H=H, V=V, count2017=C, epsg=g.epsg, x0=g.x0, y0=g.y0, res=g.res)
    return f


# ===================================================================== Planetary Computer helpers
def _stac(collection, bbox, dt, query=None, limit=500):
    feats, body = [], {'collections': [collection], 'bbox': bbox, 'datetime': dt, 'limit': limit}
    if query: body['query'] = query
    while True:
        r = http_json(PC_STAC, body); feats += r['features']
        nxt = [l for l in r.get('links', []) if l['rel'] == 'next']
        if not nxt: return feats
        body = nxt[0]['body']


def _token(collection):
    return http_json(PC_TOKEN + collection)['token']


def _warp_read(href, g, resampling, nodata_src, nodata_dst):
    import rasterio
    from rasterio.vrt import WarpedVRT
    with rasterio.Env(**gdal_env()):
        with rasterio.open('/vsicurl/' + href) as s:
            with WarpedVRT(s, crs=g.crs, transform=g.transform(), width=g.n, height=g.n, resampling=resampling,
                           src_nodata=nodata_src, nodata=nodata_dst) as v:
                return v.read(1, out_dtype='float32')


# ===================================================================== Sentinel-1
def s1(slug):
    from rasterio.warp import Resampling
    f = city_dir(slug) / 's1.npz'
    if f.exists(): return f
    g = grid_for(slug); per = cfg()['s1']['per_year']
    # search box: square of side search_box_m from the core's north-west corner (30 km for the published results; the
    # scene list, and so the evenly spaced annual sample, depends slightly on it)
    from rasterio.warp import transform_bounds
    sb = cfg()['s1'].get('search_box_m', g.L)
    bbox = list(transform_bounds(g.crs, 'EPSG:4326', g.x0, g.y0 - sb, g.x0 + sb, g.y0))
    allf = [x for x in _stac('sentinel-1-rtc', bbox, f'{YEARS[0]}-01-01/{YEARS[-1]}-12-31', limit=200) if 'vv' in x['assets']]
    cnt = Counter((x['properties']['sat:relative_orbit'], x['properties']['datetime'][:4]) for x in allf)
    orbs = sorted({o for o, _ in cnt})
    # the orbit whose worst-covered year has most scenes (Sentinel-1B failed in Dec 2021)
    orb = max(orbs, key=lambda o: (min(cnt.get((o, str(y)), 0) for y in YEARS), sum(cnt.get((o, str(y)), 0) for y in YEARS)))
    tok = _token('sentinel-1-rtc'); VV = np.full((len(YEARS), g.n, g.n), np.nan, np.float32); nsc = []
    for k, y in enumerate(YEARS):
        fs = sorted([x for x in allf if x['properties']['sat:relative_orbit'] == orb and x['properties']['datetime'][:4] == str(y)],
                    key=lambda x: x['properties']['datetime'])
        if len(fs) > per: fs = [fs[i] for i in np.linspace(0, len(fs) - 1, per).astype(int)]
        with ThreadPoolExecutor(cfg()['download']['threads']) as ex:
            st = list(ex.map(lambda x: _warp_read(x['assets']['vv']['href'] + '?' + tok, g, Resampling.average, 0, np.nan), fs))
        if st:
            S = np.stack(st); S[S <= 0] = np.nan
            with np.errstate(all='ignore'): VV[k] = 10 * np.log10(np.nanmedian(S, 0))
        nsc.append(len(fs)); log(slug, 'S1', y, 'orbit', orb, 'scenes', len(fs))
    np.savez_compressed(f, VV=VV, orbit=orb, scenes=np.array(nsc))
    return f


# ===================================================================== Sentinel-2
S2_BANDS = ['B02', 'B04', 'B08', 'B11']


def _s2_scene(x, g, tok):
    from rasterio.warp import Resampling
    scl = _warp_read(x['assets']['SCL']['href'] + '?' + tok, g, Resampling.nearest, 0, 0)
    ok = np.isin(scl, [4, 5, 6, 7])                       # vegetation, bare, water, unclassified
    if ok.mean() < 0.2: return None
    off = 1000. if str(x['properties'].get('s2:processing_baseline', '00.00')) >= '04.00' else 0.
    out = np.full((len(S2_BANDS), g.n, g.n), np.nan, np.float32)
    for i, b in enumerate(S2_BANDS):
        a = _warp_read(x['assets'][b]['href'] + '?' + tok, g, Resampling.average, 0, 0)
        out[i] = np.where(ok & (a > 0), a - off, np.nan)
    return out


def s2(slug):
    f = city_dir(slug) / 's2.npz'
    if f.exists(): return f
    g = grid_for(slug); c = cfg()['s2']; tok = _token('sentinel-2-l2a')
    R = np.full((len(YEARS), len(S2_BANDS), g.n, g.n), np.nan, np.float32)
    for k, y in enumerate(YEARS):
        fs = _stac('sentinel-2-l2a', g.bbox4326(), f'{y}-01-01/{y}-12-31', {'eo:cloud_cover': {'lt': c['max_cloud']}})
        fs = sorted(fs, key=lambda x: x['properties']['eo:cloud_cover'])[:c['per_year']]
        with ThreadPoolExecutor(min(5, cfg()['download']['threads'])) as ex:
            st = [a for a in ex.map(lambda x: _s2_scene(x, g, tok), fs) if a is not None]
        if st:
            with np.errstate(all='ignore'): R[k] = np.nanmedian(np.stack(st), 0)
        log(slug, 'S2', y, 'scenes', len(fs), 'used', len(st), 'valid', round(float(np.isfinite(R[k, 0]).mean()), 2))
    np.savez_compressed(f, R=R)
    return f


# ===================================================================== GHS-POP 2015
GHS = ('https://jeodpp.jrc.ec.europa.eu/ftp/jrc-opendata/GHSL/GHS_POP_GLOBE_R2023A/'
       'GHS_POP_E2015_GLOBE_R2023A_54009_100/V1-0/tiles/')
GHS_NAME = 'GHS_POP_E2015_GLOBE_R2023A_54009_100_V1_0_R{r}_C{c}'


def pop(slug):
    import rasterio
    from rasterio.vrt import WarpedVRT
    from rasterio.warp import Resampling, transform as wtransform
    f = city_dir(slug) / 'pop.npy'
    if f.exists(): return f
    g = grid_for(slug); L = g.L
    xs = [g.x0, g.x0 + L, g.x0, g.x0 + L, g.x0 + L / 2]; ys = [g.y0, g.y0, g.y0 - L, g.y0 - L, g.y0 - L / 2]
    mx, my = wtransform(g.crs, 'ESRI:54009', xs, ys)
    tiles = sorted({(int((9000000 - y) // 1e6) + 1, int((x + 18041000) // 1e6) + 1) for x, y in zip(mx, my)})
    out = np.zeros((g.n, g.n), np.float32)
    for r, c in tiles:
        name = GHS_NAME.format(r=r, c=c); z = raw_dir('ghs_pop') / f'{name}.zip'
        try: download(GHS + name + '.zip', z)
        except Exception as e:
            if getattr(e, 'code', None) == 404: log(slug, 'GHS-POP tile does not exist (ocean)', r, c); continue
            raise                                  # server error: do not save an incomplete population grid
        with rasterio.open(f'/vsizip/{z.as_posix()}/{name}.tif') as s:
            with WarpedVRT(s, crs=g.crs, transform=g.transform(), width=g.n, height=g.n, resampling=Resampling.average,
                           src_nodata=s.nodata, nodata=np.nan) as v:
                a = v.read(1, out_dtype='float32')
        out = np.where(np.isfinite(a) & (a > 0), a / 16.0, out)        # per 100 m cell -> per 25 m cell
    np.save(f, out); log(slug, 'population (M)', round(float(out.sum()) / 1e6, 2))
    return f


# ===================================================================== CSMD
def csmd_zip():
    c = cfg()['csmd']; z = raw_dir('csmd') / c['file']
    if not z.exists():
        log('downloading CSMD predictions (1.4 GB) from Zenodo record', c['zenodo_record'])
        download(f"https://zenodo.org/records/{c['zenodo_record']}/files/{c['file']}?download=1", z)
    return z


def _csmd_country(country):
    d = raw_dir('csmd'); f = d / f'{country}_rf_preds.gpkg'
    if not f.exists():
        with zipfile.ZipFile(csmd_zip()) as zf:
            m = [n for n in zf.namelist() if re.split(r'[\\/]', n)[-1] == f'{country}_rf_preds.gpkg']
            if not m: raise FileNotFoundError(f'{country} not in CSMD predictions.zip')
            tmp = f.with_suffix(f'.{os.getpid()}.tmp')
            with zf.open(m[0]) as src, open(tmp, 'wb') as dst:
                while True:
                    b = src.read(1 << 22)
                    if not b: break
                    dst.write(b)
            os.replace(tmp, f)
    return f


def csmd(slug):
    import geopandas as gpd
    from rasterio.features import rasterize
    f = city_dir(slug) / 'csmd.npz'
    if f.exists(): return f
    g = grid_for(slug); gp = _csmd_country(city_row(slug).csmd_country)
    d = gpd.read_file(gp, bbox=tuple(g.bbox4326()), columns=['ID_SEG', 'POP_SEG', 'rf_prob', 'rf_label'])
    out = dict(prob=np.full((g.n, g.n), np.nan, np.float32), label=np.full((g.n, g.n), -1, np.int8),
               seg=np.full((g.n, g.n), -1, np.int32))
    if len(d):
        d = d.to_crs(g.epsg).reset_index(drop=True)
        sid = rasterize(((geom, i) for i, geom in enumerate(d.geometry)), out_shape=(g.n, g.n), transform=g.transform(),
                        fill=-1, dtype='int32')
        ok = sid >= 0; out['seg'] = sid
        out['prob'][ok] = d.rf_prob.values[sid[ok]]; out['label'][ok] = d.rf_label.values[sid[ok]]
    np.savez_compressed(f, **out)
    ok = out['seg'] >= 0
    log(slug, 'CSMD segments', len(d), 'covered', round(float(ok.mean()), 2),
        'deprived share', round(float((out['label'][ok] == 1).mean()), 3) if ok.any() else None)
    return f


# ===================================================================== Overture + DEM covariates
def _overture(con, rel, theme_type, where, bbox):
    from shapely import wkb
    q = f"""SELECT ST_AsWKB(geometry) FROM read_parquet('s3://overturemaps-us-west-2/release/{rel}/{theme_type}/*', hive_partitioning=1)
            WHERE bbox.xmin < {bbox[2]} AND bbox.xmax > {bbox[0]} AND bbox.ymin < {bbox[3]} AND bbox.ymax > {bbox[1]} AND ({where})"""
    return [wkb.loads(bytes(r[0])) for r in con.execute(q).fetchall()]


def _rasterize_lines(geoms, g):
    from pyproj import Transformer
    from rasterio.features import rasterize
    from shapely.ops import transform as shp_transform
    if not geoms: return np.zeros((g.n, g.n), bool)
    tf = Transformer.from_crs(4326, g.epsg, always_xy=True).transform
    gs = [shp_transform(tf, x) for x in geoms]
    return rasterize(((x, 1) for x in gs if not x.is_empty), out_shape=(g.n, g.n), transform=g.transform(), fill=0,
                     all_touched=True, dtype='uint8').astype(bool)


def _dist(mask, cell):
    from scipy.ndimage import distance_transform_edt
    return (distance_transform_edt(~mask) * cell).astype(np.float32) if mask.any() else np.full(mask.shape, 1e5, np.float32)


def _slope(g):
    from rasterio.warp import Resampling
    import rasterio
    from rasterio.vrt import WarpedVRT
    feats = http_json(PC_STAC, {'collections': ['cop-dem-glo-30'], 'bbox': g.bbox4326(pad=500), 'limit': 50})['features']
    tok = _token('cop-dem-glo-30'); dem = np.full((g.n, g.n), np.nan, np.float32)
    for x in feats:
        with rasterio.Env(**gdal_env()):
            with rasterio.open('/vsicurl/' + x['assets']['data']['href'] + '?' + tok) as s:
                with WarpedVRT(s, crs=g.crs, transform=g.transform(), width=g.n, height=g.n, resampling=Resampling.bilinear) as v:
                    a = v.read(1, out_dtype='float32', masked=True).filled(np.nan)
        dem = np.where(np.isnan(dem), a, dem)
    gy, gx = np.gradient(np.nan_to_num(dem, nan=np.nanmedian(dem)), g.cell)
    return dem, np.degrees(np.arctan(np.hypot(gx, gy))).astype(np.float32)


def covariates(slug):
    """Distances (m) to Overture major roads (motorway/trunk/primary), secondary roads, rail and water; slope.
    *_pre variants exclude line cells that were built in 2016-17 (lines later driven through removed buildings)."""
    import duckdb
    from .detect import built_2016_17
    f = city_dir(slug) / 'cov.npz'
    if f.exists(): return f
    g = grid_for(slug); rel = cfg()['covariates']['overture_release']; bbox = g.bbox4326(pad=3000)
    con = duckdb.connect()
    con.execute("INSTALL httpfs; LOAD httpfs; INSTALL spatial; LOAD spatial; SET s3_region='us-west-2'; SET memory_limit='1GB'; SET threads=4")
    seg = 'theme=transportation/type=segment'
    major = _rasterize_lines(_overture(con, rel, seg, "subtype='road' AND class IN ('motorway','trunk','primary')", bbox), g)
    second = _rasterize_lines(_overture(con, rel, seg, "subtype='road' AND class IN ('secondary')", bbox), g)
    rail = _rasterize_lines(_overture(con, rel, seg, "subtype='rail'", bbox), g)
    water = _rasterize_lines(_overture(con, rel, 'theme=base/type=water',
                                       "subtype IN ('river','stream','canal','lake','ocean','reservoir','lagoon','water') AND "
                                       "(class IS NULL OR class NOT IN ('swimming_pool','fountain','wastewater','basin','drain','ditch','pond'))",
                                       bbox), g)
    dem, slp = _slope(g); built = built_2016_17(slug).reshape(g.n, g.n); c = g.cell
    np.savez_compressed(f, d_major=_dist(major, c), d_major_pre=_dist(major & ~built, c), d_second=_dist(second, c),
                        d_rail=_dist(rail, c), d_rail_pre=_dist(rail & ~built, c), d_water=_dist(water, c),
                        slope=slp, dem=dem.astype(np.float32), on_major=major, on_second=second, on_rail=rail, on_water=water)
    log(slug, 'covariates: major cells', int(major.sum()), 'rail', int(rail.sum()), 'water', int(water.sum()))
    return f


STEPS = {'obt': obt, 's1': s1, 's2': s2, 'pop': pop, 'csmd': csmd, 'cov': covariates}
