"""Configuration, paths, network helpers and the city grid."""
import json, os, ssl, time, urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]


@lru_cache(None)
def cfg():
    with open(os.environ.get('RBEB_CONFIG', ROOT / 'config.yaml'), encoding='utf-8') as f:
        return yaml.safe_load(f)


def data_dir():
    p = ROOT / cfg()['data_dir'] if not Path(cfg()['data_dir']).is_absolute() else Path(cfg()['data_dir'])
    p = Path(os.environ.get('RBEB_DATA', p)); p.mkdir(parents=True, exist_ok=True); return p


def results_dir():
    p = Path(os.environ.get('RBEB_RESULTS', ROOT / cfg()['results_dir'])); p.mkdir(parents=True, exist_ok=True); return p


def city_dir(slug):
    p = data_dir() / 'cities' / slug; p.mkdir(parents=True, exist_ok=True); return p


def raw_dir(name=''):
    p = data_dir() / 'raw' / name; p.mkdir(parents=True, exist_ok=True); return p


def cities():
    return pd.read_csv(ROOT / cfg()['cities_file'])


def tiles():
    """Peripheral 10 x 10 km tiles (made by rbeb.periphery.make_tiles); empty if not yet made."""
    f = ROOT / cfg()['tiles_file']
    return pd.read_csv(f) if f.exists() else pd.DataFrame(columns=['unit', 'city', 'centre_lon', 'centre_lat'])


def is_tile(slug): return '__t' in slug


def parent(slug): return slug.split('__t')[0]


def city_row(slug):
    """Row of cities.csv; for a peripheral tile, the parent city's row with the tile centre."""
    c = cities(); r = c[c.slug == parent(slug)]
    if r.empty: raise KeyError(f'unknown city {slug}; see cities.csv')
    r = r.iloc[0].copy()
    if is_tile(slug):
        t = tiles().set_index('unit').loc[slug]; r['centre_lon'], r['centre_lat'] = t.centre_lon, t.centre_lat
    return r


# ---------------------------------------------------------------- network
def _ssl_context():
    ca = os.environ.get('RBEB_CA_BUNDLE') or os.environ.get('SSL_CERT_FILE')
    if ca: return ssl.create_default_context(cafile=ca)
    try:
        import certifi; return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def http(url, data=None, headers=None, tries=5, timeout=120):
    """GET (or POST when data is given) with retries; returns bytes."""
    for k in range(tries):
        try:
            req = urllib.request.Request(url, data=data, headers=headers or {})
            with urllib.request.urlopen(req, timeout=timeout, context=_ssl_context()) as r:
                return r.read()
        except Exception as e:
            if k == tries - 1: raise
            time.sleep(2 * (k + 1))


def http_json(url, body=None):
    if body is None: return json.loads(http(url))
    return json.loads(http(url, json.dumps(body).encode(), {'Content-Type': 'application/json'}))


def download(url, dest, chunk=1 << 22, tries=6):
    """Stream a large file to dest (skips if present); retries server errors, not 404."""
    dest = Path(dest)
    if dest.exists() and dest.stat().st_size > 0: return dest
    for k in range(tries):
        try: return _download(url, dest, chunk)
        except Exception as e:
            if getattr(e, 'code', None) == 404 or k == tries - 1: raise
            time.sleep(10 * (k + 1))


def _download(url, dest, chunk):
    tmp = dest.with_suffix(dest.suffix + f'.{os.getpid()}.part')     # per-process name: parallel workers may fetch the same file
    req = urllib.request.Request(url)
    with urllib.request.urlopen(req, timeout=600, context=_ssl_context()) as r, open(tmp, 'wb') as f:
        while True:
            b = r.read(chunk)
            if not b: break
            f.write(b)
    tmp.replace(dest); return dest


def gdal_env(**extra):
    env = dict(GDAL_DISABLE_READDIR_ON_OPEN='EMPTY_DIR', GDAL_HTTP_MULTIRANGE='YES',
               GDAL_HTTP_MERGE_CONSECUTIVE_RANGES='YES', GDAL_HTTP_MAX_RETRY='6', GDAL_HTTP_RETRY_DELAY='3',
               GDAL_HTTP_TIMEOUT='120', VSI_CACHE='TRUE')
    ca = os.environ.get('RBEB_CA_BUNDLE')
    if ca: env['GDAL_CURL_CA_BUNDLE'] = ca
    env.update(extra); return env


# ---------------------------------------------------------------- grid
class Grid:
    """UTM square centred on a point (rounded to 10 m), 25 m cells: 20 x 20 km cores, 10 x 10 km peripheral tiles."""

    def __init__(self, lon, lat, half=None):
        from pyproj import Transformer
        g = cfg()['grid']; self.half = half or g['core_half_m']; self.res = g['obt_res_m']; self.k = g['cell_k']
        self.N = int(round(2 * self.half / self.res)); self.n = self.N // self.k; self.cell = self.res * self.k
        zone = int((lon + 180) // 6) + 1; self.epsg = (32600 if lat >= 0 else 32700) + zone; self.crs = f'EPSG:{self.epsg}'
        x, y = Transformer.from_crs(4326, self.epsg, always_xy=True).transform(lon, lat)
        x, y = round(x / 10) * 10, round(y / 10) * 10
        self.box = (x - self.half, y - self.half, x + self.half, y + self.half)
        self.x0, self.y0 = self.box[0], self.box[3]; self.L = 2 * self.half

    def transform(self, res=None):
        from rasterio.transform import from_origin
        r = res or self.cell; return from_origin(self.x0, self.y0, r, r)

    def bbox4326(self, pad=0.0):
        from pyproj import Transformer
        t = Transformer.from_crs(self.epsg, 4326, always_xy=True)
        xs = [self.box[0] - pad, self.box[2] + pad, self.box[0] - pad, self.box[2] + pad]
        ys = [self.box[3] + pad, self.box[3] + pad, self.box[1] - pad, self.box[1] - pad]
        lo, la = t.transform(xs, ys); return [min(lo), min(la), max(lo), max(la)]


def grid_for(slug):
    r = city_row(slug); half = cfg()['periphery']['tile_half_m'] if is_tile(slug) else None
    return Grid(float(r.centre_lon), float(r.centre_lat), half)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)
