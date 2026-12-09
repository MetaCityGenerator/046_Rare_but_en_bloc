"""Peripheral tile sample (Methods, Sample of cities).

A city's extent is the GHSL urban centre that CSMD assigns to most segments in its core (UC_NM_MN). The extent is cut
into 10 x 10 km tiles on a grid aligned with the core, which occupies the central 2 x 2 tiles. Tiles outside the core
that are at least 30% covered by the urban centre are eligible; up to four per city are drawn at random. Tile totals
are expanded by n_eligible / n_sampled. Writes tiles.csv (one row per sampled tile) and tiles_meta.csv (per city)."""
from collections import Counter

import numpy as np
import pandas as pd

from .common import ROOT, cfg, cities, grid_for, log
from .download import _csmd_country


def make_tiles():
    import geopandas as gpd
    from pyproj import Transformer
    from shapely.geometry import box
    P = cfg()['periphery']; rng = np.random.default_rng(P['seed']); step = 2 * P['tile_half_m']
    rows, meta = [], []
    for _, c in cities().iterrows():
        g = grid_for(c.slug); gp = _csmd_country(c.csmd_country)
        core = gpd.read_file(gp, bbox=tuple(g.bbox4326()), columns=['UC_NM_MN'])
        uc = Counter(core.UC_NM_MN).most_common(1)[0][0]
        seg = gpd.read_file(gp, where=f"UC_NM_MN = '{uc.replace(chr(39), chr(39) * 2)}'", columns=['UC_NM_MN']).to_crs(g.epsg)
        U = seg.geometry.union_all()
        cx, cy = g.x0 + g.half, g.y0 - g.half
        minx, miny, maxx, maxy = U.bounds
        elig = []
        for i in range(int(np.floor((minx - cx) / step)) - 1, int(np.ceil((maxx - cx) / step)) + 1):
            for j in range(int(np.floor((miny - cy) / step)) - 1, int(np.ceil((maxy - cy) / step)) + 1):
                if i in (-1, 0) and j in (-1, 0): continue                       # core
                cov = U.intersection(box(cx + i * step, cy + j * step, cx + (i + 1) * step, cy + (j + 1) * step)).area / step ** 2
                if cov >= P['min_cover']: elig.append((i, j, cov))
        pick = rng.choice(len(elig), min(P['max_per_city'], len(elig)), replace=False) if elig else []
        to4326 = Transformer.from_crs(g.epsg, 4326, always_xy=True)
        for k in sorted(pick):
            i, j, cov = elig[k]; lon, lat = to4326.transform(cx + (i + .5) * step, cy + (j + .5) * step)
            rows.append(dict(unit=f'{c.slug}__t{i}_{j}', city=c.slug, i=i, j=j, centre_lon=round(lon, 5), centre_lat=round(lat, 5), cover=round(cov, 3)))
        meta.append(dict(city=c.slug, urban_centre=uc, uc_area_km2=U.area / 1e6, n_eligible=len(elig), n_sampled=len(pick),
                         expand=len(elig) / len(pick) if len(pick) else 0.0))
        log('tiles', c.slug, uc, 'eligible', len(elig), 'sampled', len(pick))
    T = pd.DataFrame(rows); M = pd.DataFrame(meta)
    T.to_csv(ROOT / cfg()['tiles_file'], index=False); M.to_csv(ROOT / 'tiles_meta.csv', index=False)
    log('tiles sampled', len(T), 'of', int(M.n_eligible.sum()), 'eligible')
    return T, M


def meta():
    return pd.read_csv(ROOT / 'tiles_meta.csv').set_index('city')
