"""Release files: per-unit GeoTIFF maps of removal and labels, and the table of removal events with coordinates.

Writes release/ (not tracked by git; upload its files as assets of a GitHub release):
  rbeb_maps_v<version>_<region>.zip  one GeoTIFF per core or peripheral tile (25-m cells, local UTM zone), 6 bands
  rbeb_events_v<version>.csv.gz  one row per removal event, with its centroid in WGS84
  DATA_README.md                 what each band and column means
"""
import zipfile, gzip, shutil
from pathlib import Path
import numpy as np
import pandas as pd
from .common import cities, tiles, city_dir, grid_for, data_dir, log, parent
from .analysis import label3d, YRS

REGION_SLUG = {'Sub-Saharan Africa': 'sub_saharan_africa', 'North Africa': 'north_africa', 'South Asia': 'south_asia',
               'Southeast Asia': 'southeast_asia', 'Latin America': 'latin_america'}
BANDS = ['class', 'removal_year', 's1_confirmation', 'informal', 'informal_probability', 'event_id']
DESC = {
    'class': 'Building-map trajectory 2016-2023: 0 never built, 1 built throughout, 2 new building, 3 removed and still empty, '
             '4 removed then rebuilt, 5 built only in the middle years, 9 alternating (unstable)',
    'removal_year': 'First empty year of a removal (classes 3 and 4), 0 otherwise',
    's1_confirmation': 'Sentinel-1 check of a removal cell: 0 no removal or no radar data, 1 not confirmed, 2 confirmed',
    'informal': 'Label from building form in 2016-2017: -1 not built or outside CSMD coverage, 0 other neighbourhood, 1 informal settlement',
    'informal_probability': 'Classifier probability of informal settlement x 100 (0-100); -1 where not built in 2016-2017',
    'event_id': 'Removal event (space-time connected removal cells); matches column event in the events table for this unit, 0 otherwise',
}


def unit_arrays(slug):
    cd = city_dir(slug); g = grid_for(slug); n = g.n
    e = np.load(cd / 'events.npz'); cls, yr, passed, evaluable = e['cls'], e['yr'], e['passed'], e['evaluable']
    lb = np.load(cd / 'label.npz'); lab, prob = lb['label'], lb['prob']
    rem = np.where(np.isin(cls, (3, 4)) & np.isin(yr, YRS))[0]
    L, ne = label3d(rem, yr[rem].astype(int), n)
    out = np.zeros((len(BANDS), n * n), np.int16)
    out[0] = cls
    out[1, rem] = yr[rem]
    out[2] = np.where(np.isin(cls, (3, 4)) & evaluable, np.where(passed, 2, 1), 0)
    out[3] = lab
    out[4] = np.where(lab >= 0, np.round(prob * 100), -1)
    out[5, rem] = L
    return g, out.reshape(len(BANDS), n, n), rem, L


def run(version='1.0'):
    import rasterio
    from pyproj import Transformer
    rel = Path(__file__).resolve().parent.parent / 'release'; rel.mkdir(exist_ok=True)
    tifdir = rel / 'maps'; shutil.rmtree(tifdir, ignore_errors=True); tifdir.mkdir()
    ev = pd.read_parquet(Path(data_dir()) / 'derived' / 'events_all.parquet')
    units = list(cities().slug) + list(tiles().unit)
    cent = []
    for s in units:
        if not (city_dir(s) / 'label.npz').exists():
            log('release: skip', s, '(no labels)'); continue
        g, arr, rem, L = unit_arrays(s)
        prof = dict(driver='GTiff', width=g.n, height=g.n, count=len(BANDS), dtype='int16', crs=g.crs,
                    transform=g.transform(), compress='deflate', predictor=2, tiled=True, blockxsize=256, blockysize=256)
        with rasterio.open(tifdir / f'{s}.tif', 'w', **prof) as dst:
            dst.write(arr)
            for i, b in enumerate(BANDS, 1):
                dst.set_band_description(i, b); dst.update_tags(i, meaning=DESC[b])
            dst.update_tags(unit=s, version=version, years='removal years 2018-2022; building maps 2016-2023')
        # event centroids
        if len(rem):
            r, c = np.divmod(rem, g.n)
            x = g.x0 + (c + .5) * g.cell; y = g.y0 - (r + .5) * g.cell
            k = np.bincount(L)
            cx = np.bincount(L, x) / np.maximum(k, 1); cy = np.bincount(L, y) / np.maximum(k, 1)
            lon, lat = Transformer.from_crs(g.epsg, 4326, always_xy=True).transform(cx[1:], cy[1:])
            cent.append(pd.DataFrame({'unit': s, 'event': np.arange(1, len(k)), 'cells_check': k[1:], 'lon': lon, 'lat': lat}))
        log('release:', s)
    C = pd.concat(cent)
    E = ev.merge(C, on=['unit', 'event'], how='left', validate='one_to_one')
    bad = (E.cells_check != E['size']).sum()
    assert bad == 0, f'{bad} events do not match the maps'
    E = E.drop(columns='cells_check')
    E.insert(E.columns.get_loc('size') + 1, 'area_ha', E['size'] * 0.0625)
    E = E.rename(columns={'type': 'informal'})
    E['lon'] = E.lon.round(6); E['lat'] = E.lat.round(6)
    with gzip.open(rel / f'rbeb_events_v{version}.csv.gz', 'wt', newline='') as fh:
        E.to_csv(fh, index=False, float_format='%.6g')
    # one zip per region keeps each file small enough to download and upload easily
    region = cities().set_index('slug').region.to_dict()
    for old in rel.glob('rbeb_maps_v*.zip'): old.unlink()
    for reg in sorted(set(region.values())):
        zp = rel / f'rbeb_maps_v{version}_{REGION_SLUG[reg]}.zip'
        with zipfile.ZipFile(zp, 'w', zipfile.ZIP_STORED) as z:     # GeoTIFFs are already compressed
            for f in sorted(tifdir.glob('*.tif')):
                if region[parent(f.stem)] == reg: z.write(f, f'maps/{f.name}')
    shutil.rmtree(tifdir)
    (rel / 'DATA_README.md').write_text(readme(version, len(E)), encoding='utf-8')
    log('release written to', rel)


def readme(version, n_events):
    bands = '\n'.join(f'| {i} | `{b}` | {DESC[b]} |' for i, b in enumerate(BANDS, 1))
    return f"""# Rare but en bloc: release data v{version}

Files that go with the paper "Rare but en bloc: building removal in informal settlements of Global South cities".
All are made by `python run.py release` from the outputs of the full pipeline.

## rbeb_maps_v{version}_<region>.zip

Five zip files, one per region. They hold one GeoTIFF per analysis unit: the 50 city cores (20 x 20 km, file named after the city, e.g. `lagos.tif`) and the
163 sampled peripheral tiles (10 x 10 km, e.g. `lagos__t-1_2.tif`; positions in `tiles.csv`). Cells are 25 m,
in the local UTM zone of each city. All bands are 16-bit integers.

| Band | Name | Meaning |
|---|---|---|
{bands}

Cells are the raw detections of the building maps. Not every removal cell is a true removal: the paper corrects
for false alarms and misses statistically (Methods), so counts of removal cells are not estimates of removed area.

## rbeb_events_v{version}.csv.gz

{n_events:,} removal events, one row each. Main columns:

| Column | Meaning |
|---|---|
| `unit`, `city`, `zone` | Core or peripheral tile, its city, and `core` or `periphery` |
| `expand` | Weight that scales a peripheral tile up to all eligible tiles of its city (1 for cores) |
| `region` | One of five regions |
| `event` | Event number within the unit; matches band `event_id` of the unit's GeoTIFF |
| `informal` | 1 informal settlement, 0 other neighbourhood, -1 unknown (majority label of the event's cells) |
| `size`, `area_ha` | Number of 25-m cells and area in hectares |
| `n_eval`, `k_pass` | Cells with Sentinel-1 data, and cells confirmed by Sentinel-1 |
| `year` | Removal year |
| `elong`, `corridor` | Elongation of the footprint, and whether the event is a corridor (elongation >= 4) |
| `w_lo`, `w_mid`, `w_hi` | Probability that the event is a true removal, for the three radar sensitivities |
| `near_*_50`, `near_*_100` | Share of the event's cells within 50 or 100 m of transport lines or water |
| `wr` | Event weight corrected for misses: `w_mid` x `expand` / size-dependent recall. Summing `wr` x `area_ha` estimates removed area |
| `lon`, `lat` | Centroid of the event (WGS84) |

## Licence and citation

Data: CC BY 4.0. Please cite the paper (citation to follow) and this repository.
"""
