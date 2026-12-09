"""Paths and loaders shared by the figure scripts. Run figure scripts from anywhere; they read results/ and data/."""
import json, os, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(Path(__file__).resolve().parent))
from rbeb.common import cfg, cities, city_dir, data_dir, grid_for, results_dir  # noqa: E402
from style import *  # noqa: E402,F401,F403

RES = results_dir(); OUT = Path(os.environ.get('RBEB_FIGURES', ROOT / 'figures' / 'out')); OUT.mkdir(parents=True, exist_ok=True)
DER = data_dir() / 'derived'
CITY = cities(); REGION_OF = CITY.set_index('slug').region.to_dict()
pct = plt.FuncFormatter(lambda v, _: f'{v:.0%}')


def nice(c):
    n = CITY.set_index('slug').city.to_dict().get(c, c.replace('_', ' ').title())
    return n.replace('Ho Chi Minh City', 'HCMC').replace('Delhi [New Delhi]', 'Delhi').replace('Quezon City [Manila]', 'Manila')


def point():
    return json.load(open(RES / 'pooled_point.json'))


def ci():
    return pd.read_csv(RES / 'pooled_all_metrics.csv').set_index('metric')


def region_est(scope='whole', bound='mid'):
    d = pd.read_csv(RES / 'region_estimates.csv'); return d[(d.scope == scope) & (d.bound == bound)].set_index(['region', 'metric'])


def city_est():
    return pd.read_csv(RES / 'city_estimates.csv')


def label(c):
    return np.load(city_dir(c) / 'label.npz')['label']


def events(c):
    return np.load(city_dir(c) / 'events.npz')


def obt(c):
    return np.load(city_dir(c) / 'obt.npz')


def rjson(name):
    return json.load(open(RES / name))


def save(fig, name):
    fig.savefig(OUT / f'{name}.png', bbox_inches='tight'); fig.savefig(OUT / f'{name}.pdf', bbox_inches='tight'); plt.close(fig); print('saved', name)


def land():
    """Natural Earth 1:110m land (public domain), downloaded once into data/raw/."""
    import geopandas as gpd
    from rbeb.common import download, raw_dir
    f = download('https://raw.githubusercontent.com/nvkelso/natural-earth-vector/master/geojson/ne_110m_land.geojson',
                 raw_dir('naturalearth') / 'ne_110m_land.geojson')
    return gpd.read_file(f)
