"""Supplementary Table 1 from the results: the 71 candidate urban centres, with the values of the 50 selected cities
recomputed by this pipeline (excluded candidates keep the published selection values). Writes
results/Supplementary_Table_1.csv."""
import json

import numpy as np
import pandas as pd

from .common import ROOT, cities, data_dir, results_dir


def supplementary_table_1(min_informal_km2=2.0):
    ref = pd.read_csv(ROOT / 'reference' / 'Supplementary_Table_1.csv'); slug = cities().set_index('city').slug
    ce = pd.read_csv(results_dir() / 'city_estimates.csv').set_index('city'); out = ref.copy()
    for i, r in out.iterrows():
        if not r.selected: continue
        c = ce.loc[slug[r.city]]; q = json.loads((data_dir() / 'cities' / slug[r.city] / 'quality.json').read_text())
        out.loc[i, ['built2016_km2', 'unstable_share', 's1_coverage', 's1_confirmation']] = [round(q['built2016_km2'], 1), round(q['unstable_share'], 3),
                                                                                            round(q['s1_coverage'], 2), round(q['s1_confirmation'], 3)]
        out.loc[i, 'core_pop2015'] = round(c.pop_core)
        for t in ('lo', 'mid', 'hi'):
            out.loc[i, f'removal_pct_yr_{t}'] = round(c[f'rate_pct_yr_all_{t}'], 3)
            out.loc[i, f'per1000_yr_{t}'] = round(c[f'per1000_yr_all_{t}'], 3)
        out.loc[i, 'residents_affected_yr_mid'] = round(c.people_yr_all_mid)
        out.loc[i, 'rate_ratio_informal_other_area'] = round(c.RR_area_mid, 3) if c.built_inf_km2 > min_informal_km2 else np.nan
    # per1000 lo/hi follow the bounds, which can cross for residents; keep them ordered
    lo, hi = np.minimum(out.per1000_yr_lo, out.per1000_yr_hi), np.maximum(out.per1000_yr_lo, out.per1000_yr_hi)
    out['per1000_yr_lo'], out['per1000_yr_hi'] = lo, hi
    out.to_csv(results_dir() / 'Supplementary_Table_1.csv', index=False)
    return out
