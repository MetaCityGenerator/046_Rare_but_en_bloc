# Rare but en bloc

Code for *Rare but en bloc: building removal in informal settlements of Global South cities*.

The pipeline measures building removal in 50 Global South cities between 2018 and 2022. Each city has a 20 × 20 km
core and a sample of 10 × 10 km tiles from the rest of its urban centre. Removal is detected in annual building maps.
Sentinel-1 radar and Sentinel-2 optical imagery correct the false alarms and the misses. Each 25-m cell is labelled
as informal settlement or other neighbourhood from its building form before removal.

The pipeline then computes everything reported in the paper:
- removal rates and rate ratios;
- the size, shape and location of removal events;
- what happened to the land afterwards;
- the checks against documented clearances and official favela boundaries.

All figures are drawn from these outputs. Every confidence interval comes from a bootstrap that resamples whole cities.

## Install

```bash
conda env create -f environment.yml
conda activate rbeb
```

## Run everything

```bash
python run.py tiles                        # draw the peripheral tile sample (writes tiles.csv, tiles_meta.csv; already included)
python run.py download --cities everything # 50 cores + 163 tiles
python run.py detect   --cities everything
python run.py labels   --cities everything
python run.py analyse  --cities everything # rates, ratios, event sizes, proximity, reproduction check
python run.py extras                       # aftermath, location model, documented clearances, IBGE, cycle tests, latent classes
python run.py figures                      # Fig. 1-5, Extended Data Fig. 1-10, Supplementary Fig. 1-6
```

`python run.py all --cities everything` runs the same stages in order. Each stage skips files that already exist, so
an interrupted run can be restarted with the same command. `--cities` also takes a comma-separated list, such as
`--cities nairobi,cairo`.

On Windows, run the commands from the Anaconda Prompt:

```
cd /d D:\006_Code\001_python\046_Rare_but_en_bloc
conda env create -f environment.yml
conda activate rbeb
python run.py all --cities everything --workers 3
```

## Time, disk space and network

| Item | Need |
|---|---|
| Download time | 5–15 minutes per core, a few minutes per tile |
| Disk space | about 0.15 GB per core and 0.04 GB per tile; raw inputs add about 6 GB |
| Memory | 1–1.6 GB per download worker; with 8 GB of RAM, use `--workers 3` or fewer |
| Full run | about 5 hours with 3 workers |

`download` reads data from these hosts:
- `storage.googleapis.com` (Open Buildings 2.5D Temporal);
- `planetarycomputer.microsoft.com` (Sentinel-1 RTC, Sentinel-2 L2A, Copernicus DEM);
- `jeodpp.jrc.ec.europa.eu` (GHS-POP);
- `zenodo.org` (CSMD);
- `s3.us-west-2.amazonaws.com` (Overture Maps);
- `geoftp.ibge.gov.br` (aglomerados subnormais).

If the CSMD download fails, get `predictions.zip` from
[Zenodo record 20486977](https://zenodo.org/records/20486977) yourself. Put it in `data/raw/csmd/`.

## Settings

All parameters are in `config.yaml`: grid, thresholds, correction bounds, size classes, distances, tile sampling and
bootstrap size. Environment variables change the locations:
- `RBEB_DATA` sets the data folder;
- `RBEB_RESULTS` sets the results folder;
- `RBEB_FIGURES` sets the figures folder;
- `RBEB_CA_BUNDLE` sets a custom CA bundle.

The figures use the Inter font (SIL Open Font License) if it is installed, and fall back to Arial or DejaVu Sans
otherwise.

## Layout

```
run.py                command-line driver
config.yaml           parameters
cities.csv            the 50 cities (Supplementary Table 1, selected = True)
tiles.csv             the 163 sampled peripheral tiles; tiles_meta.csv: eligible and sampled tiles per city
reference/            Supplementary Table 1 as published
rbeb/common.py        configuration, network helpers, city and tile grids
rbeb/download.py      data access (Open Buildings, Sentinel-1, Sentinel-2, GHS-POP, CSMD, Overture, DEM)
rbeb/periphery.py     peripheral tile sample
rbeb/detect.py        removal detection, Sentinel-1 confirmation, radar and optical reference tests
rbeb/labels.py        informal-settlement labels (leave-one-city-out for cores, all-core model for tiles)
rbeb/analysis.py      corrections, events, pooled estimators over cores and expanded tiles, city bootstrap
rbeb/report.py        rates, ratios, large events, proximity, power law, label sensitivity, reproduction check
rbeb/location.py      case-control location model and response curves (Fig. 4)
rbeb/aftermath.py     state of removed land in 2023, rebuilding, heights of new and removed buildings (Fig. 5)
rbeb/checks.py        documented clearances and IBGE favela boundaries
rbeb/cycles.py        tests for a cycle of clearing and rebuilding (Supplementary Note 5)
rbeb/lca.py           latent class cross-check of recall (Hui-Walter)
figures/              one script per figure; make_all.py draws them all into figures/out/
results/              summary tables (committed)
```

The raw data and per-city arrays in `data/` are not version-controlled. They can be regenerated with `run.py`.

## Main result files (`results/`)

| File | Content |
|---|---|
| `REPORT.md`, `reproduction_check.csv` | Main tables and a comparison with every number in the manuscript |
| `pooled_all_metrics.csv`, `pooled_point.json` | Every pooled metric (cores, periphery, whole urban centres) with 95% intervals |
| `region_estimates.csv`, `city_estimates.csv` | The same by region and by city |
| `large_events_summary.csv`, `large_events_by_city.csv` | Removed area per 1,000 ha of built area per year by event size (< 1, 1–5, ≥ 5 ha), informal vs other |
| `proximity_summary.csv` | Removed area within 50/100/250 m of main roads, secondary roads, railways and water, against built area |
| `recall_by_group.csv`, `recall_by_zone.csv`, `recall_by_size.csv`, `lca.json` | Recall corrections |
| `powerlaw.csv`, `powerlaw_by_city.csv` | Event-size exponents |
| `label_sensitivity.csv`, `city_rr_csmd.csv`, `labels_loco_auc.csv` | Labels from before removal vs the map made after removal |
| `location_model.json`, `location_response.json` | Location model (Fig. 4, Extended Data Fig. 9) |
| `aftermath_*.json/csv` | Aftermath (Fig. 5, Extended Data Fig. 10) |
| `documented_clearances.csv`, `ibge_check*.{json,csv}` | Label checks |
| `cycles_*.json` | Supplementary Note 5 |
