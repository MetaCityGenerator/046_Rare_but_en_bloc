# Rare but en bloc

**Building removal in informal settlements of Global South cities**

Xuhui Lin, Shuwen Sailer-Zhou, Luge Wen, Stephen Law, Xiaoan Ma, Yulin Chen, Tao Yang

This repository holds the code, results and figures of the paper *Rare but en bloc: building removal in informal
settlements of Global South cities* (manuscript submitted, 2026). One command runs the whole analysis, from
downloading open satellite data to drawing every figure in the paper.

![Building removal in 50 Global South cities](figures/out/Fig1.png)

## What the study does

Transforming informal settlements is part of SDG target 11.1, yet their removal is known mostly from documented
evictions and city case studies. These cannot show whether informal settlements lose buildings more or less often
than the rest of the city. We measure building removal, whatever its cause, in every neighbourhood of 50 Global
South cities, ten in each of five regions, from 2018 to 2022:

- **Detection.** Removal is found in annual building maps (Open Buildings 2.5D Temporal) on a 25-m grid.
- **Correction.** Sentinel-1 radar and Sentinel-2 optical imagery correct the false alarms and the missed removals,
  without ground truth.
- **Labels.** Each neighbourhood is labelled as informal settlement or other from its building form *before*
  removal, because maps drawn afterwards erase the settlements that were cleared.
- **Uncertainty.** Every interval comes from a bootstrap that resamples whole cities.

## Main findings

- Informal settlements lost built area at about **one-third the rate** of other neighbourhoods
  (rate ratio 0.31, 95% CI 0.23–0.46), in 45 of the 46 cities that could be compared.
- When they lost buildings, the loss came **en bloc**: 22% of their removed area lay in events of one hectare or
  more, against 7% elsewhere.
- Large removals in informal settlements followed **main roads**, and nearly all cleared land was still empty in 2023.

## Repository contents

```
run.py                command-line driver for every stage
config.yaml           all parameters (grid, thresholds, corrections, size classes, sampling, bootstrap)
cities.csv            the 50 cities; tiles.csv / tiles_meta.csv: the 163 sampled peripheral tiles
rbeb/                 the analysis package (one module per stage, listed below)
figures/              one script per figure; figures/out/ holds the figures of the paper
results/              every number reported in the paper, as tables
reference/            Supplementary Table 1 of the first submission, used by the reproduction check
```

| Module | Stage |
|---|---|
| `rbeb/download.py` | Data access: Open Buildings, Sentinel-1, Sentinel-2, GHS-POP, CSMD, Overture Maps, Copernicus DEM |
| `rbeb/periphery.py` | Sample of 10 × 10 km tiles from the rest of each urban centre |
| `rbeb/detect.py` | Removal detection, Sentinel-1 confirmation, radar and optical reference tests |
| `rbeb/labels.py` | Informal-settlement labels from building form before removal |
| `rbeb/analysis.py`, `rbeb/report.py` | Corrections, removal events, rates and ratios, event sizes, proximity, reproduction check |
| `rbeb/location.py` | Where removal happens (Fig. 4) |
| `rbeb/aftermath.py` | What happened to the land afterwards (Fig. 5) |
| `rbeb/checks.py` | Documented clearances and official favela boundaries |
| `rbeb/cycles.py`, `rbeb/lca.py` | Cycle tests (Supplementary Note 5) and latent-class check of recall |
| `rbeb/release.py` | Maps and event table for the GitHub release |

## Data release

The [release v1.0](https://github.com/MetaCityGenerator/046_Rare_but_en_bloc/releases/tag/v1.0) of this repository holds the detailed outputs:

| File | Content |
|---|---|
| `rbeb_maps_v1.0.zip` | One GeoTIFF per city core and peripheral tile (25-m cells): removal year, Sentinel-1 confirmation, informal-settlement label and probability, removal event |
| `rbeb_events_v1.0.csv.gz` | 66,868 removal events with size, year, label, correction weights, nearness to transport and water, and centroid coordinates |
| `DATA_README.md` | What each band and column means |

## Reproduce the analysis

```bash
conda env create -f environment.yml
conda activate rbeb
python run.py all --cities everything --workers 3   # download, detect, labels, analyse, extras, figures
python run.py release                               # optional: the files of the data release
```

The stages can also be run one at a time (`download`, `detect`, `labels`, `analyse`, `extras`, `figures`).
Each stage skips files that already exist, so an interrupted run restarts with the same command. `--cities` takes
`all` (the 50 cores), `everything` (cores and peripheral tiles) or a comma-separated list such as `nairobi,cairo`.
After a run, `results/reproduction_check.csv` compares the outputs with the numbers in the paper.

| Need | Amount |
|---|---|
| Time | about 5 hours for the full run with 3 workers |
| Disk | about 0.15 GB per core and 0.04 GB per tile, plus about 6 GB of raw inputs |
| Memory | 1–1.6 GB per download worker; with 8 GB of RAM use `--workers 3` or fewer |

All input data are open. The download stage reads from `storage.googleapis.com` (Open Buildings),
`planetarycomputer.microsoft.com` (Sentinel-1 RTC, Sentinel-2 L2A, Copernicus DEM), `jeodpp.jrc.ec.europa.eu`
(GHS-POP), `zenodo.org` (CSMD), `s3.us-west-2.amazonaws.com` (Overture Maps) and `geoftp.ibge.gov.br`
(aglomerados subnormais). If the CSMD download fails, put `predictions.zip` from
[Zenodo record 20486977](https://zenodo.org/records/20486977) into `data/raw/csmd/`.

Environment variables change where files go: `RBEB_DATA` (data), `RBEB_RESULTS` (results), `RBEB_FIGURES`
(figures) and `RBEB_CA_BUNDLE` (a custom CA bundle). Raw data and per-city arrays in `data/` are not
version-controlled.

## Main result files

| File | Content |
|---|---|
| `REPORT.md`, `reproduction_check.csv` | Main tables, and a comparison with every number in the paper |
| `pooled_all_metrics.csv` | Every pooled metric (cores, periphery, whole urban centres) with 95% intervals |
| `region_estimates.csv`, `city_estimates.csv`, `Supplementary_Table_1.csv` | The same by region and by city |
| `large_events_summary.csv`, `proximity_summary.csv`, `powerlaw.csv` | Event sizes and their location |
| `location_model.json`, `aftermath_summary.json` | Location model and aftermath |
| `documented_clearances.csv`, `ibge_check.json` | Checks of the labels |

## Citation

If you use this code or data, please cite the paper (full reference to follow) and this repository.

## Licence

Code: MIT Licence (see `LICENSE`). Data in the release: CC BY 4.0. The input datasets keep their own licences.

## Contact

Tao Yang, School of Architecture, Tsinghua University (yangtao128@tsinghua.edu.cn)
