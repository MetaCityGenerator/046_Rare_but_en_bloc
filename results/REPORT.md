# Removal by event size, proximity and reproduction check

50 cities: 20 x 20 km cores and 163 sampled 10 x 10 km peripheral tiles, expanded to whole urban centres. Central estimates use S1 sensitivity r = 0.65 and reference percentile q = 1; bounds pair r = 0.8 with q = 2 (lo) and r = 0.5 with q = 0.5 (hi). Intervals are 2.5-97.5th percentiles of a city bootstrap that re-estimates the recall corrections in every replicate.

## Annual removed area per 1,000 ha of 2016-17 built area, by event size

Cell basis: each detected cell weighted by Methods eq. 2 and the regional recall, split by the size of the event it belongs to. Event basis: each event weighted by its posterior probability and by the inverse of size-dependent recall.

| scope     | size_class   | basis                          |   inf_ha_per_1000ha_yr | inf_ci      |   oth_ha_per_1000ha_yr | oth_ci      |   ratio_inf_oth | ratio_ci     |   ratio_lo_bound |   ratio_hi_bound |
|:----------|:-------------|:-------------------------------|-----------------------:|:------------|-----------------------:|:------------|----------------:|:-------------|-----------------:|-----------------:|
| core      | lt1ha        | cells (regional recall)        |                  0.619 | 0.426-0.998 |                  2.072 | 1.744-2.461 |           0.299 | 0.22-0.46    |            0.369 |            0.244 |
| core      | lt1ha        | events (size-dependent recall) |                  0.828 | 0.570-1.222 |                  2.882 | 2.431-3.419 |           0.287 | 0.20-0.42    |            0.328 |            0.245 |
| core      | 1to5ha       | cells (regional recall)        |                  0.173 | 0.097-0.306 |                  0.358 | 0.280-0.452 |           0.484 | 0.29-0.82    |            0.590 |            0.442 |
| core      | 1to5ha       | events (size-dependent recall) |                  0.151 | 0.068-0.266 |                  0.209 | 0.152-0.322 |           0.724 | 0.30-1.28    |            0.599 |            0.816 |
| core      | ge5ha        | cells (regional recall)        |                  0.165 | 0.031-0.343 |                  0.071 | 0.030-0.119 |           2.321 | 0.51-5.86    |            2.356 |            2.494 |
| core      | ge5ha        | events (size-dependent recall) |                  0.170 | 0.020-0.384 |                  0.035 | 0.013-0.064 |           4.846 | 0.62-14.74   |            4.846 |            4.769 |
| core      | ge1ha        | cells (regional recall)        |                  0.338 | 0.147-0.609 |                  0.429 | 0.322-0.552 |           0.788 | 0.37-1.38    |            0.891 |            0.769 |
| core      | ge1ha        | events (size-dependent recall) |                  0.322 | 0.094-0.628 |                  0.244 | 0.179-0.355 |           1.317 | 0.37-2.52    |            1.170 |            1.473 |
| core      | allsizes     | events (size-dependent recall) |                  1.149 | 0.773-1.669 |                  3.126 | 2.648-3.718 |           0.368 | 0.25-0.52    |            0.400 |            0.322 |
| periphery | lt1ha        | cells (regional recall)        |                  0.480 | 0.190-0.818 |                  2.197 | 1.695-2.925 |           0.219 | 0.08-0.37    |            0.189 |            0.155 |
| periphery | lt1ha        | events (size-dependent recall) |                  0.664 | 0.266-1.132 |                  2.544 | 2.069-3.214 |           0.261 | 0.11-0.44    |            0.308 |            0.229 |
| periphery | 1to5ha       | cells (regional recall)        |                  0.046 | 0.011-0.094 |                  0.326 | 0.219-0.489 |           0.140 | 0.03-0.28    |            0.137 |            0.089 |
| periphery | 1to5ha       | events (size-dependent recall) |                  0.030 | 0.001-0.066 |                  0.174 | 0.116-0.313 |           0.171 | 0.01-0.37    |            0.140 |            0.203 |
| periphery | ge5ha        | cells (regional recall)        |                  0.054 | 0.000-0.146 |                  0.017 | 0.000-0.047 |           3.136 | 0.00-4629.68 |            3.517 |            1.797 |
| periphery | ge5ha        | events (size-dependent recall) |                  0.038 | 0.000-0.096 |                  0.004 | 0.000-0.013 |           9.750 | 0.00-42.48   |            9.750 |            9.749 |
| periphery | ge1ha        | cells (regional recall)        |                  0.100 | 0.011-0.216 |                  0.343 | 0.226-0.529 |           0.291 | 0.03-0.67    |            0.278 |            0.189 |
| periphery | ge1ha        | events (size-dependent recall) |                  0.068 | 0.001-0.143 |                  0.178 | 0.120-0.317 |           0.381 | 0.01-0.84    |            0.334 |            0.440 |
| periphery | allsizes     | events (size-dependent recall) |                  0.732 | 0.292-1.259 |                  2.722 | 2.228-3.463 |           0.269 | 0.11-0.46    |            0.310 |            0.240 |
| whole     | lt1ha        | cells (regional recall)        |                  0.559 | 0.389-0.813 |                  2.154 | 1.763-2.665 |           0.259 | 0.18-0.38    |            0.282 |            0.191 |
| whole     | lt1ha        | events (size-dependent recall) |                  0.757 | 0.485-1.113 |                  2.660 | 2.267-3.186 |           0.284 | 0.19-0.41    |            0.326 |            0.247 |
| whole     | 1to5ha       | cells (regional recall)        |                  0.118 | 0.071-0.201 |                  0.337 | 0.250-0.451 |           0.350 | 0.21-0.60    |            0.398 |            0.288 |
| whole     | 1to5ha       | events (size-dependent recall) |                  0.098 | 0.048-0.170 |                  0.186 | 0.135-0.307 |           0.529 | 0.23-0.91    |            0.436 |            0.611 |
| whole     | ge5ha        | cells (regional recall)        |                  0.117 | 0.030-0.226 |                  0.036 | 0.017-0.063 |           3.266 | 0.90-7.67    |            3.437 |            2.980 |
| whole     | ge5ha        | events (size-dependent recall) |                  0.113 | 0.020-0.239 |                  0.015 | 0.006-0.028 |           7.702 | 1.42-19.44   |            7.703 |            7.614 |
| whole     | ge1ha        | cells (regional recall)        |                  0.235 | 0.122-0.395 |                  0.373 | 0.275-0.507 |           0.629 | 0.32-1.10    |            0.675 |            0.546 |
| whole     | ge1ha        | events (size-dependent recall) |                  0.211 | 0.076-0.384 |                  0.201 | 0.146-0.322 |           1.052 | 0.35-1.94    |            0.926 |            1.213 |
| whole     | allsizes     | events (size-dependent recall) |                  0.968 | 0.673-1.353 |                  2.861 | 2.459-3.440 |           0.338 | 0.24-0.47    |            0.372 |            0.301 |


### Whole urban centres by region (cell basis)

| region             | size_class   |   inf_ha_per_1000ha_yr |   oth_ha_per_1000ha_yr |   ratio_inf_oth | ratio_ci   |
|:-------------------|:-------------|-----------------------:|-----------------------:|----------------:|:-----------|
| Latin America      | lt1ha        |                  0.112 |                  1.179 |           0.095 | 0.06-0.14  |
| Latin America      | 1to5ha       |                  0.000 |                  0.265 |           0.000 | 0.00-0.00  |
| Latin America      | ge5ha        |                  0.001 |                  0.028 |           0.037 | 0.00-0.14  |
| Latin America      | ge1ha        |                  0.001 |                  0.293 |           0.003 | 0.00-0.01  |
| North Africa       | lt1ha        |                  0.400 |                  3.478 |           0.115 | 0.07-0.16  |
| North Africa       | 1to5ha       |                  0.235 |                  0.933 |           0.252 | 0.01-0.54  |
| North Africa       | ge5ha        |                  0.449 |                  0.227 |           1.976 | 0.11-4.41  |
| North Africa       | ge1ha        |                  0.684 |                  1.160 |           0.589 | 0.10-1.47  |
| South Asia         | lt1ha        |                  0.493 |                  2.165 |           0.228 | 0.12-0.33  |
| South Asia         | 1to5ha       |                  0.028 |                  0.209 |           0.132 | 0.01-0.48  |
| South Asia         | ge5ha        |                  0.000 |                  0.000 |         nan     | -          |
| South Asia         | ge1ha        |                  0.028 |                  0.209 |           0.132 | 0.01-0.48  |
| Southeast Asia     | lt1ha        |                  0.289 |                  2.579 |           0.112 | 0.05-0.17  |
| Southeast Asia     | 1to5ha       |                  0.064 |                  0.363 |           0.177 | 0.05-0.39  |
| Southeast Asia     | ge5ha        |                  0.000 |                  0.036 |           0.000 | 0.00-0.00  |
| Southeast Asia     | ge1ha        |                  0.064 |                  0.399 |           0.161 | 0.05-0.35  |
| Sub-Saharan Africa | lt1ha        |                  0.994 |                  2.775 |           0.358 | 0.18-0.59  |
| Sub-Saharan Africa | 1to5ha       |                  0.189 |                  0.365 |           0.516 | 0.18-1.36  |
| Sub-Saharan Africa | ge5ha        |                  0.142 |                  0.015 |           9.679 | 0.00-39.19 |
| Sub-Saharan Africa | ge1ha        |                  0.331 |                  0.380 |           0.870 | 0.21-2.01  |


## Share of corrected removed area within a distance of lines, against the share of built area

| scope     | feature   | type   |   built_share |   removed_lt1ha |   removed_ge1ha | removed_ge1ha_ci   |   enrich_lt1ha |   enrich_ge1ha | enrich_ge1ha_ci   |
|:----------|:----------|:-------|--------------:|----------------:|----------------:|:-------------------|---------------:|---------------:|:------------------|
| core      | major     | inf    |          0.04 |            0.15 |            0.23 | 0.09-0.40          |           3.33 |           5.26 | 2.02-9.50         |
| core      | major     | oth    |          0.09 |            0.17 |            0.13 | 0.10-0.17          |           1.98 |           1.51 | 1.15-1.93         |
| core      | rail      | inf    |          0.02 |            0.10 |            0.08 | 0.04-0.14          |           5.50 |           4.19 | 1.97-7.27         |
| core      | rail      | oth    |          0.04 |            0.10 |            0.07 | 0.05-0.10          |           2.15 |           1.63 | 1.15-2.22         |
| core      | transport | inf    |          0.11 |            0.31 |            0.30 | 0.16-0.47          |           2.67 |           2.58 | 1.34-4.20         |
| core      | transport | oth    |          0.19 |            0.31 |            0.22 | 0.18-0.27          |           1.61 |           1.15 | 0.95-1.40         |
| core      | water     | inf    |          0.05 |            0.11 |            0.09 | 0.06-0.16          |           2.21 |           1.98 | 1.21-3.38         |
| core      | water     | oth    |          0.06 |            0.11 |            0.08 | 0.04-0.12          |           1.83 |           1.24 | 0.74-1.74         |
| core      | majorpre  | inf    |          0.04 |            0.14 |            0.16 | 0.07-0.29          |           3.57 |           4.18 | 1.64-7.74         |
| core      | majorpre  | oth    |          0.08 |            0.17 |            0.11 | 0.08-0.14          |           2.04 |           1.31 | 1.02-1.67         |
| core      | railpre   | inf    |          0.02 |            0.10 |            0.06 | 0.03-0.11          |           6.32 |           3.90 | 1.70-6.61         |
| core      | railpre   | oth    |          0.04 |            0.09 |            0.06 | 0.04-0.08          |           2.25 |           1.56 | 1.10-2.11         |
| periphery | major     | inf    |          0.02 |            0.10 |            0.00 | 0.00-0.00          |           5.95 |           0.00 | 0.00-0.00         |
| periphery | major     | oth    |          0.05 |            0.15 |            0.10 | 0.04-0.18          |           2.85 |           1.98 | 0.83-3.55         |
| periphery | rail      | inf    |          0.01 |            0.06 |            0.17 | 0.00-1.00          |           9.26 |          25.19 | 0.00-131.11       |
| periphery | rail      | oth    |          0.02 |            0.03 |            0.02 | 0.00-0.06          |           2.09 |           1.45 | 0.08-3.43         |
| periphery | transport | inf    |          0.06 |            0.23 |            0.17 | 0.00-1.00          |           3.63 |           2.73 | 0.00-15.72        |
| periphery | transport | oth    |          0.13 |            0.23 |            0.14 | 0.08-0.22          |           1.83 |           1.13 | 0.60-1.82         |
| periphery | water     | inf    |          0.03 |            0.05 |            0.00 | 0.00-0.00          |           1.41 |           0.00 | 0.00-0.00         |
| periphery | water     | oth    |          0.06 |            0.11 |            0.03 | 0.01-0.05          |           1.81 |           0.53 | 0.26-0.95         |
| periphery | majorpre  | inf    |          0.02 |            0.10 |            0.00 | 0.00-0.00          |           6.52 |           0.00 | 0.00-0.00         |
| periphery | majorpre  | oth    |          0.05 |            0.15 |            0.09 | 0.04-0.14          |           2.94 |           1.71 | 0.82-2.78         |
| periphery | railpre   | inf    |          0.01 |            0.06 |            0.16 | 0.00-1.00          |           9.79 |          24.10 | 0.00-140.48       |
| periphery | railpre   | oth    |          0.01 |            0.03 |            0.02 | 0.00-0.05          |           2.18 |           1.42 | 0.09-3.40         |
| whole     | major     | inf    |          0.03 |            0.13 |            0.20 | 0.06-0.35          |           4.01 |           6.15 | 1.91-11.00        |
| whole     | major     | oth    |          0.06 |            0.16 |            0.12 | 0.08-0.17          |           2.45 |           1.79 | 1.14-2.71         |
| whole     | rail      | inf    |          0.01 |            0.09 |            0.09 | 0.06-0.16          |           6.47 |           6.74 | 3.91-11.50        |
| whole     | rail      | oth    |          0.03 |            0.06 |            0.04 | 0.02-0.07          |           2.19 |           1.70 | 0.98-2.67         |
| whole     | transport | inf    |          0.09 |            0.28 |            0.28 | 0.16-0.43          |           3.00 |           3.01 | 1.70-4.72         |
| whole     | transport | oth    |          0.15 |            0.26 |            0.18 | 0.13-0.22          |           1.75 |           1.18 | 0.86-1.59         |
| whole     | water     | inf    |          0.04 |            0.08 |            0.08 | 0.05-0.11          |           2.00 |           1.94 | 1.11-2.97         |
| whole     | water     | oth    |          0.06 |            0.11 |            0.05 | 0.03-0.07          |           1.82 |           0.84 | 0.60-1.12         |
| whole     | majorpre  | inf    |          0.03 |            0.13 |            0.14 | 0.05-0.25          |           4.34 |           4.86 | 1.61-8.81         |
| whole     | majorpre  | oth    |          0.06 |            0.15 |            0.10 | 0.07-0.13          |           2.53 |           1.55 | 1.07-2.20         |
| whole     | railpre   | inf    |          0.01 |            0.09 |            0.07 | 0.05-0.13          |           7.32 |           6.38 | 3.75-11.28        |
| whole     | railpre   | oth    |          0.02 |            0.05 |            0.04 | 0.02-0.06          |           2.29 |           1.63 | 0.94-2.55         |


## Event-size exponent (whole urban centres)

| recall_corrected   |   xmin |   alpha_oth |   alpha_oth_lo |   alpha_oth_hi |   alpha_inf |   alpha_inf_lo |   alpha_inf_hi |   diff |   diff_lo |   diff_hi |
|:-------------------|-------:|------------:|---------------:|---------------:|------------:|---------------:|---------------:|-------:|----------:|----------:|
| True               |      2 |        2.48 |           2.44 |           2.53 |        2.40 |           2.26 |           2.55 |  -0.08 |     -0.22 |      0.06 |
| True               |      4 |        2.56 |           2.46 |           2.66 |        2.27 |           2.08 |           2.52 |  -0.29 |     -0.50 |     -0.04 |
| True               |      8 |        3.15 |           3.02 |           3.26 |        2.20 |           1.96 |           2.49 |  -0.95 |     -1.18 |     -0.67 |
| False              |      2 |        2.27 |           2.22 |           2.32 |        2.19 |           2.08 |           2.34 |  -0.08 |     -0.19 |      0.06 |
| False              |      4 |        2.42 |           2.33 |           2.51 |        2.16 |           1.98 |           2.37 |  -0.26 |     -0.45 |     -0.04 |
| False              |      8 |        2.68 |           2.59 |           2.77 |        2.13 |           1.92 |           2.45 |  -0.55 |     -0.77 |     -0.21 |


## Reproduction check against the manuscript

| metric                            | description                                         |   manuscript |   reproduced | ci                  |
|:----------------------------------|:----------------------------------------------------|-------------:|-------------:|:--------------------|
| whole|rate_pct_yr_typed_mid       | removal rate, whole urban centres (%/yr)            |        0.190 |        0.223 | 0.18-0.27           |
| rate_pct_yr_typed_mid             | removal rate, cores (%/yr)                          |        0.210 |        0.211 | 0.18-0.25           |
| whole|people_yr_typed_mid         | residents of removed buildings per year             |   314000.000 |   348934.214 | 245668.47-497201.07 |
| whole|per1000_yr_typed_mid        | per 1,000 residents per year                        |        1.320 |        1.463 | 1.21-1.77           |
| periphery_over_core_rate          | periphery / core removal rate per built area        |        0.900 |        1.093 | 0.84-1.41           |
| whole|RR_area_mid                 | rate ratio informal / other, per built area, whole  |        0.330 |        0.314 | 0.23-0.46           |
| whole|RR_people_mid               | rate ratio per resident, whole                      |        0.470 |        0.470 | 0.34-0.68           |
| RR_area_mid                       | rate ratio per built area, cores                    |        0.370 |        0.383 | 0.27-0.57           |
| periphery|RR_area_mid             | rate ratio per built area, periphery                |        0.240 |        0.228 | 0.08-0.40           |
| whole|share_people_inf_mid        | share of affected residents in informal settlements |        0.150 |        0.147 | 0.10-0.23           |
| whole|per1000_yr_inf_mid          | informal residents affected per 1,000 per year      |        0.700 |        0.802 | 0.55-1.17           |
| whole|per1000_yr_oth_mid          | other residents affected per 1,000 per year         |        1.500 |        1.706 | 1.40-2.11           |
| whole|area_share_inf_ge1ha_mid    | share of removed area in events >= 1 ha, informal   |        0.310 |        0.218 | 0.09-0.39           |
| whole|area_share_oth_ge1ha_mid    | same, other                                         |        0.080 |        0.070 | 0.05-0.11           |
| whole|area_share_inf_ge5ha_mid    | share in events >= 5 ha, informal                   |        0.170 |        0.117 | 0.02-0.23           |
| whole|area_share_oth_ge5ha_mid    | same, other                                         |        0.020 |        0.005 | 0.00-0.01           |
| whole|corridor_area_share_inf_mid | share of removed area in corridors, informal        |        0.110 |        0.062 | 0.02-0.11           |
| whole|corridor_area_share_oth_mid | same, other                                         |        0.030 |        0.018 | 0.01-0.03           |
| alpha_inf_xmin8                   | tail exponent, informal (s_min 8, recall-corrected) |        2.100 |        2.201 |                     |
| alpha_oth_xmin8                   | tail exponent, other                                |        3.100 |        3.148 |                     |
| recall_cores_mid                  | recall of the building maps, cores                  |        0.430 |        0.420 |                     |
| recall_periphery_mid              | recall, periphery                                   |        0.330 |        0.334 |                     |
| median_loco_auc                   | classifier, median leave-one-city-out AUC           |        0.820 |        0.828 |                     |


Per-city comparison with Supplementary Table 1: `city_check_vs_supplementary_table.csv`.
