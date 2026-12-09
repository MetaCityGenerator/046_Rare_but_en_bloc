"""Figure 1. Measuring building removal: one clearance seen by three sensors, and removal across 50 cities."""
import numpy as np, pandas as pd, geopandas as gpd
from pyproj import Transformer
from common import *
setup()
FW, FH = 7.2, 8.8
fig = plt.figure(figsize=(FW, FH))
# one grid for the whole figure (figure fractions): left block L..XL, right column XR..R; rows share tops and bottoms
L, XL, XR, R = .085, .615, .715, .955
T1, T2, B2 = .955, .715, .478
LX, LXR = .012, .640
A = lambda x, y, w, h: fig.add_axes([x, y, w, h])
def letter(s_, x, y, va='bottom'): fig.text(x, y, s_, fontsize=10.5, fontweight='bold', ha='left', va=va, color=PAL['ink'])

# ================= row 1: Mukuru kwa Njenga =================
GI = .014; WI = (XL - L - 2 * GI) / 3
z = obt('nairobi'); e = events('nairobi'); cls, yr = e['cls'], e['yr']; n = 800
tr = Transformer.from_crs(4326, int(z['epsg']), always_xy=True)
(xa, ya), (xb, yb) = tr.transform(36.868, -1.327), tr.transform(36.899, -1.300)
r0, r1 = int((z['y0'] - yb) / 6.25), int((z['y0'] - ya) / 6.25); c0, c1 = int((xa - z['x0']) / 6.25), int((xb - z['x0']) / 6.25)
hm = SEQ.copy(); hm.set_bad('#FFFFFF'); HI = WI * FW * (r1 - r0) / (c1 - c0) / FH; BB = T1 - HI - .048
for k, (t, nm) in enumerate(((4, '2020'), (7, '2023'))):
    H = z['H'][t, r0:r1, c0:c1].astype(float); H[z['P'][t, r0:r1, c0:c1] < 100] = np.nan
    ax = A(L + k * (WI + GI), T1 - HI, WI, HI); im = ax.imshow(H, cmap=hm, vmin=2, vmax=12, interpolation='nearest', aspect='auto'); frame(ax)
    ttl(ax, f'Buildings, {nm}', loc='center')
    if k == 0:
        hbar(fig, ax, im, 'building height (m)', [2, 7, 12], w=.6, x=1 + GI / WI / 2 - .3)
        km = 1000 / 6.25; ax.plot([20, 20 + km], [H.shape[0] - 18] * 2, color=PAL['ink'], lw=1.3); ax.text(20 + km / 2, H.shape[0] - 28, '1 km', ha='center', fontsize=5.6, bbox=dict(fc='white', ec='none', pad=.6, alpha=.8))
    else:
        from matplotlib.patches import Ellipse
        ax.add_patch(Ellipse((H.shape[1] * .50, H.shape[0] * .52), 150, 290, angle=-28, fill=False, ec=PAL['green'], lw=1, ls=(0, (3, 2))))
        ax.text(.97, .04, 'cleared\nOct–Dec 2021', transform=ax.transAxes, ha='right', fontsize=5.6, color=PAL['green'], fontweight='bold', bbox=dict(fc='white', ec='none', pad=.8, alpha=.85))
VVa = np.load(city_dir('nairobi') / 's1.npz')['VV']; q0, q1, p0, p1 = r0 // 4, r1 // 4, c0 // 4, c1 // 4
dvv = VVa[6, q0:q1, p0:p1] - VVa[5, q0:q1, p0:p1]
ax = A(L + 2 * (WI + GI), T1 - HI, WI, HI); im = ax.imshow(dvv, cmap=RISK.reversed(), vmin=-6, vmax=6, interpolation='bilinear', aspect='auto'); frame(ax); ttl(ax, 'Radar change, 2021→22', loc='center')
hbar(fig, ax, im, 'Sentinel-1 ΔVV (dB)', [-6, 0, 6], w=.6)

tr25 = lambda x, y: (int((z['y0'] - y) / 25), int((x - z['x0']) / 25))
gm = np.zeros((n, n), bool); a0, b0 = tr25(xa, yb); a1, b1 = tr25(xb, ya); gm[a0:a1, b0:b1] = True; gm = gm.ravel()
rem = gm & np.isin(cls, (3, 4)) & (yr == 2022); st = np.where(cls == 1)[0][::20]
F = (z['P'].astype(np.float32) / 200).reshape(8, n, 4, n, 4).mean((2, 4)).reshape(8, -1)
VV = VVa.reshape(8, -1); RF = np.load(city_dir('nairobi') / 's2.npz')['R'].reshape(8, 4, -1); S2 = (RF[:, 2] + RF[:, 3]) / 2 / 1e4; yrs = np.arange(2016, 2024)
GB = .032; HB = (T1 - BB - 2 * GB) / 3
for k, (X, yl, sensor) in enumerate(((F, 'coverage', 'Open Buildings: coverage'), (VV, 'VV (dB)', 'Sentinel-1 radar: VV backscatter (dB)'), (S2, 'reflectance', 'Sentinel-2: NIR + SWIR reflectance'))):
    ax = A(XR, T1 - HB - k * (HB + GB), R - XR, HB)
    with np.errstate(all='ignore'):
        m = np.nanmedian(X[:, rem], 1); q1_, q3_ = np.nanpercentile(X[:, rem], [25, 75], 1); ms = np.nanmedian(X[:, st], 1); s1_, s3_ = np.nanpercentile(X[:, st], [25, 75], 1)
    ax.axvspan(2021.75, 2022.0, color='#D9DEE2', lw=0, zorder=0)
    ax.fill_between(yrs, s1_, s3_, color=PAL['steel'], alpha=.25, lw=0); ax.plot(yrs, ms, color=PAL['blue'], lw=1)
    ax.fill_between(yrs, q1_, q3_, color=PAL['sage'], alpha=.5, lw=0); ax.plot(yrs, m, color=PAL['green'], lw=1.4, marker='o', ms=2)
    ax.set_xlim(2015.7, 2023.3); ax.set_xticks([2016, 2018, 2020, 2022]); ax.tick_params(labelbottom=(k == 2))
    ttl(ax, sensor)
    ax.tick_params(axis='y', labelsize=5.6)
    if k == 0:
        ax.set_ylim(-.95, .8); ax.set_yticks([0, .5])
        ax.text(.03, .14, f'cleared cells (n = {rem.sum()})', color=PAL['green'], fontsize=5.6, transform=ax.transAxes); ax.text(.62, .14, 'stable built cells', color=PAL['blue'], fontsize=5.6, transform=ax.transAxes)
    if k == 1: ax.set_ylim(-9, 4)
    if k == 2: ax.set_ylim(.16, .30)
letter('a', LX, T1 + .008); letter('b', LXR, T1 + .008)

# ================= row 2: world map + scale =================
fc = city_est().merge(CITY[['slug', 'centre_lon', 'centre_lat']], left_on='city', right_on='slug')
fc['lon'], fc['lat'] = fc.centre_lon, fc.centre_lat
fc['pop_core'] = fc.pop_core; fc['rate_pct_yr_lo'], fc['rate_pct_yr_mid'], fc['rate_pct_yr_hi'] = fc.rate_pct_yr_all_lo, fc.rate_pct_yr_all_mid, fc.rate_pct_yr_all_hi
land = land().to_crs('ESRI:54030'); rob = Transformer.from_crs(4326, 'ESRI:54030', always_xy=True)
pts = gpd.GeoDataFrame(fc, geometry=gpd.points_from_xy(fc.lon, fc.lat), crs=4326).to_crs('ESRI:54030')
ax = A(L, B2, XL - L, T2 - B2); ax.set_facecolor(OCEAN)
for lo in range(-180, 181, 30): ax.plot(*rob.transform(np.full(50, lo), np.linspace(-85, 85, 50)), color='white', lw=.5, zorder=1)
for la in range(-75, 76, 15): ax.plot(*rob.transform(np.linspace(-180, 180, 100), np.full(100, la)), color='white', lw=.5, zorder=1)
ax.plot(*rob.transform(np.linspace(-180, 180, 100), np.zeros(100)), color='white', lw=1.1, zorder=1)
land.plot(ax=ax, color=LAND, edgecolor=COAST, lw=.35, zorder=2)
o = pts.sort_values('pop_core', ascending=False)
sc = ax.scatter(o.geometry.x, o.geometry.y, s=o.pop_core / 1e6 * 11 + 6, c=o.rate_pct_yr_mid, cmap=HEAT, vmin=0, vmax=.6, edgecolor=PAL['ink'], lw=.35, zorder=4)
XLIM = (-1.18e7, 1.36e7); YR = (XLIM[1] - XLIM[0]) * ((T2 - B2) * FH) / ((XL - L) * FW); YC = .45e6
ax.set_xlim(*XLIM); ax.set_ylim(YC - YR / 2, YC + YR / 2); ax.set_aspect('auto'); frame(ax, COAST); ax.set_xlabel(''); ax.set_ylabel('')
LBL = dict(cairo=(8, 9), lagos=(-4, -12), nairobi=(20, -9), mumbai=(-22, -9), dhaka=(6, 10), jakarta=(-4, -12), quezon_city_manila=(10, 4), sao_paulo=(24, -10), mexico_city=(-8, 10), bogota=(-22, 2), abidjan=(-24, -9), alexandria=(-26, 9), kinshasa=(-26, -6), delhi_new_delhi=(-16, 10), johannesburg=(26, -6))
for c, (dx, dy) in LBL.items():
    p = pts[pts.city == c]
    if len(p): ax.annotate(nice(c), (p.geometry.x.iloc[0], p.geometry.y.iloc[0]), xytext=(dx, dy), textcoords='offset points', fontsize=5.3, color=PAL['ink'], ha='center', zorder=5, arrowprops=dict(arrowstyle='-', lw=.3, color=PAL['grey'], shrinkA=0, shrinkB=2))
cax = ax.inset_axes([.335, .15, .22, .024]); cb = fig.colorbar(sc, cax=cax, orientation='horizontal'); cb.outline.set_visible(False); cb.set_ticks([0, .2, .4, .6])
cb.set_label('removal, % of built area per year', fontsize=5.6, labelpad=1.5); cax.tick_params(labelsize=5.4, length=1.5, pad=1.5)
for s_, l in ((1, '1'), (5, '5'), (10, '10 M residents')): ax.scatter([], [], s=s_ * 11 + 6, color='white', edgecolor=PAL['ink'], lw=.4, label=l)
ax.legend(loc='lower right', bbox_to_anchor=(.985, .055), ncol=3, fontsize=5.6, columnspacing=.8, handletextpad=.2, borderaxespad=0)
ttl(ax, f'{len(fc)} cities: building removal, 2018–2022'); letter('c', LX, T2 + .008)

P = point(); CI = ci(); HD, HE = .078, .098
ax = A(XR, T2 - HD, R - XR, HD); zones = ['', 'periphery|', 'whole|']; x = np.arange(3)
ax.bar(x - .2, [P[f'{z}rate_pct_yr_typed_mid'] for z in zones], .38, color=PAL['blue']); ax.set_ylim(0, .42); ax.set_ylabel('% built area / yr', color=PAL['blue'], fontsize=6.2); ax.tick_params(axis='y', colors=PAL['blue'], labelsize=5.8)
ax2 = ax.twinx(); ax2.spines['right'].set_visible(True); ax2.bar(x + .2, [P[f'{z}per1000_yr_typed_mid'] for z in zones], .38, color=PAL['green'])
k_ = 'whole|per1000_yr_typed_mid'; lo, hi = CI.loc[k_, 'ci_lo'], CI.loc[k_, 'ci_hi']; v = P[k_]; ax2.errorbar(2.2, v, yerr=[[v - lo], [hi - v]], color=PAL['ink'], capsize=1.8, lw=.7)
ax2.set_ylim(0, 2.75); ax2.set_ylabel('residents / 1,000 / yr', color=PAL['green'], fontsize=6.2, rotation=270, labelpad=9); ax2.tick_params(axis='y', colors=PAL['green'], labelsize=5.8)
ax.set_xticks(x); ax.set_xticklabels(['core', 'periphery', 'whole'], fontsize=6.2); ttl(ax, 'Core and periphery'); letter('d', LXR, T2 + .008)
ax = A(XR, B2, R - XR, HE); RE = region_est('whole'); left = 0
for i, reg in enumerate(REGIONS):
    o_, d_ = RE.loc[(reg, 'people_yr_oth'), 'estimate'] / 1e3, RE.loc[(reg, 'people_yr_inf'), 'estimate'] / 1e3
    ax.barh(i, o_, .7, color=OTHER); ax.barh(i, d_, .7, left=o_, color=DEP); ax.text(o_ + d_ + 4, i, f'{o_ + d_:.0f}k', va='center', fontsize=5.8)
ax.set_yticks(range(5)); ax.set_yticklabels([{'Sub-Saharan Africa': 'SS Africa', 'North Africa': 'N Africa', 'South Asia': 'S Asia', 'Southeast Asia': 'SE Asia', 'Latin America': 'Latin Am.'}[r] for r in REGIONS], fontsize=5.8); ax.invert_yaxis(); ax.tick_params(axis='y', length=0); ax.set_xlim(0, 1.55 * max(RE.loc[(r, 'people_yr_oth'), 'estimate'] + RE.loc[(r, 'people_yr_inf'), 'estimate'] for r in REGIONS) / 1e3)
ax.set_xlabel('residents of removed buildings (thousands / yr)', fontsize=6); from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=OTHER, label='other'), Patch(color=DEP, label='informal')], loc='upper right', fontsize=5.6, handlelength=.9, borderaxespad=.3)
ttl(ax, f"{P['whole|people_yr_typed_mid'] / 1e3:.0f}k residents a year"); letter('e', LXR, B2 + HE + .008)

# ================= rows 3-4: city by city + year heat strip =================
def conf_rate(c, y):
    e = events(c); m = e['passed'] & np.isin(e['cls'], (3, 4)) & (e['yr'] == y)
    return m.sum() * 625 / 1e6 / fc.set_index('city').loc[c, 'built2016_km2'] * 100
TF, BF, TG, BG = .40, .215, .205, .145
ax = A(L, BF, R - L, TF - BF); axh = A(L, BG, R - L, TG - BG); x0 = 0; ticks, labs = [], []
for reg in REGIONS:
    v = fc[fc.region == reg].sort_values('rate_pct_yr_mid', ascending=False); xs = np.arange(len(v)) + x0
    ax.axvspan(x0 - .6, x0 + len(v) - .4, color=REG_COL[reg], alpha=.045, lw=0)
    ax.vlines(xs, v.rate_pct_yr_lo, v.rate_pct_yr_hi, color=REG_COL[reg], lw=1.7, alpha=.45); ax.scatter(xs, v.rate_pct_yr_mid, s=15, color=REG_COL[reg], zorder=3, edgecolor='white', lw=.4)
    ax.hlines(np.median(v.rate_pct_yr_mid), x0 - .4, x0 + len(v) - .6, color=REG_COL[reg], lw=.7, ls=(0, (2, 2)))
    ax.text(x0 + len(v) / 2 - .5, .97, REG_SHORT[reg].replace('\n', ' '), ha='center', fontsize=6.4, color=REG_COL[reg], fontweight='bold')
    hm_ = np.array([[conf_rate(c, y) for c in v.city] for y in range(2018, 2023)])
    pc = axh.pcolormesh(np.arange(len(v) + 1) + x0 - .5, np.arange(6), hm_, cmap=HEAT, vmin=0, vmax=.35, edgecolors='white', linewidth=.4)
    ticks += list(xs); labs += [nice(c) for c in v.city]; x0 += len(v) + 1.2
ax.set_xlim(-1, x0 - .7); ax.set_ylim(0, 1.05); ax.set_ylabel('% of built area\nremoved per year'); ax.set_xticks([]); grid(ax); ax.spines['bottom'].set_visible(False)
ttl(ax, 'Removal rate by city'); letter('f', LX, TF + .008)
axh.set_xlim(-1, x0 - .7); axh.invert_yaxis(); axh.set_yticks(np.arange(5) + .5); axh.set_yticklabels(['2018', '', '2020', '', '2022'], fontsize=5.6); axh.tick_params(length=0)
axh.set_xticks(ticks); axh.set_xticklabels(labs, rotation=90, fontsize=5.3)
for s in axh.spines.values(): s.set_visible(False)
cax = axh.inset_axes([1.008, 0, .008, 1]); cb = fig.colorbar(pc, cax=cax); cb.outline.set_visible(False); cax.tick_params(labelsize=5, length=1.2, pad=1); cb.set_ticks([0, .3]); cb.set_label('% / yr', fontsize=5.4, labelpad=1)
letter('g', LX, TG + .004, va='top')
save(fig, 'Fig1')
