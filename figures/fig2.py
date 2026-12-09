"""Figure 2. Informal settlements lose buildings less often than other neighbourhoods, and labels must predate removal."""
import numpy as np, pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pyproj import Transformer
from common import *
setup(); P = point(); CIt = ci(); PRE = {'core': '', 'periphery': 'periphery|', 'whole': 'whole|'}
fig = plt.figure(figsize=(7.2, 8.6)); G = fig.add_gridspec(3, 1, height_ratios=[1, 1.12, 1.25], hspace=.5)

# ---------------- row 1 ----------------
g1 = G[0].subgridspec(1, 3, width_ratios=[1.15, 1.25, .8], wspace=.62)
ax = fig.add_subplot(g1[0, 0])
CI = {(z, k): [CIt.loc[f'{PRE[z]}{k}_mid', 'ci_lo'], CIt.loc[f'{PRE[z]}{k}_mid', 'ci_hi']] for z in PRE for k in ('RR_area', 'RR_people')}
ax.axhspan(-.5, .5, color=PAL['light'], zorder=0, lw=0)
for i, zone in enumerate(['whole', 'core', 'periphery']):
    for j, (key, col, nm) in enumerate((('RR_area', PAL['blue'], 'per built area'), ('RR_people', PAL['green'], 'per resident'))):
        ci = CI[(zone, key)]; m = P[f'{PRE[zone]}{key}_mid']; y = i + (j - .5) * .34
        ax.plot(ci, [y, y], color=col, lw=2.4, alpha=.4, solid_capstyle='round'); ax.plot(m, y, 'o', color=col, ms=5.5, mec='white', mew=.6, label=nm if i == 0 else None)
        ax.text(ci[1] * 1.1, y, f'{m:.2f}', va='center', fontsize=6.2, color=col, fontweight='bold' if zone == 'whole' else 'normal')
ax.axvline(1, color=PAL['grey'], lw=.7, ls=(0, (3, 2))); ax.text(1.07, 1.5, 'equal\nrisk', fontsize=5.6, color=PAL['grey'], va='center')
ax.set_xscale('log'); ax.set_xlim(.05, 2.2); ax.set_xticks([.1, .25, .5, 1, 2]); ax.set_xticklabels(['0.1', '0.25', '0.5', '1', '2']); ax.xaxis.set_minor_formatter(plt.NullFormatter())
ax.set_yticks(range(3)); ax.set_yticklabels(['whole\ncentre', 'core\n(20 km)', 'periphery'], fontsize=6.3); ax.set_ylim(2.6, -.6); ax.tick_params(axis='y', length=0)
ax.set_xlabel('removal rate ratio, deprived / other'); ax.legend(loc='lower left', bbox_to_anchor=(-.02, 1.0), ncol=2, fontsize=6, handletextpad=.1, columnspacing=.8, borderaxespad=.2)
ttl(ax, 'Lower removal in informal settlements', pad=17); lab(ax, 'a', -38, 18)

ax = fig.add_subplot(g1[0, 1]); RE = {b: region_est('whole', b) for b in ('lo', 'mid', 'hi')}
def rv(reg, metric, b='mid'):
    return P[f'whole|{metric}_{b}'] if reg == 'all' else RE[b].loc[(reg, metric), 'estimate']
for i, reg in enumerate(REGIONS + ['all']):
    o, d = rv(reg, 'per1000_yr_oth'), rv(reg, 'per1000_yr_inf'); i = i + (.35 if reg == 'all' else 0)
    lo_o, hi_o = sorted([rv(reg, 'per1000_yr_oth', 'lo'), rv(reg, 'per1000_yr_oth', 'hi')]); lo_d, hi_d = sorted([rv(reg, 'per1000_yr_inf', 'lo'), rv(reg, 'per1000_yr_inf', 'hi')])
    ax.plot([lo_o, hi_o], [i, i], color=OTHER, lw=1, alpha=.5, zorder=2); ax.plot([lo_d, hi_d], [i, i], color=DEP, lw=1, alpha=.5, zorder=2)
    ax.plot([d, o], [i, i], color=PAL['aqua'] if reg != 'all' else PAL['steel'], lw=3.4, solid_capstyle='round', zorder=1, alpha=.8)
    ax.scatter(o, i, s=36, color=OTHER, zorder=3, edgecolor='white', lw=.5, label='other' if i == 0 else None); ax.scatter(d, i, s=36, color=DEP, zorder=3, edgecolor='white', lw=.5, label='informal' if i == 0 else None)
    ax.text(max(hi_o, o) + .12, i, f'×{rv(reg, "RR_people"):.2f}', va='center', fontsize=6.2, fontweight='bold' if reg == 'all' else 'normal')
ax.axhline(4.68, color=PAL['grey'], lw=.4); ax.set_yticks(list(range(5)) + [5.35]); ax.set_yticklabels([REG_SHORT[r] for r in REGIONS] + [f'all {len(CITY)}\ncities'], fontsize=6)
for t, r in zip(ax.get_yticklabels(), REGIONS + ['all']): t.set_color(REG_COL.get(r, PAL['ink'])); t.set_fontweight('bold' if r == 'all' else 'normal')
ax.set_ylim(5.9, -.6); ax.tick_params(axis='y', length=0); ax.set_xlim(0, 5.6); ax.set_xlabel('residents of removed buildings\nper 1,000 per year'); grid(ax, 'x')
ax.legend(loc='lower left', bbox_to_anchor=(-.02, 1.0), ncol=2, fontsize=6, handletextpad=.1, columnspacing=.8, borderaxespad=.2); ttl(ax, 'Per resident, in every region', pad=17); lab(ax, 'b', -44, 18)

ax = fig.add_subplot(g1[0, 2])
for i, zone in enumerate(['core', 'periphery', 'whole']):
    pp = P[f'{PRE[zone]}pop']; pop = pp[1] / (pp[0] + pp[1]); aff = P[f'{PRE[zone]}share_people_inf_mid']
    ax.bar(i - .2, pop, .38, color=DEP_L); ax.bar(i + .2, aff, .38, color=DEP)
    ax.text(i - .2, pop + .012, f'{pop:.0%}', ha='center', fontsize=5.8, color=PAL['ink']); ax.text(i + .2, aff + .012, f'{aff:.0%}', ha='center', fontsize=5.8, color=DEP, fontweight='bold')
ax.set_xticks(range(3)); ax.set_xticklabels(['core', 'peri-\nphery', 'whole'], fontsize=6.2); ax.set_ylim(0, .5); ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}')); ax.set_ylabel('share living in\ninformal settlements')
ax.legend(handles=[Patch(color=DEP_L, label='of all residents'), Patch(color=DEP, label='of those affected')], loc='lower left', bbox_to_anchor=(-.05, 1.0), fontsize=6, handlelength=.9, borderaxespad=.2, ncol=1)
lab(ax, 'c', -38, 18)

# ---------------- row 2: city level ----------------
g2 = G[1].subgridspec(1, 2, width_ratios=[.82, 2.0], wspace=.26)
CE = city_est(); W = pd.DataFrame({'city': CE.city, 'region': CE.region, 0: CE.per1000_yr_oth_mid, 1: CE.per1000_yr_inf_mid, 'P': CE.pop_core_typed})
W = W[(W[0] > 0) & (W[1] > 0)]
ax = fig.add_subplot(g2[0, 0]); lim = (.02, 12)
ax.fill_between(lim, lim, [lim[0]] * 2, color=PAL['light'], lw=0, zorder=0); ax.plot(lim, lim, color=PAL['grey'], lw=.7, ls=(0, (3, 2)))
for reg in REGIONS:
    v = W[W.region == reg]; ax.scatter(v[0], v[1], s=v.P / 1e6 * 7 + 8, color=REG_COL[reg], alpha=.85, edgecolor='white', lw=.4, label=REG_SHORT[reg].replace('\n', ' '), zorder=3)
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal')
for a_ in (ax.xaxis, ax.yaxis): a_.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:g}'))
ax.set_xlabel('other neighbourhoods'); ax.set_ylabel('deprived neighbourhoods')
ax.text(.96, .05, f'deprived lower in\n{(W[1] < W[0]).mean():.0%} of {len(W)} cities', transform=ax.transAxes, ha='right', fontsize=6.2, color=PAL['ink'])
ax.text(.04, .95, 'deprived higher', transform=ax.transAxes, va='top', fontsize=5.8, color=PAL['grey'])
ttl(ax, 'Affected per 1,000 / yr, by city'); lab(ax, 'd', -34)

RRc = CE.assign(rr=CE.RR_area_mid, dep_built=CE.built_inf_km2); RRc = RRc[(RRc.dep_built > 2) & (RRc.rr > 0)]
ax = fig.add_subplot(g2[0, 1]); x0 = 0; tk, lb = [], []
ax.axhspan(1, 20, color=PAL['light'], lw=0, zorder=0)
for reg in REGIONS:
    v = RRc[RRc.region == reg].sort_values('rr'); xs = np.arange(len(v)) + x0
    ax.vlines(xs, v.rr, 1, color=REG_COL[reg], lw=1.1, alpha=.45); ax.scatter(xs, v.rr, s=np.clip(v.dep_built, 2, 80) * .55 + 7, color=REG_COL[reg], zorder=3, edgecolor='white', lw=.4)
    ax.text(x0 + len(v) / 2 - .5, 5.2, REG_SHORT[reg], ha='center', va='center', fontsize=5.8, color=REG_COL[reg], fontweight='bold', linespacing=.95)
    tk += list(xs); lb += [nice(c) for c in v.city]; x0 += len(v) + 1
ax.axhline(1, color=PAL['ink'], lw=.6); ax.set_yscale('log'); ax.set_ylim(.006, 9); ax.set_yticks([.01, .1, 1]); ax.set_yticklabels(['0.01', '0.1', '1'])
ax.set_xticks(tk); ax.set_xticklabels(lb, rotation=90, fontsize=4.4); ax.tick_params(axis='x', length=0, pad=1); ax.set_xlim(-1, x0 - .5)
ax.set_ylabel('rate ratio, deprived / other\n(per built area)'); ttl(ax, f'Removal rate ratio by city: below 1 in {(RRc.rr < 1).mean():.0%}'); lab(ax, 'e', -36)

# ---------------- row 3: labels must predate removal ----------------
g3 = G[2].subgridspec(1, 2, width_ratios=[1.12, 1], wspace=.52)
EV = [('Maspero Triangle\nCairo, 2018', 31.2275, 31.2395, 30.0485, 30.0585), ('Fustat / Batn al-Baqara\nCairo, 2020–22', 31.229, 31.249, 30.001, 30.0195)]
z = obt('cairo'); n = z['P'].shape[1] // 4; tr = Transformer.from_crs(4326, int(z['epsg']), always_xy=True)
cls = events('cairo')['cls'].reshape(n, n); cs = np.load(city_dir('cairo') / 'csmd.npz')['label']; pl = label('cairo').reshape(n, n)
_e = pd.read_csv(RES / 'documented_clearances.csv').set_index('site'); EVC = [[_e.loc[q, 'csmd_informal'], _e.loc[q, 'pre_informal']] for q in ('Maspero Triangle 2018', 'Fustat / Batn al-Baqara 2020-22')]
cm = ListedColormap(['#FFFFFF', '#DCE4EA', OTHER, DEP]); sub = g3[0, 0].subgridspec(2, 2, hspace=.1, wspace=.06)
for r, (nm, lo0, lo1, la0, la1) in enumerate(EV):
    (xa, ya), (xb, yb) = tr.transform(lo0, la0), tr.transform(lo1, la1)
    c0, c1 = int((xa - z['x0']) / 25), int((xb - z['x0']) / 25); r0, r1 = int((z['y0'] - yb) / 25), int((z['y0'] - ya) / 25)
    P17 = (z['P'][1, r0 * 4:r1 * 4, c0 * 4:c1 * 4] >= 100); rem = np.kron(np.isin(cls[r0:r1, c0:c1], (3, 4)), np.ones((4, 4), bool))
    for k, (L, tt) in enumerate(((cs, 'Deprivation map, c. 2020'), (pl, 'Pre-removal label, 2016–17'))):
        l4 = np.kron(L[r0:r1, c0:c1], np.ones((4, 4), int)); img = np.zeros(P17.shape, int); img[P17] = 1; img[P17 & rem & (l4 == 0)] = 2; img[P17 & rem & (l4 == 1)] = 3
        ax = fig.add_subplot(sub[r, k]); ax.imshow(img, cmap=cm, vmin=0, vmax=3, interpolation='nearest'); frame(ax)
        dep = EVC[r][k]
        ax.text(.04, .05, f'{dep:.0%} deprived', transform=ax.transAxes, fontsize=6.4, color=DEP if dep > .5 else OTHER, fontweight='bold', bbox=dict(fc='white', ec='none', alpha=.9, pad=1.5))
        if r == 0: ax.set_title(tt, fontsize=6.6, pad=3, loc='center')
        if k == 0: ax.set_ylabel(nm, fontsize=6.2)
        if r == 0 and k == 0: lab(ax, 'f', -24, 6)
        if r == 1 and k == 0:
            ax.legend(handles=[Patch(color=DEP, label='removed, labelled deprived'), Patch(color=OTHER, label='removed, labelled other'), Patch(color='#DCE4EA', label='buildings 2017')], loc='upper left', bbox_to_anchor=(-.02, -.02), ncol=3, fontsize=5.6, handlelength=.9, columnspacing=.8)
            px = 500 / 6.25; ax.plot([img.shape[1] - 14 - px, img.shape[1] - 14], [img.shape[0] - 14] * 2, color=PAL['ink'], lw=1.2); ax.text(img.shape[1] - 14 - px / 2, img.shape[0] - 24, '500 m', ha='center', fontsize=5.4)

ev = pd.read_csv(RES / 'documented_clearances.csv').rename(columns={'site': 'event', 'csmd_informal': 'csmd_deprived', 'pre_informal': 'pre_deprived'}); ax = fig.add_subplot(g3[0, 1])
short = {'Mukuru kwa Njenga 2021 (road)': ('Mukuru', 'Nairobi · road, 2021'), 'Kibera 2018 (bypass road)': ('Kibera', 'Nairobi · link road, 2018'), 'Maspero Triangle 2018': ('Maspero', 'Cairo · redevelopment, 2018'),
         'Fustat / Batn al-Baqara 2020-22': ('Fustat', 'Cairo · clearance, 2020–22'), 'Boribana / 4th bridge 2020-21': ('Boribana', 'Abidjan · bridge, 2020–21'), 'Rupnagar slum 2019-20': ('Rupnagar', 'Dhaka · eviction, 2019–20'),
         'Mahmoudiya canal axis 2019-21': ('Mahmoudiya', 'Alexandria · canal road'), 'Tobacco factory -> Benjakitti park (formal)': ('Benjakitti', 'Bangkok · formal control')}
ev = ev.assign(gap=ev.pre_deprived - ev.csmd_deprived).sort_values(['gap', 'pre_deprived'], ascending=[False, False]).reset_index(drop=True)
for yi, r in ev.iterrows():
    big = r.gap > .3; ax.plot([r.csmd_deprived, r.pre_deprived], [yi, yi], color=DEP_L if big else '#D9E2E8', lw=4 if big else 2.5, solid_capstyle='round', zorder=1)
    ax.scatter(r.csmd_deprived, yi, s=30, facecolor='white', edgecolor=PAL['blue'], lw=1.1, zorder=3); ax.scatter(r.pre_deprived, yi, s=32, color=DEP, zorder=4, edgecolor='white', lw=.5)
    a, b = short[r.event]; ax.text(-.07, yi - .13, a, ha='right', va='center', fontsize=6.4, fontweight='bold'); ax.text(-.07, yi + .2, b, ha='right', va='center', fontsize=5.2, color=PAL['grey'])
    if big: ax.text((r.csmd_deprived + r.pre_deprived) / 2, yi - .26, f'+{r.gap * 100:.0f} points', ha='center', fontsize=5.8, color=DEP, fontweight='bold')
ax.set_yticks([]); ax.set_ylim(len(ev) - .5, -.7); ax.set_xlim(-.04, 1.04); ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f'{v:.0%}')); ax.spines['left'].set_visible(False)
ax.set_xlabel('removed cells labelled deprived'); grid(ax, 'x')
ax.scatter([], [], s=30, facecolor='white', edgecolor=PAL['blue'], lw=1.1, label='deprivation map (after removal)'); ax.scatter([], [], s=32, color=DEP, label='pre-removal label')
ax.legend(loc='lower left', bbox_to_anchor=(-.5, 1.0), ncol=2, fontsize=5.8, handletextpad=.1, columnspacing=.8, borderaxespad=.2); ttl(ax, 'Six documented clearances', pad=17, x=-.48); lab(ax, 'g', -88, 18)
save(fig, 'Fig2')
