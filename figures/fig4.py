"""Figure 4. Removal in informal settlements follows transport lines."""
import numpy as np, pandas as pd
from matplotlib.colors import LogNorm
from common import *
setup(); PP = rjson('location_response.json'); H = rjson('location_model.json')
ST = ((0, OTHER, OTHER_L, 'other'), (1, DEP, DEP_L, 'informal'))
fig = plt.figure(figsize=(7.2, 7.9)); G = fig.add_gridspec(3, 1, height_ratios=[1, 1.05, 1.0], hspace=.58)

# ---------------- row 1: response curves ----------------
g1 = G[0].subgridspec(1, 4, wspace=.16); RS = PP['resp']; dc = [50, 175, 375, 750, 1500, 3000, 7000]; hc = [-6, -3, -1.5, -.5, .5, 1.5, 3, 6]
spec = [('lroad', 'distance to main road', dc, 'Main roads'), ('lrail', 'distance to railway', dc, 'Railways'), ('lwater', 'distance to water', dc, 'Rivers, canals, coast'), ('hgap', 'height of neighbours − own (m)', hc, 'Height gap')]
for k, (v, xl, xc, tt) in enumerate(spec):
    ax = fig.add_subplot(g1[0, k]); ax.axhline(1, color=PAL['grey'], lw=.6, ls=(0, (3, 2)))
    for s, col, lc, nm in ST:
        r = RS[f'{v}|{s}']; kk = np.array(r['n']) >= 50; x = np.array(xc)[np.array(r['b'])[kk]]   # bins with fewer than 50 confirmed removals are not drawn
        ax.fill_between(x, np.array(r['lo'])[kk], np.array(r['hi'])[kk], color=lc, alpha=.4, lw=0); ax.plot(x, np.array(r['est'])[kk], 'o-', color=col, lw=1.4, ms=3, mec='white', mew=.4)
        if k == 0: ax.text(.95, .9 - .1 * s, nm, color=col, fontsize=6.5, transform=ax.transAxes, ha='right', fontweight='bold')
    if v != 'hgap': ax.set_xscale('log'); ax.set_xticks([100, 1000, 10000]); ax.set_xticklabels(['100 m', '1 km', '10 km']); ax.set_xlim(35, 10000); ax.xaxis.set_minor_formatter(plt.NullFormatter())
    else: ax.set_xticks([-6, -3, 0, 3, 6]); ax.axvline(0, color='#E6EDF1', lw=.6, zorder=0)
    ax.set_xlabel(xl, fontsize=6.4); ax.set_ylim(0, 3.6); grid(ax); ax.tick_params(labelleft=(k == 0))
    if k == 0: ax.set_ylabel('removal risk relative to\ncity average (×)')
    ttl(ax, tt); lab(ax, 'abcd'[k], -30 if k == 0 else -13)

# ---------------- row 2: risk surfaces + enrichment ----------------
g2 = G[1].subgridspec(1, 3, wspace=.55, width_ratios=[1, 1, .85]); norm = LogNorm(.25, 4)
for k, (s, col, lc, nm) in enumerate(ST):
    rr = np.array(PP['risk2d'][str(s)]['rr'], float); nn = np.array(PP['risk2d'][str(s)]['n'], float); rr[nn < 15] = np.nan
    ax = fig.add_subplot(g2[0, k]); cm_ = RISK.copy(); cm_.set_bad('#F1F3F4'); im = ax.pcolormesh(np.arange(6), np.arange(6), rr, cmap=cm_, norm=norm, edgecolors='white', linewidth=1.2)
    for (j, i), v in np.ndenumerate(rr):
        if np.isfinite(v): ax.text(i + .5, j + .5, f'{v:.1f}', ha='center', va='center', fontsize=6, color='white' if (v > 2.2 or v < .45) else PAL['ink'])
        else: ax.text(i + .5, j + .5, '·', ha='center', va='center', fontsize=6, color=PAL['grey'])
    ax.set_xticks(np.arange(5) + .5); ax.set_xticklabels(['<100 m', '100–\n300', '300–\n1 km', '1–3\nkm', '>3 km'], fontsize=5.6); ax.set_yticks(np.arange(5) + .5); ax.set_yticklabels(['< −3', '−3 to −1', '±1', '1 to 3', '> 3'], fontsize=5.8)
    ax.tick_params(length=0); [sp.set_visible(False) for sp in ax.spines.values()]; ax.set_xlabel('distance to main road or railway', fontsize=6.4)
    if k == 0: ax.set_ylabel('height gap to neighbours (m)')
    ttl(ax, f'{nm.capitalize()} neighbourhoods', color=col, fontweight='bold'); lab(ax, 'ef'[k], -38 if k == 0 else -30)
    if k == 1:
        cax = ax.inset_axes([1.04, 0, .04, 1]); cb = fig.colorbar(im, cax=cax); cb.outline.set_visible(False); cb.set_ticks([.25, .5, 1, 2, 4]); cb.set_ticklabels(['¼', '½', '1', '2', '4']); cax.minorticks_off()
        cax.tick_params(labelsize=5.8, length=1.5); ax.text(-.12, -.36, 'cell values: removal risk relative to the city average (×); dots: fewer than 15 removals', transform=ax.transAxes, ha='center', fontsize=5.8, color=PAL['grey'])
NI = H['near_infra']; ax = fig.add_subplot(g2[0, 2])
for k, (s, col, lc, nm) in enumerate(ST):
    r = NI[str(s)]; ax.bar([k * 2.5, k * 2.5 + 1], [r['all_built'], r['removed']], .92, color=[lc, col])
    for xx_, v in ((k * 2.5, r['all_built']), (k * 2.5 + 1, r['removed'])): ax.text(xx_, v + .008, f'{v:.0%}', ha='center', fontsize=5.8, color=col)
    ax.annotate('', xy=(k * 2.5 + 1, r['removed'] + .05), xytext=(k * 2.5, r['removed'] + .05), arrowprops=dict(arrowstyle='-|>', color=col, lw=.9, mutation_scale=6))
    ax.text(k * 2.5 + .5, r['removed'] + .065, f"×{r['ratio']:.1f}", ha='center', fontsize=7, color=col, fontweight='bold'); ax.text(k * 2.5 + .5, -.27, nm, ha='center', color=col, fontsize=6.5, fontweight='bold', transform=ax.get_xaxis_transform())
ax.set_xticks([0, 1, 2.5, 3.5]); ax.set_xticklabels(['all\nbuilt', 're-\nmoved'] * 2, fontsize=5.8); ax.set_ylim(0, .47); ax.yaxis.set_major_formatter(pct); ax.set_ylabel('within 50 m of road or rail'); ax.tick_params(axis='x', length=0)
ttl(ax, 'Removal concentrates on lines'); lab(ax, 'g', -34)

# ---------------- row 3: model coefficients ----------------
R = H['results']; g3 = G[2].subgridspec(1, 3, wspace=.12, width_ratios=[3, 2, 3])
grp = [('Rent gap', [('hgap', 'lower than\nneighbours'), ('h', 'own\nheight'), ('fnb', 'built share of\nneighbourhood')]), ('Infrastructure', [('lroad', 'distance to\nmain road'), ('lrail', 'distance to\nrailway')]),
       ('Site', [('lwater', 'distance to\nwater'), ('slope', 'slope'), ('ldc', 'distance to\ncentre')])]
for k, (g, items) in enumerate(grp):
    ax = fig.add_subplot(g3[0, k]); ax.axhline(0, color=PAL['ink'], lw=.6)
    for i, (v, lb_) in enumerate(items):
        if i % 2 == 0: ax.axvspan(i - .5, i + .5, color=PAL['light'], lw=0, zorder=0, alpha=.6)
        for s, col, key, ci in ((0, OTHER, 'other', 'ci_other'), (1, DEP, 'dep', 'ci_dep')):
            xx_ = i + (s - .5) * .36
            for yv, mk, a_ in (('y', 'o', 1), ('yo', 's', .45)):
                r = R[yv][v]; x2 = xx_ + (.07 if yv == 'yo' else -.07); lo, hi = np.clip(r[ci], -1.45, 1.15)
                ax.plot([x2, x2], [lo, hi], color=col, lw=2.2 if yv == 'y' else 1.4, alpha=.4 * a_ + .1, solid_capstyle='round'); ax.plot(x2, r[key], mk, color=col, ms=4.6 if yv == 'y' else 3.2, mec='white', mew=.5, alpha=a_ if yv == 'y' else .6)
        d = R['y'][v]['ci_diff']
        if d[0] > 0 or d[1] < 0: ax.text(i, 1.02, 'types differ', ha='center', fontsize=5.6, color=DEP, fontweight='bold')
    ax.set_xticks(range(len(items))); ax.set_xticklabels([l for _, l in items], fontsize=6); ax.tick_params(axis='x', length=0); ax.set_xlim(-.5, len(items) - .5); ax.set_ylim(-1.5, 1.2); ax.tick_params(labelleft=(k == 0)); grid(ax)
    ttl(ax, g, fontweight='bold', color=PAL['navy'])
    if k == 0: ax.set_ylabel('log-odds of removal per s.d.'); lab(ax, 'h', -34)
    if k == 1:
        ax.plot([], [], 'o', color=OTHER, label='other'); ax.plot([], [], 'o', color=DEP, label='informal'); ax.plot([], [], 'o', color=PAL['grey'], label='radar-confirmed removal'); ax.plot([], [], 's', color=PAL['grey'], alpha=.6, ms=3.5, label='any detected removal')
        ax.legend(loc='upper center', fontsize=5.6, ncol=1, handletextpad=.1, borderaxespad=.3)
    if k == 0: ax.text(.03, .93, '↑ more likely removed', transform=ax.transAxes, fontsize=5.6, color=PAL['grey'])
save(fig, 'Fig4')
