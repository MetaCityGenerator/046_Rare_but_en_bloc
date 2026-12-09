"""Figure 5. Removed land is rarely rebuilt."""
import numpy as np, pandas as pd
from matplotlib.patches import Patch
from scipy.stats import spearmanr, gaussian_kde
from common import *
setup()
AM = rjson('aftermath_summary.json'); A2 = rjson('aftermath_heights.json'); A1 = dict(T1_dh=A2['same_block']['dh'], T1_ci=A2['same_block']['ci'])
fig = plt.figure(figsize=(7.2, 5.6)); G = fig.add_gridspec(2, 1, height_ratios=[1.15, .95], hspace=.5)

# ---------------- row 1 ----------------
g1 = G[0].subgridspec(1, 2, width_ratios=[1.1, 1], wspace=.42)
ax = fig.add_subplot(g1[0, 0]); cats = [('rebuilt_taller', 'rebuilt, taller', PAL['navy']), ('rebuilt_similar', 'rebuilt, similar', PAL['steel']), ('empty_green', 'vegetated', PAL['sage']), ('empty_bare', 'bare ground', '#E4ECF0')]; y = 0
for key in ['All'] + REGIONS:
    for s in ('other', 'deprived'):
        left = 0
        for c, cl, col in cats: v = AM[key][s][c]; ax.barh(y, v, .82, left=left, color=col, edgecolor='white', lw=.4); left += v
        rb = AM[key][s]['rebuilt_taller'] + AM[key][s]['rebuilt_similar']; ax.text(1.015, y, f'{rb:.0%}', va='center', fontsize=5.6, color=PAL['navy'])
        ax.text(-.012, y, s, ha='right', va='center', fontsize=5.6, color=OTHER if s == 'other' else DEP); y += 1
    ax.text(-.22, y - 1.5, f'all {len(CITY)}\ncities' if key == 'All' else REG_SHORT[key], ha='right', va='center', fontsize=6, fontweight='bold' if key == 'All' else 'normal', color=REG_COL.get(key, PAL['ink']), linespacing=.95); y += .55
ax.text(1.015, -1.05, 'rebuilt', fontsize=5.6, color=PAL['navy'], va='center'); ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_ylim(y - .3, -.7); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(pct); ax.set_xlabel('state in 2023 of area removed 2018–22')
ax.legend(handles=[Patch(color=c[2], label=c[1]) for c in cats], loc='lower left', bbox_to_anchor=(-.38, 1.0), ncol=4, fontsize=5.6, handlelength=.9, columnspacing=.7, borderaxespad=.2)
ttl(ax, 'Removed land mostly stays empty', pad=16, x=-.36); lab(ax, 'a', -84, 17)

ac = pd.read_parquet(DER / 'heights.parquet'); ac = ac[(ac.dep >= 0) & ac.conf]; ax = fig.add_subplot(g1[0, 1]); xs = np.linspace(0, 30, 300)
rows = [(0, 'rem', 'other · removed', OTHER_L, OTHER), (0, 'new', 'other · new', OTHER, OTHER), (1, 'rem', 'informal · removed', DEP_L, DEP), (1, 'new', 'informal · new', DEP, DEP)]
for i, (s, kd, nm, fc_, ec) in enumerate(rows):
    h = ac[(ac.dep == s) & (ac.kind == kd)].h.values; h = h[np.isfinite(h) & (h > 0)]; h = h if len(h) < 20000 else np.random.default_rng(0).choice(h, 20000, replace=False)
    d = gaussian_kde(np.clip(h, 0, 40), bw_method=.12)(xs); d = d / d.max() * .9; base = -i * 1.0 - (.35 if i >= 2 else 0)
    ax.fill_between(xs, base, base + d, color=fc_, alpha=.75 if kd == 'new' else .9, lw=0); ax.plot(xs, base + d, color=ec, lw=.9)
    m = np.mean(h); ax.plot([m, m], [base, base + np.interp(m, xs, d)], color='white' if kd == 'new' else ec, lw=1); ax.text(m + .5, base + .45, f'mean {m:.1f} m', fontsize=5.8, color=ec, fontweight='bold')
    ax.text(29.5, base + .12, nm, ha='right', fontsize=6, color=ec)
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_xlim(0, 30); ax.set_xlabel('building height (m)'); ttl(ax, 'New buildings are taller than removed ones'); lab(ax, 'b', -10)

# ---------------- row 2 ----------------
g2 = G[1].subgridspec(1, 4, width_ratios=[1.1, .7, .85, 1.0], wspace=.75)
ax = fig.add_subplot(g2[0, 0]); items = [('all', 'citywide', PAL['navy']), ('other', 'other', OTHER), ('deprived', 'informal', DEP)]
for i, (k, lb_, col) in enumerate(items):
    r = A2[f'S1-confirmed|{k}|h']; ax.plot(r['ci'], [i, i], color=col, lw=2.6, alpha=.4, solid_capstyle='round'); ax.plot(r['diff'], i, 'o', color=col, ms=5.5, mec='white', mew=.6); ax.text(r['ci'][1] + .5, i, f"+{r['diff']:.1f} m", va='center', fontsize=6.4, color=col, fontweight='bold')
i = 3.35; ax.plot(A1['T1_ci'], [i, i], color=PAL['teal'], lw=2.6, alpha=.4, solid_capstyle='round'); ax.plot(A1['T1_dh'], i, 'D', color=PAL['teal'], ms=5, mec='white', mew=.6); ax.text(A1['T1_ci'][1] + .5, i, f"+{A1['T1_dh']:.1f} m", va='center', fontsize=6.4, color=PAL['teal'], fontweight='bold')
ax.axhline(2.68, color=PAL['grey'], lw=.4); ax.axvline(0, color=PAL['ink'], lw=.6); ax.set_yticks([0, 1, 2, 3.35]); ax.set_yticklabels(['all cells', 'other', 'informal', 'within the\nsame block'], fontsize=6.2); ax.set_ylim(3.9, -.6); ax.tick_params(axis='y', length=0)
ax.set_xlim(-1, 19); ax.set_xlabel('new − removed building height (m)'); grid(ax, 'x'); ax.text(.98, .03, f"radar check: +{A2['S1-confirmed|all|vv']['diff']:.2f} dB", transform=ax.transAxes, ha='right', fontsize=5.6, color=PAL['grey'])
ttl(ax, 'Height gain'); lab(ax, 'c', -44)

ax = fig.add_subplot(g2[0, 1]); RB = np.array(AM['rebuilt_by_year']['counts'])
for s, col, nm in ((0, OTHER, 'other'), (1, DEP, 'informal')):
    sh = RB[s, :3, 0] / RB[s, :3, 1]; xx_ = np.array([5, 4, 3]); ax.plot(xx_, sh, 'o-', color=col, lw=1.4, ms=4, mec='white', mew=.5); endlabel(ax, 5, sh[0], nm, col, dx=5)
ax.set_xticks([3, 4, 5]); ax.set_xlim(2.7, 6.3); ax.set_ylim(0, .12); ax.yaxis.set_major_formatter(pct); ax.set_xlabel('years since removal'); ax.set_ylabel('rebuilt by 2023'); grid(ax)
ttl(ax, 'Rebuilding is slow'); lab(ax, 'd', -34)

a = pd.read_csv(RES / 'aftermath_city.csv'); ax = fig.add_subplot(g2[0, 2])
for s, col, nm in ((0, OTHER, 'other'), (1, DEP, 'informal')):
    v = a[(a.stratum == s) & (a.rebuilt_taller + a.rebuilt_similar > 5)].dh_rebuilt_med
    ax.hist(v, bins=np.arange(-2, 13, 1), color=col, alpha=.65, edgecolor='white', lw=.5); ax.text(.97, .95 - .09 * s, f'{nm} +{v.median():.1f} m', transform=ax.transAxes, ha='right', va='top', fontsize=6, color=col)
ax.axvline(0, color=PAL['ink'], lw=.6); ax.set_xlabel('median gain where\nrebuilt in place (m)'); ax.set_ylabel('cities'); ax.set_ylim(0, 13.5); ttl(ax, 'Rebuilt sites'); lab(ax, 'e', -28)

# ---------------- row 3: city level ----------------
g3 = g2
CE = city_est(); CE['new_rate_pct_per_yr'] = 100 * CE.new_km2 / CE.built2016_km2 / 5
g = a.groupby(['city', 'region'])[['w_total', 'rebuilt_taller', 'rebuilt_similar', 'empty_bare', 'empty_green']].sum().reset_index(); g['reb'] = (g.rebuilt_taller + g.rebuilt_similar) / g.w_total; g['bare'] = g.empty_bare / g.w_total
g = g.merge(CE[['city', 'new_rate_pct_per_yr', 'pop_core']], on='city')
ax = fig.add_subplot(g3[0, 3])
for reg in REGIONS:
    v = g[g.region == reg]; ax.scatter(v.new_rate_pct_per_yr, v.reb, s=v.pop_core / 1e6 * 6 + 8, color=REG_COL[reg], alpha=.85, edgecolor='white', lw=.4, label=REG_SHORT[reg].replace('\n', ' '))
rho, p = spearmanr(g.new_rate_pct_per_yr, g.reb); x = np.log(g.new_rate_pct_per_yr); b = np.polyfit(x, g.reb, 1); xx = np.linspace(x.min(), x.max(), 50)
bs = np.array([np.polyval(np.polyfit(x.values[i], g.reb.values[i], 1), xx) for i in np.random.default_rng(1).integers(0, len(g), (500, len(g)))])
ax.fill_between(np.exp(xx), np.percentile(bs, 2.5, 0), np.percentile(bs, 97.5, 0), color=PAL['grey'], alpha=.18, lw=0); ax.plot(np.exp(xx), np.polyval(b, xx), color=PAL['ink'], lw=.9)
ax.set_xscale('log'); ax.set_xticks([.25, 1, 4]); ax.set_xticklabels(['0.25', '1', '4']); ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.set_ylim(0, .13); ax.yaxis.set_major_formatter(pct)
ax.set_xlabel('new construction, % built area / yr'); ax.set_ylabel('removed area rebuilt by 2023'); ax.text(.97, .95, f'Spearman ρ = {rho:.2f}\n(p = {p:.2f})', transform=ax.transAxes, fontsize=6.2, ha='right', va='top')
pass; ttl(ax, 'No link to city growth'); lab(ax, 'f', -32)

save(fig, 'Fig5')
