"""Figure 3. When informal settlements lose buildings, they lose them en bloc."""
import numpy as np, pandas as pd
from matplotlib.colors import ListedColormap, LinearSegmentedColormap
from matplotlib.patches import Patch, Rectangle
from pyproj import Transformer
from common import *
from rbeb.analysis import size_bin, alpha_hat
setup(); P = point(); CIt = ci()
EV = pd.read_parquet(DER / 'events_all.parquet'); EV = EV[EV.type >= 0]
SR = pd.read_csv(RES / 'recall_by_size.csv'); SR = SR[SR.bound == 'mid']
RS = {(z, t): SR[(SR.zone == z) & (SR.type == tn)].recall.values for z in SR.zone.unique() for t, tn in ((0, 'other'), (1, 'informal'))}


def wts(v):
    """event weight: posterior x expansion / size-dependent recall of its zone and type"""
    r = np.array([RS[(z, t)][b] for z, t, b in zip(v.zone, v.type, size_bin(v['size'].values))])
    return v.w_mid.values * v.expand.values / r


EV['wr'] = wts(EV); xs = np.unique(np.round(np.logspace(0, 2.7, 40))).astype(int); rng = np.random.default_rng(7)


def ccdf(v):
    x = v['size'].values.astype(float); w = v.wr.values
    return np.array([w[x >= t].sum() for t in xs]) / w.sum(), np.array([(w * x)[x >= t].sum() for t in xs]) / (w * x).sum()


CC = {}
for s_ in (0, 1):
    v = EV[EV.type == s_]; g = {c: d for c, d in v.groupby('city')}; cl = list(g); a, b = ccdf(v); A_, B_ = [], []
    for _ in range(300):
        p_, q_ = ccdf(pd.concat([g[c] for c in rng.choice(cl, len(cl))])); A_.append(p_); B_.append(q_)
    CC[str(s_)] = dict(n=a, n_lo=np.percentile(A_, 2.5, 0), n_hi=np.percentile(A_, 97.5, 0), a=b, a_lo=np.percentile(B_, 2.5, 0), a_hi=np.percentile(B_, 97.5, 0))
CC['xs'] = xs
PL = pd.read_csv(RES / 'powerlaw.csv')
fig = plt.figure(figsize=(7.2, 8.3)); G = fig.add_gridspec(3, 1, height_ratios=[.8, 1.0, 1.0], hspace=.5)

# ---------------- row 1: city maps and zooms ----------------
g1 = G[0].subgridspec(1, 4, wspace=.08); bg = LinearSegmentedColormap.from_list('g', ['#FFFFFF', '#CBD6DE'])
ZOOM = dict(nairobi=(36.868, 36.899, -1.327, -1.300, 'Mukuru road, 2021: a corridor'), cairo=(31.229, 31.249, 30.001, 30.0195, 'Fustat, 2020–22: en bloc'))
cm = ListedColormap(['#FFFFFF', '#DCE4EA', OTHER, DEP])
for k, (c, nm) in enumerate((('nairobi', 'Nairobi'), ('cairo', 'Cairo'))):
    e = events(c); cls, passed = e['cls'], e['passed']; n = int(np.sqrt(cls.size)); pl = label(c)
    z = obt(c); P17 = z['P'][1] >= 100; F17 = P17.reshape(n, 4, n, 4).mean((1, 3))
    rem = np.isin(cls, (3, 4)) & passed; kk = 16; m = n // kk; agg = lambda a: a.reshape(m, kk, m, kk).sum((1, 3)); cell = kk * 25 / 1000
    rd = agg((rem & (pl == 1)).reshape(n, n).astype(float)) * 625 / 1e4; ro = agg((rem & (pl == 0)).reshape(n, n).astype(float)) * 625 / 1e4
    ax = fig.add_subplot(g1[0, 2 * k]); ax.imshow(F17.reshape(m, kk, m, kk).mean((1, 3)), cmap=bg, vmin=0, vmax=.6, extent=(0, 20, 20, 0), interpolation='bilinear')
    yy, xx = (np.mgrid[0:m, 0:m] + .5) * cell
    for R_, col in ((ro, OTHER), (rd, DEP)):
        q = R_ > 0; ax.scatter(xx[q], yy[q], s=R_[q] * 11, color=col, alpha=.8, edgecolor='white', lw=.25)
    ax.set_xlim(0, 20); ax.set_ylim(20, 0); frame(ax); ax.plot([1, 6], [19, 19], color=PAL['ink'], lw=1.3); ax.text(3.5, 18.5, '5 km', ha='center', fontsize=5.6)
    ax.set_title(f'{nm}, removal 2018–22', fontsize=6.8, pad=3, loc='center'); lab(ax, 'ac'[k], -6, 4)
    lo0, lo1, la0, la1, zt = ZOOM[c]; tr = Transformer.from_crs(4326, int(z['epsg']), always_xy=True); (xa, ya), (xb, yb) = tr.transform(lo0, la0), tr.transform(lo1, la1)
    c0, c1 = int((xa - z['x0']) / 25), int((xb - z['x0']) / 25); r0, r1 = int((z['y0'] - yb) / 25), int((z['y0'] - ya) / 25)
    hw = max(c1 - c0, r1 - r0) // 2; cc_, rc_ = (c0 + c1) // 2, (r0 + r1) // 2; c0, c1, r0, r1 = cc_ - hw, cc_ + hw, rc_ - hw, rc_ + hw
    ax.add_patch(Rectangle((c0 * .025, r0 * .025), (c1 - c0) * .025, (r1 - r0) * .025, fill=False, ec=PAL['ink'], lw=.8))
    if k == 0:
        for v in (.5, 2, 5): ax.scatter([], [], s=v * 11, color=PAL['grey'], edgecolor='white', lw=.3, label=f'{v:g} ha')
        ax.scatter([], [], s=26, color=DEP, label='informal'); ax.scatter([], [], s=26, color=OTHER, label='other')
        ax.legend(loc='upper left', bbox_to_anchor=(-.02, -.01), ncol=5, fontsize=5.6, handletextpad=.05, columnspacing=.5)
    p17 = P17[r0 * 4:r1 * 4, c0 * 4:c1 * 4]; r4 = np.kron((np.isin(cls, (3, 4))).reshape(n, n)[r0:r1, c0:c1], np.ones((4, 4), bool)); l4 = np.kron(pl.reshape(n, n)[r0:r1, c0:c1], np.ones((4, 4), int))
    img = np.zeros(p17.shape, int); img[p17] = 1; img[p17 & r4 & (l4 == 0)] = 2; img[p17 & r4 & (l4 == 1)] = 3
    ax = fig.add_subplot(g1[0, 2 * k + 1]); ax.imshow(img, cmap=cm, vmin=0, vmax=3, interpolation='nearest', aspect='equal'); frame(ax, PAL['ink'], .8)
    ax.set_title(zt, fontsize=6.8, pad=3, loc='center'); lab(ax, 'bd'[k], -6, 4)
    px = 500 / 6.25; ax.plot([12, 12 + px], [img.shape[0] - 12] * 2, color=PAL['ink'], lw=1.2); ax.text(12 + px / 2, img.shape[0] - 22, '500 m', ha='center', fontsize=5.4, bbox=dict(fc='white', ec='none', pad=.5, alpha=.8))
    if k == 1: ax.legend(handles=[Patch(color=DEP, label='removed, deprived'), Patch(color=OTHER, label='removed, other'), Patch(color='#DCE4EA', label='buildings 2017')], loc='upper right', bbox_to_anchor=(1.02, -.01), ncol=3, fontsize=5.6, handlelength=.9, columnspacing=.7)

# ---------------- row 2: size distributions ----------------
g2 = G[1].subgridspec(1, 3, wspace=.5); ha = np.array(CC['xs']) * 625 / 1e4
ax = fig.add_subplot(g2[0, 0])
for s, col, lc, nm in ((0, OTHER, OTHER_L, 'other'), (1, DEP, DEP_L, 'deprived')):
    r = CC[str(s)]; ok = np.array(r['n']) > 0
    ax.fill_between(ha[ok], np.maximum(np.array(r['n_lo'])[ok], 1e-6), np.array(r['n_hi'])[ok], color=lc, alpha=.45, lw=0); ax.plot(ha[ok], np.array(r['n'])[ok], color=col, lw=1.5)
    a = PL[(PL.recall_corrected) & (PL.xmin == 4)].iloc[0][f"alpha_{'inf' if s else 'oth'}"]; ax.text(.97, .93 - .09 * (1 - s), f'{nm}, α = {a:.1f}', color=col, fontsize=6.3, transform=ax.transAxes, ha='right')
ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlim(.05, 60); ax.set_ylim(1e-5, 1.5); ax.set_xticks([.1, 1, 10]); ax.set_xticklabels(['0.1', '1', '10'])
ax.set_xlabel('removal event size (ha)'); ax.set_ylabel('share of events ≥ size'); grid(ax); ttl(ax, 'Event-size distributions'); lab(ax, 'e', -34)

ax = fig.add_subplot(g2[0, 1])
for s, col, lc, nm in ((0, OTHER, OTHER_L, 'other'), (1, DEP, DEP_L, 'deprived')):
    r = CC[str(s)]; ax.fill_between(ha, r['a_lo'], r['a_hi'], color=lc, alpha=.45, lw=0); ax.plot(ha, r['a'], color=col, lw=1.5)
    v1 = np.interp(1, ha, r['a']); ax.plot(1, v1, 'o', color=col, ms=4.5, mec='white', mew=.6, zorder=4); ax.annotate(f'{v1:.0%}', (1, v1), xytext=(6, 4), textcoords='offset points', color=col, fontsize=6.6, fontweight='bold')
ax.axvline(1, color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_xscale('log'); ax.set_xlim(.06, 40); ax.set_xticks([.1, 1, 10]); ax.set_xticklabels(['0.1', '1', '10']); ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(pct)
ax.set_xlabel('event size (ha)'); ax.set_ylabel('removed area in events ≥ size'); grid(ax); ax.text(.97, .93, 'deprived', color=DEP, fontsize=6.3, transform=ax.transAxes, ha='right'); ax.text(.97, .85, 'other', color=OTHER, fontsize=6.3, transform=ax.transAxes, ha='right')
ttl(ax, 'Where the removed area sits'); lab(ax, 'f', -34)

ax = fig.add_subplot(g2[0, 2])
for k, xm in enumerate((2, 4, 8)):
    for corr, mk, off in ((False, 'o', -.14), (True, 's', .14)):
        r = PL[(PL.recall_corrected == corr) & (PL.xmin == xm)].iloc[0]
        for s, t_, col in ((0, 'oth', OTHER), (1, 'inf', DEP)):
            xx_ = k + off + (s - .5) * .1; ax.plot([xx_, xx_], [r[f'alpha_{t_}_lo'], r[f'alpha_{t_}_hi']], color=col, lw=1.8, alpha=.4, solid_capstyle='round')
            ax.plot(xx_, r[f'alpha_{t_}'], mk, color=col, ms=3.8, mew=.7, mfc=col if corr else 'white', mec=col if not corr else 'white')
ax.axhline(2, color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.text(2.45, 1.97, 'α = 2', fontsize=5.8, color=PAL['grey'], ha='right', va='top')
ax.plot([], [], 'o', color=PAL['ink'], mfc='white', ms=3.5, label='raw'); ax.plot([], [], 's', color=PAL['ink'], ms=3.5, label='recall-corrected')
ax.set_xticks(range(3)); ax.set_xticklabels(['0.125', '0.25', '0.5']); ax.set_xlabel('lower cut-off (ha)'); ax.set_ylabel('tail exponent α'); ax.set_ylim(1.75, 3.6); ax.set_xlim(-.5, 2.5)
ax.legend(loc='lower left', bbox_to_anchor=(-.02, 1.0), fontsize=5.8, handletextpad=.1, borderaxespad=.2, ncol=2, columnspacing=.6); ttl(ax, 'Tail exponent depends on the cut-off', pad=16); lab(ax, 'g', -32, 17)

# ---------------- row 3: shape, regions, cities ----------------
g3 = G[2].subgridspec(1, 3, wspace=.5, width_ratios=[1.05, 1, 1]); AM = rjson('aftermath_summary.json')
ax = fig.add_subplot(g3[0, 0]); cats = [('geom_corridor', 'corridor', PAL['navy']), ('geom_areal', 'areal, ≥ 1 ha', PAL['steel']), ('geom_small', 'small, scattered', PAL['sky'])]; y = 0; yt, yl = [], []
for reg in ['All'] + REGIONS:
    for s in ('other', 'deprived'):
        left = 0
        for c_, nm, col in cats:
            v = AM[reg][s][c_]; ax.barh(y, v, .82, left=left, color=col, edgecolor='white', lw=.4)
            if c_ == 'geom_corridor' and reg == 'All': ax.text(v + .015, y, f'{v:.0%}', va='center', fontsize=5.6, color='white' if v < .0 else PAL['ink'])
            left += v
        ax.text(-.015, y, s, ha='right', va='center', fontsize=5.4, color=OTHER if s == 'other' else DEP); y += 1
    ax.text(-.27, y - 1.5, 'all' if reg == 'All' else REG_SHORT[reg], ha='right', va='center', fontsize=5.8, fontweight='bold' if reg == 'All' else 'normal', color=REG_COL.get(reg, PAL['ink']), linespacing=.95); y += .55
ax.set_yticks([]); ax.spines['left'].set_visible(False); ax.set_ylim(y - .3, -.7); ax.set_xlim(0, 1); ax.xaxis.set_major_formatter(pct); ax.set_xlabel('share of removed area')
ax.legend(handles=[Patch(color=c_[2], label=c_[1]) for c_ in cats], loc='lower left', bbox_to_anchor=(-.5, 1.0), ncol=3, fontsize=5.6, handlelength=.9, columnspacing=.7, borderaxespad=.2)
ttl(ax, 'Shape of removed patches', pad=16, x=-.48); lab(ax, 'h', -62, 17)

ax = fig.add_subplot(g3[0, 1]); kk = ['lt1ha', '1to5ha', 'ge5ha']; xl = ['< 1 ha', '1–5 ha', '≥ 5 ha']
for i, k in enumerate(kk):
    for s, t_, col in ((0, 'oth', OTHER), (1, 'inf', DEP)):
        m = f'whole|cellrate_ha_per_1000ha_yr_{t_}_{k}_mid'; v = P[m]; lo, hi = CIt.loc[m, 'ci_lo'], CIt.loc[m, 'ci_hi']
        xx_ = i + (s - .5) * .38; ax.bar(xx_, v, .36, color=col, alpha=.9); ax.plot([xx_, xx_], [lo, hi], color=PAL['ink'], lw=.7)
    r = P[f'whole|cellRR_{k}_mid']; ax.text(i, 3.2, f'×{r:.2f}', ha='center', fontsize=6.2, fontweight='bold', color=DEP if r > 1 else PAL['ink'])
ax.set_yscale('log'); ax.set_ylim(.01, 6); ax.set_xticks(range(3)); ax.set_xticklabels(xl); ax.set_xlabel('removal event size'); ax.set_ylabel('area removed, ha per 1,000 ha\nof built area per year'); grid(ax)
ax.legend(handles=[Patch(color=OTHER, label='other'), Patch(color=DEP, label='informal')], loc='lower left', fontsize=5.8, handlelength=.9)
ax.text(.98, .02, 'numbers: informal / other', transform=ax.transAxes, ha='right', fontsize=5.4, color=PAL['grey'])
ttl(ax, 'The gap closes with event size'); lab(ax, 'i', -40)

PA = pd.read_csv(RES / 'powerlaw_by_city.csv')
W7 = PA.pivot(index='city', columns='stratum', values='alpha').dropna(); W7['region'] = W7.index.map(REGION_OF); ne = PA.pivot(index='city', columns='stratum', values='n_eff').reindex(W7.index).min(1)
ax = fig.add_subplot(g3[0, 2]); lim = (1.7, 3.5); ax.fill_between(lim, lim, [lim[0]] * 2, color=PAL['light'], lw=0, zorder=0); ax.plot(lim, lim, color=PAL['grey'], lw=.7, ls=(0, (3, 2)))
ax.scatter(W7[0], W7[1], s=np.clip(ne / 25, 8, 60), color=[REG_COL[r] for r in W7.region], edgecolor='white', lw=.4, zorder=3, alpha=.9)
ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal'); ax.set_xlabel('α, other'); ax.set_ylabel('α, informal')
ax.text(.04, .96, f'deprived heavier-tailed\nin {(W7[1] < W7[0]).mean():.0%} of {len(W7)} cities', transform=ax.transAxes, ha='left', va='top', fontsize=6)
ttl(ax, 'City by city'); lab(ax, 'j', -32)
save(fig, 'Fig3')
