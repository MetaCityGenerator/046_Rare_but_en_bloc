"""Supplementary Figs. 1-6."""
import sys
import numpy as np, pandas as pd
from matplotlib.colors import ListedColormap, LinearSegmentedColormap, LogNorm
from matplotlib.collections import LineCollection
from pyproj import Transformer
from common import *
setup()
def save_s(fig, n): save(fig, f'S{n}')
which = sys.argv[1:] or ['1', '2', '3', '4', '5', '6']
cities = list(CITY.slug); REG = REGION_OF

# ======== S1: documented clearances ========
if '1' in which:
    EV = [('nairobi', 'Mukuru kwa Njenga, Nairobi (2021)', 36.872, 36.895, -1.322, -1.305), ('nairobi', 'Kibera, Nairobi (2018)', 36.775, 36.800, -1.320, -1.305),
          ('cairo', 'Maspero Triangle, Cairo (2018)', 31.229, 31.238, 30.049, 30.058), ('cairo', 'Fustat / Batn al-Baqara, Cairo (2020-22)', 31.232, 31.246, 29.998, 30.022),
          ('abidjan', 'Boribana, Abidjan (2020-21)', -4.075, -4.060, 5.328, 5.342),
          ('bangkok', 'Benjakitti Park, Bangkok (formal control)', 100.549, 100.561, 13.724, 13.736)]
    ev = pd.read_csv(RES / 'documented_clearances.csv').rename(columns={'csmd_informal': 'csmd_deprived', 'pre_informal': 'pre_deprived'})
    fig, axs = plt.subplots(2, 3, figsize=(6.0, 4.4)); cm = ListedColormap(['#FFFFFF', PAL['steel'], PAL['ink'], PAL['green']])
    for k, (c, nm, lo0, lo1, la0, la1) in enumerate(EV):
        z = obt(c); tr = Transformer.from_crs(4326, int(z['epsg']), always_xy=True)
        mx, my = (lo1 - lo0) * .25, (la1 - la0) * .25
        (xa, ya), (xb, yb) = tr.transform(lo0 - mx, la0 - my), tr.transform(lo1 + mx, la1 + my)
        r0, r1 = max(int((z['y0'] - yb) / 6.25), 0), int((z['y0'] - ya) / 6.25); c0, c1 = max(int((xa - z['x0']) / 6.25), 0), int((xb - z['x0']) / 6.25)
        P = z['P'][:, r0:r1, c0:c1] >= 100; before, after = P[0:2].mean(0) > .5, P[7] > 0
        img = np.zeros(before.shape, int); img[before & after] = 1; img[after & ~before] = 2; img[before & ~after] = 3
        ax = axs.flat[k]; ax.imshow(img, cmap=cm, vmin=0, vmax=3, interpolation='nearest'); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(True); s.set_color(PAL['grey']); s.set_linewidth(.4)
        r = ev.iloc[k]; assert r.city == c; ax.set_title(nm, fontsize=5.8, pad=2, loc='left')
        ax.text(.02, .02, f"after {r.csmd_deprived:.0%} · before {r.pre_deprived:.0%}", transform=ax.transAxes, fontsize=5.2, bbox=dict(fc='white', ec='none', alpha=.85, pad=.8))
        px = 500 / 6.25; ax.plot([img.shape[1] * .95 - px, img.shape[1] * .95], [img.shape[0] * .93] * 2, color=PAL['ink'], lw=1.2)
        ax.text(img.shape[1] * .95 - px / 2, img.shape[0] * .9, '500 m', ha='center', fontsize=5)
    for col, l in ((PAL['steel'], 'built 2016-17 and 2023'), (PAL['green'], 'removed by 2023'), (PAL['ink'], 'new by 2023')):
        axs.flat[0].scatter([], [], marker='s', s=14, color=col, label=l)
    fig.legend(*axs.flat[0].get_legend_handles_labels(), loc='lower center', ncol=3, fontsize=6, bbox_to_anchor=(.5, -.02)); fig.subplots_adjust(wspace=.06, hspace=.22)
    save_s(fig, 1)

# ======== S2: 50-city removal maps ========
if '2' in which:
    CL = sorted(cities, key=lambda c: (REGIONS.index(REG[c]), c)); nr, nc = 7, 8
    fig, axs = plt.subplots(nr, nc, figsize=(7.2, 6.9)); bg = LinearSegmentedColormap.from_list('g', ['#FFFFFF', '#C9D5DD'])
    for k, c in enumerate(CL):
        e = events(c); cls, passed = e['cls'], e['passed']; n = int(np.sqrt(cls.size)); pl = label(c)
        k40 = 40; m = n // k40; agg = lambda a: a.reshape(m, k40, m, k40).sum((1, 3))
        rem = (np.isin(cls, (3, 4)) & passed).reshape(n, n); built = np.isin(cls, (1, 3, 4, 5, 9)).reshape(n, n)
        rd = agg((rem & (pl.reshape(n, n) == 1)).astype(float)) * 625 / 1e4; ro = agg((rem & (pl.reshape(n, n) == 0)).astype(float)) * 625 / 1e4
        ax = axs.flat[k]; ax.imshow(agg(built.astype(float)) / k40 ** 2, cmap=bg, vmin=0, vmax=.7, extent=(0, 20, 20, 0))
        yy, xx = np.mgrid[0:m, 0:m] + .5
        for R_, col in ((ro, OTHER), (rd, DEP)):
            q = R_ > 0; ax.scatter(xx[q], yy[q], s=R_[q] * 1.6, color=col, alpha=.75, lw=0)
        ax.set_xlim(0, 20); ax.set_ylim(20, 0); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_visible(True); s.set_color(REG_COL[REG[c]]); s.set_linewidth(.8)
        ax.set_title(nice(c), fontsize=5.2, pad=1.5, color=REG_COL[REG[c]])
    for ax in axs.flat[len(CL):]: ax.axis('off')
    ax = axs.flat[len(CL)]
    for v in (1, 5, 20): ax.scatter([], [], s=v * 1.6, color=PAL['grey'], label=f'{v} ha')
    ax.scatter([], [], s=12, color=DEP, label='informal'); ax.scatter([], [], s=12, color=OTHER, label='other')
    ax.legend(loc='center left', fontsize=5.2, title='confirmed removal\nper km², 2018-22', title_fontsize=5.2, frameon=False, bbox_to_anchor=(-.1, .5))
    fig.subplots_adjust(wspace=.08, hspace=.25); save_s(fig, 2)

# ======== S3: event-aligned sensor composites, 50 cities ========
if '3' in which:
    cache = DER / 'aligned_sensors.npz'
    if not cache.exists():
        out = {}
        for c in cities:
            e = events(c); cls, yr = e['cls'], e['yr']; n = int(np.sqrt(cls.size))
            z = obt(c); F = (z['P'].astype(np.float32) / 200).reshape(8, n, 4, n, 4).mean((2, 4)).reshape(8, -1)
            VV = np.load(city_dir(c) / 's1.npz')['VV'].reshape(8, -1).astype(np.float32); R = np.load(city_dir(c) / 's2.npz')['R'].reshape(8, 4, -1)
            S2 = ((R[:, 2] + R[:, 3]) / 2 / 1e4).astype(np.float32)
            idx = np.where(np.isin(cls, (3, 4)) & (yr >= 2018) & (yr <= 2022))[0]
            if len(idx) > 4000: idx = np.random.default_rng(0).choice(idx, 4000, replace=False)
            res = np.full((3, 7), np.nan)
            for j, X in enumerate((F, VV, S2)):
                X = X[:, idx]
                lag = np.arange(8)[:, None] + 2016 - yr[idx][None, :]
                pre = np.where(lag < 0, X, np.nan); X = X - np.nanmedian(pre, 0)[None]
                for L in range(-3, 4): res[j, L + 3] = np.nanmedian(np.where(lag == L, X, np.nan))
            out[c] = res
        np.savez(cache, **out)
    A = np.load(cache); CL = sorted(cities, key=lambda c: (REGIONS.index(REG[c]), c))
    fig, axs = plt.subplots(7, 8, figsize=(7.2, 7.0), sharex=True)
    lags = np.arange(-3, 4)
    for k, c in enumerate(CL):
        ax = axs.flat[k]; r = A[c]; ax2 = ax.twinx()
        ax.plot(lags, r[0], color=PAL['green'], lw=1.1); ax2.plot(lags, r[1], color=PAL['navy'], lw=1.0); ax2.plot(lags, r[2] * 50, color=PAL['steel'], lw=.8, ls=(0, (2, 1)))
        ax.set_ylim(-.6, .2); ax2.set_ylim(-6, 2); ax.axvline(0, color=PAL['grey'], lw=.4); ax.axhline(0, color=PAL['light'], lw=.4)
        ax.set_yticks([]); ax2.set_yticks([]); ax2.spines['right'].set_visible(False); ax.set_xticks([-3, 0, 3]); ax.tick_params(labelsize=4.5, length=1.5, pad=1)
        ax.set_title(nice(c), fontsize=5, pad=1.5, color=REG_COL[REG[c]])
    for ax in axs.flat[len(CL):]: ax.axis('off')
    ax = axs.flat[len(CL)]
    ax.plot([], [], color=PAL['green'], label='building coverage F\n(axis −0.6…0.2)'); ax.plot([], [], color=PAL['navy'], label='S1 VV, dB\n(axis −6…2)'); ax.plot([], [], color=PAL['steel'], ls=(0, (2, 1)), label='S2 NIR+SWIR ×50')
    ax.legend(loc='center left', fontsize=4.8, frameon=False, bbox_to_anchor=(-.1, .5), title='change vs pre-removal\nyears since removal', title_fontsize=4.8)
    fig.subplots_adjust(wspace=.1, hspace=.35); save_s(fig, 3)

# ======== S4: failed 3-state estimator ========
if '4' in which:
    SR = rjson('cycles_cells_synthetic.json'); B = SR['B']
    fig, axs = plt.subplots(1, len(SR['results']), figsize=(7.2, 2.6), sharey=True)
    axs = np.atleast_1d(axs)
    for ax, (c, r) in zip(axs, SR['results'].items()):
        keys = [('S0', 'S0: reversible', 0), ('S1', 'S1: mixed reversible', 0)] + [(f'S2_{a}', f'S2: A = {a}', float(a)) for a in ('-2', '-1', '-0.5', '0.5', '1', '2')]
        for i, (k, lb_, t) in enumerate(keys):
            v = np.array(r[k], float); v = v[np.isfinite(v)]
            b = ax.boxplot(v, positions=[i], widths=.6, orientation='horizontal', patch_artist=True, showfliers=False, medianprops=dict(color='white'))
            for p in b['boxes']: p.set_facecolor(PAL['steel']); p.set_edgecolor(PAL['steel'])
            for w in b['whiskers'] + b['caps']: w.set_color(PAL['steel'])
            ax.plot(t, i, 'D', color=PAL['ink'], ms=3)
        ax.axvspan(-B, B, color=PAL['light'], zorder=0); ax.axvline(0, color=PAL['ink'], lw=.5)
        ax.set_yticks(range(len(keys))); ax.set_yticklabels([k[1] for k in keys], fontsize=6); ax.invert_yaxis()
        ax.set_xlabel('estimated cycle affinity Â'); ax.set_title(f'{nice(c)} residuals', pad=4)
    axs[0].text(.02, -.32, f'shaded: bias envelope B = ±{B:.2f}; diamonds: true A.', transform=axs[0].transAxes, fontsize=5.6, color=PAL['grey'])
    save_s(fig, 4)

# ======== S5: circulation index, drift correction and selection ========
if '5' in which:
    CY = rjson('cycles_blocks.json'); L1 = CY['without_correction']; L2 = CY['with_correction']; LR = CY['selection']
    fig = plt.figure(figsize=(7.2, 3.6)); gs = fig.add_gridspec(1, 2, wspace=1.15, width_ratios=[.8, 1.3])
    ax = fig.add_subplot(gs[0, 0]); rows = [('noise reference', 'noise_reference', None), ('synthetic null', 'synthetic', 'a')]
    for i, (nm, k, sub) in enumerate(rows):
        for j, (L, col, lb) in enumerate(((L1, PAL['grey'], 'without drift correction'), (L2, PAL['teal'], 'with drift correction'))):
            r = L[k] if sub is None else L[k][sub]; yy = i + (j - .5) * .3
            ax.plot(r['ci'], [yy, yy], color=col, lw=2, alpha=.45); ax.plot(r['C'], yy, 'o', color=col, ms=4.5, label=lb if i == 0 else None)
    ax.axvline(0, color=PAL['ink'], lw=.6); ax.set_yticks([0, 1]); ax.set_yticklabels([r[0] for r in rows]); ax.invert_yaxis(); ax.set_ylim(1.6, -.6)
    ax.set_xlabel('circulation index C'); ax.legend(fontsize=5.6, loc='center right'); ax.set_title('Common drift biases C', pad=4); tag(ax, 'a', -.6)
    ax = fig.add_subplot(gs[0, 1]); keys = [k for k in LR if k.startswith('6|')]
    for i, k in enumerate(keys):
        for j, T in enumerate(('6', '8')):
            r = LR[f'{T}|{k[2:]}']; yy = i + (j - .5) * .3; col = PAL['navy'] if T == '6' else PAL['steel']
            ax.plot(r['ci'], [yy, yy], color=col, lw=1.8, alpha=.45); ax.plot(r['C'], yy, 'o', color=col, ms=3.6, label=('2016-21' if T == '6' else '2016-23') if i == 0 else None)
    ax.axvline(0, color=PAL['ink'], lw=.6); ax.set_yticks(range(len(keys))); ax.set_yticklabels([k[2:].replace('removal in building maps, none confirmed by radar', 'removal in building maps,\nnone confirmed by radar').replace('>=', '≥').replace('dF < -0.02', 'ΔF < −0.02') for k in keys], fontsize=5.8); ax.invert_yaxis()
    ax.set_xlabel('circulation index C'); ax.legend(fontsize=5.6, loc='lower left'); ax.set_title('Selecting blocks on removal\nmakes C negative', pad=4); tag(ax, 'b', -.62)
    save_s(fig, 5)

# ======== S6: block trajectories ========
if '6' in which:
    PP = None; FL = np.load(DER / 'flow.npz'); B = pd.read_parquet(DER / 'blocks.parquet'); CY = rjson('cycles_blocks.json'); L = CY['with_correction']
    L['noise_reference'] = L['noise_reference']; T = np.load(DER / 'traj.npz'); A1s = dict(T4_C=CY.get('symmetric_selection', {}).get('C', np.nan), T4_ci=CY.get('symmetric_selection', {}).get('ci', [np.nan, np.nan]))
    fig = plt.figure(figsize=(7.2, 8.0)); G = fig.add_gridspec(3, 1, height_ratios=[1.12, .95, 1.0], hspace=.5)
    fe, ve = FL['fe'], FL['ve']; fc_, vc = (fe[:-1] + fe[1:]) / 2, (ve[:-1] + ve[1:]) / 2

    # ---------------- row 1: flow fields + trajectories ----------------
    g1 = G[0].subgridspec(1, 3, wspace=.34)
    for k, (key, cmap, col, tt, nmin) in enumerate((('all', HEAT, PAL['navy'], 'All blocks drift denser and taller', 150), ('rem', GRN, '#24613F', 'Blocks with removal drift back', 12))):
        U, V, N, _ = FL[key]; ok = N >= nmin; u = np.where(ok, U / np.maximum(N, 1), np.nan); v = np.where(ok, V / np.maximum(N, 1), np.nan)
        ax = fig.add_subplot(g1[0, k]); im = ax.pcolormesh(fe, ve, np.where(N > 0, N, np.nan), cmap=cmap, norm=LogNorm(max(nmin / 3, 1), N.max()), edgecolors='white', linewidth=.5)
        for hh in (3, 6, 12): f = np.array([0, min(.6, 4.2 / hh)]); ax.plot(f, f * hh, color='white', lw=.7, ls=(0, (2, 2))); ax.text(f[1] - .012, f[1] * hh - .08, f'{hh} m', fontsize=5.4, color=PAL['ink'], ha='right', va='top')
        sp = np.hypot(u / .6, v / 4.2); sc = np.nanpercentile(sp, 90)
        X, Y = np.meshgrid(fc_, vc); ax.quiver(X, Y, u / .6 / sc, v / 4.2 / sc, color=PAL['ink'], angles='xy', scale_units='width', scale=13, width=.007, headwidth=3.6, headlength=4, pivot='mid')
        ax.set_xlim(0, .6); ax.set_ylim(0, 4.2); ax.set_xlabel('building coverage F'); ax.set_xticks([0, .2, .4, .6])
        if k == 0: ax.set_ylabel('built volume per ground area V (m)')
        cax = ax.inset_axes([.56, .1, .4, .035]); cb = fig.colorbar(im, cax=cax, orientation='horizontal'); cb.outline.set_visible(False); cax.tick_params(labelsize=5.2, length=1.5, pad=1); cax.minorticks_off(); cax.set_title('block-years', fontsize=5.6, pad=2); ttl(ax, tt); lab(ax, 'ab'[k], -30 if k == 0 else -18)
    ax = fig.add_subplot(g1[0, 2]); rng = np.random.default_rng(3)
    for hh in (3, 6, 12): f = np.array([0, min(.55, 3.4 / hh)]); ax.plot(f, f * hh, color=PAL['grey'], lw=.5, ls=(0, (2, 2)), zorder=0)
    from matplotlib.collections import LineCollection
    for key, col, lc, nm, o16, o23 in (('grow', PAL['blue'], PAL['sky'], 'growing', (6, -7), (5, -3)), ('rem', DEP, DEP_L, 'with removal', (4, 4), (-22, -9))):
        Xs = T[key]; Xs = Xs[np.isfinite(Xs).all((1, 2))]; Xs = Xs[(Xs[:, :, 0] > .02).all(1)]
        ax.add_collection(LineCollection(Xs[rng.choice(len(Xs), 60, replace=False)], colors=lc, lw=.4, alpha=.55, zorder=1))
        m = np.median(Xs, 0); ax.plot(m[:, 0], m[:, 1], '-', color=col, lw=1.8, zorder=3); ax.scatter(m[:, 0], m[:, 1], s=np.linspace(4, 20, 8), color=col, zorder=4, edgecolor='white', lw=.4)
        ax.annotate('2016', m[0], xytext=o16, textcoords='offset points', fontsize=5.8, color=col, fontweight='bold'); ax.annotate('2023', m[-1], xytext=o23, textcoords='offset points', fontsize=5.8, color=col, fontweight='bold')
        ax.text(.97, .12 - .08 * (key == 'rem'), f'{nm} (n = {len(Xs):,})', transform=ax.transAxes, ha='right', fontsize=6, color=col)
    ax.set_xlim(0, .55); ax.set_ylim(0, 3.4); ax.set_xlabel('building coverage F'); ttl(ax, 'Median block trajectories'); lab(ax, 'c', -18)

    # ---------------- row 2: signed area, validation, C ----------------
    g2 = G[1].subgridspec(1, 4, width_ratios=[1, .78, .62, 1.0], wspace=.45)
    ax = fig.add_subplot(g2[0, 0]); bins = np.linspace(-1, 1, 41); ch = B[B.half == 0]; ref = B[B.half > 0]
    for d, col, nm, fill in ((ref, PAL['grey'], 'stable (noise)', False), (ch, PAL['navy'], 'changing', True)):
        r = (d.A / d.D.replace(0, np.nan)).dropna(); h, _ = np.histogram(r, bins, density=True)
        if fill: ax.fill_between(bins[:-1], h, step='post', color=PAL['steel'], alpha=.5, lw=0)
        ax.step(bins[:-1], h, where='post', color=col, lw=1.1 if fill else .9, ls='-' if fill else (0, (3, 1.5)), label=nm)
    ax.axvline(0, color=PAL['ink'], lw=.5); ax.set_xlim(-1, 1); ax.set_xlabel('signed area / total area, per block'); ax.set_ylabel('density'); ax.set_yticks([])
    ax.text(.03, .93, '← clockwise', transform=ax.transAxes, fontsize=5.6, color=PAL['grey'], va='top'); ax.text(.97, .93, 'anticlockwise →', transform=ax.transAxes, fontsize=5.6, color=PAL['grey'], va='top', ha='right')
    ax.legend(loc='upper center', bbox_to_anchor=(.5, .86), fontsize=5.8, handlelength=1.4); ax.text(.5, .1, f"{L['all changing blocks']['share_pos']:.0%} anticlockwise", transform=ax.transAxes, ha='center', fontsize=6.2, color=PAL['navy']); ttl(ax, 'Loop direction is symmetric'); lab(ax, 'd', -14)

    SY = L['synthetic']; ax = fig.add_subplot(g2[0, 1]); lim = (-.22, .16); ax.plot(lim, lim, color=PAL['grey'], lw=.7, ls=(0, (3, 2)))
    for nm, t, e_, off in (('positive\nloop', SY['b']['true'], SY['b']['est'], (-28, -20)), ('negative\nloop', SY['c']['true'], SY['c']['est'], (8, -4))):
        ax.scatter(t, e_, s=42, color=PAL['teal'], edgecolor='white', lw=.6, zorder=3); ax.annotate(nm, (t, e_), xytext=off, textcoords='offset points', fontsize=6, color=PAL['teal'])
    ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect('equal'); ax.set_xticks([-.2, -.1, 0, .1]); ax.set_yticks([-.2, -.1, 0, .1]); ax.set_xlabel('injected signed area'); ax.set_ylabel('recovered'); grid(ax)
    ax.text(.04, .95, f"null: C = {SY['a']['C']:+.2f}", transform=ax.transAxes, va='top', fontsize=5.8, color=PAL['grey']); ttl(ax, 'Injected loops recovered'); lab(ax, 'e', -34)

    ax = fig.add_subplot(g2[0, 3])
    rows = [('stable blocks (noise reference)', L['noise_reference'], PAL['grey'], False), ('all changing blocks', L['all changing blocks'], PAL['navy'], False), ('other', L['other'], OTHER, False), ('informal', L['informal'], DEP, False),
            ('growing, no removal', L['growing blocks'], PAL['steel'], False), ('with removal, selected on removal', L['blocks with confirmed removal'], PAL['grey'], True), ('with removal, symmetric selection', dict(C=A1s['T4_C'], ci=A1s['T4_ci']), PAL['teal'], False)]
    ax.axvspan(*L['noise_reference']['ci'], color=PAL['light'], zorder=0, lw=0); ax.axvline(0, color=PAL['ink'], lw=.6)
    for i, (lb_, r, col, hollow) in enumerate(rows):
        ax.plot(r['ci'], [i, i], color=col, lw=2.4, alpha=.4, solid_capstyle='round'); ax.plot(r['C'], i, 'o', color=col, ms=5.2, mec=col if hollow else 'white', mfc='white' if hollow else col, mew=.8)
        ax.text(.215, i, f"{r['C']:+.2f}", va='center', fontsize=6, color=col)
    ax.axhline(4.5, color=PAL['grey'], lw=.4); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows], fontsize=6); ax.tick_params(axis='y', length=0); ax.set_ylim(6.6, -.6); ax.set_xlim(-.36, .2)
    ax.set_xlabel('circulation index C'); ttl(ax, 'No net circulation'); lab(ax, 'f', -128)

    # ---------------- row 3: by city and region ----------------
    g3 = G[2].subgridspec(1, 2, width_ratios=[3.2, 1], wspace=.3)
    pc = ch.groupby(['city', 'region'])[['A', 'D']].sum().assign(C=lambda d: d.A / d.D.clip(lower=1e-12)).reset_index()
    ax = fig.add_subplot(g3[0, 0]); x0 = 0; tk, lb = [], []; ax.axhspan(*L['noise_reference']['ci'], color=PAL['light'], lw=0, zorder=0)
    for reg in REGIONS:
        v = pc[pc.region == reg].sort_values('C'); xs = np.arange(len(v)) + x0; ax.vlines(xs, 0, v.C, color=REG_COL[reg], lw=1.1, alpha=.45); ax.scatter(xs, v.C, s=15, color=REG_COL[reg], zorder=3, edgecolor='white', lw=.4)
        ax.text(x0 + len(v) / 2 - .5, .5, REG_SHORT[reg], ha='center', va='center', fontsize=5.8, color=REG_COL[reg], fontweight='bold', linespacing=.95); tk += list(xs); lb += [nice(c) for c in v.city]; x0 += len(v) + 1
    ax.axhline(0, color=PAL['ink'], lw=.6); ax.set_xticks(tk); ax.set_xticklabels(lb, rotation=90, fontsize=4.6); ax.tick_params(axis='x', length=0, pad=1); ax.set_xlim(-1, x0 - .5); ax.set_ylim(-.6, .6)
    ax.set_ylabel('circulation index C'); ttl(ax, f'City by city: mixed signs ({(pc.C > 0).mean():.0%} positive)'); lab(ax, 'g', -34)
    ax = fig.add_subplot(g3[0, 1]); ax.axvspan(*L['noise_reference']['ci'], color=PAL['light'], zorder=0, lw=0); ax.axvline(0, color=PAL['ink'], lw=.6)
    for i, reg in enumerate(REGIONS):
        r = L[f'region: {reg}']; ax.plot(r['ci'], [i, i], color=REG_COL[reg], lw=2.4, alpha=.4, solid_capstyle='round'); ax.plot(r['C'], i, 'o', color=REG_COL[reg], ms=5.2, mec='white', mew=.6)
    ax.set_yticks(range(5)); ax.set_yticklabels([REG_SHORT[r] for r in REGIONS], fontsize=5.8); ax.set_ylim(4.6, -.6); ax.tick_params(axis='y', length=0); ax.set_xlim(-.22, .16); ax.set_xlabel('circulation index C')
    for t, r in zip(ax.get_yticklabels(), REGIONS): t.set_color(REG_COL[r])
    ttl(ax, 'By region'); lab(ax, 'h', -46)
    save_s(fig, 6)
