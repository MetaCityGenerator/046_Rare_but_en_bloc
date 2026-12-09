"""Extended Data Figs. 2-10 (Extended Data Fig. 1, the analysis framework, is ed1_framework.py)."""
import json
import numpy as np, pandas as pd
from common import *
from rbeb.analysis import cell_weights
setup()
CE = city_est(); CE['region'] = CE.city.map(REGION_OF)
def save_ed(fig, n): save(fig, f'ED{n}')
def regdot(ax, df, col, lo=None, hi=None, sort=True, ylab=None, fmt=None):
    x0 = 0; ticks, labs = [], []
    for reg in REGIONS:
        v = df[df.region == reg]; v = v.sort_values(col, ascending=False) if sort else v; xs = np.arange(len(v)) + x0
        if lo: ax.vlines(xs, v[lo], v[hi], color=REG_COL[reg], lw=1.4, alpha=.45)
        ax.scatter(xs, v[col], s=12, color=REG_COL[reg], zorder=3, edgecolor='white', lw=.3)
        ticks += list(xs); labs += [nice(c) for c in v.city]; x0 += len(v) + 1
    ax.set_xticks(ticks); ax.set_xticklabels(labs, rotation=90, fontsize=5); ax.tick_params(axis='x', length=0); ax.set_xlim(-1, x0 - .5)
    if ylab: ax.set_ylabel(ylab)
    for reg in REGIONS: ax.scatter([], [], s=12, color=REG_COL[reg], label=REG_SHORT[reg].replace('\n', ' '))


def false_alarm_table():
    """Per city: S1 confirmation by year and for low-rise removals; raw and false-alarm-corrected rates."""
    rows = []
    for c in CITY.slug:
        e = events(c); cls, yr, ps, ok = e['cls'], e['yr'], e['passed'], e['evaluable']; rem = np.isin(cls, (3, 4)) & np.isin(yr, range(2018, 2023))
        z = obt(c); P, H = z['P'][:2], z['H'][:2].astype(float); n = P.shape[1] // 4
        with np.errstate(all='ignore'): h = np.nanmean(np.where(P >= 100, H, np.nan).reshape(2, n, 4, n, 4), axis=(0, 2, 4)).ravel()
        q = json.loads((city_dir(c) / 'quality.json').read_text()); r = dict(city=c, region=REGION_OF[c], built=q['built2016_km2'])
        for y in range(2018, 2023):
            m = rem & ok & (yr == y); r[f'n{y}'] = m.sum(); r[f'pass{y}'] = ps[m].mean() if m.any() else np.nan
        f = ps[rem & ok].mean(); r['s1_pass_share'] = f; lr = rem & ok & (h < 6); r['lowrise_pass'] = ps[lr].mean() if lr.sum() > 30 else np.nan
        r['removal_rate_pct_per_yr'] = 100 * rem.sum() * 625 / 1e6 / q['built2016_km2'] / 5
        for nm, rr in (('mid', .65), ('r0.8', .8), ('r0.5', .5)):
            r[f'corr_rate_{nm}'] = 100 * np.nansum(cell_weights(ps[rem], ok[rem], f, rr)) * 625 / 1e6 / q['built2016_km2'] / 5
        rows.append(r)
    return pd.DataFrame(rows)


M = false_alarm_table(); M.to_csv(RES / 'false_alarms_by_city.csv', index=False)
# ======== ED1: false alarms ========
fig = plt.figure(figsize=(7.2, 5.4)); gs = fig.add_gridspec(2, 3, hspace=.75, wspace=.5)
ax = fig.add_subplot(gs[0, 0])
for reg in REGIONS:
    v = M[M.region == reg]; yrs = range(2018, 2023)
    ax.plot(list(yrs), [(v[f'pass{y}'] * v[f'n{y}']).sum() / v[f'n{y}'].sum() for y in yrs], 'o-', color=REG_COL[reg], ms=3, lw=1, label=REG_SHORT[reg].replace('\n', ' '))
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(pct); ax.set_ylabel('OBT removals confirmed\nby Sentinel-1'); ax.set_xticks(range(2018, 2023)); ax.set_xticklabels(['18', '19', '20', '21', '22'])
ax.set_xlabel('year of removal'); ax.legend(fontsize=5, loc='upper left', ncol=2, handlelength=1, columnspacing=.5); ax.set_title('Confirmation by year', pad=4); tag(ax, 'a', -.42)
ax = fig.add_subplot(gs[0, 1])
for reg in REGIONS:
    v = M[M.region == reg]; ax.scatter(v.s1_pass_share, v.lowrise_pass, s=14, color=REG_COL[reg], edgecolor='white', lw=.3)
ax.plot([0, 1], [0, 1], color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_xlim(.2, .8); ax.set_ylim(.2, .8)
ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct); ax.set_xlabel('confirmed, all removals'); ax.set_ylabel('confirmed, low-rise (< 6 m)')
ax.set_title('Low-rise removals, by city', pad=4); tag(ax, 'b', -.42)
ax = fig.add_subplot(gs[0, 2])
for reg in REGIONS:
    v = M[M.region == reg]; ax.scatter(v.removal_rate_pct_per_yr, v['corr_rate_mid'], s=14, color=REG_COL[reg], edgecolor='white', lw=.3)
    ax.vlines(v.removal_rate_pct_per_yr, v['corr_rate_r0.8'], v['corr_rate_r0.5'], color=REG_COL[reg], lw=.8, alpha=.5)
ax.plot([0, 1.4], [0, 1.4], color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_xlim(0, 1.4); ax.set_ylim(0, 1.0)
ax.set_xlabel('raw OBT removal, %/yr'); ax.set_ylabel('after false-alarm correction, %/yr'); ax.set_title('Correction roughly halves rates', pad=4); tag(ax, 'c', -.42)
ax = fig.add_subplot(gs[1, :])
regdot(ax, M.assign(lo=M['corr_rate_r0.8'], hi=M['corr_rate_r0.5']), 'corr_rate_mid', 'lo', 'hi', ylab='false-alarm-corrected\nremoval, %/yr')
ax.text(.99, .95, 'whiskers: radar sensitivity r = 0.8 (lower) to 0.5 (upper); dot r = 0.65', transform=ax.transAxes, ha='right', va='top', fontsize=5.8, color=PAL['grey'])
tag(ax, 'd', -.07); save_ed(fig, 2)

# ======== ED2: misses ========
RB = pd.read_csv(RES / 'recall_by_group.csv'); RZ = pd.read_csv(RES / 'recall_by_zone.csv').set_index(['zone', 'bound'])
RSZ = pd.read_csv(RES / 'recall_by_size.csv'); LC = rjson('lca.json')
fig = plt.figure(figsize=(7.2, 2.6)); gs = fig.add_gridspec(1, 3, wspace=.55)
ax = fig.add_subplot(gs[0, 0]); regs = REGIONS + ['Periphery', 'All']
for j, (bd, q, mk) in enumerate((('hi', .5, 'v'), ('mid', 1, 'o'), ('lo', 2, '^'))):
    for i, reg in enumerate(regs):
        v = RZ.loc[('core', bd), 'recall'] if reg == 'All' else RB[(RB.group == reg) & (RB.bound == bd)].recall_all.iloc[0]
        ax.plot(v, i + (j - 1) * .2, mk, color=REG_COL.get(reg, PAL['ink']), ms=3.6, mfc='white' if j != 1 else REG_COL.get(reg, PAL['ink']))
    ax.plot([], [], mk, color=PAL['ink'], ms=3.5, mfc='white' if j != 1 else PAL['ink'], label=f'q = {q:g}%')
ax.plot([RZ.loc[('core', 'mid'), 'ci_lo'], RZ.loc[('core', 'mid'), 'ci_hi']], [6, 6], color=PAL['ink'], lw=1.6, alpha=.4)
ax.set_yticks(range(7)); ax.set_yticklabels([REG_SHORT.get(r, r).replace('\n', ' ') if r != 'All' else 'all cores' for r in regs], fontsize=6); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
ax.set_xlim(0, .9); ax.xaxis.set_major_formatter(pct); ax.set_xlabel('recall (S1+S2 reference)'); ax.legend(fontsize=5.5, loc='lower right', handletextpad=.1)
ax.set_title('Recall by region', pad=4); tag(ax, 'a', -.75)
ax = fig.add_subplot(gs[0, 1]); xs = [1, 2, 4, 8, 16, 32]
for s, col, nm in ((0, OTHER, 'other'), (1, DEP, 'informal')):
    r = RSZ[(RSZ.zone == 'core') & (RSZ.bound == 'mid') & (RSZ.type == nm)].recall.values[:6]; ax.semilogx(np.array(xs) * 625 / 1e4, r, 'o-', color=col, ms=3, lw=1.2, label=nm)
ax.set_ylim(0, 1.05); ax.yaxis.set_major_formatter(pct); ax.set_xlabel('reference event size (ha)'); ax.set_ylabel('OBT recall'); ax.legend(fontsize=6, loc='lower right')
ax.set_title('Small events are missed', pad=4); tag(ax, 'b', -.38)
ax = fig.add_subplot(gs[0, 2]); P = LC['per-region, independent']; LR_ = LC['regions']
for i, reg in enumerate(REGIONS):
    for j, (nm, col) in enumerate((('OBT', PAL['navy']), ('S1', PAL['steel']), ('S2', PAL['sage']))):
        ax.bar(i + (j - 1) * .26, P['se'][LR_.index(reg)][j], .25, color=col, label=nm if i == 0 else None)   # lca_run.py orders regions alphabetically
ax.set_xticks(range(5)); ax.set_xticklabels(['SS\nAfrica', 'N\nAfrica', 'S\nAsia', 'SE\nAsia', 'Latin\nAm.'], fontsize=5.6); ax.yaxis.set_major_formatter(pct)
ax.set_ylabel('sensitivity (latent class model)'); ax.legend(fontsize=5.8, ncol=3, loc='upper left', handlelength=1, columnspacing=.6); ax.set_ylim(0, .75)
ax.set_title('Cross-check: Hui-Walter model', pad=4); tag(ax, 'c', -.38); save_ed(fig, 3)

# ======== ED3: rates before/after full correction ========
F = CE.assign(rate_pct_yr_lo=CE.rate_pct_yr_all_lo, rate_pct_yr_mid=CE.rate_pct_yr_all_mid, rate_pct_yr_hi=CE.rate_pct_yr_all_hi, per1000_yr_lo=CE.per1000_yr_all_lo, per1000_yr_mid=CE.per1000_yr_all_mid, per1000_yr_hi=CE.per1000_yr_all_hi).merge(M[['city', 'removal_rate_pct_per_yr']], on='city')
fig = plt.figure(figsize=(7.2, 4.6)); gs = fig.add_gridspec(2, 2, hspace=.8, wspace=.4, width_ratios=[1, 1.4])
ax = fig.add_subplot(gs[0, 0])
for reg in REGIONS:
    v = F[F.region == reg]; ax.errorbar(v.removal_rate_pct_per_yr, v.rate_pct_yr_mid, yerr=[v.rate_pct_yr_mid - v.rate_pct_yr_lo, v.rate_pct_yr_hi - v.rate_pct_yr_mid], fmt='o', ms=3, color=REG_COL[reg], elinewidth=.6, alpha=.85)
ax.plot([0, 1.4], [0, 1.4], color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_xlabel('raw OBT removal, %/yr'); ax.set_ylabel('fully corrected, %/yr'); ax.set_xlim(0, 1.4); ax.set_ylim(0, 1.1)
ax.set_title('Raw vs corrected, by city', pad=4); tag(ax, 'a', -.38)
ax = fig.add_subplot(gs[0, 1])
for i, reg in enumerate(REGIONS):
    v = F[F.region == reg]
    for j, (c, col) in enumerate((('removal_rate_pct_per_yr', PAL['grey']), ('rate_pct_yr_mid', REG_COL[reg]))):
        b = ax.boxplot(v[c], positions=[i * 2.6 + j], widths=.8, patch_artist=True, showfliers=False, medianprops=dict(color='white', lw=1))
        for p in b['boxes']: p.set_facecolor(col); p.set_edgecolor(col)
        for w in b['whiskers'] + b['caps']: w.set_color(col)
        ax.scatter(np.full(len(v), i * 2.6 + j) + np.random.default_rng(i).uniform(-.25, .25, len(v)), v[c], s=4, color=PAL['ink'], zorder=3, alpha=.6)
ax.set_xticks(np.arange(5) * 2.6 + .5); ax.set_xticklabels([REG_SHORT[r] for r in REGIONS], fontsize=5.6); ax.set_ylabel('% of built area / yr')
ax.text(.02, .97, 'grey: raw OBT; colour: corrected', transform=ax.transAxes, fontsize=5.8, va='top', color=PAL['grey'])
ax.set_title('Raw vs corrected, by region', pad=4); tag(ax, 'b', -.25)
ax = fig.add_subplot(gs[1, :])
F[['per1000_yr_lo', 'per1000_yr_hi']] = np.sort(F[['per1000_yr_lo', 'per1000_yr_hi']].values, 1)
regdot(ax, F, 'per1000_yr_mid', 'per1000_yr_lo', 'per1000_yr_hi', ylab='residents affected\nper 1,000 / yr'); tag(ax, 'c', -.07); save_ed(fig, 4)

# ======== ED4: pre-removal informality classifier ========
A = pd.read_csv(RES / 'labels_loco_auc.csv'); A['region'] = A.city.map(REGION_OF)
LS = pd.read_csv(RES / 'label_sensitivity.csv').set_index(['label', 'region'])
fig = plt.figure(figsize=(7.2, 4.6)); gs = fig.add_gridspec(2, 3, hspace=.85, wspace=.5)
ax = fig.add_subplot(gs[0, :]); regdot(ax, A[A.region.notna()], 'auc', ylab='leave-one-city-out AUC'); ax.set_ylim(.6, 1)
ax.axhline(np.median(A.auc), color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.text(.99, .05, f'median AUC {np.median(A.auc):.2f}', transform=ax.transAxes, ha='right', fontsize=6, color=PAL['grey'])
ax.legend(fontsize=5.4, ncol=5, loc='upper center', bbox_to_anchor=(.5, 1.18), handletextpad=.1); tag(ax, 'a', -.07, 1.15)
for k, key in enumerate(('RR_area', 'RR_people')):
    ax = fig.add_subplot(gs[1, k])
    for i, reg in enumerate(['All'] + REGIONS):
        a, b = LS.loc[('csmd', reg), key], LS.loc[('pre', reg), key]; col = REG_COL.get(reg, PAL['ink'])
        ax.plot([a, b], [i, i], color=PAL['aqua'], lw=2.5); ax.scatter(a, i, s=22, facecolor='white', edgecolor=col, lw=1, zorder=3); ax.scatter(b, i, s=22, color=col, zorder=3)
    ax.axvline(1, color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_xscale('log'); ax.set_xlim(.05, 2); ax.set_xticks([.1, .3, 1]); ax.set_xticklabels(['0.1', '0.3', '1'])
    ax.set_yticks(range(6)); ax.set_yticklabels(['all'] + [REG_SHORT[r].replace('\n', ' ') for r in REGIONS], fontsize=5.8); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
    ax.set_xlabel(('per built area' if k == 0 else 'per resident') + ', informal / other'); ax.set_title('Rate ratio by label' if k == 0 else '', pad=4); tag(ax, 'bc'[k], -.75)
from matplotlib.lines import Line2D
fig.legend(handles=[Line2D([], [], ls='', marker='o', ms=4.5, mfc='white', mec=PAL['ink'], label='label from a map made after removal (CSMD, c. 2020)'),
                    Line2D([], [], ls='', marker='o', ms=4.5, color=PAL['ink'], label='label from building form before removal (2016–17)')],
           loc='lower center', bbox_to_anchor=(.36, -.07), ncol=2, fontsize=6, frameon=False, handletextpad=.2, columnspacing=1.2)
IG = rjson('ibge_check.json'); IC = pd.read_csv(RES / 'ibge_check_city.csv')
ax = fig.add_subplot(gs[1, 2]); rows_ = [(nice(r.city).replace('Rio De Janeiro', 'Rio de Janeiro'), r) for r in IC.itertuples()] + [('all four', type('o', (), IG['pooled']))]
for i, (nm, r) in enumerate(rows_):
    for j, (key, col) in enumerate((('recall', PAL['green']), ('precision', PAL['blue']))):
        y = i + (j - .5) * .34; ax.barh(y, getattr(r, f'{key}_pre'), .3, color=col, alpha=.9 if nm == 'all four' else .75)
        ax.scatter(getattr(r, f'{key}_csmd'), y, s=14, facecolor='white', edgecolor=PAL['ink'], lw=.7, zorder=3)
ax.set_yticks(range(len(rows_))); ax.set_yticklabels([n for n, _ in rows_], fontsize=5.8); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
ax.set_xlim(0, .8); ax.xaxis.set_major_formatter(pct); ax.set_xlabel('share of built area')
from matplotlib.patches import Patch as _P
ax.legend(handles=[_P(color=PAL['green'], label='favela area labelled informal'), _P(color=PAL['blue'], label='informal label inside favelas')], loc='upper center', bbox_to_anchor=(.45, -.3), fontsize=5.6, frameon=False, handlelength=.9, ncol=1)
ax.set_title('Against official favela boundaries', pad=4); tag(ax, 'd', -.55); save_ed(fig, 5)

# ======== ED5: periphery sampling ========
W = CE.assign(core=CE.rate_pct_yr_typed_mid, periphery=CE['periphery|rate_pct_yr_typed_mid'])[['city', 'region', 'core', 'periphery']].dropna()
W = W[CE.n_tiles.reindex(W.index) > 0]; TM = pd.read_csv(ROOT / 'tiles_meta.csv'); Pt = point()
fig = plt.figure(figsize=(7.2, 2.7)); gs = fig.add_gridspec(1, 3, wspace=.5)
ax = fig.add_subplot(gs[0, 0])
for reg in REGIONS:
    v = W[W.region == reg]; ax.scatter(v.core, v.periphery, s=14, color=REG_COL[reg], edgecolor='white', lw=.3, label=REG_SHORT[reg].replace('\n', ' '))
ax.plot([0, 1.2], [0, 1.2], color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_xlim(0, 1.2); ax.set_ylim(0, 1.2)
ax.set_xlabel('core removal, %/yr'); ax.set_ylabel('periphery removal, %/yr'); ax.legend(fontsize=5, loc='upper left', handletextpad=.1)
ax.set_title(f'Periphery higher in {(W.periphery > W.core).sum()} of {len(W)} cities', pad=4); tag(ax, 'a', -.38)
ax = fig.add_subplot(gs[0, 1])
T = TM.assign(elig=TM.n_eligible, samp=TM.n_sampled, region=TM.city.map(REGION_OF))
for reg in REGIONS:
    v = T[T.region == reg]; ax.scatter(v.elig, v.samp, s=14, color=REG_COL[reg], edgecolor='white', lw=.3)
ax.plot([0, 6], [0, 6], color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_ylim(0, 4.6); ax.set_xscale('symlog', linthresh=10); ax.set_xlabel('eligible 10 km tiles in urban centre'); ax.set_ylabel('tiles sampled')
ax.set_title(f'{T.samp.sum()} of {T.elig.sum()} eligible tiles', pad=4); tag(ax, 'b', -.38)
ax = fig.add_subplot(gs[0, 2])
for i, (zone, pre) in enumerate((('core', ''), ('periphery', 'periphery|'))):
    ax.bar([i - .2], [Pt[f'{pre}per1000_yr_oth_mid']], .38, color=OTHER, label='other' if i == 0 else None)
    ax.bar([i + .2], [Pt[f'{pre}per1000_yr_inf_mid']], .38, color=DEP, label='informal' if i == 0 else None)
ax.set_xticks([0, 1]); ax.set_xticklabels(['core', 'periphery']); ax.set_ylabel('residents affected per 1,000 / yr'); ax.set_ylim(0, 3); ax.legend(fontsize=6, ncol=2, loc='upper left')
ax.set_title('Informal and other, by zone', pad=4); tag(ax, 'c', -.38); save_ed(fig, 6)

# ======== ED6: city-level rate ratios ========
R = CE.assign(rr=CE.RR_area_mid, dep_built=CE.built_inf_km2).merge(pd.read_csv(RES / 'city_rr_csmd.csv').rename(columns={'RR_area_csmd_mid': 'rr_csmd'}), on='city', how='left')
R = R[(R.dep_built > 2) & (R.rr > 0)]
fig = plt.figure(figsize=(7.2, 4.4)); gs = fig.add_gridspec(2, 2, hspace=.9, wspace=.35, width_ratios=[1, 1])
ax = fig.add_subplot(gs[0, :]); x0 = 0; tk, lb = [], []
for reg in REGIONS:
    v = R[R.region == reg].sort_values('rr'); xs = np.arange(len(v)) + x0
    ax.scatter(xs, v.rr_csmd, s=12, facecolor='white', edgecolor=REG_COL[reg], lw=.8, zorder=2)
    ax.scatter(xs, v.rr, s=v.dep_built.clip(1, 80) * .6 + 6, color=REG_COL[reg], zorder=3, edgecolor='white', lw=.3); tk += list(xs); lb += [nice(c) for c in v.city]; x0 += len(v) + 1
ax.axhline(1, color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_yscale('log'); ax.set_ylim(.005, 10); ax.set_xticks(tk); ax.set_xticklabels(lb, rotation=90, fontsize=5); ax.tick_params(axis='x', length=0)
ax.set_ylabel('rate ratio, informal / other\n(per built area)'); ax.text(.99, .95, 'filled: labels from before removal (size: informal built area); hollow: map made after removal', transform=ax.transAxes, ha='right', va='top', fontsize=5.8, color=PAL['grey'])
tag(ax, 'a', -.07)
ax = fig.add_subplot(gs[1, 0]); ax.hist(np.log10(R.rr.clip(.01, 20)), bins=16, color=PAL['steel'], edgecolor='white')
ax.axvline(0, color=PAL['ink'], lw=.7); ax.set_xticks([-2, -1, 0, 1]); ax.set_xticklabels(['0.01', '0.1', '1', '10']); ax.set_xlabel('city rate ratio'); ax.set_ylabel('cities')
ax.set_title(f'{(R.rr < 1).mean():.0%} of cities below 1', pad=4); tag(ax, 'b', -.3)
ax = fig.add_subplot(gs[1, 1]); ax.scatter(R.dep_built, R.rr, s=12, color=[REG_COL.get(r, PAL['grey']) for r in R.region], edgecolor='white', lw=.3)
ax.set_xscale('log'); ax.set_yscale('log'); ax.axhline(1, color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_xlabel('informal built area in core (km²)'); ax.set_ylabel('rate ratio')
ax.set_title('Small informal stocks give noisy ratios', pad=4); tag(ax, 'c', -.3); save_ed(fig, 7)

# ======== ED7: per-city tail exponents ========
PA = pd.read_csv(RES / 'powerlaw_by_city.csv').merge(CE.assign(growth=100 * CE.new_km2 / CE.built2016_km2 / 5)[['city', 'growth']], on='city'); W7 = PA.pivot(index='city', columns='stratum', values='alpha').dropna(); W7['region'] = W7.index.map(REGION_OF)
fig = plt.figure(figsize=(7.2, 5.0)); gs = fig.add_gridspec(2, 2, wspace=.75, hspace=.75)
ax = fig.add_subplot(gs[0, 0])
for reg in REGIONS:
    v = W7[W7.region == reg]; ax.scatter(v[0], v[1], s=14, color=REG_COL[reg], edgecolor='white', lw=.3, label=REG_SHORT[reg].replace('\n', ' '))
ax.plot([1.5, 3.5], [1.5, 3.5], color=PAL['grey'], lw=.6, ls=(0, (3, 2))); ax.set_xlim(1.5, 3.5); ax.set_ylim(1.5, 3.5)
ax.set_xlabel('α, other'); ax.set_ylabel('α, informal'); ax.legend(fontsize=5, loc='upper left', handletextpad=.1)
ax.set_title(f'Informal flatter in {(W7[1] < W7[0]).mean():.0%} of cities', pad=4); tag(ax, 'a', -.38)
ax = fig.add_subplot(gs[0, 1]); P0 = PA[PA.stratum == 0]
ax.scatter(P0.growth, P0.alpha, s=np.clip(P0.n_eff / 40, 4, 40), color=PAL['steel'], edgecolor='white', lw=.3)
ax.set_xscale('log'); ax.set_xticks([.5, 1, 2, 4]); ax.set_xticklabels(['0.5', '1', '2', '4']); ax.xaxis.set_minor_formatter(plt.NullFormatter()); ax.set_xlabel('new construction, %/yr'); ax.set_ylabel('α, other'); ax.set_title('Tail vs city growth', pad=4); tag(ax, 'b', -.38)
ax = fig.add_subplot(gs[1, 0]); A7 = pd.read_csv(RES / 'powerlaw.csv')
for k, (corr, xm) in enumerate([(False, 2), (False, 4), (False, 8), (True, 2), (True, 4), (True, 8)]):
    r = A7[(A7.recall_corrected == corr) & (A7.xmin == xm)].iloc[0]; ax.plot([r.diff_lo, r.diff_hi], [k, k], color=PAL['teal'], lw=2, alpha=.45); ax.plot(r['diff'], k, 'o', color=PAL['teal'], ms=4)
ax.axvline(0, color=PAL['ink'], lw=.6); ax.set_yticks(range(6)); ax.set_yticklabels(['raw, 2', 'raw, 4', 'raw, 8', 'corrected, 2', 'corrected, 4', 'corrected, 8'], fontsize=5.8); ax.invert_yaxis()
ax.set_xlabel('α informal − α other'); ax.set_title('Pooled difference', pad=4); tag(ax, 'c', -.55)
ax = fig.add_subplot(gs[1, 1]); RE = region_est('whole'); Pt = point()
for i, reg in enumerate(REGIONS + ['all']):
    vals = [Pt[f'whole|area_share_{t}_ge1ha_mid'] if reg == 'all' else RE.loc[(reg, f'area_share_{t}_ge1ha'), 'estimate'] for t in ('oth', 'inf')]
    yy_ = i + (.35 if reg == 'all' else 0); ax.plot(vals, [yy_, yy_], color=PAL['aqua'], lw=3, solid_capstyle='round', zorder=1)
    ax.scatter(vals[0], yy_, s=26, color=OTHER, zorder=3, edgecolor='white', lw=.5); ax.scatter(vals[1], yy_, s=26, color=DEP, zorder=3, edgecolor='white', lw=.5)
    if vals[0] > 0: ax.text(max(vals) + .03, yy_, f'×{vals[1] / vals[0]:.1f}', va='center', fontsize=5.6, fontweight='bold' if reg == 'all' else 'normal')
ax.set_yticks(list(range(5)) + [5.35]); ax.set_yticklabels([REG_SHORT[r].replace('\n', ' ') for r in REGIONS] + ['all'], fontsize=5.6); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
ax.xaxis.set_major_formatter(pct); ax.set_xlim(0, .8); ax.set_xlabel('removed area in events ≥ 1 ha'); ax.set_title('Large events by region', pad=4); tag(ax, 'd', -.55)
save_ed(fig, 8)

# ======== ED8: driver model robustness ========
H = rjson('location_model.json')['results']; V = ['hgap', 'h', 'fnb', 'lroad', 'lrail', 'lwater', 'slope', 'ldc']
lab = dict(hgap='lower than neighbours', h='own height', fnb='neighbourhood built share', lroad='distance to major road', lrail='distance to rail', lwater='distance to water', slope='slope', ldc='distance to centre')
fig = plt.figure(figsize=(7.2, 3.2)); gs = fig.add_gridspec(1, 2, wspace=.9)
for k, (s, key, ci, col) in enumerate(((0, 'other', 'ci_other', OTHER), (1, 'dep', 'ci_dep', DEP))):
    ax = fig.add_subplot(gs[0, k])
    for i, v in enumerate(V):
        for j, (yv, mk, a) in enumerate((('y', 'o', 1), ('yo', 's', .5))):
            r = H[yv][v]; yy = i + (j - .5) * .3; ax.plot(r[ci], [yy, yy], color=col, lw=1.8, alpha=.35 * a + .1); ax.plot(r[key], yy, mk, color=col, ms=3.6, alpha=a, mec='white', mew=.4)
    ax.axvline(0, color=PAL['ink'], lw=.6); ax.set_yticks(range(len(V))); ax.set_yticklabels([lab[v] for v in V], fontsize=6); ax.invert_yaxis(); ax.tick_params(axis='y', length=0)
    ax.set_xlim(-1.7, 1.2); ax.set_xlabel('log-odds per s.d.'); ax.set_title('Other neighbourhoods' if s == 0 else 'Informal settlements', pad=4)
    ax.plot([], [], 'o', color=col, label='removal confirmed by radar'); ax.plot([], [], 's', color=col, alpha=.5, label='all detected removal'); ax.legend(fontsize=5.6, loc='upper left' if s == 0 else 'lower left')
    tag(ax, 'ab'[k], -.75)
save_ed(fig, 9)

# ======== ED9: aftermath details ========
AM = rjson('aftermath_summary.json'); AC = pd.read_csv(RES / 'aftermath_city.csv')
fig = plt.figure(figsize=(7.2, 6.0)); gs = fig.add_gridspec(2, 2, wspace=.55, hspace=.5, width_ratios=[1.3, 1])
ax = fig.add_subplot(gs[0, 0]); cats = [('geom_corridor', 'corridor', PAL['navy']), ('geom_areal', 'areal (≥ 1 ha)', PAL['steel']), ('geom_small', 'small / scattered', PAL['mint'])]; y = 0; yt, yl = [], []
for reg in ['All'] + REGIONS:
    for s in ('other', 'deprived'):
        left = 0
        for c, nm, col in cats:
            v = AM[reg][s][c]; ax.barh(y, v, .8, left=left, color=col, edgecolor='white', lw=.3, label=nm if (reg == 'All' and s == 'other') else None); left += v
        yt.append(y); yl.append(f"{REG_SHORT.get(reg, 'all').replace(chr(10), ' ')} · {s}"); y += 1
    y += .5
ax.set_yticks(yt); ax.set_yticklabels(yl, fontsize=5.4); ax.invert_yaxis(); ax.tick_params(axis='y', length=0); ax.xaxis.set_major_formatter(pct); ax.set_xlim(0, 1)
ax.legend(fontsize=5.6, ncol=3, loc='lower center', bbox_to_anchor=(.5, 1.0), handlelength=1); ax.set_xlabel('share of removed area'); tag(ax, 'a', -.55, 1.12)
ax = fig.add_subplot(gs[0, 1])
for s, col, nm in ((0, OTHER, 'other'), (1, DEP, 'informal')):
    v = AC[(AC.stratum == s) & (AC.rebuilt_taller + AC.rebuilt_similar > 5)].dh_rebuilt_med
    ax.hist(v, bins=np.arange(-4, 14, 1), color=col, alpha=.6, label=f'{nm} (median {v.median():.1f} m)', edgecolor='white')
ax.axvline(0, color=PAL['ink'], lw=.6); ax.set_xlabel('height gain where rebuilt (city median, m)'); ax.set_ylabel('cities'); ax.legend(fontsize=5.8)
ax.set_title('Rebuilt sites gain height', pad=4); tag(ax, 'b', -.3)
P2 = AC.assign(reb=(AC.rebuilt_taller + AC.rebuilt_similar) / AC.w_total, bare=AC.empty_bare / AC.w_total); okc = AC.groupby('city').w_total.min() > 30
for k, (col_, tt, lim, lb_) in enumerate((('bare', 'Left bare', (.2, 1), 'bare ground'), ('reb', 'Rebuilt', (0, .15), 'rebuilt'))):
    W = P2.pivot(index='city', columns='stratum', values=col_).dropna(); W = W[okc.reindex(W.index).fillna(False)]; rg = AC.drop_duplicates('city').set_index('city').region.reindex(W.index)
    ax = fig.add_subplot(gs[1, k]); ax.plot(lim, lim, color=PAL['grey'], lw=.7, ls=(0, (3, 2))); ax.scatter(W[0], W[1], s=18, color=[REG_COL[r] for r in rg], edgecolor='white', lw=.4, zorder=3)
    ax.set_xlim(lim); ax.set_ylim(lim); ax.xaxis.set_major_formatter(pct); ax.yaxis.set_major_formatter(pct); ax.set_xlabel(f'{lb_}, other'); ax.set_ylabel(f'{lb_}, informal')
    ax.text(.97, .05, f'{(W[1] > W[0]).sum()} of {len(W)} cities above the line', transform=ax.transAxes, ha='right', fontsize=6); ax.set_title(tt, pad=4); tag(ax, 'cd'[k], -.3 if k else -.2)
save_ed(fig, 10)

