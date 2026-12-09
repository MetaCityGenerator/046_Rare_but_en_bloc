"""Extended Data Fig. 1: analysis framework (a diagram; no data), drawn on one 5-column grid in millimetres.
Three rows (data -> detecting removal and labelling neighbourhoods -> measures); every card in a row has the same size."""
import sys, os, numpy as np, matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, Circle
from matplotlib.textpath import TextPath
from matplotlib.font_manager import FontProperties
from common import OUT, PAL, setup, FONT
setup()
MM = 25.4; PT = 0.3528                      # mm per inch, mm per point
W = 183.0
INK, GREY, NAVY, BLUE, STEEL, GREEN, SAGE, TEAL = (PAL[k] for k in ('ink', 'grey', 'navy', 'blue', 'steel', 'green', 'sage', 'teal'))
EDGE = '#C3D0D9'; SOFT = '#F3F6F8'
# ---- grid ----
RAIL = 9.0; RM = 1.0; GAP = 3.0; NCOL = 5
CW = (W - RAIL - RM - GAP * (NCOL - 1)) / NCOL
X = [RAIL + i * (CW + GAP) for i in range(NCOL)]
PAD = 2.2; TW = CW - 2 * PAD               # text width inside a card
HEAD = 6.2; ROWGAP = 5.6; TOP = 1.2; BOT = 1.0
H1, H2, H3 = 14.4, 38.6, 29.6
H = TOP + HEAD + H1 + ROWGAP + HEAD + H2 + ROWGAP + HEAD + H3 + BOT
fig = plt.figure(figsize=(W / MM, H / MM)); ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')   # y runs downwards, in mm
FS_T, FS_B, FS_F, FS_I, FS_H = 6.6, 5.7, 5.2, 5.0, 6.8
LH = FS_B * 1.42 * PT


def width(s, fs, weight='normal'):
    return TextPath((0, 0), s, size=fs, prop=FontProperties(family=FONT, weight=weight)).get_extents().width * PT


def wrap(s, fs, w=TW):
    out = []
    for para in s.split('\n'):
        line = ''
        for word in para.split(' '):
            t = (line + ' ' + word).strip()
            if width(t, fs) <= w or not line: line = t
            else: out.append(line); line = word
        out.append(line)
    return out


def text(x, y, s, fs, color=INK, weight='normal', ha='left', va='top'):
    ax.text(x, y, s, fontsize=fs, color=color, fontweight=weight, ha=ha, va=va)


def heading(i0, i1, y, title, sub=''):
    x0, x1 = X[i0], X[i1] + CW
    text(x0, y, title, FS_H, NAVY, 'bold')
    if sub: text(x0 + width(title, FS_H, 'bold') + 1.8, y + (FS_H - FS_B) * PT * .75, sub, FS_B, GREY)
    ax.plot([x0, x1], [y + 4.1, y + 4.1], color=STEEL, lw=.7, solid_capstyle='butt')


def card(i, y, h, title, body, foot='', icon=None, fc='white', icon_h=9.0):
    x = X[i]
    ax.add_patch(FancyBboxPatch((x, y), CW, h, boxstyle='round,pad=0,rounding_size=0.9', fc=fc, ec=EDGE, lw=.6))
    yy = y + PAD
    if icon: icon(x + PAD, yy, TW, icon_h); yy += icon_h + 2.4
    assert width(title, FS_T, 'bold') <= TW, title
    text(x + PAD, yy, title, FS_T, INK, 'bold'); yy += FS_T * PT + 1.7
    lines = wrap(body, FS_B)
    for k, ln in enumerate(lines): text(x + PAD, yy + k * LH, ln, FS_B)
    end = yy + len(lines) * LH
    fl = wrap(foot, FS_F) if foot else []
    fy = y + h - PAD - len(fl) * FS_F * 1.38 * PT + .5
    assert end <= (fy - .6 if fl else y + h - PAD + .6), (title, end, fy)
    for k, ln in enumerate(fl): text(x + PAD, fy + k * FS_F * 1.38 * PT, ln, FS_F, GREY)


def sq(x, y, s, fc, ec=None, lw=.5, ls='-', h=None):
    ax.add_patch(Rectangle((x, y), s, h or s, fc=fc, ec=ec or fc, lw=lw, ls=ls, joinstyle='miter'))


def small(x, y, s, color=GREY, ha='left', va='top'): text(x, y, s, FS_I, color, ha=ha, va=va)


def harrow(x0, x1, y, color=GREY):
    ax.annotate('', xy=(x1, y), xytext=(x0, y), arrowprops=dict(arrowstyle='-|>', color=color, lw=.6, mutation_scale=4.5, shrinkA=0, shrinkB=0))


# ---------------- icons (each drawn in a box x, y, w, h; y is the top) ----------------
def ic_events(x, y, w, h):
    s, g = 2.5, .72
    for k in range(8): sq(x + k * (s + g), y + .6, s, BLUE if k < 4 else 'white', BLUE if k < 4 else STEEL)
    small(x + 2 * s + 1.5 * g, y + 4.6, 'built', BLUE, 'center'); small(x + 6 * s + 5.5 * g, y + 4.6, 'empty', GREY, 'center')


def ic_false(x, y, w, h):
    L = 16.5; xs = x + L * .52
    ax.plot([x, x + L], [y + 1.6, y + 1.6], color=GREY, lw=.8, ls=(0, (2.2, 1.6)))
    ax.plot([x, xs, xs, x + L], [y + 2.9, y + 2.9, y + 6.9, y + 6.9], color=BLUE, lw=1.0, solid_joinstyle='miter')
    small(x + L + 1.2, y + 1.6, 'stable', GREY, va='center'); small(x + L + 1.2, y + 6.9, 'removed', BLUE, va='center')


def ic_miss(x, y, w, h):
    L = 16.5; xs = x + L * .52
    ax.plot([xs, xs], [y + .2, y + 8.6], color=GREY, lw=.5, ls=(0, (1, 1.4)))
    ax.plot([x, xs, xs, x + L], [y + .9, y + .9, y + 3.0, y + 3.0], color=BLUE, lw=1.0, solid_joinstyle='miter')
    ax.plot([x, xs, xs, x + L], [y + 7.9, y + 7.9, y + 5.8, y + 5.8], color=TEAL, lw=1.0, solid_joinstyle='miter')
    small(x + L + 1.2, y + 3.0, 'radar', BLUE, va='center'); small(x + L + 1.2, y + 5.8, 'optical', TEAL, va='center')


def ic_informal(x, y, w, h):
    r = np.random.default_rng(4); yy = y + .5; L = 24.9; g = .36
    for row in range(4):
        ws = r.uniform(.9, 2.0, 16); ws = ws * (L - g * (len(ws) - 1)) / ws.sum(); xx = x; hh = 1.5
        for ww in ws:
            sq(xx, yy + r.uniform(0, .22), ww, GREEN, h=hh - r.uniform(0, .28)); xx += ww + g
        yy += hh + .42


def ic_other(x, y, w, h):
    bw, bh, gx, gy = 3.7, 2.9, 1.6, 1.7
    for row in range(2):
        for c in range(5): sq(x + c * (bw + gx), y + .5 + row * (bh + gy), bw, BLUE, h=bh)


def ic_rate(x, y, w, h):
    lab = width('informal', FS_I) + 1.4
    small(x, y + 2.2, 'informal', GREEN, va='center'); sq(x + lab, y + 1.1, 5.2, GREEN, h=2.2)
    small(x, y + 6.3, 'other', BLUE, va='center'); sq(x + lab, y + 5.2, 15.6, BLUE, h=2.2)


def ic_sizes(x, y, w, h):
    xx = x
    for s, c in zip([1.0, 1.7, 2.8, 4.6, 7.4], [PAL['sky'], PAL['aqua'], STEEL, BLUE, NAVY]):
        sq(xx, y + 8.2 - s, s, c); xx += s + 1.5


def ic_location(x, y, w, h):
    r = np.random.default_rng(3); s, p = 1.25, 1.58; n = 16; ym = y + 4.4
    rows = [ym - 2 * p - .55 + (p - s), ym - s - .55, ym + .55, ym + .55 + p]
    navy = {1: range(3, 12), 2: range(6, 12)}
    for k, yy in enumerate(rows):
        for c in range(n):
            if c in navy.get(k, ()): sq(x + c * p, yy, s, NAVY)
            elif r.random() < .62: sq(x + c * p, yy, s, '#D3DCE2')
    ax.plot([x, x + (n - 1) * p + s], [ym, ym], color=INK, lw=1.1, solid_capstyle='butt')


def ic_after(x, y, w, h):
    s, g = 4.4, 5.6
    sq(x, y + .6, s, BLUE)
    for k in (1, 2): sq(x + k * (s + g), y + .6, s, 'white', STEEL, lw=.7, ls=(0, (2, 1.4)))
    for k in (0, 1): harrow(x + s + 1.1 + k * (s + g), x + s + g - 1.1 + k * (s + g), y + .6 + s / 2)
    for k, t in enumerate(['built', 'removed', '2023']): small(x + s / 2 + k * (s + g), y + 6.1, t, BLUE if k == 0 else GREY, 'center')


def ic_boot(x, y, w, h):
    ax.plot([x + 11.5, x + 11.5], [y + .3, y + 8.3], color=EDGE, lw=.6)
    for k, (c, hw) in enumerate([(10.6, 6.0), (12.6, 7.4), (11.2, 4.6)]):
        yy = y + 1.5 + k * 2.8
        ax.plot([x + c - hw, x + c + hw], [yy, yy], color=NAVY, lw=.8, solid_capstyle='butt')
        ax.add_patch(Circle((x + c, yy), .75, fc=NAVY, ec='white', lw=.5, zorder=3))


# ---------------- rows ----------------
y1 = TOP; c1 = y1 + HEAD
y2 = c1 + H1 + ROWGAP; c2 = y2 + HEAD
y3 = c2 + H2 + ROWGAP; c3 = y3 + HEAD
heading(0, 4, y1, 'Data', '50 cities, 2016–2023')
for i, (t, b) in enumerate([('Annual building maps', 'Open Buildings 2.5D Temporal, 25-m cells'),
                            ('Sentinel-1 radar', 'Annual VV backscatter'),
                            ('Sentinel-2 optical', 'Annual surface reflectance'),
                            ('Deprivation map', 'CSMD, mapped around 2020'),
                            ('Population, networks', 'GHS-POP 2015; roads, railways, water; terrain')]):
    card(i, c1, H1, t, b, fc=SOFT)
heading(0, 2, y2, 'Detecting removal', 'corrected with two independent sensors')
heading(3, 4, y2, 'Labelling neighbourhoods', 'before removal')
card(0, c2, H2, 'Removal events', 'A cell built for at least 2 years, then empty for at least 2, with removal in 2018–2022. Adjacent cells form one event.', 'Building maps', ic_events)
card(1, c2, H2, 'False alarms', 'A true removal lowers radar backscatter beyond the change in stable cells, which gives each cell a probability of true removal.', 'Radar · Equations (1), (2)', ic_false)
card(2, c2, H2, 'Misses', 'Radar and optical change in the same year, less chance coincidence, gives the share of removals the maps detect.', 'Radar, optical · Equation (3)', ic_miss)
card(3, c2, H2, 'Informal settlements', 'Building form in 2016–2017, classified by a model trained on the deprivation map; checked against clearances and favela boundaries.', 'Building maps, deprivation map', ic_informal)
card(4, c2, H2, 'Other neighbourhoods', 'All other cells built in 2016–2017 in the same city, with the same corrections.', 'Building maps', ic_other)
heading(0, 3, y3, 'Measuring removal', 'in informal settlements and in other neighbourhoods')
heading(4, 4, y3, 'Uncertainty')
card(0, c3, H3, 'Rate and rate ratio', 'Removal per unit of built area and per resident.', 'Equations (4), (5) · Figs. 1, 2', ic_rate)
card(1, c3, H3, 'Event sizes and shape', 'Share of removed area in large events; corridors.', 'Equation (6) · Fig. 3', ic_sizes)
card(2, c3, H3, 'Location of removal', 'Distance to roads, railways and water, within cities.', 'Equation (7) · Fig. 4', ic_location)
card(3, c3, H3, 'Aftermath', 'Removed land in 2023: rebuilt or still unbuilt.', 'Fig. 5', ic_after)
card(4, c3, H3, 'City bootstrap', 'Whole cities resampled; 95% intervals for every measure.', 'All figures', ic_boot)
# step arrows inside 'Detecting removal'
for i in (0, 1): harrow(X[i] + CW + .45, X[i + 1] - .45, c2 + H2 / 2, STEEL)
# rail: numbered steps joined by one line
RX = 3.6; ny = [y + FS_H * PT * .5 for y in (y1, y2, y3)]
ax.plot([RX, RX], [ny[0], c3 + H3 - 1.5], color=EDGE, lw=.9, solid_capstyle='butt', zorder=1)
ax.annotate('', xy=(RX, c3 + H3), xytext=(RX, c3 + H3 - 3), arrowprops=dict(arrowstyle='-|>', color=EDGE, lw=.9, mutation_scale=6, shrinkA=0, shrinkB=0))
for k, yy in enumerate(ny):
    ax.add_patch(Circle((RX, yy), 2.15, fc=NAVY, ec='white', lw=1.2, zorder=3))
    ax.text(RX, yy + .05, str(k + 1), fontsize=6.6, fontweight='bold', color='white', ha='center', va='center', zorder=4)
fig.savefig(OUT / 'ED1.png', dpi=300); fig.savefig(OUT / 'ED1.pdf'); print('ok', round(W / MM, 2), round(H / MM, 2))
