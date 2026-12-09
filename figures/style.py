"""Shared figure style: palette #D5E8F1 #ABD7DF #CAEBE7 #A9D9BB #90B4CF #337BAC plus darker anchors of the same hues.
Blue marks other neighbourhoods, green informal settlements (labels from building form before removal)."""
import matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
import os

HERE = os.path.dirname(__file__)
for f in os.listdir(HERE):
    if f.endswith(('.ttf', '.otf')): fm.fontManager.addfont(os.path.join(HERE, f))
# Inter is the figure font (SIL Open Font License; https://rsms.me/inter); fall back to a common sans if missing
_FONTS = {f.name for f in fm.fontManager.ttflist}
FONT = next((f for f in ('Inter', 'Arial', 'Helvetica', 'DejaVu Sans') if f in _FONTS), 'DejaVu Sans')

PAL = dict(sky='#D5E8F1', aqua='#ABD7DF', mint='#CAEBE7', sage='#A9D9BB', steel='#90B4CF', blue='#337BAC',
           navy='#1D4E7A', teal='#2A8C82', green='#4E9E6E', grey='#8C9AA3', ink='#2B3640', light='#EEF3F6')
# the two neighbourhood types
OTHER, DEP = PAL['blue'], PAL['green']
OTHER_L, DEP_L = PAL['steel'], PAL['sage']
REGIONS = ['Sub-Saharan Africa', 'North Africa', 'South Asia', 'Southeast Asia', 'Latin America']
REG_SHORT = {'Sub-Saharan Africa': 'Sub-Saharan\nAfrica', 'North Africa': 'North\nAfrica', 'South Asia': 'South\nAsia',
             'Southeast Asia': 'Southeast\nAsia', 'Latin America': 'Latin\nAmerica'}
REG_COL = dict(zip(REGIONS, ['#1D4E7A', '#337BAC', '#2A8C82', '#4E9E6E', '#7FA9C6']))
SEQ = LinearSegmentedColormap.from_list('seq', ['#D5E8F1', '#ABD7DF', '#90B4CF', '#337BAC', '#1D4E7A'])
SEQ_G = LinearSegmentedColormap.from_list('seqg', ['#F2F8F4', '#CAEBE7', '#A9D9BB', '#4E9E6E', '#24613F'])
DIV = LinearSegmentedColormap.from_list('div', ['#1D4E7A', '#337BAC', '#ABD7DF', '#F6F6F2', '#F0C9A8', '#D98457', '#B4472C'])


def setup():
    mpl.rcParams.update({
        'font.family': FONT, 'font.size': 7, 'axes.titlesize': 7.5, 'axes.labelsize': 7, 'xtick.labelsize': 6.3,
        'ytick.labelsize': 6.3, 'legend.fontsize': 6.3, 'axes.linewidth': .6, 'xtick.major.width': .6, 'ytick.major.width': .6,
        'xtick.major.size': 2.5, 'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False,
        'axes.edgecolor': PAL['ink'], 'axes.labelcolor': PAL['ink'], 'xtick.color': PAL['ink'], 'ytick.color': PAL['ink'],
        'text.color': PAL['ink'], 'legend.frameon': False, 'savefig.dpi': 300, 'figure.dpi': 150, 'pdf.fonttype': 42,
        'axes.titleweight': 'normal', 'axes.titlelocation': 'left'})


def tag(ax, s, x=-.12, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=10, fontweight='bold', va='bottom', ha='left', color=PAL['ink'])


# ---------- v2 helpers (main figures) ----------
OCEAN = '#EDF4F8'; LAND = '#FFFFFF'; COAST = '#B9C9D4'
RISK = LinearSegmentedColormap.from_list('risk', ['#1D4E7A', '#337BAC', '#90B4CF', '#D5E8F1', '#F7F7F4', '#F6D9C2', '#E9A77E', '#D0694A', '#A63A2B'])
HEAT = LinearSegmentedColormap.from_list('heat', ['#F7FBFC', '#D5E8F1', '#ABD7DF', '#90B4CF', '#337BAC', '#1D4E7A', '#12314F'])
GRN = LinearSegmentedColormap.from_list('grn', ['#F5FAF7', '#CAEBE7', '#A9D9BB', '#4E9E6E', '#24613F'])


def lab(ax, s, dx=-28, dy=7):
    """bold panel letter, offset in points from the axes' top-left corner"""
    ax.annotate(s, xy=(0, 1), xycoords='axes fraction', xytext=(dx, dy), textcoords='offset points', fontsize=10.5, fontweight='bold', ha='left', va='bottom', color=PAL['ink'], annotation_clip=False)


def ttl(ax, s, **k):
    ax.set_title(s, fontsize=7.3, pad=k.pop('pad', 5), loc=k.pop('loc', 'left'), color=k.pop('color', PAL['ink']), **k)


def frame(ax, col=None, lw=.5):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_visible(True); s.set_color(col or PAL['grey']); s.set_linewidth(lw)


def hbar(fig, ax, mappable, label, ticks=None, w=.6, pad=.06, h=.045, x=None):
    """horizontal colourbar centred under an axes (reference-figure style)"""
    cax = ax.inset_axes([(1 - w) / 2 if x is None else x, -pad - h, w, h]); cb = fig.colorbar(mappable, cax=cax, orientation='horizontal')
    cb.outline.set_visible(False); cb.set_label(label, fontsize=6, labelpad=2); cax.tick_params(labelsize=5.6, length=1.5, pad=1.5)
    if ticks is not None: cb.set_ticks(ticks)
    return cb


def endlabel(ax, x, y, s, col, dx=4, **k):
    ax.annotate(s, xy=(x, y), xytext=(dx, 0), textcoords='offset points', color=col, fontsize=k.pop('fontsize', 6.3), va='center', annotation_clip=False, **k)


def grid(ax, axis='y'):
    ax.grid(axis=axis, color='#E6EDF1', lw=.5); ax.set_axisbelow(True)


# ---------- terminology: neighbourhood labels read "informal" (one word for one concept) ----------
import re as _re
from matplotlib.text import Text as _Text
_orig_set_text = _Text.set_text
_TERMS = [(_re.compile(r'\bnon-deprived\b'), 'other'), (_re.compile(r'\bdeprived(\s+)neighbourhoods\b'), r'informal\1settlements'), (_re.compile(r'\bDeprived(\s+)neighbourhoods\b'), r'Informal\1settlements'),
          (_re.compile(r'\bdeprived\b'), 'informal'), (_re.compile(r'\bDeprived\b'), 'Informal'),
          (_re.compile(r'\b(\d+) urban centres\b'), r'\1 cities'), (_re.compile(r'\bcentres\b'), 'cities'), (_re.compile(r'\bwhole\ncentre\b'), 'whole\ncity'),
          (_re.compile(r'\bwhole centre\b'), 'whole city'), (_re.compile(r'\bSao Paulo\b'), 'São Paulo')]
def _set_text(self, s):
    if isinstance(s, str):
        for p, r in _TERMS: s = p.sub(r, s)
    return _orig_set_text(self, s)
_Text.set_text = _set_text
