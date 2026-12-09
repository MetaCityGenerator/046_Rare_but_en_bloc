"""Draw every figure of the paper into figures/out/ (PNG and PDF) from results/ and data/.
Main: Fig1-Fig5. Extended Data: ED1 (framework) and ED2-ED10. Supplementary: S1-S6."""
import runpy, sys, traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ['fig1.py', 'fig2.py', 'fig3.py', 'fig4.py', 'fig5.py', 'ed1_framework.py', 'extended_data.py', 'supplementary.py']

if __name__ == '__main__':
    sys.path.insert(0, str(HERE)); failed = []
    for s in (sys.argv[1:] or SCRIPTS):
        try:
            sys.argv = [s]; runpy.run_path(str(HERE / s), run_name='__main__')
        except Exception:
            traceback.print_exc(); failed.append(s)
    print('failed:', failed) if failed else print('all figures drawn')
