"""Command-line driver. Every stage is resumable: finished files are skipped.

  python run.py download [--cities nairobi,cairo] [--steps obt,s1,s2,pop,csmd,cov] [--workers 2]
  python run.py detect   [--cities ...]
  python run.py labels   [--cities ...]        # needs detect done for all listed cities (leave-one-city-out)
  python run.py analyse  [--cities ...] [--nboot 2000]
  python run.py all      [--cities ...]        # everything above in order
  python run.py tiles                          # draw the peripheral tile sample (tiles.csv, tiles_meta.csv)

--cities: all (default, the 50 cores), tiles (the peripheral tiles), everything (both), or a comma-separated list. Failures are logged to data/logs/ and the run continues.
"""
import argparse, os, sys, traceback
from concurrent.futures import as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rbeb.common import cfg, cities, city_dir, data_dir, log  # noqa: E402

DL_STEPS = ['obt', 's1', 's2', 'pop', 'csmd', 'cov']


def _log_fail(slug, stage, e):
    d = data_dir() / 'logs'; d.mkdir(exist_ok=True)
    (d / f'{slug}_{stage}.err').write_text(traceback.format_exc())
    log('FAILED', slug, stage, type(e).__name__, str(e)[:300])


def download_city(slug, steps):
    from rbeb import download as DL
    ok = True
    for s in steps:
        if s == 'cov' and not (city_dir(slug) / 'obt.npz').exists(): continue
        try: DL.STEPS[s](slug)
        except Exception as e: _log_fail(slug, s, e); ok = False
    return slug, ok


def detect_city(slug):
    from rbeb import detect
    try: detect.run_city(slug); return slug, True
    except Exception as e: _log_fail(slug, 'detect', e); return slug, False


def ready(slug, files):
    return all((city_dir(slug) / f).exists() for f in files)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=['download', 'detect', 'labels', 'analyse', 'extras', 'figures', 'all', 'tiles', 'release'])
    ap.add_argument('--only', default='aftermath,location,checks,cycles,lca', help='extras to run')
    ap.add_argument('--cities', default='all'); ap.add_argument('--steps', default=','.join(DL_STEPS))
    ap.add_argument('--workers', type=int, default=cfg()['download']['city_workers']); ap.add_argument('--nboot', type=int, default=None)
    a = ap.parse_args()
    from rbeb.common import tiles
    if a.cities == 'all': slugs = list(cities().slug)                       # the 50 cores
    elif a.cities == 'tiles': slugs = list(tiles().unit)                    # the peripheral tiles
    elif a.cities == 'everything': slugs = list(cities().slug) + list(tiles().unit)
    else: slugs = a.cities.split(',')
    steps = a.steps.split(',')
    if a.stage == 'tiles':
        from rbeb.periphery import make_tiles
        make_tiles(); return
    if a.stage == 'release':                                   # files for the GitHub release (after 'all')
        from rbeb.release import run as release
        release(); return

    if a.stage in ('download', 'all'):
        from rbeb.download import csmd_zip
        if 'csmd' in steps:
            try: csmd_zip()
            except Exception as e: _log_fail('all', 'csmd_zip', e)
        todo = [s for s in slugs if not ready(s, ['obt.npz', 's1.npz', 's2.npz', 'pop.npy', 'csmd.npz', 'cov.npz'])]
        log('download:', len(todo), 'cities to do,', len(slugs) - len(todo), 'already complete')
        if a.workers > 1 and len(todo) > 1:
            # one child process per city, so a crash in one city (GDAL, memory) cannot stop the others
            import subprocess
            from concurrent.futures import ThreadPoolExecutor
            def child(s):
                r = subprocess.run([sys.executable, '-u', __file__, 'download', '--cities', s, '--steps', a.steps, '--workers', '1'])
                return s, r.returncode == 0 and ready(s, ['obt.npz', 's1.npz', 's2.npz', 'pop.npy', 'csmd.npz', 'cov.npz'])
            with ThreadPoolExecutor(a.workers) as ex:
                for fut in as_completed([ex.submit(child, s) for s in todo]):
                    s, ok = fut.result(); log('download done' if ok else 'download incomplete', s)
        else:
            for s in todo: log('download done' if download_city(s, steps)[1] else 'download incomplete', s)

    if a.stage in ('detect', 'all'):
        need = ['obt.npz', 's1.npz', 's2.npz']
        for s in slugs:
            if ready(s, need): detect_city(s)
            else: log('detect: inputs missing for', s)

    from rbeb.common import is_tile
    cores = [s for s in slugs if not is_tile(s)]; tls = [s for s in slugs if is_tile(s)]

    if a.stage in ('labels', 'all'):
        from rbeb import labels
        need = ['events.npz', 'csmd.npz', 'obt.npz', 's1.npz', 's2.npz']
        ok = [s for s in cores if ready(s, need)]
        if ok and (a.stage == 'labels' or not all(ready(s, ['label.npz']) for s in ok)):
            labels.run(ok)                                     # cores: leave-one-city-out
        okt = [s for s in tls if ready(s, need)]
        if okt:
            allcores = [s for s in cities().slug if ready(s, need)]
            labels.run_tiles(allcores, okt)                    # tiles: classifier trained on all cores

    if a.stage in ('analyse', 'all'):
        from rbeb import report
        need = ['events.npz', 'label.npz', 'pop.npy', 'cov.npz']
        okc = [s for s in cores if ready(s, need)]; okt = [s for s in tls if ready(s, need)]
        missing = sorted(set(slugs) - set(okc) - set(okt))
        if missing: log('analyse: skipping units with missing inputs:', missing)
        report.run(okc, okt, a.nboot)
        from rbeb.common import results_dir; log('results written to', results_dir())

    if a.stage in ('extras', 'all'):
        extras(cores, a.only.split(','))

    if a.stage in ('figures', 'all'):
        import runpy
        runpy.run_path(str(Path(__file__).resolve().parent / 'figures' / 'make_all.py'), run_name='__main__')


def extras(cores, only):
    from rbeb import aftermath, checks, cycles, lca, location
    ok = [s for s in cores if ready(s, ['events.npz', 'label.npz', 'cov.npz'])]
    for name, fn in (('aftermath', lambda: aftermath.run(ok)), ('location', lambda: location.run(ok)),
                     ('checks', checks.run), ('cycles', lambda: cycles.run(ok)), ('lca', lambda: lca.run(ok))):
        if name in only:
            try: fn()
            except Exception as e: _log_fail('all', name, e)


if __name__ == '__main__':
    main()
