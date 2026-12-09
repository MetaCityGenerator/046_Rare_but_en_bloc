"""Informal-settlement labels from building form before removal.

A gradient-boosted classifier predicts the CSMD deprived label from 36 features measured in 2016-17. It is trained on
cells built in 2016-17 that stay built (class 1) and evaluated leave-one-city-out; each city is predicted by the model
that never saw it. The probability is thresholded per city so that the informal share of stable built cells equals
CSMD's. Writes data/cities/<slug>/label.npz (prob, label: -1 outside CSMD coverage or not built in 2016-17, 0 other,
1 informal) and results/labels_loco_auc.csv."""
import warnings

import numpy as np
import pandas as pd
from scipy.ndimage import uniform_filter

warnings.filterwarnings('ignore', category=RuntimeWarning)
from .common import cfg, city_dir, log, results_dir
from .detect import coverage, hyst

NAMES = []


def features(slug):
    c = city_dir(slug); z = np.load(c / 'obt.npz'); k = cfg()['grid']['cell_k']
    P = z['P'][:2].astype(np.float32) / 200; H = z['H'][:2].astype(np.float32); T, N, _ = P.shape; n = N // k
    F = coverage(slug); S = hyst(F); f = F[:2].mean(0)
    Hb = np.where(P >= .5, H, np.nan).reshape(2, n, k, n, k)
    with np.errstate(all='ignore'):
        h = np.nan_to_num(np.nanmean(Hb, axis=(0, 2, 4))); hsd = np.nan_to_num(np.nanstd(Hb, axis=(0, 2, 4)))
    tex = P.reshape(2, n, k, n, k).std((2, 4)).mean(0)
    cnt = z['count2017']
    R2 = np.load(c / 's2.npz')['R'][:2]
    with np.errstate(all='ignore'): s2 = np.nanmean(R2, 0)
    s2 = np.nan_to_num(s2, nan=float(np.nanmedian(s2)))
    VV = np.load(c / 's1.npz')['VV'][:2]
    with np.errstate(all='ignore'): vv = np.nan_to_num(np.nanmean(VV, 0), nan=float(np.nanmedian(VV)))
    ft = {'f': f, 'h': h, 'hsd': hsd, 'tex': tex, 'cnt': cnt, 'size': f * 625 / np.maximum(cnt, .2), 'vv': vv}
    for b, nm in enumerate(['b02', 'b04', 'b08', 'b11']): ft[nm] = s2[b]
    ft['ndvi'] = (s2[2] - s2[1]) / np.maximum(s2[2] + s2[1], 1)
    occ = (f > .2).astype(float)
    for w in cfg()['labels']['windows']:
        fm = uniform_filter(f, w); cm = uniform_filter(cnt, w); om = np.maximum(uniform_filter(occ, w), 1e-3)
        ft[f'f_{w}'] = fm; ft[f'cnt_{w}'] = cm; ft[f'size_{w}'] = fm * 625 / np.maximum(cm, .05)
        ft[f'h_{w}'] = uniform_filter(h * occ, w) / om
        ft[f'hsd_{w}'] = np.sqrt(np.maximum(uniform_filter(h ** 2 * occ, w) / om - ft[f'h_{w}'] ** 2, 0))
        ft[f'ndvi_{w}'] = uniform_filter(ft['ndvi'], w); ft[f'vv_{w}'] = uniform_filter(vv, w); ft[f'b11_{w}'] = uniform_filter(s2[3], w)
    global NAMES; NAMES = list(ft)
    X = np.stack([ft[k].ravel() for k in NAMES], 1).astype(np.float32)
    return X, (S[0] & S[1]).ravel()


def _clf():
    from sklearn.ensemble import HistGradientBoostingClassifier
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=.08, max_leaf_nodes=31, class_weight='balanced', random_state=0)


def run(slugs):
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(0); per = cfg()['labels']['per_class_train']; tr = {}
    for s in slugs:
        X, built = features(s); lab = np.load(city_dir(s) / 'csmd.npz')['label'].ravel()
        cls = np.load(city_dir(s) / 'events.npz')['cls']
        idx = np.where(built & (cls == 1) & (lab >= 0))[0]
        pick = np.concatenate([rng.choice(idx[lab[idx] == v], min(per, (lab[idx] == v).sum()), replace=False)
                               for v in (0, 1) if (lab[idx] == v).sum() > 0])
        tr[s] = (X[pick], lab[pick]); log('label features', s, len(pick))
    rows = []
    for s in slugs:
        others = [t for t in slugs if t != s]
        m = _clf().fit(np.concatenate([tr[t][0] for t in others]), np.concatenate([tr[t][1] for t in others]))
        X, built = features(s); cs = np.load(city_dir(s) / 'csmd.npz'); lab = cs['label'].ravel()
        cls = np.load(city_dir(s) / 'events.npz')['cls']
        prob = np.full(len(built), np.nan, np.float32); bi = np.where(built)[0]; prob[bi] = m.predict_proba(X[bi])[:, 1]
        te = built & (lab >= 0); y = lab[te]
        auc = roc_auc_score(y, prob[te]) if 0 < y.mean() < 1 else np.nan
        st = np.isfinite(prob) & (cls == 1) & (lab >= 0); prev = (lab[st] == 1).mean()
        thr = np.quantile(prob[st], 1 - prev) if prev > 0 else np.inf
        out = np.full(len(built), -1, np.int8); ok = np.isfinite(prob) & (lab >= 0); out[ok] = (prob[ok] >= thr).astype(np.int8)
        np.savez_compressed(city_dir(s) / 'label.npz', prob=prob, label=out, threshold=thr, csmd_prevalence=prev)
        rows.append(dict(city=s, auc=auc, csmd_prevalence=prev, label_share_built=float((out[built] == 1).mean())))
        log('LOCO', s, 'AUC', round(auc, 3))
    d = pd.DataFrame(rows); d.to_csv(results_dir() / 'labels_loco_auc.csv', index=False)
    log('median LOCO AUC', round(float(d.auc.median()), 3))
    return d


def _threshold_and_save(slug, prob, built):
    """Per-unit threshold: informal share of stable built cells equals CSMD's (Methods)."""
    lab = np.load(city_dir(slug) / 'csmd.npz')['label'].ravel(); cls = np.load(city_dir(slug) / 'events.npz')['cls']
    st = np.isfinite(prob) & (cls == 1) & (lab >= 0); prev = float((lab[st] == 1).mean()) if st.any() else 0.0
    thr = np.quantile(prob[st], 1 - prev) if prev > 0 else np.inf
    out = np.full(len(built), -1, np.int8); ok = np.isfinite(prob) & (lab >= 0); out[ok] = (prob[ok] >= thr).astype(np.int8)
    np.savez_compressed(city_dir(slug) / 'label.npz', prob=prob, label=out, threshold=thr, csmd_prevalence=prev)
    return out, prev


def run_tiles(cores, tiles):
    """Peripheral tiles: one classifier trained on all cores (same sampling), thresholded per tile."""
    import pickle
    rng = np.random.default_rng(0); per = cfg()['labels']['per_class_train']; Xs, ys = [], []
    for s in cores:
        X, built = features(s); lab = np.load(city_dir(s) / 'csmd.npz')['label'].ravel(); cls = np.load(city_dir(s) / 'events.npz')['cls']
        idx = np.where(built & (cls == 1) & (lab >= 0))[0]
        pick = np.concatenate([rng.choice(idx[lab[idx] == v], min(per, (lab[idx] == v).sum()), replace=False)
                               for v in (0, 1) if (lab[idx] == v).sum() > 0])
        Xs.append(X[pick]); ys.append(lab[pick])
    m = _clf().fit(np.concatenate(Xs), np.concatenate(ys))
    from .common import data_dir
    (data_dir() / 'derived').mkdir(exist_ok=True)
    pickle.dump(dict(clf=m, names=NAMES), open(data_dir() / 'derived' / 'classifier_all_cores.pkl', 'wb'))
    for t in tiles:
        X, built = features(t); prob = np.full(len(built), np.nan, np.float32); bi = np.where(built)[0]
        if len(bi): prob[bi] = m.predict_proba(X[bi])[:, 1]
        _, prev = _threshold_and_save(t, prob, built); log('tile label', t, 'CSMD prevalence', round(prev, 3))


def load(slug):
    return np.load(city_dir(slug) / 'label.npz')['label']
