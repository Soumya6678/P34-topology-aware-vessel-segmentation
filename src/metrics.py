"""Evaluation metrics (all computed on full images, restricted to the FOV, fixed threshold).

Primary : beta0 error |b0(P) - b0(G)| with 8-connectivity, no size filtering;
          thin-vessel centreline recall (GT skeleton pixels with calibre <= fold cutoff).
Secondary: Dice, clDice (hard skeletons, skimage.skeletonize), precision, sensitivity, specificity, AUC.
Calibre at a GT skeleton pixel = 2 * Euclidean distance transform of the GT mask.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

EIGHT = np.ones((3, 3), dtype=int)


def n_components(mask, min_size=0):
    lab, n = ndi.label(mask, structure=EIGHT)
    if min_size <= 0 or n == 0:
        return int(n)
    sizes = np.bincount(lab.ravel())[1:]
    return int((sizes >= min_size).sum())


def remove_small(mask, min_size):
    lab, n = ndi.label(mask, structure=EIGHT)
    if n == 0:
        return mask
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_size
    keep[0] = False
    return keep[lab]


def dice(p, g):
    s = p.sum() + g.sum()
    return 1.0 if s == 0 else 2.0 * (p & g).sum() / s


def cldice(p, g):
    if p.sum() == 0 and g.sum() == 0:
        return 1.0
    sp, sg = skeletonize(p), skeletonize(g)
    tprec = (sp & g).sum() / max(sp.sum(), 1)
    tsens = (sg & p).sum() / max(sg.sum(), 1)
    return 0.0 if tprec + tsens == 0 else 2 * tprec * tsens / (tprec + tsens)


def calibre_on_skeleton(g):
    """Return (skeleton bool, calibre map) for a GT mask."""
    sk = skeletonize(g)
    cal = 2.0 * ndi.distance_transform_edt(g)
    return sk, cal


def calibre_cutoffs(gts, fovs, q_thin=33, q_thick=67):
    vals = []
    for g, f in zip(gts, fovs):
        g = g & f
        sk, cal = calibre_on_skeleton(g)
        vals.append(cal[sk])
    v = np.concatenate(vals)
    return float(np.percentile(v, q_thin)), float(np.percentile(v, q_thick))


def auc(prob, g):
    """Rank-based ROC AUC (Mann-Whitney)."""
    from scipy.stats import rankdata
    pos = g.sum(); neg = g.size - pos
    if pos == 0 or neg == 0:
        return float("nan")
    r = rankdata(prob)
    return float((r[g].sum() - pos * (pos + 1) / 2) / (pos * neg))


def evaluate(prob, gt, fov, thin_cut, thick_cut, thr=0.5):
    g = gt & fov
    p = (prob >= thr) & fov
    tp = (p & g).sum(); fp = (p & ~g).sum(); fn = (~p & g).sum(); tn = (~p & ~g & fov).sum()
    sk, cal = calibre_on_skeleton(g)
    thin = sk & (cal <= thin_cut)
    thick = sk & (cal > thick_cut)
    med = sk & (cal > thin_cut) & (cal <= thick_cut)
    b0p, b0g = n_components(p), n_components(g)
    b0p10, b0g10 = n_components(p, 10), n_components(g, 10)
    return {
        "dice": dice(p, g),
        "cldice": cldice(p, g),
        "b0_pred": b0p, "b0_gt": b0g,
        "b0_err": abs(b0p - b0g),
        "b0_err_min10": abs(b0p10 - b0g10),
        "thin_recall": p[thin].mean() if thin.any() else np.nan,
        "medium_recall": p[med].mean() if med.any() else np.nan,
        "thick_recall": p[thick].mean() if thick.any() else np.nan,
        "skel_recall_all": p[sk].mean() if sk.any() else np.nan,
        "precision": tp / max(tp + fp, 1),
        "sensitivity": tp / max(tp + fn, 1),
        "specificity": tn / max(tn + fp, 1),
        "auc": auc(prob[fov], gt[fov]),
    }
