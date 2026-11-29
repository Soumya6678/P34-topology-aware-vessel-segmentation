"""Failure analysis: error taxonomy per arm + overlays for ALL held-out images (seed 0), not cherry-picked.

Taxonomy (operational, 8-connectivity, thr 0.5, inside FOV):
  spurious  = predicted components that touch no GT vessel pixel (false-positive fragments)
  breaks    = max(0, #predicted components touching GT - #GT components)  (true vessels split into pieces)
  missed thin = GT thin-skeleton pixels not predicted
Overlay colours: white TP, red FN (missed), blue FP.
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from data import load_drive_training, make_folds  # noqa: E402
from metrics import EIGHT, calibre_on_skeleton  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def taxonomy(p, g, thin_sk):
    lab, n = ndi.label(p, structure=EIGHT)
    touch = np.unique(lab[g & p]); touch = touch[touch > 0]
    ng = ndi.label(g, structure=EIGHT)[1]
    return {"spurious": int(n - len(touch)), "breaks": int(max(0, len(touch) - ng)),
            "missed_thin_px": int((thin_sk & ~p).sum()), "thin_px": int(thin_sk.sum())}


def overlay(p, g, fov):
    o = np.zeros(p.shape + (3,))
    o[p & g] = 1; o[~p & g] = [1, 0, 0]; o[p & ~g] = [0.2, 0.5, 1]; o[~fov] = 0.15
    return o


def main(seed=0):
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
    data = load_drive_training(os.path.join(ROOT, cfg["data_root"]))
    folds = make_folds(data.keys(), cfg["n_folds"], cfg["n_val"], cfg["split_seed"])
    ok = lambda a, f: os.path.exists(os.path.join(ROOT, "outputs", "probs", f"{a}_f{f}_s{seed}.npz"))
    folds = [fd for fd in folds if ok("A1", fd["fold"])]
    arms = [a for a in ["A1", "A2", "A3", "A3o", "A4"] if all(ok(a, fd["fold"]) for fd in folds)]
    folds = [fd for fd in folds if all(ok(a, fd["fold"]) for a in arms)]
    rows = []
    odir = os.path.join(ROOT, "figures", "overlays"); os.makedirs(odir, exist_ok=True)
    for fd in folds:
        tc = pd.read_csv(os.path.join(ROOT, "results", "runs", f"A1_f{fd['fold']}_s{seed}", "metrics.csv")).thin_cut.iloc[0]
        probs = {a: np.load(os.path.join(ROOT, "outputs", "probs", f"{a}_f{fd['fold']}_s{seed}.npz")) for a in arms}
        for i in fd["test"]:
            g = data[i][1] & data[i][2]; fov = data[i][2]
            sk, cal = calibre_on_skeleton(g); thin = sk & (cal <= tc)
            fig, ax = plt.subplots(1, len(arms) + 1, figsize=(3 * (len(arms) + 1), 3.2))
            ax[0].imshow(data[i][0], cmap="gray"); ax[0].set_title(f"image {i} (fold {fd['fold']})", fontsize=8)
            for k, a in enumerate(arms):
                p = (probs[a][str(i)].astype(np.float32) >= cfg["threshold"]) & fov
                t = taxonomy(p, g, thin); rows.append({"arm": a, "fold": fd["fold"], "image": i, **t})
                ax[k + 1].imshow(overlay(p, g, fov))
                ax[k + 1].set_title(f"{a}: spurious {t['spurious']}, breaks {t['breaks']}", fontsize=8)
            for x in ax: x.axis("off")
            fig.tight_layout(); fig.savefig(os.path.join(odir, f"img{i:02d}.png"), dpi=110); plt.close(fig)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "tables", "failure_taxonomy_per_image.csv"), index=False)
    s = df.groupby("arm")[["spurious", "breaks", "missed_thin_px", "thin_px"]].mean()
    s["missed_thin_frac"] = s.missed_thin_px / s.thin_px
    s.round(3).to_csv(os.path.join(ROOT, "results", "tables", "failure_taxonomy.csv"))
    print("FAILURE TAXONOMY (seed %d, mean per held-out image)\n" % seed + s.round(3).to_string())
    # zoomed crop of the image with the worst A1 thin recall, for the report
    worst = df[df.arm == "A1"].assign(r=lambda x: x.missed_thin_px / x.thin_px).sort_values("r").iloc[-1]
    i, f = int(worst.image), int(worst.fold)
    probs = {a: np.load(os.path.join(ROOT, "outputs", "probs", f"{a}_f{f}_s{seed}.npz")) for a in arms}
    g = data[i][1] & data[i][2]; fov = data[i][2]
    sl = (slice(150, 400), slice(330, 560))
    fig, ax = plt.subplots(1, len(arms) + 1, figsize=(2.6 * (len(arms) + 1), 2.8))
    ax[0].imshow(data[i][0][sl], cmap="gray"); ax[0].set_title(f"img {i} crop", fontsize=8)
    for k, a in enumerate(arms):
        p = (probs[a][str(i)].astype(np.float32) >= 0.5) & fov
        ax[k + 1].imshow(overlay(p, g, fov)[sl]); ax[k + 1].set_title(a, fontsize=8)
    for x in ax: x.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "fig5_failure_crop.png"), dpi=200)
    print(f"worst-A1-thin-recall image: {i} (fold {f}) -> figures/fig5_failure_crop.png")


if __name__ == "__main__":
    main()
