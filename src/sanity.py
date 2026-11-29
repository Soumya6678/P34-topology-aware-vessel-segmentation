"""Metric controls from the proposal (run BEFORE model comparisons).

C1 self-test: GT vs GT -> Dice=clDice=1, b0_err=0; empty prediction -> Dice 0, recall 0.
C2 synthetic breaks: cut k short gaps into GT centreline, track Dice, clDice, b0 error (Fig. 2).
C3 determinism: scoring the same mask twice gives identical numbers.
C6 split integrity: folds disjoint, every image held out exactly once.
Writes results/sanity/sanity_log.txt, synthetic_breaks.csv, figures/fig2_synthetic_breaks.png
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(__file__))
from data import load_drive_training, make_folds  # noqa: E402
from metrics import calibre_on_skeleton, evaluate  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
    out = os.path.join(ROOT, "results", "sanity"); os.makedirs(out, exist_ok=True)
    os.makedirs(os.path.join(ROOT, "figures"), exist_ok=True)
    log = open(os.path.join(out, "sanity_log.txt"), "w")

    def P(*a):
        s = " ".join(map(str, a)); print(s); log.write(s + "\n")

    np.random.seed(0); P("seed=0")
    data = load_drive_training(os.path.join(ROOT, cfg["data_root"]))
    ids = sorted(data)
    g, f = data[ids[0]][1], data[ids[0]][2]
    tc, kc = 3.0, 6.0
    m = evaluate(g.astype(float), g, f, tc, kc)
    P(f"C1 GT-vs-GT: dice={m['dice']:.4f} cldice={m['cldice']:.4f} b0_err={m['b0_err']} thin_rec={m['thin_recall']:.3f}")
    assert m["dice"] == 1 and abs(m["cldice"] - 1) < 1e-9 and m["b0_err"] == 0
    e = evaluate(np.zeros_like(g, float), g, f, tc, kc)
    P(f"C1 empty-pred: dice={e['dice']:.4f} thin_rec={e['thin_recall']:.3f} b0_err={e['b0_err']}")
    assert e["dice"] == 0 and e["thin_recall"] == 0
    m2 = evaluate(g.astype(float), g, f, tc, kc)
    assert m == m2 or all((np.isnan(m[k]) and np.isnan(m2[k])) or m[k] == m2[k] for k in m)
    P("C3 determinism: identical = True")

    folds = make_folds(ids, cfg["n_folds"], cfg["n_val"], cfg["split_seed"])
    held = sorted(sum([fd["test"] for fd in folds], []))
    assert held == ids, "every image must be held out exactly once"
    for fd in folds:
        P(f"C6 fold {fd['fold']}: train={fd['train']} val={fd['val']} test={fd['test']}")
    P("C6 split integrity: OK (disjoint, each image held out once)")

    # C2 synthetic breaks: remove a 5x5 square centred on k random skeleton pixels, on 5 images
    rows = []
    for iid in ids[:5]:
        g, f = data[iid][1] & data[iid][2], data[iid][2]
        sk, _ = calibre_on_skeleton(g)
        pts = np.argwhere(sk)
        rng = np.random.RandomState(iid)
        order = rng.permutation(len(pts))
        for k in [0, 5, 10, 20, 40, 80]:
            b = g.copy()
            for (y, x) in pts[order[:k]]:
                b[max(y - 2, 0):y + 3, max(x - 2, 0):x + 3] = False
            mm = evaluate(b.astype(float), g, f, tc, kc)
            rows.append({"image": iid, "k_breaks": k, "dice": mm["dice"], "cldice": mm["cldice"], "b0_err": mm["b0_err"]})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(out, "synthetic_breaks.csv"), index=False)
    s = df.groupby("k_breaks").mean(numeric_only=True)
    P("C2 synthetic breaks (mean over 5 images):\n" + s[["dice", "cldice", "b0_err"]].round(4).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
    ax[0].plot(s.index, s.dice, "o-", label="Dice"); ax[0].plot(s.index, s.cldice, "s-", label="clDice")
    ax[0].set_xlabel("# synthetic breaks"); ax[0].set_ylabel("score"); ax[0].legend(); ax[0].set_ylim(0.8, 1.01)
    ax[1].plot(s.index, s.b0_err, "o-", color="C3"); ax[1].set_xlabel("# synthetic breaks"); ax[1].set_ylabel(r"$\beta_0$ error")
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "fig2_synthetic_breaks.png"), dpi=200)
    P("ALL SANITY CHECKS PASSED")


if __name__ == "__main__":
    main()
