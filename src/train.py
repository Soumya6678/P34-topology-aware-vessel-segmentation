"""Train + evaluate one (arm, fold, seed) run.

Usage: python src/train.py --arm A1 --fold 0 --seed 0 [--config configs/default.yaml] [--iters N]
Writes results/runs/<arm>_f<fold>_s<seed>/{metrics.csv, log.txt, val_curve.csv}
and outputs/probs/<arm>_f<fold>_s<seed>.npz (probability maps, git-ignored).
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import yaml
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
from data import PatchSampler, load_drive_training, make_folds, norm_stats, normalise  # noqa: E402
from losses import compute_loss  # noqa: E402
from metrics import calibre_cutoffs, calibre_on_skeleton, dice, evaluate  # noqa: E402
from model import UNet  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


@torch.no_grad()
def predict(model, x):
    """Full-image inference: pad to a multiple of 16, return probability map."""
    model.eval()
    H, W = x.shape
    ph, pw = (-H) % 16, (-W) % 16
    xp = np.pad(x, ((0, ph), (0, pw)), mode="reflect")
    out = torch.sigmoid(model(torch.from_numpy(xp)[None, None].float()))[0, 0, :H, :W].numpy()
    model.train()
    return out


def skeleton_targets(gt, fov, thin_cut, beta):
    g = gt & fov
    sk, cal = calibre_on_skeleton(g)
    tube = ndi.binary_dilation(sk, structure=np.ones((3, 3)))
    thin = ndi.binary_dilation(sk & (cal <= thin_cut), structure=np.ones((3, 3)))
    # official Skeleton-Recall tube (MIC-DKFZ SkeletonTransform): diamond radius 2, clipped to the vessel mask
    diamond = ndi.iterate_structure(ndi.generate_binary_structure(2, 1), 2)
    tube_off = ndi.binary_dilation(sk, structure=diamond) & g
    return tube.astype(np.float32), (tube + beta * thin).astype(np.float32), tube_off.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["A1", "A2", "A3", "A4", "A3o"])
    ap.add_argument("--fold", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "default.yaml"))
    ap.add_argument("--iters", type=int, default=None)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    if args.iters:
        cfg["iters"] = args.iters
    torch.set_num_threads(cfg["threads"])
    name = f"{args.arm}_f{args.fold}_s{args.seed}{args.tag}"
    rdir = os.path.join(ROOT, "results", "runs", name); os.makedirs(rdir, exist_ok=True)
    pdir = os.path.join(ROOT, "outputs", "probs"); os.makedirs(pdir, exist_ok=True)
    logf = open(os.path.join(rdir, "log.txt"), "w")

    def log(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()

    log(f"RUN {name} | seed={args.seed} | torch={torch.__version__} | threads={cfg['threads']}")
    log("CONFIG " + json.dumps(cfg))
    set_seed(args.seed)

    data = load_drive_training(os.path.join(ROOT, cfg["data_root"]))
    folds = make_folds(data.keys(), cfg["n_folds"], cfg["n_val"], cfg["split_seed"])
    fd = folds[args.fold]
    log(f"SPLIT train={fd['train']} val={fd['val']} test={fd['test']}")
    mean, std = norm_stats(data, fd["train"])
    thin_cut, thick_cut = calibre_cutoffs([data[i][1] for i in fd["train"]], [data[i][2] for i in fd["train"]],
                                          cfg["thin_q"], cfg["thick_q"])
    log(f"NORM mean={mean:.3f} std={std:.3f} | CALIBRE thin<= {thin_cut:.3f}px thick> {thick_cut:.3f}px (train imgs only)")

    X = {i: normalise(data[i][0], mean, std) for i in data}
    imgs = [X[i] for i in fd["train"]]
    tgts = [(data[i][1] & data[i][2]).astype(np.float32) for i in fd["train"]]
    fovs = [data[i][2] for i in fd["train"]]
    extras = [list(skeleton_targets(data[i][1], data[i][2], thin_cut, cfg["thin_beta"])) for i in fd["train"]]
    sampler = PatchSampler(imgs, tgts, extras, fovs, cfg["patch"], np.random.RandomState(args.seed))

    model = UNet(cfg["unet_base"], cfg["unet_levels"])
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["iters"])
    best, best_state, curve = -1, None, []
    t0 = time.time(); run_loss = 0.0
    for it in range(1, cfg["iters"] + 1):
        xb, yb, eb = sampler.sample(cfg["batch"])
        logits = model(torch.from_numpy(xb))
        loss = compute_loss(args.arm, logits, torch.from_numpy(yb), [torch.from_numpy(e) for e in eb], cfg)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        run_loss += loss.item()
        if it % cfg["eval_every"] == 0 or it == cfg["iters"]:
            vd = np.mean([dice((predict(model, X[i]) >= cfg["threshold"]) & data[i][2], data[i][1] & data[i][2])
                          for i in fd["val"]])
            curve.append({"iter": it, "train_loss": run_loss / cfg["eval_every"], "val_dice": vd})
            log(f"it {it:5d} loss {run_loss / cfg['eval_every']:.4f} valDice {vd:.4f} t={time.time() - t0:.0f}s")
            run_loss = 0.0
            if vd > best:
                best = vd; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    pd.DataFrame(curve).to_csv(os.path.join(rdir, "val_curve.csv"), index=False)

    rows, probs = [], {}
    for i in fd["test"]:  # held-out fold: scored exactly once with the frozen checkpoint
        pr = predict(model, X[i]); probs[str(i)] = pr.astype(np.float16)
        for thr in cfg["sens_thresholds"]:
            m = evaluate(pr, data[i][1], data[i][2], thin_cut, thick_cut, thr)
            rows.append({"arm": args.arm, "fold": args.fold, "seed": args.seed, "image": i, "thr": thr,
                         "thin_cut": thin_cut, "thick_cut": thick_cut, **m})
    df = pd.DataFrame(rows); df.to_csv(os.path.join(rdir, "metrics.csv"), index=False)
    np.savez_compressed(os.path.join(pdir, name + ".npz"), **probs)
    p = df[df.thr == cfg["threshold"]]
    log(f"BEST valDice {best:.4f} | train_time {train_time:.0f}s | TEST dice {p.dice.mean():.4f} cldice {p.cldice.mean():.4f} "
        f"b0_err {p.b0_err.mean():.1f} thin_rec {p.thin_recall.mean():.4f} thick_rec {p.thick_recall.mean():.4f}")
    logf.close()


if __name__ == "__main__":
    main()
