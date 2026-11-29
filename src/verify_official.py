"""Run the OFFICIAL clDice and Skeleton-Recall code side by side with our re-implementation and compare outputs.

Needs the official repos cloned into third_party/ (see README):
  git clone --depth 1 https://github.com/jocpae/clDice.git            third_party/clDice
  git clone --depth 1 https://github.com/MIC-DKFZ/Skeleton-Recall.git third_party/Skeleton-Recall
Writes results/verify_official/verify_log.txt
"""
import importlib.util
import os
import sys
import types

import numpy as np
import torch
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TP = os.path.join(ROOT, "third_party")
sys.path.insert(0, os.path.dirname(__file__))
from data import load_drive_training  # noqa: E402
from losses import skeleton_recall_loss, soft_cldice_loss, soft_dice_loss, soft_skel  # noqa: E402
from metrics import calibre_on_skeleton, cldice as our_cldice_metric  # noqa: E402
from train import skeleton_targets  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


# --- minimal stubs so the official files import without installing nnU-Net / batchgeneratorsv2 (code itself untouched)
for mod in ["nnunetv2", "nnunetv2.utilities", "nnunetv2.utilities.ddp_allgather", "batchgeneratorsv2",
            "batchgeneratorsv2.transforms", "batchgeneratorsv2.transforms.base", "batchgeneratorsv2.transforms.base.basic_transform"]:
    sys.modules.setdefault(mod, types.ModuleType(mod))
sys.modules["nnunetv2.utilities.ddp_allgather"].AllGatherGrad = None
sys.modules["batchgeneratorsv2.transforms.base.basic_transform"].SegOnlyTransform = object
import skimage.morphology as skm  # noqa: E402
if not hasattr(skm, "skeletonize_3d"):
    skm.skeletonize_3d = skm.skeletonize  # removed in new scikit-image; only used for 3-D inputs

pkg = types.ModuleType("cldice_pt"); pkg.__path__ = [os.path.join(TP, "clDice", "cldice_loss", "pytorch")]; sys.modules["cldice_pt"] = pkg
off_skel = load("cldice_pt.soft_skeleton", os.path.join(TP, "clDice", "cldice_loss", "pytorch", "soft_skeleton.py"))
off_cl = load("cldice_pt.cldice", os.path.join(TP, "clDice", "cldice_loss", "pytorch", "cldice.py"))
off_metric = load("cldice_metric_off", os.path.join(TP, "clDice", "cldice_metric", "cldice.py"))
off_sr = load("sr_dice", os.path.join(TP, "Skeleton-Recall", "skeleton_recall", "training", "loss", "dice.py"))
off_tr = load("sr_skel", os.path.join(TP, "Skeleton-Recall", "skeleton_recall", "training", "data_augmentation", "skeletonization.py"))


def main():
    out = os.path.join(ROOT, "results", "verify_official"); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "verify_log.txt"), "w")

    def P(s):
        print(s); log.write(s + "\n")

    torch.manual_seed(0); np.random.seed(0); P("seed=0")
    cfg = yaml.safe_load(open(os.path.join(ROOT, "configs", "default.yaml")))
    data = load_drive_training(os.path.join(ROOT, cfg["data_root"]))
    ids = sorted(data)[:5]
    worst = {}
    def upd(k, v): worst[k] = max(worst.get(k, 0.0), float(v))
    for i in ids:
        g = (data[i][1] & data[i][2]).astype(np.float32)
        y = torch.from_numpy(g)[None, None]
        # a realistic "prediction": blurred, noisy GT probabilities
        p = torch.clamp(torch.nn.functional.avg_pool2d(y, 5, 1, 2) + 0.15 * torch.rand_like(y), 0, 1)
        # 1) soft skeleton (official SoftSkeletonize(num_iter=10), as hard-coded in their soft_cldice)
        upd("soft_skeleton", (off_skel.SoftSkeletonize(num_iter=10)(p) - soft_skel(p, 10)).abs().max())
        # 2) soft-clDice loss and soft Dice
        upd("soft_cldice_loss", abs(off_cl.soft_cldice()(y, p) - soft_cldice_loss(p, y, 10)))
        upd("soft_dice", abs(off_cl.soft_dice(y, p) - soft_dice_loss(p, y)))
        upd("dice+cldice (alpha .5)", abs(off_cl.soft_dice_cldice(alpha=0.5)(y, p) -
                                          (0.5 * soft_dice_loss(p, y) + 0.5 * soft_cldice_loss(p, y, 10))))
        # 3) clDice metric on binary masks
        pb = (p[0, 0].numpy() > 0.5); gb = g > 0
        upd("clDice metric", abs(off_metric.clDice(pb, gb) - our_cldice_metric(pb, gb)))
        # 4) Skeleton Recall loss with an identical skeleton target (batch_dice=True == our pooled sum)
        tube_off = off_tr.SkeletonTransform(do_tube=True)._add_skeleton(torch.from_numpy(g.astype(np.int16))[None])[1].numpy()
        tube_ours, _, tube_a3o = skeleton_targets(data[i][1], data[i][2], 99, 0)
        upd("A3o tube vs official SkeletonTransform", np.abs((tube_off > 0).astype(float) - tube_a3o).max())
        S = torch.from_numpy(tube_off.astype(np.float32))[None, None]
        off_loss = off_sr.SoftSkeletonRecallLoss(apply_nonlin=None, batch_dice=True, do_bg=False, ddp=False)(
            torch.cat([1 - p, p], 1), S)
        upd("SkelRecall loss (ours = 1 + official)", abs((1 + off_loss) - skeleton_recall_loss(p, S)))
        # 5) tube footprint difference (official: diamond radius 2; ours: 3x3 square)
        P(f"img {i}: tube pixels official={int(tube_off.sum())} ours={int(tube_ours.sum())} "
          f"IoU={((tube_off > 0) & (tube_ours > 0)).sum() / ((tube_off > 0) | (tube_ours > 0)).sum():.3f}")
    P("MAX ABS DIFFERENCE official vs ours over 5 DRIVE images:")
    for k, v in worst.items():
        P(f"  {k:40s} {v:.2e}  {'MATCH' if v < 1e-5 else 'DIFFERS'}")
    P("Note: official SkeletonRecall returns -recall, ours 1-recall (same gradient). Official default batch_dice=False\n"
      "averages recall per sample; we pool over the batch (= batch_dice=True). Official tube = diamond radius 2 CLIPPED\n"
      "to the vessel mask; our A3/A4 tube = 3x3 square NOT clipped (extends into background around thin vessels).\n"
      "Arm A3o uses the official tube (verified identical above) to measure the effect of this deviation.")


if __name__ == "__main__":
    main()
