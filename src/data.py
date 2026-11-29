"""DRIVE loading, preprocessing, fold split and patch sampling.

Preprocessing (identical for every arm):
  green channel -> CLAHE (fixed OpenCV defaults clip=2.0, tile=8x8, NOT tuned)
  -> z-score with mean/std estimated on the fold's TRAINING images inside the FOV only.
"""
import glob
import os

import cv2
import numpy as np
from PIL import Image


def _find(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True))
    return hits


def load_drive_training(root):
    """Return dict id -> (green_clahe uint8 HxW, vessel bool HxW, fov bool HxW) for the 20 labelled images."""
    imgs = _find(root, "*_training.tif")
    if len(imgs) != 20:
        raise FileNotFoundError(f"Expected 20 *_training.tif under {root}, found {len(imgs)}. See README 'Dataset'.")
    out = {}
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    for p in imgs:
        iid = int(os.path.basename(p).split("_")[0])
        man = _find(root, f"{iid}_manual1.gif")
        msk = _find(root, f"{iid}_training_mask.gif")
        if not man or not msk:
            raise FileNotFoundError(f"Missing manual/mask for image {iid}")
        rgb = np.array(Image.open(p).convert("RGB"))
        green = clahe.apply(rgb[:, :, 1])
        ves = np.array(Image.open(man[0]).convert("L")) > 127
        fov = np.array(Image.open(msk[0]).convert("L")) > 127
        out[iid] = (green, ves, fov)
    return out


def make_folds(ids, n_folds=4, n_val=3, seed=2026):
    """Leakage-safe split: 5 held-out per fold, 3 inner-val + 12 train from the rest. Fixed seed -> same for all arms."""
    rng = np.random.RandomState(seed)
    ids = list(sorted(ids))
    perm = list(rng.permutation(ids))
    k = len(ids) // n_folds
    folds = []
    for f in range(n_folds):
        test = sorted(int(i) for i in perm[f * k:(f + 1) * k])
        rest = [int(i) for i in perm if int(i) not in test]
        val = sorted(rest[:n_val])
        train = sorted(rest[n_val:])
        assert not (set(train) & set(val)) and not (set(train) & set(test)) and not (set(val) & set(test))
        folds.append({"fold": f, "train": train, "val": val, "test": test})
    return folds


def norm_stats(data, ids):
    vals = np.concatenate([data[i][0][data[i][2]].astype(np.float32) for i in ids])
    return float(vals.mean()), float(vals.std())


def normalise(green, mean, std):
    return (green.astype(np.float32) - mean) / (std + 1e-6)


class PatchSampler:
    """Random patches whose centre lies inside the FOV; random flips / 90-degree rotations (weak augmentation)."""

    def __init__(self, images, targets, extras, fovs, patch=64, rng=None):
        self.images, self.targets, self.extras, self.fovs = images, targets, extras, fovs
        self.patch = patch
        self.rng = rng or np.random.RandomState(0)
        self.centres = [np.argwhere(f) for f in fovs]

    def sample(self, batch):
        P, h = self.patch, self.patch // 2
        xs, ys, es = [], [], []
        for _ in range(batch):
            k = self.rng.randint(len(self.images))
            img, tgt, ext = self.images[k], self.targets[k], self.extras[k]
            H, W = img.shape
            cy, cx = self.centres[k][self.rng.randint(len(self.centres[k]))]
            y0 = int(np.clip(cy - h, 0, H - P)); x0 = int(np.clip(cx - h, 0, W - P))
            sl = (slice(y0, y0 + P), slice(x0, x0 + P))
            x, y = img[sl], tgt[sl]
            e = [a[sl] for a in ext]
            r = self.rng.randint(4); fl = self.rng.rand() < 0.5
            def aug(a):
                a = np.rot90(a, r)
                return np.ascontiguousarray(a[:, ::-1] if fl else a)
            xs.append(aug(x)); ys.append(aug(y)); es.append([aug(a) for a in e])
        X = np.stack(xs)[:, None].astype(np.float32)
        Y = np.stack(ys)[:, None].astype(np.float32)
        E = [np.stack([e[j] for e in es])[:, None].astype(np.float32) for j in range(len(self.extras[0]))]
        return X, Y, E
