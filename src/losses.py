"""Loss arms.

A1  Dice + BCE                                   (baseline)
A2  (1-a)(Dice+BCE) + a * soft-clDice            (Shit et al., CVPR 2021; soft-skeleton code re-implemented
                                                  from github.com/jocpae/clDice, MIT licence)
A3  Dice + BCE + Skeleton Recall                 (Kirchhoff et al., ECCV 2024; nnU-Net integration uses
                                                  DC+CE + lambda*SkelRecall with lambda=1, tubed (dilated) GT skeleton)
A4  Dice + BCE + thin-weighted Skeleton Recall   (OUR EXTENSION: skeleton pixels of thin vessels get weight 1+beta)
"""
import torch
import torch.nn.functional as F


# ---------- soft skeleton (jocpae/clDice, soft_skeleton.py, 2D case) ----------
def soft_erode(img):
    p1 = -F.max_pool2d(-img, (3, 1), (1, 1), (1, 0))
    p2 = -F.max_pool2d(-img, (1, 3), (1, 1), (0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, (3, 3), (1, 1), (1, 1))


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, iters):
    img1 = soft_open(img)
    skel = F.relu(img - img1)
    for _ in range(iters):
        img = soft_erode(img)
        img1 = soft_open(img)
        delta = F.relu(img - img1)
        skel = skel + F.relu(delta - skel * delta)
    return skel


def soft_dice_loss(p, y, smooth=1.0):
    inter = (p * y).sum()
    return 1 - (2 * inter + smooth) / (p.sum() + y.sum() + smooth)


def soft_cldice_loss(p, y, iters=10, smooth=1.0):
    sp, sy = soft_skel(p, iters), soft_skel(y, iters)
    tprec = ((sp * y).sum() + smooth) / (sp.sum() + smooth)
    tsens = ((sy * p).sum() + smooth) / (sy.sum() + smooth)
    return 1 - 2 * tprec * tsens / (tprec + tsens)


def skeleton_recall_loss(p, skel_w, smooth=1.0):
    """1 - weighted recall of the (tubed) GT skeleton. skel_w = 0 off-skeleton, >0 weights on skeleton."""
    return 1 - ((p * skel_w).sum() + smooth) / (skel_w.sum() + smooth)


def compute_loss(arm, logits, y, extras, cfg):
    p = torch.sigmoid(logits)
    base = F.binary_cross_entropy_with_logits(logits, y) + soft_dice_loss(p, y)
    if arm == "A1":
        return base
    if arm == "A2":
        a = cfg["cldice_alpha"]
        return (1 - a) * base + a * soft_cldice_loss(p, y, cfg["cldice_iters"])
    if arm == "A3":
        return base + cfg["skelrec_lambda"] * skeleton_recall_loss(p, extras[0])   # extras[0] = tubed skeleton (0/1)
    if arm == "A3o":
        return base + cfg["skelrec_lambda"] * skeleton_recall_loss(p, extras[2])   # extras[2] = official clipped tube
    if arm == "A4":
        return base + cfg["skelrec_lambda"] * skeleton_recall_loss(p, extras[1])   # extras[1] = thin-weighted skeleton
    raise ValueError(arm)
