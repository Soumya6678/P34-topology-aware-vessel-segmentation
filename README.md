# P34 — Topology-Aware Retinal Vessel Segmentation (UCS532 Open Challenge)

**Team:** Soumya Smita Sahoo (1024240041), Himasri Chadalavada (1024240038)

## Problem
A vessel map with tiny breaks is useless for clinical graph analysis even if pixel Dice is high.
We segment retinal vessels on DRIVE and **explicitly measure topological correctness**: connected-component
(β₀) error ("connectivity breaks / fragments"), thin-vessel centreline recall reported **separately** from thick-vessel recall,
plus Dice and clDice. We compare a plain U-Net (Dice+BCE) against two published topology-aware losses
(soft-clDice, CVPR'21; Skeleton Recall, ECCV'24 — the SOTA we challenge) and one small extension of our own
(thin-weighted Skeleton Recall).

| Arm | Loss | Role |
|---|---|---|
| A1 | Dice + BCE | baseline (plain U-Net) |
| A2 | 0.5(Dice+BCE) + 0.5 soft-clDice | SOTA 1 (Shit et al. 2021) |
| A3 | Dice + BCE + Skeleton Recall | SOTA 2 (Kirchhoff et al. 2024) |
| A4 | Dice + BCE + thin-weighted Skeleton Recall (β=2) | **our extension**; A4 vs A3 is the ablation |

## Dataset (not included in this repo)
* **DRIVE** — https://drive.grand-challenge.org/ (mirror used: https://www.kaggle.com/datasets/andrewmvd/drive-digital-retinal-images-for-vessel-extraction).
* **Subset used:** the 20 annotated *training* images (`21–40_training.tif`, `1st_manual`, FOV `mask`). Official test labels
  are not publicly downloadable, so — as pre-declared in our proposal — we use **4-fold cross-validation** over these 20
  images (per fold: 12 train / 3 inner-val / 5 held-out; split seed 2026; folds printed in every log and in `results/sanity/sanity_log.txt`).
* Put the unzipped data anywhere under `data/DRIVE/` (searched recursively).

## Reproduce (one command)
```bash
pip install -r requirements.txt
bash run_all.sh                 # seeds "0"  (what the report's main table uses — see RESULTS below)
SEEDS="0 1 2" bash run_all.sh   # full 3-seed grid if you have the time
```
`run_all.sh` runs: metric sanity checks → training grid (A1–A4 × 4 folds × seeds, 3 parallel CPU jobs) →
`src/aggregate.py` (main table, paired differences, S1–S4 decision, ablation, sensitivity, figures) → `src/failure.py`
(error taxonomy + overlays for every held-out image). Seeds are fixed and printed at the top of every run log
(`results/runs/<arm>_f<fold>_s<seed>/log.txt`).

## Hardware + runtime
RESULTS_HARDWARE

## Results
RESULTS_TABLE

## Repository layout
```
configs/default.yaml   frozen hyper-parameters (same for all arms)
src/data.py            DRIVE loading, CLAHE green channel, fold split, patch sampler
src/model.py           4-level U-Net
src/losses.py          Dice+BCE, soft-clDice, Skeleton Recall, thin-weighted Skeleton Recall
src/metrics.py         Dice, clDice, beta0 error, thin/medium/thick recall, precision, sensitivity, AUC
src/sanity.py          C1/C2/C3/C6 metric controls + synthetic-break figure
src/train.py           one (arm, fold, seed) run
src/run_grid.py        parallel grid runner
src/aggregate.py       tables + figures
src/failure.py         failure taxonomy + overlays
results/               per-run logs/metrics, tables, sanity log (committed)
figures/               all figures used in the report/slides
```

## Credits (reused code / data / ideas)
* U-Net architecture: Ronneberger et al., MICCAI 2015 (re-implemented).
* soft-skeleton / soft-clDice: re-implemented from https://github.com/jocpae/clDice (MIT licence), Shit et al., CVPR 2021.
* Skeleton Recall loss: formulation from Kirchhoff et al., ECCV 2024, https://github.com/MIC-DKFZ/Skeleton-Recall (re-implemented for 2D, 3×3 tubed skeleton).
* Skeletonisation: scikit-image `skeletonize`; connected components / distance transform: SciPy.
* DRIVE dataset: Staal et al., IEEE TMI 2004.

## AI-use declaration
We used Anthropic's Claude (Claude Code, model Opus 5.5) to help write the code in this repository, the README, and
drafts of the report and slides. The research question, hypotheses, success criteria and protocol come from our
own proposal (18 Oct 2026). We ran every experiment ourselves and checked the outputs. All reported numbers come from the logs in `results/`.
Both team members have read and can explain the code.
