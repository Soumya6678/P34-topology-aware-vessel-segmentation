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
| A3o | A3 with the official Skeleton-Recall tube (diamond r=2, clipped to mask) | added after the official-code check (`src/verify_official.py`) revealed our tube deviation |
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
bash run_all.sh                 # seed 0, arms A1 A2 A3 A3o A4 x 4 folds
SEEDS="0 1 2" bash run_all.sh   # the seeds listed under Results (see results/tables/used_seeds.json)
```
`run_all.sh` runs: metric sanity checks → training grid (A1–A4 × 4 folds × seeds, 3 parallel CPU jobs) →
`src/aggregate.py` (main table, paired differences, S1–S4 decision, ablation, sensitivity, figures) → `src/failure.py`
(error taxonomy + overlays for every held-out image). Seeds are fixed and printed at the top of every run log
(`results/runs/<arm>_f<fold>_s<seed>/log.txt`).

<!--RESULTS_START-->
## Hardware + runtime
* 12th Gen Intel(R) Core(TM) i5-1235U (CPU only, no GPU), PyTorch 2.10.0+cpu, Python 3.12.4.
* 60 training runs, mean 17.3 min per run (3 in parallel, 4 threads each); one seed (20 runs: 5 arms x 4 folds) takes about 1.9 h wall-clock on this laptop; no GPU needed.

## Results
DRIVE 4-fold CV, 20 held-out images, threshold 0.5, seeds [0, 1, 2]. Mean ± SD over seeds. Produced by `src/aggregate.py` -> `results/tables/`.

| Arm | Method | Dice % | clDice % | β0 error ↓ | thin recall % | thick recall % | precision % |
|---|---|---|---|---|---|---|---|
| A1 | U-Net Dice+BCE (baseline) | 79.37 ± 0.25 | 79.98 | 105.2 ± 5.9 | 50.39 ± 0.98 | 96.54 | 80.09 |
| A2 | + soft-clDice [SOTA] | 79.45 ± 0.04 | 82.33 | 47.9 ± 3.0 | 58.29 ± 1.71 | 97.20 | 78.13 |
| A3 | + Skeleton Recall [SOTA] | 76.64 ± 0.16 | 82.59 | 66.9 ± 5.6 | 71.37 ± 1.85 | 97.69 | 68.70 |
| A3o | + Skeleton Recall, official tube | 78.57 ± 0.10 | 81.83 | 91.2 ± 11.8 | 63.92 ± 1.15 | 97.49 | 73.25 |
| A4 | + thin-weighted SkelRecall (ours) | 75.12 ± 0.33 | 82.19 | 69.3 ± 8.4 | 75.28 ± 0.33 | 98.18 | 65.50 |

Paired vs A1 and pre-declared criteria (S1 β0 −20 %, S2 Dice ≥ −1 pp, S3 thin +3 pp, S4 ≥3/4 folds):

| Arm | Δβ0 error | ΔDice pp | Δthin pp | Δthick pp | S1 | S2 | S3 | S4 |
|---|---|---|---|---|---|---|---|---|
| A2 | -54.5 % | +0.08 | +7.90 | +0.66 | ✓ | ✓ | ✓ | ✓ |
| A3 | -36.4 % | -2.73 | +20.98 | +1.15 | ✓ | ✗ | ✓ | ✓ |
| A3o | -13.2 % | -0.81 | +13.53 | +0.95 | ✗ | ✓ | ✓ | ✓ |
| A4 | -34.1 % | -4.26 | +24.89 | +1.64 | ✓ | ✗ | ✓ | ✓ |

Official-code check: `results/verify_official/verify_log.txt` (our losses/metric = official clDice and Skeleton-Recall code, max |diff| = 0). Report: `report/P34_report.pdf`, slides: `report/P34_slides.pptx`.
<!--RESULTS_END-->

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
src/make_report.py     report PDF;  src/make_latex.py  same report in the official CVPR LaTeX kit (report/latex, Overleaf zip)
src/make_slides.py     10-slide PPTX;  src/verify_official.py  official clDice / Skeleton-Recall code vs ours
finalize.py            tables -> report/slides/LaTeX -> submission ZIP -> git commit
results/               per-run logs/metrics, tables, sanity log (committed)
figures/               all figures used in the report/slides
```

## Credits (reused code / data / ideas)
* U-Net architecture: Ronneberger et al., MICCAI 2015 (re-implemented).
* soft-skeleton / soft-clDice: re-implemented from https://github.com/jocpae/clDice (MIT licence), Shit et al., CVPR 2021.
* Skeleton Recall loss: formulation from Kirchhoff et al., ECCV 2024, https://github.com/MIC-DKFZ/Skeleton-Recall (re-implemented for 2D, 3×3 tubed skeleton).
* Skeletonisation: scikit-image `skeletonize`; connected components / distance transform: SciPy.
* DRIVE dataset: Staal et al., IEEE TMI 2004.
* CVPR LaTeX style files (`report/latex/cvpr.sty`, `preamble.tex`, `ieeenat_fullname.bst`): official author kit https://github.com/cvpr-org/author-kit.

## AI-use declaration
We used Anthropic's Claude (Claude Code, model Opus 5.5) to help write the code in this repository, the README, and
drafts of the report and slides. The research question, hypotheses, success criteria and protocol come from our
own proposal (18 Oct 2026). We ran every experiment ourselves and checked the outputs. All reported numbers come from the logs in `results/`.
Both team members have read and can explain the code.
