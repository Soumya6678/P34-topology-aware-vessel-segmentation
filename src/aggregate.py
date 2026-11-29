"""Aggregate all runs -> main table, paired differences vs A1, S1-S4 decision, ablation, sensitivity, figures.

Every number in the report is printed here and written to results/tables/ (traceable to results/runs/*/metrics.csv).
"""
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = os.path.join(ROOT, "results", "tables"); os.makedirs(TAB, exist_ok=True)
FIG = os.path.join(ROOT, "figures"); os.makedirs(FIG, exist_ok=True)
NAMES = {"A1": "U-Net Dice+BCE (baseline)", "A2": "+ soft-clDice [SOTA]", "A3": "+ Skeleton Recall [SOTA]", "A3o": "+ Skeleton Recall, official tube",
         "A4": "+ thin-weighted SkelRecall (ours)"}
METRICS = ["dice", "cldice", "b0_err", "thin_recall", "medium_recall", "thick_recall", "precision", "sensitivity", "auc"]


def boot_ci(x, n=5000, seed=0):
    rng = np.random.RandomState(seed); x = np.asarray(x)
    m = rng.choice(x, (n, len(x))).mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "results", "runs", "*", "metrics.csv")))
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = open(os.path.join(TAB, "summary.txt"), "w")

    def P(s=""):
        print(s); out.write(s + "\n")

    # keep only seeds where EVERY arm finished on EVERY fold (partially finished seeds are ignored, never mixed in)
    # arms = those finished on all 4 folds for seed 0 (an unfinished arm is dropped, never partially reported)
    s0 = df[(df.seed == 0) & (df.thr == 0.5)][["arm", "fold"]].drop_duplicates()
    all_arms = sorted(a for a, g in s0.groupby("arm") if g.fold.nunique() == 4)
    df = df[df.arm.isin(all_arms)]; n_cells = len(all_arms) * 4
    done = df[df.thr == 0.5].groupby("seed").apply(lambda x: x[["arm", "fold"]].drop_duplicates().shape[0])
    used = sorted(int(s) for s in done[done == n_cells].index)
    df = df[df.seed.isin(used)]
    files = [f for f in files if int(f.replace("\\", "/").split("/")[-2].split("_s")[-1]) in used]
    json.dump({"seeds_used": used, "arms": all_arms}, open(os.path.join(TAB, "used_seeds.json"), "w"))
    P(f"runs loaded: {len(files)}  seeds used (complete): {used}  folds: {sorted(df.fold.unique())}")
    P("thin/thick calibre cutoffs per fold (px): " + df.groupby("fold")[["thin_cut", "thick_cut"]].first().round(3).to_string())
    arms = [a for a in ["A1", "A2", "A3", "A3o", "A4"] if a in df.arm.unique()]
    seeds = sorted(df.seed.unique())
    # use only (fold, seed) combos where all arms completed -> fully paired comparison
    comp = df[df.thr == 0.5].groupby(["fold", "seed"]).arm.nunique()
    full = comp[comp == len(arms)].index
    d = df[df.set_index(["fold", "seed"]).index.isin(full)]
    P(f"complete matched (fold,seed) cells: {len(full)}")
    d5 = d[d.thr == 0.5]

    # ---- main table: mean over held-out images; spread = SD of per-(seed) means if >1 seed else SD over folds
    rows = []
    for a in arms:
        x = d5[d5.arm == a]
        r = {"arm": a, "method": NAMES[a]}
        grp = "seed" if len(seeds) > 1 else "fold"
        for m in METRICS:
            r[m] = x[m].mean(); r[m + "_sd"] = x.groupby(grp)[m].mean().std()
        r["b0_pred"] = x.b0_pred.mean(); r["b0_gt"] = x.b0_gt.mean()
        rows.append(r)
    main_t = pd.DataFrame(rows); main_t.to_csv(os.path.join(TAB, "main_table.csv"), index=False)
    P("\nMAIN TABLE (DRIVE 4-fold CV, held-out images, thr=0.5; +- SD over " + ("seeds" if len(seeds) > 1 else "folds") + ")")
    for _, r in main_t.iterrows():
        P(f"{r.arm} {r.method:34s} Dice {100*r.dice:.2f}+-{100*r.dice_sd:.2f} | clDice {100*r.cldice:.2f}+-{100*r.cldice_sd:.2f} | "
          f"b0err {r.b0_err:.1f}+-{r.b0_err_sd:.1f} (pred {r.b0_pred:.1f} / gt {r.b0_gt:.1f}) | thinRec {100*r.thin_recall:.2f}+-{100*r.thin_recall_sd:.2f} | "
          f"medRec {100*r.medium_recall:.2f} | thickRec {100*r.thick_recall:.2f}+-{100*r.thick_recall_sd:.2f} | "
          f"Prec {100*r.precision:.2f} | Sens {100*r.sensitivity:.2f} | AUC {100*r.auc:.2f}")

    # ---- paired differences vs A1 and S1-S4
    key = ["fold", "seed", "image"]
    base = d5[d5.arm == "A1"].set_index(key)
    decision = {}
    P("\nPAIRED vs A1 (per image, averaged over seeds; 95% bootstrap CI over the 20 images)")
    pair_rows = []
    for a in arms[1:]:
        x = d5[d5.arm == a].set_index(key)
        diff = (x[METRICS] - base[METRICS]).reset_index()
        per_img = diff.groupby("image")[METRICS].mean()
        b0_red = 100 * (1 - x.b0_err.mean() / base.b0_err.mean())
        dd = 100 * per_img.dice.mean(); dt = 100 * per_img.thin_recall.mean(); dk = 100 * per_img.thick_recall.mean()
        fold_b0 = diff.groupby("fold").b0_err.mean(); fold_th = diff.groupby("fold").thin_recall.mean()
        n_b0 = int((fold_b0 < 0).sum()); n_th = int((fold_th > 0).sum())
        seed_b0 = diff.groupby("seed").b0_err.mean()
        S1 = b0_red >= 20; S2 = dd >= -1.0; S3 = dt >= 3.0; S4 = (n_b0 >= 3) and (n_th >= 3)
        ci_b0 = boot_ci(per_img.b0_err); ci_d = boot_ci(100 * per_img.dice); ci_t = boot_ci(100 * per_img.thin_recall)
        decision[a] = dict(b0_reduction_pct=b0_red, d_dice_pp=dd, d_thin_pp=dt, d_thick_pp=dk,
                           folds_b0_better=n_b0, folds_thin_better=n_th, S1=bool(S1), S2=bool(S2), S3=bool(S3),
                           S4=bool(S4), all_pass=bool(S1 and S2 and S3 and S4),
                           ci_b0=ci_b0, ci_dice_pp=ci_d, ci_thin_pp=ci_t,
                           seed_b0_diff=seed_b0.round(2).tolist())
        pair_rows.append({"arm": a, **{k: v for k, v in decision[a].items() if not isinstance(v, (list, tuple))},
                          "ci_b0_lo": ci_b0[0], "ci_b0_hi": ci_b0[1], "ci_thin_lo": ci_t[0], "ci_thin_hi": ci_t[1]})
        P(f"{a}: b0 err reduction {b0_red:+.1f}% (d={per_img.b0_err.mean():+.1f}, CI {ci_b0[0]:+.1f}..{ci_b0[1]:+.1f}) "
          f"| dDice {dd:+.2f}pp (CI {ci_d[0]:+.2f}..{ci_d[1]:+.2f}) | dThin {dt:+.2f}pp (CI {ci_t[0]:+.2f}..{ci_t[1]:+.2f}) "
          f"| dThick {dk:+.2f}pp | folds better b0 {n_b0}/4 thin {n_th}/4")
        P(f"    S1(b0 >=20% lower) {S1} | S2(Dice >= -1pp) {S2} | S3(thin >= +3pp) {S3} | S4(>=3/4 folds) {S4} -> ALL {S1 and S2 and S3 and S4}")
    pd.DataFrame(pair_rows).to_csv(os.path.join(TAB, "paired_vs_A1.csv"), index=False)

    # ---- per-fold table
    pf = d5.groupby(["arm", "fold"])[["dice", "b0_err", "thin_recall", "thick_recall"]].mean().round(4)
    pf.to_csv(os.path.join(TAB, "per_fold.csv")); P("\nPER FOLD\n" + pf.to_string())

    # ---- ablation: thin weighting (A4 vs A3 = A4 with beta=0)
    if "A3" in arms and "A4" in arms:
        a3 = d5[d5.arm == "A3"].set_index(key); a4 = d5[d5.arm == "A4"].set_index(key)
        df_ab = (a4[METRICS] - a3[METRICS]).reset_index().groupby("image")[METRICS].mean()
        ab = {"d_b0_err": df_ab.b0_err.mean(), "d_dice_pp": 100 * df_ab.dice.mean(),
              "d_thin_pp": 100 * df_ab.thin_recall.mean(), "d_thick_pp": 100 * df_ab.thick_recall.mean(),
              "d_precision_pp": 100 * df_ab.precision.mean(), "ci_thin_pp": boot_ci(100 * df_ab.thin_recall)}
        decision["ablation_A4_minus_A3"] = ab
        P(f"\nABLATION (thin weighting on/off: A4 - A3): db0 {ab['d_b0_err']:+.1f} | dDice {ab['d_dice_pp']:+.2f}pp | "
          f"dThin {ab['d_thin_pp']:+.2f}pp (CI {ab['ci_thin_pp'][0]:+.2f}..{ab['ci_thin_pp'][1]:+.2f}) | "
          f"dThick {ab['d_thick_pp']:+.2f}pp | dPrec {ab['d_precision_pp']:+.2f}pp")

    if "A3" in arms and "A3o" in arms:
        a3 = d5[d5.arm == "A3"].set_index(key); a3o = d5[d5.arm == "A3o"].set_index(key)
        dt = (a3o[METRICS] - a3[METRICS]).reset_index().groupby("image")[METRICS].mean()
        tb = {"d_b0_err": dt.b0_err.mean(), "d_dice_pp": 100 * dt.dice.mean(), "d_thin_pp": 100 * dt.thin_recall.mean(),
              "d_thick_pp": 100 * dt.thick_recall.mean(), "d_precision_pp": 100 * dt.precision.mean(), "ci_dice_pp": boot_ci(100 * dt.dice)}
        decision["tube_A3o_minus_A3"] = tb
        P(f"\nTUBE CHECK (official clipped tube A3o - our tube A3): db0 {tb['d_b0_err']:+.1f} | dDice {tb['d_dice_pp']:+.2f}pp "
          f"(CI {tb['ci_dice_pp'][0]:+.2f}..{tb['ci_dice_pp'][1]:+.2f}) | dThin {tb['d_thin_pp']:+.2f}pp | dPrec {tb['d_precision_pp']:+.2f}pp")

    # ---- sensitivity: threshold and >=10px component filter
    sens = d.groupby(["arm", "thr"])[["dice", "b0_err", "b0_err_min10", "thin_recall"]].mean().round(4)
    sens.to_csv(os.path.join(TAB, "sensitivity.csv")); P("\nSENSITIVITY (threshold; b0 with >=10px components)\n" + sens.to_string())

    json.dump(decision, open(os.path.join(TAB, "decision.json"), "w"), indent=2, default=float)

    # ---- hardware / runtime (parsed from run logs)
    import platform, re, subprocess
    import torch
    times = []
    for f in files:
        txt = open(os.path.join(os.path.dirname(f), "log.txt")).read()
        m = re.search(r"train_time (\d+)s", txt)
        if m: times.append(int(m.group(1)) / 60)
    try:
        cpu = subprocess.run(["powershell", "-NoProfile", "-c", "(Get-CimInstance Win32_Processor).Name"],
                             capture_output=True, text=True, timeout=20).stdout.strip() or platform.processor()
    except Exception:
        cpu = platform.processor()
    hw = {"cpu": cpu + " (CPU only, no GPU)", "torch": torch.__version__, "python": platform.python_version(),
          "n_runs": len(times), "mean_run_min": float(np.mean(times)), "grid_min": float(np.sum(times) / 3),
          "note": "3 runs in parallel, 4 threads each; grid_min = sum of run times / 3"}
    json.dump(hw, open(os.path.join(TAB, "hardware.json"), "w"), indent=2)
    P(f"\nHARDWARE {hw}")

    # ---- figures
    cols = {"A1": "#7f7f7f", "A2": "#1f77b4", "A3": "#2ca02c", "A3o": "#98df8a", "A4": "#d62728"}
    fig, ax = plt.subplots(1, 3, figsize=(10, 2.8))
    for j, m in enumerate(["b0_err", "dice", "thin_recall"]):
        for k, a in enumerate(arms):
            v = d5[d5.arm == a].groupby(["fold", "seed"])[m].mean()
            ax[j].scatter(np.full(len(v), k) + np.random.RandomState(k).uniform(-.12, .12, len(v)), v, s=14, color=cols[a], alpha=.7)
            ax[j].hlines(v.mean(), k - .3, k + .3, color="k")
        ax[j].set_xticks(range(len(arms))); ax[j].set_xticklabels(arms)
        ax[j].set_title({"b0_err": r"$\beta_0$ error (lower better)", "dice": "Dice", "thin_recall": "thin-vessel recall"}[m], fontsize=9)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig3_arms_fold_seed.png"), dpi=200); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 2.8)); w = 0.8 / len(arms)
    for k, a in enumerate(arms):
        x = d5[d5.arm == a]
        ax.bar(np.arange(3) + k * w, [x.thin_recall.mean(), x.medium_recall.mean(), x.thick_recall.mean()], w,
               color=cols[a], label=a)
    ax.set_xticks(np.arange(3) + w * (len(arms) - 1) / 2); ax.set_xticklabels(["thin", "medium", "thick"])
    ax.set_ylabel("centreline recall"); ax.set_ylim(0.4, 1.0); ax.legend(fontsize=7, ncol=4)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig4_recall_by_calibre.png"), dpi=200); plt.close(fig)
    fig, ax = plt.subplots(figsize=(5, 2.6))
    for a in arms:
        cs = [pd.read_csv(os.path.join(ROOT, "results", "runs", f"{a}_f{fo}_s{sd}", "val_curve.csv"))
              for fo in range(4) for sd in used]
        c = pd.concat(cs).groupby("iter").val_dice.mean()
        ax.plot(c.index, c.values, "o-", ms=3, color=cols[a], label=a)
    ax.set_xlabel("training iteration"); ax.set_ylabel("inner-val Dice"); ax.legend(fontsize=7, ncol=5)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig6_val_curves.png"), dpi=200); plt.close(fig)
    P("\nfigures written to figures/")


if __name__ == "__main__":
    main()
