"""ONE command that turns finished training runs into the final submission.

    python finalize.py

Steps: tables -> failure overlays -> README results -> report PDF -> slides PPTX -> ZIP -> git commit.
Only seeds where every arm finished on every fold are used (see results/tables/used_seeds.json).
It never trains and never deletes runs. Safe to run again any time.
"""
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
ZIPNAME = "UCS532_P34_1024240041_1024240038.zip"
REPO = "https://github.com/Soumya6678/P34-topology-aware-vessel-segmentation"


def step(msg, cmd):
    print(f"\n===== {msg} =====", flush=True)
    r = subprocess.run(cmd, cwd=ROOT)
    if r.returncode != 0:
        print(f"\n!!!!! FAILED at: {msg}. Nothing was committed. Your earlier submission is still safe. !!!!!")
        sys.exit(1)


def readme_results():
    import pandas as pd
    T = os.path.join(ROOT, "results", "tables")
    m = pd.read_csv(os.path.join(T, "main_table.csv"))
    dec = json.load(open(os.path.join(T, "decision.json")))
    hw = json.load(open(os.path.join(T, "hardware.json")))
    used = json.load(open(os.path.join(T, "used_seeds.json")))["seeds_used"]
    L = ["## Hardware + runtime",
         f"* {hw['cpu']}, PyTorch {hw['torch']}, Python {hw['python']}.",
         f"* {hw['n_runs']} training runs, mean {hw['mean_run_min']:.1f} min per run (3 in parallel, 4 threads each); "
         f"one seed (20 runs: 5 arms x 4 folds) takes about {20 * hw['mean_run_min'] / 3 / 60:.1f} h wall-clock on this laptop; no GPU needed.",
         "", "## Results",
         f"DRIVE 4-fold CV, 20 held-out images, threshold 0.5, seeds {used}. Mean ± SD over "
         f"{'seeds' if len(used) > 1 else 'folds'}. Produced by `src/aggregate.py` -> `results/tables/`.", "",
         "| Arm | Method | Dice % | clDice % | β0 error ↓ | thin recall % | thick recall % | precision % |",
         "|---|---|---|---|---|---|---|---|"]
    for _, r in m.iterrows():
        L.append(f"| {r.arm} | {r.method} | {100*r.dice:.2f} ± {100*r.dice_sd:.2f} | {100*r.cldice:.2f} | {r.b0_err:.1f} ± {r.b0_err_sd:.1f} | "
                 f"{100*r.thin_recall:.2f} ± {100*r.thin_recall_sd:.2f} | {100*r.thick_recall:.2f} | {100*r.precision:.2f} |")
    L += ["", "Paired vs A1 and pre-declared criteria (S1 β0 −20 %, S2 Dice ≥ −1 pp, S3 thin +3 pp, S4 ≥3/4 folds):", "",
          "| Arm | Δβ0 error | ΔDice pp | Δthin pp | Δthick pp | S1 | S2 | S3 | S4 |", "|---|---|---|---|---|---|---|---|---|"]
    for a in [x for x in ["A2", "A3", "A3o", "A4"] if x in dec]:
        d = dec[a]; ok = lambda b: "✓" if b else "✗"
        L.append(f"| {a} | {-d['b0_reduction_pct']:+.1f} % | {d['d_dice_pp']:+.2f} | {d['d_thin_pp']:+.2f} | {d['d_thick_pp']:+.2f} | "
                 f"{ok(d['S1'])} | {ok(d['S2'])} | {ok(d['S3'])} | {ok(d['S4'])} |")
    L += ["", "Official-code check: `results/verify_official/verify_log.txt` (our losses/metric = official clDice and "
          "Skeleton-Recall code, max |diff| = 0). Report: `report/P34_report.pdf`, slides: `report/P34_slides.pptx`."]
    p = os.path.join(ROOT, "README.md"); s = open(p, encoding="utf-8").read()
    a, b = s.index("<!--RESULTS_START-->"), s.index("<!--RESULTS_END-->")
    s = s[:a] + "<!--RESULTS_START-->\n" + "\n".join(L) + "\n" + s[b:]
    open(p, "w", encoding="utf-8").write(s)
    print("README results updated")


def package():
    out = os.path.join(ROOT, "submission"); os.makedirs(out, exist_ok=True)
    zp = os.path.join(out, ZIPNAME)
    with zipfile.ZipFile(zp, "w", zipfile.ZIP_DEFLATED) as z:
        cvpr = os.path.join(ROOT, "report", "P34_report_cvpr.pdf"); tex = os.path.join(ROOT, "report", "latex", "main.tex")
        if os.path.exists(cvpr) and os.path.getmtime(cvpr) > os.path.getmtime(tex):
            z.write(cvpr, "P34_report.pdf"); print("using Overleaf CVPR PDF: report/P34_report_cvpr.pdf")
        else:
            if os.path.exists(cvpr):
                print("NOTE: report/P34_report_cvpr.pdf is OLDER than latex/main.tex (numbers changed) -> recompile on Overleaf; using P34_report.pdf for now")
            z.write(os.path.join(ROOT, "report", "P34_report.pdf"), "P34_report.pdf")
        z.write(os.path.join(ROOT, "report", "P34_slides.pptx"), "P34_slides.pptx")
        z.writestr("GITHUB_LINK.txt", REPO + "\n")
        used = json.load(open(os.path.join(ROOT, "results", "tables", "used_seeds.json")))["seeds_used"]
        for folder in ["results", "figures"]:
            for dp, _, fs in os.walk(os.path.join(ROOT, folder)):
                run = os.path.basename(dp)
                if os.path.basename(os.path.dirname(dp)) == "runs" and int(run.split("_s")[-1]) not in used:
                    continue  # skip runs of seeds that are not (yet) complete
                for f in fs:
                    full = os.path.join(dp, f)
                    z.write(full, os.path.join("results_folder", os.path.relpath(full, ROOT)))
        for f in ["logs/grid_seed0.log", "logs/grid_A3o.log", "logs/grid_seed12.log"]:
            if os.path.exists(os.path.join(ROOT, f)):
                z.write(os.path.join(ROOT, f), os.path.join("results_folder", f))
    mb = os.path.getsize(zp) / 1e6
    print(f"ZIP written: {zp}  ({mb:.1f} MB)")


if __name__ == "__main__":
    print("finalize started", datetime.now())
    step("1/5 tables + figures", [PY, "src/aggregate.py"])
    step("2/5 failure analysis", [PY, "src/failure.py"])
    readme_results()
    step("3/5 report PDF", [PY, "src/make_report.py"])
    step("3b/5 LaTeX (official CVPR kit) + Overleaf zip", [PY, "src/make_latex.py"])
    step("4/5 slides PPTX", [PY, "src/make_slides.py"])
    print("\n===== 5/5 ZIP + git commit ====="); package()
    subprocess.run(["git", "add", "README.md", "run_all.sh", "finalize.py", "TONIGHT.md", "requirements.txt", ".gitignore",
                    "configs", "src", "results", "figures", "report", "logs"], cwd=ROOT)
    used = json.load(open(os.path.join(ROOT, "results", "tables", "used_seeds.json")))["seeds_used"]
    r = subprocess.run(["git", "commit", "-q", "-m", f"Results update: seeds {used}\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>"], cwd=ROOT)
    print("\nALL DONE. Seeds used:", used)
    print("Next: open report/P34_report.pdf and report/P34_slides.pptx, then run:  git push -u origin main")
