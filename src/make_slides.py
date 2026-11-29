"""Build the 10-slide PPTX (bullets only, >=24 pt) from the same tables as the report -> report/P34_slides.pptx"""
import json
import os

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.util import Inches, Pt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
T = os.path.join(ROOT, "results", "tables"); FIG = os.path.join(ROOT, "figures")
REPO = os.environ.get("REPO_URL", "https://github.com/Soumya6678/P34-topology-aware-vessel-segmentation")
main = pd.read_csv(os.path.join(T, "main_table.csv")).set_index("arm")
dec = json.load(open(os.path.join(T, "decision.json")))
tax = pd.read_csv(os.path.join(T, "failure_taxonomy.csv")).set_index("arm")
hw = json.load(open(os.path.join(T, "hardware.json")))
syn = pd.read_csv(os.path.join(ROOT, "results", "sanity", "synthetic_breaks.csv")).groupby("k_breaks").mean(numeric_only=True)
seeds = json.load(open(os.path.join(T, "used_seeds.json")))["seeds_used"]
NAVY = RGBColor(0x1F, 0x3A, 0x5F)

prs = Presentation(); prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BL = prs.slide_layouts[6]


def pc(x, d=1): return f"{100 * x:.{d}f}"


def slide(title, bullets, img=None, img_w=6.0, size=24):
    s = prs.slides.add_slide(BL)
    tb = s.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9)).text_frame
    tb.text = title; r = tb.paragraphs[0].runs[0]; r.font.size = Pt(36); r.font.bold = True; r.font.color.rgb = NAVY
    w = 12.3 - (img_w + 0.3 if img else 0)
    tf = s.shapes.add_textbox(Inches(0.5), Inches(1.35), Inches(w), Inches(5.8)).text_frame; tf.word_wrap = True
    for i, b in enumerate(bullets):
        par = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        lvl = 1 if b.startswith("-") else 0
        par.text = ("• " if lvl == 0 else "– ") + b.lstrip("- "); par.level = lvl
        par.space_after = Pt(8)
        for r in par.runs: r.font.size = Pt(size if lvl == 0 else size); r.font.color.rgb = RGBColor(0x22, 0x22, 0x22)
    if img:
        s.shapes.add_picture(img, Inches(12.8 - img_w), Inches(1.5), width=Inches(img_w))
    return s


def add_table(s, rows, left, top, width, size=24):
    shp = s.shapes.add_table(len(rows), len(rows[0]), Inches(left), Inches(top), Inches(width), Inches(0.55 * len(rows)))
    for i, row in enumerate(rows):
        for j, v in enumerate(row):
            c = shp.table.cell(i, j); c.text = str(v)
            for par in c.text_frame.paragraphs:
                for r in par.runs: r.font.size = Pt(size); r.font.bold = (i == 0)


a1 = main.loc["A1"]
# 1 title
slide("Topology-Aware Retinal Vessel Segmentation (P34)",
      ["UCS532 Open Challenge — final presentation",
       "Soumya Smita Sahoo (1024240041)", "Himasri Chadalavada (1024240038)",
       "Do clDice / Skeleton Recall keep vessel maps connected?", f"Code: {REPO}"])
# 2 problem
slide("Problem", ["Tiny breaks fragment the vessel graph, yet Dice barely changes",
                  f"Our test: 80 cut gaps → Dice {pc(syn.loc[80, 'dice'])}%, β0 error {syn.loc[80, 'b0_err']:.0f}",
                  "Goal: segment DRIVE vessels AND measure topology",
                  "Report β0 error, thin vs thick recall, Dice, clDice"],
      img=os.path.join(FIG, "fig2_synthetic_breaks.png"), img_w=6.3)
# 3 baseline + gap
slide("Baseline and the gap", ["Baseline A1: plain U-Net, Dice + BCE",
                               "SOTA A2: soft-clDice (Shit et al., CVPR 2021)",
                               "SOTA A3: Skeleton Recall (Kirchhoff et al., ECCV 2024)",
                               "Gap 1: rarely compared under one frozen protocol",
                               "Gap 2: both losses treat thin and thick skeleton alike",
                               "Our extension A4: thin-weighted Skeleton Recall"])
# 4 method
slide("Method", ["Green channel + CLAHE, z-score from train images",
                 "4-level U-Net (1.9M params), 64-px patches, 1500 iters",
                 "Same model, budget, checkpoint rule for all arms",
                 "A4: skeleton weight 1 + β·thin, β = 2",
                 "Thin = calibre ≤ fold's 33rd percentile (train only)",
                 "Metrics on full images inside FOV, threshold 0.5"])
# 5 setup
slide("Setup", ["DRIVE: 20 labelled images, 4-fold CV",
                "Per fold: 12 train / 3 val / 5 held-out",
                f"Seeds {seeds}, printed in every log",
                f"Hardware: laptop CPU, no GPU",
                f"~{hw['mean_run_min']:.0f} min per run, grid ~{hw['grid_min']:.0f} min",
                "Sanity checks C1, C2, C3, C6 all pass"])
# 6 main table
s = slide("Main results (held-out, mean)", [])
rows = [["Arm", "Dice %", "clDice %", "β0 err", "thin %", "thick %"]]
for a in main.index:
    r = main.loc[a]; rows.append([a, pc(r.dice), pc(r.cldice), f"{r.b0_err:.1f}", pc(r.thin_recall), pc(r.thick_recall)])
add_table(s, rows, 0.6, 1.5, 12.0)
tf = s.shapes.add_textbox(Inches(0.6), Inches(4.6), Inches(12), Inches(2.5)).text_frame; tf.word_wrap = True
lines = [f"{a}: β0 error {-dec[a]['b0_reduction_pct']:+.1f}%, Dice {dec[a]['d_dice_pp']:+.2f} pp, thin {dec[a]['d_thin_pp']:+.2f} pp vs A1"
         for a in [x for x in ["A2", "A3", "A3o", "A4"] if x in dec]]
for i, l in enumerate(lines):
    par = tf.paragraphs[0] if i == 0 else tf.add_paragraph(); par.text = "• " + l
    for r in par.runs: r.font.size = Pt(24)
# 7 ablation
ab = dec["ablation_A4_minus_A3"]
slide("Ablation: thin weighting on vs off (A4 − A3)",
      [f"Thin recall {ab['d_thin_pp']:+.2f} pp", f"Thick recall {ab['d_thick_pp']:+.2f} pp",
       f"Precision {ab['d_precision_pp']:+.2f} pp", f"Dice {ab['d_dice_pp']:+.2f} pp",
       f"β0 error {ab['d_b0_err']:+.1f} components / image",
       "Proves: β alone shifts the recall–fragment trade-off"],
      img=os.path.join(FIG, "fig4_recall_by_calibre.png"), img_w=6.0)
# 8 failure cases
slide("Failure cases", [f"Spurious fragments / img: " + ", ".join(f"{a} {tax.loc[a, 'spurious']:.0f}" for a in tax.index),
                        f"Breaks / img: " + ", ".join(f"{a} {tax.loc[a, 'breaks']:.0f}" for a in tax.index),
                        "Most pieces are tiny (<10 px)",
                        "clDice removes blobs; Skel. Recall fixes breaks",
                        "Missed: faint capillaries, branch ends"],
      img=os.path.join(FIG, "fig5_failure_crop.png"), img_w=6.3, size=24)
# 9 extension + criteria
slide("Our extension and pre-declared criteria",
      [f"{a}: S1 {'✓' if dec[a]['S1'] else '✗'}  S2 {'✓' if dec[a]['S2'] else '✗'}  S3 {'✓' if dec[a]['S3'] else '✗'}  S4 {'✓' if dec[a]['S4'] else '✗'}"
       for a in [x for x in ["A2", "A3", "A3o", "A4"] if x in dec]] +
      ["S1 β0 −20%, S2 Dice ≥ −1 pp, S3 thin +3 pp, S4 3/4 folds",
       "No thresholds moved after seeing results"])
# 10 limitations + repo
slide("Limitations and repo", ["Only 20 labelled images; folds are not independent patients",
                               "Short CPU training, so Dice is below GPU papers",
                               "β0 error is global and cannot locate errors",
                               "CHASE_DB1 / STARE transfer not assessed",
                               f"Repo: {REPO}", "bash run_all.sh reproduces every number"])
out = os.path.join(ROOT, "report", "P34_slides.pptx"); os.makedirs(os.path.dirname(out), exist_ok=True)
prs.save(out); print("wrote", out, "slides:", len(prs.slides))

