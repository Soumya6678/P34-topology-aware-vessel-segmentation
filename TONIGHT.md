# TONIGHT — what to do, step by step (super simple)

> Deadline: **Sunday 29 Nov 2026, 11:59 PM**. Don't wait till the last minute.
> Golden rule: **laptop ON, charger IN, lid OPEN, never shut down / restart.**

---

## PART A — Safe submission (do this first, ~6:30 PM)

### A1. Open PowerShell
1. Press the **Windows key** on the keyboard.
2. Type `powershell`.
3. Click **Windows PowerShell**. A blue/black window opens. This is where you paste commands.
4. To paste in PowerShell: **right-click** inside the window (or Ctrl+V). Then press **Enter**.

### A2. Go into the project folder
Paste this and press Enter:
```
cd D:\CV_PROJECT
```

### A3. Send the code to GitHub
Paste this and press Enter:
```
git push -u origin main
```
* If a **GitHub window pops up** → click **"Sign in with your browser"** → Chrome opens → click **Authorize**.
* Wait until you see a line ending with `main -> main`. **Done.**
* If it says `Everything up-to-date` → also fine, done.
* If you see red text with `error` → take a screenshot, try once more. (You do NOT upload files on the GitHub website by hand. The command does it.)

### A4. Check GitHub in Chrome
1. Open Chrome → press **Ctrl+Shift+N** (incognito window).
2. Paste: `https://github.com/Soumya6678/P34-topology-aware-vessel-segmentation`
3. You should see folders: `src`, `results`, `figures`, `report`, `configs` and files `README.md`, `run_all.sh`.
4. Scroll down → the README shows a **Results** table. ✅
   If it says "404" → the repo is private: on GitHub (normal window) go to repo → **Settings** → scroll to bottom → **Change visibility** → **Public**.

### A5. Check the report and slides
Open File Explorer → `D:\CV_PROJECT\report\`
* Double-click `P34_report.pdf` → it opens, has both names + roll numbers + GitHub link. ✅
* Double-click `P34_slides.pptx` → 10 slides. ✅

### A6. Upload to the course form (in Chrome)
1. Open the course submission **[link]** your sir gave.
2. Upload this ONE file: `D:\CV_PROJECT\submission\UCS532_P34_1024240041_1024240038.zip`
   (it already has: report PDF + PPTX + GitHub link + results folder)
3. In the GitHub link box paste: `https://github.com/Soumya6678/P34-topology-aware-vessel-segmentation`
4. Submit. 🎉 **You are now safely submitted.**

---

## PART B — Better version with more seeds (optional, ~9:30–10 PM)

Training for seeds 1 and 2 is **already running by itself** in the background. You don't start anything.

### B1. Check if it finished (any time after 9 PM)
In PowerShell (do A1 + A2 first), paste:
```
Get-Content logs\grid_seed12.log -Tail 5
```
* If the last line says **`GRID FINISHED`** → both seeds are done. Go to B2.
* If not finished but it is already **10:30 PM** → still go to B2 (it will use only the seeds that fully finished; seed 1 is usually done by ~8:30 PM).

### B2. Build the new version (one command, ~3 minutes)
```
python finalize.py
```
* Wait until it prints **`ALL DONE. Seeds used: [0, 1]`** (or `[0, 1, 2]`).
* If it prints **`FAILED`** → stop here. Your Part A submission is still valid. Don't panic. 🙂

### B3. Check the new report
Open `D:\CV_PROJECT\report\P34_report.pdf` again. Section 4 should now say "Seeds: [0, 1, ...]".

### B4. Push again
```
git push
```

### B5. Re-upload
Go to the course form again and **replace** the ZIP with the new
`D:\CV_PROJECT\submission\UCS532_P34_1024240041_1024240038.zip`. Must be **before 11:59 PM**.

---

## Viva cheat sheet (read once)
* **Why U-Net + Dice/BCE baseline?** It's the standard; problem asks to compare against a plain U-Net.
* **What's β0 error?** Count of separate vessel pieces in prediction vs ground truth. Lower = fewer breaks/fragments.
* **Why not just Dice?** 80 artificial breaks drop Dice only ~2 %, but β0 error jumps to ~51 (Figure 1).
* **What does the ablation prove?** A4 vs A3 differ only in thin-vessel weighting → shows its effect alone.
* **Did you run the paper code?** Yes — `src/verify_official.py` runs the official clDice and Skeleton-Recall code; outputs match ours exactly. It also revealed our tube was different → we added arm A3o.
* **Where does it fail?** Faint capillaries and branch ends are missed by all; Skeleton-Recall arms add false blobs and widen thin vessels near the optic disc (report Sec. 6, `figures/overlays/`).
* **Main result (3 seeds, 60 runs)?** Only soft-clDice (A2) passes all 4 pre-declared criteria: -54.5 % fragments (beta0 error 105.2 -> 47.9), Dice unchanged (+0.08 pp), thin recall +7.9 pp, all 4 folds. Skeleton Recall arms gain the most thin recall (A3 +21 pp, A4 +24.9 pp) but lose >1 pp Dice. A3o (official tube) passed with 2 seeds but NOT with 3 (-13.2 % < 20 %) -> shows why multiple seeds matter.
* **Why CPU / short training?** No GPU; 1500 iterations per run, 60 runs = about 5.8 h on a laptop. Full 3-seed plan of the proposal was completed. Stated as a limitation.
* **AI use?** Declared: Claude helped write code and drafts; we ran and checked everything.
