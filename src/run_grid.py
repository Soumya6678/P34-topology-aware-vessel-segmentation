"""Run the (arm x fold x seed) grid with a few parallel CPU processes. Skips runs whose metrics.csv exists.

Usage: python src/run_grid.py --arms A1 A2 A3 A4 --folds 0 1 2 3 --seeds 0 --jobs 3
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ap = argparse.ArgumentParser()
ap.add_argument("--arms", nargs="+", default=["A1", "A2", "A3", "A4"])
ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2, 3])
ap.add_argument("--seeds", nargs="+", type=int, default=[0])
ap.add_argument("--jobs", type=int, default=3)
a = ap.parse_args()

# order: seed -> fold -> arm, so a complete matched seed finishes first (proposal Sec. 5.3)
todo = [(arm, f, s) for s in a.seeds for f in a.folds for arm in a.arms
        if not os.path.exists(os.path.join(ROOT, "results", "runs", f"{arm}_f{f}_s{s}", "metrics.csv"))]
print(f"{len(todo)} runs to do", flush=True)
running = []
t0 = time.time()
while todo or running:
    while todo and len(running) < a.jobs:
        arm, f, s = todo.pop(0)
        p = subprocess.Popen([sys.executable, os.path.join(ROOT, "src", "train.py"), "--arm", arm, "--fold", str(f),
                              "--seed", str(s)], stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        running.append((p, (arm, f, s)))
        print(f"[{time.time() - t0:6.0f}s] start {arm} f{f} s{s}", flush=True)
    for p, job in list(running):
        if p.poll() is not None:
            running.remove((p, job))
            print(f"[{time.time() - t0:6.0f}s] done  {job} rc={p.returncode}", flush=True)
    time.sleep(5)
print("GRID FINISHED", flush=True)
