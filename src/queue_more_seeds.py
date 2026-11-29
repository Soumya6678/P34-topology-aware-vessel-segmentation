"""Wait until seed 0 is complete for all arms, then train seeds 1 and 2 (runs on its own, no chat needed).
Log: logs/grid_seed12.log"""
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARMS = ["A1", "A2", "A3", "A3o", "A4"]
done = lambda: all(os.path.exists(os.path.join(ROOT, "results", "runs", f"{a}_f{f}_s0", "metrics.csv")) for a in ARMS for f in range(4))
while not done():
    time.sleep(30)
with open(os.path.join(ROOT, "logs", "grid_seed12.log"), "w") as lg:
    subprocess.run([sys.executable, os.path.join(ROOT, "src", "run_grid.py"), "--arms", *ARMS, "--folds", "0", "1", "2", "3",
                    "--seeds", "1", "2", "--jobs", "3"], stdout=lg, stderr=subprocess.STDOUT, cwd=ROOT)
