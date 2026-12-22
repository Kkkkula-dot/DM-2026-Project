"""Run member A's experiments from any working directory."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
TASKS = {
    "task1": ("task1_clustering", "Cluster.zip"),
    "task4": ("task4_thyroid", "thyroid.zip"),
}

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=[*TASKS, "all"])
    args = parser.parse_args()
    selected = list(TASKS) if args.task == "all" else [args.task]
    for task in selected:
        archive = ROOT / "data" / TASKS[task][1]
        if not archive.is_file():
            parser.error(f"Missing {archive}. See data/README.md")
    env = dict(os.environ, MPLCONFIGDIR=str(ROOT / "cache"))
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        env[key] = "1"
    for task in selected:
        folder, archive = TASKS[task]
        start = time.perf_counter()
        print(f"Running {task} ...", flush=True)
        result = subprocess.run(
            [sys.executable, "-u", f"{folder}/main.py", f"data/{archive}"],
            cwd=ROOT, env=env,
        )
        if result.returncode:
            return result.returncode
        print(f"Completed {task} in {time.perf_counter()-start:.2f} s")
    print("SUCCESS - see results/ and report/figures/")
    return 0

if __name__ == "__main__":
    sys.exit(main())
