"""Run the training grid in parallel.

    --stage tune   every setting x TUNING_SEEDS, then pick the best setting per
                   algorithm by mean validation return -> results/chosen_settings.json
    --stage final  the chosen setting x FINAL_SEEDS (5 seeds per algorithm)
    --market B     run in market B (final stage only; reuses market A's chosen
                   settings, i.e. no re-tuning) -> results/market_B/runs

Usage:
    .venv/bin/python scripts/run_experiments.py --stage tune
    .venv/bin/python scripts/run_experiments.py --stage final
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.hparams import FINAL_SEEDS, GRID, TUNING_SEEDS  # noqa: E402

CHOSEN = ROOT / "results" / "chosen_settings.json"
MARKET = "A"


def runs_dir():
    return ROOT / "results" / ("runs" if MARKET == "A" else f"market_{MARKET}/runs")


def run(job):
    algo, setting, seed = job
    if (runs_dir() / f"{algo}_{setting}_s{seed}" / "summary.json").exists():
        return job, 0   # already done
    cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), "--market", MARKET,
           "--algo", algo, "--setting", setting, "--seed", str(seed)]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode:
        print(f"FAILED {job}\n{proc.stderr[-2000:]}", flush=True)
    else:
        print(f"done {algo} {setting} seed {seed}", flush=True)
    return job, proc.returncode


def load_summaries(jobs):
    rows = []
    for algo, setting, seed in jobs:
        f = runs_dir() / f"{algo}_{setting}_s{seed}" / "summary.json"
        if f.exists():
            d = json.loads(f.read_text())
            rows.append({"algo": algo, "setting": setting, "seed": seed, **d["validation"]})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "final"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--market", default="A")
    args = ap.parse_args()
    global MARKET
    MARKET = args.market
    if args.stage == "tune" and MARKET != "A":
        sys.exit("hyperparameters are tuned on market A only")

    if args.stage == "tune":
        jobs = [(a, s, seed) for a in GRID for s in GRID[a] for seed in TUNING_SEEDS]
    else:
        chosen = json.loads(CHOSEN.read_text())
        jobs = [(a, chosen[a], seed) for a in GRID for seed in FINAL_SEEDS]

    with ThreadPoolExecutor(args.workers) as pool:
        failed = [job for job, rc in pool.map(run, jobs) if rc]
    if failed:
        sys.exit(f"{len(failed)} runs failed")

    df = load_summaries(jobs)
    table = df.groupby(["algo", "setting"])[["return", "win_rate", "actions_per_deal"]].agg(["mean", "std"])
    print(table.round(3).to_string())
    if args.stage == "tune":
        means = df.groupby(["algo", "setting"])["return"].mean()
        chosen = {a: means[a].idxmax() for a in GRID}
        CHOSEN.write_text(json.dumps(chosen, indent=2))
        print("chosen:", chosen)


if __name__ == "__main__":
    main()
