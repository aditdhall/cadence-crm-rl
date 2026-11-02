"""Run the v5 training jobs for one stage, several at a time.

Stages (in order):
- tune:  PPO and DQN, every setting in crm_rl/hparams.py, tuning seeds 100-101, per industry
- e4:    privileged PPO (sees hidden traits), seeds 100-101, per industry
- final: the chosen settings (run scripts/v5_choose.py first), seeds 0-4, per industry
- e3:    the generalist on the mix of industries, 3M steps, seeds 0-4

Each job is one call to scripts/train.py; results go to results/v5/<industry>/runs/
(or results/v5/mix/runs/). Same job lists as used for the reported results.

Usage:
    .venv/bin/python scripts/v5_train_all.py --stage tune [--workers 12]
"""
import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.hparams import FINAL_SEEDS, GRID, TUNING_SEEDS   # noqa: E402
from crm_rl.industries import INDUSTRIES                     # noqa: E402

E4_SETTING = "lr3e-4_ent0.01_rollout1024"
MIX = {"ppo": "lr3e-4_ent0.01_rollout1024", "dqn": "lr1e-4_explore0.3"}


def jobs(stage: str) -> list[list[str]]:
    out = []
    if stage == "tune":
        for ind in INDUSTRIES:
            for algo in GRID:
                for setting in GRID[algo]:
                    for seed in TUNING_SEEDS:
                        out.append(["--algo", algo, "--setting", setting, "--seed", str(seed), "--industry", ind])
    elif stage == "e4":
        for ind in INDUSTRIES:
            for seed in TUNING_SEEDS:
                out.append(["--algo", "ppo", "--setting", E4_SETTING, "--seed", str(seed), "--industry", ind,
                            "--privileged"])
    elif stage == "final":
        for ind in INDUSTRIES:
            chosen = json.loads((ROOT / "results" / "v5" / ind / "chosen_settings.json").read_text())
            for algo, setting in chosen.items():
                for seed in FINAL_SEEDS:
                    out.append(["--algo", algo, "--setting", setting, "--seed", str(seed), "--industry", ind])
    elif stage == "e3":
        for algo, setting in MIX.items():
            for seed in FINAL_SEEDS:
                out.append(["--algo", algo, "--setting", setting, "--seed", str(seed), "--industry", "mix",
                            "--timesteps", "3000000", "--eval-every", "150000"])
    else:
        raise ValueError(stage)
    return [j if "--eval-every" in j else j + ["--eval-every", "100000"] for j in out]


def run(args: list[str]) -> int:
    cmd = [sys.executable, str(ROOT / "scripts" / "train.py"), *args]
    code = subprocess.run(cmd, stdout=subprocess.DEVNULL).returncode
    print(("done  " if code == 0 else f"FAILED ({code}) ") + " ".join(args), flush=True)
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["tune", "e4", "final", "e3"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    todo = jobs(args.stage)
    print(f"{len(todo)} training runs, {args.workers} at a time")
    with ThreadPoolExecutor(args.workers) as pool:
        codes = list(pool.map(run, todo))
    sys.exit(1 if any(codes) else 0)


if __name__ == "__main__":
    main()
