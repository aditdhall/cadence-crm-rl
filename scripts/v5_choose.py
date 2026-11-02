"""Pick each industry's PPO and DQN setting from the tuning runs.

Mean validation return over the tuning seeds (100, 101); privileged (E4) runs
are ignored. Writes results/v5/<industry>/chosen_settings.json.

Usage:
    .venv/bin/python scripts/v5_choose.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.hparams import GRID, TUNING_SEEDS     # noqa: E402
from crm_rl.industries import INDUSTRIES          # noqa: E402


def main():
    for ind in INDUSTRIES:
        runs = ROOT / "results" / "v5" / ind / "runs"
        rows = []
        for algo in GRID:
            for setting in GRID[algo]:
                for seed in TUNING_SEEDS:
                    f = runs / f"{algo}_{setting}_s{seed}" / "summary.json"
                    if f.exists():
                        v = json.loads(f.read_text())["validation"]
                        rows.append({"algo": algo, "setting": setting, "seed": seed,
                                     "return": v["return"], "win_rate": v["win_rate"]})
        df = pd.DataFrame(rows)
        table = df.groupby(["algo", "setting"])[["return", "win_rate"]].mean()
        table["n_seeds"] = df.groupby(["algo", "setting"]).size()
        chosen = {algo: table.loc[algo]["return"].idxmax() for algo in GRID}
        (ROOT / "results" / "v5" / ind / "chosen_settings.json").write_text(json.dumps(chosen, indent=2))
        print(f"\n=== {ind}: chosen {chosen}")
        print(table.round(3).to_string())


if __name__ == "__main__":
    main()
