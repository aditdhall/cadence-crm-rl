"""E4 headroom report: privileged PPO (sees hidden traits) vs normal PPO vs R3.

Scores the best checkpoint of every E4 run on all validation customers.
Per-customer returns are averaged over the training seeds, then compared with
R3 on the same customers (paired 95% bootstrap CI).

Usage:
    .venv/bin/python scripts/v5_e4_report.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.agents import AgentPolicy, PrivilegedWrapper, load_model   # noqa: E402
from crm_rl.customer import CALL, EMAIL                                # noqa: E402
from crm_rl.evaluate import evaluate                                   # noqa: E402
from crm_rl.industries import INDUSTRIES, make_config                  # noqa: E402
from crm_rl.policies import RuleBasedSalesperson                       # noqa: E402
from crm_rl.splits import VALIDATION                                   # noqa: E402
from crm_rl.stats import paired_bootstrap_ci                           # noqa: E402

SETTING, SEEDS = "lr3e-4_ent0.01_rollout1024", (100, 101)


def r3(industry):
    t = json.loads((ROOT / "results" / "v5" / industry / "tuned_salesperson.json").read_text())
    return RuleBasedSalesperson(t["cadence_small"], t["cadence_big"],
                                CALL if t["first_channel"] == "call" else EMAIL,
                                pause_after_pushback=t["pause_after_pushback"])


def agent_returns(industry, privileged):
    cfg, runs = make_config(industry), ROOT / "results" / "v5" / industry / "runs"
    per_seed, wins = [], []
    for seed in SEEDS:
        path = runs / f"ppo_{SETTING}_s{seed}{'_privileged' if privileged else ''}" / "best_model.zip"
        df = evaluate(AgentPolicy(load_model("ppo", path), "ppo"), VALIDATION, cfg,
                      PrivilegedWrapper if privileged else None)
        per_seed.append(df["return"].to_numpy())
        wins.append(df["won"].mean())
    return np.mean(per_seed, axis=0), [a.mean() for a in per_seed], float(np.mean(wins))


def main():
    rows = []
    for ind in INDUSTRIES:
        base = evaluate(r3(ind), VALIDATION, make_config(ind))
        ref = base["return"].to_numpy()
        rows.append({"industry": ind, "policy": "R3 top performer", "return": ref.mean(),
                     "by_seed": "", "win_rate": base["won"].mean(), "vs R3": ""})
        for priv in (False, True):
            avg, by_seed, win = agent_returns(ind, priv)
            m, lo, hi = paired_bootstrap_ci(avg, ref)
            rows.append({"industry": ind, "policy": "PPO privileged" if priv else "PPO normal",
                         "return": avg.mean(), "by_seed": " / ".join(f"{x:.3f}" for x in by_seed),
                         "win_rate": win, "vs R3": f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] ({m / ref.mean():+.0%})"})
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "v5" / "e4_headroom.csv"
    df.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
