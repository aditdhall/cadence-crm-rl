"""E1 (per industry) and E2 (transfer) on VALIDATION customers.

For every target industry, scores: R0-R2, R3 tuned on each industry, and the
final PPO / DQN agents (5 seeds) trained on each industry, all on the target's
validation customers. Then:
- E1: agents trained on the target vs R0-R3, with 95% CIs from the two-level
  bootstrap (customers x training seeds), relative to R3 tuned on the target.
- E2: transfer loss = (trained/tuned on target) - (trained/tuned on source,
  moved unchanged), for R3 and for each RL algorithm, and the difference
  between the rule's loss and RL's loss, with a paired bootstrap CI.

Writes results/v5/e1_validation.csv, e2_validation.csv and per_customer_validation.npz.

Usage:
    .venv/bin/python scripts/v5_e1_e2_report.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.agents import AgentPolicy, load_model                    # noqa: E402
from crm_rl.customer import CALL, EMAIL                              # noqa: E402
from crm_rl.evaluate import evaluate                                 # noqa: E402
from crm_rl.hparams import FINAL_SEEDS, GRID                         # noqa: E402
from crm_rl.industries import INDUSTRIES, make_config                # noqa: E402
from crm_rl.policies import RandomPolicy, RuleBasedSalesperson       # noqa: E402
from crm_rl.report import FIELDS, compare                            # noqa: E402
from crm_rl.reps import SequenceRep, TypicalRep                      # noqa: E402
from crm_rl.splits import VALIDATION                                 # noqa: E402

V5 = ROOT / "results" / "v5"
SHORT = {"I1_bank": "bank", "I2_olist": "Olist", "I3_saas": "SaaS"}


def r3(source):
    t = json.loads((V5 / source / "tuned_salesperson.json").read_text())
    return RuleBasedSalesperson(t["cadence_small"], t["cadence_big"],
                                CALL if t["first_channel"] == "call" else EMAIL,
                                pause_after_pushback=t["pause_after_pushback"])


def agent(source, algo, seed):
    chosen = json.loads((V5 / source / "chosen_settings.json").read_text())[algo]
    path = V5 / source / "runs" / f"{algo}_{chosen}_s{seed}" / "best_model.zip"
    return AgentPolicy(load_model(algo, path), algo.upper(), GRID[algo][chosen].get("history", 1))


def jobs():
    out = []
    for target in INDUSTRIES:
        out += [(target, "R0 random", None, None, None), (target, "R1 typical rep", None, None, None),
                (target, "R2 sequence-follower", None, None, None)]
        for source in INDUSTRIES:
            out.append((target, f"R3 from {SHORT[source]}", source, "r3", None))
            for algo in ("ppo", "dqn"):
                for seed in FINAL_SEEDS:
                    out.append((target, f"{algo.upper()} from {SHORT[source]}", source, algo, seed))
    return out


def run(job):
    target, label, source, kind, seed = job
    if label.startswith("R0"):
        policy = RandomPolicy()
    elif label.startswith("R1"):
        policy = TypicalRep()
    elif label.startswith("R2"):
        policy = SequenceRep()
    elif kind == "r3":
        policy = r3(source)
    else:
        policy = agent(source, kind, seed)
    df = evaluate(policy, VALIDATION, make_config(target))
    df["days"] = df["days"].astype(float)
    return job, {f: df[f].astype(float).to_numpy() for f in FIELDS}


def stack(results, target, label):
    arrs = [a for (t, l, *_), a in results if t == target and l == label]
    return {f: np.stack([a[f] for a in arrs]) for f in FIELDS}


def transfer_diff(rule_here, rule_moved, rl_here, rl_moved, n_boot=2000, seed=0):
    """Bootstrap of (rule's transfer loss) - (RL's transfer loss) in return."""
    rng = np.random.default_rng(seed)
    n = rule_here.shape[1]
    point = ((rule_here.mean() - rule_moved.mean()) - (rl_here.mean() - rl_moved.mean()))
    boots = []
    for _ in range(n_boot):
        c = rng.integers(0, n, n)
        s1 = rng.integers(0, rl_here.shape[0], rl_here.shape[0])
        s2 = rng.integers(0, rl_moved.shape[0], rl_moved.shape[0])
        boots.append((rule_here[:, c].mean() - rule_moved[:, c].mean())
                     - (rl_here[s1][:, c].mean() - rl_moved[s2][:, c].mean()))
    lo, hi = np.quantile(boots, [0.025, 0.975])
    return point, lo, hi


def main():
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run, jobs()))
    np.savez_compressed(V5 / "per_customer_validation.npz",
                        **{f"{t}|{l}|{f}": stack(results, t, l)[f]
                           for t, l in {(j[0], j[1]) for j, _ in results} for f in ("return", "won")})
    pd.set_option("display.width", 220)

    e1_rows = []
    for target in INDUSTRIES:
        s = SHORT[target]
        names = ["R0 random", "R1 typical rep", "R2 sequence-follower", f"R3 from {s}",
                 f"PPO from {s}", f"DQN from {s}"]
        pols = {n: stack(results, target, n) for n in names}
        for row in compare(pols, f"R3 from {s}"):
            e1_rows.append({"industry": target, **row})
    e1 = pd.DataFrame(e1_rows)
    e1.to_csv(V5 / "e1_validation.csv", index=False)
    print("=== E1 (validation): return [95% CI], difference vs R3 tuned on the same industry")
    for _, r in e1.iterrows():
        print(f"{r['industry']:9s} {r['policy']:22s} return {r['return']:.3f} [{r['return_lo']:.3f}, "
              f"{r['return_hi']:.3f}]  win {r['win_rate']:.1%}  actions {r['actions_per_deal']:.1f}  "
              f"vs R3 {r['return_diff']:+.3f} [{r['return_diff_lo']:+.3f}, {r['return_diff_hi']:+.3f}]")

    e2_rows = []
    for target in INDUSTRIES:
        t = SHORT[target]
        rule_here = stack(results, target, f"R3 from {t}")["return"]
        for source in INDUSTRIES:
            if source == target:
                continue
            s = SHORT[source]
            rule_moved = stack(results, target, f"R3 from {s}")["return"]
            row = {"source": source, "target": target,
                   "R3 re-tuned": rule_here.mean(), "R3 moved": rule_moved.mean(),
                   "R3 loss": rule_here.mean() - rule_moved.mean()}
            for algo in ("PPO", "DQN"):
                here = stack(results, target, f"{algo} from {t}")["return"]
                moved = stack(results, target, f"{algo} from {s}")["return"]
                d, lo, hi = transfer_diff(rule_here, rule_moved, here, moved)
                row |= {f"{algo} retrained": here.mean(), f"{algo} moved": moved.mean(),
                        f"{algo} loss": here.mean() - moved.mean(),
                        f"R3 loss - {algo} loss": d, f"{algo} diff lo": lo, f"{algo} diff hi": hi}
            e2_rows.append(row)
    e2 = pd.DataFrame(e2_rows)
    e2.to_csv(V5 / "e2_validation.csv", index=False)
    print("\n=== E2 transfer (validation, return). Loss = here - moved; positive gap = RL loses less than R3")
    for _, r in e2.iterrows():
        print(f"{SHORT[r['source']]:5s} -> {SHORT[r['target']]:5s} | R3 {r['R3 re-tuned']:.3f} -> moved "
              f"{r['R3 moved']:.3f} (loss {r['R3 loss']:+.3f}) | PPO {r['PPO retrained']:.3f} -> moved "
              f"{r['PPO moved']:.3f} (loss {r['PPO loss']:+.3f}) gap {r['R3 loss - PPO loss']:+.3f} "
              f"[{r['PPO diff lo']:+.3f}, {r['PPO diff hi']:+.3f}] | DQN {r['DQN retrained']:.3f} -> moved "
              f"{r['DQN moved']:.3f} (loss {r['DQN loss']:+.3f}) gap {r['R3 loss - DQN loss']:+.3f} "
              f"[{r['DQN diff lo']:+.3f}, {r['DQN diff hi']:+.3f}]")


if __name__ == "__main__":
    main()
