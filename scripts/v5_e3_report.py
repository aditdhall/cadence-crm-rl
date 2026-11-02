"""E3 generalist on VALIDATION customers.

1. Tunes one rule for all three industries ("R3 on the mix"): the gate's 84
   rules, picked by mean validation return over I1-I3.
2. Scores, in each training industry and on the truck holdout (I4, never
   trained or tuned on by v5): the generalist PPO / DQN (5 seeds), the
   specialists from E1, R3 tuned per industry, R3 on the mix, R1 and R2.
   On the holdout also R3 tuned on trucks (v3) and v3's truck PPO (5 seeds).
3. Compares everything with R3 on the mix (two-level bootstrap CIs).

Writes results/v5/mix/tuned_salesperson.json and results/v5/e3_validation.csv.

Usage:
    .venv/bin/python scripts/v5_e3_report.py
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.agents import AgentPolicy, load_model                    # noqa: E402
from crm_rl.config import DEFAULT_CONFIG                             # noqa: E402
from crm_rl.customer import CALL, EMAIL                              # noqa: E402
from crm_rl.evaluate import evaluate                                 # noqa: E402
from crm_rl.hparams import FINAL_SEEDS, GRID                         # noqa: E402
from crm_rl.industries import INDUSTRIES, TRUCK_HOLDOUT, make_config  # noqa: E402
from crm_rl.policies import RuleBasedSalesperson                     # noqa: E402
from crm_rl.report import FIELDS, compare                            # noqa: E402
from crm_rl.reps import SequenceRep, TypicalRep                      # noqa: E402
from crm_rl.splits import VALIDATION                                 # noqa: E402

V5 = ROOT / "results" / "v5"
SHORT = {"I1_bank": "bank", "I2_olist": "Olist", "I3_saas": "SaaS"}
MIX_SETTINGS = {"ppo": "lr3e-4_ent0.01_rollout1024", "dqn": "lr1e-4_explore0.3"}
TARGETS = (*INDUSTRIES, "I4_trucks")
CADENCES, PAUSES = range(1, 8), (0, 1, 2, 3, 5, 7)


def cfg_of(target):
    return TRUCK_HOLDOUT if target == "I4_trucks" else make_config(target)


def rule(t: dict):
    return RuleBasedSalesperson(t["cadence_small"], t["cadence_big"],
                                CALL if t["first_channel"] == "call" else EMAIL,
                                pause_after_pushback=t["pause_after_pushback"])


def _rule_score(args):
    c, ch, pause = args
    p = RuleBasedSalesperson(c, c, ch, pause_after_pushback=pause)
    return np.mean([evaluate(p, VALIDATION, make_config(i))["return"].mean() for i in INDUSTRIES])


def tune_mix_rule(pool) -> dict:
    grid = list(itertools.product(CADENCES, (CALL, EMAIL), PAUSES))
    scores = list(pool.map(_rule_score, grid))
    c, ch, pause = grid[int(np.argmax(scores))]
    t = {"cadence_small": c, "cadence_big": c, "first_channel": "call" if ch == CALL else "email",
         "pause_after_pushback": pause}
    (V5 / "mix").mkdir(exist_ok=True)
    (V5 / "mix" / "tuned_salesperson.json").write_text(json.dumps(t, indent=2))
    print(f"R3 on the mix: {t} (mean return over industries {max(scores):.3f})")
    return t


def policy_for(label, detail, seed):
    if label == "R1 typical rep":
        return TypicalRep()
    if label == "R2 sequence-follower":
        return SequenceRep()
    if label.startswith("R3"):
        return rule(detail)
    algo, source = detail
    if source == "mix":
        path = V5 / "mix" / "runs" / f"{algo}_{MIX_SETTINGS[algo]}_s{seed}" / "best_model.zip"
    elif source == "trucks_v3":
        chosen = json.loads((ROOT / "results" / "chosen_settings.json").read_text())[algo]
        path = ROOT / "results" / "runs" / f"{algo}_{chosen}_s{seed}" / "best_model.zip"
    else:
        chosen = json.loads((V5 / source / "chosen_settings.json").read_text())[algo]
        path = V5 / source / "runs" / f"{algo}_{chosen}_s{seed}" / "best_model.zip"
    return AgentPolicy(load_model(algo, path), algo.upper())


def jobs(mix_rule):
    out = []
    for target in TARGETS:
        own = [("R1 typical rep", None, 0), ("R2 sequence-follower", None, 0),
               ("R3 on the mix", mix_rule, 0)]
        if target in INDUSTRIES:
            own.append((f"R3 tuned on {SHORT[target]}",
                        json.loads((V5 / target / "tuned_salesperson.json").read_text()), 0))
        else:
            own.append(("R3 tuned on trucks (v3)",
                        json.loads((ROOT / "results" / "tuned_salesperson.json").read_text()), 0))
        for algo in ("ppo", "dqn"):
            for seed in FINAL_SEEDS:
                own.append((f"{algo.upper()} generalist", (algo, "mix"), seed))
                for source in INDUSTRIES:
                    if target == "I4_trucks" or source == target:
                        name = (f"{algo.upper()} specialist" if source == target
                                else f"{algo.upper()} from {SHORT[source]}")
                        own.append((name, (algo, source), seed))
                if target == "I4_trucks" and algo == "ppo":
                    own.append(("PPO trained on trucks (v3)", (algo, "trucks_v3"), seed))
        out += [(target, *j) for j in own]
    return out


def run(job):
    target, label, detail, seed = job
    # v3 truck PPO sees days on its own (60-day) scale; same customers either way.
    cfg = DEFAULT_CONFIG if detail == ("ppo", "trucks_v3") else cfg_of(target)
    df = evaluate(policy_for(label, detail, seed), VALIDATION, cfg)
    return (target, label), {f: df[f].astype(float).to_numpy() for f in FIELDS}


def main():
    with ProcessPoolExecutor() as pool:
        mix_rule = tune_mix_rule(pool)
        results = list(pool.map(run, jobs(mix_rule)))
    rows = []
    for target in TARGETS:
        labels = list(dict.fromkeys(l for (t, l), _ in results if t == target))
        pols = {l: {f: np.stack([a[f] for (t, ll), a in results if t == target and ll == l]) for f in FIELDS}
                for l in labels}
        for r in compare(pols, "R3 on the mix"):
            rows.append({"target": target, **r})
    df = pd.DataFrame(rows)
    df.to_csv(V5 / "e3_validation.csv", index=False)
    for target in TARGETS:
        print(f"\n=== {target} (validation): return [95% CI], vs R3 on the mix")
        for _, r in df[df["target"] == target].iterrows():
            print(f"  {r['policy']:28s} {r['return']:.3f} [{r['return_lo']:.3f}, {r['return_hi']:.3f}]  "
                  f"win {r['win_rate']:.1%}  vs mix rule {r['return_diff']:+.3f} "
                  f"[{r['return_diff_lo']:+.3f}, {r['return_diff_hi']:+.3f}]")


if __name__ == "__main__":
    main()
