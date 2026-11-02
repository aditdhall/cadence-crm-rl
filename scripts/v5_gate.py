"""v5 step 5: sanity gate per industry, on VALIDATION customers only.

Tunes R3 (the rule-based top performer) for each industry, scores R0 random,
R1 typical rep, R2 sequence-follower and R3, and checks the gate:
R3 > R0 and R3 > R1, each with a 95% paired CI excluding zero.
Deal value is 1 in every v5 industry, so R3 uses one cadence for all deals.

Writes results/v5/<industry>/baselines_validation.csv and tuned_salesperson.json.

Usage:
    .venv/bin/python scripts/v5_gate.py [I1_bank I2_olist I3_saas]
"""
import itertools
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crm_rl.customer import CALL, EMAIL                                   # noqa: E402
from crm_rl.evaluate import evaluate, summarize                            # noqa: E402
from crm_rl.industries import INDUSTRIES, make_config                       # noqa: E402
from crm_rl.policies import RandomPolicy, RuleBasedSalesperson             # noqa: E402
from crm_rl.reps import SequenceRep, TypicalRep                            # noqa: E402
from crm_rl.splits import VALIDATION                                       # noqa: E402
from crm_rl.stats import paired_bootstrap_ci                               # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "v5"
CADENCES = range(1, 8)
PAUSES = (0, 1, 2, 3, 5, 7)


def r3(cadence, channel, pause):
    return RuleBasedSalesperson(cadence, cadence, channel, pause_after_pushback=pause)


def _score(args):
    industry, policy = args
    df = evaluate(policy, VALIDATION, make_config(industry))
    return df["return"].to_numpy(), summarize(df) | {"lost_" + k: v for k, v in
                                                    df["lost_reason"].value_counts(normalize=True).items()}


def gate(industry: str) -> bool:
    grid = list(itertools.product(CADENCES, (CALL, EMAIL), PAUSES))
    named = [("R0 random", RandomPolicy()), ("R1 typical rep", TypicalRep()),
             ("R2 sequence-follower", SequenceRep())] + [(r3(*g).name, r3(*g)) for g in grid]
    with ProcessPoolExecutor() as pool:
        scored = list(pool.map(_score, [(industry, p) for _, p in named]))
    per_customer = {n: s[0] for (n, _), s in zip(named, scored)}
    table = pd.DataFrame([{"policy": n, **s[1]} for (n, _), s in zip(named, scored)])
    rules = table.iloc[3:]
    best_i = rules["return"].idxmax()
    cadence, channel, pause = grid[best_i - 3]
    best = table.loc[best_i, "policy"]
    table.loc[best_i, "policy"] = "R3 top performer (tuned)"
    per_customer["R3 top performer (tuned)"] = per_customer[best]

    out = OUT / industry
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / "baselines_validation.csv", index=False)
    (out / "tuned_salesperson.json").write_text(json.dumps(
        {"cadence_small": cadence, "cadence_big": cadence,
         "first_channel": "call" if channel == CALL else "email", "pause_after_pushback": pause}, indent=2))

    shown = table[table["policy"].str.startswith(("R0", "R1", "R2", "R3"))]
    cols = ["policy", "return", "win_rate", "actions_per_deal", "days_to_close",
            "preferred_channel_rate", "walked_away", "went_cold"]
    print(f"\n=== {industry}: R3 = {best}")
    print(shown[cols].round(3).to_string(index=False))
    ok = True
    for worse in ("R0 random", "R1 typical rep", "R2 sequence-follower"):
        mean, lo, hi = paired_bootstrap_ci(per_customer["R3 top performer (tuned)"], per_customer[worse])
        gated = worse != "R2 sequence-follower"
        passed = lo > 0
        ok &= passed or not gated
        print(f"R3 - {worse}: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] {'ok' if passed else 'NOT CLEAR'}"
              f"{'' if gated else ' (info only)'}")
    mean, lo, hi = paired_bootstrap_ci(per_customer["R2 sequence-follower"], per_customer["R1 typical rep"])
    print(f"R2 - R1: {mean:+.3f} [{lo:+.3f}, {hi:+.3f}] (info only)")
    print("GATE:", "PASS" if ok else "FAIL")
    return ok


if __name__ == "__main__":
    names = sys.argv[1:] or list(INDUSTRIES)
    results = {ind: gate(ind) for ind in names}
    sys.exit(0 if all(results.values()) else 1)
