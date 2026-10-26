"""Step 3: tune the rule-based salesperson and sanity-check the simulator.

Runs only on VALIDATION customers. Test customers are not touched.

Gate (must hold before any RL training), on mean return:
    tuned salesperson  >  random
    tuned salesperson  >  spam every day (ignoring follow-up dates)
each with a 95% paired confidence interval that excludes zero.
Random vs spam is reported but not gated: in this simulator daily spam that
ignores requested dates loses even to random (see docs/FINDINGS.md).

Usage:
    .venv/bin/python scripts/check_simulator.py [--market B]
"""
import itertools
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crm_rl.customer import CALL, EMAIL                               # noqa: E402
from crm_rl.evaluate import evaluate, summarize                        # noqa: E402
from crm_rl.markets import MARKETS                                     # noqa: E402
from crm_rl.policies import RandomPolicy, RuleBasedSalesperson, SpamPolicy  # noqa: E402
from crm_rl.splits import VALIDATION                                   # noqa: E402
from crm_rl.stats import paired_bootstrap_ci                           # noqa: E402

CADENCES = range(1, 7)
PAUSES = (0, 1, 2, 3, 5, 7)
FIRST_CHANNELS = (CALL, EMAIL)
OUT = Path(__file__).resolve().parents[1] / "results"


def main():
    market = sys.argv[sys.argv.index("--market") + 1] if "--market" in sys.argv else "A"
    cfg = MARKETS[market]
    suffix = "" if market == "A" else f"_market_{market}"
    rows, per_customer = [], {}
    for policy in [RandomPolicy(), SpamPolicy()]:
        df = evaluate(policy, VALIDATION, cfg)
        per_customer[policy.name] = df["return"].to_numpy()
        rows.append({"policy": policy.name, **summarize(df)})
    for small, big, ch, pause in itertools.product(CADENCES, CADENCES, FIRST_CHANNELS, PAUSES):
        policy = RuleBasedSalesperson(cadence_small=small, cadence_big=big, first_channel=ch,
                                      pause_after_pushback=pause)
        df = evaluate(policy, VALIDATION, cfg)
        per_customer[policy.name] = df["return"].to_numpy()
        rows.append({"policy": policy.name, "cadence_small": small, "cadence_big": big,
                     "first_channel": "call" if ch == CALL else "email", "pause": pause,
                     **summarize(df)})
    table = pd.DataFrame(rows)

    sales = table[table["cadence_small"].notna()]
    best = sales.loc[sales["return"].idxmax()]

    OUT.mkdir(exist_ok=True)
    table.to_csv(OUT / f"baselines_validation{suffix}.csv", index=False)
    (OUT / f"tuned_salesperson{suffix}.json").write_text(json.dumps(
        {"cadence_small": int(best["cadence_small"]), "cadence_big": int(best["cadence_big"]),
         "first_channel": best["first_channel"], "pause_after_pushback": int(best["pause"])},
        indent=2))

    pd.set_option("display.width", 200)
    cols = ["policy", "return", "win_rate", "value_per_deal", "actions_per_deal",
            "days_to_close", "preferred_channel_rate", "early_contact_rate",
            "walked_away", "went_cold"]
    shown = pd.concat([table[table["cadence_small"].isna()],
                       sales[(sales["cadence_small"] == sales["cadence_big"])
                             & (sales["first_channel"] == best["first_channel"])
                             & (sales["pause"] == 0)],
                       sales.nlargest(8, "return")])
    print(table.shape[0], "policies evaluated; showing baselines, equal-cadence rules, top 5")
    print(shown[cols].round(3).to_string(index=False))
    print(f"\nTuned salesperson: {best['policy']}  (return {best['return']:.3f})")

    ok = True
    checks = [(best["policy"], "random", True), (best["policy"], "spam_daily", True),
              ("spam_daily", "random", False)]
    for better, worse, gated in checks:
        mean, lo, hi = paired_bootstrap_ci(per_customer[better], per_customer[worse])
        passed = lo > 0
        if gated:
            ok &= passed
        verdict = ("ok" if passed else "NOT CLEAR") if gated else "info only"
        print(f"{better} - {worse}: {mean:+.3f}  95% CI [{lo:+.3f}, {hi:+.3f}]  {verdict}")
    print("GATE:", "PASS" if ok else "FAIL")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
