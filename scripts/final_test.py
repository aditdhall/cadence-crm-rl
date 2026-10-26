"""Step 5: the one-time evaluation on held-out test customers.

Runs every policy on the 2,000 test customers of market A and of market B,
then reports all metrics with 95% confidence intervals versus the tuned
salesperson. Refuses to run twice: test customers are opened once.

    .venv/bin/python scripts/final_test.py --dry-run   # same pipeline on validation customers
    .venv/bin/python scripts/final_test.py             # the real, one-time test
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.agents import AgentPolicy, load_model                       # noqa: E402
from crm_rl.customer import CALL, EMAIL                                 # noqa: E402
from crm_rl.evaluate import evaluate                                    # noqa: E402
from crm_rl.hparams import FINAL_SEEDS, GRID                            # noqa: E402
from crm_rl.markets import MARKETS                                      # noqa: E402
from crm_rl.policies import RandomPolicy, RuleBasedSalesperson, SpamPolicy  # noqa: E402
from crm_rl.report import FIELDS, METRICS, compare                      # noqa: E402
from crm_rl.splits import TEST, VALIDATION                              # noqa: E402

RESULTS = ROOT / "results"
CHOSEN = json.loads((RESULTS / "chosen_settings.json").read_text())


def salesperson(path: Path) -> RuleBasedSalesperson:
    t = json.loads(path.read_text())
    return RuleBasedSalesperson(t["cadence_small"], t["cadence_big"],
                                CALL if t["first_channel"] == "call" else EMAIL,
                                pause_after_pushback=t["pause_after_pushback"])


def jobs_for(market: str):
    """(label, kind, detail) for every policy evaluated in a market."""
    jobs = [("Random", "random", None), ("Spam every day", "spam", None),
            ("Salesperson tuned on A", "sales", "tuned_salesperson.json")]
    if market == "B":
        jobs.append(("Salesperson re-tuned on B", "sales", "tuned_salesperson_market_B.json"))
    runs = RESULTS / ("runs" if market == "A" else f"market_{market}/runs")
    for algo in ("ppo", "dqn"):
        for seed in FINAL_SEEDS:
            path = runs / f"{algo}_{CHOSEN[algo]}_s{seed}" / "best_model.zip"
            jobs.append((algo.upper(), algo, str(path)))
    return jobs


def run_job(args):
    market, (label, kind, detail), seeds = args
    if kind == "random":
        policy = RandomPolicy()
    elif kind == "spam":
        policy = SpamPolicy()
    elif kind == "sales":
        policy = salesperson(RESULTS / detail)
    else:
        history = GRID[kind][CHOSEN[kind]].get("history", 1)
        policy = AgentPolicy(load_model(kind, detail), kind, history)
    df = evaluate(policy, seeds, MARKETS[market])
    assert df["invalid_actions"].sum() == 0
    return market, label, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    seeds = VALIDATION if args.dry_run else TEST
    out = RESULTS / ("dry_run_validation" if args.dry_run else "test")
    if not args.dry_run and (out / "per_customer.csv").exists():
        sys.exit("Test customers were already opened; results are in results/test/. Not re-running.")
    out.mkdir(parents=True, exist_ok=True)

    tasks = [(m, job, seeds) for m in ("A", "B") for job in jobs_for(m)]
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_job, tasks))

    frames = []
    for market, label, df in results:
        frames.append(df.assign(market=market, policy=label))
    per_customer = pd.concat(frames)
    per_customer.drop(columns=["lost_reason"]).to_csv(out / "per_customer.csv", index=False)

    tables = {}
    for market in ("A", "B"):
        policies = {}
        for _, label, df in [r for r in results if r[0] == market]:
            arr = {f: df[f].to_numpy(dtype=float) for f in FIELDS}
            if label in policies:
                policies[label] = {f: np.vstack([policies[label][f], arr[f]]) for f in FIELDS}
            else:
                policies[label] = {f: arr[f][None] for f in FIELDS}
        reference = "Salesperson tuned on A" if market == "A" else "Salesperson re-tuned on B"
        table = pd.DataFrame(compare(policies, reference))
        table.to_csv(out / f"summary_market_{market}.csv", index=False)
        tables[market] = (table, reference)

    with open(out / "REPORT.md", "w") as f:
        f.write(f"# {'DRY RUN on validation customers' if args.dry_run else 'Test results'}\n\n")
        f.write(f"{len(seeds)} customers per market; RL rows pool 5 training seeds. "
                "Brackets: 95% bootstrap CI (customers and seeds resampled). "
                "Δ = difference from the reference salesperson, paired on the same customers.\n")
        for market, (table, reference) in tables.items():
            f.write(f"\n## Market {market} (reference: {reference})\n\n")
            for m in METRICS:
                f.write(f"\n### {m}\n\n| Policy | Value [95% CI] | Δ vs reference [95% CI] |\n|---|---|---|\n")
                for _, r in table.iterrows():
                    f.write(f"| {r['policy']} | {r[m]:.3f} [{r[m + '_lo']:.3f}, {r[m + '_hi']:.3f}] | "
                            f"{r[m + '_diff']:+.3f} [{r[m + '_diff_lo']:+.3f}, {r[m + '_diff_hi']:+.3f}] |\n")
    print((out / "REPORT.md").read_text())


if __name__ == "__main__":
    main()
