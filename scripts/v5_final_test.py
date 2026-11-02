"""v5 one-time test: opens the fresh test customers of every industry once.

Runs every policy from E1, E2 and E3 on 2,000 test customers per target
(I1 bank, I2 Olist, I3 SaaS, and the truck holdout I4), then writes
results/test_v5/REPORT.md with 95% CIs (two-level bootstrap: customers x
training seeds). Refuses to run twice.

    .venv/bin/python scripts/v5_final_test.py --list      # what would run, nothing evaluated
    .venv/bin/python scripts/v5_final_test.py --dry-run   # same pipeline on validation customers
    .venv/bin/python scripts/v5_final_test.py             # the real, one-time test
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

from crm_rl.agents import AgentPolicy, load_model                     # noqa: E402
from crm_rl.config import DEFAULT_CONFIG                              # noqa: E402
from crm_rl.evaluate import evaluate                                  # noqa: E402
from crm_rl.hparams import FINAL_SEEDS                                # noqa: E402
from crm_rl.industries import INDUSTRIES, TRUCK_HOLDOUT, make_config  # noqa: E402
from crm_rl.policies import RandomPolicy                              # noqa: E402
from crm_rl.report import FIELDS, compare                             # noqa: E402
from crm_rl.reps import SequenceRep, TypicalRep                       # noqa: E402
from crm_rl.splits import TEST_V5, VALIDATION                         # noqa: E402
from scripts.v5_e1_e2_report import transfer_diff                     # noqa: E402
from scripts.v5_e3_report import MIX_SETTINGS, rule                   # noqa: E402

V5 = ROOT / "results" / "v5"
SHORT = {"I1_bank": "bank", "I2_olist": "Olist", "I3_saas": "SaaS", "I4_trucks": "trucks"}
TARGETS = (*INDUSTRIES, "I4_trucks")


def rule_file(source):
    if source == "mix":
        return V5 / "mix" / "tuned_salesperson.json"
    if source == "trucks_v3":
        return ROOT / "results" / "tuned_salesperson.json"
    return V5 / source / "tuned_salesperson.json"


def model_path(algo, source, seed):
    if source == "mix":
        return V5 / "mix" / "runs" / f"{algo}_{MIX_SETTINGS[algo]}_s{seed}" / "best_model.zip"
    if source == "trucks_v3":
        chosen = json.loads((ROOT / "results" / "chosen_settings.json").read_text())[algo]
        return ROOT / "results" / "runs" / f"{algo}_{chosen}_s{seed}" / "best_model.zip"
    chosen = json.loads((V5 / source / "chosen_settings.json").read_text())[algo]
    return V5 / source / "runs" / f"{algo}_{chosen}_s{seed}" / "best_model.zip"


def label(kind, source, target):
    name = {"mix": "generalist", "trucks_v3": "trained on trucks (v3)"}.get(source)
    if kind == "rule":
        if source == target:
            return "R3 tuned here"
        return "R3 on the mix" if source == "mix" else f"R3 from {SHORT.get(source, 'trucks (v3)')}"
    algo = kind.upper()
    if source == target:
        return f"{algo} specialist"
    return f"{algo} {name}" if name else f"{algo} from {SHORT[source]}"


def jobs():
    out = []
    for target in TARGETS:
        out += [(target, "R0 random", "random", None, 0), (target, "R1 typical rep", "r1", None, 0),
                (target, "R2 sequence-follower", "r2", None, 0)]
        rule_sources = [*INDUSTRIES, "mix"] + (["trucks_v3"] if target == "I4_trucks" else [])
        for src in rule_sources:
            src_eff = "trucks_v3" if src == "trucks_v3" else src
            name = "R3 tuned here" if src == "trucks_v3" else label("rule", src, target)
            out.append((target, name, "rule", src_eff, 0))
        for algo in ("ppo", "dqn"):
            for src in (*INDUSTRIES, "mix"):
                for seed in FINAL_SEEDS:
                    out.append((target, label(algo, src, target), algo, src, seed))
            if target == "I4_trucks" and algo == "ppo":
                for seed in FINAL_SEEDS:
                    out.append((target, "PPO specialist", algo, "trucks_v3", seed))
    return out


def run(job_and_customers):
    (target, name, kind, source, seed), customers = job_and_customers
    cfg = TRUCK_HOLDOUT if target == "I4_trucks" else make_config(target)
    if kind == "random":
        policy = RandomPolicy()
    elif kind == "r1":
        policy = TypicalRep()
    elif kind == "r2":
        policy = SequenceRep()
    elif kind == "rule":
        policy = rule(json.loads(rule_file(source).read_text()))
    else:
        policy = AgentPolicy(load_model(kind, model_path(kind, source, seed)), kind.upper())
        if source == "trucks_v3":
            cfg = DEFAULT_CONFIG   # v3 truck agent reads days on its own 60-day scale; same customers
    df = evaluate(policy, customers, cfg)
    return (target, name), {f: df[f].astype(float).to_numpy() for f in FIELDS}


def stack(results, target, name):
    arrs = [a for (t, n), a in results if t == target and n == name]
    return {f: np.stack([a[f] for a in arrs]) for f in FIELDS}


def table(rows, cols):
    head = "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n"
    return head + "\n".join("| " + " | ".join(str(r[c]) for c in cols) + " |" for r in rows) + "\n"


def fmt(r, m, pct=False):
    f = (lambda x: f"{x:.1%}") if pct else (lambda x: f"{x:.3f}")
    return f"{f(r[m])} [{f(r[m + '_lo'])}, {f(r[m + '_hi'])}]"


def diff(r, m="return"):
    return f"{r[m + '_diff']:+.3f} [{r[m + '_diff_lo']:+.3f}, {r[m + '_diff_hi']:+.3f}]"


def report(results, out: Path, customers_note: str):
    names_by_target = {t: list(dict.fromkeys(n for (tt, n), _ in results if tt == t)) for t in TARGETS}
    lines = [f"# v5 one-time test\n\n{customers_note}\n\nReturn and win rate with 95% CIs "
             "(two-level bootstrap: customers x 5 training seeds); Δ is the paired difference from the "
             "reference named in each section.\n"]
    all_rows = []

    lines.append("\n## E1: each industry, reference = R3 tuned on that industry\n")
    for t in INDUSTRIES:
        names = ["R0 random", "R1 typical rep", "R2 sequence-follower", "R3 tuned here",
                 "PPO specialist", "DQN specialist"]
        rows = compare({n: stack(results, t, n) for n in names}, "R3 tuned here")
        all_rows += [{"section": "E1", "target": t, **r} for r in rows]
        lines.append(f"\n### {t}\n\n" + table(
            [{"Policy": r["policy"], "Return": fmt(r, "return"), "Δ return": diff(r),
              "Win rate": fmt(r, "win_rate", True), "Actions/deal": f"{r['actions_per_deal']:.1f}",
              "Preferred channel": f"{r['preferred_channel_rate']:.1%}",
              "Early contact": f"{r['early_contact_rate']:.1%}",
              "Days to close": f"{r['days_to_close']:.1f}"} for r in rows],
            ["Policy", "Return", "Δ return", "Win rate", "Actions/deal", "Preferred channel",
             "Early contact", "Days to close"]))

    lines.append("\n## E2: transfer between industries (return). Loss = here − moved; "
                 "gap = R3's loss − RL's loss (positive: RL lost less)\n\n")
    e2 = []
    for t in INDUSTRIES:
        rule_here = stack(results, t, "R3 tuned here")["return"]
        for s in INDUSTRIES:
            if s == t:
                continue
            rule_moved = stack(results, t, f"R3 from {SHORT[s]}")["return"]
            row = {"Source → target": f"{SHORT[s]} → {SHORT[t]}",
                   "R3 loss": f"{rule_here.mean() - rule_moved.mean():+.3f}"}
            for algo in ("PPO", "DQN"):
                here = stack(results, t, f"{algo} specialist")["return"]
                moved = stack(results, t, f"{algo} from {SHORT[s]}")["return"]
                d, lo, hi = transfer_diff(rule_here, rule_moved, here, moved)
                row[f"{algo} loss"] = f"{here.mean() - moved.mean():+.3f}"
                row[f"Gap R3 − {algo}"] = f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
                all_rows.append({"section": "E2", "target": t, "source": s, "algo": algo,
                                 "rule_loss": rule_here.mean() - rule_moved.mean(),
                                 "rl_loss": here.mean() - moved.mean(), "gap": d, "gap_lo": lo, "gap_hi": hi})
            e2.append(row)
    lines.append(table(e2, ["Source → target", "R3 loss", "PPO loss", "Gap R3 − PPO", "DQN loss", "Gap R3 − DQN"]))

    lines.append("\n## E3: generalist, reference = R3 on the mix (one rule for all three industries)\n")
    for t in TARGETS:
        names = ["R3 on the mix", "R3 tuned here", "PPO generalist", "PPO specialist", "DQN generalist"]
        if t == "I4_trucks":
            names += ["PPO from bank", "PPO from Olist", "PPO from SaaS", "R1 typical rep", "R2 sequence-follower"]
        names = [n for n in names if n in names_by_target[t]]
        rows = compare({n: stack(results, t, n) for n in names}, "R3 on the mix")
        all_rows += [{"section": "E3", "target": t, **r} for r in rows]
        note = " (holdout: R3 tuned here and PPO specialist are v3's truck rule and agents)" if t == "I4_trucks" else ""
        lines.append(f"\n### {t}{note}\n\n" + table(
            [{"Policy": r["policy"], "Return": fmt(r, "return"), "Δ vs mix rule": diff(r),
              "Win rate": fmt(r, "win_rate", True)} for r in rows],
            ["Policy", "Return", "Δ vs mix rule", "Win rate"]))

    out.mkdir(parents=True, exist_ok=True)
    (out / "REPORT.md").write_text("".join(lines))
    pd.DataFrame(all_rows).to_csv(out / "summary.csv", index=False)
    np.savez_compressed(out / "per_customer.npz",
                        **{f"{t}|{n}|{f}": stack(results, t, n)[f]
                           for t in TARGETS for n in names_by_target[t] for f in ("return", "won")})
    print("".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="validation customers, separate output folder")
    ap.add_argument("--list", action="store_true", help="print what would run and exit")
    args = ap.parse_args()
    all_jobs = jobs()
    if args.list:
        counts = pd.Series([f"{t} | {n}" for t, n, *_ in all_jobs]).value_counts(sort=False)
        print(counts.to_string())
        print(f"\n{len(all_jobs)} evaluations x 2,000 customers each; test ranges: "
              + ", ".join(f"{t} {r.start:,}-{r.stop - 1:,}" for t, r in TEST_V5.items()))
        return
    out = ROOT / "results" / ("test_v5_dry_run" if args.dry_run else "test_v5")
    if not args.dry_run and (out / "per_customer.npz").exists():
        sys.exit("Test customers were already opened; results are in results/test_v5/. Not re-running.")
    customers = {t: (VALIDATION if args.dry_run else TEST_V5[t]) for t in TARGETS}
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run, [(j, customers[j[0]]) for j in all_jobs]))
    note = ("DRY RUN on validation customers (1,000 per target): not the test."
            if args.dry_run else "Test customers: 2,000 per target, fresh ranges, opened once "
            f"({', '.join(f'{SHORT[t]} {r.start:,}+' for t, r in TEST_V5.items())}).")
    report(results, out, note)


if __name__ == "__main__":
    main()
