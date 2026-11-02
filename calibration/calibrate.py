"""Calibrate each industry by simulated moments.

For one industry: run its replay policy (calibration/replay.py) on the
calibration customers, compute the same statistics as in the real data, and
search a few dials (crm_rl/industries.py FITTED) to bring them within
tolerance. The search goes one dial at a time over a grid, three rounds.
Loss = sum of ((simulated - target) / tolerance)^2 over the fitted targets,
so a loss below the number of targets means "inside tolerance on average".

Writes calibration/fit_report.md. The chosen dials are copied by hand into
FITTED in crm_rl/industries.py, and tests/test_industry_calibration.py checks
that every fitted target stays inside its tolerance.

Usage:
    .venv/bin/python calibration/calibrate.py [I1_bank I2_olist I3_saas] [--report-only]
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from calibration.replay import replay_policy                    # noqa: E402
from crm_rl.customer import CALL, Reply                          # noqa: E402
from crm_rl.env import SalesEnv                                   # noqa: E402
from crm_rl.evaluate import run_episode                           # noqa: E402
from crm_rl.industries import FITTED, INDUSTRIES, TARGETS_USED, make_config  # noqa: E402
from crm_rl.splits import CALIBRATION                             # noqa: E402

HERE = Path(__file__).resolve().parent
TARGETS = yaml.safe_load((HERE / "targets.yaml").read_text())
GRIDS = {
    "answer_scale_call": np.round(np.arange(0.20, 1.21, 0.04), 2),
    "start_new": np.round(np.arange(0.0, 0.91, 0.025), 3),
    "start_existing": np.round(np.arange(0.0, 1.001, 0.025), 3),
    "p_quote_request": np.round(np.arange(0.2, 1.001, 0.05), 2),
    "quote_engagement_threshold": np.round(np.arange(0.2, 0.81, 0.05), 2),
    "ready_day_min": np.arange(0, 121, 5),
    "p_budget_freeze": np.round(np.arange(0.0, 1.001, 0.05), 2),
    "p_not_ready": np.round(np.arange(0.0, 0.81, 0.05), 2),
    "ready_day_max": np.arange(20, 171, 10),
    "p_returns_when_ready": np.round(np.arange(0.0, 1.01, 0.1), 1),
}


def simulate(industry: str, dials: dict, seeds=CALIBRATION) -> pd.DataFrame:
    """One row per calibration customer under the replay policy."""
    env = SalesEnv(cfg=make_config(industry, **dials))
    policy = replay_policy(industry)
    rows = []
    for s in seeds:
        r = run_episode(env, policy, int(s), record=True)
        calls = [x for x in r["log"] if x["action"] == CALL]
        rows.append({"won": r["won"], "days": r["days"], "existing": env.customer.profile.is_existing,
                     "calls": len(calls),
                     "calls_answered": sum(x["reply"] != Reply.NO_ANSWER for x in calls)})
    return pd.DataFrame(rows)


def moments(industry: str, df: pd.DataFrame) -> dict:
    won = df[df["won"]]
    if industry == "I1_bank":
        return {"conversion_not_previously_contacted": df.loc[~df["existing"], "won"].mean(),
                "conversion_previously_contacted": df.loc[df["existing"], "won"].mean(),
                "call_answer_rate": df["calls_answered"].sum() / max(1, df["calls"].sum()),
                "conversion": df["won"].mean()}
    if industry == "I2_olist":
        q = won["days"].quantile([0.25, 0.5, 0.75, 0.9]) if len(won) else pd.Series(np.nan, [.25, .5, .75, .9])
        return {"lead_to_win": df["won"].mean(),
                **{f"won_within_{k}_days": (df["won"] & (df["days"] <= k)).mean() for k in (30, 90, 150)},
                "days_to_win": {f"p{int(k * 100)}": v for k, v in q.items()}}
    if industry == "I3_saas":
        new, old = df[~df["existing"]], df[df["existing"]]
        return {"win_rate_new_business": new["won"].mean(), "win_rate_expansion": old["won"].mean(),
                "cycle_days_new_business": new.loc[new["won"], "days"].mean(),
                "cycle_days_expansion": old.loc[old["won"], "days"].mean()}
    raise ValueError(industry)


def target(industry: str, name: str) -> dict:
    if name == "call_answer_rate":
        return TARGETS["reps"]["cold_call_answered"]
    return TARGETS["industries"][industry]["targets"][name]


def gaps(industry: str, m: dict) -> list[tuple[str, float, float, float]]:
    """(name, simulated, target, tolerance) for every fitted number."""
    out = []
    for name in TARGETS_USED[industry]:
        t = target(industry, name)
        if isinstance(t["value"], dict):
            for k, v in t["value"].items():
                out.append((f"{name}.{k}", m[name][k], v, t["tolerance"][k]))
        else:
            out.append((name, m[name], t["value"], t["tolerance"]))
    return out


def loss(industry: str, dials: dict) -> float:
    m = moments(industry, simulate(industry, dials))
    total = 0.0
    for _, sim, tgt, tol in gaps(industry, m):
        total += 100.0 if sim is None or np.isnan(sim) else ((sim - tgt) / tol) ** 2
    return total


def _job(args):
    industry, dials = args
    return loss(industry, dials)


def search(industry: str, rounds: int = 3) -> dict:
    dials = dict(FITTED[industry])
    with ProcessPoolExecutor() as pool:
        for rnd in range(rounds):
            for name in dials:
                grid = GRIDS[name]
                trials = [{**dials, name: type(dials[name])(v)} for v in grid]
                losses = list(pool.map(_job, [(industry, t) for t in trials]))
                dials = trials[int(np.argmin(losses))]
                print(f"  round {rnd + 1} {name} = {dials[name]}  loss {min(losses):.2f}", flush=True)
    return dials


def report(industry: str, dials: dict) -> str:
    m = moments(industry, simulate(industry, dials))
    lines = [f"## {industry}", "", f"Dials: `{dials}`", "",
             "| Target | Simulated | Real | Tolerance | Inside? |", "|---|---|---|---|---|"]
    for name, sim, tgt, tol in gaps(industry, m):
        ok = abs(sim - tgt) <= tol
        lines.append(f"| {name} | {sim:.4g} | {tgt:.4g} | ±{tol:.3g} | {'yes' if ok else '**no**'} |")
    extra = {k: v for k, v in m.items() if k not in TARGETS_USED[industry]}
    if extra:
        lines += ["", "Not fitted: " + ", ".join(f"{k} {v:.4g}" for k, v in extra.items())]
    return "\n".join(lines) + "\n"


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("--")] or list(INDUSTRIES)
    sections = []
    for ind in names:
        dials = FITTED[ind] if "--report-only" in sys.argv else search(ind)
        print(f"{ind}: {dials}")
        sections.append(report(ind, dials))
        print(sections[-1])
    out = HERE / "fit_report.md"
    out.write_text("# Calibration fit (calibration customers, replay policies)\n\n"
                   "Generated by calibration/calibrate.py.\n\n" + "\n".join(sections))


if __name__ == "__main__":
    main()
