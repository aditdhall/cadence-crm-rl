"""v5 sensitivity check: does the ordering of policies survive if an
unsourced ("assumption") simulator setting is 50% lower or 50% higher?

For each industry and each assumption setting, the setting is multiplied by
0.5 and 1.5 (probabilities capped at 1) and the policies are re-scored on the
validation customers. Calibrated dials are NOT re-fitted, so this is a local
sensitivity check around the calibrated industry. R3 keeps the rules tuned on
the unperturbed industry (results/v5/<industry>/tuned_salesperson.json).

Trained agents are added in step 6, once they exist.

Writes results/v5/sensitivity_baselines.csv.

Usage:
    .venv/bin/python scripts/v5_sensitivity.py
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.customer import CALL, EMAIL                                    # noqa: E402
from crm_rl.evaluate import evaluate                                       # noqa: E402
from crm_rl.industries import FITTED, FIXED, INDUSTRIES, make_config        # noqa: E402
from crm_rl.policies import RuleBasedSalesperson                           # noqa: E402
from crm_rl.reps import SequenceRep, TypicalRep                            # noqa: E402
from crm_rl.splits import VALIDATION                                       # noqa: E402

# Unsourced behavior settings that plausibly change who wins. Each industry
# skips the ones it sets from evidence (FIXED) or calibration (FITTED).
ASSUMPTIONS = ["annoyance_per_contact", "walk_away_per_excess", "p_pushback_annoyed",
               "engagement_gain_positive", "p_lost_per_neglect_day", "p_followup_request",
               "positive_interest_weight", "patience_range", "p_prefers_call", "action_costs"]
FACTORS = (0.5, 1.5)
PROBABILITIES = {"walk_away_per_excess", "p_pushback_annoyed", "engagement_gain_positive",
                 "p_lost_per_neglect_day", "p_followup_request", "positive_interest_weight", "p_prefers_call"}


def perturb(cfg, name: str, factor: float):
    if name == "action_costs":
        return replace(cfg, cost_call=cfg.cost_call * factor, cost_email=cfg.cost_email * factor,
                       cost_quote=cfg.cost_quote * factor)
    v = getattr(cfg, name)
    if isinstance(v, tuple):
        return replace(cfg, **{name: tuple(x * factor for x in v)})
    v = v * factor
    return replace(cfg, **{name: min(v, 1.0) if name in PROBABILITIES else v})


def applies(industry: str, name: str) -> bool:
    return name not in FIXED[industry] and name not in FITTED[industry]


def policies(industry: str):
    t = json.loads((ROOT / "results" / "v5" / industry / "tuned_salesperson.json").read_text())
    r3 = RuleBasedSalesperson(t["cadence_small"], t["cadence_big"],
                              CALL if t["first_channel"] == "call" else EMAIL,
                              pause_after_pushback=t["pause_after_pushback"])
    return {"R1 typical rep": TypicalRep(), "R2 sequence-follower": SequenceRep(), "R3 top performer": r3}


def _job(args):
    industry, name, factor = args
    cfg = make_config(industry)
    if name is not None:
        cfg = perturb(cfg, name, factor)
    return [{"industry": industry, "setting": name or "(calibrated)", "factor": factor,
             "policy": pname, "return": evaluate(p, VALIDATION, cfg)["return"].mean()}
            for pname, p in policies(industry).items()]


def main():
    jobs = [(ind, None, 1.0) for ind in INDUSTRIES]
    jobs += [(ind, n, f) for ind in INDUSTRIES for n in ASSUMPTIONS if applies(ind, n) for f in FACTORS]
    with ProcessPoolExecutor() as pool:
        rows = [r for out in pool.map(_job, jobs) for r in out]
    df = pd.DataFrame(rows)
    out = ROOT / "results" / "v5" / "sensitivity_baselines.csv"
    df.to_csv(out, index=False)

    wide = df.pivot_table(index=["industry", "setting", "factor"], columns="policy", values="return")
    base = wide.xs("(calibrated)", level="setting").droplevel("factor")
    wide["R3 change vs calibrated"] = [
        r3 / base.loc[ind, "R3 top performer"] - 1 for (ind, _, _), r3 in wide["R3 top performer"].items()]
    wide["R3 > R2 > R1"] = (wide["R3 top performer"] > wide["R2 sequence-follower"]) & \
                           (wide["R2 sequence-follower"] > wide["R1 typical rep"])
    pd.set_option("display.width", 200)
    print(wide.round(3).to_string())
    print("\nOrdering R3 > R2 > R1 holds in", int(wide["R3 > R2 > R1"].sum()), "of", len(wide), "cases;",
          "R3 > R1 in", int((wide["R3 top performer"] > wide["R1 typical rep"]).sum()))
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
