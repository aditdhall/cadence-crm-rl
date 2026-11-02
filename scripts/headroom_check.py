"""How much better could anyone do than a fixed-cadence salesperson?

Compares the tuned salesperson (results/tuned_salesperson.json) with
"cheating" rules that see the customer's hidden traits: contact appetite,
buying window and preferred channel ("contact"), and price sensitivity, for
picking the discount with the best expected value ("price").
No real policy can see these, so the cheating score is a rough upper bound on
what learning could add. Validation customers only.

Usage:
    .venv/bin/python scripts/headroom_check.py
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crm_rl.customer import CALL, EMAIL, QUOTE, QUOTES, WAIT  # noqa: E402
from crm_rl.env import SalesEnv                               # noqa: E402
from crm_rl.evaluate import evaluate, run_episode, summarize   # noqa: E402
from crm_rl.policies import RuleBasedSalesperson               # noqa: E402
from crm_rl.splits import VALIDATION                           # noqa: E402


class CheatingSalesperson(RuleBasedSalesperson):
    """Rule-based salesperson that reads hidden traits from the simulator."""

    def __init__(self, env, tuned, k, use_window, use_channel, use_price):
        base = RuleBasedSalesperson.from_settings(tuned)
        self.__dict__.update(base.__dict__)
        self.env, self.k = env, k
        self.use_window, self.use_channel, self.use_price = use_window, use_channel, use_price
        self.name = f"cheating(k={k},contact={use_window},price={use_price})"

    def _price_level(self, obs):
        if not self.use_price:
            return super()._price_level(obs)
        c, cfg = self.env.customer, self.env.cfg
        s, e2 = c.profile.price_sensitivity, c.engagement ** cfg.win_exponent

        def expected(d):
            return (1 - d) * min(cfg.win_max, cfg.win_scale * e2 * (1 + cfg.discount_win_boost * s * d / 0.10))
        return max(range(len(QUOTES)), key=lambda i: expected(cfg.quote_discounts[i]))

    def _choose(self, obs, mask):
        c = self.env.customer
        if self.k is not None:
            # Pace to the customer's appetite: lower patience -> longer gaps.
            self.cadence_small = self.cadence_big = max(1, min(7, round(self.k * 3.5 / c.profile.patience)))
        if self.use_window and not c.ready and not mask[QUOTE]:
            return WAIT if c.profile.ready_day - c.day > 1 else self._channel(obs, mask)
        return super()._choose(obs, mask)

    def _channel(self, obs, mask):
        if not self.use_channel:
            return super()._channel(obs, mask)
        pref = CALL if self.env.customer.profile.prefers_call else EMAIL
        return pref if mask[pref] else EMAIL


def main():
    tuned = json.loads((Path(__file__).resolve().parents[1] / "results" / "tuned_salesperson.json").read_text())
    sales = RuleBasedSalesperson.from_settings(tuned)
    rows = [{"policy": "tuned salesperson", "kind": "tuned", **summarize(evaluate(sales, VALIDATION))}]
    for kind, contact, price in [("price only", False, True), ("contact only", True, False),
                                 ("contact + price", True, True)]:
        for k in ((0.5, 0.75, 1.0, 1.25) if contact else (None,)):
            env = SalesEnv()
            p = CheatingSalesperson(env, tuned, k, contact, contact, price)
            df = pd.DataFrame([run_episode(env, p, s) for s in VALIDATION])
            rows.append({"policy": p.name, "kind": kind, **summarize(df)})
    table = pd.DataFrame(rows)
    best = table.loc[table.groupby("kind", sort=False)["return"].idxmax()]
    ref = best.set_index("kind").loc["tuned", "return"]
    best["headroom"] = (best["return"] - ref) / ref
    print(best[["kind", "policy", "return", "win_rate", "value_per_deal", "actions_per_deal",
                "headroom"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
