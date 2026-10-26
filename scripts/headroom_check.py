"""How much better could anyone do than a fixed-cadence salesperson?

Compares the best fixed-cadence rule with "cheating" rules that see the
customer's hidden traits (contact appetite, buying window, preferred channel).
No real policy can see these, so the cheating score is a rough upper bound on
what learning could add. Validation customers only.

Usage:
    .venv/bin/python scripts/headroom_check.py
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT          # noqa: E402
from crm_rl.env import SalesEnv                               # noqa: E402
from crm_rl.evaluate import evaluate, run_episode, summarize   # noqa: E402
from crm_rl.policies import RuleBasedSalesperson               # noqa: E402
from crm_rl.splits import VALIDATION                           # noqa: E402


class CheatingSalesperson(RuleBasedSalesperson):
    """Rule-based salesperson that reads hidden traits from the simulator."""

    def __init__(self, env, k, use_window, use_channel):
        super().__init__(2, 2)
        self.env, self.k = env, k
        self.use_window, self.use_channel = use_window, use_channel
        self.name = f"cheating(k={k},window={use_window},channel={use_channel})"

    def _choose(self, obs, mask):
        c = self.env.customer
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
    rows = []
    for n in range(1, 8):
        for ch in (CALL, EMAIL):
            p = RuleBasedSalesperson(n, n, ch)
            rows.append({"policy": p.name, "kind": "fixed", **summarize(evaluate(p, VALIDATION))})
    for k in (0.75, 1.0, 1.25):
        for window, channel in [(False, False), (True, True)]:
            env = SalesEnv()
            p = CheatingSalesperson(env, k, window, channel)
            df = pd.DataFrame([run_episode(env, p, s) for s in VALIDATION])
            rows.append({"policy": p.name, "kind": "cheating", **summarize(df)})
    table = pd.DataFrame(rows)
    best = table.loc[table.groupby("kind")["return"].idxmax()]
    print(best[["kind", "policy", "return", "win_rate", "actions_per_deal"]].round(3).to_string(index=False))
    fixed, cheat = best.set_index("kind")["return"][["fixed", "cheating"]]
    print(f"headroom: {cheat - fixed:+.3f} ({(cheat - fixed) / fixed:+.0%})")


if __name__ == "__main__":
    main()
