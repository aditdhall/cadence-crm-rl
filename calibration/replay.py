"""Replay policies: our best guess at how the reps behind each dataset worked.

Calibration ("simulated moments") runs these on simulated customers and
adjusts a few simulator parameters until the simulated statistics match the
real ones in calibration/targets.yaml. A replay policy is not a baseline and
is never compared with the agent.

| Industry | Replay | Basis |
|---|---|---|
| I1 bank | Calls only, number of calls drawn from the bank's real distribution (stop once the client buys); 2-5 days between calls | targets I1_bank.contacts_per_client (data); call gaps are an assumption |
| I2 Olist | R2 sequence-follower | assumption: Olist's SDR team worked leads with a cadence (the data has no contact log) |
| I3 SaaS | Weekly follow-up on the channel that answers best, until closed | assumption: account executives in the Ebsta data work open opportunities weekly |
"""
from pathlib import Path

import numpy as np
import yaml

from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT
from crm_rl.env import OBS_NAMES
from crm_rl.policies import Policy, RuleBasedSalesperson
from crm_rl.reps import SequenceRep

_IDX = {name: i for i, name in enumerate(OBS_NAMES)}
TARGETS = yaml.safe_load((Path(__file__).parent / "targets.yaml").read_text())
_BANK_CALLS = TARGETS["industries"]["I1_bank"]["targets"]["contacts_per_client"]["value"]
_RANGES = {"6-10": (6, 10), "11+": (11, 20)}   # 11+ spread over 11-20: assumption (data max is 63)


class BankCampaignReplay(Policy):
    """I1: how the bank's reps called. Planned number of calls drawn from the
    real distribution; a client who asks to buy gets the offer (quote)."""
    name = "replay: bank campaign"
    call_gap_days = (2, 5)

    def reset(self, rng):
        super().reset(rng)
        bins = list(_BANK_CALLS)
        probs = np.array([_BANK_CALLS[b] for b in bins])
        b = bins[int(rng.choice(len(bins), p=probs / probs.sum()))]
        lo, hi = _RANGES[b] if b in _RANGES else (int(b), int(b))
        self.calls_left = int(rng.integers(lo, hi + 1))
        self.day, self.next_call = 0, 0

    def act(self, obs, mask):
        action = WAIT
        if mask[QUOTE]:
            action = QUOTE
        elif obs[_IDX["followup_pending"]] == 1.0:
            action = WAIT
        elif self.calls_left > 0 and self.day >= self.next_call:
            action = CALL if mask[CALL] else EMAIL
            self.calls_left -= 1
            self.next_call = self.day + int(self.rng.integers(self.call_gap_days[0], self.call_gap_days[1] + 1))
        self.day += 1
        return action


def replay_policy(industry: str) -> Policy:
    if industry == "I1_bank":
        return BankCampaignReplay()
    if industry == "I2_olist":
        return SequenceRep()
    if industry == "I3_saas":
        return RuleBasedSalesperson(cadence_small=7, cadence_big=7, first_channel=EMAIL)
    raise ValueError(industry)
