"""Evidence-based rep profiles: how new and average reps actually follow up.

These are the main comparison for the agent (a guidance tool for new and
intermediate reps). The tuned `RuleBasedSalesperson` stays as R3, the
top-performer ceiling. Like every baseline, these reps see only the
observation and the action mask, never the customer's hidden traits.

Each profile is a *population*: every opportunity draws its own rep (delay,
number of attempts, channel, ...), so results average over many reps rather
than one caricature. The draws use the policy's rng, which `run_episode` seeds
from the customer seed, so the same customer always meets the same rep.

Where each setting comes from (keys refer to calibration/targets.yaml):

| Setting | Value | Source |
|---|---|---|
| R1 same-day first contact | 37% | reps.first_response_within_1h (HBR 2011, tier B) |
| R1 later first contact | uniform 1-5 days | assumption (the HBR breakdown could not be traced) |
| R1 attempts without a positive reply | 1 (50%), 2 (25%), 3 (25%) | 50%: reps.leads_called_only_once (Velocify 2015, tier C); the 2/3 split is an assumption |
| R1 days between attempts | uniform 1-3 | assumption |
| R1 default channel | call 50% / e-mail 50% if phone allowed | assumption (Velocify 2014 reports ~1.5 calls and ~1.5 e-mails per lead) |
| R2 touches in the sequence | uniform 6-10 | reps.optimal_call_attempts (6) and reps.cadence_attempts (10.6), tier C |
| R2 gaps between touches | 1, 2, 2, 3, 4, 5, 6, 7, 8 days | assumption (widening cadence) |
| R2 channels | alternate call / e-mail, starting with a call | assumption; e-mail only without phone permission |
| Both: quote when asked, wait for a requested follow-up date | yes | assumption (a CRM task reminds them) |
| Both: react to pushback or to which channel answers | no | the point of the profiles: they don't adapt |
"""
from dataclasses import dataclass

import numpy as np

from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT
from crm_rl.env import OBS_NAMES
from crm_rl.policies import Policy

_IDX = {name: i for i, name in enumerate(OBS_NAMES)}


@dataclass(frozen=True)
class RepEvidence:
    """Population settings for R1 and R2 (see the module docstring for sources)."""
    r1_same_day_share: float = 0.37
    r1_later_delay_days: tuple = (1, 5)
    r1_attempt_probs: tuple = (0.50, 0.25, 0.25)   # 1, 2 or 3 attempts without a positive reply
    r1_gap_days: tuple = (1, 3)
    r1_call_share: float = 0.5
    r2_touches: tuple = (6, 10)
    r2_gaps: tuple = (1, 2, 2, 3, 4, 5, 6, 7, 8)


DEFAULT_EVIDENCE = RepEvidence()


def _replied_positive(obs) -> bool:
    return obs[_IDX["reply_positive"]] == 1.0


class TypicalRep(Policy):
    """R1: a typical rep. First contact after a short delay, one channel, gives
    up after 1-3 attempts without a positive reply; a positive reply buys
    another round of attempts. Quotes when asked, waits for requested dates,
    ignores pushback and never switches channel."""
    name = "R1 typical rep"

    def __init__(self, evidence: RepEvidence = DEFAULT_EVIDENCE):
        self.ev = evidence

    def reset(self, rng):
        super().reset(rng)
        ev = self.ev
        self.day = 0
        same_day = rng.random() < ev.r1_same_day_share
        self.next_contact = 0 if same_day else int(rng.integers(ev.r1_later_delay_days[0],
                                                                ev.r1_later_delay_days[1] + 1))
        self.max_attempts = int(rng.choice([1, 2, 3], p=ev.r1_attempt_probs))
        self.attempts_left = self.max_attempts
        self.gap = int(rng.integers(ev.r1_gap_days[0], ev.r1_gap_days[1] + 1))
        self.prefers_call = rng.random() < ev.r1_call_share
        self.contacted_yesterday = False

    def act(self, obs, mask):
        if self.contacted_yesterday and _replied_positive(obs):
            self.attempts_left = self.max_attempts   # the customer is talking: keep going
        self.contacted_yesterday = False
        action = WAIT
        if mask[QUOTE]:
            action = QUOTE
        elif obs[_IDX["followup_pending"]] == 1.0:
            action = WAIT
        elif self.attempts_left > 0 and self.day >= self.next_contact:
            action = CALL if self.prefers_call and mask[CALL] else EMAIL
            self.attempts_left -= 1
            self.next_contact = self.day + self.gap
            self.contacted_yesterday = True
        self.day += 1
        return action


class SequenceRep(Policy):
    """R2: a rep following a fixed multi-touch sequence (6-10 touches,
    alternating call and e-mail, widening gaps), then stopping. Quotes when
    asked and waits for requested dates, but does not adapt to replies,
    pushback or which channel works."""
    name = "R2 sequence-follower"

    def __init__(self, evidence: RepEvidence = DEFAULT_EVIDENCE):
        self.ev = evidence

    def reset(self, rng):
        super().reset(rng)
        ev = self.ev
        self.day = 0
        self.touches_left = int(rng.integers(ev.r2_touches[0], ev.r2_touches[1] + 1))
        self.touch = 0
        self.next_contact = 0

    def act(self, obs, mask):
        action = WAIT
        if mask[QUOTE]:
            action = QUOTE
        elif obs[_IDX["followup_pending"]] == 1.0:
            action = WAIT   # the sequence pauses until the requested date
        elif self.touches_left > 0 and self.day >= self.next_contact:
            action = CALL if self.touch % 2 == 0 and mask[CALL] else EMAIL
            gaps = self.ev.r2_gaps
            self.next_contact = self.day + gaps[min(self.touch, len(gaps) - 1)]
            self.touch += 1
            self.touches_left -= 1
        self.day += 1
        return action
