"""Baseline policies. They see only the observation and the action mask,
exactly like the RL agents, never the customer's hidden profile.
"""
import numpy as np

from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT
from crm_rl.env import OBS_NAMES

_IDX = {name: i for i, name in enumerate(OBS_NAMES)}


class Policy:
    name = "policy"

    def reset(self, rng: np.random.Generator) -> None:
        """Called at the start of every opportunity."""
        self.rng = rng

    def act(self, obs: np.ndarray, mask: np.ndarray) -> int:
        raise NotImplementedError


class RandomPolicy(Policy):
    """Picks uniformly among the currently valid actions."""
    name = "random"

    def act(self, obs, mask):
        return int(self.rng.choice(np.flatnonzero(mask)))


class SpamPolicy(Policy):
    """Contacts every single day and ignores follow-up dates; quotes when asked.
    Used only to check that the simulator punishes over-contacting."""
    name = "spam_daily"

    def act(self, obs, mask):
        if mask[QUOTE]:
            return QUOTE
        return CALL if mask[CALL] else EMAIL


class RuleBasedSalesperson(Policy):
    """A sensible, tunable salesperson, following common sales-rep practice.

    - Sends a quote as soon as one is requested.
    - Waits until any requested follow-up date has passed.
    - Otherwise contacts every `cadence_small` days, or every `cadence_big`
      days when the deal is at least `big_deal` (bigger deals get more effort).
    - Channel: if the last contact went unanswered, tries the other channel
      (no answer on the phone -> follow up by email, then call again later).
      Otherwise uses the channel with the better answer rate so far, starting
      with `first_channel`.
    - After pushback ("busy, you're contacting me too often") it backs off
      for `pause_after_pushback` days.
    """

    def __init__(self, cadence_small: int = 3, cadence_big: int | None = None,
                 first_channel: int = EMAIL, big_deal: float = 0.5,
                 pause_after_pushback: int = 0):
        self.cadence_small = cadence_small
        self.cadence_big = cadence_small if cadence_big is None else cadence_big
        self.first_channel = first_channel
        self.big_deal = big_deal
        self.pause_after_pushback = pause_after_pushback
        first = "call" if first_channel == CALL else "email"
        self.name = (f"salesperson(small={self.cadence_small},big={self.cadence_big},"
                     f"{first} first,pause={pause_after_pushback})")

    def reset(self, rng):
        super().reset(rng)
        self.days_since_own_contact = None   # None: not contacted yet
        self.hold = 0                        # days left to back off after pushback

    def act(self, obs, mask):
        if self.days_since_own_contact == 0 and obs[_IDX["reply_pushback"]] == 1.0:
            self.hold = self.pause_after_pushback
        action = self._choose(obs, mask)
        if action != WAIT:
            self.days_since_own_contact = 0
        elif self.days_since_own_contact is not None:
            self.days_since_own_contact += 1
        return action

    def _choose(self, obs, mask):
        if mask[QUOTE]:
            return QUOTE
        if obs[_IDX["followup_pending"]] == 1.0:
            return WAIT
        if self.hold > 0:
            self.hold -= 1
            return WAIT
        big = obs[_IDX["deal_value"]] >= self.big_deal
        cadence = self.cadence_big if big else self.cadence_small
        if self.days_since_own_contact is not None and self.days_since_own_contact + 1 < cadence:
            return WAIT
        return self._channel(obs, mask)

    def _channel(self, obs, mask):
        if not mask[CALL]:
            return EMAIL
        other = {CALL: EMAIL, EMAIL: CALL}
        if obs[_IDX["reply_no_answer"]] == 1.0:
            last = CALL if obs[_IDX["last_channel_call"]] == 1.0 else EMAIL
            return other[last]
        call_rate, email_rate = obs[_IDX["call_answer_rate"]], obs[_IDX["email_answer_rate"]]
        if call_rate == email_rate:
            return self.first_channel
        return CALL if call_rate > email_rate else EMAIL
