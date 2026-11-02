"""Baseline policies. They see only the observation and the action mask,
exactly like the RL agents, never the customer's hidden profile.
"""
import numpy as np

from crm_rl.config import DEFAULT_CONFIG
from crm_rl.customer import CALL, EMAIL, QUOTE, QUOTES, WAIT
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
    max_days = DEFAULT_CONFIG.max_days   # to read "days until decision" back from the observation

    """A sensible, tunable salesperson, following common sales-rep practice.

    - Sends a quote as soon as one is requested. Price level (0 = list,
      1 = 5% off, 2 = 10% off): `quote_small` / `quote_big` by deal size, one
      level more for new customers if `new_bump`, at least `after_objection`
      (and above the last offer) after "too expensive", and the biggest
      discount when a stated decision date is `deadline_days` days away or less.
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
                 pause_after_pushback: int = 0, quote_small: int = 0, quote_big: int = 0,
                 new_bump: int = 0, after_objection: int = 0, deadline_days: int = 0):
        self.cadence_small = cadence_small
        self.cadence_big = cadence_small if cadence_big is None else cadence_big
        self.first_channel = first_channel
        self.big_deal = big_deal
        self.pause_after_pushback = pause_after_pushback
        self.quote_small, self.quote_big, self.new_bump = quote_small, quote_big, new_bump
        self.after_objection, self.deadline_days = after_objection, deadline_days
        first = "call" if first_channel == CALL else "email"
        self.name = (f"salesperson(small={self.cadence_small},big={self.cadence_big},"
                     f"{first} first,pause={pause_after_pushback},"
                     f"quote={quote_small}/{quote_big}/+{new_bump}/obj{after_objection}/dl{deadline_days})")

    @classmethod
    def from_settings(cls, t: dict) -> "RuleBasedSalesperson":
        """Build from a tuned_salesperson*.json (older files have no price rules)."""
        price = {k: t.get(k, 0) for k in ("quote_small", "quote_big", "new_bump",
                                         "after_objection", "deadline_days")}
        return cls(t["cadence_small"], t["cadence_big"], CALL if t["first_channel"] == "call" else EMAIL,
                   pause_after_pushback=t["pause_after_pushback"], **price)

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
            return QUOTES[self._price_level(obs)]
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

    def _price_level(self, obs) -> int:
        big = obs[_IDX["deal_value"]] >= self.big_deal
        level = (self.quote_big if big else self.quote_small)
        if obs[_IDX["is_existing"]] == 0.0:
            level += self.new_bump
        if obs[_IDX["reply_price_objection"]] == 1.0:
            last = round(obs[_IDX["last_quote_discount"]] * (len(QUOTES) - 1))
            level = max(level, self.after_objection, last + 1)
        days_left = obs[_IDX["days_until_decision"]] * self.max_days
        if obs[_IDX["decision_known"]] == 1.0 and days_left <= self.deadline_days:
            level = len(QUOTES) - 1
        return min(level, len(QUOTES) - 1)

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
