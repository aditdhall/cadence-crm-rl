"""Simulated customer for one sales opportunity.

The customer has a hidden profile (interest, patience, preferred channel,
budget freeze) and a visible state (engagement, replies, requests). Each call
to `Customer.step` is one day: the salesperson takes one action, the customer
reacts, and the day ends.
"""
from dataclasses import dataclass
from enum import IntEnum

import numpy as np

from crm_rl.config import SimConfig

CALL, EMAIL, QUOTE, WAIT = 0, 1, 2, 3
ACTION_NAMES = ("call", "email", "quote", "wait")
N_ACTIONS = 4


class Reply(IntEnum):
    NONE = 0        # no contact yet
    POSITIVE = 1
    NEGATIVE = 2
    NO_ANSWER = 3
    PUSHBACK = 4    # "busy, you're contacting me too often" (not the same as "not interested")


class Outcome(IntEnum):
    OPEN = 0
    WON = 1
    LOST = 2


@dataclass(frozen=True)
class CustomerProfile:
    is_existing: bool
    phone_permission: bool
    prefers_call: bool
    interest: float           # hidden, 0..1
    patience: float           # hidden, annoyance tolerated
    start_engagement: float
    trucks: int
    deal_value: float         # normalized 0..1
    freeze_day: int | None    # hidden; day the budget freezes, or None
    ready_day: int = 0        # hidden; day the buying window opens (0 = ready now)


def sample_profile(rng: np.random.Generator, cfg: SimConfig) -> CustomerProfile:
    is_existing = bool(rng.random() < cfg.p_existing)
    p_phone = cfg.p_phone_permission_existing if is_existing else cfg.p_phone_permission_new
    a, b = cfg.interest_beta_existing if is_existing else cfg.interest_beta_new
    eng_lo, eng_hi = cfg.start_engagement_existing if is_existing else cfg.start_engagement_new
    t_lo, t_hi = cfg.deal_trucks_range
    trucks = int(rng.integers(t_lo, t_hi + 1))
    freeze = bool(rng.random() < cfg.p_budget_freeze)
    not_ready = bool(rng.random() < cfg.p_not_ready)
    return CustomerProfile(
        is_existing=is_existing,
        phone_permission=bool(rng.random() < p_phone),
        prefers_call=bool(rng.random() < cfg.p_prefers_call),
        interest=float(rng.beta(a, b)),
        patience=float(rng.uniform(*cfg.patience_range)),
        start_engagement=float(rng.uniform(eng_lo, eng_hi)),
        trucks=trucks,
        deal_value=trucks / t_hi,
        freeze_day=int(rng.integers(1, cfg.max_days + 1)) if freeze else None,
        ready_day=int(rng.integers(cfg.ready_day_range[0], cfg.ready_day_range[1] + 1)) if not_ready else 0,
    )


@dataclass
class StepInfo:
    action: int
    reply: Reply                    # this day's reply (NONE if no contact)
    early_contact: bool             # contacted before a requested follow-up date
    outcome: Outcome
    lost_reason: str | None
    value_won: float


class Customer:
    def __init__(self, profile: CustomerProfile, cfg: SimConfig, rng: np.random.Generator):
        self.profile = profile
        self.cfg = cfg
        self.rng = rng
        self.day = 0
        self.engagement = profile.start_engagement
        self.annoyance = 0.0
        self.days_since_contact = 0
        self.days_unattended = 0      # days without contact while no follow-up date is pending
        self.last_reply = Reply.NONE
        self.last_channel: int | None = None
        self.quote_requested = False
        self.quote_request_age = 0
        self.followup_days_left = 0   # > 0 means a follow-up date is pending
        self.contact_days: list[int] = []
        self.pushbacks = 0
        self.inbound_days: list[int] = []   # days the customer got in touch by themselves
        self.tries = {CALL: 0, EMAIL: 0}
        self.answers = {CALL: 0, EMAIL: 0}
        self.outcome = Outcome.OPEN
        self.lost_reason: str | None = None

    # ------------------------------------------------------------------
    @property
    def done(self) -> bool:
        return self.outcome != Outcome.OPEN

    @property
    def ready(self) -> bool:
        return self.day >= self.profile.ready_day

    @property
    def contacts_last_7_days(self) -> int:
        return sum(1 for d in self.contact_days if self.day - d < 7)

    def answer_rate(self, channel: int) -> float:
        """Share of contacts on this channel that got any reply, starting from 1/2."""
        return (self.answers[channel] + 1) / (self.tries[channel] + 2)

    def valid_actions(self) -> np.ndarray:
        """Action mask: no call without phone permission, no unrequested quote."""
        return np.array([
            self.profile.phone_permission,
            True,
            self.quote_requested,
            True,
        ], dtype=bool)

    # ------------------------------------------------------------------
    def step(self, action: int) -> StepInfo:
        if self.done:
            raise RuntimeError("opportunity already closed")
        if not self.valid_actions()[action]:
            raise ValueError(f"invalid action: {ACTION_NAMES[action]}")

        reply = Reply.NONE
        early = False
        value_won = 0.0

        if action in (CALL, EMAIL):
            early = self.followup_days_left > 0
            reply = self._contact(action, early)
        elif action == QUOTE:
            value_won = self._quote()

        if not self.done:
            self._end_of_day()
        return StepInfo(action, reply, early, self.outcome, self.lost_reason, value_won)

    # ------------------------------------------------------------------
    def _contact(self, channel: int, early: bool) -> Reply:
        cfg, p = self.cfg, self.profile
        self.contact_days.append(self.day)
        self.days_since_contact = 0
        self.days_unattended = 0
        self.last_channel = channel
        self.tries[channel] += 1

        # Reply quality depends on how pressured the customer feels by this contact.
        early_extra = cfg.early_contact_annoyance if early else 0.0
        pressure = self.annoyance + cfg.annoyance_per_contact + early_extra
        penalty = cfg.annoyance_reply_penalty * max(0.0, pressure - p.patience)
        if early:
            penalty += cfg.early_contact_reply_penalty

        preferred = (channel == CALL) == p.prefers_call
        p_answer = cfg.p_answer_preferred if preferred else cfg.p_answer_other
        p_answer *= cfg.answer_scale_call if channel == CALL else cfg.answer_scale_email
        p_answer = float(np.clip(p_answer - penalty, 0.05, 1.0))
        p_positive = (cfg.positive_interest_weight * p.interest
                      + cfg.positive_engagement_weight * self.engagement - penalty)
        if not self.ready:
            p_positive *= cfg.not_ready_positive_scale
        p_positive = float(np.clip(p_positive, 0.02, 0.98))

        p_pushback = cfg.p_pushback_annoyed if pressure > p.patience else cfg.p_pushback_calm
        if self.rng.random() >= p_answer:
            reply = Reply.NO_ANSWER
        elif self.rng.random() < p_pushback:
            reply = Reply.PUSHBACK
            self.pushbacks += 1
        elif self.rng.random() < p_positive:
            reply = Reply.POSITIVE
        else:
            reply = Reply.NEGATIVE
        self.last_reply = reply

        if reply == Reply.NO_ANSWER:
            self.annoyance += cfg.annoyance_per_unanswered + early_extra
            return reply
        self.answers[channel] += 1
        self.annoyance += cfg.annoyance_per_contact + early_extra
        excess = max(0.0, self.annoyance - p.patience)

        if reply == Reply.POSITIVE:
            self.engagement += cfg.engagement_gain_positive * (1.0 - self.engagement)
            if (not self.quote_requested and self.ready
                    and self.engagement >= cfg.quote_engagement_threshold
                    and self.rng.random() < cfg.p_quote_request):
                self.quote_requested = True
                self.quote_request_age = 0
                self.followup_days_left = 0
        elif reply == Reply.NEGATIVE:
            self.engagement = max(0.0, self.engagement - cfg.engagement_loss_negative)
        if excess > 0:
            self.engagement = max(0.0, self.engagement - cfg.annoyed_engagement_loss * excess)

        # An annoyed customer either pushes back with a follow-up date or may walk away.
        asked_for_date = False
        if not self.ready and self.rng.random() < cfg.p_states_timeframe:
            self.followup_days_left = p.ready_day - self.day
            asked_for_date = True
        elif not self.quote_requested:
            p_date = cfg.p_followup_request_annoyed if excess > 0 else cfg.p_followup_request
            if self.rng.random() < p_date:
                lo, hi = cfg.followup_days_range
                self.followup_days_left = int(self.rng.integers(lo, hi + 1))
                asked_for_date = True
        if excess > 0 and not asked_for_date and self.rng.random() < cfg.walk_away_per_excess * excess:
            self._lose("walked_away")
        return reply

    def _quote(self) -> float:
        cfg = self.cfg
        self.days_since_contact = 0
        self.days_unattended = 0
        self.contact_days.append(self.day)
        self.quote_requested = False
        p_win = min(cfg.win_max, cfg.win_scale * self.engagement ** cfg.win_exponent)
        if self.rng.random() < p_win:
            self.outcome = Outcome.WON
            return self.profile.deal_value
        self.engagement = max(0.0, self.engagement - cfg.engagement_loss_quote_declined)
        self.last_reply = Reply.NEGATIVE
        return 0.0

    def _end_of_day(self) -> None:
        cfg = self.cfg
        self.day += 1
        self.days_since_contact += 1
        self.annoyance *= cfg.annoyance_decay
        if self.followup_days_left > 0:
            self.followup_days_left -= 1   # the customer asked us to wait: not neglect
        else:
            self.days_unattended += 1

        if self.quote_requested:
            self.quote_request_age += 1
            if self.quote_request_age > cfg.quote_request_expiry_days:
                self.quote_requested = False
                self.engagement = max(0.0, self.engagement - cfg.engagement_loss_quote_expired)

        p = self.profile
        if p.ready_day and self.day == p.ready_day and self.rng.random() < cfg.p_returns_when_ready:
            self._customer_reaches_out()

        if self.days_unattended > cfg.neglect_days and (self.ready or cfg.neglect_loss_before_ready):
            self.engagement = max(0.0, self.engagement - cfg.engagement_decay_neglect)
            if self.rng.random() < cfg.p_lost_per_neglect_day:
                self._lose("went_cold")
                return

        if self.profile.freeze_day is not None and self.day >= self.profile.freeze_day:
            self._lose("budget_freeze")
        elif self.day >= cfg.max_days:
            self._lose("timeout")

    def _customer_reaches_out(self) -> None:
        """Inbound: the customer's buying window opened and they get in touch."""
        cfg = self.cfg
        self.inbound_days.append(self.day)
        self.last_reply = Reply.POSITIVE
        self.days_since_contact = 0
        self.days_unattended = 0
        self.followup_days_left = 0
        self.engagement += cfg.engagement_gain_positive * (1.0 - self.engagement)
        if (not self.quote_requested and self.engagement >= cfg.quote_engagement_threshold
                and self.rng.random() < cfg.p_quote_request):
            self.quote_requested = True
            self.quote_request_age = 0

    def _lose(self, reason: str) -> None:
        self.outcome = Outcome.LOST
        self.lost_reason = reason
