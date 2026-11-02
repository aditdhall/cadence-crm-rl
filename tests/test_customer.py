"""Checks that each customer-behavior rule does what the brief says.

Most rules are random, so the tests compare averages over many simulated
customers rather than single outcomes.
"""
from dataclasses import replace

import numpy as np
import pytest

from crm_rl.config import SimConfig
from crm_rl.customer import (CALL, EMAIL, QUOTE, WAIT, Customer, CustomerProfile,
                             Outcome, Reply, sample_profile)

CFG = SimConfig()
N = 4000

BASE = CustomerProfile(
    is_existing=True, phone_permission=True, prefers_call=True,
    interest=0.6, patience=2.5, start_engagement=0.3,
    trucks=5, deal_value=0.5, freeze_day=None,
)


def make(seed=0, cfg=CFG, **profile_changes):
    return Customer(replace(BASE, **profile_changes), cfg, np.random.default_rng(seed))


def positive_rate(replies):
    return np.mean([r == Reply.POSITIVE for r in replies])


# --- profiles ------------------------------------------------------------

def test_profiles_in_range_and_existing_more_reachable():
    rng = np.random.default_rng(1)
    profiles = [sample_profile(rng, CFG) for _ in range(N)]
    for p in profiles:
        assert 0 <= p.interest <= 1
        assert CFG.patience_range[0] <= p.patience <= CFG.patience_range[1]
        assert 0 < p.deal_value <= 1
    phone_existing = np.mean([p.phone_permission for p in profiles if p.is_existing])
    phone_new = np.mean([p.phone_permission for p in profiles if not p.is_existing])
    assert phone_existing > phone_new
    freeze_rate = np.mean([p.freeze_day is not None for p in profiles])
    assert abs(freeze_rate - CFG.p_budget_freeze) < 0.02


def test_same_seed_same_story():
    def run(seed):
        c = make(seed)
        return [(c.step(EMAIL if day % 4 == 0 else WAIT).reply, c.engagement)
                for day in range(9) if not c.done]
    assert run(7) == run(7)


# --- action rules --------------------------------------------------------

def test_no_call_without_phone_permission():
    c = make(phone_permission=False)
    assert not c.valid_actions()[CALL]
    with pytest.raises(ValueError):
        c.step(CALL)


def test_no_quote_before_request():
    c = make()
    assert not c.valid_actions()[QUOTE]
    with pytest.raises(ValueError):
        c.step(QUOTE)


def test_wait_always_allowed():
    c = make(phone_permission=False)
    assert c.valid_actions()[WAIT] and c.valid_actions()[EMAIL]


# --- replies ---------------------------------------------------------------

def test_preferred_channel_gets_better_replies():
    by_call = [make(s, prefers_call=True).step(CALL).reply for s in range(N)]
    by_email = [make(s, prefers_call=True).step(EMAIL).reply for s in range(N)]
    assert positive_rate(by_call) > positive_rate(by_email) + 0.1


def test_too_much_contact_annoys():
    """Daily contact for two weeks vs every 4 days: worse replies, more walk-aways."""
    def work(seed, every):
        c = make(seed)
        replies = []
        for day in range(14):
            if c.done:
                break
            info = c.step(EMAIL if day % every == 0 else WAIT)
            if info.reply != Reply.NONE:
                replies.append(info.reply)
        return replies, c.lost_reason == "walked_away"

    daily = [work(s, 1) for s in range(1000)]
    paced = [work(s, 4) for s in range(1000)]
    daily_pos = positive_rate([r for reps, _ in daily for r in reps])
    paced_pos = positive_rate([r for reps, _ in paced for r in reps])
    assert daily_pos < paced_pos
    assert np.mean([w for _, w in daily]) > np.mean([w for _, w in paced]) + 0.05


def test_contact_before_requested_date_hurts():
    def reply(seed, early):
        c = make(seed)
        if early:
            c.followup_days_left = 5
        info = c.step(EMAIL)
        assert info.early_contact == early
        return info.reply
    on_time = [reply(s, False) for s in range(N)]
    too_early = [reply(s, True) for s in range(N)]
    assert positive_rate(too_early) < positive_rate(on_time) - 0.1


def test_followup_date_counts_down_and_clears():
    c = make()
    c.followup_days_left = 3
    for expected in (2, 1, 0):
        c.step(WAIT)
        assert c.followup_days_left == expected


# --- engagement, quotes, winning --------------------------------------------

def test_replies_move_engagement():
    ups, downs = [], []
    for s in range(500):
        c = make(s)
        before = c.engagement
        r = c.step(EMAIL).reply
        if r == Reply.POSITIVE:
            ups.append(c.engagement > before)
        elif r == Reply.NEGATIVE:
            downs.append(c.engagement < before)
    assert ups and all(ups)
    assert downs and all(downs)


def test_engaged_customer_asks_for_quote():
    asked = 0
    for s in range(500):
        c = make(s, interest=0.9, start_engagement=0.7)
        c.step(CALL)
        asked += c.quote_requested
    assert asked > 100
    cold = 0
    for s in range(500):
        c = make(s, start_engagement=0.1)
        c.step(CALL)
        cold += c.quote_requested
    assert cold == 0


def test_quote_to_engaged_customer_can_close():
    def win_rate(engagement):
        wins = 0
        for s in range(N):
            c = make(s, start_engagement=engagement)
            c.quote_requested = True
            info = c.step(QUOTE)
            wins += info.outcome == Outcome.WON
        return wins / N
    hot, warm = win_rate(0.9), win_rate(0.6)
    assert hot > warm > 0.2
    c = make(0, start_engagement=1.0)
    c.quote_requested = True
    info = c.step(QUOTE)
    assert info.outcome == Outcome.WON and info.value_won == BASE.deal_value


def test_unanswered_quote_request_expires():
    c = make()
    c.quote_requested = True
    before = c.engagement
    for _ in range(CFG.quote_request_expiry_days + 1):
        c.step(WAIT)
    assert not c.quote_requested and c.engagement < before


# --- ways to lose -------------------------------------------------------------

def test_budget_freeze_loses_no_matter_what():
    c = make(freeze_day=3, start_engagement=1.0)
    for _ in range(3):
        c.step(WAIT)
    assert c.outcome == Outcome.LOST and c.lost_reason == "budget_freeze"


def test_neglect_loses_customers():
    lost = 0
    for s in range(300):
        c = make(s)
        while not c.done:
            c.step(WAIT)
        lost += c.lost_reason == "went_cold"
    assert lost > 200


def test_episode_ends_at_60_days():
    cfg = replace(CFG, p_lost_per_neglect_day=0.0)
    c = make(0, cfg=cfg)
    days = 0
    while not c.done:
        c.step(WAIT)
        days += 1
    assert days == cfg.max_days and c.lost_reason == "timeout"


def test_unanswered_contact_annoys_less():
    cfg = replace(CFG, p_answer_preferred=0.0, p_answer_other=0.0)   # nobody picks up
    silent = make(0, cfg=cfg)
    silent.step(EMAIL)
    talked = make(0, cfg=replace(CFG, p_answer_preferred=1.0, p_answer_other=1.0))
    talked.step(EMAIL)
    assert silent.annoyance < talked.annoyance


def test_annoyed_customers_often_push_back_with_a_date():
    def share_asking(annoyance):
        asked = answered = 0
        for s in range(N):
            c = make(s, start_engagement=0.1)
            c.annoyance = annoyance
            if c.step(EMAIL).reply != Reply.NO_ANSWER:
                answered += 1
                asked += c.followup_days_left > 0
        return asked / answered
    assert share_asking(3.0) > 1.5 * share_asking(0.0)


def test_answer_rate_tracks_each_channel():
    c = make(0, cfg=replace(CFG, p_answer_preferred=1.0, p_answer_other=0.0,     # prefers call
                            annoyance_reply_penalty=0.0, early_contact_reply_penalty=0.0,
                            walk_away_per_excess=0.0))
    for _ in range(3):
        c.step(CALL)
        c.step(WAIT)
        c.step(EMAIL)
        c.step(WAIT)
    for ch in (CALL, EMAIL):
        assert c.tries[ch] == 3
        assert c.answer_rate(ch) == (c.answers[ch] + 1) / (c.tries[ch] + 2)
    assert c.answers[CALL] == 3                       # preferred channel always answered
    assert c.answer_rate(CALL) > c.answer_rate(EMAIL)


# --- buying window --------------------------------------------------------------

def test_not_ready_customers_are_lukewarm_and_never_ask_for_quotes():
    ready = [make(s, ready_day=0, start_engagement=0.7, interest=0.9).step(CALL).reply for s in range(N)]
    waiting = [make(s, ready_day=20, start_engagement=0.7, interest=0.9).step(CALL).reply for s in range(N)]
    assert positive_rate(waiting) < 0.5 * positive_rate(ready)
    for s in range(500):
        c = make(s, ready_day=20, start_engagement=0.9, interest=0.9)
        c.step(CALL)
        assert not c.quote_requested


def test_not_ready_customers_often_say_when():
    said, answered = 0, 0
    for s in range(N):
        c = make(s, ready_day=20)
        if c.step(CALL).reply != Reply.NO_ANSWER:
            answered += 1
            said += c.followup_days_left == 20 - 0 - 1   # date counts down at end of day
    assert 0.5 < said / answered < 0.7


def test_buying_window_opens_on_ready_day():
    c = make(0, ready_day=3)
    assert not c.ready
    for _ in range(3):
        c.step(WAIT)
    assert c.ready


def test_some_customers_are_not_ready():
    rng = np.random.default_rng(2)
    days = [sample_profile(rng, CFG).ready_day for _ in range(N)]
    share = np.mean([d > 0 for d in days])
    assert abs(share - CFG.p_not_ready) < 0.03
    assert all(d == 0 or CFG.ready_day_range[0] <= d <= CFG.ready_day_range[1] for d in days)


def test_pushing_past_patience_damages_engagement():
    """Same customer, same luck, same reply: the annoyed version ends up less engaged."""
    cfg = replace(CFG, annoyance_reply_penalty=0.0, walk_away_per_excess=0.0,  # isolate this rule
                  p_pushback_annoyed=0.0, p_pushback_calm=0.0)
    worse = []
    for s in range(300):
        calm, pushed = make(s, cfg=cfg), make(s, cfg=cfg)
        pushed.annoyance = 5.0
        r_calm, r_pushed = calm.step(CALL).reply, pushed.step(CALL).reply
        assert r_calm == r_pushed
        if r_calm != Reply.NO_ANSWER:
            worse.append(pushed.engagement < calm.engagement or calm.engagement == 0.0)
    assert len(worse) > 100 and all(worse)


def test_waiting_for_a_requested_date_is_not_neglect():
    c = make(0, cfg=replace(CFG, p_lost_per_neglect_day=1.0))   # any neglect day loses the deal
    c.followup_days_left = 25
    for _ in range(25 + CFG.neglect_days):
        c.step(WAIT)
    assert not c.done
    c.step(WAIT)
    assert c.lost_reason == "went_cold"


# --- visible pushback -------------------------------------------------------------

def test_annoyed_customers_push_back_calm_ones_rarely():
    def pushback_share(annoyance):
        pushed = answered = 0
        for s in range(N):
            c = make(s)
            c.annoyance = annoyance
            r = c.step(EMAIL).reply
            if r != Reply.NO_ANSWER:
                answered += 1
                pushed += r == Reply.PUSHBACK
        return pushed / answered
    assert pushback_share(0.0) < 0.06
    assert pushback_share(4.0) > 0.5


def test_pushback_is_not_disinterest():
    """Pushback alone does not cost the 'not interested' engagement loss."""
    cfg = replace(CFG, p_pushback_calm=1.0, p_followup_request=0.0)
    for s in range(200):
        c = make(s, cfg=cfg)
        before = c.engagement
        if c.step(EMAIL).reply == Reply.PUSHBACK:
            assert c.engagement == before and c.pushbacks == 1


# --- v5 industry knobs (off by default) ------------------------------------------------

def test_answer_scale_is_per_channel():
    def answered(channel, **cfg_changes):
        cfg = replace(CFG, **cfg_changes)
        return np.mean([make(s, cfg=cfg).step(channel).reply != Reply.NO_ANSWER for s in range(N)])
    assert answered(CALL, answer_scale_call=0.35) < 0.5 * answered(CALL)
    assert abs(answered(EMAIL, answer_scale_call=0.35) - answered(EMAIL)) < 0.03


def test_customer_reaches_out_when_ready():
    cfg = replace(CFG, p_returns_when_ready=1.0, p_lost_per_neglect_day=0.0)
    c = make(0, cfg=cfg, ready_day=20)
    for _ in range(20):
        c.step(WAIT)
    assert c.inbound_days == [20] and c.last_reply == Reply.POSITIVE and c.days_unattended == 0
    off = make(0, ready_day=20, cfg=replace(CFG, p_lost_per_neglect_day=0.0))
    for _ in range(20):
        off.step(WAIT)
    assert off.inbound_days == []


def test_not_ready_customers_can_be_protected_from_neglect_loss():
    cfg = replace(CFG, neglect_loss_before_ready=False, p_lost_per_neglect_day=1.0)
    c = make(0, cfg=cfg, ready_day=40)
    for _ in range(39):
        c.step(WAIT)
    assert not c.done           # 39 days of silence, but not ready yet: still open
    c.step(WAIT)                # day 40: ready, long neglected -> lost
    assert c.lost_reason == "went_cold"
