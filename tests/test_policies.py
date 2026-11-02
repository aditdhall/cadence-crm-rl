"""Checks the baseline policies and the evaluation helpers."""
import numpy as np

from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT
from crm_rl.env import OBS_NAMES, SalesEnv
from crm_rl.evaluate import evaluate, run_episode, summarize
from crm_rl.policies import RandomPolicy, RuleBasedSalesperson, SpamPolicy
from crm_rl.stats import paired_bootstrap_ci

IDX = {n: i for i, n in enumerate(OBS_NAMES)}
SEEDS = range(500_000, 500_200)   # training range; tests never touch test customers


def actions_of(policy, seed):
    return [step["action"] for step in run_episode(SalesEnv(), policy, seed, record=True)["log"]]


def test_baselines_never_take_invalid_actions():
    for policy in [RandomPolicy(), SpamPolicy(), RuleBasedSalesperson(1), RuleBasedSalesperson(5, 2)]:
        assert evaluate(policy, SEEDS)["invalid_actions"].sum() == 0


def test_salesperson_keeps_its_cadence():
    for n in (2, 4, 7):
        for seed in SEEDS[:30]:
            log = run_episode(SalesEnv(), RuleBasedSalesperson(n), seed, record=True)["log"]
            contact_days = [i for i, s in enumerate(log) if s["action"] in (CALL, EMAIL)]
            assert all(b - a >= n for a, b in zip(contact_days, contact_days[1:]))


def test_salesperson_quotes_when_asked_and_waits_for_followups():
    p = RuleBasedSalesperson(cadence_small=1)
    p.reset(np.random.default_rng(0))
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    assert p.act(obs, np.array([True, True, True, True])) == QUOTE
    obs[IDX["followup_pending"]] = 1.0
    assert p.act(obs, np.array([True, True, False, True])) == WAIT


def test_salesperson_uses_channel_with_better_answer_rate():
    p = RuleBasedSalesperson(cadence_small=1, first_channel=CALL)
    p.reset(np.random.default_rng(0))
    mask = np.array([True, True, False, True])
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    obs[IDX["call_answer_rate"]] = obs[IDX["email_answer_rate"]] = 0.5
    assert p.act(obs, mask) == CALL           # no history: first channel
    obs[IDX["reply_positive"]] = 1.0
    obs[IDX["email_answer_rate"]] = 0.8
    assert p.act(obs, mask) == EMAIL          # email has worked better


def test_salesperson_switches_channel_after_no_answer():
    p = RuleBasedSalesperson(cadence_small=1, first_channel=CALL)
    p.reset(np.random.default_rng(0))
    mask = np.array([True, True, False, True])
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    obs[IDX["call_answer_rate"]] = 0.9
    obs[IDX["reply_no_answer"]] = 1.0
    obs[IDX["last_channel_call"]] = 1.0
    assert p.act(obs, mask) == EMAIL          # missed call -> follow up by email
    obs[IDX["last_channel_call"]], obs[IDX["last_channel_email"]] = 0.0, 1.0
    assert p.act(obs, mask) == CALL           # unread email -> call again


def test_salesperson_paces_big_and_small_deals_separately():
    for seed in SEEDS[:40]:
        p = RuleBasedSalesperson(cadence_small=6, cadence_big=2)
        log = run_episode(SalesEnv(), p, seed, record=True)["log"]
        days = [i for i, st in enumerate(log) if st["action"] in (CALL, EMAIL)]
        gaps = [b - a for a, b in zip(days, days[1:])]
        env = SalesEnv()
        env.reset(options={"customer_seed": seed})
        need = 2 if env.customer.profile.deal_value >= 0.5 else 6
        assert all(g >= need for g in gaps)


def test_salesperson_emails_when_calls_not_allowed():
    p = RuleBasedSalesperson(cadence_small=1, first_channel=CALL)
    p.reset(np.random.default_rng(0))
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    assert p.act(obs, np.array([False, True, False, True])) == EMAIL


def test_evaluation_is_reproducible_and_paired():
    a = evaluate(RandomPolicy(), SEEDS)
    b = evaluate(RandomPolicy(), SEEDS)
    assert a.equals(b)
    s = summarize(a)
    assert 0 <= s["win_rate"] <= 1 and 0 <= s["preferred_channel_rate"] <= 1


def test_paired_ci_brackets_known_difference():
    rng = np.random.default_rng(0)
    base = rng.normal(size=2000)
    mean, lo, hi = paired_bootstrap_ci(base + 0.5, base)
    assert np.isclose(mean, 0.5) and lo <= 0.5 <= hi
    mean, lo, hi = paired_bootstrap_ci(base + rng.normal(0, 1, 2000), base)
    assert lo < 0 < hi


def test_salesperson_backs_off_after_pushback():
    p = RuleBasedSalesperson(cadence_small=1, pause_after_pushback=3)
    p.reset(np.random.default_rng(0))
    mask = np.array([True, True, False, True])
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    assert p.act(obs, mask) != WAIT            # day 1: contact
    obs[IDX["reply_pushback"]] = 1.0
    assert [p.act(obs, mask) for _ in range(3)] == [WAIT, WAIT, WAIT]
    obs[IDX["reply_pushback"]] = 0.0
    assert p.act(obs, mask) != WAIT            # back to daily contact


def test_salesperson_price_levels():
    from crm_rl.customer import QUOTE_5, QUOTE_10, QUOTES
    from crm_rl.env import OBS_NAMES, OBS_SIZE
    idx = {n: i for i, n in enumerate(OBS_NAMES)}
    mask = np.array([True, True, True, True, True, True])

    def quote(policy, **features):
        obs = np.zeros(OBS_SIZE, np.float32)
        obs[idx["is_existing"]] = 1.0
        for k, v in features.items():
            obs[idx[k]] = v
        policy.reset(np.random.default_rng(0))
        return policy.act(obs, mask)
    p = RuleBasedSalesperson(quote_small=0, quote_big=1, new_bump=1, after_objection=0, deadline_days=10)
    assert quote(p, deal_value=0.2) == QUOTE
    assert quote(p, deal_value=0.8) == QUOTE_5
    assert quote(p, deal_value=0.8, is_existing=0.0) == QUOTE_10
    assert quote(p, deal_value=0.2, reply_price_objection=1.0, last_quote_discount=0.5) == QUOTE_10
    days = lambda d: d / RuleBasedSalesperson.max_days
    assert quote(p, deal_value=0.2, decision_known=1.0, days_until_decision=days(8)) == QUOTE_10
    assert quote(p, deal_value=0.2, decision_known=1.0, days_until_decision=days(30)) == QUOTE
    assert len(QUOTES) == 3
