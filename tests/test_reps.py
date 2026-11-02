"""Checks the evidence-based rep profiles R1 (typical rep) and R2 (sequence-follower)."""
import numpy as np

from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT, Reply
from crm_rl.env import OBS_NAMES, SalesEnv
from crm_rl.evaluate import evaluate, run_episode
from crm_rl.reps import DEFAULT_EVIDENCE, SequenceRep, TypicalRep

IDX = {n: i for i, n in enumerate(OBS_NAMES)}
SEEDS = range(600_000, 601_000)   # training range; tests never touch test customers


def logs(policy, seeds=SEEDS):
    env = SalesEnv()
    return [run_episode(env, policy, s, record=True)["log"] for s in seeds]


def contacts(log):
    return [(day, s) for day, s in enumerate(log) if s["action"] in (CALL, EMAIL)]


def test_reps_never_take_invalid_actions():
    for policy in (TypicalRep(), SequenceRep()):
        assert evaluate(policy, SEEDS[:300])["invalid_actions"].sum() == 0


def test_same_customer_meets_the_same_rep():
    for policy in (TypicalRep(), SequenceRep()):
        a = [s["action"] for s in run_episode(SalesEnv(), policy, 600_123, record=True)["log"]]
        b = [s["action"] for s in run_episode(SalesEnv(), policy, 600_123, record=True)["log"]]
        assert a == b


def test_typical_rep_first_contact_delay():
    first = [contacts(log)[0][0] for log in logs(TypicalRep()) if contacts(log)]
    assert abs(np.mean([d == 0 for d in first]) - DEFAULT_EVIDENCE.r1_same_day_share) < 0.05
    assert max(first) <= DEFAULT_EVIDENCE.r1_later_delay_days[1]


def test_typical_rep_gives_up_after_one_to_three_unanswered_attempts():
    # Check each rep's own budget: comparing counts only among customers who never
    # replied positively would be biased (reps who try more get more replies).
    env, budgets = SalesEnv(), []
    for seed in SEEDS:
        rep = TypicalRep()
        log = run_episode(env, rep, seed, record=True)["log"]
        budgets.append(rep.max_attempts)
        if log[-1]["lost_reason"] == "budget_freeze":
            continue   # ended early for reasons outside the rep's control
        if not any(s["reply"] == Reply.POSITIVE for s in log):
            assert len(contacts(log)) == rep.max_attempts
    assert set(budgets) == {1, 2, 3}
    assert abs(np.mean([b == 1 for b in budgets]) - DEFAULT_EVIDENCE.r1_attempt_probs[0]) < 0.05


def test_typical_rep_keeps_going_after_a_positive_reply():
    extra = []
    for log in logs(TypicalRep()):
        c = contacts(log)
        positive = [i for i, (_, s) in enumerate(c) if s["reply"] == Reply.POSITIVE]
        if positive and log[-1]["outcome"] != 1:
            extra.append(len(c) - positive[0] - 1)
    assert np.mean([e >= 1 for e in extra]) > 0.8


def test_typical_rep_sticks_to_one_channel():
    for log in logs(TypicalRep(), SEEDS[:300]):
        assert len({s["action"] for _, s in contacts(log)}) <= 1


def test_sequence_rep_runs_six_to_ten_touches_then_stops():
    lo, hi = DEFAULT_EVIDENCE.r2_touches
    for log in logs(SequenceRep()):
        n = len(contacts(log))
        assert n <= hi
        if log[-1]["lost_reason"] == "timeout":   # lived long enough to finish the sequence
            assert n >= lo


def test_sequence_rep_alternates_channels_when_it_may_call():
    env = SalesEnv()
    for s in SEEDS[:300]:
        env.reset(options={"customer_seed": s})
        if not env.customer.profile.phone_permission:
            continue
        chans = [x["action"] for _, x in contacts(run_episode(env, SequenceRep(), s, record=True)["log"])]
        assert all(a != b for a, b in zip(chans, chans[1:]))


def test_both_quote_when_asked_and_wait_for_requested_dates():
    for policy in (TypicalRep(), SequenceRep()):
        policy.reset(np.random.default_rng(0))
        obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
        assert policy.act(obs, np.array([True, True, True, True])) == QUOTE
        obs[IDX["followup_pending"]] = 1.0
        assert policy.act(obs, np.array([True, True, False, True])) == WAIT


def test_reps_read_only_the_observation():
    # Same observations and same rng -> same actions, whatever the customer's hidden traits.
    obs = np.zeros(len(OBS_NAMES), dtype=np.float32)
    mask = np.array([True, True, False, True])
    for cls in (TypicalRep, SequenceRep):
        runs = []
        for _ in range(2):
            p = cls()
            p.reset(np.random.default_rng(5))
            runs.append([p.act(obs, mask) for _ in range(30)])
        assert runs[0] == runs[1]
