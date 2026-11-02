"""Checks the demo logic: full plays, the AI's reasoning, the playable coach mode."""
import numpy as np
import pytest

from app.demo_core import (CoachGame, INDUSTRIES, REPS, action_probs, customers_for, day_rows,
                           hidden_traits, load_ai, outcome, outcome_text, play, probs_text, rep_policy,
                           load_test_results, unseen_market, win_rates_by_rep)
from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT


@pytest.fixture(scope="module")
def ai():
    return load_ai("Generalist", "I1_bank")


@pytest.mark.parametrize("industry", list(INDUSTRIES))
def test_every_side_plays_a_full_opportunity(industry, ai):
    customer = customers_for(industry)[0]
    a = play(industry, ai, customer, with_probs=True)
    for step in a["log"]:
        assert abs(step["probs"].sum() - 1) < 1e-5
    assert step["outcome"] != 0 and outcome_text(industry, a)
    for name in REPS:
        r = play(industry, rep_policy(name, industry), customer)
        assert r["days"] >= 1 and len(day_rows(industry, r["log"])) == r["days"]


def test_ai_gives_zero_probability_to_forbidden_actions(ai):
    from crm_rl.env import SalesEnv
    from app.demo_core import config_for
    env = SalesEnv(cfg=config_for("I2_olist"))
    obs, _ = env.reset(options={"customer_seed": customers_for("I2_olist")[3]})
    p = action_probs(ai, obs, env.action_masks())
    assert p[QUOTE] == 0 and abs(p.sum() - 1) < 1e-5
    assert all(prob > 0 for _, prob in probs_text(p))


def test_outcome_is_hidden_until_the_last_day(ai):
    r = play("I3_saas", ai, customers_for("I3_saas")[1])
    assert outcome("I3_saas", r, upto=0)[0] == "open" or r["days"] == 1
    assert outcome("I3_saas", r)[0] in ("won", "lost") and outcome_text("I3_saas", r)


def test_coach_game_plays_to_the_end_and_compares_with_the_ai(ai):
    g = CoachGame("I1_bank", customers_for("I1_bank")[2], ai)
    assert g.suggestion() and g.ai_result["days"] >= 1
    while not g.done:
        g.step(CALL if g.mask[CALL] else EMAIL)
        if not g.done:
            g.wait(3)
    r = g.result()
    assert r["days"] == len(g.log) and r["contacts"] >= 1
    assert hidden_traits(g.env.customer, "I1_bank")


def test_coach_ignores_forbidden_actions(ai):
    g = CoachGame("I2_olist", customers_for("I2_olist")[0], ai)
    g.step(QUOTE)   # nobody asked for a quote: treated as waiting
    assert g.log[-1]["action"] == WAIT


def test_saas_uses_its_own_words(ai):
    assert "no decision" in INDUSTRIES["I3_saas"].lost["budget_freeze"]


def test_results_tables_come_from_the_test_report():
    df = load_test_results()
    w = win_rates_by_rep(df)
    assert len(w) == 12 and (w["low"] <= w["Win rate"]).all() and (w["Win rate"] <= w["high"]).all()
    u = unseen_market(df)
    assert len(u) == 6 and "AI generalist (never saw trucks)" in set(u["Who"])
