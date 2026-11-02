"""Checks the Gymnasium wrapper: API, masks, rewards, splits, replayability."""
import numpy as np
from gymnasium.utils.env_checker import check_env
from sb3_contrib import MaskablePPO

from crm_rl.config import SimConfig
from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT, Outcome
from crm_rl.env import OBS_SIZE, SalesEnv
from crm_rl.splits import TEST, TRAIN, VALIDATION

CFG = SimConfig()


def random_masked_episode(env, rng, customer_seed=None):
    options = {"customer_seed": customer_seed} if customer_seed is not None else None
    obs, _ = env.reset(seed=int(rng.integers(1 << 30)), options=options)
    steps, total, infos = 0, 0.0, []
    while True:
        valid = np.flatnonzero(env.action_masks())
        obs, r, term, trunc, info = env.step(rng.choice(valid))
        assert env.observation_space.contains(obs)
        steps, total = steps + 1, total + r
        infos.append(info)
        if term or trunc:
            return steps, total, infos


def test_passes_gymnasium_checker():
    check_env(SalesEnv(), skip_render_check=True)


def test_observation_shape_and_bounds():
    env = SalesEnv()
    obs, info = env.reset(seed=0)
    assert obs.shape == (OBS_SIZE,) and env.observation_space.contains(obs)
    assert info["customer_seed"] in TRAIN


def test_splits_do_not_overlap():
    for a, b in [(TRAIN, VALIDATION), (TRAIN, TEST), (VALIDATION, TEST)]:
        assert max(a) < min(b)


def test_env_draws_customers_from_its_split():
    env = SalesEnv(seed_range=VALIDATION)
    env.reset(seed=3)
    for _ in range(50):
        _, info = env.reset()
        assert info["customer_seed"] in VALIDATION


def test_mask_matches_rules():
    env = SalesEnv()
    for s in range(200):
        env.reset(options={"customer_seed": s})
        mask = env.action_masks()
        assert mask[CALL] == env.customer.profile.phone_permission
        assert mask[EMAIL] and mask[WAIT]
        assert not mask[QUOTE]   # nobody asks for a quote before any contact


def test_invalid_action_becomes_wait():
    env = SalesEnv()
    env.reset(options={"customer_seed": 0})
    _, r, _, _, info = env.step(QUOTE)
    assert info["invalid_action"] and info["action"] == WAIT and r == 0.0


def test_same_customer_seed_replays_exactly():
    env = SalesEnv()
    a = random_masked_episode(env, np.random.default_rng(1), customer_seed=42)
    b = random_masked_episode(env, np.random.default_rng(1), customer_seed=42)
    assert a[0] == b[0] and a[1] == b[1]


def test_reward_accounting():
    env = SalesEnv()
    env.reset(options={"customer_seed": 0})
    _, r, *_ = env.step(EMAIL)
    assert np.isclose(r, -CFG.cost_email)

    env.reset(options={"customer_seed": 0})
    env.customer.followup_days_left = 5
    _, r, _, _, info = env.step(EMAIL)
    assert info["early_contact"]
    assert np.isclose(r, -CFG.cost_email - CFG.early_contact_penalty)

    env.reset(options={"customer_seed": 0})
    env.customer.engagement = 1.0
    env.customer.quote_requested = True
    _, r, term, _, info = env.step(QUOTE)
    assert term and info["outcome"] == Outcome.WON
    assert np.isclose(r, env.customer.profile.deal_value - CFG.cost_quote)


def test_episodes_end_within_60_days_and_never_invalid():
    env = SalesEnv()
    rng = np.random.default_rng(0)
    for _ in range(300):
        steps, _, infos = random_masked_episode(env, rng)
        assert steps <= CFG.max_days
        assert not any(i["invalid_action"] for i in infos)
        last = infos[-1]
        assert last["outcome"] != Outcome.OPEN
        assert all(i["outcome"] == Outcome.OPEN for i in infos[:-1])


def test_day_60_deadline_terminates_as_loss():
    env = SalesEnv(cfg=SimConfig(p_lost_per_neglect_day=0.0, p_budget_freeze=0.0))
    env.reset(options={"customer_seed": 0})
    for day in range(CFG.max_days):
        _, r, term, trunc, info = env.step(WAIT)
    assert term and not trunc and r == 0.0
    assert info["lost_reason"] == "timeout"


def test_maskable_ppo_runs():
    model = MaskablePPO("MlpPolicy", SalesEnv(), n_steps=64, batch_size=32, seed=0)
    model.learn(128)


def test_industries_show_days_on_one_scale():
    from crm_rl.industries import INDUSTRIES, make_config
    from crm_rl.env import OBS_NAMES
    day = OBS_NAMES.index("day")
    seen = []
    for ind in INDUSTRIES:
        env = SalesEnv(cfg=make_config(ind))
        env.reset(options={"customer_seed": 1})
        for _ in range(10):
            obs, *_ = env.step(WAIT)
        seen.append(obs[day])
    assert max(seen) - min(seen) < 1e-6 and abs(seen[0] - 10 / 240) < 1e-6
    v3 = SalesEnv()   # the truck market keeps its old scale (v3 models still load)
    v3.reset(options={"customer_seed": 1})
    for _ in range(10):
        obs, *_ = v3.step(WAIT)
    assert abs(obs[day] - 10 / 60) < 1e-6
