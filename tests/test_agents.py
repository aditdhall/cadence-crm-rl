"""Checks that both RL agents respect the action rules and can train."""
import numpy as np
import torch as th

from crm_rl.agents import AgentPolicy, make_model, mask_from_obs
from crm_rl.env import SalesEnv
from crm_rl.evaluate import evaluate

SEEDS = range(500_000, 500_100)
TINY_PPO = {"n_envs": 2, "n_steps": 64, "batch_size": 64}
TINY_DQN = {"learning_starts": 50, "buffer_size": 1000, "exploration_fraction": 0.5}


def test_mask_from_obs_matches_env():
    env = SalesEnv()
    rng = np.random.default_rng(0)
    for s in range(300):
        obs, _ = env.reset(options={"customer_seed": s})
        while True:
            assert (mask_from_obs(obs)[0] == env.action_masks()).all()
            obs, _, term, _, _ = env.step(rng.choice(np.flatnonzero(env.action_masks())))
            if term:
                break


def test_masked_dqn_blocks_invalid_actions_everywhere():
    model = make_model("dqn", TINY_DQN, seed=0)
    env = SalesEnv()
    obs, _ = env.reset(options={"customer_seed": 1})
    q = model.q_net(th.as_tensor(obs[None]))
    assert (q[0, ~env.action_masks()] < -1e7).all()
    model.exploration_rate = 1.0   # pure random exploration must stay valid too
    for _ in range(200):
        a, _ = model.predict(obs)
        assert env.action_masks()[int(a)]


def test_both_agents_train_and_evaluate_without_invalid_actions():
    for algo, hp in [("ppo", TINY_PPO), ("dqn", TINY_DQN)]:
        model = make_model(algo, hp, seed=0)
        model.learn(300)
        df = evaluate(AgentPolicy(model, algo), SEEDS)
        assert df["invalid_actions"].sum() == 0


def test_history_keeps_today_first_and_masks_unchanged():
    from crm_rl.agents import History
    from crm_rl.env import OBS_SIZE
    h = History(3)
    a, b = np.full(OBS_SIZE, 0.1, np.float32), np.full(OBS_SIZE, 0.2, np.float32)
    x = h.reset(a)
    assert x.shape == (3 * OBS_SIZE,) and (x[:OBS_SIZE] == a).all() and (x[OBS_SIZE:] == 0).all()
    x = h.push(b)
    assert (x[:OBS_SIZE] == b).all() and (x[OBS_SIZE:2 * OBS_SIZE] == a).all()
    assert (mask_from_obs(x) == mask_from_obs(b)).all()


def test_agents_with_memory_train_and_stay_valid():
    for algo, hp in [("ppo", TINY_PPO), ("dqn", TINY_DQN)]:
        model = make_model(algo, {**hp, "history": 4}, seed=0)
        model.learn(300)
        df = evaluate(AgentPolicy(model, algo, history=4), SEEDS)
        assert df["invalid_actions"].sum() == 0


def test_shaping_telescopes_exactly():
    from crm_rl.agents import ShapingWrapper
    rng_a = np.random.default_rng(1)
    shaped_env = ShapingWrapper(SalesEnv(), coef=1.0, gamma=1.0)
    raw_env = SalesEnv()
    for s in range(50):
        shaped_env.reset(options={"customer_seed": s})
        raw_env.reset(options={"customer_seed": s})
        phi0 = shaped_env.last_phi
        shaped = raw = 0.0
        while True:
            a = rng_a.choice(np.flatnonzero(raw_env.action_masks()))
            _, r1, term, _, _ = shaped_env.step(a)
            _, r2, _, _, _ = raw_env.step(a)
            shaped, raw = shaped + r1, raw + r2
            if term:
                break
        assert np.isclose(shaped, raw - phi0)


def test_privileged_view_appends_hidden_traits_and_keeps_masks():
    from crm_rl.agents import PrivilegedWrapper
    from crm_rl.env import OBS_SIZE
    from crm_rl.industries import make_config
    env = PrivilegedWrapper(SalesEnv(cfg=make_config("I3_saas")))
    obs, _ = env.reset(options={"customer_seed": 3})
    assert obs.shape == (OBS_SIZE + PrivilegedWrapper.N_EXTRA,) and env.observation_space.contains(obs)
    p = env.unwrapped.customer.profile
    assert obs[OBS_SIZE] == np.float32(p.interest) and obs[OBS_SIZE + 2] == float(p.prefers_call)
    assert (mask_from_obs(obs) == env.action_masks()).all()
    model = make_model("ppo", {**TINY_PPO, "privileged": True}, seed=0, cfg=make_config("I3_saas"))
    model.learn(300)
    df = evaluate(AgentPolicy(model, "ppo"), SEEDS, make_config("I3_saas"), wrap=PrivilegedWrapper)
    assert df["invalid_actions"].sum() == 0


def test_mixed_env_draws_every_industry_and_hides_it():
    from crm_rl.env import OBS_SIZE, MixedEnv
    from crm_rl.industries import INDUSTRIES, make_config
    cfgs = tuple(make_config(i) for i in INDUSTRIES)
    env = MixedEnv(cfgs)
    seen = set()
    obs, info = env.reset(seed=0)
    for _ in range(60):
        obs, info = env.reset()
        assert obs.shape == (OBS_SIZE,) and env.cfg is cfgs[info["industry"]]
        seen.add(info["industry"])
    assert seen == {0, 1, 2}
    model = make_model("ppo", TINY_PPO, seed=0, cfg=cfgs)
    model.learn(300)
    for cfg in cfgs:
        assert evaluate(AgentPolicy(model, "ppo"), SEEDS[:30], cfg)["invalid_actions"].sum() == 0


def test_mixed_env_refuses_industries_on_different_day_scales():
    import pytest
    from crm_rl.env import MixedEnv
    from crm_rl.industries import make_config
    with pytest.raises(ValueError):
        MixedEnv((make_config("I1_bank"), SalesEnv().cfg))
