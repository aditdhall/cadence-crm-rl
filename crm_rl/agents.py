"""RL agents: PPO with action masking (sb3-contrib) and DQN with action masking.

Both agents obey the same rules as the baselines. The action mask can be read
straight from the observation (phone permission and quote-requested flags), so
DQN applies it inside its Q-network. That blocks invalid actions both when
choosing an action and when computing learning targets for the next day.

Optional short-term memory ("history" > 1): the agent sees today's
observation followed by the previous days' observations. Today's comes first,
so the mask positions are the same with or without memory.
"""
from collections import deque

import gymnasium as gym
import numpy as np
import torch as th
from sb3_contrib import MaskablePPO
from stable_baselines3 import DQN
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.dqn.policies import DQNPolicy, QNetwork

from crm_rl.config import DEFAULT_CONFIG, SimConfig
from crm_rl.env import OBS_NAMES, OBS_SIZE, MixedEnv, SalesEnv
from crm_rl.policies import Policy
from crm_rl.splits import TRAIN

_PHONE = OBS_NAMES.index("phone_permission")
_QUOTE = OBS_NAMES.index("quote_requested")
_BLOCKED = -1e8


def mask_from_obs(obs: np.ndarray) -> np.ndarray:
    """Valid actions [call, email, quote, wait] for a batch of observations."""
    obs = np.atleast_2d(obs)
    ones = np.ones(len(obs), dtype=bool)
    return np.stack([obs[:, _PHONE] > 0.5, ones, obs[:, _QUOTE] > 0.5, ones], axis=1)


class History:
    """Keeps the last `k` daily observations, newest first (zeros before day one)."""

    def __init__(self, k: int):
        self.k = k
        self.frames: deque = deque(maxlen=k)

    def reset(self, obs: np.ndarray) -> np.ndarray:
        self.frames.clear()
        self.frames.extend([np.zeros_like(obs)] * (self.k - 1))
        return self.push(obs)

    def push(self, obs: np.ndarray) -> np.ndarray:
        self.frames.append(obs)
        return np.concatenate(list(reversed(self.frames))).astype(np.float32)


class HistoryWrapper(gym.Wrapper):
    """Training-time wrapper that gives the agent its last `k` days."""

    def __init__(self, env: SalesEnv, k: int):
        super().__init__(env)
        self.history = History(k)
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(OBS_SIZE * k,), dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return self.history.reset(obs), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return self.history.push(obs), r, term, trunc, info

    def action_masks(self):
        return self.env.unwrapped.action_masks()


class ShapingWrapper(gym.Wrapper):
    """Potential-based reward shaping, used during training only.

    Adds gamma * phi(next) - phi(now) to each reward, with
    phi = coef * deal_value * engagement**2 (a visible proxy for the expected
    value of quoting now) and phi = 0 once the opportunity is closed.
    Ng, Harada & Russell (1999): this kind of bonus never changes which policy
    is optimal; it only gives earlier feedback. Evaluation uses the true reward.
    """

    def __init__(self, env, coef: float, gamma: float):
        super().__init__(env)
        self.coef, self.gamma = coef, gamma

    def _phi(self) -> float:
        c = self.env.unwrapped.customer
        return 0.0 if c.done else self.coef * c.profile.deal_value * c.engagement ** 2

    def reset(self, **kwargs):
        out = self.env.reset(**kwargs)
        self.last_phi = self._phi()
        return out

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        phi = self._phi()
        r += self.gamma * phi - self.last_phi
        self.last_phi = phi
        return obs, r, term, trunc, info

    def action_masks(self):
        return self.env.unwrapped.action_masks()


class PrivilegedWrapper(gym.Wrapper):
    """E4 headroom check only: appends the customer's hidden traits to the
    observation, so a 'privileged' agent gives a real upper bound on what any
    policy could reach. Appended at the end, so the action-mask positions are
    unchanged. Never used for a reported agent."""
    N_EXTRA = 6

    def __init__(self, env):
        super().__init__(env)
        n = env.observation_space.shape[0] + self.N_EXTRA
        self.observation_space = gym.spaces.Box(0.0, 1.0, shape=(n,), dtype=np.float32)

    def _extra(self) -> np.ndarray:
        e = self.env.unwrapped
        c, cfg = e.customer, e.cfg
        p = c.profile
        lo, hi = cfg.patience_range
        days_to = lambda d: 1.0 if d is None else min(max(d - c.day, 0), cfg.max_days) / cfg.max_days
        return np.array([p.interest, (p.patience - lo) / (hi - lo), float(p.prefers_call),
                         float(c.ready), days_to(p.ready_day or None), days_to(p.freeze_day)],
                        dtype=np.float32)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        return np.concatenate([obs, self._extra()]), info

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        return np.concatenate([obs, self._extra()]), r, term, trunc, info

    def action_masks(self):
        return self.env.unwrapped.action_masks()


def _wrap(env, k: int, shaping: float, gamma: float, privileged: bool = False):
    if privileged:
        env = PrivilegedWrapper(env)
    if shaping:
        env = ShapingWrapper(env, shaping, gamma)
    if k > 1:
        env = HistoryWrapper(env, k)
    return env


class MaskedQNetwork(QNetwork):
    def forward(self, obs: th.Tensor) -> th.Tensor:
        q = super().forward(obs)
        valid = th.ones_like(q, dtype=th.bool)
        valid[:, 0] = obs[:, _PHONE] > 0.5
        valid[:, 2] = obs[:, _QUOTE] > 0.5
        return q.masked_fill(~valid, _BLOCKED)


class MaskedDQNPolicy(DQNPolicy):
    def make_q_net(self) -> MaskedQNetwork:
        net_args = self._update_features_extractor(self.net_args, features_extractor=None)
        return MaskedQNetwork(**net_args).to(self.device)


class MaskedDQN(DQN):
    """DQN whose random exploration also picks only valid actions."""

    def predict(self, observation, state=None, episode_start=None, deterministic=False):
        if not deterministic and np.random.rand() < self.exploration_rate:
            masks = mask_from_obs(observation)
            action = np.array([np.random.choice(np.flatnonzero(m)) for m in masks])
            if not self.policy.is_vectorized_observation(observation):
                action = action[0]
            return action, state
        return self.policy.predict(observation, state, episode_start, deterministic)


def make_model(algo: str, hparams: dict, seed: int, cfg: SimConfig | tuple = DEFAULT_CONFIG):
    """Build an untrained agent on training customers. A tuple of configs
    trains on a random mix of those industries (E3 generalist)."""
    hp = dict(hparams)
    n_envs = hp.pop("n_envs", 1)
    k = hp.pop("history", 1)
    shaping = hp.pop("shaping", 0.0)
    privileged = hp.pop("privileged", False)
    if isinstance(cfg, tuple):
        env_cls, env_kwargs = MixedEnv, {"cfgs": cfg, "seed_range": TRAIN}
    else:
        env_cls, env_kwargs = SalesEnv, {"cfg": cfg, "seed_range": TRAIN}
    env = make_vec_env(env_cls, n_envs=n_envs, seed=seed, env_kwargs=env_kwargs,
                       wrapper_class=_wrap,
                       wrapper_kwargs={"k": k, "shaping": shaping, "gamma": hp.get("gamma", 0.99),
                                       "privileged": privileged})
    if algo == "ppo":
        return MaskablePPO("MlpPolicy", env, seed=seed, verbose=0, **hp)
    if algo == "dqn":
        return MaskedDQN(MaskedDQNPolicy, env, seed=seed, verbose=0, **hp)
    raise ValueError(algo)


def load_model(algo: str, path):
    return {"ppo": MaskablePPO, "dqn": MaskedDQN}[algo].load(path, device="cpu")


class AgentPolicy(Policy):
    """Lets a trained agent be evaluated exactly like the baselines."""

    def __init__(self, model, name: str, history: int = 1):
        self.model = model
        self.name = name
        self.history = History(history) if history > 1 else None

    def reset(self, rng):
        super().reset(rng)
        self.started = False

    def act(self, obs, mask):
        if self.history is not None:
            obs = self.history.push(obs) if self.started else self.history.reset(obs)
            self.started = True
        if isinstance(self.model, MaskablePPO):
            action, _ = self.model.predict(obs, deterministic=True, action_masks=mask)
        else:
            action, _ = self.model.predict(obs, deterministic=True)
        return int(action)
