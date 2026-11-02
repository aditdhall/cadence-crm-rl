"""Gymnasium environment: one episode is one opportunity, one step is one day.

The agent sees only what a salesperson could see in the CRM. The customer's
interest, patience, preferred channel and budget freeze stay hidden.
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from crm_rl.config import DEFAULT_CONFIG, SimConfig
from crm_rl.customer import (CALL, EMAIL, N_ACTIONS, QUOTE, WAIT, Customer,
                             Outcome, Reply, sample_profile)
from crm_rl.splits import TRAIN

OBS_NAMES = (
    "is_existing", "phone_permission", "deal_value", "engagement", "days_since_contact",
    "reply_none", "reply_positive", "reply_negative", "reply_no_answer", "reply_pushback",
    "last_channel_call", "last_channel_email", "contacts_last_7_days",
    "quote_requested", "followup_pending", "days_until_followup", "day",
    "call_answer_rate", "email_answer_rate", "pushbacks_so_far",
)
OBS_SIZE = len(OBS_NAMES)
# Days since last contact is capped at two weeks so each single day is a
# visible step (1/14) for the network; neglect already starts after 10 days.
DAYS_SCALE = 14


class SalesEnv(gym.Env):
    """Single CRM opportunity.

    Customers are drawn from a seed range (see `crm_rl.splits`), so training,
    validation and test customers never overlap. A specific customer can be
    replayed with `reset(options={"customer_seed": s})`.

    Invalid actions are masked during training and evaluation. If one is sent
    anyway, it is treated as wait and flagged in `info["invalid_action"]`.
    """

    metadata = {"render_modes": []}

    def __init__(self, cfg: SimConfig = DEFAULT_CONFIG, seed_range: range = TRAIN):
        self.cfg = cfg
        self.seed_range = seed_range
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(OBS_SIZE,), dtype=np.float32)
        self.customer: Customer | None = None
        self.customer_seed: int | None = None

    # ------------------------------------------------------------------
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if options and "customer_seed" in options:
            self.customer_seed = int(options["customer_seed"])
        else:
            idx = int(self.np_random.integers(len(self.seed_range)))
            self.customer_seed = self.seed_range[idx]
        rng = np.random.default_rng(self.customer_seed)
        self.customer = Customer(sample_profile(rng, self.cfg), self.cfg, rng)
        return self._obs(), {"customer_seed": self.customer_seed}

    def step(self, action):
        action = int(action)
        c, cfg = self.customer, self.cfg
        invalid = not c.valid_actions()[action]
        if invalid:
            action = WAIT

        info = c.step(action)
        cost = {CALL: cfg.cost_call, EMAIL: cfg.cost_email, QUOTE: cfg.cost_quote, WAIT: 0.0}[action]
        reward = info.value_won - cost - (cfg.early_contact_penalty if info.early_contact else 0.0)

        used_preferred = None
        if action in (CALL, EMAIL):
            used_preferred = (action == CALL) == c.profile.prefers_call
        # Day 60 is a real deadline (the deal is lost and the day is observed),
        # so it ends the episode like a win or loss rather than truncating it.
        terminated = info.outcome != Outcome.OPEN
        return self._obs(), float(reward), terminated, False, {
            "invalid_action": invalid,
            "action": action,
            "reply": info.reply,
            "early_contact": info.early_contact,
            "used_preferred_channel": used_preferred,
            "outcome": info.outcome,
            "lost_reason": info.lost_reason,
            "value_won": info.value_won,
            "day": c.day,
        }

    def action_masks(self) -> np.ndarray:
        """Used by sb3-contrib MaskablePPO and by our masked DQN."""
        return self.customer.valid_actions()

    # ------------------------------------------------------------------
    def _obs(self) -> np.ndarray:
        c, cfg = self.customer, self.cfg
        reply = np.zeros(len(Reply))
        reply[int(c.last_reply)] = 1.0
        scale = cfg.obs_day_scale or cfg.max_days
        return np.array([
            float(c.profile.is_existing),
            float(c.profile.phone_permission),
            c.profile.deal_value,
            c.engagement,
            min(c.days_since_contact, DAYS_SCALE) / DAYS_SCALE,
            *reply,
            float(c.last_channel == CALL),
            float(c.last_channel == EMAIL),
            min(c.contacts_last_7_days, 7) / 7,
            float(c.quote_requested),
            float(c.followup_days_left > 0),
            min(c.followup_days_left, scale) / scale,
            min(c.day, scale) / scale,
            c.answer_rate(CALL),
            c.answer_rate(EMAIL),
            min(c.pushbacks, 5) / 5,
        ], dtype=np.float32)


class MixedEnv(SalesEnv):
    """E3 generalist training: every opportunity comes from one of several
    industries, picked at random. The industry is NOT in the observation, so
    the agent has to tell industries apart from customer behavior. All configs
    must share one `obs_day_scale`."""

    def __init__(self, cfgs: tuple, seed_range: range = TRAIN):
        scales = {c.obs_day_scale or c.max_days for c in cfgs}
        if len(scales) != 1:
            raise ValueError("industries in a mix must share one obs_day_scale")
        super().__init__(cfg=cfgs[0], seed_range=seed_range)
        self.cfgs = tuple(cfgs)
        self.industry = 0
        self._mix_rng = np.random.default_rng(0)

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self._mix_rng = np.random.default_rng(seed + 12_345)
        self.industry = int(self._mix_rng.integers(len(self.cfgs)))
        self.cfg = self.cfgs[self.industry]
        obs, info = super().reset(seed=seed, options=options)
        return obs, info | {"industry": self.industry}

