"""Run a policy on a fixed list of customers and collect per-opportunity metrics.

Every policy is run on the same customer seeds, so comparisons are paired:
the same customer, with the same hidden traits and the same luck, faces each
policy.
"""
import numpy as np
import pandas as pd

from crm_rl.config import DEFAULT_CONFIG, SimConfig
from crm_rl.customer import CALL, EMAIL, WAIT, Outcome, Reply
from crm_rl.env import SalesEnv


def run_episode(env: SalesEnv, policy, customer_seed: int, record: bool = False) -> dict:
    """Play one opportunity. With `record=True` also returns the day-by-day log."""
    obs, _ = env.reset(options={"customer_seed": customer_seed})
    policy.reset(np.random.default_rng(customer_seed + 7_919))
    total, n_actions, contacts, preferred, early, invalid, pushbacks = 0.0, 0, 0, 0, 0, 0, 0
    log = []
    while True:
        action = int(policy.act(obs, env.action_masks()))
        obs, r, term, trunc, info = env.step(action)
        total += r
        invalid += info["invalid_action"]
        if info["action"] != WAIT:
            n_actions += 1
        if info["action"] in (CALL, EMAIL):
            contacts += 1
            preferred += info["used_preferred_channel"]
            early += info["early_contact"]
            pushbacks += info["reply"] == Reply.PUSHBACK
        if record:
            c = env.customer
            log.append({**info, "reward": r, "engagement": c.engagement,
                        "followup_days_left": c.followup_days_left,
                        "quote_requested": c.quote_requested})
        if term or trunc:
            break
    won = info["outcome"] == Outcome.WON
    result = {
        "customer_seed": customer_seed,
        "won": won,
        "value": info["value_won"],
        "return": total,
        "actions": n_actions,
        "contacts": contacts,
        "days": info["day"] + (0 if not won else 1),
        "lost_reason": info["lost_reason"],
        "preferred_channel_contacts": preferred,
        "early_contacts": early,
        "pushbacks": pushbacks,
        "invalid_actions": invalid,
    }
    if record:
        result["log"] = log
    return result


def evaluate(policy, seeds, cfg: SimConfig = DEFAULT_CONFIG, wrap=None) -> pd.DataFrame:
    """`wrap` (optional) wraps the environment, e.g. the E4 privileged view."""
    env = SalesEnv(cfg=cfg) if wrap is None else wrap(SalesEnv(cfg=cfg))
    return pd.DataFrame([run_episode(env, policy, int(s)) for s in seeds])


def summarize(df: pd.DataFrame) -> dict:
    """Headline metrics for one policy on one set of customers."""
    contacts = df["contacts"].sum()
    return {
        "win_rate": df["won"].mean(),
        "value_per_deal": df["value"].mean(),
        "actions_per_deal": df["actions"].mean(),
        "days_to_close": df.loc[df["won"], "days"].mean() if df["won"].any() else np.nan,
        "return": df["return"].mean(),
        "preferred_channel_rate": df["preferred_channel_contacts"].sum() / contacts if contacts else np.nan,
        "early_contact_rate": df["early_contacts"].sum() / contacts if contacts else np.nan,
        "walked_away": (df["lost_reason"] == "walked_away").mean(),
        "went_cold": (df["lost_reason"] == "went_cold").mean(),
    }
