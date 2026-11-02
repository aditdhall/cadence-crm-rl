"""Industry profiles calibrated to public data (v5).

Each industry is the v3 simulator (`DEFAULT_CONFIG`) with:
- FIXED settings, each with a source or labeled as an assumption, and
- FITTED dials, set by `calibration/calibrate.py` so that the replay policy
  (calibration/replay.py) reproduces the targets in calibration/targets.yaml.

Every other parameter keeps its v3 value and counts as an assumption; the
behavior rules themselves (annoyance, pushback, engagement growth, ...) are
modeling choices that calibration only scales.

Deal value is not modeled in v5: every won deal is worth 1 (assumption; the
datasets have no comparable deal sizes), so return is roughly win rate minus
small action costs.
"""
from dataclasses import replace

from crm_rl.config import DEFAULT_CONFIG, SimConfig

# setting -> (value, source)
FIXED = {
    "I1_bank": {
        "max_days": (60, "assumption: campaign length is not in the data"),
        "p_existing": (0.1826, "targets I1_bank.previously_contacted: 'existing' = contacted in an earlier campaign"),
        "p_phone_permission_new": (1.0, "data: every client was reached by phone"),
        "p_phone_permission_existing": (1.0, "data: every client was reached by phone"),
        "deal_trucks_range": ((1, 1), "assumption: every deal worth 1"),
        "obs_day_scale": (240, "modeling choice: one day scale in all industries, for transfer"),
    },
    "I2_olist": {
        "max_days": (180, "targets I2_olist.days_to_win: 90th percentile 163 days"),
        "p_existing": (0.0, "data: every lead is a new seller"),
        "p_phone_permission_new": (0.8, "assumption: the sign-up form asks for a phone number"),
        "neglect_loss_before_ready": (False, "assumption: a lead who is not ready is not buying elsewhere yet"),
        "deal_trucks_range": ((1, 1), "assumption: every deal worth 1"),
        "obs_day_scale": (240, "modeling choice: one day scale in all industries, for transfer"),
    },
    "I3_saas": {
        "max_days": (240, "assumption: covers the 91-day average new-business cycle and its tail"),
        "p_prefers_call": (0.33, "targets I3_saas.prefer_rep_free (67% prefer rep-free -> e-mail); mapping is an assumption"),
        "deal_trucks_range": ((1, 1), "assumption: every deal worth 1"),
        "obs_day_scale": (240, "modeling choice: one day scale in all industries, for transfer"),
    },
}

# Dials searched by calibration. "start_new" / "start_existing" set the centre
# of the starting-engagement range (width as in v3); "ready_day_min" /
# "ready_day_max" the earliest / latest day a buying window opens. In I1,
# "quote_engagement_threshold" is how warm a client must be to take the offer
# on the call; "p_quote_request" how readily an engaged customer asks for
# the offer (I1, I2). In I3, "p_budget_freeze" is the share of deals that die for
# reasons outside sales (no decision, budget), on a random day.
FITTED = {
    "I1_bank": {"answer_scale_call": 1.16, "start_new": 0.5, "start_existing": 0.875,
                "quote_engagement_threshold": 0.2, "p_quote_request": 0.5},
    "I2_olist": {"start_new": 0.4, "p_not_ready": 0.25, "ready_day_min": 110, "ready_day_max": 170,
                 "p_returns_when_ready": 0.5, "p_quote_request": 0.5},
    "I3_saas": {"start_new": 0.275, "start_existing": 0.6, "ready_day_max": 150, "p_budget_freeze": 1.0},
}

# Fitted targets the calibration could not bring inside tolerance; each is
# explained in docs/FINDINGS.md and allowed at most 1.5x its tolerance.
KNOWN_MISSES = {
    "I2_olist": {"days_to_win.p50"},   # set by the assumed SDR cadence, not by any dial
}

TARGETS_USED = {
    # Baylor's 28% answer rate (real-estate agents cold-calling strangers) is only
    # compared for the bank, not fitted: a bank calling its own clients is not a
    # cold call, and fitting it made the bank's conversion rates unreachable.
    "I1_bank": ["conversion_not_previously_contacted", "conversion_previously_contacted"],
    "I2_olist": ["lead_to_win", "won_within_30_days", "won_within_90_days", "won_within_150_days",
                 "days_to_win"],
    "I3_saas": ["win_rate_new_business", "win_rate_expansion", "cycle_days_new_business",
                "cycle_days_expansion"],
}


def _apply_dials(cfg: SimConfig, dials: dict) -> SimConfig:
    changes = {}
    for k, v in dials.items():
        if k == "start_new":
            w = DEFAULT_CONFIG.start_engagement_new[1] - DEFAULT_CONFIG.start_engagement_new[0]
            changes["start_engagement_new"] = (max(0.0, v - w / 2), min(1.0, v + w / 2))
        elif k == "start_existing":
            w = DEFAULT_CONFIG.start_engagement_existing[1] - DEFAULT_CONFIG.start_engagement_existing[0]
            changes["start_engagement_existing"] = (max(0.0, v - w / 2), min(1.0, v + w / 2))
        elif k in ("ready_day_min", "ready_day_max"):
            lo = int(dials.get("ready_day_min", DEFAULT_CONFIG.ready_day_range[0]))
            hi = int(dials.get("ready_day_max", DEFAULT_CONFIG.ready_day_range[1]))
            changes["ready_day_range"] = (lo, max(lo, hi))
        else:
            changes[k] = v
    return replace(cfg, **changes)


def make_config(industry: str, **dial_overrides) -> SimConfig:
    """The industry's simulator settings; `dial_overrides` is used by calibration."""
    cfg = replace(DEFAULT_CONFIG, **{k: v for k, (v, _) in FIXED[industry].items()})
    return _apply_dials(cfg, {**FITTED[industry], **dial_overrides})


INDUSTRIES = tuple(FIXED)

# E3 holdout ("I4"): the v3 truck market, which no v5 agent or rule was trained
# or tuned on, shown on the common v5 day scale. Customers are identical to v3.
TRUCK_HOLDOUT = replace(DEFAULT_CONFIG, obs_day_scale=FIXED["I1_bank"]["obs_day_scale"][0])
