"""All simulator settings in one place.

Every customer-behavior rule and every reward term reads its numbers from
SimConfig, so the simulator can be re-tuned here without touching any code.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    # --- Episode ---------------------------------------------------------
    # v4: 120 days. At 60 days the calendar cutoff ended ~58% of opportunities
    # whatever the salesperson did; real losses come from the customer's own
    # decision date (below), so the cutoff is now only a safety stop.
    max_days: int = 120

    # --- Customer mix (hidden profile, drawn once per opportunity) -------
    p_existing: float = 0.5                      # share of existing customers
    p_phone_permission_new: float = 0.4
    p_phone_permission_existing: float = 0.8
    p_prefers_call: float = 0.5                  # otherwise prefers email
    interest_beta_new: tuple = (2.0, 3.0)        # Beta(a, b); mean 0.40
    interest_beta_existing: tuple = (4.0, 3.0)   # Beta(a, b); mean 0.57
    patience_range: tuple = (0.8, 6.0)           # annoyance tolerated before replies sour:
                                                 # from "about weekly" to "near-daily is fine"
    start_engagement_new: tuple = (0.0, 0.15)
    start_engagement_existing: tuple = (0.15, 0.35)
    deal_trucks_range: tuple = (1, 10)           # deal value = trucks / max trucks
    p_budget_freeze: float = 0.05                # deal lost on a random day, no matter what

    # --- Buying window (some customers are not ready yet) -----------------
    p_not_ready: float = 0.35                    # share of customers not buying for a while
    ready_day_range: tuple = (10, 35)            # day their buying window opens
    not_ready_positive_scale: float = 0.3        # before then, replies are mostly lukewarm
    p_states_timeframe: float = 0.6              # an answering not-ready customer says when
                                                 # ("talk to me after the 15th") -> follow-up date

    # --- Decision date (v4): the customer decides by then, with us or a competitor
    decision_window_range: tuple = (30, 100)     # days after the buying window opens
    p_reveal_decision: float = 0.25              # chance an answered contact mentions the date

    # --- Replies to a call or email --------------------------------------
    p_answer_preferred: float = 0.8              # chance of any reply on preferred channel
    p_answer_other: float = 0.4                  # ... on the other channel
    positive_interest_weight: float = 0.8        # P(positive | answered) grows with interest
    positive_engagement_weight: float = 0.2      # ... and with engagement

    # --- Annoyance (too much contact in a short time) --------------------
    annoyance_per_contact: float = 1.0           # a contact the customer actually took
    annoyance_per_unanswered: float = 0.5        # a missed call / unread email annoys less
    annoyance_decay: float = 0.75                # share of annoyance kept each day
    annoyance_reply_penalty: float = 0.25        # per unit of annoyance above patience
    walk_away_per_excess: float = 0.15           # walk-away chance per unit above patience
    annoyed_engagement_loss: float = 0.20        # pushing past patience damages the relationship
    p_pushback_annoyed: float = 0.6              # an annoyed customer who answers often says
                                                 # "busy, you're contacting me too often"
    p_pushback_calm: float = 0.03                # ... a calm one rarely does (noisy signal)

    # --- Requested follow-up dates ---------------------------------------
    p_followup_request: float = 0.2              # chance an answered contact ends with "call me in k days"
    p_followup_request_annoyed: float = 0.5      # an annoyed customer often pushes back with a date
                                                 # instead of walking away (persistence is mixed)
    followup_days_range: tuple = (3, 10)
    early_contact_reply_penalty: float = 0.3     # contacting before the date hurts the reply
    early_contact_annoyance: float = 1.0         # ... and annoys extra

    # --- Engagement ------------------------------------------------------
    engagement_gain_positive: float = 0.25       # positive reply closes 25% of the gap to 1
    engagement_loss_negative: float = 0.10
    neglect_days: int = 10                       # no contact for longer than this ...
    engagement_decay_neglect: float = 0.02       # ... engagement fades each day
    p_lost_per_neglect_day: float = 0.03         # ... and the customer may go elsewhere

    # --- Quotes ----------------------------------------------------------
    quote_engagement_threshold: float = 0.6      # engaged customers may ask for a quote
    p_quote_request: float = 0.5                 # per positive reply above the threshold
    quote_request_expiry_days: int = 7           # unanswered request expires ...
    engagement_loss_quote_expired: float = 0.15  # ... and the customer cools off
    win_scale: float = 1.0                       # P(win | quote) = scale * engagement ** exponent
    win_exponent: float = 2.0
    win_max: float = 0.95
    engagement_loss_quote_declined: float = 0.15

    # --- Price (v4): a quote can carry a discount -----------------------------
    # Price-driven buyers win more often with a discount; others barely react,
    # so a discount just gives margin away. Larger fleets and new customers are
    # more often price-driven (visible hints), but sensitivity itself is hidden.
    quote_discounts: tuple = (0.0, 0.05, 0.10)   # list price, 5% off, 10% off
    p_price_driven_base: float = 0.20
    p_price_driven_new: float = 0.20             # extra for new customers
    p_price_driven_per_value: float = 0.30       # extra x deal value (0.1 .. 1.0)
    price_driven_sensitivity: tuple = (0.6, 1.0)
    other_sensitivity: tuple = (0.0, 0.15)
    discount_win_boost: float = 1.0              # P(win) x (1 + boost * sensitivity * discount / 10%)
    p_price_objection: float = 0.6               # x sensitivity: a declining buyer says
                                                 # "too expensive" and wants a better offer
    engagement_loss_price_objection: float = 0.05

    # --- Reward ----------------------------------------------------------
    # Deal values are normalized so one truck = 0.1. Action costs are kept
    # small: a tie-breaker against pointless actions, not the main signal.
    # (A first version used 0.01 / 0.005 / 0.01; costs then ate ~60% of the
    # tuned salesperson's winnings and hid differences in win rate.)
    cost_call: float = 0.003
    cost_email: float = 0.002
    cost_quote: float = 0.002
    early_contact_penalty: float = 0.02


DEFAULT_CONFIG = SimConfig()
