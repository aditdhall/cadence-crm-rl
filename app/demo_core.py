"""Logic behind the v5 demo, kept free of Streamlit so it can be tested.

- `play`: one opportunity from start to end for any policy, with the agent's
  action probabilities recorded each day (the "AI's reasoning").
- `CoachGame`: the playable mode. You choose each day's action, the simulated
  customer reacts, and the AI plays the same customer separately.
- Plain-language wording per industry, the hidden traits revealed at the end,
  and the test results behind the Results tab.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch as th

from crm_rl.agents import AgentPolicy, load_model
from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT, Outcome, Reply
from crm_rl.env import OBS_NAMES, SalesEnv
from crm_rl.industries import TRUCK_HOLDOUT, make_config
from crm_rl.policies import RuleBasedSalesperson
from crm_rl.reps import SequenceRep, TypicalRep
from crm_rl.splits import TEST_V5
from crm_rl.story import PLAIN_ACTION_TEXT, PLAIN_LOST_TEXT, story

ROOT = Path(__file__).resolve().parents[1]
V5 = ROOT / "results" / "v5"
GENERALIST_SETTING = "lr3e-4_ent0.01_rollout1024"
_IDX = {n: i for i, n in enumerate(OBS_NAMES)}
DEMO_CUSTOMERS = 400   # first test customers of each industry shown in the demo


@dataclass(frozen=True)
class Industry:
    key: str
    name: str
    blurb: str
    won: str            # what winning means, e.g. "client subscribed"
    lost: dict = field(default_factory=dict)   # industry wording for loss reasons


INDUSTRIES = {
    "I1_bank": Industry("I1_bank", "Retail bank",
                        "A bank phones its own clients to offer a term deposit. Calibrated to the UCI "
                        "Bank Marketing data (45,211 real calls).", "client signed up",
                        {"budget_freeze": "Client's plans changed (nobody could have won this)",
                         "timeout": "Campaign ended without a sale"}),
    "I2_olist": Industry("I2_olist", "Marketplace onboarding",
                         "Sellers ask to join an online marketplace; the team turns them into active "
                         "sellers. Calibrated to the Olist funnel data (8,000 real leads).",
                         "seller joined",
                         {"budget_freeze": "Seller dropped the plan (nobody could have won this)",
                          "timeout": "180 days passed without a deal"}),
    "I3_saas": Industry("I3_saas", "B2B software (SaaS)",
                        "New-business and expansion deals for a software company. Calibrated to "
                        "published sales benchmarks (no row-level data, the least certain industry).",
                        "contract signed",
                        {"budget_freeze": "Deal died of 'no decision' (nobody could have won this)",
                         "timeout": "240 days passed without a deal"}),
    "I4_trucks": Industry("I4_trucks", "Truck sales (never seen)",
                          "The original truck market. No v5 agent was trained on it: a test of an "
                          "industry the AI has never seen.", "trucks sold",
                          {"timeout": "60 days passed without a deal"}),
}
REPS = ("Typical rep", "Sequence-follower", "Top performer")
REP_HELP = {
    "Typical rep": "Contacts slowly, tries 1–3 times on one channel, then gives up (how most reps "
                   "follow up, per HBR 2011 and Velocify 2015).",
    "Sequence-follower": "Follows a fixed 6–10 touch call/e-mail sequence, then stops. Doesn't react "
                         "to the customer.",
    "Top performer": "The best fixed rule for this industry, tuned on 1,000 customers. The ceiling "
                     "a rule can reach.",
}
AI_KINDS = ("Generalist", "Specialist")
AI_HELP = {"Generalist": "One agent for every industry. It is never told which industry it is in.",
           "Specialist": "An agent trained only on this industry."}


def config_for(industry: str):
    return TRUCK_HOLDOUT if industry == "I4_trucks" else make_config(industry)


def customers_for(industry: str) -> range:
    return TEST_V5[industry][:DEMO_CUSTOMERS]


def won_text(industry: str):
    ind = INDUSTRIES[industry]
    if industry == "I4_trucks":
        return lambda v: f"Deal won ({v * 10:.0f} trucks)"
    return lambda v: f"Deal won: {ind.won}"


def rep_policy(name: str, industry: str):
    if name == "Typical rep":
        return TypicalRep()
    if name == "Sequence-follower":
        return SequenceRep()
    path = (ROOT / "results" / "tuned_salesperson.json" if industry == "I4_trucks"
            else V5 / industry / "tuned_salesperson.json")
    t = json.loads(path.read_text())
    return RuleBasedSalesperson(t["cadence_small"], t["cadence_big"],
                                CALL if t["first_channel"] == "call" else EMAIL,
                                pause_after_pushback=t["pause_after_pushback"])


def has_specialist(industry: str) -> bool:
    # v3's truck agent reads days on a different scale, so it is not offered here.
    return industry != "I4_trucks"


def load_ai(kind: str, industry: str, seed: int = 0) -> AgentPolicy:
    """PPO generalist (trained on the mix) or the PPO specialist for `industry`."""
    if kind == "Generalist":
        path = V5 / "mix" / "runs" / f"ppo_{GENERALIST_SETTING}_s{seed}" / "best_model.zip"
    else:
        chosen = json.loads((V5 / industry / "chosen_settings.json").read_text())["ppo"]
        path = V5 / industry / "runs" / f"ppo_{chosen}_s{seed}" / "best_model.zip"
    return AgentPolicy(load_model("ppo", path), f"AI ({kind.lower()})")


def action_probs(agent: AgentPolicy, obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """The agent's probability for each action today (invalid actions get 0)."""
    policy = agent.model.policy
    obs_t = policy.obs_to_tensor(obs)[0]
    with th.no_grad():
        dist = policy.get_distribution(obs_t, action_masks=mask[None])
    return dist.distribution.probs[0].cpu().numpy()


def _record(env, info, probs, reward) -> dict:
    c = env.customer
    return {**info, "reward": reward, "engagement": c.engagement,
            "followup_days_left": c.followup_days_left, "quote_requested": c.quote_requested,
            "inbound": bool(c.inbound_days) and c.inbound_days[-1] == c.day, "probs": probs}


def play(industry: str, policy, customer: int, with_probs: bool = False) -> dict:
    """One opportunity from start to finish. Returns the day-by-day log and the result."""
    env = SalesEnv(cfg=config_for(industry))
    obs, _ = env.reset(options={"customer_seed": customer})
    policy.reset(np.random.default_rng(customer + 7_919))
    log = []
    while True:
        mask = env.action_masks()
        probs = action_probs(policy, obs, mask) if with_probs else None
        obs, r, term, trunc, info = env.step(int(policy.act(obs, mask)))
        log.append(_record(env, info, probs, r))
        if term or trunc:
            break
    return {"log": log, "won": log[-1]["outcome"] == Outcome.WON, "days": len(log),
            "contacts": sum(s["action"] in (CALL, EMAIL) for s in log),
            "actions": sum(s["action"] != WAIT for s in log),
            "pushbacks": sum(s["reply"] == Reply.PUSHBACK for s in log),
            "return": sum(s["reward"] for s in log), "lost_reason": log[-1]["lost_reason"]}


def outcome(industry: str, result: dict, upto: int | None = None) -> tuple[str, str]:
    """(status, text) as of day `upto` (default: the end); status is open, won or lost."""
    if upto is not None and upto < result["days"]:
        return "open", "Still open"
    if not result["log"]:
        return "open", "Not started"
    if result["won"]:
        ind = INDUSTRIES[industry]
        what = (f"{result['log'][-1]['value_won'] * 10:.0f} trucks sold" if industry == "I4_trucks"
                else ind.won.capitalize())
        return "won", f"{what}, day {result['days']}"
    return "lost", {**PLAIN_LOST_TEXT, **INDUSTRIES[industry].lost}.get(result["lost_reason"], "Lost")


def outcome_text(industry: str, result: dict, upto: int | None = None) -> str:
    status, text = outcome(industry, result, upto)
    return text if status != "won" else f"Won: {text}"


def day_rows(industry: str, log: list[dict]) -> list[dict]:
    return story(log, won_text(industry), INDUSTRIES[industry].lost, plain=True)


def probs_text(probs: np.ndarray) -> list[tuple[str, float]]:
    """(label, probability) for the actions the agent could take, most likely first."""
    pairs = [(PLAIN_ACTION_TEXT[a], float(p)) for a, p in enumerate(probs) if p > 0]
    return sorted(pairs, key=lambda x: -x[1])


def hidden_traits(env_customer, industry: str) -> list[str]:
    p = env_customer.profile
    cfg = config_for(industry)
    lo, hi = cfg.patience_range
    appetite = (p.patience - lo) / (hi - lo)
    out = [f"Interest in buying: **{p.interest:.0%}**",
           f"Tolerance for contact: **{'low' if appetite < 0.33 else 'medium' if appetite < 0.67 else 'high'}** "
           f"(annoyed after ~{p.patience:.1f} contacts in quick succession)",
           f"Prefers **{'phone calls' if p.prefers_call else 'e-mail'}**",
           ("Ready to buy **from day 1**" if not p.ready_day else f"Not ready to buy until **day {p.ready_day}**")]
    if p.freeze_day:
        out.append(f"Deal dies on **day {p.freeze_day}** whatever anyone does"
                   + (" ('no decision')" if industry == "I3_saas" else ""))
    return out


def crm_view(obs: np.ndarray, day: int) -> dict:
    """What a rep sees in the CRM today, in plain words."""
    reply = next((n.replace("reply_", "") for n in OBS_NAMES if n.startswith("reply_") and obs[_IDX[n]] == 1.0),
                 "none")
    reply_text = {"none": "No contact yet", "positive": "Positive", "negative": "Not interested right now",
                  "no_answer": "No answer", "pushback": "“You’re contacting me too often”"}[reply]
    view = {"Day": day + 1, "Last reply": reply_text,
            "Contacts in the last 7 days": round(obs[_IDX["contacts_last_7_days"]] * 7),
            "Engagement": f"{obs[_IDX['engagement']]:.0%}"}
    if obs[_IDX["followup_pending"]] == 1.0:
        view["Customer asked to talk again"] = "yes, date not reached yet"
    if obs[_IDX["quote_requested"]] == 1.0:
        view["Customer asked for a quote"] = "yes"
    return view


class CoachGame:
    """You play the rep on one customer; the AI plays the same customer separately."""

    def __init__(self, industry: str, customer: int, ai: AgentPolicy):
        self.industry, self.customer, self.ai = industry, customer, ai
        self.env = SalesEnv(cfg=config_for(industry))
        self.obs, _ = self.env.reset(options={"customer_seed": customer})
        self.log: list[dict] = []
        self.done = False
        self.ai_result = play(industry, ai, customer)

    @property
    def mask(self) -> np.ndarray:
        return self.env.action_masks()

    def suggestion(self) -> list[tuple[str, float]]:
        """What the AI would do in your situation today."""
        return probs_text(action_probs(self.ai, self.obs, self.mask))

    def step(self, action: int) -> None:
        if self.done:
            return
        if not self.mask[action]:
            action = WAIT
        self.obs, r, term, trunc, info = self.env.step(action)
        self.log.append(_record(self.env, info, None, r))
        self.done = term or trunc

    def wait(self, days: int = 7) -> None:
        """Wait up to `days`, stopping early if the customer does something."""
        for _ in range(days):
            self.step(WAIT)
            last = self.log[-1]
            if self.done or last["inbound"] or last["quote_requested"] or last["reply"] != Reply.NONE:
                break

    def result(self) -> dict:
        log = self.log
        return {"log": log, "won": bool(log) and log[-1]["outcome"] == Outcome.WON, "days": len(log),
                "contacts": sum(s["action"] in (CALL, EMAIL) for s in log),
                "actions": sum(s["action"] != WAIT for s in log),
                "pushbacks": sum(s["reply"] == Reply.PUSHBACK for s in log),
                "return": sum(s["reward"] for s in log),
                "lost_reason": log[-1]["lost_reason"] if log else None}


# --- Results tab ---------------------------------------------------------------------

def load_test_results() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / "test_v5" / "summary.csv")


def win_rates_by_rep(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate (95% CI) of the typical rep, sequence-follower, top performer and the AI
    generalist in each training industry, on the test customers."""
    want = {("E1", "R1 typical rep"): "Typical rep", ("E1", "R2 sequence-follower"): "Sequence-follower",
            ("E1", "R3 tuned here"): "Top performer", ("E3", "PPO generalist"): "AI (generalist)"}
    rows = []
    for (section, policy), label in want.items():
        sub = df[(df["section"] == section) & (df["policy"] == policy) & (df["target"] != "I4_trucks")]
        for _, r in sub.iterrows():
            rows.append({"Industry": INDUSTRIES[r["target"]].name, "Who": label, "Win rate": r["win_rate"],
                         "low": r["win_rate_lo"], "high": r["win_rate_hi"]})
    return pd.DataFrame(rows)


def unseen_market(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate (95% CI) on the truck market, which no v5 agent was trained on."""
    labels = {"R1 typical rep": "Typical rep", "R2 sequence-follower": "Sequence-follower",
              "R3 on the mix": "One rule for all industries", "R3 tuned here": "Rule tuned on trucks",
              "PPO specialist": "AI trained on trucks", "PPO generalist": "AI generalist (never saw trucks)"}
    sub = df[(df["section"] == "E3") & (df["target"] == "I4_trucks") & df["policy"].isin(labels)]
    return pd.DataFrame({"Who": sub["policy"].map(labels), "Win rate": sub["win_rate"],
                         "low": sub["win_rate_lo"], "high": sub["win_rate_hi"]}).reset_index(drop=True)
