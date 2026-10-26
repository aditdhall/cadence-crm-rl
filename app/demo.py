"""Side-by-side demo: the RL agent and the salesperson work the same opportunity.

Run:
    .venv/bin/streamlit run app/demo.py
"""
import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.agents import AgentPolicy, load_model           # noqa: E402
from crm_rl.customer import CALL, EMAIL                    # noqa: E402
from crm_rl.env import SalesEnv                            # noqa: E402
from crm_rl.evaluate import run_episode                    # noqa: E402
from crm_rl.hparams import FINAL_SEEDS, GRID               # noqa: E402
from crm_rl.markets import MARKETS                         # noqa: E402
from crm_rl.policies import RuleBasedSalesperson           # noqa: E402
from crm_rl.splits import TEST                             # noqa: E402
from crm_rl.story import LOST_TEXT, story                  # noqa: E402

RESULTS = ROOT / "results"
CHOSEN = json.loads((RESULTS / "chosen_settings.json").read_text())
MARKET_NAMES = {"A": "Market A — main market", "B": "Market B — digital-first fleet buyers"}
DEMO_CUSTOMERS = TEST[:400]


@st.cache_resource
def agent(market: str, algo: str, seed: int) -> AgentPolicy:
    runs = RESULTS / ("runs" if market == "A" else f"market_{market}/runs")
    model = load_model(algo, runs / f"{algo}_{CHOSEN[algo]}_s{seed}" / "best_model.zip")
    return AgentPolicy(model, algo.upper(), GRID[algo][CHOSEN[algo]].get("history", 1))


def salesperson(tuned_for: str) -> RuleBasedSalesperson:
    name = "tuned_salesperson.json" if tuned_for == "A" else f"tuned_salesperson_market_{tuned_for}.json"
    t = json.loads((RESULTS / name).read_text())
    return RuleBasedSalesperson(t["cadence_small"], t["cadence_big"],
                                CALL if t["first_channel"] == "call" else EMAIL,
                                pause_after_pushback=t["pause_after_pushback"])


def play(market: str, policy, customer: int) -> dict:
    return run_episode(SalesEnv(cfg=MARKETS[market]), policy, customer, record=True)


@st.cache_data(show_spinner="Finding customers where the two approaches end differently…")
def interesting(market: str, algo: str, seed: int, tuned_for: str) -> pd.DataFrame:
    rows = []
    for c in DEMO_CUSTOMERS:
        a = play(market, agent(market, algo, seed), c)
        s = play(market, salesperson(tuned_for), c)
        if a["won"] != s["won"]:
            rows.append({"customer": c, "agent won": a["won"], "salesperson won": s["won"]})
    return pd.DataFrame(rows)


def outcome_text(result: dict) -> str:
    if result["won"]:
        return f"🎉 Won {result['value'] * 10:.0f} trucks on day {result['days']}"
    return LOST_TEXT.get(result["lost_reason"], "❌ Lost")


# --- page ----------------------------------------------------------------------
st.set_page_config(page_title="RL sales agent demo", page_icon="🚚", layout="wide")
st.title("🚚 RL agent vs. salesperson: one opportunity, day by day")
st.caption("Each customer is a simulated truck-sales opportunity from the held-out test set. "
           "Both sides face the same customer, with the same hidden traits. One step = one day; "
           "the opportunity ends when it is won, lost, or after 60 days.")

with st.sidebar:
    market = st.radio("Market", ["A", "B"], format_func=MARKET_NAMES.get)
    algo = st.radio("RL agent", ["ppo", "dqn"], format_func=str.upper)
    seed = st.selectbox("Training run (seed)", FINAL_SEEDS)
    tuned_for = "A"
    if market == "B":
        tuned_for = st.radio("Salesperson rules", ["B", "A"],
                             format_func=lambda m: "re-tuned for market B" if m == "B"
                             else "old rules from market A (not re-tuned)")
    st.divider()
    if st.toggle("Only show customers where the outcomes differ"):
        diff = interesting(market, algo, seed, tuned_for)
        labels = {r["customer"]: f"#{r['customer'] - TEST.start} — "
                                 f"{'agent' if r['agent won'] else 'salesperson'} wins"
                  for r in diff.to_dict("records")}
        customer = st.selectbox(f"Customer ({len(diff)} found)", list(labels), format_func=labels.get)
    else:
        idx = st.number_input("Test customer number", 0, len(TEST) - 1, 7)
        customer = TEST[int(idx)]
    reveal = st.toggle("Reveal hidden customer traits")

agent_policy = agent(market, algo, seed)
sales_policy = salesperson(tuned_for)
a = play(market, agent_policy, customer)
s = play(market, sales_policy, customer)

env = SalesEnv(cfg=MARKETS[market])
env.reset(options={"customer_seed": customer})
p = env.customer.profile

st.subheader("The customer, as the CRM shows it")
c1, c2, c3 = st.columns(3)
c1.metric("Customer", "Existing" if p.is_existing else "New")
c2.metric("Deal size", f"{p.trucks} trucks")
c3.metric("Phone permission", "Yes" if p.phone_permission else "No (email only)")
if reveal:
    st.info(
        f"**Hidden from both sides:** interest {p.interest:.2f} · "
        f"contact appetite {p.patience:.1f} (higher = tolerates more contact) · "
        f"prefers **{'calls' if p.prefers_call else 'email'}** · "
        + (f"not ready to buy until day {p.ready_day}" if p.ready_day else "ready to buy now")
        + (f" · budget freezes on day {p.freeze_day}" if p.freeze_day else ""))

st.subheader("Outcome")
for col, who, result in zip(st.columns(2), [f"🤖 {algo.upper()} agent", "🧑‍💼 Salesperson"], [a, s]):
    with col.container(border=True):
        st.markdown(f"**{who}**")
        st.markdown(f"#### {outcome_text(result)}")
        st.caption(f"{result['actions']} actions · {result['contacts']} contacts · "
                   f"{result['pushbacks']} pushbacks")

last_day = max(len(a["log"]), len(s["log"]))
show_until = st.slider("Show up to day", 1, last_day, last_day)
hide_waits = st.toggle("Hide days where both sides waited", value=True)

agent_rows = pd.DataFrame(story(a["log"])).set_index("day")
sales_rows = pd.DataFrame(story(s["log"])).set_index("day")
days = pd.DataFrame(index=pd.RangeIndex(1, last_day + 1, name="day"))
table = days.join(agent_rows.add_prefix("Agent: ")).join(sales_rows.add_prefix("Salesperson: "))
table = table.loc[:show_until]
if hide_waits:
    both_wait = (table["Agent: action"].fillna("· wait") == "· wait") & \
                (table["Salesperson: action"].fillna("· wait") == "· wait") & \
                (table["Agent: what happened"].fillna("") == "") & \
                (table["Salesperson: what happened"].fillna("") == "")
    table = table[~both_wait]

st.subheader("Day by day")
st.dataframe(
    table[["Agent: action", "Agent: what happened", "Salesperson: action", "Salesperson: what happened"]]
    .fillna(""),
    use_container_width=True, height=min(38 * (len(table) + 1), 700),
    column_config={
        "Agent: action": st.column_config.TextColumn(width="medium"),
        "Salesperson: action": st.column_config.TextColumn(width="medium"),
        "Agent: what happened": st.column_config.TextColumn(width="large"),
        "Salesperson: what happened": st.column_config.TextColumn(width="large"),
    })

st.subheader("Customer engagement over time")
eng = days.join(agent_rows[["engagement"]].rename(columns={"engagement": f"{algo.upper()} agent"})) \
          .join(sales_rows[["engagement"]].rename(columns={"engagement": "Salesperson"})).loc[:show_until]
st.line_chart(eng, color=["#2a78d6", "#eb6834"], x_label="Day", y_label="Engagement (0–1)")
st.caption("Engagement rises with positive replies and falls with disinterest, neglect, or too much "
           "pressure. Engaged, ready customers ask for a quote; a quote to an engaged customer can close.")
