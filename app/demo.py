"""Cadence: a next-step coach for sales reps (v5 demo).

Three tabs:
- Watch a deal: the AI and a rep (typical, sequence-follower or top performer)
  work the same customer, day by day, with the AI's confidence shown each day.
- Coach mode: you are the rep. The AI suggests a next step; at the end you see
  how the AI did on the same customer and the customer's hidden traits.
- Results: the evidence, from the one-time test on 2,000 customers per industry.

The look (light "paper" theme, fonts, colors) is set in .streamlit/config.toml
plus the small stylesheet below.

Run:
    .venv/bin/streamlit run app/demo.py
"""
import random
import re
import sys
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.demo_core import (AI_HELP, AI_KINDS, INDUSTRIES, REP_HELP, REPS, CoachGame,  # noqa: E402
                           config_for, crm_view, customers_for, day_rows, has_specialist,
                           hidden_traits, load_ai, load_test_results, outcome, play,
                           probs_text, rep_policy, unseen_market, win_rates_by_rep)
from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT, Reply                         # noqa: E402
from crm_rl.env import SalesEnv                                                     # noqa: E402

# Categorical slots of the dataviz reference palette in fixed order (AI = slot 1),
# validated on the light surface; status colors are separate and always labeled.
SERIES = {"AI": "#2a78d6", "Top performer": "#eb6834", "Sequence-follower": "#1baf7a",
          "Typical rep": "#eda100", "You": "#eb6834"}
INK, MUTED, RULE, GRID, NEUTRAL = "#1f1d1a", "#6b665c", "#8b857a", "#e2dccf", "#b9b2a4"
N_DEMO = len(customers_for("I1_bank"))
# Hand-picked showcase customers (the AI wins after a real back-and-forth and the
# typical rep doesn't); the page says so. Any other customer can be picked.
SHOWCASE = {"I1_bank": 12, "I2_olist": 46, "I3_saas": 41, "I4_trucks": 6}

CSS = """
<style>
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2.2rem; max-width: 1180px; }
.cad-hero { display: flex; align-items: baseline; gap: 18px; flex-wrap: wrap;
            border-bottom: 1px solid #d9d2c3; padding-bottom: 14px; margin-bottom: 6px; }
.cad-mark { font-family: 'Fraunces', serif; font-size: 44px; font-weight: 600; letter-spacing: -0.5px;
            color: #17324d; line-height: 1; }
.cad-mark span { color: #2a78d6; }
.cad-tag { font-size: 17px; color: #1f1d1a; }
.cad-meta { font-size: 13px; color: #6b665c; width: 100%; }
.cad-chips { display: flex; gap: 8px; flex-wrap: wrap; margin: 6px 0 14px; }
.cad-chip { border: 1px solid #d9d2c3; border-radius: 999px; padding: 3px 12px; font-size: 13px;
            background: #fbfaf6; color: #3b3832; }
.cad-chip b { color: #1f1d1a; font-weight: 600; }
.cad-card { background: #fbfaf6; border: 1px solid #d9d2c3; border-radius: 8px; padding: 16px 18px;
            margin-bottom: 12px; }
.cad-who { font-size: 13px; text-transform: uppercase; letter-spacing: .06em; color: #6b665c;
           display: flex; align-items: center; gap: 8px; }
.cad-dot { width: 10px; height: 10px; border-radius: 50%; display: inline-block; }
.cad-action { font-family: 'Fraunces', serif; font-size: 24px; font-weight: 500; color: #1f1d1a; margin: 6px 0 2px; }
.cad-what { font-size: 15px; color: #3b3832; min-height: 22px; }
.cad-sub { font-size: 13px; color: #6b665c; margin-top: 8px; }
.cad-bars { margin-top: 12px; }
.cad-bar { display: grid; grid-template-columns: 96px 1fr 44px; align-items: center; gap: 10px;
           font-size: 13px; margin: 5px 0; color: #3b3832; }
.cad-track { height: 8px; background: #ece7dc; border-radius: 4px; overflow: hidden; }
.cad-fill { height: 100%; background: #2a78d6; border-radius: 4px; }
.cad-pct { font-family: 'IBM Plex Mono', monospace; text-align: right; color: #1f1d1a; }
.cad-pill { display: inline-block; font-size: 12px; font-weight: 600; letter-spacing: .04em; text-transform: uppercase;
            border-radius: 999px; padding: 2px 10px; margin-right: 8px; }
.cad-won { background: #e3efe7; color: #2f7d4f; border: 1px solid #b9d6c3; }
.cad-lost { background: #f6e4df; color: #b4442f; border: 1px solid #e6c0b6; }
.cad-open { background: #ece7dc; color: #6b665c; border: 1px solid #d9d2c3; }
.cad-outcome { font-size: 16px; color: #1f1d1a; margin-top: 8px; }
.cad-daylabel { font-family: 'Fraunces', serif; font-size: 22px; color: #17324d; padding-top: 4px; }
.cad-kv { display: grid; grid-template-columns: 210px 1fr; gap: 6px 12px; font-size: 14px; margin: 10px 0 4px; }
.cad-kv div:nth-child(odd) { color: #6b665c; }
.cad-kv div:nth-child(even) { color: #1f1d1a; font-weight: 500; }
.cad-reveal { border-left: 3px solid #17324d; background: #fbfaf6; padding: 12px 16px; border-radius: 0 8px 8px 0;
              font-size: 14px; line-height: 1.7; margin: 8px 0 14px; }
.cad-note { font-size: 13px; color: #6b665c; }
.cad-h { font-family: 'Fraunces', serif; font-size: 26px; color: #17324d; margin: 18px 0 2px; }
</style>
"""


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def bold(md: str) -> str:
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", md)


# --- cached work -----------------------------------------------------------------------

@st.cache_resource
def ai_model(kind: str, industry: str, seed: int):
    return load_ai(kind, industry if kind == "Specialist" else "I1_bank", seed)


@st.cache_data(show_spinner=False)
def run_side(industry: str, who: str, ai_kind: str, seed: int, customer: int) -> dict:
    if who == "AI":
        return play(industry, ai_model(ai_kind, industry, seed), customer, with_probs=True)
    return play(industry, rep_policy(who, industry), customer)


@st.cache_data(show_spinner="Finding customers where the AI and the rep end differently…")
def differing_customers(industry: str, rep: str, ai_kind: str, seed: int) -> list[int]:
    out = []
    for i, c in enumerate(customers_for(industry)[:200]):
        if run_side(industry, "AI", ai_kind, seed, c)["won"] != run_side(industry, rep, ai_kind, seed, c)["won"]:
            out.append(i)
    return out


def profile_of(industry: str, customer: int):
    env = SalesEnv(cfg=config_for(industry))
    env.reset(options={"customer_seed": customer})
    return env.customer


# --- pieces ----------------------------------------------------------------------------

def customer_chips(industry: str, customer: int) -> None:
    p = profile_of(industry, customer).profile
    chips = [f"<b>{INDUSTRIES[industry].name}</b>", f"{'Existing' if p.is_existing else 'New'} customer",
             "Phone allowed" if p.phone_permission else "E-mail only"]
    if industry == "I4_trucks":
        chips.append(f"{p.trucks} trucks")
    html('<div class="cad-chips">' + "".join(f'<span class="cad-chip">{c}</span>' for c in chips) + "</div>")


def bars(pairs) -> str:
    return '<div class="cad-bars">' + "".join(
        f'<div class="cad-bar"><span>{label}</span><div class="cad-track"><div class="cad-fill" '
        f'style="width:{p * 100:.1f}%"></div></div><span class="cad-pct">{p:.0%}</span></div>'
        for label, p in pairs) + "</div>"


def who_line(name: str, color: str) -> str:
    return f'<div class="cad-who"><span class="cad-dot" style="background:{color}"></span>{name}</div>'


def outcome_card(name: str, color: str, industry: str, result: dict, upto: int | None = None) -> None:
    status, text = outcome(industry, result, upto)
    shown = result["log"][:upto] if upto else result["log"]
    contacts = sum(s["action"] in (CALL, EMAIL) for s in shown)
    actions = sum(s["action"] != WAIT for s in shown)
    pushbacks = sum(s["reply"] == Reply.PUSHBACK for s in shown)
    html(f'<div class="cad-card">{who_line(name, color)}'
         f'<div class="cad-outcome"><span class="cad-pill cad-{status}">{status}</span>{text}</div>'
         f'<div class="cad-sub">{contacts} contacts · {actions} actions · {pushbacks} “too often” replies</div></div>')


def styled(chart, height: int):
    return (chart.properties(height=height, background="transparent")
            .configure(font="IBM Plex Sans")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=GRID, domainColor=RULE, titlePadding=12,
                            tickColor=RULE, labelFontSize=12, titleFontSize=12, titleFontWeight="normal")
            .configure_legend(labelColor=INK, labelFontSize=13, symbolType="circle", orient="top", title=None))


def engagement_chart(series: dict[str, list[float]], upto: int) -> None:
    rows = [{"Day": d + 1, "Who": who, "Engagement": v}
            for who, vals in series.items() for d, v in enumerate(vals[:upto])]
    if not rows:
        return
    names = list(series)
    chart = alt.Chart(pd.DataFrame(rows)).mark_line(strokeWidth=2.5, interpolate="monotone").encode(
        x=alt.X("Day:Q", title="Day", axis=alt.Axis(tickMinStep=1, format="d")),
        y=alt.Y("Engagement:Q", title="Customer engagement", scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(format="%")),
        color=alt.Color("Who:N", scale=alt.Scale(domain=names, range=[SERIES[n.split(" (")[0]] for n in names])),
        tooltip=["Who", "Day", alt.Tooltip("Engagement:Q", format=".0%")])
    st.altair_chart(styled(chart, 240), width="stretch", theme=None)


def log_table(industry: str, logs: dict[str, list[dict]], upto: int, hide_waits: bool) -> None:
    days = pd.DataFrame(index=pd.RangeIndex(1, upto + 1, name="Day"))
    for who, log in logs.items():
        rows = pd.DataFrame(day_rows(industry, log[:upto]))
        if len(rows):
            days = days.join(rows.set_index("day")[["action", "what happened"]].add_prefix(f"{who}: "))
    days = days.fillna("")
    if hide_waits:
        acts = [c for c in days.columns if c.endswith("action")]
        what = [c for c in days.columns if c.endswith("what happened")]
        quiet = days[acts].isin(["Wait", ""]).all(axis=1) & (days[what] == "").all(axis=1)
        days = days[~quiet]
    st.dataframe(days, width="stretch", height=min(36 * (len(days) + 1), 460))


def reveal(industry: str, customer) -> None:
    html('<div class="cad-reveal"><b>Hidden from everyone during the deal</b><br>'
         + "<br>".join(bold(t) for t in hidden_traits(customer, industry)) + "</div>")


# --- tab 1: watch ----------------------------------------------------------------------

def watch_tab() -> None:
    html('<div class="cad-note">Pick an industry and a customer, then step through the deal one day at a time. '
         'The AI and the rep you pick work <b>the same customer</b>.</div>')
    c1, c2, c3, c4 = st.columns([1.3, 1.2, 1.2, 1])
    industry = c1.selectbox("Industry", list(INDUSTRIES), format_func=lambda k: INDUSTRIES[k].name, key="w_ind",
                            on_change=lambda: st.session_state.update(w_num=SHOWCASE[st.session_state.w_ind]))
    rep = c2.selectbox("Compare the AI with", REPS, key="w_rep",
                       help="\n\n".join(f"**{k}**: {v}" for k, v in REP_HELP.items()))
    kinds = AI_KINDS if has_specialist(industry) else ("Generalist",)
    ai_kind = c3.selectbox("AI", kinds, key="w_ai", help="\n\n".join(f"**{k}**: {v}" for k, v in AI_HELP.items()))
    seed = 0
    with c4:
        if st.toggle("Different endings only", key="w_diff",
                     help="Show only customers where the AI and the rep end differently."):
            options = differing_customers(industry, rep, ai_kind, seed)
            if st.session_state.get("w_pick") not in options and options:
                st.session_state.w_pick = options[0]
            idx = st.selectbox(f"Customer ({len(options)} found)", options or [0], key="w_pick",
                               format_func=lambda i: f"#{i}")
        else:
            st.session_state.setdefault("w_num", SHOWCASE[industry])
            idx = st.number_input("Customer #", 0, N_DEMO - 1, key="w_num")
            st.button("Random customer", key="w_rand", icon=":material/shuffle:",
                      on_click=lambda: st.session_state.update(w_num=random.randrange(N_DEMO)))
    customer = customers_for(industry)[int(idx)]
    showcase = "" if int(idx) != SHOWCASE[industry] or st.session_state.get("w_diff") else \
        " This customer is a hand-picked example; try others."
    html(f'<div class="cad-note">{INDUSTRIES[industry].blurb}{showcase}</div>')
    customer_chips(industry, customer)

    ai = run_side(industry, "AI", ai_kind, seed, customer)
    other = run_side(industry, rep, ai_kind, seed, customer)
    last = max(ai["days"], other["days"])
    key = (industry, rep, ai_kind, customer)
    if st.session_state.get("w_key") != key:
        st.session_state.w_key, st.session_state.w_day = key, 1
    day = min(st.session_state.w_day, last)

    b = st.columns([1, 1, 1.2, 1.2, 2.6])
    b[0].button("Restart", key="w_restart", icon=":material/restart_alt:",
                on_click=lambda: st.session_state.update(w_day=1))
    b[1].button("Back", key="w_back", icon=":material/chevron_left:", disabled=day <= 1,
                on_click=lambda: st.session_state.update(w_day=max(1, day - 1)))
    b[2].button("Next day", key="w_next", icon=":material/chevron_right:", type="primary", disabled=day >= last,
                on_click=lambda: st.session_state.update(w_day=min(last, day + 1)))
    b[3].button("To the end", key="w_end", icon=":material/last_page:",
                on_click=lambda: st.session_state.update(w_day=last))
    b[4].markdown(f'<div class="cad-daylabel">Day {day} of {last}</div>', unsafe_allow_html=True)

    ai_name = f"AI ({ai_kind.lower()})"
    cols = st.columns(2)
    for col, name, color, res, is_ai in ((cols[0], ai_name, SERIES["AI"], ai, True),
                                         (cols[1], rep, SERIES[rep], other, False)):
        with col:
            if day > res["days"]:
                body = '<div class="cad-action">Finished</div><div class="cad-what">&nbsp;</div>'
            else:
                row = day_rows(industry, res["log"][:day])[-1]
                body = (f'<div class="cad-action">{row["action"]}</div>'
                        f'<div class="cad-what">{row["what happened"] or "Nothing new"}</div>')
                if is_ai:
                    body += ('<div class="cad-sub">How sure the AI was about each option today</div>'
                             + bars(probs_text(res["log"][day - 1]["probs"])))
            html(f'<div class="cad-card">{who_line(f"{name} · day {day}", color)}{body}</div>')
    cols = st.columns(2)
    with cols[0]:
        outcome_card(ai_name, SERIES["AI"], industry, ai, day)
    with cols[1]:
        outcome_card(rep, SERIES[rep], industry, other, day)

    engagement_chart({ai_name: [s["engagement"] for s in ai["log"]],
                      rep: [s["engagement"] for s in other["log"]]}, day)
    with st.expander("Day-by-day log so far", icon=":material/list_alt:"):
        log_table(industry, {"AI": ai["log"], rep: other["log"]}, day,
                  st.toggle("Hide days where both waited", value=True, key="w_hide"))
    if st.toggle("Reveal the customer's hidden traits", key="w_reveal"):
        reveal(industry, profile_of(industry, customer))
    html('<div class="cad-note">Same customer, same hidden traits. Once the two sides act differently, the '
         "customer's random reactions differ too, so one customer is a story, not evidence. "
         "The evidence is in the Results tab.</div>")


# --- tab 2: coach ----------------------------------------------------------------------

def new_game(industry: str) -> None:
    customer = customers_for(industry)[random.randrange(N_DEMO)]
    st.session_state.coach = CoachGame(industry, customer, ai_model("Generalist", industry, 0))
    st.session_state.coach_ind = industry


def coach_tab() -> None:
    html('<div class="cad-note"><b>You are the rep.</b> Each day pick an action; the simulated customer reacts. '
         "Turn on the AI's suggestion to see what it would do in your situation. At the end, see how the AI "
         "did with the same customer.</div>")
    c1, c2, c3 = st.columns([1.3, 1, 1.4], vertical_alignment="bottom")
    industry = c1.selectbox("Industry", list(INDUSTRIES), format_func=lambda k: INDUSTRIES[k].name, key="c_ind")
    c2.button("New customer", key="c_new", icon=":material/person_add:", on_click=new_game, args=(industry,))
    show_tip = c3.toggle("Show the AI's suggestion", value=True, key="c_tip")
    if st.session_state.get("coach") is None or st.session_state.get("coach_ind") != industry:
        new_game(industry)
    g: CoachGame = st.session_state.coach
    html(f'<div class="cad-note">{INDUSTRIES[industry].blurb}</div>')
    customer_chips(industry, g.customer)

    if not g.done:
        left, right = st.columns([1.45, 1])
        with left:
            rows = []
            if g.log:
                y = day_rows(industry, g.log)[-1]
                rows.append(("Yesterday you", f"{y['action']} → {y['what happened'] or 'nothing new'}"))
            rows += list(crm_view(g.obs, len(g.log)).items())
            html(f'<div class="cad-card">{who_line("Your CRM today", "#17324d")}<div class="cad-kv">'
                 + "".join(f"<div>{k}</div><div>{v}</div>" for k, v in rows) + "</div></div>")
            mask = g.mask
            b = st.columns(5)
            b[0].button("Call", key="c_call", icon=":material/call:", disabled=not mask[CALL],
                        on_click=g.step, args=(CALL,), width="stretch")
            b[1].button("E-mail", key="c_email", icon=":material/mail:", on_click=g.step, args=(EMAIL,),
                        width="stretch")
            b[2].button("Quote", key="c_quote", icon=":material/request_quote:", disabled=not mask[QUOTE],
                        on_click=g.step, args=(QUOTE,), help="Only possible once the customer asks for one.",
                        width="stretch")
            b[3].button("Wait", key="c_wait", icon=":material/schedule:", on_click=g.step, args=(WAIT,),
                        width="stretch")
            b[4].button("7 days", key="c_wait7", icon=":material/fast_forward:", on_click=g.wait,
                        args=(7,), help="Wait up to 7 days; stops early if the customer does something.",
                        width="stretch")
        if show_tip:
            with right:
                pairs = g.suggestion()
                html(f'<div class="cad-card">{who_line("The AI would", SERIES["AI"])}'
                     f'<div class="cad-action">{pairs[0][0]}</div>'
                     f'<div class="cad-sub">Its confidence in each option, in your situation</div>'
                     f"{bars(pairs)}</div>")
    else:
        you, ai = g.result(), g.ai_result
        out = st.columns(2)
        with out[0]:
            outcome_card("You", SERIES["You"], industry, you)
        with out[1]:
            outcome_card("AI (generalist), same customer", SERIES["AI"], industry, ai)
        reveal(industry, g.env.customer)
        st.button("Play another customer", key="c_again", type="primary", icon=":material/replay:",
                  on_click=new_game, args=(industry,))
        engagement_chart({"You": [s["engagement"] for s in you["log"]],
                          "AI": [s["engagement"] for s in ai["log"]]}, max(you["days"], ai["days"]))
    if g.log:
        with st.expander("Your days so far", icon=":material/list_alt:", expanded=g.done):
            log_table(industry, {"You": g.log}, len(g.log), hide_waits=True)


# --- tab 3: results --------------------------------------------------------------------

def results_tab() -> None:
    df = load_test_results()
    html('<div class="cad-h">What the test showed</div>'
         '<div class="cad-note">One-time test on <b>2,000 new simulated customers per industry</b>, never used in '
         "training. Bars show the share of deals won; whiskers are 95% confidence intervals.</div>")
    w = win_rates_by_rep(df)
    order = ["Typical rep", "Sequence-follower", "Top performer", "AI (generalist)"]
    colors = [SERIES["Typical rep"], SERIES["Sequence-follower"], SERIES["Top performer"], SERIES["AI"]]
    base = alt.Chart(w).encode(
        x=alt.X("Industry:N", title=None, sort=[INDUSTRIES[k].name for k in INDUSTRIES],
                axis=alt.Axis(labelAngle=0, labelLimit=300, labelFontSize=13, labelColor=INK)),
        xOffset=alt.XOffset("Who:N", sort=order, scale=alt.Scale(paddingInner=0.12)))
    bars_ = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        y=alt.Y("Win rate:Q", title="Deals won", axis=alt.Axis(format="%")),
        color=alt.Color("Who:N", sort=order, scale=alt.Scale(domain=order, range=colors)),
        tooltip=["Industry", "Who", alt.Tooltip("Win rate:Q", format=".1%"),
                 alt.Tooltip("low:Q", format=".1%", title="95% CI low"),
                 alt.Tooltip("high:Q", format=".1%", title="95% CI high")])
    whiskers = base.mark_rule(color=RULE).encode(y="low:Q", y2="high:Q")
    labels = base.mark_text(dy=-8, color=INK, fontSize=12, font="IBM Plex Mono").encode(
        y="high:Q", text=alt.Text("Win rate:Q", format=".0%"))
    st.altair_chart(styled(bars_ + whiskers + labels, 360), width="stretch", theme=None)
    html('<div class="cad-card" style="margin-top:6px">'
         "The AI wins <b>4–8× more deals than a typical rep</b> and ties the best fixed rule tuned for each "
         "industry, without anyone writing or tuning rules for it. It is <b>one agent</b> for all three "
         "industries and is never told which one it is in.</div>")

    html('<div class="cad-h">An industry the AI has never seen: truck sales</div>')
    u = unseen_market(df)
    u["highlight"] = u["Who"].str.startswith("AI generalist")
    sort = list(u.sort_values("Win rate")["Who"])
    base2 = alt.Chart(u).encode(y=alt.Y("Who:N", title=None, sort=sort,
                                        axis=alt.Axis(labelLimit=320, labelFontSize=13, labelColor=INK)))
    bars2 = base2.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, height=18).encode(
        x=alt.X("Win rate:Q", title="Deals won", axis=alt.Axis(format="%")),
        color=alt.condition("datum.highlight", alt.value(SERIES["AI"]), alt.value(NEUTRAL)),
        tooltip=["Who", alt.Tooltip("Win rate:Q", format=".1%"), alt.Tooltip("low:Q", format=".1%"),
                 alt.Tooltip("high:Q", format=".1%")])
    whiskers2 = base2.mark_rule(color=RULE).encode(x="low:Q", x2="high:Q")
    labels2 = base2.mark_text(align="left", dx=6, color=INK, fontSize=12, font="IBM Plex Mono").encode(
        x="high:Q", text=alt.Text("Win rate:Q", format=".0%"))
    st.altair_chart(styled(bars2 + whiskers2 + labels2, 250), width="stretch", theme=None)
    html('<div class="cad-note">The generalist never trained on trucks, yet it does as well as an AI trained on '
         "trucks and a rule tuned on trucks.</div>")

    if st.toggle("Show the numbers as a table", key="r_table"):
        st.dataframe(pd.concat([w.assign(Market=w["Industry"]).drop(columns="Industry"),
                                u.drop(columns="highlight").assign(Market="Truck sales (never seen)")])
                     [["Market", "Who", "Win rate", "low", "high"]],
                     width="stretch", hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="percent")
                                    for c in ("Win rate", "low", "high")})
    html('<div class="cad-note" style="margin-top:14px">Honest limits: the AI matches the best fixed rule but '
         "does not clearly beat it. Customers are simulated, calibrated to public data (UCI Bank Marketing, "
         "Olist, published SaaS benchmarks); how much a persistent rep gains over a typical one is the "
         "simulator's extrapolation. Details: docs/FINDINGS.md.</div>")


# --- page ------------------------------------------------------------------------------

st.set_page_config(page_title="Cadence · next-step coach", page_icon=":material/route:", layout="wide")
html(CSS)
html('<div class="cad-hero"><div class="cad-mark">Cadence<span>.</span></div>'
     '<div class="cad-tag">A next-step coach for sales reps, learned by reinforcement learning</div>'
     '<div class="cad-meta">Each day it suggests one move on an opportunity: call, e-mail, send a quote, or wait. '
     "Simulated customers, calibrated to public data.</div></div>")
tab_watch, tab_coach, tab_results = st.tabs([":material/play_circle: Watch a deal",
                                             ":material/sports_esports: Coach mode",
                                             ":material/insights: Results"])
with tab_watch:
    watch_tab()
with tab_coach:
    coach_tab()
with tab_results:
    results_tab()
