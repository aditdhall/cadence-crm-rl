"""Figures as vector PDF (white, for the paper) and 16:9 PNG (paper background).

Colors follow the entity in every figure (dataviz reference palette, validated
on the light surface): PPO blue, top-performer rule orange, sequence-follower
aqua, typical rep yellow, DQN magenta. Variants of one entity (generalist vs
specialist PPO, privileged PPO) differ by marker or hatching, not by a new hue.
Values are always labeled, because three of the colors are below 3:1 contrast.

Data: results/test_v5/summary.csv (E1-E3, test), results/v5/e4_headroom.csv
(E4, validation), the final training runs' curve.csv files, and the
calibration fit (recomputed, ~3 s).

Usage:
    .venv/bin/python scripts/v5_figures.py            # all figures, both formats
    .venv/bin/python scripts/v5_figures.py e1 e2      # only some
"""
import json
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                          # noqa: E402
import numpy as np                                       # noqa: E402
import pandas as pd                                      # noqa: E402
from matplotlib.lines import Line2D                      # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "results" / "figures"
V5 = ROOT / "results" / "v5"
C = {"ppo": "#2a78d6", "top": "#eb6834", "seq": "#1baf7a", "typ": "#eda100", "dqn": "#e87ba4",
     "ink": "#1f1d1a", "muted": "#6b665c", "grid": "#e2dccf", "rule": "#8b857a", "navy": "#17324d",
     "won": "#2f7d4f", "lost": "#b4442f", "paper": "#f6f3ec", "card": "#fbfaf6", "line": "#d9d2c3"}
SANS, SERIF = "Avenir Next", "Iowan Old Style"
NAME = {"I1_bank": "Retail bank", "I2_olist": "Marketplace onboarding", "I3_saas": "B2B SaaS",
        "I4_trucks": "Truck sales (never seen)"}
SHORT = {"I1_bank": "Bank", "I2_olist": "Marketplace", "I3_saas": "SaaS", "I4_trucks": "Trucks"}
INDUSTRIES = ("I1_bank", "I2_olist", "I3_saas")
MODES = {"paper": dict(size=(7.2, 4.2), base=8.5, bg="white", ext="pdf", dpi=None),
         "screen": dict(size=(12.8, 7.2), base=14, bg=C["paper"], ext="png", dpi=200)}


# --- style -----------------------------------------------------------------------------

def setup(mode: str) -> dict:
    m = MODES[mode]
    plt.rcParams.update({
        "font.family": [SANS, "DejaVu Sans"], "font.size": m["base"], "text.color": C["ink"],
        "axes.facecolor": m["bg"], "figure.facecolor": m["bg"], "savefig.facecolor": m["bg"],
        "axes.edgecolor": C["rule"], "axes.labelcolor": C["muted"], "axes.labelsize": m["base"],
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False,
        "xtick.color": C["muted"], "ytick.color": C["muted"], "xtick.labelsize": m["base"] * 0.92,
        "ytick.labelsize": m["base"] * 0.92, "legend.frameon": False, "legend.fontsize": m["base"],
        "pdf.fonttype": 42, "svg.fonttype": "none", "axes.unicode_minus": False})
    return m


def heading(fig, m, title: str, sub: str | None = None) -> None:
    fig.text(0.0, 1.0, title, family=SERIF, size=m["base"] * 1.55, color=C["navy"], va="bottom", ha="left",
             transform=fig.transFigure)
    if sub:
        fig.text(0.0, 0.985, sub, size=m["base"] * 0.95, color=C["muted"], va="top", ha="left",
                 transform=fig.transFigure)


def ygrid(ax):
    ax.yaxis.grid(True, color=C["grid"], lw=0.8)
    ax.set_axisbelow(True)


def save(fig, name: str, mode: str) -> Path:
    m = MODES[mode]
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"{name}.{m['ext']}"
    fig.savefig(path, dpi=m["dpi"], bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    return path


def pct(x, d=0):
    return f"{x * 100:.{d}f}%"


# --- data ------------------------------------------------------------------------------

def summary() -> pd.DataFrame:
    return pd.read_csv(ROOT / "results" / "test_v5" / "summary.csv")


def row(df, section, target, policy) -> pd.Series:
    r = df[(df["section"] == section) & (df["target"] == target) & (df["policy"] == policy)]
    assert len(r) == 1, (section, target, policy)
    return r.iloc[0]


# --- 1: how the simulator works ----------------------------------------------------------

def fig_simulator(mode):
    m = setup(mode)
    fig, ax = plt.subplots(figsize=m["size"] if mode == "screen" else (7.2, 3.9))
    ax.set_xlim(0, 100), ax.set_ylim(-9, 56), ax.axis("off")
    s = m["base"]
    step = 4.2 if mode == "screen" else 4.0

    def box(x, y, w, h, title, lines, edge, fill=C["card"]):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.4,rounding_size=1.6",
                                    fc=fill, ec=edge, lw=1.4))
        ax.text(x + 2, y + h - 2.5, title, family=SERIF, size=s * 1.2, color=C["navy"], va="top")
        for i, t in enumerate(lines):
            ax.text(x + 2, y + h - 10 - i * step, t, size=s * 0.9, color=C["ink"], va="top")

    box(0.5, 4, 29, 48, "What the CRM shows",
        ["new or existing customer", "phone allowed?", "engagement so far", "last reply, last channel",
         "contacts in the last 7 days", "requested follow-up date", "quote requested?",
         "answer rate by channel"], C["rule"])
    box(37.5, 19, 24, 18, "Agent", ["PPO or DQN", "(or a rep model)"], C["ppo"], fill="#eaf1fb")
    box(69.5, 4, 30, 48, "Simulated customer",
        ["hidden: interest", "hidden: tolerance for contact", "hidden: preferred channel",
         "hidden: when ready to buy", "hidden: deal dies anyway?", "",
         "reacts: reply, pushback,", "follow-up date, quote request,", "win or loss"], C["top"])

    def arrow(x0, x1, y, label):
        ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                     color=C["navy"]))
        ax.text((x0 + x1) / 2, y + 2, label, size=s * 0.85, color=C["muted"], ha="center", va="bottom")

    arrow(30.5, 37, 28, "observe")
    arrow(62.5, 69, 28, "act")
    ax.add_patch(FancyArrowPatch((84.5, 3.2), (15, 3.2), arrowstyle="-|>", mutation_scale=14, lw=1.4,
                                 color=C["navy"], connectionstyle="arc3,rad=-0.18"))
    ax.text(50, -8.5, "the reaction updates the CRM; the next day starts", size=s * 0.85, color=C["muted"],
            ha="center", va="bottom")
    ax.text(49.5, 15.5, "call · e-mail · send quote · wait", size=s * 0.88, color=C["ink"], ha="center", va="top")
    ax.text(49.5, 11.5, "no call without permission;\nno quote before it is asked for", size=s * 0.78,
            color=C["muted"], ha="center", va="top")
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.02, top=0.86)
    heading(fig, m, "One step of the simulator is one day",
            "The agent only sees the CRM view; the customer's traits stay hidden. Reward: deal value on a win, "
            "small cost per action.")
    return save(fig, "fig1_simulator", mode)


# --- 2: calibration fit ------------------------------------------------------------------

def fig_calibration(mode):
    from calibration.calibrate import gaps, moments, simulate
    from crm_rl.industries import KNOWN_MISSES
    m = setup(mode)
    labels = {"conversion_not_previously_contacted": "conversion, not contacted before",
              "conversion_previously_contacted": "conversion, contacted before",
              "lead_to_win": "lead-to-win rate", "won_within_30_days": "won within 30 days",
              "won_within_90_days": "won within 90 days", "won_within_150_days": "won within 150 days",
              "days_to_win.p25": "days to win, 25th pct", "days_to_win.p50": "days to win, median",
              "days_to_win.p75": "days to win, 75th pct", "days_to_win.p90": "days to win, 90th pct",
              "win_rate_new_business": "win rate, new business", "win_rate_expansion": "win rate, expansion",
              "cycle_days_new_business": "cycle days, new business",
              "cycle_days_expansion": "cycle days, expansion"}
    rows, y, ticks = [], 0.0, []
    for ind in INDUSTRIES:
        g = gaps(ind, moments(ind, simulate(ind, {})))
        ticks.append((y, NAME[ind], True))
        y -= 1
        for name, sim, real, tol in g:
            is_days = name.startswith(("days_to_win", "cycle_days"))
            fmt = (lambda v: f"{v:.1f} d") if is_days else (lambda v: pct(v, 1))
            miss = name in KNOWN_MISSES.get(ind, set())
            rows.append((y, (sim - real) / tol, miss))
            ticks.append((y, f"{labels[name]}   {fmt(sim)} vs {fmt(real)}", False))
            y -= 1
        y -= 0.6
    fig, ax = plt.subplots(figsize=m["size"] if mode == "screen" else (7.2, 5.2))
    ax.axvspan(-1, 1, color=C["grid"], alpha=0.7, lw=0)
    ax.axvline(0, color=C["rule"], lw=0.8)
    for yy, z, miss in rows:
        ax.plot([0, z], [yy, yy], color=C["line"], lw=1.2, zorder=1)
        ax.scatter([z], [yy], s=(m["base"] * 4.5), color=C["lost"] if miss else C["navy"], zorder=3,
                   marker="D" if miss else "o")
    ax.set_yticks([t[0] for t in ticks], [t[1] for t in ticks])
    for lbl, (_, _, is_head) in zip(ax.get_yticklabels(), ticks):
        if is_head:
            lbl.set_fontfamily(SERIF), lbl.set_color(C["navy"]), lbl.set_fontsize(m["base"] * 1.1)
        else:
            lbl.set_color(C["ink"])
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-2.0, 2.0)
    ax.set_xlabel("simulated − real, in units of the tolerance (shaded band = inside tolerance)")
    fig.subplots_adjust(left=0.34, right=0.98, top=0.88)
    ax.text(1.55, rows[[r[2] for r in rows].index(True)][0], "known miss\n(set by the assumed\nrep cadence)",
            size=m["base"] * 0.8, color=C["lost"], va="center")
    heading(fig, m, "Simulated industries match their real-world targets",
            "Replaying how the data's reps worked, after calibration. Labels: simulated vs real. "
            "Sources: UCI Bank Marketing, Olist, Ebsta × Pavilion.")
    return save(fig, "fig2_calibration", mode)


# --- 3: learning curves ------------------------------------------------------------------

def curve_refs():
    from crm_rl.evaluate import evaluate
    from crm_rl.industries import make_config
    from crm_rl.policies import RuleBasedSalesperson
    from crm_rl.customer import CALL, EMAIL
    from crm_rl.reps import TypicalRep
    from scripts.train import CURVE_CUSTOMERS
    out = {}
    for ind in INDUSTRIES:
        t = json.loads((V5 / ind / "tuned_salesperson.json").read_text())
        r3 = RuleBasedSalesperson(t["cadence_small"], t["cadence_big"],
                                  CALL if t["first_channel"] == "call" else EMAIL,
                                  pause_after_pushback=t["pause_after_pushback"])
        cfg = make_config(ind)
        out[ind] = {"top": evaluate(r3, CURVE_CUSTOMERS, cfg)["return"].mean(),
                    "typ": evaluate(TypicalRep(), CURVE_CUSTOMERS, cfg)["return"].mean()}
    return out


def fig_curves(mode, refs):
    from crm_rl.hparams import FINAL_SEEDS
    m = setup(mode)
    fig, axes = plt.subplots(1, 3, figsize=m["size"] if mode == "screen" else (7.2, 3.0), sharex=True)
    for ax, ind in zip(axes, INDUSTRIES):
        chosen = json.loads((V5 / ind / "chosen_settings.json").read_text())
        ends = []
        for algo, color in (("ppo", C["ppo"]), ("dqn", C["dqn"])):
            df = pd.concat([pd.read_csv(V5 / ind / "runs" / f"{algo}_{chosen[algo]}_s{s}" / "curve.csv")
                            .assign(seed=s) for s in FINAL_SEEDS])
            g = df.groupby("timesteps")["return"]
            x = g.mean().index / 1e6
            ax.fill_between(x, g.min(), g.max(), color=color, alpha=0.15, lw=0)
            ax.plot(x, g.mean(), color=color, lw=2)
            ends.append((g.mean().iloc[-1], algo.upper(), color))
        for key, color, ls, label in (("top", C["top"], "--", "top performer"), ("typ", C["typ"], ":", "typical rep")):
            ax.axhline(refs[ind][key], color=color, lw=1.6, ls=ls)
            ax.text(0.02, refs[ind][key], label, size=m["base"] * 0.8, color=C["muted"], va="bottom",
                    transform=ax.get_yaxis_transform())
        ends.sort()
        for i, (v, lab, color) in enumerate(ends):
            ax.annotate(lab, (x[-1], v), xytext=(4, -6 if i == 0 else 6), textcoords="offset points",
                        size=m["base"] * 0.85, color=C["ink"], va="center")
        ax.set_title(NAME[ind], family=SERIF, color=C["navy"], loc="left", size=m["base"] * 1.15)
        ax.set_ylim(-0.3, max(v for v, *_ in ends + [(refs[ind]["top"],)]) + 0.1)
        ygrid(ax)
    axes[0].set_ylabel("mean return per opportunity")
    fig.supxlabel("training steps (millions of simulated days)", color=C["muted"], size=m["base"])
    heading(fig, m, "PPO learns to top-performer level; DQN levels off below it",
            "Validation return (300 customers) during training; line = mean of 5 seeds, band = min–max. "
            "Y-axis starts at −0.3 (untrained agents start lower).")
    fig.subplots_adjust(wspace=0.28, left=0.08, right=0.95, top=0.82, bottom=0.14)
    return save(fig, "fig3_learning_curves", mode)


# --- 4: E1 win rates ---------------------------------------------------------------------

def fig_e1(mode, df):
    m = setup(mode)
    series = [("R1 typical rep", "Typical rep", C["typ"]), ("R2 sequence-follower", "Sequence-follower", C["seq"]),
              ("R3 tuned here", "Top performer", C["top"]), ("PPO specialist", "PPO", C["ppo"]),
              ("DQN specialist", "DQN", C["dqn"])]
    fig, ax = plt.subplots(figsize=m["size"] if mode == "screen" else (7.2, 3.8))
    w = 0.16
    for i, (pol, label, color) in enumerate(series):
        for j, ind in enumerate(INDUSTRIES):
            r = row(df, "E1", ind, pol)
            x = j + (i - 2) * (w + 0.012)
            ax.bar(x, r["win_rate"], w, color=color, label=label if j == 0 else None, zorder=2)
            ax.plot([x, x], [r["win_rate_lo"], r["win_rate_hi"]], color=C["ink"], lw=0.9, zorder=3)
            ax.text(x, r["win_rate_hi"] + 0.008, pct(r["win_rate"]), ha="center", va="bottom",
                    size=m["base"] * 0.78, color=C["ink"])
    ax.set_xticks(range(3), [NAME[i] for i in INDUSTRIES])
    ax.tick_params(axis="x", length=0, labelsize=m["base"], labelcolor=C["ink"])
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax.set_ylabel("deals won")
    ax.set_ylim(0, 0.6)
    ygrid(ax)
    ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, 1.02), handlelength=1.2, columnspacing=1.4)
    heading(fig, m, "PPO ties the top performer and wins 4–8× more deals than a typical rep",
            "Test customers (2,000 per industry). Whiskers: 95% CI over customers × 5 training seeds.")
    return save(fig, "fig4_e1_win_rates", mode)


# --- 5: E2 transfer ----------------------------------------------------------------------

def fig_e2(mode, df):
    m = setup(mode)
    e2 = df[(df["section"] == "E2") & (df["algo"] == "PPO")].copy()
    order = [("I1_bank", "I2_olist"), ("I1_bank", "I3_saas"), ("I2_olist", "I3_saas"),
             ("I3_saas", "I2_olist"), ("I2_olist", "I1_bank"), ("I3_saas", "I1_bank")]
    fig, ax = plt.subplots(figsize=m["size"] if mode == "screen" else (7.2, 3.4))
    for k, (s, t) in enumerate(order):
        r = e2[(e2["source"] == s) & (e2["target"] == t)].iloc[0]
        here_rule = row(df, "E1", t, "R3 tuned here")["return"]
        here_ppo = row(df, "E1", t, "PPO specialist")["return"]
        y = -k
        sig = r["gap_lo"] > 0 or r["gap_hi"] < 0
        ax.plot([r["gap_lo"], r["gap_hi"]], [y, y], color=C["ppo"], lw=2, solid_capstyle="round")
        ax.scatter([r["gap"]], [y], s=m["base"] * 6, color=C["ppo"] if sig else "white",
                   edgecolor=C["ppo"], lw=1.6, zorder=3)
        ax.text(0.103, y, f"rule loses {r['rule_loss'] / here_rule:.0%}, PPO loses "
                          f"{max(r['rl_loss'], 0) / here_ppo:.0%}" + ("  *" if sig else ""),
                size=m["base"] * 0.85, color=C["ink"], va="center")
    ax.axvline(0, color=C["rule"], lw=1)
    ax.set_yticks([-k for k in range(len(order))], [f"{SHORT[s]} → {SHORT[t]}" for s, t in order])
    ax.tick_params(axis="y", length=0, labelcolor=C["ink"], labelsize=m["base"])
    ax.spines["left"].set_visible(False)
    ax.set_xlim(-0.1, 0.1)
    ax.set_xlabel("rule's transfer loss − PPO's transfer loss (return)     ← PPO loses more  |  PPO loses less →")
    ax.axhspan(-1.5, 0.5, color=C["grid"], alpha=0.45, lw=0)
    fig.subplots_adjust(left=0.16, right=0.78, top=0.84)
    ax.text(-0.098, 0.25, "primary pairs", size=m["base"] * 0.8, color=C["muted"], va="center")
    heading(fig, m, "Moved to a new industry, neither the rule nor PPO breaks",
            "Test customers. Loss = (re-tuned / retrained there) − (moved unchanged). Bars: 95% CI; filled dot and * "
            "= CI excludes 0. "
            "DQN (not shown) loses more than the rule in 5 of 6 pairs.")
    return save(fig, "fig5_e2_transfer", mode)


# --- 6: E3 generalist and the unseen market ----------------------------------------------

def fig_e3(mode, df):
    m = setup(mode)
    series = [("PPO generalist", "PPO generalist (one agent, never told the industry)", C["ppo"], "o", True),
              ("PPO specialist", "PPO specialist (trained on that industry)", C["ppo"], "s", True),
              ("R3 tuned here", "Rule tuned on that industry", C["top"], "D", True)]
    targets = (*INDUSTRIES, "I4_trucks")
    fig, ax = plt.subplots(figsize=m["size"] if mode == "screen" else (7.2, 3.8))
    for k, t in enumerate(targets):
        for i, (pol, _, color, marker, filled) in enumerate(series):
            r = row(df, "E3", t, pol)
            y = -k * 4 - i
            ax.plot([r["return_diff_lo"], r["return_diff_hi"]], [y, y], color=color, lw=1.8)
            ax.scatter([r["return_diff"]], [y], s=m["base"] * 6, marker=marker, color=color if filled else "white",
                       edgecolor=color, lw=1.6, zorder=3)
        if t == "I4_trucks":
            ax.axhspan(-k * 4 - 2.7, -k * 4 + 0.7, color=C["grid"], alpha=0.45, lw=0)
    ax.axvline(0, color=C["top"], lw=1.2, ls=(0, (4, 3)))
    ax.text(0.001, 1.0, " one rule for all industries", size=m["base"] * 0.85, color=C["muted"], va="bottom")
    ax.set_yticks([-k * 4 - 1 for k in range(len(targets))], [NAME[t] for t in targets])
    ax.tick_params(axis="y", length=0, labelcolor=C["ink"], labelsize=m["base"])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("return compared with one rule tuned on all three industries")
    ax.set_ylim(-len(targets) * 4 + 1, 1.8)
    handles = [Line2D([], [], marker=mk, ls="-", color=c, markerfacecolor=c if f else "white", label=lab,
                      markersize=m["base"] * 0.75, lw=1.8) for _, lab, c, mk, f in series]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0, -0.16), ncol=1)
    fig.subplots_adjust(left=0.24, right=0.97, top=0.86)
    heading(fig, m, "One agent for every industry, including one it never saw",
            "Test customers, difference vs one rule for all, 95% CI. Truck returns include deal size "
            "(different scale).")
    return save(fig, "fig6_e3_generalist", mode)


# --- 7: E4 headroom ----------------------------------------------------------------------

def fig_e4(mode):
    m = setup(mode)
    e4 = pd.read_csv(V5 / "e4_headroom.csv")
    fig, ax = plt.subplots(figsize=m["size"] if mode == "screen" else (7.2, 3.4))
    w = 0.24
    spec = [("R3 top performer", "Top-performer rule", C["top"], None),
            ("PPO normal", "PPO (sees the CRM)", C["ppo"], None),
            ("PPO privileged", "PPO that also sees hidden traits", "white", "////")]
    for i, (pol, label, color, hatch) in enumerate(spec):
        for j, ind in enumerate(INDUSTRIES):
            r = e4[(e4["industry"] == ind) & (e4["policy"] == pol)].iloc[0]
            x = j + (i - 1) * (w + 0.02)
            ax.bar(x, r["return"], w, color=color, edgecolor=C["ppo"] if hatch else color, hatch=hatch, lw=1.2,
                   label=label if j == 0 else None, zorder=2)
            note = f"{r['return']:.2f}"
            if isinstance(r["vs R3"], str):
                diff = re.search(r"\(([+-]\d+%)\)", r["vs R3"]).group(1)
                lo, hi = map(float, re.search(r"\[([^,]+), ([^\]]+)\]", r["vs R3"]).groups())
                note += f"\n{diff}" + ("" if (lo > 0 or hi < 0) else " n.s.")
            ax.text(x, r["return"] + 0.008, note, ha="center", va="bottom", size=m["base"] * 0.78, color=C["ink"])
    ax.set_xticks(range(3), [NAME[i] for i in INDUSTRIES])
    ax.tick_params(axis="x", length=0, labelsize=m["base"], labelcolor=C["ink"])
    ax.set_ylabel("mean return per opportunity")
    ax.set_ylim(0, 0.68)
    ygrid(ax)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, 1.02))
    heading(fig, m, "The room above the best rule needs information the CRM doesn't have",
            "Validation customers, 2 training seeds. % = difference vs the rule; n.s. = 95% CI includes 0.")
    return save(fig, "fig7_e4_headroom", mode)


# --- 8: one deal, day by day -------------------------------------------------------------

def fig_timeline(mode, industry="I1_bank", idx=12):
    from app.demo_core import customers_for, load_ai, outcome, play, rep_policy
    from crm_rl.customer import CALL, EMAIL, QUOTE, Reply
    m = setup(mode)
    customer = customers_for(industry)[idx]
    sides = [("AI (generalist PPO)", C["ppo"], play(industry, load_ai("Generalist", industry), customer)),
             ("Typical rep", C["typ"], play(industry, rep_policy("Typical rep", industry), customer))]
    last = max(r["days"] for *_, r in sides)
    fig, (ax, ax2) = plt.subplots(2, 1, figsize=m["size"] if mode == "screen" else (7.2, 4.2), sharex=True,
                                  gridspec_kw={"height_ratios": [1.25, 1], "hspace": 0.12})
    marks = {CALL: ("o", "call"), EMAIL: ("s", "e-mail"), QUOTE: ("D", "quote")}
    events = {Reply.POSITIVE: "+", Reply.PUSHBACK: "!", Reply.NO_ANSWER: "·", Reply.NEGATIVE: "–"}
    for lane, (name, color, res) in enumerate(sides):
        y = 1 - lane
        ax.plot([1, res["days"]], [y, y], color=C["line"], lw=1.5, zorder=1)
        prev_follow = 0
        for d, s in enumerate(res["log"], start=1):
            if s["followup_days_left"] > max(prev_follow - 1, 0):
                n = s["followup_days_left"]
                ax.plot([d + 0.4, d + n], [y, y], color=color, lw=3, alpha=0.35, zorder=2,
                        solid_capstyle="round")
                ax.text(d + n / 2, y - 0.27, f"asked to talk again in {n} days: waits",
                        ha="center", va="top", size=m["base"] * 0.68, color=C["muted"])
            prev_follow = s["followup_days_left"]
            if s["action"] in marks:
                mk, _ = marks[s["action"]]
                ax.scatter([d], [y], marker=mk, s=m["base"] * 7, color=color, edgecolor=C["ink"], lw=0.5, zorder=3)
                if s["reply"] in events:
                    ax.text(d, y + 0.2, events[s["reply"]], ha="center", size=m["base"] * 0.95, color=C["muted"])
                if s["quote_requested"] and s["action"] != QUOTE:
                    ax.text(d, y - 0.27, "asks for\nquote", ha="center", va="top", size=m["base"] * 0.68,
                            color=C["muted"])
        status, text = outcome(industry, res)
        ax.text(res["days"] + 0.6, y, f"{status.upper()}: {text}", va="center", size=m["base"] * 0.88,
                color=C["won"] if status == "won" else C["lost"], weight="bold")
        ax2.plot(range(1, res["days"] + 1), [s["engagement"] for s in res["log"]], color=color, lw=2.2, label=name)
    ax.set_yticks([1, 0], [n for n, *_ in sides])
    ax.tick_params(axis="y", length=0, labelcolor=C["ink"], labelsize=m["base"])
    ax.set_ylim(-0.75, 1.55)
    ax.spines["left"].set_visible(False), ax.spines["bottom"].set_visible(False)
    ax.tick_params(axis="x", length=0)
    handles = [Line2D([], [], marker=mk, ls="", color=C["muted"], label=lab, markersize=m["base"] * 0.7)
               for mk, lab in marks.values()]
    handles.append(Line2D([], [], ls="", label="reply:  + positive   – not now   · no answer   ! too often"))
    ax.legend(handles=handles, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.22), handletextpad=0.3)
    ax2.set_ylabel("engagement"), ax2.set_ylim(0, 1)
    ax2.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    ax2.set_xlabel("day"), ax2.set_xlim(0.3, last + 9)
    fig.subplots_adjust(left=0.17, right=0.97, top=0.8)
    ygrid(ax2)
    heading(fig, m, "One customer, two reps",
            f"{NAME[industry]}, test customer #{idx} (a hand-picked example). Same customer and hidden traits; "
            "one story, not evidence.")
    return save(fig, "fig8_one_deal", mode)


# --- main --------------------------------------------------------------------------------

def main():
    want = set(sys.argv[1:]) or {"simulator", "calibration", "curves", "e1", "e2", "e3", "e4", "timeline"}
    df = summary()
    refs = curve_refs() if "curves" in want else None
    for mode in MODES:
        made = []
        if "simulator" in want:
            made.append(fig_simulator(mode))
        if "calibration" in want:
            made.append(fig_calibration(mode))
        if "curves" in want:
            made.append(fig_curves(mode, refs))
        if "e1" in want:
            made.append(fig_e1(mode, df))
        if "e2" in want:
            made.append(fig_e2(mode, df))
        if "e3" in want:
            made.append(fig_e3(mode, df))
        if "e4" in want:
            made.append(fig_e4(mode))
        if "timeline" in want:
            made.append(fig_timeline(mode))
        for p in made:
            print(p.relative_to(ROOT))


if __name__ == "__main__":
    main()
