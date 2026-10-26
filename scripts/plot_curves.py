"""Learning curves for the 5 final seeds of each algorithm (validation subset).

Shows mean validation return across seeds with a min-max band, next to the
tuned salesperson and random scored on the same 300 validation customers.

Usage:
    .venv/bin/python scripts/plot_curves.py
"""
import json
import sys
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.customer import CALL, EMAIL                     # noqa: E402
from crm_rl.evaluate import evaluate, summarize              # noqa: E402
from crm_rl.hparams import FINAL_SEEDS                       # noqa: E402
from crm_rl.policies import RandomPolicy, RuleBasedSalesperson  # noqa: E402
from scripts.train import CURVE_CUSTOMERS                    # noqa: E402

RESULTS = ROOT / "results"
COLORS = {"ppo": "#2a78d6", "dqn": "#eb6834"}
LABELS = {"ppo": "PPO", "dqn": "DQN"}
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e6e5e0"


def tuned_salesperson():
    t = json.loads((RESULTS / "tuned_salesperson.json").read_text())
    first = CALL if t["first_channel"] == "call" else EMAIL
    return RuleBasedSalesperson(t["cadence_small"], t["cadence_big"], first,
                                pause_after_pushback=t["pause_after_pushback"])


def main():
    chosen = json.loads((RESULTS / "chosen_settings.json").read_text())
    sales = summarize(evaluate(tuned_salesperson(), CURVE_CUSTOMERS))["return"]
    rand = summarize(evaluate(RandomPolicy(), CURVE_CUSTOMERS))["return"]

    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=200)
    fig.patch.set_facecolor("white")
    rows = []
    for algo, setting in chosen.items():
        curves = [pd.read_csv(RESULTS / "runs" / f"{algo}_{setting}_s{s}" / "curve.csv")
                  .assign(seed=s) for s in FINAL_SEEDS]
        df = pd.concat(curves)
        g = df.groupby("timesteps")["return"]
        stats = pd.DataFrame({"mean": g.mean(), "min": g.min(), "max": g.max()}).reset_index()
        rows.append(stats.assign(algo=algo, setting=setting))
        x = stats["timesteps"] / 1e6
        ax.fill_between(x, stats["min"], stats["max"], color=COLORS[algo], alpha=0.15, lw=0)
        ax.plot(x, stats["mean"], color=COLORS[algo], lw=2, label=f"{LABELS[algo]} (mean of 5 seeds)")
        nudge = 9 if stats["mean"].iloc[-1] >= sales - 0.01 else -6   # keep clear of the dashed line
        ax.annotate(LABELS[algo], (x.iloc[-1], stats["mean"].iloc[-1]), xytext=(6, nudge),
                    textcoords="offset points", va="center", color=INK, fontsize=9)

    ax.axhline(sales, color=INK, lw=1.5, ls="--", label="Tuned salesperson")
    ax.axhline(rand, color=MUTED, lw=1.5, ls=":", label="Random valid action")
    ax.set_xlabel("Training steps (millions of simulated days)", color=INK)
    ax.set_ylabel("Mean return per opportunity", color=INK)
    ax.set_title("Validation return during training (300 validation customers)",
                 color=INK, fontsize=11, loc="left")
    ax.grid(axis="y", color=GRID, lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS / "learning_curves.png")
    pd.concat(rows).to_csv(RESULTS / "learning_curves.csv", index=False)
    print(f"salesperson {sales:.3f}, random {rand:.3f}; saved results/learning_curves.png")


if __name__ == "__main__":
    main()
