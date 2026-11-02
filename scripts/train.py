"""Train one agent (one algorithm, one setting, one seed).

During training the agent is scored on a fixed subset of validation customers
every `--eval-every` steps; the best checkpoint is kept. At the end the best
checkpoint is scored on all validation customers.

Usage:
    .venv/bin/python scripts/train.py --algo ppo --setting lr3e-4_ent0 --seed 0
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd
import torch
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.agents import AgentPolicy, PrivilegedWrapper, load_model, make_model  # noqa: E402
from crm_rl.industries import INDUSTRIES, make_config         # noqa: E402
from crm_rl.evaluate import evaluate, summarize               # noqa: E402
from crm_rl.hparams import GRID, TIMESTEPS                   # noqa: E402
from crm_rl.markets import MARKETS                            # noqa: E402
from crm_rl.splits import VALIDATION                          # noqa: E402

CURVE_CUSTOMERS = VALIDATION[:300]
MIX = "mix"   # --industry mix: E3 generalist, trained on all v5 industries at once


def score(policy, customers, cfg, wrap=None) -> dict:
    """Summary metrics; for a mix (tuple of configs) each industry gets an equal
    share of the customers and the metrics are averaged over industries."""
    if not isinstance(cfg, tuple):
        return summarize(evaluate(policy, customers, cfg, wrap))
    n = len(customers) // len(cfg)
    parts = [summarize(evaluate(policy, customers[i * n:(i + 1) * n], c, wrap)) for i, c in enumerate(cfg)]
    return pd.DataFrame(parts).mean().to_dict()


class ValidationCheckpoint(BaseCallback):
    def __init__(self, algo, out_dir: Path, every: int, history: int = 1, cfg=MARKETS["A"], wrap=None):
        super().__init__()
        self.algo, self.out_dir, self.every, self.history = algo, out_dir, every, history
        self.cfg, self.wrap = cfg, wrap
        self.next_eval, self.best, self.curve = 0, -float("inf"), []

    def _on_step(self):
        if self.num_timesteps >= self.next_eval:
            self.next_eval += self.every
            self._score()
        return True

    def _on_training_end(self):
        if self.curve[-1]["timesteps"] < self.num_timesteps:
            self._score()

    def _score(self):
        s = score(AgentPolicy(self.model, self.algo, self.history), CURVE_CUSTOMERS, self.cfg, self.wrap)
        self.curve.append({"timesteps": self.num_timesteps, **s})
        if s["return"] > self.best:
            self.best = s["return"]
            self.model.save(self.out_dir / "best_model")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["ppo", "dqn"], required=True)
    ap.add_argument("--setting", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--timesteps", type=int, default=TIMESTEPS)
    ap.add_argument("--eval-every", type=int, default=50_000)
    ap.add_argument("--market", choices=sorted(MARKETS), default="A")
    ap.add_argument("--industry", choices=(*INDUSTRIES, MIX), default=None,
                    help="v5 industry, or 'mix' for the E3 generalist; overrides --market")
    ap.add_argument("--privileged", action="store_true",
                    help="E4 only: the agent also sees the hidden traits")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/runs (market A) or results/market_<M>/runs")
    ap.add_argument("--override", type=json.loads, default={},
                    help='JSON dict of hyperparameters to change, for probes, e.g. \'{"gamma": 1.0}\'')
    args = ap.parse_args()

    torch.set_num_threads(1)
    if args.industry == MIX:
        cfg = tuple(make_config(i) for i in INDUSTRIES)
    else:
        cfg = make_config(args.industry) if args.industry else MARKETS[args.market]
    wrap = PrivilegedWrapper if args.privileged else None
    if args.industry:
        default = ROOT / "results" / "v5" / args.industry / "runs"
    else:
        default = ROOT / "results" / ("runs" if args.market == "A" else f"market_{args.market}/runs")
    out = (args.out or default) / f"{args.algo}_{args.setting}_s{args.seed}{'_privileged' if args.privileged else ''}"
    out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    hp = {**GRID[args.algo][args.setting], **args.override, "privileged": args.privileged}
    history = hp.get("history", 1)
    model = make_model(args.algo, hp, seed=args.seed, cfg=cfg)
    cb = ValidationCheckpoint(args.algo, out, args.eval_every, history, cfg, wrap)
    model.learn(args.timesteps, callback=cb)
    pd.DataFrame(cb.curve).to_csv(out / "curve.csv", index=False)

    best = AgentPolicy(load_model(args.algo, out / "best_model"), args.algo, history)
    if isinstance(cfg, tuple):
        by_industry = {i: summarize(evaluate(best, VALIDATION, c, wrap)) for i, c in zip(INDUSTRIES, cfg)}
        summary = pd.DataFrame(by_industry.values()).mean().to_dict()
    else:
        by_industry, summary = None, summarize(evaluate(best, VALIDATION, cfg, wrap))
    result = {"algo": args.algo, "setting": args.setting, "seed": args.seed, "market": args.market,
              "industry": args.industry, "privileged": args.privileged,
              "override": args.override,
              "timesteps": args.timesteps, "minutes": (time.time() - start) / 60,
              "validation": summary, "validation_by_industry": by_industry}
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, default=float))


if __name__ == "__main__":
    main()
