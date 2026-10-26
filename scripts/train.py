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

from crm_rl.agents import AgentPolicy, load_model, make_model  # noqa: E402
from crm_rl.evaluate import evaluate, summarize               # noqa: E402
from crm_rl.hparams import GRID, TIMESTEPS                   # noqa: E402
from crm_rl.markets import MARKETS                            # noqa: E402
from crm_rl.splits import VALIDATION                          # noqa: E402

CURVE_CUSTOMERS = VALIDATION[:300]


class ValidationCheckpoint(BaseCallback):
    def __init__(self, algo, out_dir: Path, every: int, history: int = 1, cfg=MARKETS["A"]):
        super().__init__()
        self.algo, self.out_dir, self.every, self.history = algo, out_dir, every, history
        self.cfg = cfg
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
        s = summarize(evaluate(AgentPolicy(self.model, self.algo, self.history), CURVE_CUSTOMERS, self.cfg))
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
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/runs (market A) or results/market_<M>/runs")
    ap.add_argument("--override", type=json.loads, default={},
                    help='JSON dict of hyperparameters to change, for probes, e.g. \'{"gamma": 1.0}\'')
    args = ap.parse_args()

    torch.set_num_threads(1)
    cfg = MARKETS[args.market]
    base = args.out or (ROOT / "results" / ("runs" if args.market == "A" else f"market_{args.market}/runs"))
    out = base / f"{args.algo}_{args.setting}_s{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    start = time.time()
    hp = {**GRID[args.algo][args.setting], **args.override}
    history = hp.get("history", 1)
    model = make_model(args.algo, hp, seed=args.seed, cfg=cfg)
    cb = ValidationCheckpoint(args.algo, out, args.eval_every, history, cfg)
    model.learn(args.timesteps, callback=cb)
    pd.DataFrame(cb.curve).to_csv(out / "curve.csv", index=False)

    best = load_model(args.algo, out / "best_model")
    summary = summarize(evaluate(AgentPolicy(best, args.algo, history), VALIDATION, cfg))
    result = {"algo": args.algo, "setting": args.setting, "seed": args.seed, "market": args.market,
              "override": args.override,
              "timesteps": args.timesteps, "minutes": (time.time() - start) / 60,
              "validation": summary}
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, default=float))


if __name__ == "__main__":
    main()
