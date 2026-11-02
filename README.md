# CRM Sales Actions with Reinforcement Learning

A small prototype for MECE 689 (Reinforcement Learning) and a company demo:
can an RL agent learn a sensible sequence of sales actions (call, email, send
quote, wait) for a CRM opportunity, compared with a tuned rule-based
salesperson, on simulated truck-sales customers?

**Short answer (held-out test customers, 95% CIs):** PPO and DQN learn from
scratch to tie a carefully tuned salesperson in the main market, using fewer
actions and drawing fewer "you're contacting me too often" replies. When
customer behavior shifts, the old rules lose about half their value, and PPO
retrained with no human tuning matches a hand-re-tuned salesperson. Details and
honest limitations: [`docs/FINDINGS.md`](docs/FINDINGS.md).

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

## Layout

| Path | What it is |
|---|---|
| `crm_rl/config.py` | Every simulator rule and reward term, as named numbers |
| `crm_rl/customer.py` | Simulated customer (hidden traits, replies, annoyance, quotes) |
| `crm_rl/env.py` | Gymnasium environment: one episode = one opportunity, one step = one day |
| `crm_rl/markets.py` | Market A (main) and market B (shifted) |
| `crm_rl/splits.py` | Separate customer seeds for train / validation / test |
| `crm_rl/policies.py` | Random, daily spam, and the tunable rule-based salesperson |
| `crm_rl/agents.py` | Masked PPO (sb3-contrib) and masked DQN (Stable-Baselines3) |
| `crm_rl/report.py` | Bootstrap 95% confidence intervals (customers and seeds) |
| `scripts/check_simulator.py` | Tune the salesperson on validation + simulator sanity gate |
| `scripts/headroom_check.py` | Upper bound from a salesperson who can see hidden traits |
| `scripts/run_experiments.py` | Hyperparameter search and 5-seed final training |
| `scripts/final_test.py` | One-time evaluation on test customers |
| `scripts/plot_curves.py` | Learning curves figure |
| `app/demo.py`, `app/demo_core.py` | Streamlit demo (Watch, Coach, Results); logic kept testable |

## Reproduce

```bash
.venv/bin/python scripts/check_simulator.py                 # tune salesperson, gate (market A)
.venv/bin/python scripts/check_simulator.py --market B      # same for market B
.venv/bin/python scripts/run_experiments.py --stage tune    # RL hyperparameter search
.venv/bin/python scripts/run_experiments.py --stage final   # 5 seeds per algorithm
.venv/bin/python scripts/run_experiments.py --stage final --market B
.venv/bin/python scripts/plot_curves.py
.venv/bin/python scripts/final_test.py                      # opens test customers (once)
```

## Demo

```bash
.venv/bin/streamlit run app/demo.py
```

Three tabs (v5):
- **Watch a deal:** pick an industry (bank, marketplace onboarding, B2B SaaS,
  or trucks, which the AI never saw), a rep to compare with (typical rep,
  sequence-follower, top performer) and a customer. Step through the deal day
  by day; the AI's confidence in each option is shown every day.
- **Coach: you are the rep:** play a customer yourself, with the AI's
  suggestion on or off. At the end, see the AI's result on the same customer
  and the customer's hidden traits.
- **Results:** win rates from the one-time v5 test, with 95% CIs.
