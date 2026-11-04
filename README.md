# Cadence: a next-step coach for sales reps, learned by reinforcement learning

A small prototype for MECE 689 (Reinforcement Learning) and a company demo.
Each day of a sales opportunity, an RL agent suggests one move: **call,
e-mail, send a quote, or wait**. It is meant as a guidance tool for new and
intermediate reps. We compare it with evidence-based models of how real reps
follow up, and with a carefully tuned "top performer" rule. The comparison
runs in three industries whose simulated customers are calibrated to public
data, plus a fourth industry the agent never saw.

## Headline results

One-time test on 2,000 fresh simulated customers per industry. All numbers
are the share of deals won, with 95% CIs in [`results/test_v5/REPORT.md`](results/test_v5/REPORT.md).

| Industry (calibrated to) | Typical rep | Top-performer rule | AI (one generalist agent) |
|---|---|---|---|
| Retail bank (UCI Bank Marketing) | 11.5% | 49.4% | 48.3% |
| Marketplace onboarding (Olist) | 5.5% | 40.4% | 43.7% |
| B2B SaaS (Ebsta × Pavilion benchmarks) | 9.0% | 43.6% | 45.8% |
| **Truck sales, never seen in training** | 3.4% | 31.3% (tuned on trucks) | 30.9% |

- **Reaches top-performer level without hand-written rules.** PPO trained
  on one industry, only from rewards, ties the rule tuned on that industry
  (return difference +0.000 to +0.005, CIs include zero). The AI wins **4–8×
  more deals than a typical rep** in the three calibrated industries, and 9×
  on trucks.
- **One agent works across industries.** A single PPO trained on a mix of
  industries, never told which one it is in, matches the industry
  specialists. On the unseen truck market it does as well as an agent trained
  there.
- **What it does not show.** RL does not clearly *beat* a well-tuned fixed
  playbook, in its own industry or after moving to a new one. The playbook
  loses only 1–8% when moved. There is 11–16% of headroom, but only for an
  agent that can see customer traits a CRM doesn't record.
- **DQN** is consistently weaker than PPO and transfers poorly.

Every result, each with the expected outcome written down *before* the run,
and the honest limitations are in [`docs/FINDINGS.md`](docs/FINDINGS.md).

## How this was built

The code, experiments and documentation were produced with an AI coding
assistant (Claude); its commits carry a `Co-Authored-By` line. I set the goals,
read the results at each step, and decided every change of direction, from
the first rule-based baseline to the switch to real-data industries. The
decisions and what I learned from each are in [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md).

## How it works

- **Simulator.** One episode is one opportunity and one step is one day
  ([`crm_rl/customer.py`](crm_rl/customer.py), [`crm_rl/env.py`](crm_rl/env.py)).
  - **Hidden traits:** interest, tolerance for contact, preferred channel,
    when the customer is ready to buy, and whether the deal will die anyway.
  - **What the agent sees:** only what a CRM shows: replies, engagement,
    contact history, requested follow-up dates, quote requests.
  - **Rules:** no call without phone permission, and no quote before the
    customer asks.
- **Industries from public data.** Each industry is the same simulator with a
  few dials fitted by *simulated moments*: imitate how the reps behind the
  data worked, then adjust dials until simulated statistics match the real
  ones ([`calibration/`](calibration/), [`crm_rl/industries.py`](crm_rl/industries.py)).
  Every number cites a source in [`calibration/targets.yaml`](calibration/targets.yaml)
  or is labeled an assumption. The sources were checked against their originals
  ([`docs/SOURCE_CHECK.md`](docs/SOURCE_CHECK.md)).
- **Baselines** ([`crm_rl/reps.py`](crm_rl/reps.py), [`crm_rl/policies.py`](crm_rl/policies.py)):
  - **Random.**
  - **Typical rep:** slow first contact, gives up after 1–3 tries (HBR 2011,
    Velocify 2015).
  - **Sequence-follower:** a fixed 6–10 touch cadence.
  - **Top performer:** a rule tuned per industry on validation customers.
- **Agents.** Masked PPO (sb3-contrib) and masked DQN (Stable-Baselines3),
  with 5 training seeds each ([`crm_rl/agents.py`](crm_rl/agents.py)).
- **Protocol.**
  - Separate customer seeds for training, validation, calibration and test
    ([`crm_rl/splits.py`](crm_rl/splits.py)).
  - All tuning is done on validation customers.
  - The test customers were opened once, by a script committed before the run.

## Setup

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest
```

The tests take about 15 seconds. The calibration tests that compare against
raw data are skipped until the data is downloaded (see below).

## Demo

```bash
.venv/bin/streamlit run app/demo.py
```

- **Watch a deal.** Pick an industry, a rep to compare with, and a customer.
  Step through the deal day by day; the AI's confidence in each option is
  shown every day.
- **Coach mode.** You are the rep, with the AI's suggestion on or off. At the
  end you see the AI's result on the same customer and the customer's hidden
  traits.
- **Results.** The test results as charts, with 95% CIs.

## Reproduce

**1. Data.** Download the raw datasets into `data/raw/`, which is not
committed. URLs, licenses and SHA-256 hashes are listed in
[`data/SOURCES.md`](data/SOURCES.md). The Olist data is CC BY-NC-SA 4.0
(non-commercial).

**2. Calibration and sanity checks** (minutes):

```bash
.venv/bin/python calibration/compute_targets.py        # data -> calibration/targets.yaml
.venv/bin/python calibration/calibrate.py --report-only # fit of the industries in crm_rl/industries.py
.venv/bin/python calibration/calibrate.py              # re-run the dial search (~4 min)
.venv/bin/python scripts/v5_gate.py                    # tune the top performer per industry; baseline gate
.venv/bin/python scripts/v5_sensitivity.py             # ±50% on unsourced settings
```

**3. Training** (about 1M steps each; roughly 2 min per PPO run and 4 min per
DQN run on one core):

```bash
.venv/bin/python scripts/v5_train_all.py --stage tune --workers 12   # 72 runs
.venv/bin/python scripts/v5_train_all.py --stage e4 --workers 6      # privileged PPO (headroom)
.venv/bin/python scripts/v5_choose.py                                # pick settings per industry
.venv/bin/python scripts/v5_train_all.py --stage final --workers 12  # 5 seeds x 2 algorithms x 3 industries
.venv/bin/python scripts/v5_train_all.py --stage e3 --workers 10     # generalist on the mix (3M steps)
```

**4. Reports on validation customers:**

```bash
.venv/bin/python scripts/v5_e4_report.py       # E4 headroom
.venv/bin/python scripts/v5_e1_e2_report.py    # E1 per industry, E2 transfer
.venv/bin/python scripts/v5_e3_report.py       # E3 generalist and the truck holdout
```

**Figures:** `.venv/bin/python scripts/v5_figures.py` (about 10 s; PDF for the paper, PNG for viewing).

**5. The one-time test.** It has already been run, and the script refuses to
run a second time.

```bash
.venv/bin/python scripts/v5_final_test.py --list      # what it evaluates
.venv/bin/python scripts/v5_final_test.py --dry-run   # same pipeline on validation customers
.venv/bin/python scripts/v5_final_test.py             # opens the test customers (once)
```

## Layout

| Path | What it is |
|---|---|
| `crm_rl/config.py` | Every simulator rule and reward term, as named numbers |
| `crm_rl/customer.py`, `crm_rl/env.py` | Simulated customer and Gymnasium environment (plus the mixed-industry env) |
| `crm_rl/industries.py` | The three calibrated industries and the truck holdout, with sources |
| `crm_rl/reps.py`, `crm_rl/policies.py` | Typical rep, sequence-follower, random, top-performer rule |
| `crm_rl/agents.py`, `crm_rl/hparams.py` | Masked PPO / DQN, privileged view for E4, hyperparameter grid |
| `crm_rl/splits.py` | Train / validation / calibration / test customer seeds |
| `crm_rl/report.py`, `crm_rl/stats.py` | Bootstrap confidence intervals (customers × training seeds) |
| `calibration/` | Targets from data, replay policies, calibration search and fit report |
| `scripts/v5_*.py`, `scripts/train.py` | Gate, training, reports and the one-time test for v5 |
| `app/demo.py`, `app/demo_core.py`, `.streamlit/` | The demo, its testable logic, and its theme |
| `results/v5/`, `results/test_v5/` | Trained models, validation reports and test results |
| `results/figures/` | Figures as PDF and PNG, from `scripts/v5_figures.py` |
| `docs/` | Findings, plan, research brief, source check |
| `data/SOURCES.md` | Where each dataset comes from (raw files not committed) |

## Earlier versions

v1–v3 used one truck-sales market, comparing RL only with the tuned rule.
- **v3** is the earlier headline: RL ties the tuned salesperson, and adapts
  after a market shift when retrained. Its code paths, results and scripts
  are still here: `crm_rl/markets.py`, `scripts/check_simulator.py`,
  `run_experiments.py`, `final_test.py`, `plot_curves.py`, and `results/`
  outside `v5/`.
- **v4** added priced quotes and a decision date. It was stopped at the
  headroom check (no room for RL) and is kept on the git branch `sim-v4`.

The path from v1 to v5 and why each change was made is in
[`docs/FINDINGS.md`](docs/FINDINGS.md).
