# Findings

Short running log of results and honest limitations. Updated as the project goes.

## Status

- 2026-10-26: Simulator (Step 1) and Gymnasium environment (Step 2) written.
- 2026-10-26: Baselines and sanity gate (Step 3) passed on simulator v1.
- 2026-10-26: First RL round (Step 4) showed the v1 simulator left almost no
  room to beat a fixed rule. Simulator revised to v2 (more realistic customer
  variety) plus a bug fix; RL came close to but did not beat the salesperson,
  and an observability check showed why. Simulator v3 makes annoyance visible
  ("pushback" reply); gate passed; final 5 seeds trained (RL ties the
  salesperson); market-shift experiment trained. Step 4 done.
- 2026-10-26: Test customers opened once (Step 5).
- 2026-10-26: Streamlit demo (Step 6): `app/demo.py`. 56 tests pass.
- 2026-11-01: Simulator v4 tried (120 days, hidden decision date, priced
  quotes) on branch `sim-v4`. Gate passed, but the headroom check found no
  room above the tuned salesperson, so no RL was trained on v4.
- 2026-11-01: New direction (v5, `docs/RESEARCH_BRIEF.md`, `docs/PLAN.md`): the
  agent as a guidance tool for new and intermediate reps, evidence-based rep
  profiles and industries calibrated on public data. Sources checked in
  `docs/SOURCE_CHECK.md`; datasets recorded in `data/SOURCES.md`.
- 2026-11-02: v5 complete on validation (gate, E1–E4, sensitivity) and the v5 test
  customers opened once: PPO ties the top performer in every industry, transfers
  and generalizes as well as it, far above typical reps; does not clearly beat it.

## Simulator design decisions

- Observation: 20 numbers in [0, 1] (v3) (names in `crm_rl/env.py: OBS_NAMES`).
  Beyond the original brief it includes things a rep can see in the CRM:
  phone permission (the action rules depend on it), deal size, the channel of
  the last contact, contacts in the last 7 days, answer rate so far by call
  and by email, and the day count (so the 60-day deadline is visible).
- Reaching day 60 counts as a real loss (episode terminates), not a time-limit
  cutoff, because the deadline is part of the sales problem.
- Customers are generated from integer seeds in three non-overlapping ranges
  (`crm_rl/splits.py`): train 0–999,999; validation 1,000,000–1,000,999;
  test 2,000,000–2,001,999. Any customer can be replayed exactly, so every
  policy faces the same customers (paired comparison) and the demo can show
  them side by side.
- Invalid actions are blocked by masks for every policy (DQN applies the mask
  inside its Q-network, PPO uses sb3-contrib MaskablePPO); tests check none
  slip through.
- Every behavior rule and reward term is a named number in `crm_rl/config.py`.

## How the simulator evolved (all on validation customers, before any test use)

**v1 → Step 3 gate.**
1. *Action costs were too large.* First version: call 0.01, email 0.005,
   quote 0.01 (one truck = 0.1). Costs ate ~60% of the tuned salesperson's
   winnings. Lowered to 0.003 / 0.002 / 0.002 so costs act as a tie-breaker.
2. *Persistence made "mixed", per business input.* Pushing sometimes loses a
   deal and sometimes earns a follow-up meeting: an annoyed customer who
   answers often names a follow-up date (50%) instead of possibly walking
   away; an unanswered contact annoys half as much as a real conversation.
   The salesperson follows common practice: no answer on the phone → email;
   unread email → call again later; separate pace for big and small deals.
3. *Gate changed.* The brief expected random to be the worst policy. Here daily
   spam that ignores requested dates is worse than random, because random
   rests about a third of the days. We kept the simulator (not annoying the
   customer is the point) and gate on "tuned salesperson clearly beats both".

**v1 → v2 after the first RL round (headroom problem).**
First RL search on v1 (4 settings x 2 seeds x 1M steps per algorithm): PPO
0.169, DQN 0.170 vs tuned salesperson 0.178 validation return. Curves levelled
off by ~200k steps. A "cheating" salesperson that sees hidden traits reached
only 0.193: in v1 a fixed every-2-days rule was already near-optimal, so there
was nothing for learning to find. Those runs are kept in
`results/old_simulator_v1/` for the record.

Changes for v2, chosen with business input on what makes truck customers
differ (two of three proposed mechanisms were confirmed as realistic):
4. *Very different contact appetite:* patience range widened from 1.5–4 to
   0.8–6 (from "about weekly" to "near-daily is fine").
5. *Buying windows:* 35% of customers are not ready until day 10–35. Before
   then replies are lukewarm and they never ask for a quote; when they answer,
   60% say when they will be ready (shown as a follow-up date).
6. *Pushing past patience damages the relationship:* each unit of annoyance
   above patience on an answered contact costs 0.2 engagement. Without this,
   annoying a customer was nearly free (they named a date, the rep waited).
   Strengths 0.1 / 0.2 / 0.3 all gave similar headroom; 0.2 was used.

7. *Bug fix: waiting as asked is not neglect.* The "goes cold after 10 days
   without contact" clock kept running while the customer had asked us to
   wait (e.g. "talk to me after the 25th"), so respecting a request could
   lose the deal. Found while comparing agent and salesperson behavior; the
   clock now pauses while a follow-up date is pending.
8. *Observation scaling:* days since last contact is now scaled over 0–14
   days instead of 0–60, so a single day is a visible change for the network.

Headroom check after these changes (`scripts/headroom_check.py`): best
fixed-cadence rule 0.145; cheating rule 0.172 → **+0.026 (+18%)** available to
a policy that reads the customer well.

**v2 → v3: annoyance made visible (business decision).** The observability
check (below, Step 4) showed the contact-appetite variety was invisible: a
negative reply looked the same whether the customer was uninterested or
annoyed. Chosen fix, because reps really do hear the difference:
9. *New reply type "pushback"* ("busy, you're contacting me too often"),
   separate from "not interested". Annoyed customers who answer give it 60%
   of the time, calm ones 3% (a noisy signal, on purpose). Pushback does not
   carry the "not interested" engagement loss. The observation gains
   `reply_pushback` and `pushbacks_so_far` (20 numbers in total).
10. *The salesperson listens too:* after pushback it backs off for a tuned
   number of days (0, 1, 2, 3, 5 or 7), so RL must beat a rep who also
   reacts to the signal.

Simulator v3 on validation (432 salesperson settings tried):
- Ignoring pushback (daily contact): 0.123; **tuned salesperson: daily
  contact, back off 5 days after pushback: 0.135** — the visible signal is
  worth ~10% to a simple rule.
- Gate: tuned − random +0.318 [+0.297, +0.340] ✔; tuned − spam +0.572
  [+0.544, +0.601] ✔; spam − random −0.253 (info only).
- Cheating upper bound 0.154 → ~+0.019 (+14%) above the tuned salesperson.

## Step 3 baselines on simulator v2, before the bug fix (validation, 1,000 customers)

After the bug fix the tuned salesperson is "daily contact for all deals",
return 0.145 (gate: vs random +0.338 [+0.316, +0.361]; vs spam +0.574
[+0.545, +0.602]). The table below is from just before the fix and is kept
for the shape of the cadence trade-off.

Tuned over 10 x 10 cadences (small/big deals) x 2 starting channels.
Full table: `results/baselines_validation.csv`.

| Policy | Return | Win rate | Actions/deal | Walked away |
|---|---|---|---|---|
| Spam every day (ignores dates) | −0.428 | 13.4% | 42.0 | 40.6% |
| Random | −0.193 | 16.8% | 29.5 | 17.5% |
| Salesperson, every 5 days | 0.066 | 15.5% | 10.0 | 0.4% |
| Salesperson, every 3 days | 0.104 | 23.1% | 13.9 | 1.5% |
| Salesperson, daily | 0.137 | 31.1% | 21.7 | 10.5% |
| **Tuned: small deals every 3 days, big deals daily** | **0.138** | **29.0%** | **18.6** | **7.2%** |

Gate (95% paired bootstrap CI): tuned − random +0.331 [+0.310, +0.353] ✔;
tuned − spam +0.567 [+0.539, +0.594] ✔; spam − random −0.235 (info only).

## Step 4: RL training (corrected simulator v2)

Search: 6 settings per algorithm x 2 tuning seeds x 1M steps, same budget for
both; scored on all 1,000 validation customers. Masked PPO and masked DQN.

| Policy (validation) | Return | Win rate | Actions/deal |
|---|---|---|---|
| Cheating upper bound (sees hidden traits) | 0.172 | 36.9% | 20.5 |
| Tuned salesperson (daily) | 0.145 | 33.1% | 23.0 |
| PPO, best setting (lr 3e-4, entropy 0.01) | 0.141 ± 0.001 | 30.3% | 19.7 |
| DQN, best setting (lr 1e-4, explore 30%) | 0.135 ± 0.004 | 26.2% | 15.5 |

(± is spread across the 2 tuning seeds.)

Probes that did **not** clearly help (2 seeds each, validation only):
- no discounting (gamma 1.0) or gamma 0.999 instead of 0.99;
- reply-history counts in the observation (positive replies, negative
  replies, date requests so far): one PPO seed 0.143, the other 0.121;
  reverted to keep the environment simple.

More probes after the user chose to keep improving (2 seeds each, best
settings above, validation only). None clearly helps; all land at 0.12–0.145:

| Probe | PPO | DQN |
|---|---|---|
| Baseline settings | 0.140 / 0.142 | 0.131 / 0.139 |
| Memory: last 4 days in the observation | 0.126 / 0.127 | 0.122 / 0.133 |
| 3x longer training (3M steps) | 0.130 / 0.141 | 0.125 / 0.145 |
| Bigger network (128 x 128) | 0.125 / 0.120 | 0.116 / 0.125 |
| Reward shaping, strength 1 | 0.135 / 0.138 | 0.135 / 0.131 |
| Reward shaping, strength 3 | 0.135 / 0.137 | 0.143 / 0.128 |

Reward shaping is potential-based (Ng, Harada & Russell 1999) with
phi = deal value x engagement^2, training only; a test checks it telescopes
exactly, so it cannot change which policy is optimal. It removed PPO's
neglect losses (0–2% went cold) but did not raise return.

**Why the agents stop at the salesperson's level (observability check).**
Hand-written adaptive rules that use only visible signals (start daily, slow
down after a negative reply or a "get back to me" request, speed up after a
positive one) all do *worse* than plain daily contact: best 0.115 vs 0.145.
In this simulator a negative reply mostly signals low interest, not
annoyance, so backing off after one loses deals. The ~18% headroom exists only
for a policy that sees the hidden contact appetite; from what a rep can
observe, daily contact is close to the best available, and the agents found
roughly that on their own (from −0.09 at the start of training to ~0.14).

## Step 4 on simulator v3 (with pushback)

Search: same 6 x 2 settings per algorithm, 2 tuning seeds, 1M steps,
1,000 validation customers.

| Policy (validation) | Return | Win rate | Actions/deal |
|---|---|---|---|
| Cheating upper bound | 0.154 | 34.0% | 17.9 |
| **PPO**, lr 3e-4, entropy 0.01, rollout 1024 | **0.136 ± 0.002** | 29.5% | 19.8 |
| **Tuned salesperson** (daily, back off 5 days after pushback) | **0.135** | 31.2% | 21.0 |
| DQN, lr 1e-4, explore 10% | 0.130 ± 0.005 | 25.8% | 16.5 |
| Salesperson that ignores pushback | 0.123 | 31.0% | 23.4 |

Combined probe (2 seeds each, 3M steps): PPO 0.137 / 0.135, PPO + shaping
0.125 / 0.141, DQN 0.133 / 0.130, DQN + shaping 0.141 / 0.133.
Result: **RL ties the tuned salesperson**; neither algorithm clearly beats it,
and no training change tried moved it more than seed-to-seed noise (~±0.01).

## Step 4 final: 5 seeds per algorithm, market A (validation only)

Chosen settings from the v3 search, fresh seeds 0–4, 1M steps each.

| Policy (validation, 1,000 customers) | Return (mean ± sd over 5 seeds) | Win rate | Actions/deal |
|---|---|---|---|
| Tuned salesperson | 0.135 | 31.2% | 21.0 |
| PPO | 0.133 ± 0.007 | 28.2% | 18.6 |
| DQN | 0.128 ± 0.003 | 27.8% | 18.4 |

Learning curves: `results/learning_curves.png` (mean of 5 seeds, min–max
band, on 300 validation customers). Both agents go from random-level play
(about −0.2) to salesperson level within ~0.3M simulated days; PPO is
smoother and ends level with the salesperson, DQN slightly lower and noisier.

## Market-shift experiment (pre-registered 2026-10-26, before any run on market B)

Question for the business audience: when customer behavior changes, what
happens to each approach?

Market B, "digital-first fleet buyers" (`crm_rl/markets.py`), differs from
market A in: 80% prefer email (A: 50%); patience 0.5–3 (A: 0.8–6); phone
permission 25% new / 60% existing (A: 40% / 80%); 50% not ready yet (A: 35%).
Everything else is identical.

Protocol: (1) the market-A salesperson, unchanged; (2) a salesperson re-tuned
on market-B validation customers over the same 432 settings; (3) PPO and DQN
retrained on market B with the market-A hyperparameters (no re-tuning),
5 seeds each. Test customers of both markets are opened once, at the end.
Expectation written down beforehand: (1) falls behind; RL is roughly level
with (2).

Validation results (1,000 market-B customers; RL = mean ± sd over 5 seeds):

| Policy in market B | Return | Win rate | Actions/deal |
|---|---|---|---|
| Market-A salesperson, unchanged (daily, back off 5 days) | 0.021 | — | — |
| Salesperson re-tuned on B (small every 3 days, big every 2, call first, back off 3) | 0.066 | — | — |
| PPO retrained on B, market-A settings | 0.057 ± 0.003 | 13.5% | 11.6 |
| DQN retrained on B, market-A settings | 0.049 ± 0.007 | 10.7% | 9.5 |

Reading: when the market shifts, the old rules lose two thirds of their
value. RL retrained with no human tuning recovers most of the gap (PPO
+0.036 over the unchanged rules) but stays somewhat below a salesperson
hand-re-tuned over 432 settings (−0.009). The pre-registered expectation
held for (1); for RL vs (2) it held only partly ("somewhat below", not
"level"). Test customers not yet opened.

## Step 5: final test (opened once, 2026-10-26)

2,000 held-out test customers per market, never used for training, tuning
or simulator changes. RL rows pool 5 training seeds. Brackets are 95%
bootstrap CIs resampling both customers and training seeds; Δ is the paired
difference from the reference salesperson on the same customers. Full
tables (all metrics, all policies): `results/test/REPORT.md`; per-customer
data: `results/test/per_customer.csv`. Script: `scripts/final_test.py`
(refuses to run twice).

### Market A (reference: tuned salesperson)

| Metric | Tuned salesperson | PPO | Δ PPO | DQN | Δ DQN |
|---|---|---|---|---|---|
| Return | 0.116 | 0.113 | −0.003 [−0.011, +0.006] | 0.111 | −0.005 [−0.013, +0.003] |
| Win rate | 30.6% | 27.5% | −3.1 pts [−5.0, −1.2] | 27.0% | −3.6 pts [−5.5, −1.9] |
| Value per deal | 0.164 | 0.152 | −0.011 [−0.021, −0.002] | 0.153 | −0.011 [−0.019, −0.002] |
| Actions per deal | 21.1 | 18.5 | −2.6 [−3.9, −1.5] | 18.4 | −2.7 [−4.2, −1.2] |
| Days to close (won deals) | 32.7 | 33.4 | +0.7 [−0.6, +2.3] | 35.2 | +2.4 [+0.9, +3.8] |
| Preferred-channel rate | 58.6% | 48.6% | −10.0 pts [−15.6, −3.6] | 51.9% | −6.8 pts [−9.8, −3.4] |
| Contact before requested date | 0.0% | 0.0% | 0.0 | 0.2% | +0.2 pts [+0.1, +0.3] |
| Pushbacks per deal | 1.42 | 0.96 | −0.45 [−0.56, −0.35] | 1.16 | −0.25 [−0.39, −0.11] |

Random: return −0.204, win 16.0%. Daily spam: −0.448, win 12.3%.

### Market B (reference: salesperson re-tuned on B)

| Policy | Return | Δ vs re-tuned salesperson | Δ vs unchanged market-A salesperson | Win rate | Pushbacks/deal |
|---|---|---|---|---|---|
| Salesperson tuned on A, unchanged | 0.030 | −0.027 [−0.036, −0.018] | — | 11.6% | 2.61 |
| Salesperson re-tuned on B | 0.057 | — | +0.027 [+0.018, +0.036] | 15.8% | 1.81 |
| PPO (market-A settings, retrained) | 0.059 | +0.003 [−0.006, +0.011] | +0.030 [+0.021, +0.038] | 15.2% | 1.27 |
| DQN (market-A settings, retrained) | 0.042 | −0.014 [−0.023, −0.006] | +0.013 [+0.004, +0.021] | 10.5% | 1.15 |

### What the test says

1. **Market A: RL ties the tuned salesperson on return.** Both CIs for the
   difference include zero and are narrow (about ±0.01, i.e. ±8%). RL does
   not beat it.
2. **RL gets there differently.** It wins ~3 points fewer deals but uses
   ~2.6 fewer actions per deal and draws 18–32% fewer pushbacks: a more
   restrained style that ends at the same value. It never (PPO) or almost
   never (DQN, 0.2%) contacts before a requested follow-up date, a rule
   nobody coded into it.
3. **RL uses the preferred channel less** than the salesperson (49–52% vs
   59%). The salesperson's "switch after no answer, otherwise best answer
   rate" rule is better at channel choice; this is the clearest gap.
4. **Market B: the shift hurts fixed rules; PPO adapts.** The unchanged
   market-A rules lose about half their return in the new market (0.030 vs
   0.057 for re-tuned rules). PPO retrained with no human tuning matches the
   hand-re-tuned salesperson (Δ +0.003, CI includes zero) and beats the
   unchanged rules by +0.030 [+0.021, +0.038]. DQN recovers about half the
   gap. The pre-registered expectation held for PPO on the test set (it was
   "somewhat below" on validation).
5. Validation and test agree on every ordering; absolute returns are lower
   on test in market A for all policies alike (a different sample of
   customers), so the paired differences are what matter.

## Step 6: demo

`app/demo.py` (Streamlit). Pick market A or B, PPO or DQN and a training
seed, and a test customer; both sides work the same opportunity and the page
shows the outcome, a day-by-day table of actions and customer reactions, and
engagement over time. A filter lists customers where the two end differently
(42 of the first 400 test customers in market A for PPO seed 0); a toggle
reveals the hidden traits. Note: both sides face the same
customer and the same hidden traits, but once their actions differ, the
customer's random reactions differ too, so a single customer is a story, not
evidence. The evidence is the 2,000-customer test above.

## Limitations

- All customers are simulated; behavior rules are plausible guesses informed
  by sales practice, not fitted to real CRM data.
- The simulator was revised twice after seeing results on validation
  customers (baselines, then a first RL round and a headroom check). This was
  done to make the problem realistic enough to be worth learning, not to make
  RL win; the revisions were judged by the cheating-rule headroom, not by RL
  scores. Test customers remain unopened. The risk that the simulator is
  shaped toward RL is still real and should be stated in the paper.
- The best fixed rules are close together (daily 0.137 vs tuned 0.138), so
  the salesperson baseline is not sensitive to its exact settings.

## Simulator v4 (2026-11-01): longer deals and priced quotes, stopped at the headroom check

The v4 code lives on git branch `sim-v4`; `main` stays on v3, so v3 results and
models reproduce here.

**Why.** After the v3 test, a check on validation customers showed the 60-day
cutoff ended ~58% of all opportunities (85% of losses), whatever either side
did. With the same v3 policies at 120 days: salesperson win rate 31% → 48%,
PPO 31% → 47%. A longer limit makes the numbers more realistic but moves both
sides together, so v4 also added decisions a fixed rule might handle badly.

**Changes** (all in `crm_rl/config.py`, tests in `tests/`, 61 pass):
- 120-day safety limit. Each customer has a hidden decision date (30–100 days
  after their buying window opens); after it they buy from a competitor. An
  answered contact mentions the date with chance 0.25, then it is visible.
- Quotes at list, 5% off or 10% off (6 actions). Hidden price sensitivity:
  price-driven buyers (more often new customers and larger fleets) win much
  more often with a discount; others barely react, so a discount gives margin
  away. A declining price-driven buyer may say "too expensive, can you do
  better?" and keep the quote request open.
- Salesperson gets matching price rules (discount by deal size, extra for new
  customers, after "too expensive", near a stated decision date), tuned in a
  second stage on validation customers (595 rules in total).
- Fresh test range for v4 (3,000,000–3,001,999); the v3 test range is not reused.

**Gate (validation, 1,000 customers): pass.** Tuned salesperson (contact
every 2 days for small deals, daily for big, call first, 3-day pause after
pushback; list price, 5% off for new customers, 10% after "too expensive"):
return 0.187, win 41.2%. Minus random +0.395 [+0.370, +0.420]; minus daily
spam +0.682 [+0.647, +0.717].

**Headroom check: no room.** Pre-agreed rule: train only if a salesperson
that sees hidden traits beats the tuned rule by about 25% or more.

| Cheating rule sees | Return | Win rate | vs tuned |
|---|---|---|---|
| (tuned salesperson, sees nothing hidden) | 0.187 | 41.2% | — |
| price sensitivity (picks best discount) | 0.184 | 41.8% | −2% |
| contact appetite, buying window, channel | 0.187 | 40.0% | +0% |
| both | 0.186 | 41.3% | −0% |

**Why.** The bottleneck is getting a customer engaged enough to ask for a
quote before their decision date, not the quote itself: the salesperson
sends 0.75 quotes per customer, 65% of won deals close on the first quote, and
a declined customer usually asks again later. Price only matters after the
request, and then persistence (re-quoting, discounting after "too
expensive") already recovers most price-driven buyers. Getting engaged is a
pacing problem that a well-tuned cadence already handles. Decision: no RL
training on v4; v3 remains the reported result. Code, data and script:
branch `sim-v4` (`results/baselines_validation.csv`,
`results/tuned_salesperson.json`, `scripts/headroom_check.py`).

**Lesson for the paper.** Adding realistic detail does not by itself create
room for learning. RL has an edge only when the best action depends on
information a fixed rule cannot use well; in single-opportunity follow-up,
a tuned cadence is close to optimal in every variant tried (v1–v4).

## v5 step 1: calibration targets (2026-11-01)

`calibration/compute_targets.py` turns the raw datasets plus the checked
publication numbers into `calibration/targets.yaml`. Each target has a value,
source, tier (A data / B paper / C vendor), tolerance, and a use: calibrate,
check, replay, rep_behavior or info. Rerunning gives a byte-identical file. The
script refuses to run if a raw file's SHA-256 differs from `data/SOURCES.md`.
Tests (`tests/test_calibration_targets.py`) check that every target is sourced
and tiered, that fitted targets have a tolerance, that nothing from the
do-not-use list appears, and that the file matches the raw data.

Tolerance rule, set before any calibration:
- Dataset shares: the larger of 3 standard errors and 10% of the value.
- Olist cycle quantiles: 25%.
- Tier B: 15%; tier C: 25%.

What the data says, in plain terms:
- **I1 bank (calls):** 11.7% of clients subscribed. 39% got exactly one call
  and 28% got two, so most reps tried once or twice. Conversion falls from 14.6%
  after one call to 3.9% after 11 or more. That curve is correlational, not
  proof of fatigue, so it is a check, not a fitted target. Clients contacted in
  an earlier campaign convert at 23% vs 9%: a visible "warm customer" signal.
- **I2 Olist (inbound leads):** 10.5% of leads became sellers. Wins come fast or
  very late: median 15 days, but 10% take over 163 days. 65% of all wins happen
  within 30 days (6.8% of leads), 82% within 90. Consequence: a single day limit
  cannot fit both industries, so each industry gets its own.
- **I3 SaaS (benchmarks only):** new business 18% in 91 days, expansion 45% in
  52 days. 67% of buyers prefer a rep-free experience; mapping that to
  "prefers e-mail" is an assumption.
- **E-mail (Hillstrom, randomized):** one marketing e-mail raised the 2-week
  visit rate from 10.6% to 15.1–18.3% (B2C retail, not B2B).

## v5 step 3: evidence-based rep profiles (2026-11-01)

`crm_rl/reps.py`; tests in `tests/test_reps.py` (72 tests pass). Each profile is
a population: every opportunity draws its own rep, seeded by the customer, so
the same customer always meets the same rep. Like every baseline, the reps see
only the observation.

- **R1 typical rep.**
  - First contact: same day for 37% of reps (HBR 2011); otherwise 1–5 days later
    (assumption, since the HBR breakdown was dropped).
  - Attempts: one channel only, giving up after 1 (50%, Velocify 2015), 2 or 3
    (25% each, assumption) attempts without a positive reply. A positive reply
    buys another round.
  - Gaps between attempts: 1–3 days (assumption).
- **R2 sequence-follower.**
  - Length: 6–10 touches (Velocify's 6; Bridge Group's 10.6).
  - Pattern: alternating call/e-mail with widening gaps (assumption), then stops.
- **Both:**
  - Quote when asked and wait for a requested follow-up date (assumption: the
    CRM reminds them).
  - Ignore pushback and never learn which channel works.

A test pitfall worth recording: checking "1 attempt in 50% of cases" only among
customers who never replied positively gave 59%. Reps who try more get more
replies, so they drop out of that group. The test now checks each rep's own
attempt budget.

**First look on the uncalibrated v3 (truck) simulator** (validation, 1,000
customers). This is an ordering check only, not a result:

| Policy | Return | Win rate | Actions/deal | Went cold |
|---|---|---|---|---|
| R0 random | −0.183 | 16.7% | 29.3 | 0% |
| R1 typical rep | 0.017 | 3.7% | 2.5 | 64% |
| R2 sequence-follower | 0.023 | 6.8% | 7.8 | 32% |
| R3 top performer | 0.135 | 31.2% | 21.0 | 0% |
| PPO (v3, seed 0) | 0.142 | 30.7% | 18.7 | 1% |

The expected ordering R0 < R1 < R2 < R3 holds on return. One caution for
step 4: in the v3 simulator a deal needs ~20 actions, so a rep who stops after
1–3 attempts almost never wins (3.7%). The bank data says otherwise: reps made
2.8 calls on average and still converted 11.7%. Calibration has to fix this, or
the agent would look far better against R1 than reality supports. This is why
R3 is always reported.

## v5 step 4: industries calibrated to data (2026-11-01)

**Method: simulated moments.**
- **Replay.** For each industry a "replay" policy imitates how the reps behind
  the data worked (`calibration/replay.py`):
  - I1 bank: calls only, with the number of calls drawn from the real
    distribution.
  - I2 Olist: the R2 cadence (assumption).
  - I3 SaaS: weekly follow-up until closed (assumption).
- **Search.** `calibration/calibrate.py` runs the replay policy on 2,000
  calibration customers (seeds 5,000,000+, separate from validation and test).
  It searches a few dials per industry, one at a time over a grid, three
  rounds, to bring the simulated statistics inside their tolerances.
- **Where it lives.** The chosen dials, and every fixed setting with its source,
  are in `crm_rl/industries.py`. The full table is in
  `calibration/fit_report.md`.
- **Tests.** `tests/test_industry_calibration.py` fails if any fitted target
  drifts outside tolerance (80 tests pass).

**Simulator additions (off by default, so the truck market is unchanged):**
- Separate answer-rate scaling for calls and e-mails.
- A not-ready customer can get in touch by themselves when ready (needed for
  Olist's late wins).
- Optionally, not-ready customers can't be lost to neglect.
- Every deal in v5 is worth 1, so return ≈ win rate minus small action costs.

**Fit (simulated vs. real, all inside tolerance unless noted):**
- **I1 bank:** conversion 9.1% vs 9.2% (not contacted before) and 23.2% vs
  23.1% (contacted before).
- **I2 Olist:** lead-to-win 10.8% vs 10.5%; won within 30 / 90 / 150 days 7.4 /
  8.3 / 9.5% vs 6.8 / 8.6 / 9.4%; days to win p25 / p75 / p90 7 / 43 / 156 vs
  5.9 / 55 / 163. **Known miss:** median 19 days vs 14.7 ± 3.7. It is set mostly
  by the assumed SDR cadence, not by any dial, and is allowed up to 1.5×
  tolerance.
- **I3 SaaS:** win rate 17.0% vs 18% (new) and 46.8% vs 45% (expansion); cycle
  91 vs 91 days (new) and 53 vs 52 (expansion).

**Things to state openly in the paper:**
1. **Bank answer rate.** Fitting Baylor's 28% answer rate (real-estate agents
   cold-calling strangers) made the bank's conversions unreachable: selling to
   9–23% of clients in under 3 calls needs most calls answered. So 28% is only
   compared for the bank, not fitted. The fitted bank answers 70% of calls; a
   bank calling its own clients is not a cold call.
2. **Bank conversion vs. number of calls does not match.** Real conversion falls
   from 14.6% (1 call) to 3.9% (11+); simulated conversion *rises* to 18% at
   6–10 calls, then 9% at 11+. The number of calls itself matches well (42% /
   27% / 12% one / two / three calls vs 39% / 28% / 12%). The real decline is
   most likely selection (reps keep calling hard clients), which our replay
   lacks, since it plans its calls without looking at the client. The data
   can't separate selection from fatigue, so the curve stays a check, not a
   target. Consequence: in the simulated bank, extra calls help more than the
   raw data suggests.
3. **SaaS deals die of "no decision".** The SaaS fit needed every deal to have
   a hidden day, spread evenly over 240 days, on which it dies unless closed
   (the dial ended at its maximum). Without it, a rep who follows up weekly
   wins too often and too slowly. The vendor data can't confirm this
   mechanism.
4. **Dials at the edge of their range.** The bank's "how warm a client must be
   to take the offer" (0.2, the minimum) and its starting engagement are high.
   In plain terms: the simulated bank customers are already warm, and the
   offer is made on the first good call. SaaS's no-decision dial is at its
   maximum. A dial at its limit means the simulator's structure, not just its
   numbers, is being stretched.
5. **Replay policies are assumptions.** Calibration fits each industry to the
   assumed rep behavior, so a different replay assumption would give different
   dials. Step 5's ±50% sensitivity check is meant to show whether conclusions
   survive.

## v5 step 5: expected results, written 2026-11-01 before running

**Gate (validation, 1,000 customers per industry; R3 tuned on validation):**
- **Expected:**
  - R0 random is worst in every industry: negative return, because its daily
    action costs outweigh its wins.
  - R1 < R2 < R3 on return in every industry.
  - R3 beats R1 with a 95% CI excluding zero everywhere.
  - The R1 → R3 gap is smallest in the bank: warm customers, offers on the
    first good call, so a rep who stops after 1–3 calls loses less there.
  - The gap is largest in Olist and SaaS, where wins need weeks of follow-up.
- **Gate rule:** R3 > R0 and R3 > R1 with CIs excluding zero in each industry.
  Otherwise the industry is not used for RL until fixed.

**E4 headroom (privileged PPO sees the hidden traits; normal PPO doesn't).**
Same PPO setting as v3's choice, 1M steps, 2 seeds, scored on validation:
- **Expected:**
  - Privileged PPO > R3 in every industry.
  - Headroom (privileged − R3) largest in SaaS, where the hidden no-decision
    date and buying windows matter most, and smallest in the bank.
  - Normal PPO lands between R3 and privileged PPO; close to R3 in at least
    one industry, as in v3.
- **How it's used:** for interpretation only. E1 runs regardless. If headroom
  is ~0 somewhere, a tie there is expected, and we report it as such rather
  than tuning the simulator again.

**Sensitivity (±50% on unsourced "assumption" parameters, baselines only for
now):** expected: the ordering R1 < R3 never flips. Some parameters (annoyance,
pushback) move R3's return by more than 10%.

## v5 step 5: results (2026-11-01)

**Gate: pass in all three industries** (`scripts/v5_gate.py`; validation, 1,000
customers; R3 re-tuned per industry over 84 rules).
- R3 tuned to: bank, contact daily, calls first, 3-day pause after pushback;
  Olist, every 3 days, calls first, 5-day pause; SaaS, every 2 days, e-mail
  first, 7-day pause.

| Industry | R0 random | R1 typical rep | R2 sequence | R3 top performer | R3 − R1 [95% CI] |
|---|---|---|---|---|---|
| I1 bank | 0.015 (30% won) | 0.129 (14%) | 0.273 (29%) | 0.470 (51%) | +0.341 [+0.310, +0.373] |
| I2 Olist | −0.589 (26%) | 0.051 (6%) | 0.098 (12%) | 0.373 (44%) | +0.322 [+0.290, +0.354] |
| I3 SaaS | −0.227 (28%) | 0.095 (10%) | 0.158 (17%) | 0.413 (46%) | +0.317 [+0.287, +0.348] |

R3 > R0, R3 > R1 and R3 > R2 with CIs excluding zero everywhere; R2 > R1
everywhere. Against the expectations written beforehand:
- Ordering R1 < R2 < R3: as expected.
- R0 negative everywhere: wrong for the bank (+0.015). Random wins 30% there,
  because bank customers are warm.
- Smallest R1 → R3 gap in the bank: wrong. The gaps are about equal
  (+0.32 to +0.34).

Caution for the paper: R3 wins 44–51% of opportunities, against 10–18% for the
reps in the real data. The simulator says a persistent rep wins 3–5× more
often than the reps who generated the data. Calibration only pins behavior
near how those reps worked, so this size of effect is an extrapolation, not
something the data shows.

**E4 headroom** (`scripts/v5_e4_report.py`, `results/v5/e4_headroom.csv`; PPO
v3 setting, 1M steps, seeds 100–101, validation, paired CIs vs R3):

| Industry | R3 | PPO normal | vs R3 | PPO privileged | vs R3 |
|---|---|---|---|---|---|
| I1 bank | 0.470 | 0.484 | +0.014 [−0.009, +0.037] (+3%) | 0.525 | +0.055 [+0.032, +0.079] (+12%) |
| I2 Olist | 0.373 | 0.371 | −0.002 [−0.027, +0.022] (−1%) | 0.428 | +0.055 [+0.030, +0.078] (+15%) |
| I3 SaaS | 0.413 | 0.424 | +0.011 [−0.008, +0.031] (+3%) | 0.458 | +0.045 [+0.027, +0.063] (+11%) |

- **There is real headroom** (+11% to +15%, CIs exclude zero), but only for
  an agent that sees the hidden traits. Expected largest in SaaS and smallest
  in the bank: wrong. Olist is largest, and SaaS and the bank are about equal.
- **Normal PPO ties R3 in all three industries.** Differences are within ±3%
  and every CI includes zero. Expected "close to R3 in at least one": it is
  close in all. Same pattern as v3: a tuned cadence rule is hard to beat on
  the industry it was tuned for.
- **Against realistic reps the gap is large:** normal PPO 0.37–0.48 vs R1
  0.05–0.13 and R2 0.10–0.27. That is the comparison the guidance-tool
  framing is about. It inherits the extrapolation caution above.
- The two bank privileged seeds give identical validation scores (0.525)
  although their learning curves differ. Both most likely converged to the
  same deterministic policy; to be re-checked with 5 seeds in E1.

**Sensitivity (±50% on 10 unsourced settings, baselines;
`scripts/v5_sensitivity.py`, `results/v5/sensitivity_baselines.csv`):**
- R3 > R1 in all 61 cases. R3 > R2 > R1 in 60 of 61; the exception is Olist
  with engagement growth halved, where R1 and R2 both score ~0.
- Magnitudes are fragile. Halving engagement growth or the weight of interest
  in replies cuts R3's return by 47–85%; annoyance per contact ±50% moves it by
  −26% to +20%.
- Little effect: pushback chance, walk-away rate, neglect loss rate (once a
  rep stops, the customer is lost either way), follow-up requests, channel
  preference, action costs (±4–9%).
- These perturbations are not re-calibrated, so the sizes overstate how much
  a re-calibrated simulator would move. Conclusion: orderings are robust;
  absolute returns are not.

**What this means for E1/E2:** expect PPO ≈ R3 within each industry, and
PPO ≫ R1/R2. The headline test is E2 (transfer): whether R3 tuned on one
industry loses more than PPO when both are moved unchanged.

## v5 step 6: E1 and E2 expected results, written 2026-11-01 before training

**Change before training:** the agent's "day" and "days until follow-up"
inputs now use one scale (240 days) in all three industries, instead of each
industry's own day limit. Otherwise day 30 would read as 0.5 in the bank but
0.17 in Olist, and transfer would be unfair to the agent. The truck market
keeps its old scale, so v3 models still load. E4 is rerun on the new scale.

**Protocol (same as v3):**
- **Tuning.** PPO and DQN each try the same 6 settings
  (`crm_rl/hparams.py`, unchanged), with 2 tuning seeds (100, 101) × 1M steps,
  per industry. The setting with the best mean validation return is chosen.
- **Final runs.** 5 fresh seeds (0–4) with the chosen setting.
- **Customers.** All numbers here are on validation customers. Test customers
  (seeds 4,000,000+) are opened once, in step 7.

**E1 (per industry), expected:**
- PPO and DQN ≈ R3 in every industry: within ±5%, CIs including zero, as in
  E4 and v3.
- Both far above R1 and R2: return at least 2× R2 in every industry.
- DQN ≤ PPO, as in v3.

**E2 (transfer).**
- **Primary:** train on I1 bank, evaluate unchanged on I2 Olist and I3 SaaS.
- **Secondary:** the full 3 × 3 matrix (every source → every target), since
  the models exist anyway.
- **Compared on each target industry:**
  - (a) R3 tuned on the source, moved unchanged
  - (b) RL trained on the source, moved unchanged
  - (c) R3 re-tuned on the target
  - (d) RL trained on the target
- **Headline quantity:** the transfer loss, (c) − (a) for the rule and
  (d) − (b) for RL, compared with a paired CI.
- **Expected:**
  - R3 moved from the bank loses clearly on Olist and SaaS. The bank rule
    contacts daily, which Olist's tuned rule (every 3 days) suggests is too
    pushy there: a loss of 10–30% of the re-tuned rule's return.
  - RL moved from the bank also loses. It saw only bank customers (warm,
    short campaigns), so there is no reason it adapts better. Our honest
    expectation: RL's transfer loss is **similar to the rule's**, not smaller.
  - If that's what we see, the headline "the learned agent adapts" is not
    supported by E2, and E3 (the generalist trained on a mix, if time) is the
    real test. The difference: re-training RL on a new industry needs no
    hand-tuning, while re-tuning the rule needs someone to search 84 rules on
    labeled outcomes.
  - If RL loses clearly less than R3, the headline is supported for that
    pair.

## v5 step 6: E1 and E2 results (validation, 2026-11-02)

**Tuning** (`scripts/v5_choose.py`; 78 runs including the E4 rerun, no errors):
- PPO picks the same setting as v3 in all three industries
  (lr 3e-4, entropy 0.01, rollout 1024).
- DQN picks lr 1e-4 with exploration 0.3 (bank), exploration 0.1 (Olist) and
  exploration 0.3 with γ 0.999 (SaaS).
- Final runs: 5 seeds per algorithm per industry (30 runs, no errors).

**E4 rerun on the common day scale** (`results/v5/e4_headroom.csv`). Privileged
PPO vs R3: bank +16%, Olist +16%, SaaS +11% (CIs exclude zero). Normal PPO vs
R3: +3%, +0%, +3% (CIs include zero). The bank's two privileged seeds now
differ (0.545 / 0.541), so the identical scores before were a coincidence.

**E1: agents vs the reps in their own industry** (`scripts/v5_e1_e2_report.py`,
`results/v5/e1_validation.csv`; 1,000 validation customers; CIs from the
two-level bootstrap over customers × 5 training seeds):

| Industry | R1 typical | R2 sequence | R3 top performer | PPO | PPO − R3 | DQN | DQN − R3 |
|---|---|---|---|---|---|---|---|
| I1 bank | 0.129 | 0.273 | 0.470 | 0.473 | +0.004 [−0.017, +0.025] | 0.436 | −0.033 [−0.059, −0.009] |
| I2 Olist | 0.051 | 0.098 | 0.373 | 0.358 | −0.015 [−0.040, +0.010] | 0.331 | −0.042 [−0.068, −0.017] |
| I3 SaaS | 0.095 | 0.158 | 0.413 | 0.412 | −0.000 [−0.020, +0.018] | 0.373 | −0.040 [−0.060, −0.019] |

Against the expectations written beforehand:
- **PPO ≈ R3 everywhere** (within ±4%, CIs include zero): as expected.
- **DQN** is 8–11% below R3, CIs excluding zero. "DQN ≤ PPO" as expected; it
  did not reach R3.
- **"At least 2× R2":** PPO is 3.7× R2 in Olist and 2.6× in SaaS, but only
  1.7× in the bank. Wrong for the bank.
- **Win rates:** PPO wins 51% / 43% / 46% of opportunities, against 14% / 6% /
  10% for R1. The gap to realistic reps is large; the extrapolation caution
  from step 5 applies.

**E2: transfer** (`results/v5/e2_validation.csv`). Loss = (re-tuned or
retrained on the target) − (moved unchanged from the source). The gap is the
rule's loss minus RL's loss: positive means RL lost less. The CI is a paired
bootstrap over customers and training seeds.

| Source → target | R3 loss | PPO loss | Gap (R3 − PPO) [95% CI] | DQN loss | Gap (R3 − DQN) [95% CI] |
|---|---|---|---|---|---|
| **bank → Olist** (primary) | 0.034 (9%) | 0.013 | +0.022 [−0.011, +0.055] | 0.442 | −0.407 [−0.658, −0.160] |
| **bank → SaaS** (primary) | 0.027 (7%) | 0.013 | +0.014 [−0.012, +0.040] | 0.206 | −0.179 [−0.295, −0.069] |
| Olist → SaaS | 0.043 (10%) | 0.007 | **+0.036 [+0.008, +0.063]** | 0.089 | −0.047 [−0.113, +0.019] |
| SaaS → Olist | 0.008 (2%) | −0.003 | +0.011 [−0.017, +0.041] | 0.030 | −0.023 [−0.058, +0.013] |
| Olist → bank | 0.026 (6%) | 0.044 | −0.019 [−0.052, +0.013] | 0.083 | −0.058 [−0.117, −0.007] |
| SaaS → bank | 0.025 (5%) | 0.045 | −0.019 [−0.060, +0.020] | 0.070 | −0.044 [−0.099, +0.007] |

What E2 shows, in plain terms:
1. **The fixed playbook does not break.** A top-performer rule moved unchanged
   to another industry keeps 89–98% of the return of a rule re-tuned there.
   We expected a 10–30% loss; the real loss is 2–11%. The three industries'
   tuned rules are all "contact every 1–3 days, back off after pushback", so
   moving one costs little.
2. **PPO transfers about as well as the rule, slightly better on average.** In
   the two primary pairs PPO loses less (0.013 vs 0.034 and 0.013 vs 0.027),
   but both CIs include zero. PPO loses less in 4 of 6 pairs. Only Olist →
   SaaS is significant (+0.036 [+0.008, +0.063]). Into the bank PPO loses
   more, not significantly.
3. **DQN transfers badly.** Moved from the bank to Olist it drops from 0.331 to
   −0.111: it over-contacts customers it was never trained on. Significantly
   worse than the rule in 3 of 6 pairs.
4. **Verdict on the headline.** "A fixed playbook breaks when the industry
   changes; the learned agent adapts" is **not supported** in the strong form.
   The playbook doesn't break here, and PPO's advantage in transfer is small
   and mostly not significant. This matches the expectation written beforehand
   ("RL's transfer loss similar to the rule's"). What holds up:
   - PPO matches a hand-tuned top performer in every industry without anyone
     tuning rules.
   - PPO transfers at least as well as that rule (slightly better on average).
   - PPO is far ahead of realistic R1/R2 reps.
5. **Why the playbook doesn't break.** All three industries share the v3
   behavior rules; calibration only changed a few numbers. Industries that
   differ in *structure* (for example, customers who punish any second contact,
   or channels that work only for some segments) would be a stronger test.
   This is a limit of our simulator family, not evidence that playbooks
   transfer in real life.

## v5 E3 (generalist): design and expected results, written 2026-11-02 before training

**Design.**
- **Training mix.** Each training opportunity comes from I1 bank, I2 Olist or
  I3 SaaS with equal chance. The agent is **not told which industry**: it has to
  read it from customer behavior. Everything uses the common 240-day scale.
- **Agents.** PPO with the setting chosen in all three industries
  (lr 3e-4, entropy 0.01, rollout 1024). DQN with lr 1e-4, exploration 0.3,
  the family chosen in 2 of 3 industries. No new tuning.
- **Budget and seeds.** 3M steps (the three specialists got 1M each), 5 seeds
  (0–4).
- **One playbook for all ("R3 on the mix").** The same 84 rules as the gate,
  picked by mean validation return over the three industries.
- **Holdout I4: the truck market.** The v3 simulator, which no v5 agent or
  rule saw, on the common day scale. Truck deals have sizes (0.1–1.0), so
  returns are on a different scale from v5.
  - Compared there: the generalist, R3 on the mix, the specialists moved
    unchanged, R3 tuned on trucks (v3), and v3's truck PPO (5 seeds, trained
    there; the upper reference).
- **Customers.** All validation; the truck holdout uses the v3 validation
  customers.

**Expected.**
- **In the three training industries:**
  - The generalist PPO is within 5% of each specialist PPO; a small cost for
    not being told the industry.
  - R3 on the mix loses 2–8% against R3 tuned per industry, like the E2
    transfer losses.
  - Generalist PPO ≥ R3 on the mix by a few percent, CI possibly including
    zero.
- **On the truck holdout:**
  - The generalist and R3 on the mix are within ±5% of each other.
  - Both are 5–20% below the truck-tuned R3 and v3's truck PPO. Trucks have
    deal sizes and a 60-day limit, which neither saw.
- **Headline rule.** "The learned agent adapts" is supported by E3 only if the
  generalist beats R3 on the mix on the truck holdout with a CI excluding
  zero. Otherwise E3 joins E2: RL is at least as good as one fixed playbook,
  not clearly better.

## v5 E3 results (validation, 2026-11-02)

`scripts/v5_e3_report.py`, `results/v5/e3_validation.csv`. 10 generalist runs
(3M steps, no errors). One rule for all industries ("R3 on the mix"): contact
every 2 days, call first, 5-day pause after pushback. CIs: two-level bootstrap
(customers × 5 training seeds), difference vs R3 on the mix.

| Where | R3 on the mix | R3 tuned there | PPO generalist | vs mix rule | PPO specialist | DQN generalist |
|---|---|---|---|---|---|---|
| I1 bank | 0.462 | 0.470 | 0.458 | −0.004 [−0.030, +0.021] | 0.473 | 0.421 |
| I2 Olist | 0.366 | 0.373 | 0.382 | +0.017 [−0.012, +0.043] | 0.358 | 0.339 |
| I3 SaaS | 0.400 | 0.413 | 0.410 | +0.010 [−0.012, +0.030] | 0.412 | 0.363 |
| **I4 trucks (holdout)** | 0.125 | 0.137 (v3 rule) | 0.129 | **+0.003 [−0.011, +0.019]** | 0.132 (v3 PPO) | 0.078 |

On the truck holdout the specialists, moved unchanged, score: PPO from bank
0.129, from Olist 0.112, from SaaS 0.116.

Against the expectations written beforehand:
- **Generalist vs specialists, within 5%:** holds for the bank (−3%) and SaaS
  (−0.5%). In Olist the generalist is 7% *better* than the specialist (not
  significant).
- **R3 on the mix vs per-industry R3, a 2–8% loss:** the loss is 2–3%. One
  rule nearly fits all three industries.
- **Generalist PPO ≥ R3 on the mix by a few percent:** −1% / +5% / +3%, all
  CIs include zero.
- **Holdout, generalist and mix rule within ±5% of each other:** yes (+3%).
- **Holdout, both 5–20% below the truck-tuned references:** the mix rule is
  9% below the truck-tuned rule; the generalist is only 2–6% below the
  truck-tuned rule and v3's truck PPO. That is better than expected.
- **Headline rule (generalist beats the mix rule on the holdout, CI excluding
  zero): not met.** +0.003, CI [−0.011, +0.019].
- **DQN generalist** is 8–38% below the mix rule everywhere (CIs exclude zero).

**Overall reading of E1–E4 (validation; test still unopened):**
1. **What holds:**
   - PPO trained without any hand-made rules matches the best hand-tuned rule
     in every industry (E1).
   - It moves to a new industry at least as well as that rule (E2).
   - One generalist PPO, never told the industry, matches per-industry
     specialists and handles an unseen market (trucks) about as well as a
     PPO trained there (E3).
   - All far above evidence-based typical and sequence reps.
2. **What does not hold:** RL clearly *beating* a well-tuned fixed playbook,
   in its own industry or after a change. In this simulator family a
   playbook barely breaks, since one rule ("contact every 2 days, back off
   after pushback") loses only 2–9% anywhere.
3. **Why:** the headroom exists (E4: +11–16% with hidden information), but it
   needs information the CRM doesn't show. Across v1–v5, a tuned cadence rule
   stays close to the best a policy can do from visible signals.
4. **DQN** is consistently weaker than PPO and transfers poorly; PPO is the
   recommended algorithm.

## v5 one-time test (opened 2026-11-02)

`scripts/v5_final_test.py` was committed (fa6ed1e) before the run and refuses
to run twice. 2,000 fresh test customers per target (bank 4,000,000+, Olist
4,100,000+, SaaS 4,200,000+, trucks 4,300,000+); 194 evaluations. Full tables
with every metric: `results/test_v5/REPORT.md`; per-customer data:
`results/test_v5/per_customer.npz`. A dry run of the same script on
validation reproduced all earlier validation numbers.

**E1 (test): each industry, Δ vs R3 tuned there.**

| Industry | R1 typical | R2 sequence | R3 top performer | PPO (Δ) | DQN (Δ) |
|---|---|---|---|---|---|
| Bank | 0.109 (11% won) | 0.269 (29%) | 0.453 (49%) | 0.453 (+0.000 [−0.014, +0.014]) | 0.425 (−0.028 [−0.046, −0.011]) |
| Olist | 0.049 (6%) | 0.087 (11%) | 0.336 (40%) | 0.341 (+0.005 [−0.012, +0.024]) | 0.308 (−0.028 [−0.047, −0.011]) |
| SaaS | 0.085 (9%) | 0.168 (18%) | 0.393 (44%) | 0.399 (+0.005 [−0.012, +0.021]) | 0.363 (−0.030 [−0.046, −0.014]) |

- **PPO ties the top performer in every industry,** with CIs within ±0.024. It
  wins 42–49% of opportunities, against 6–11% for a typical rep (4–8×).
- **DQN is 6–8% below the top performer,** CIs excluding zero.
- **Behavior:**
  - Neither PPO nor R3 contacts before a requested date (0.0%).
  - PPO uses the customer's preferred channel less often than R3 (bank 71%
    vs 78%, Olist 51% vs 72%, SaaS 58% vs 67%).
  - In Olist PPO takes more actions per deal (35.6 vs 28.2) for the same
    return.

**E2 (test): transfer.** Gap = R3's loss − PPO's loss; positive means PPO lost
less.

| Source → target | R3 loss | PPO loss | Gap [95% CI] | DQN gap [95% CI] |
|---|---|---|---|---|
| **bank → Olist** | 0.026 | 0.016 | +0.010 [−0.015, +0.034] | −0.413 [−0.675, −0.184] |
| **bank → SaaS** | 0.018 | −0.002 | +0.020 [−0.002, +0.042] | −0.188 [−0.321, −0.075] |
| Olist → SaaS | 0.010 | −0.002 | +0.011 [−0.008, +0.032] | −0.072 [−0.141, −0.012] |
| SaaS → Olist | 0.005 | −0.011 | +0.016 [−0.005, +0.039] | −0.007 [−0.032, +0.020] |
| Olist → bank | 0.028 | 0.035 | −0.007 [−0.029, +0.015] | −0.069 [−0.122, −0.019] |
| SaaS → bank | 0.005 | 0.042 | **−0.037 [−0.073, −0.002]** | −0.060 [−0.117, −0.017] |

- **The rule barely breaks:** it loses 1–8% when moved, even less than on
  validation.
- **PPO:**
  - Loses less in 4 of 6 pairs, and in both primary pairs (bank → Olist,
    bank → SaaS). No pair is significant in PPO's favor; bank → SaaS comes
    closest (+0.020 [−0.002, +0.042]).
  - Moving into the bank, PPO loses more than the rule; SaaS → bank is
    significant against PPO.
  - Validation's one significant pair (Olist → SaaS) is not significant on test.
- **DQN** transfers worse than the rule in 5 of 6 pairs.

**E3 (test): generalist, Δ vs one rule tuned on the mix.**

| Where | Mix rule | Rule tuned there | PPO generalist (Δ) | PPO specialist |
|---|---|---|---|---|
| Bank | 0.445 | 0.453 | 0.445 (+0.000 [−0.019, +0.020]) | 0.453 |
| Olist | 0.338 | 0.336 | 0.352 (+0.014 [−0.005, +0.032]) | 0.341 |
| SaaS | 0.395 | 0.393 | 0.408 (+0.013 [−0.004, +0.027]) | 0.399 |
| **Trucks (holdout)** | 0.118 | 0.129 (v3) | **0.130 (+0.012 [−0.002, +0.026])** | 0.129 (v3 PPO) |

- **The generalist** is never told the industry, yet it equals or beats the
  specialists. On the unseen truck market it matches both the truck-tuned rule
  and a PPO trained on trucks.
- **Pre-registered headline rule** (generalist beats the mix rule on the
  holdout with CI excluding zero): **not met**, although close (+0.012,
  lower bound −0.002). On test, the generalist's point estimate is ahead of
  the mix rule in all four places, by 0–4%.
- **The DQN generalist** is 7–36% below the mix rule everywhere.

**Test vs validation:** every conclusion is the same. Returns are 2–10% lower
on test for all policies alike (different customers). No result flipped sign
in a way that changes a conclusion. The only change is validation's single
significant transfer pair, which became non-significant.

**Final conclusions of v5 (test):**
1. PPO, trained without hand-written rules, matches a top-performer rule tuned
   on each industry, and beats evidence-based typical and sequence reps by
   4–8× in win rate (9× on the truck holdout). The size of that gap is a simulator extrapolation (step 5
   caution).
2. A single PPO trained on a mix of industries, without being told which,
   matches specialists and transfers to an unseen market as well as an agent
   trained there.
3. RL does **not** clearly beat a well-tuned fixed playbook, in its own
   industry or after an industry change. The playbook loses only 1–8% when
   moved. "Fixed playbook breaks; agent adapts" is not supported. The
   defensible claim is: "the learned agent reaches top-performer level
   without hand-tuning and holds it across industries."
4. The headroom above the best rule (+11–16%) needs information the CRM
   doesn't show (E4).
5. PPO is the recommended algorithm; DQN is consistently weaker and transfers
   poorly.

## v5 demo (2026-11-02)

`app/demo.py` (Streamlit), with its logic in `app/demo_core.py`. Tests:
`tests/test_demo_core.py` (logic) and `tests/test_demo_app.py` (every tab loads;
step through a deal; play a coach game to the end; results table). 99 tests pass.

- **Watch.** Industry, rep to compare and customer (first 400 v5 test customers
  per industry). Step day by day; the AI's probability for each allowed action
  is shown each day. A filter finds customers where the AI and the rep end
  differently. The AI is the PPO generalist (seed 0) by default; the
  per-industry specialist is offered for the three v5 industries (v3's truck
  agent reads days on another scale, so it is not offered there).
- **Coach.** You choose each day's action. The AI's suggestion is computed on
  *your* current situation. At the end the page shows the AI's result on the
  same customer and the hidden traits.
- **Results.** Win rates with 95% CIs from `results/test_v5/summary.csv`, plus
  a table view.
- **Colors.** Chart colors are the dataviz reference palette's first four
  slots in fixed order (AI blue, top performer orange, sequence aqua, typical
  yellow), validated on the light surface. Value labels are always shown,
  because two of the colors sit below 3:1 contrast.
- **Look ("Cadence").** A custom light theme in `.streamlit/config.toml`: warm
  paper background, navy ink, Fraunces / IBM Plex fonts, the Streamlit
  toolbar hidden. A small stylesheet adds cards, status pills and confidence
  bars; buttons use icons instead of emoji. Demo text uses the emoji-free
  wording in `crm_rl/story.py` (`plain=True`). The theme is fixed to light, so
  the dark chart colors are no longer needed.
- **Showcase customers.** The Watch tab opens on a hand-picked customer per
  industry where the AI wins after a real back-and-forth and the typical rep
  doesn't (bank #12, Olist #46, SaaS #41, trucks #6). The page labels it as
  hand-picked.
- **Note.** Within one customer, the two sides' random reactions
  differ once their actions differ. A single customer is a story; the
  evidence is the Results tab. Clicks take about a second, because Streamlit
  re-runs all tabs on each click.

## v5 figures (2026-11-02)

`scripts/v5_figures.py` writes eight figures to `results/figures/`: vector PDF
(white) for the paper and 16:9 PNG (paper-colored background).

| File | Shows | Data |
|---|---|---|
| `fig1_simulator` | One simulated day: CRM view → agent → hidden-trait customer → reaction | none |
| `fig2_calibration` | Every fitted target, simulated vs real in tolerance units; the one known miss marked | calibration, recomputed |
| `fig3_learning_curves` | Validation return during training, PPO and DQN, 5 seeds, with top-performer and typical-rep lines | final runs' curve.csv |
| `fig4_e1_win_rates` | Win rate with 95% CIs, all five policies, three industries | test |
| `fig5_e2_transfer` | Transfer-loss gap (rule − PPO) per industry pair, 95% CI | test |
| `fig6_e3_generalist` | Generalist / specialist / tuned rule vs one rule for all, incl. trucks | test |
| `fig7_e4_headroom` | Rule vs PPO vs privileged PPO | validation |
| `fig8_one_deal` | The bank showcase customer day by day, AI vs typical rep (hand-picked, labeled) | demo logic |

**Style.**
- Colors follow the entity in every figure (dataviz reference palette,
  validated): PPO blue, top-performer rule orange, sequence aqua, typical rep
  yellow, DQN magenta.
- Variants are told apart by shape or hatching. A filled vs hollow dot means
  significant vs not, and nothing else.
- Values are labeled on every bar.
- Fonts: Iowan Old Style and Avenir Next, the closest installed matches to
  the demo's Fraunces and IBM Plex.

Checking each figure against the data caught:
- The first learning-curve title overclaimed ("both agents reach top-performer
  level"; DQN doesn't).
- The calibration labels formatted shares as days.
- One marker style meant two different things in two figures.

All three were fixed.

## Future work

- Many open opportunities with limited daily time (deciding *which* lead to
  work today), the variant most likely to give RL room after v1–v4.
- Multiple open deals per customer, pricing/negotiation, more channels,
  fitting simulator parameters to real CRM history, agents with memory
  (recurrent policies) for longer customer histories.

## Limitations specific to the final results

- "Tie" means within about ±0.01 return (±8%) on 2,000 customers; a smaller
  real advantage either way cannot be ruled out.
- The market-shift result compares retrained RL with one hand-re-tuned rule
  family; a cleverer rule designer might do better in market B.
- Both markets come from the same simulator family; neither has been checked
  against real CRM data.
