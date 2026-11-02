# Plan: evidence-based reps and industries (v5)

Drafted 2026-11-01 from `docs/RESEARCH_BRIEF.md` and the source check in
`docs/SOURCE_CHECK.md`. Step 0 is done; nothing else is built yet.

**Decisions (Adit, 2026-11-01):**
- All three industries (I1 bank, I2 Olist, I3 B2B SaaS) are required by Nov 17. Trucks stay as the company-demo / holdout market.
- v5 starts from v3 (4 actions). v4's price levels and decision date are dropped; each industry gets its own day limit.
- Olist may be used everywhere, including the company demo. The license is CC BY-NC-SA 4.0, so Adit checks commercial use with the company.
- Step 0 commits approved.

## What the source check changed

- **Real data for calibration (tier A):** UCI Bank (I1), Olist (I2), Hillstrom (e-mail response and lift).
- **Car-insurance data is not independent:** it is almost certainly a relabeled bank-marketing sample, so it can't be the unseen industry. Holdout candidate: the existing truck market (company demo) or I3.
- **Dropped:**
  - The HBR 16/24/23% breakdown (R1's delay keeps only the "37% within an hour" anchor)
  - InsideSales "1.7 attempts"
  - Ebsta 21/42/84-day cycles by deal size
- **Corrected numbers:** Ebsta new business is 18% win in 91 days (expansion 45% in 52 days); X Education converts at 38.5%.

## Step 0: repo state (needs your OK to commit)

1. `git checkout -b sim-v4` and commit the v4 code, tests, the two v4
   result files and the v3→`results/old_simulator_v3/` move there.
   - **Commit message:** "Simulator v4 experiment (120 days, decision date, priced quotes): stopped at headroom check".
   - **Excluded:** `data/`, the brief, the source check and this plan.
2. `git checkout main`, which brings back the v3 code and results, so the demo,
   `final_test.py` and `plot_curves.py` run again. Then check: tests,
   `plot_curves.py`, and the demo loading a customer.
3. On `main`, commit:
   - The `.gitignore` line for `data/raw/`
   - `data/SOURCES.md`
   - `docs/RESEARCH_BRIEF.md`, `docs/SOURCE_CHECK.md` and `docs/PLAN.md`
   - A FINDINGS note that v4 lives on `sim-v4`
   - The CLAUDE.md edits below, once you approve them
4. GitHub repository: still waiting on your go-ahead (not part of this step).

## Steps and dates

| Dates | Step | Done when |
|---|---|---|
| Nov 2 | 0. Repo fix, CLAUDE.md edits | v3 reproduces on `main`; `sim-v4` branch exists |
| ✅ Nov 1 | 1. `calibration/compute_targets.py` → `calibration/targets.yaml` (value, source, tier, tolerance for each target), from the raw files | Script reruns to identical numbers; tests check them |
| ✅ Nov 1 | 3. Rep profiles R1 (typical rep) and R2 (sequence-follower) as *populations* (parameters drawn per episode), R3 = existing tuned rule | Tests: R1 makes ~1–3 attempts and stops on silence; R2 follows a 6–10-touch cadence; neither reads hidden traits |
| ✅ Nov 1 | 4. Industry configs I1 (bank), I2 (Olist) and I3 (SaaS, benchmark targets only) by simulated moments: replay how each dataset was generated, then adjust a few parameters until simulated targets fall inside tolerance | Calibration tests pass; unsourced parameters are listed as `assumption` |
| ✅ Nov 1 | 5. Gate per industry (R0 < R1 ≤ R2 ≤ R3), E4 privileged-PPO headroom, ±50% sensitivity scaffold | Expected results written in FINDINGS before each run |
| ✅ Nov 2 | 6. E1 (3 industries × PPO/DQN × 5 seeds) and E2 (train on I1 → test unchanged on I2 and I3), with R3 moved unchanged and R3 re-tuned | Validation-only results in FINDINGS |
| ✅ Nov 2 | E3 generalist (validation) | `results/v5/e3_validation.csv` |
| ✅ Nov 2 | One-time test on fresh seed ranges | `results/test_v5/REPORT.md` |
| ✅ Nov 2 | Figures for the paper | `results/figures/` |
| ✅ Nov 2 | 7. Demo: Watch (industry + rep picker, day-by-day with AI reasoning), Coach (you vs. the AI), Results | Runs on the v5 models; smoke tests |
| Nov 15–16 | Buffer, FINDINGS | — |

**Must-haves by Nov 17:** steps 0–6 for I1, I2 and I3, with R1 and R3 (R2 is
cheap, so it's included), plus E1 and E2. **Nice to have:** E3, the truck holdout,
"you vs. the AI".

**Design choices (plain language)**
- **Start from v3, not v4 (decided).** Price levels and the decision date added no headroom, and they'd need calibration targets we don't have. Each industry gets its own day limit, because Olist cycles have a long tail (median 14 days, 90th percentile 162).
- **Seed ranges.** New test ranges per industry, starting at 4,000,000. 2,000,000+ (v3) and 3,000,000+ (v4) are never reused.
- **Expected results first.** Before E2 I'll write down what I expect: the R3 rule moved unchanged loses a lot; RL moved unchanged also loses, possibly just as much; the real test of adaptation is E3. If E2 shows RL breaks as badly as the rule, we report that.
- **What calibration can't do.** Public data gives totals such as conversion rates and cycle lengths, not day-by-day customer histories. Calibration only sets how strong each behavior rule is; the rules themselves stay assumptions.

## CLAUDE.md edits (approved and applied 2026-11-01)

**Goal.** Replace the first paragraph with:
> Build a small prototype showing that reinforcement learning can learn a sensible sequence of sales actions for a CRM opportunity, as a **guidance tool for new and intermediate sales reps** (it suggests next actions; it is not enforced). The headline we test: **a fixed playbook breaks when the industry changes; a learned agent adapts.** The point is to prove the idea can scale, not to model every CRM detail.

**Scenario.** Replace "Scenario: truck sales…" with:
> Industries come from public data: retail banking (UCI Bank Marketing) and B2B marketplace onboarding (Olist), optionally B2B SaaS from published benchmarks. The truck scenario stays only as the company-demo / holdout market.

**Evidence rules (new section):**
> - Every simulator number cites a source in `calibration/targets.yaml` or is labeled `assumption`. Source tiers and the do-not-use list are in `docs/RESEARCH_BRIEF.md`; verification results are in `docs/SOURCE_CHECK.md`.
> - Raw datasets live in `data/raw/` (not committed); provenance in `data/SOURCES.md`.
> - Run a ±50% sensitivity check on every `assumption` parameter that matters.

**Baselines.** Replace with:
> - **R0 Random:** any valid action.
> - **R1 Typical rep** and **R2 Sequence-follower:** behavior from published research on how reps follow up; not tuned.
> - **R3 Top performer:** the rule-based salesperson, tuned per industry on validation customers. Always report it.

**Experiment protocol.** Add:
> - E1 per industry, E2 transfer (train on one industry, test unchanged on another), E3 generalist (if time), E4 privileged-agent headroom.
> - Write the expected result in `docs/FINDINGS.md` before running each experiment.
> - Each industry gets a fresh test seed range; test customers are opened once.

**Unchanged:** the course requirements, the action-masking rules, the reward structure, the demo, and "How to work with me".
