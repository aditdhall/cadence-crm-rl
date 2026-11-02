# Research brief: evidence-based reps and industries

*Prepared 2026-11-01 for Claude Code. Read this whole file before changing any code.*

## How to use this brief

1. Read it end to end, then show Adit a short plan before building (as CLAUDE.md asks).
2. **Verify every source before you build on it.** Open the primary page or dataset. If a number can't be traced to its original, drop it or label it as an assumption. Tiers are explained in section 1.
3. Ask Adit before committing, pushing or deleting anything.
4. Keep `docs/FINDINGS.md` updated. Every simulator number should either cite a source or be labeled `assumption`.

---

## 0. What changed and why

Adit's decisions, made after reviewing the v3 results:

- **Framing.** The agent is a *guidance tool for new and intermediate reps*: it suggests next actions and isn't enforced. Comparing it only against a hand-tuned expert rule doesn't match how it would be used.
- **Rep baselines must be grounded in evidence.** Replace "one tuned salesperson" with several rep profiles whose behavior comes from published research. Keep the tuned rule as the **top-performer ceiling**.
- **Industry isn't fixed to trucks.** Use industries where public data exists.
- **No made-up profiles.** Industry and customer parameters should be calibrated to public datasets and benchmarks, with a citation for each.
- **The new headline we're aiming for:** "A fixed playbook breaks when the industry changes; the learned agent adapts." Test it with transfer and generalist experiments (section 6).

Current repo state (see the earlier review): the code is v4, but every result and trained model is from v3, so the demo, `final_test.py` and `plot_curves.py` are currently broken. Do step 0 of the plan first.

---

## 1. Source-quality rules

| Tier | Meaning | Use |
|---|---|---|
| **A** | Real public dataset with documented provenance and license | Calibration targets |
| **B** | Peer-reviewed paper, or a university or HBR audit with its method described | Calibration targets and behavior rules |
| **C** | Vendor or industry survey that discloses its sample | Allowed, but say "vendor research" in the paper |
| **D** | No traceable original study | **Do not use** |

### Do NOT use (tier D, or known problems)

- **"44% of salespeople give up after one follow-up"** and **"80% of sales need 5+ follow-ups."** No study stands behind these. The earliest traceable version, a 2009 Marketing Donut column citing "different studies", counts reps giving up after one *"no"*, not after one follow-up.
- **"100x more likely to contact / 21x more likely to qualify within 5 minutes" credited to HBR.** These figures come from the 2007 MIT/InsideSales Lead Response Management study, not from the HBR article. The HBR article's own figures are a 42-hour average response and roughly 7x when contacting within an hour.
- **Generic "average sales cycle by industry" tables** (e.g. Retail 70, Software 90, Manufacturing 130 days). They are widely copied and have no disclosed method. Even sites that repeat them admit that no single study publishes a transparent industry-by-industry benchmark.
- **Optifai benchmarks.** Their own pages give different averages for what looks like the same sample: 45 days, 57.7 days and an 84-day median. Treat them as unreliable.
- **Maven Analytics "CRM Sales Opportunities".** The data describes a *fictitious* company selling computer hardware. It's fine as demo data for the UI, but never use it as evidence.

---

## 2. Public datasets

| Dataset | Industry | What it contains | What we calibrate from it | License / provenance | Tier |
|---|---|---|---|---|---|
| **UCI Bank Marketing** (Moro, Cortez & Rita, 2014) | Retail banking, outbound phone | Phone campaigns of a Portuguese bank selling term deposits. `bank-full.csv` has 45,211 rows; `bank-additional-full.csv` has 41,188 rows (May 2008 to Nov 2010). Key columns: `campaign` (contacts made this campaign, including the last one), `pdays`, `previous`, `poutcome`, `contact`, `y` | (a) conversion rate vs. number of contacts, which gives the fatigue curve; (b) the real distribution of how many attempts reps made; (c) overall conversion | CC BY 4.0, DOI 10.24432/C5K306. Cite Moro et al., *Decision Support Systems* 62:22–31 (2014) | **A** |
| **Marketing Funnel by Olist** (Kaggle) | B2B: onboarding sellers onto a marketplace (Brazil) | 8,000 MQLs (`mql_id`, `first_contact_date`, `landing_page_id`, `origin`) and 842 closed deals (`sdr_id`, `sr_id`, `won_date`, `business_segment`, `lead_type`, `lead_behaviour_profile`, …). About 10.5% of MQLs close | (a) lead-to-win rate; (b) **sales-cycle distribution** (`won_date − first_contact_date`); (c) conversion by lead source; (d) deals per sales rep (won deals only) | Anonymized, sampled real data from Olist. **Check the license on the Kaggle page** (believed to be non-commercial) | **A** |
| **Hillstrom MineThatData email test** | Retail (B2C), email | 64,000 customers, randomized into thirds: men's email, women's email, no email. Visit, conversion and spend tracked for 2 weeks. Overall visit rate about 0.15, conversion about 0.009 | Email response rate and the **causal** lift from one email (it's randomized) | Public challenge dataset (Kevin Hillstrom, 2008); also available via `sklift.datasets.fetch_hillstrom` and TFDS | **A** |
| **Car Insurance Cold Calls** (Kaggle `kondla/carinsurance`) | Insurance cross-sell, phone | About 4,000 customers of a US bank that sells car insurance. Columns include `NoOfContacts`, `DaysPassed`, `CallStart`/`CallEnd` and the outcome | A second contacts-vs-conversion curve; candidate **held-out "unseen industry"** | Provenance and license undocumented. Versions differ in their train/test split | **C** (holdout only, or skip) |
| **X Education Leads** (Kaggle) | Online education, inbound leads | 9,240 leads, 37 columns, about 30% conversion. Includes `Last Activity` and `Do Not Call`/`Do Not Email` | Optional third inbound profile | Course case study; provenance unclear | **C** (optional) |

**Download on Adit's machine.** The cloud session couldn't reach the UCI or Kaggle sites. Put the files in `data/raw/` (gitignored) and record the URL, license, download date and SHA-256 for each in `data/SOURCES.md`.

**Caution.** The Bank Marketing `duration` column is only known after the call ends. Don't use it as a feature or a calibration input.

---

## 3. Evidence on how real reps behave

| Finding | Source | Tier | Used for |
|---|---|---|---|
| An audit of **2,241 US firms**: average first response was **42 hours** (among firms that answered within 30 days). **37%** responded within 1 hour, **16%** in 1–24 hours, **24%** after 24 hours, and **23% never** responded. Firms that responded within an hour were nearly **7x** more likely to qualify the lead | Oldroyd, McElheran & Elkington, "The Short Life of Online Sales Leads", *HBR* 89(3), 2011. **Check the breakdown against the original article.** | B | Typical rep's delay before first contact |
| A secret-shopper study: reps averaged **1.45 call attempts and 1.56 emails per lead**. Only 57% of buyers got at least one call *and* one email; 13% were never contacted | Velocify, *The Impact of CRM on Sales Lead Response* (2014) | C | How many attempts a typical rep makes |
| About 3.5M leads from 400+ companies: **50% of leads were called only once**; the optimal number of calls was about 6; 93% of converted leads were reached by the 6th call; leads that took 7+ calls to reach were about 45% less likely to convert | Velocify, *The Ultimate Contact Strategy* (2015) | C | Typical rep vs. a persistent rep; diminishing returns |
| Reps make about **1.7 call attempts** on average to reach a new prospect | InsideSales.com research blog | C | Cross-check of the above |
| **50 real-estate agents made 6,264 cold calls**: 28% answered, 55% unanswered, 17% non-working numbers; about 1 appointment per 330 calls | Baylor University Keller Center Research Report (Sept 2012) | B | Answer rate for a cold call |
| Survey of 351 B2B companies: SDR **ramp time 3.0 months**; **60%** of SDRs at quota. An earlier edition reports an average cadence of **10.6 attempts** | The Bridge Group, *SDR Models, Motions & Metrics*, 10th ed. (2025); earlier edition for the cadence figure | C | "Sequence-follower" rep; how long new reps take to ramp up |
| A field experiment found the effect of email engagement **decays, with fatigue after the second email** | Wang, Lu & Shi, *Manufacturing & Service Operations Management* 24(5):2703–2721 (2022) | B | Shape of email fatigue |
| 655K opportunities across 387 companies: **new business wins 19% in 91 days; expansion wins 45% in 52 days** | Ebsta × Pavilion, *2025 GTM Benchmarks* | C | Win rate and cycle length for **new vs. existing** customers |
| Median sales cycle by contract size: **21 / 42 / 84 days** for ACV under $10K / $10–100K / over $100K | Ebsta × Pavilion B2B benchmarks (2024) | C | Cycle length by deal size |
| **61%** of B2B buyers prefer a rep-free experience (632 buyers, Aug–Sep 2024); **67%** (646 buyers, Aug–Sep 2025); 73% actively avoid suppliers that send irrelevant outreach | Gartner sales survey press releases (June 2025; 2026) | C | Share of "digital-first" customers; the cost of irrelevant contact |

---

## 4. Proposed rep profiles

Each rule should point to a row in section 3. Model each profile as a **population** (parameters drawn from a distribution), not as one fixed rep.

| Profile | Behavior | Evidence | Tuned? |
|---|---|---|---|
| **R0 Random** | Picks any valid action (a course requirement) | — | No |
| **R1 Typical rep** | First-contact delay drawn from the HBR distribution, mapped to days (within 1h or 1–24h → day 0–1; over 24h → day 2–5; a small share never follows up). Makes 1–3 attempts in total on one default channel and stops if nobody answers. Keeps going if the customer replies positively. Sends a quote when asked. Ignores pushback and channel signals | HBR 2011; Velocify 2014/2015; InsideSales | **No**: it represents observed behavior |
| **R2 Sequence-follower** | Follows a fixed multi-touch cadence (about 6–10 attempts, alternating channels), then stops. Doesn't adapt to pushback or to which channel works | Bridge Group cadence data; Velocify's 6-call finding | No |
| **R3 Top performer** | The existing tuned rule-based salesperson, re-tuned on each industry's validation customers | Existing code | **Yes**: this is the ceiling |

Points for the paper:

- Compare against R1 and R2 to show the value for new and average reps. Compare against R3 to show how close the agent gets to the best fixed rule.
- **Always report R3.** Weaker baselines make RL look better, and the professor will notice if the strong one is missing.
- The evidence comes from studies of how reps *respond to inbound leads*. Mapping it onto one-day steps is our modeling choice, so state that in FINDINGS.

---

## 5. Proposed industry profiles and calibration

| Profile | Data | Role |
|---|---|---|
| **I1 Retail banking** (B2C, outbound phone) | UCI Bank Marketing | Training industry |
| **I2 B2B marketplace onboarding** (inbound MQLs) | Olist | Training industry |
| **I3 B2B SaaS / tech** (new business vs. expansion) | Ebsta × Pavilion, Bridge Group, Gartner (benchmark-level, no row-level data) | Training industry |
| **I4 Holdout** | Car insurance cold calls (if its provenance checks out) **or** the existing truck market A (company demo) | Never trained on; used for generalization |

### Mapping simulator parameters to targets

Put every target in `calibration/targets.yaml` with its source, tier and tolerance.

| Simulator parameter(s) (`crm_rl/config.py`) | Target statistic | Source |
|---|---|---|
| Interest distribution, win scale | Overall conversion (I1: `y` rate; I2: MQL→won ≈ 10.5%; I3: 19% new / 45% existing) | Bank, Olist, Ebsta |
| `max_days`, ready-day / decision-date ranges | Cycle-length distribution (I2: `won_date − first_contact_date`; I3: 91 days new, 52 days expansion; by deal size 21/42/84) | Olist, Ebsta |
| Annoyance, walk-away and pushback parameters | Conversion vs. number of contacts | Bank `campaign` curve; insurance `NoOfContacts` |
| `p_answer_*` for calls | Answer rate for a cold call ≈ 28% | Baylor |
| Email reply and fatigue | Email visit rate ≈ 0.15 and its causal lift; fatigue after the 2nd email | Hillstrom; Wang et al. 2022 |
| `p_prefers_call` (digital-first share) | Share of buyers preferring rep-free buying, 61–67% | Gartner |
| Existing vs. new customer split and win gap | Expansion 45% vs. new business 19% | Ebsta |

**Method: simulated moments.** For each industry, run a policy that imitates how the data was generated. For example, for I1 replay outbound calling with the bank's real distribution of contact attempts. Then adjust a **small** number of parameters until the simulated statistics match the targets within tolerance. Add tests that fail if calibration drifts outside tolerance.

**Parameters with no data** (e.g. pushback probability) stay as labeled assumptions. Run a ±50% sensitivity check on each to show that the conclusions hold.

**Be honest about the limits.** The public data gives *aggregate* targets, not day-by-day customer histories. The behavior rules themselves are still modeling assumptions; calibration only pins their strengths.

---

## 6. Experiments

Write down the expected result for each experiment in FINDINGS **before** running it, as was done for market B.

- **E1 – Per industry:** PPO and DQN, 5 seeds each, compared with R0–R3 on held-out test customers. Report the metrics CLAUDE.md requires, with 95% confidence intervals.
- **E2 – Transfer:** train on I1 only, then evaluate unchanged on I2 and I3. Compare with R3 tuned on I1 and moved over unchanged, and with R3 re-tuned on each industry.
- **E3 – Generalist:** train on a random mix of I1–I3. The industry is **not** in the observation, so the agent has to read customer behavior. Test on holdout I4 and compare with R3 tuned on the mix.
- **E4 – Better headroom check:** a privileged PPO that can see the hidden traits gives a real upper bound. This replaces the hand-written "cheating" rule, which the earlier review showed is not a true bound.

Give each industry a fresh, never-used range of test seeds. Open the test customers once. Don't reuse 2,000,000–2,001,999, which was opened for v3, or 3,000,000+, which is reserved for v4.

Compute isn't a constraint. On v3, 1M steps took about 2 minutes for PPO and about 4 minutes for DQN.

---

## 7. Plan

Today is Nov 1. The paper is due Dec 8.

| Step | Work | Est. |
|---|---|---|
| 0 | Housekeeping: move v4 to a branch (`sim-v4`), restore v3 on `main` so the demo and results reproduce, propose CLAUDE.md edits for the new direction (show Adit the diff), and set up the GitHub repo (ask first) | 0.5 day |
| 1 | Download the datasets, write `data/SOURCES.md`, and write a script that computes the calibration targets into `calibration/targets.yaml` | 1 day |
| 2 | Verify each source in sections 2–3 and confirm its tier; drop anything you can't verify | 0.5 day |
| 3 | Rep profiles R1 and R2, with tests | 1 day |
| 4 | Industry configs and calibration, with tests that check the targets | 2 days |
| 5 | Sanity gate per industry (expected ordering of the baselines) and the E4 headroom check | 0.5 day |
| 6 | Train E1 and E2 (then E3 if there's time) | 1–2 days |
| 7 | One-time test, figures, and a demo update (industry picker and rep-profile picker) | 2 days |

**Must have by Nov 17:** steps 0–6 for at least two industries, R1 and R3, and E1 and E2.
**Nice to have:** E3, the I4 holdout, X Education.

---

## 8. Questions to ask Adit before building

1. Which industries: I1 + I2 + I3 as recommended? Should trucks stay in as the holdout or company-demo industry?
2. Should we simplify v4's extra features (price levels, decision date) back toward v3, to keep the project small?
3. The Olist license may not allow commercial use. Is it fine for the course, and should the company demo avoid it?

---

## Sources

- [UCI Bank Marketing dataset](https://archive.ics.uci.edu/dataset/222/bank+marketing)
- [Hillstrom MineThatData e-mail challenge](https://blog.minethatdata.com/2008/03/minethatdata-e-mail-analytics-and-data.html) · [TFDS copy](https://www.tensorflow.org/datasets/catalog/hillstrom)
- [Marketing Funnel by Olist (Kaggle)](https://www.kaggle.com/olistbr/marketing-funnel-olist)
- [Car Insurance Cold Calls (Kaggle)](https://www.kaggle.com/kondla/carinsurance)
- [X Education lead scoring (Kaggle)](https://www.kaggle.com/datasets/amritachatterjee09/lead-scoring-dataset)
- [Maven CRM Sales Opportunities (fictitious; do not use as evidence)](https://mavenanalytics.io/data-playground/crm-sales-opportunities)
- [Oldroyd, McElheran & Elkington, HBR 2011](https://hbr.org/2011/03/the-short-life-of-online-sales-leads) · [BYU record](https://scholarsarchive.byu.edu/facpub/9711)
- [Baylor Keller Center cold-calling report (2012)](https://www.baylor.edu/content/services/document.php/183060.pdf/)
- [Wang, Lu & Shi 2022, MSOM](https://pubsonline.informs.org/doi/10.1287/msom.2022.1122)
- [The Bridge Group 2025 SDR report](https://www.bridgegroupinc.com/research/2025-sdr-models-metrics-report-the-bridge-group)
- [Ebsta × Pavilion 2025 GTM Benchmarks](https://benchmarks.ebsta.com/2025-gtm-benchmarks)
- [Gartner press release, June 2025 (61% rep-free)](https://gcom.pdo.aws.gartner.com/en/newsroom/press-releases/2025-06-25-gartner-sales-survey-finds-61-percent-of-b2b-buyers-prefer-a-rep-free-buying-experience)
- [Gartner press release, May 2026 (67% rep-free)](https://www.gartner.com/en/newsroom/press-releases/2026-05-20-gartner-survey-finds-sixty-nine-percent-of-b-two-b-buyers-turn-to-sales-reps-to-validate-ai-generated-insights)
- [Velocify 2015 contact-strategy study (summary)](https://natlawreview.com/node/60555/printable/print) · [Velocify slides](https://www.slideshare.net/Velocify/the-ultimate-contact-strategy)
- [Trace of the "44% / 80%" follow-up statistics](https://ainora.lt/blog/sales-follow-up-80-percent-5-contacts-study-2026)
