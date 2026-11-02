# Source check (sections 2–3 of the research brief)

Checked 2026-11-01. Each claim was looked up in the original dataset or
publication where possible.

**Status meanings**
- **Verified:** matches the original dataset or document.
- **Verified (secondary):** the original is paywalled or blocked, but the number appears consistently in independent reports of it.
- **Corrected:** the original says something different from the brief.
- **Not traceable:** could not be found in an original source. Dropped, or kept only as a labeled assumption.

Dataset numbers were computed from the downloaded files with a throwaway
script. The calibration script (step 1) will compute them reproducibly.

## Datasets (section 2)

| Claim in the brief | What the original shows | Status | Decision |
|---|---|---|---|
| UCI Bank: `bank-full.csv` 45,211 rows; `bank-additional-full.csv` 41,188 rows (May 2008 – Nov 2010); CC BY 4.0; DOI 10.24432/C5K306 | Same. Conversion (`y`) 11.70% (full), 11.27% (additional). Contacts this campaign (`campaign`): 39% one contact, 28% two, median 2, mean 2.76. Conversion falls from 14.6% at 1 contact to 4.2% at 10+ | **Verified** | **Use (tier A).** Caveat: the contacts-vs-conversion curve is observational (harder customers get more calls), not a causal fatigue effect |
| Olist: 8,000 MQLs, 842 closed deals, ~10.5% close | 8,000 MQLs (first contact Jun 2017 – May 2018), 842 deals, all matched; 10.52%. Days from first contact to win: median 14, mean 48, 25th/75th/90th pct 5 / 55 / 162. 22 sales reps closed deals (median 29.5 each). Win rate by lead source ranges from 2.7% to 16.3% | **Verified** | **Use (tier A).** License is **CC BY-NC-SA 4.0 (non-commercial)** |
| Hillstrom: 64,000 customers, random thirds, 2-week tracking, visit ≈ 0.15, conversion ≈ 0.009 | Same: overall visit 0.147, conversion 0.0090. Visit rate: no e-mail 0.106, women's e-mail 0.151, men's e-mail 0.183 (causal lift +0.045 to +0.077) | **Verified** | **Use (tier A)** for the e-mail response rate and lift. No license is stated: cite it, don't redistribute |
| Car insurance: ~4,000 customers of a US bank, provenance undocumented | 4,000 labeled rows (plus 1,000 unlabeled test rows); 40.1% bought. A TU Munich course PDF says it is "from one bank in the United States". Its columns map one-to-one onto UCI Bank Marketing's (job, marital, education, default, balance, housing/HH insurance, loan/car loan, contact, …) | **Verified as described, but suspect** | **Do not use as the "unseen industry."** It is very likely a relabeled bank-marketing sample, so it is not independent of I1, and its 40% conversion looks like a rebalanced sample. Tier C at best |
| X Education: 9,240 leads, 37 columns, ~30% conversion | 9,240 × 37. Actual conversion in the file is **38.5%**; "~30%" is the case study's narrative figure. Origin: an UpGrad course case study, license "Unknown" | **Corrected** | Optional only (tier C); use 38.5% if used |

## Evidence on rep behavior (section 3)

| Claim in the brief | What I found | Status | Decision |
|---|---|---|---|
| HBR 2011 (Oldroyd, McElheran & Elkington), 89(3): 2,241 US firms; 42-hour average first response; 37% within 1 h; 7x more likely to qualify within 1 h | The article is paywalled (HBR, BYU record, ResearchGate all blocked). Several independent reports agree on 2,241 firms, 42 hours (among firms that responded), 37% within an hour, ~7x within 1 h vs. later, and 60x vs. 24 h+ | **Verified (secondary)** | Use 42 h, 37% within 1 h and 7x (tier B, from secondary reports) |
| … and the breakdown 16% in 1–24 h, 24% after 24 h, 23% never | Found in only one secondary blog. Not in any other report of the study | **Not traceable** | **Drop.** The R1 first-contact delay keeps "37% within an hour" as its only anchor; the rest of the delay distribution becomes a labeled assumption |
| Velocify 2014 secret shopper: 1.45 calls and 1.56 e-mails per lead; 57% got both; 13% never contacted | The original PDF was not found. Reported by Cirrus Insight; BetaNews/eWeek confirm the study design (forms on CRM vendors' customer sites, 22 days of tracking) but were blocked or showed other numbers | **Verified (secondary), weak** | Use only as a cross-check (tier C), not as a calibration target |
| Velocify 2015 *Ultimate Contact Strategy*: ~3.5M leads, 400+ companies; 50% called once; optimal ~6 calls; 93% of converted leads reached by the 6th call; 7+ calls → 45% less likely to convert | Slide deck confirms all of these (leads from H1 2012). The "50% never called a second time" is itself cited from earlier Velocify research | **Verified** | Use (tier C, "vendor research") |
| InsideSales: 1.7 call attempts to reach a prospect | Only on an InsideSales blog page; other InsideSales-attributed figures say 1.3 or 1.29; no original study found | **Not traceable** | **Drop** |
| Baylor Keller Center (Sept 2012): 50 agents, 6,264 calls, 28% answered, 55% unanswered, 17% non-working, ~1 appointment per 330 calls | Report by Dale Lampertz (Sept 2012), via the Keller Center page: all confirmed. 19 appointments; **330 calls per appointment**, 209 per appointment-or-referral. Calls made in Nov 2011 | **Verified** | Use (tier B) for the cold-call answer rate (28%) |
| Bridge Group 10th ed. (2025): 351 companies; 3.0-month ramp; 60% at quota | Bridge Group page: same (published 2025-02-06) | **Verified** | Use (tier C) |
| … earlier edition: average cadence 10.6 attempts | Found only in a re-hosted slide of an older edition (year unclear) | **Verified (secondary), weak** | Use only as a rough range for R2 (6–10 attempts, with Velocify's 6) and label it |
| Wang, Lu & Shi (2022), *MSOM* 24(5):2703–2721: engagement decays, with fatigue after the 2nd e-mail | Abstract confirms it. **Setting: subscription retention at a US car-wash chain**, not sales outreach | **Verified** | Use (tier B) for the *shape* of e-mail fatigue only; the setting is different, so say so |
| Ebsta × Pavilion 2025: 655K opportunities, 387 companies; new business 19% win in 91 days; expansion 45% in 52 days | Report PDF: 655K opportunities ("387 companies" on one chart; 349 on the landing page). The expansion chart reads **new business 18%, 91 days, 8 stakeholders; expansion 45%, 52 days, 5 stakeholders**. 19% is the separate headline "new logo win rate" | **Corrected** (18%, not 19%, on the chart that gives 91 days) | Use (tier C): 18% / 91 days new, 45% / 52 days expansion |
| Ebsta × Pavilion 2024: median cycle 21 / 42 / 84 days by ACV | Only in a secondary table (Starr Conspiracy). Not in the Ebsta 2024 H1 report I downloaded | **Not traceable** | **Drop.** Olist gives a real cycle distribution instead |
| Gartner (June 2025): 61% prefer rep-free (632 buyers, Aug–Sep 2024); 73% avoid suppliers with irrelevant outreach | Gartner release of 2025-06-25: all confirmed | **Verified** | Use (tier C) |
| Gartner 2026: 67% (646 buyers, Aug–Sep 2025) | Release dated **2026-03-09** (the brief links a different May 2026 release, which is about 69% using reps to validate AI). 67% and 646 confirmed by secondary coverage; Gartner page blocked | **Verified (secondary); link corrected** | Use (tier C). "Prefers rep-free" ≠ "never answers a rep", so it maps onto preferring e-mail/digital only as an assumption |

## Summary

- **Real data (tier A) for calibration:** UCI Bank, Olist, Hillstrom.
- **Dropped:**
  - The HBR 16/24/23% breakdown
  - InsideSales 1.7
  - Ebsta 21/42/84
  - Car insurance as an independent holdout
- **Corrected:**
  - Ebsta new business is 18% (91 days)
  - X Education converts at 38.5%
  - The Gartner 2026 link and date
- **Caveats for the paper:**
  - The bank contacts-vs-conversion curve is correlational.
  - Wang et al. is about retention e-mails, not sales e-mails.
  - The HBR numbers are confirmed only through secondary reports.
