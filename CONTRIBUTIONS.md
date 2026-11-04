# How this project was made

*Adit Dhall, MECE 689, November 2026*

## Who did what

I used an AI coding assistant (Claude, through Claude Code) for this project,
and I want to be clear about the split.

- **The AI** wrote the code, ran the experiments, produced the figures and drafted
  the documentation. The `Co-Authored-By` lines in the git history mark its commits.
- **I** set the goal, read the results after each step, and decided what to do
  next. Each change of direction came from a finding I understood and judged, not
  from the AI. I also wrote the research brief behind the final version
  (`docs/RESEARCH_BRIEF.md`) and supplied the sales-practice knowledge the rep
  models are built on.

The rest of this file is my side of the work: why I started, the decisions I made
and why, and what I learned. The full record of every result is in
[`docs/FINDINGS.md`](docs/FINDINGS.md).

## Why I started

I work with CRMs, and I saw a gap in "next best action" tools:
- They need a lot of a company's own history. In my experience, something like
  10,000–20,000 records, which many companies new to a CRM don't have.
- Many of them are really a fixed playbook with an ML label on top: they still
  hand the rep a set of choices.

I wanted to see whether an agent could actually tell a rep what to do next on an
open deal, without each company first having to collect a large dataset.

## Decisions, and what I learned from each

**1. A baseline built on real sales practice (v1, 2026-10-26).**
- **What I saw:** at the first sanity check, contacting every day did worse than
  acting at random.
- **What I decided:** I didn't want the comparison to be a naive "contact every N
  days" rule, because beating a naive playbook proves nothing. From my own sales
  experience, I had the baseline follow real practice: e-mail when a call goes
  unanswered, call again a few days later, put more effort into big deals. It was
  then tuned per market, so it was a tough bar.
- **What I learned:** a well-tuned schedule like that turned out to be nearly as
  good as an adaptive agent, because the CRM records too little about each
  customer to adapt on.

**2. More realistic customers instead of reporting a tie (v1 → v2).**
- **What I saw:** after the first training round, RL only tied the rule, and a
  check showed almost no room to beat it.
- **What I decided:** to make customers more varied (different tolerance for
  contact, and buying windows that open later), so the problem was worth learning.
- **What I learned:** I first chose trucking because I knew it, and assumed an
  experienced rep as the comparison. The tie wasn't about trucking: the same tie
  appeared in every industry later. It came from comparing only against a
  near-perfect rule. That rule is not really an experienced human; it is the best
  of many schedules, followed with perfect consistency.

**3. Making annoyance visible (v2 → v3).**
- **What I saw:** even with that variety, the room to improve existed only in
  information the agent couldn't see, mainly how irritated a customer was getting.
- **My reasoning:** if irritation is invisible, an irritated "no" looks like a busy
  "no", so neither a rep nor an agent can tell whom to back off from. All they can
  do is pick one pace for everyone, which is exactly what a fixed schedule does.
- **What I decided:** let an annoyed customer sometimes say "busy, you're
  contacting me too often." That is a partial, noisy hint, not the hidden
  annoyance level itself (that would be cheating). It is what a real rep picks up
  from the wording of an e-mail or the tone of a call.
- **What I learned:** the signal helped the tuned rule too (backing off after
  pushback improved it by about 10%), so it made the comparison fairer rather than
  rigged toward RL. PPO then drew about a third fewer "too often" replies, but
  still tied overall.

**4. Locking the simulator and testing a market shift (v3).**
- **What I decided:** to stop changing the simulator before opening the test
  customers, so the results couldn't be shaped by more tweaking after I had seen
  validation numbers. I also added a second market (customers who prefer e-mail,
  are less patient and are less often ready to buy).
- **What I learned:** in the new market, the old rules lost about half their value.
  A rule re-tuned by searching hundreds of settings recovered it, and so did PPO
  retrained with no human tuning. RL's value there is that adaptation happens
  automatically, without someone redesigning the playbook.

**5. Questioning the 60-day limit, then stopping v4 (2026-11-01).**
- **What I saw:** I wasn't satisfied with the v3 results. Real deals often run past
  60 days, and the 60-day cutoff was ending about 58% of all opportunities.
- **What I decided:** to try longer deals, competitor decision dates and discounts.
- **What I learned:** longer deals raised everyone's win rate, from 31% to about
  48%, but both sides rose together. A check run before any training showed that
  even a rule that could see hidden customer traits couldn't beat the tuned rule,
  so there was no room for RL. I stopped rather than keep training until something
  won. v4 is kept on the git branch `sim-v4`.

**6. A new direction: a coach for newer reps, built on real data (v5, 2026-11-01).**
- **What I decided:**
  - **The framing:** the agent is a coach for new and intermediate reps, so the
    main comparison became realistic rep behavior from published research, with
    the tuned rule kept as the top-performer ceiling.
  - **Real data:** the earlier customers were built on made-up numbers. I wanted
    them grounded in public data (a bank's phone campaigns, an online marketplace's
    leads, published SaaS benchmarks) and verified sources.
  - **No untraceable numbers:** I wrote a research brief with source-quality rules,
    and banned popular statistics nobody could trace, because one false number
    undermines everything else.
  - **Transfer:** I wanted to test whether one agent could work across several
    industries.
- **SaaS:** I kept SaaS because it is the B2B case my CRM work cares about: long
  cycles, new vs. existing customers. But it rests only on vendor benchmarks, so I
  treat its results as supporting evidence, never as a finding on their own.

**7. What the v5 results mean (tested once, 2026-11-02).**
- **RL reaches the top performer:** PPO reached top-performer level in every
  industry without anyone writing or tuning rules, and won 4–8× more deals than a
  typical rep.
- **Neither breaks when moved:** both the rule and the agent transferred well
  between industries. All three industries share one simulator's behavior rules
  and differ only in a few calibrated numbers, so one good schedule fits them all;
  the agent also sees the same kinds of CRM signals everywhere. Real industries
  could differ more in structure than ours do, so I treat this as encouraging, not
  proven.
- **One agent covers a new company's market:** a single agent trained on a mix of
  industries handled a market it had never seen as well as an agent trained there.
  That is the closest result to my original goal: a new company could start from a
  pre-trained agent instead of collecting its own data. The training itself was
  not small (one to three million simulated days per agent); what it avoids is the need
  for each company's own records.
- **RL does not beat a well-tuned playbook.** The remaining room (11–16%) needs
  information about the customer that a CRM's structured fields don't hold. An
  experienced rep gets some of it from a conversation.

## What I'd do next

I'd add richer lead information: notes, e-mail content, deal details and
industry-specific signals. My headroom check showed that the remaining room needs
information about the customer that structured CRM fields don't hold, and that
information mostly lives in notes and conversations.
