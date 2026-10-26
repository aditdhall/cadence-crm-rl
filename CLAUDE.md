# CLAUDE.md

## Goal

Build, from scratch, a small prototype showing that reinforcement learning can learn a sensible sequence of sales actions for a CRM opportunity, and beat a reasonable rule-based salesperson on simulated customers. Keep it simple: the point is to prove the idea can scale, not to model every CRM detail.

Two audiences: my MECE 689 Reinforcement Learning course final project (paper and code due Dec 8, 2026) and a product demo at my company. Scenario: truck sales, but the logic should read as a general CRM opportunity process.

Do not reuse code from any earlier version of this project. Start clean.

## Course requirements (must meet)

- At least two RL algorithms: DQN and PPO, using Stable-Baselines3.
- At least 5 training seeds per algorithm; report mean and spread across seeds.
- Code in a GitHub repository.
- Baselines: a random valid-action policy and a rule-based salesperson.
- Evaluate on held-out simulated opportunities the agents never trained on.

## Environment (Gymnasium)

One episode is one opportunity. One step is one day. An episode ends when the deal is won, lost, or reaches 60 days.

**Actions (4):** call, email, send quote, wait.

**Observation (about 5 features, all numeric):**

- new or existing customer
- engagement level (0 to 1)
- days since last contact
- last reply: positive, negative, no answer, or none yet
- request flags: quote requested; follow-up date requested (and days until it)

**Hidden from the agent:**

- customer interest and patience (how much contact they tolerate)
- preferred channel (call or email)
- a small chance of a budget freeze that loses the deal no matter what

**Rules (action masking):**

- No call without phone permission.
- No quote before the customer asks for one.
- Wait is always allowed.

**Customer behavior:**

- Contact on the preferred channel gets better replies.
- Too much contact in a short time annoys the customer: replies get worse, and they may walk away.
- Contacting before a requested follow-up date hurts.
- Positive replies raise engagement; engaged customers eventually ask for a quote; a quote to an engaged customer can close the deal.
- Every rule is driven by a few named parameters in one config file.

**Reward:**

- Win: normalized deal value.
- Each action: a small cost.
- Contacting before a requested follow-up date: a small penalty.
- Loss: zero.

## Baselines

- **Random:** picks any valid action.
- **Rule-based salesperson:** contacts every N days on the customer's preferred channel once known, waits for requested follow-up dates, sends a quote when asked.
- Tune N (and any other rule settings) on validation customers, the same way the RL agents are tuned. A fair comparison needs a tuned baseline.

## Experiment protocol

1. First check the simulator with baselines only. Spamming every day should do worse than a sensible cadence, and random should do worst. If not, fix the simulator before training.
2. Use separate random seeds for training customers, validation customers, and test customers.
3. Train DQN and PPO with 5 seeds each. Tune only on validation customers.
4. Open the test customers once, at the end. Report win rate, value per deal, actions per deal, days to close, and return, with 95% confidence intervals versus the tuned salesperson.
5. Report behavior too: how often the agent uses the preferred channel and how often it contacts before a requested follow-up date.

## Demo

A simple Streamlit app: pick a simulated customer, then watch the agent and the salesperson work the same opportunity side by side, day by day, with each action and reply shown.

## How to work with me

- Show me a short plan before building, then build in small steps with tests.
- Explain choices in plain language; I am presenting this to a professor and to business people.
- Ask before committing or pushing to GitHub, and before deleting anything.
- Keep a short `docs/FINDINGS.md` with results and honest limitations as you go.
- Keep the project small: if a feature is not needed to show the agent learns, leave it out and note it as future work.
