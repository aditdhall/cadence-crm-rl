"""Plain-language descriptions of an opportunity, day by day, for the demo.

Two wordings: the original with emoji markers (default, used by the v3
demo and tests) and a plain one (`plain=True`) for the v5 demo, which shows
status with its own styling instead.
"""
from crm_rl.customer import CALL, EMAIL, QUOTE, WAIT, Outcome, Reply

ACTION_TEXT = {CALL: "📞 Call", EMAIL: "✉️ Email", QUOTE: "📄 Send quote", WAIT: "· wait"}
REPLY_TEXT = {
    Reply.POSITIVE: "👍 positive reply",
    Reply.NEGATIVE: "👎 not interested right now",
    Reply.NO_ANSWER: "… no answer",
    Reply.PUSHBACK: "✋ “busy, you’re contacting me too often”",
}
LOST_TEXT = {
    "walked_away": "❌ customer walked away (too much pressure)",
    "went_cold": "❌ customer went cold (no contact for too long)",
    "budget_freeze": "❌ budget frozen (nobody could have won this)",
    "timeout": "⌛ 60 days passed without a deal",
}
EVENT_TEXT = {
    "inbound": "📨 customer got in touch by themselves",
    "early": "⚠️ contacted before the date they asked for",
    "followup": "📅 asks to talk again in {days} days",
    "asks_quote": "💬 asks for a quote",
    "declined": "quote declined",
    "lost": "❌ lost",
}

PLAIN_ACTION_TEXT = {CALL: "Call", EMAIL: "E-mail", QUOTE: "Send quote", WAIT: "Wait"}
PLAIN_REPLY_TEXT = {
    Reply.POSITIVE: "Positive reply",
    Reply.NEGATIVE: "Not interested right now",
    Reply.NO_ANSWER: "No answer",
    Reply.PUSHBACK: "“Busy, you’re contacting me too often”",
}
PLAIN_LOST_TEXT = {
    "walked_away": "Walked away (too much pressure)",
    "went_cold": "Went cold (no contact for too long)",
    "budget_freeze": "Budget frozen (nobody could have won this)",
    "timeout": "Ran out of time without a deal",
}
PLAIN_EVENT_TEXT = {
    "inbound": "Customer got in touch by themselves",
    "early": "Contacted before the date they asked for",
    "followup": "Asks to talk again in {days} days",
    "asks_quote": "Asks for a quote",
    "declined": "Quote declined",
    "lost": "Lost",
}


def won_trucks(value: float) -> str:
    return f"🎉 deal won ({value * 10:.0f} trucks)"


def describe_day(step: dict, prev: dict | None, won_text=won_trucks, lost_text: dict | None = None,
                 plain: bool = False) -> str:
    """What the customer did in response to this day's action. `won_text` and
    `lost_text` let each industry use its own words (default: the truck market)."""
    replies, events, losses = ((PLAIN_REPLY_TEXT, PLAIN_EVENT_TEXT, PLAIN_LOST_TEXT) if plain
                               else (REPLY_TEXT, EVENT_TEXT, LOST_TEXT))
    parts = []
    if step.get("inbound"):
        parts.append(events["inbound"])
    if step["reply"] in replies:
        parts.append(replies[step["reply"]])
    if step["early_contact"]:
        parts.append(events["early"])
    prev_followup = prev["followup_days_left"] if prev else 0
    if step["followup_days_left"] > max(prev_followup - 1, 0):
        parts.append(events["followup"].format(days=step["followup_days_left"]))
    if step["quote_requested"] and not (prev and prev["quote_requested"]):
        parts.append(events["asks_quote"])
    if step["action"] == QUOTE and step["outcome"] != Outcome.WON:
        parts.append(events["declined"])
    if step["outcome"] == Outcome.WON:
        parts.append(won_text(step["value_won"]))
    elif step["outcome"] == Outcome.LOST:
        parts.append({**losses, **(lost_text or {})}.get(step["lost_reason"], events["lost"]))
    return " · ".join(parts)


def story(log: list[dict], won_text=won_trucks, lost_text: dict | None = None,
          plain: bool = False) -> list[dict]:
    """One row per day: day number, action, what happened, engagement."""
    actions = PLAIN_ACTION_TEXT if plain else ACTION_TEXT
    rows, prev = [], None
    for day, step in enumerate(log, start=1):
        rows.append({"day": day, "action": actions[step["action"]],
                     "what happened": describe_day(step, prev, won_text, lost_text, plain),
                     "engagement": step["engagement"]})
        prev = step
    return rows
