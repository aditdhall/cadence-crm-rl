"""Plain-language descriptions of an opportunity, day by day, for the demo."""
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


def describe_day(step: dict, prev: dict | None) -> str:
    """What the customer did in response to this day's action."""
    parts = []
    if step["reply"] in REPLY_TEXT:
        parts.append(REPLY_TEXT[step["reply"]])
    if step["early_contact"]:
        parts.append("⚠️ contacted before the date they asked for")
    prev_followup = prev["followup_days_left"] if prev else 0
    if step["followup_days_left"] > max(prev_followup - 1, 0):
        parts.append(f"📅 asks to talk again in {step['followup_days_left']} days")
    if step["quote_requested"] and not (prev and prev["quote_requested"]):
        parts.append("💬 asks for a quote")
    if step["action"] == QUOTE and step["outcome"] != Outcome.WON:
        parts.append("quote declined")
    if step["outcome"] == Outcome.WON:
        parts.append(f"🎉 deal won ({step['value_won'] * 10:.0f} trucks)")
    elif step["outcome"] == Outcome.LOST:
        parts.append(LOST_TEXT.get(step["lost_reason"], "❌ lost"))
    return " · ".join(parts)


def story(log: list[dict]) -> list[dict]:
    """One row per day: day number, action, what happened, engagement."""
    rows, prev = [], None
    for day, step in enumerate(log, start=1):
        rows.append({"day": day, "action": ACTION_TEXT[step["action"]],
                     "what happened": describe_day(step, prev),
                     "engagement": step["engagement"]})
        prev = step
    return rows
