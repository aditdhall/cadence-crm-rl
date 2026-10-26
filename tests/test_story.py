"""Checks the plain-language day-by-day story used by the demo."""
from crm_rl.env import SalesEnv
from crm_rl.evaluate import run_episode
from crm_rl.policies import RuleBasedSalesperson
from crm_rl.story import story


def test_story_has_one_row_per_day_and_ends_with_the_outcome():
    for seed in range(500_000, 500_040):
        result = run_episode(SalesEnv(), RuleBasedSalesperson(1, pause_after_pushback=3), seed, record=True)
        rows = story(result["log"])
        assert [r["day"] for r in rows] == list(range(1, len(rows) + 1))
        last = rows[-1]["what happened"]
        if result["won"]:
            assert "deal won" in last
        else:
            assert "❌" in last or "⌛" in last
