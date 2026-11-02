"""Smoke tests for the Streamlit demo: every tab loads and the buttons work."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "demo.py")


def start():
    at = AppTest.from_file(APP, default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_page_loads_with_three_tabs():
    at = start()
    assert len(at.tabs) == 3
    assert any("Day 1 of" in m.value for m in at.markdown)


def test_watch_steps_forward_and_to_the_end():
    at = start()
    at.button(key="w_next").click().run()
    assert any("Day 2 of" in m.value for m in at.markdown)
    at.button(key="w_end").click().run()
    assert not at.exception
    assert not any("cad-pill cad-open" in m.value for m in at.markdown)


def test_watch_every_industry_and_rep():
    at = start()
    for industry in ("I2_olist", "I3_saas", "I4_trucks"):
        at.selectbox(key="w_ind").set_value(industry).run()
        for rep in ("Sequence-follower", "Top performer"):
            at.selectbox(key="w_rep").set_value(rep).run()
            assert not at.exception, (industry, rep, [e.value for e in at.exception])


def test_coach_game_can_be_played_to_the_end():
    at = start()
    for _ in range(100):
        if "c_again" in {b.key for b in at.button}:
            break
        at.button(key="c_email").click().run()
        if "c_wait7" in {b.key for b in at.button}:
            at.button(key="c_wait7").click().run()
        assert not at.exception, [e.value for e in at.exception]
    assert "c_again" in {b.key for b in at.button}
    assert any("Hidden from everyone" in m.value for m in at.markdown)


def test_results_table_toggle():
    at = start()
    at.toggle(key="r_table").set_value(True).run()
    assert not at.exception and len(at.dataframe) >= 1
