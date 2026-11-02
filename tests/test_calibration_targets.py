"""Checks calibration/targets.yaml: every number has a source, a tier and a
tolerance, nothing from the do-not-use list sneaks in, and the file matches
what the raw data gives (when the raw data has been downloaded)."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TARGETS = yaml.safe_load((ROOT / "calibration" / "targets.yaml").read_text())
USES = {"calibrate", "check", "replay", "rep_behavior", "info"}
# docs/RESEARCH_BRIEF.md "Do NOT use" and docs/SOURCE_CHECK.md drops
FORBIDDEN = ("optifai", "maven", "insidesales", "marketing donut", "car insurance", "carinsurance",
             "starr conspiracy")


def all_targets():
    for name, ind in TARGETS["industries"].items():
        for key, t in ind["targets"].items():
            yield f"{name}.{key}", t
    for group in ("email", "reps"):
        for key, t in TARGETS[group].items():
            yield f"{group}.{key}", t


def test_every_target_is_sourced_and_tiered():
    for name, t in all_targets():
        assert t["source"], name
        assert t["tier"] in {"A", "B", "C"}, name
        assert t["use"] in USES, name
        if t["tier"] == "A":   # tier A must be one of our downloaded datasets
            assert any(k in t["source"] for k in ("UCI Bank", "Olist", "Hillstrom")), name


def test_fitted_targets_have_a_tolerance():
    for name, t in all_targets():
        if t["use"] != "calibrate":
            continue
        tol = t["tolerance"]
        values = tol.values() if isinstance(tol, dict) else [tol]
        assert all(v is not None and v > 0 for v in values), name


def test_nothing_from_the_do_not_use_list():
    for name, t in all_targets():
        assert not any(bad in t["source"].lower() for bad in FORBIDDEN), name


def test_each_industry_has_calibration_targets():
    for name, ind in TARGETS["industries"].items():
        assert any(t["use"] == "calibrate" for t in ind["targets"].values()), name


def test_file_matches_raw_data():
    if not (ROOT / "data" / "raw" / "olist" / "olist.zip").exists():
        pytest.skip("raw data not downloaded (see data/SOURCES.md)")
    from calibration.compute_targets import build
    assert yaml.safe_load(yaml.safe_dump(build(), sort_keys=False)) == TARGETS


def test_key_numbers_match_the_source_check():
    t = TARGETS["industries"]
    assert t["I1_bank"]["targets"]["conversion"]["value"] == pytest.approx(0.117, abs=1e-3)
    assert t["I2_olist"]["targets"]["lead_to_win"]["value"] == pytest.approx(0.1052, abs=1e-4)
    assert t["I3_saas"]["targets"]["win_rate_new_business"]["value"] == 0.18
    assert TARGETS["email"]["visit_no_email"]["value"] == pytest.approx(0.106, abs=1e-3)
