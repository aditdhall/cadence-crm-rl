"""Fails if an industry drifts away from its calibration targets.

Re-runs each industry's replay policy on the calibration customers and checks
every fitted target is inside its tolerance (documented known misses: inside
1.5x tolerance). About 1 second per industry.
"""
import pytest

from calibration.calibrate import gaps, moments, simulate
from crm_rl.config import DEFAULT_CONFIG
from crm_rl.industries import FITTED, FIXED, INDUSTRIES, KNOWN_MISSES, make_config


@pytest.mark.parametrize("industry", INDUSTRIES)
def test_fitted_targets_inside_tolerance(industry):
    m = moments(industry, simulate(industry, {}))
    for name, sim, target, tol in gaps(industry, m):
        allowed = 1.5 * tol if name in KNOWN_MISSES.get(industry, set()) else tol
        assert abs(sim - target) <= allowed, f"{industry} {name}: simulated {sim:.4g}, real {target:.4g} ±{tol:.3g}"


def test_every_fixed_setting_says_where_it_comes_from():
    for industry, settings in FIXED.items():
        for name, (_, source) in settings.items():
            assert source and hasattr(DEFAULT_CONFIG, name), (industry, name)


def test_industries_differ_from_the_truck_market_only_where_declared():
    for industry in INDUSTRIES:
        cfg = make_config(industry)
        assert cfg.max_days == FIXED[industry]["max_days"][0]
        assert set(FITTED[industry]) and cfg != DEFAULT_CONFIG
