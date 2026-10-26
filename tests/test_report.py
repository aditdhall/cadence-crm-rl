"""Checks the confidence-interval report."""
import numpy as np

from crm_rl.report import FIELDS, compare


def fake(rng, n_seeds, n, p_win):
    won = (rng.random((n_seeds, n)) < p_win).astype(float)
    arr = {f: rng.integers(1, 5, (n_seeds, n)).astype(float) for f in FIELDS}
    arr.update(won=won, value=won * 0.5, **{"return": won * 0.5})
    arr["preferred_channel_contacts"] = np.minimum(arr["preferred_channel_contacts"], arr["contacts"])
    arr["early_contacts"] = np.zeros((n_seeds, n))
    return arr


def test_reference_differs_from_itself_by_zero_and_cis_bracket_estimates():
    rng = np.random.default_rng(0)
    policies = {"ref": fake(rng, 1, 2000, 0.3), "agent": fake(rng, 5, 2000, 0.4)}
    rows = {r["policy"]: r for r in compare(policies, "ref", n_boot=300)}
    assert rows["ref"]["win_rate_diff"] == 0 and rows["ref"]["win_rate_diff_lo"] == 0
    for r in rows.values():
        assert r["win_rate_lo"] <= r["win_rate"] <= r["win_rate_hi"]
    assert rows["agent"]["win_rate_diff_lo"] > 0     # 0.4 vs 0.3 on 2,000 customers is clear
