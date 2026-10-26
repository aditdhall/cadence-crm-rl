"""Metrics with 95% confidence intervals for the final test.

Each policy's per-customer results are stored as arrays of shape
(n_seeds, n_customers); baselines have one "seed". Confidence intervals come
from a two-level bootstrap: resample customers (the same customers for every
policy, so comparisons stay paired) and, for RL agents, resample training
seeds. The interval therefore covers both "which customers" and "which
training run" uncertainty.
"""
import numpy as np

FIELDS = ("won", "value", "actions", "return", "days", "contacts",
          "preferred_channel_contacts", "early_contacts", "pushbacks")


def _metrics(a: dict) -> dict:
    won = a["won"]
    contacts = a["contacts"].sum()
    return {
        "win_rate": won.mean(),
        "value_per_deal": a["value"].mean(),
        "actions_per_deal": a["actions"].mean(),
        "days_to_close": (a["days"] * won).sum() / max(won.sum(), 1),
        "return": a["return"].mean(),
        "preferred_channel_rate": a["preferred_channel_contacts"].sum() / max(contacts, 1),
        "early_contact_rate": a["early_contacts"].sum() / max(contacts, 1),
        "pushbacks_per_deal": a["pushbacks"].mean(),
    }


METRICS = tuple(_metrics({f: np.ones((1, 2)) for f in FIELDS}))


def _take(arrays: dict, seeds, customers) -> dict:
    return {f: arrays[f][seeds][:, customers] for f in FIELDS}


def compare(policies: dict, reference: str, n_boot: int = 2000, seed: int = 0) -> list[dict]:
    """Point estimate and 95% CI for every metric of every policy, plus the
    difference from `reference` (paired over customers)."""
    rng = np.random.default_rng(seed)
    n_customers = next(iter(policies.values()))["won"].shape[1]
    boots = {name: [] for name in policies}
    for _ in range(n_boot):
        cust = rng.integers(0, n_customers, n_customers)
        for name, arr in policies.items():
            n_seeds = arr["won"].shape[0]
            seeds = rng.integers(0, n_seeds, n_seeds)
            boots[name].append(_metrics(_take(arr, seeds, cust)))

    rows = []
    ref_boot = boots[reference]
    ref_point = _metrics(policies[reference])
    for name, arr in policies.items():
        point = _metrics(arr)
        row = {"policy": name, "n_seeds": arr["won"].shape[0]}
        for m in METRICS:
            vals = np.array([b[m] for b in boots[name]])
            diffs = vals - np.array([b[m] for b in ref_boot])
            row[m] = point[m]
            row[f"{m}_lo"], row[f"{m}_hi"] = np.quantile(vals, [0.025, 0.975])
            row[f"{m}_diff"] = point[m] - ref_point[m]
            row[f"{m}_diff_lo"], row[f"{m}_diff_hi"] = np.quantile(diffs, [0.025, 0.975])
        rows.append(row)
    return rows
