"""Market B test results against the *unchanged* market-A salesperson.

Uses the stored per-customer test results (results/test/per_customer.csv);
no policy is re-run and no customer is re-opened.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from crm_rl.report import FIELDS, compare  # noqa: E402

df = pd.read_csv(ROOT / "results" / "test" / "per_customer.csv")
df = df[df["market"] == "B"]
policies = {}
for label, g in df.groupby("policy", sort=False):
    n = g["customer_seed"].nunique()
    policies[label] = {f: g[f].to_numpy(dtype=float).reshape(-1, n) for f in FIELDS}
rows = pd.DataFrame(compare(policies, "Salesperson tuned on A"))
rows.to_csv(ROOT / "results" / "test" / "summary_market_B_vs_old_rules.csv", index=False)
for _, r in rows.iterrows():
    print(f"{r.policy:28s} return {r['return']:.3f}  Δ vs old rules {r['return_diff']:+.3f} "
          f"[{r['return_diff_lo']:+.3f}, {r['return_diff_hi']:+.3f}]")
