"""Customer markets. Market A is the main simulator; market B is a shifted
market used to test whether each approach adapts when customer behavior changes.

Market B ("digital-first fleet buyers") was fixed before any policy was run
on it: most prefer email, they tolerate less contact, fewer give phone
permission, and more of them are not ready to buy yet.
"""
from dataclasses import replace

from crm_rl.config import DEFAULT_CONFIG

MARKETS = {
    "A": DEFAULT_CONFIG,
    "B": replace(
        DEFAULT_CONFIG,
        p_prefers_call=0.2,
        patience_range=(0.5, 3.0),
        p_phone_permission_new=0.25,
        p_phone_permission_existing=0.6,
        p_not_ready=0.5,
    ),
}
