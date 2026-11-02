"""Compute calibration targets from public data and write calibration/targets.yaml.

Every number the simulator is calibrated or checked against lives in that one
file, with its source, evidence tier and tolerance. Numbers from datasets are
computed here from the raw files (`data/raw/`, see `data/SOURCES.md`); numbers
from papers and vendor reports are typed in below with their citation, as
checked in `docs/SOURCE_CHECK.md`.

Tolerance (how close the calibrated simulator must come):
- Dataset proportions: max(3 standard errors, 10% of the value). A small
  simulator cannot match sampling noise exactly, so 10% is the floor.
- Dataset cycle-length quantiles: 25% of the value (842 won deals, long tail).
- Tier B publications: 15% of the value; tier C vendor research: 25%.

Uses:
- calibrate: a simulator parameter is adjusted to hit it.
- check: compared after calibration, not fitted (e.g. correlational curves).
- replay: how reps behaved in the data; fed into the simulated-moments replay.
- rep_behavior: shapes the evidence-based rep profiles (R1, R2).
- info: context for the paper only.

Usage:
    .venv/bin/python calibration/compute_targets.py
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "calibration" / "targets.yaml"

# Must match data/SOURCES.md; a different file means a different dataset version.
EXPECTED_SHA256 = {
    "uci_bank/bank+marketing.zip": "e0bf5f5de5b846e2f18e9d90606637267d46dfa260e0f17bb12e605db5efbeb4",
    "olist/olist.zip": "d476efe8d16ab267ce10535859ed3dd2d6e186bbb50c9d405a1e7bc05c200171",
    "hillstrom/hillstrom.csv": "0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece",
}

BANK = "Moro, Cortez & Rita (2014), UCI Bank Marketing, bank-full.csv (DOI 10.24432/C5K306)"
OLIST = "Olist, Marketing Funnel by Olist (Kaggle, CC BY-NC-SA 4.0)"
HILLSTROM = "Hillstrom (2008), MineThatData e-mail analytics challenge"
EBSTA = "Ebsta x Pavilion, GTM Benchmarks 2025 (655K opportunities), 'Benefits of Customer Expansion' chart"
HBR = "Oldroyd, McElheran & Elkington (2011), The Short Life of Online Sales Leads, HBR 89(3); via secondary reports"
VELOCIFY15 = "Velocify (2015), The Ultimate Contact Strategy (3.5M leads, 400+ companies)"
VELOCIFY14 = "Velocify (2014), The Impact of CRM on Sales Lead Response; via Cirrus Insight summary"
BAYLOR = "Lampertz (2012), Has Cold Calling Gone Cold?, Baylor Keller Center Research Report"
BRIDGE = "The Bridge Group (2025), SDR Models, Motions & Metrics, 10th ed. (351 companies)"
BRIDGE_OLD = "The Bridge Group, earlier SDR metrics edition (year unclear); via re-hosted slide"
GARTNER25 = "Gartner press release 2025-06-25 (632 B2B buyers, Aug-Sep 2024)"
GARTNER26 = "Gartner press release 2026-03-09 (646 B2B buyers, Aug-Sep 2025); via secondary coverage"
WANG = "Wang, Lu & Shi (2022), MSOM 24(5):2703-2721 (car-wash subscription retention e-mails)"

REL_TOL = {"B": 0.15, "C": 0.25}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_files():
    for rel, expected in EXPECTED_SHA256.items():
        path = RAW / rel
        if not path.exists():
            sys.exit(f"missing {path}: download it as described in data/SOURCES.md")
        if sha256(path) != expected:
            sys.exit(f"{path} does not match the SHA-256 in data/SOURCES.md")


def r(x, digits=4):
    return round(float(x), digits)


def proportion(p, n, source, use, note=None):
    """A share computed from data, with a sampling-based tolerance."""
    se = np.sqrt(p * (1 - p) / n)
    t = {"value": r(p), "unit": "share", "n": int(n), "tolerance": r(max(3 * se, 0.10 * p)),
         "source": source, "tier": "A", "use": use}
    if note:
        t["note"] = note
    return t


def quoted(value, unit, source, tier, use, note=None):
    """A number from a publication or vendor report."""
    t = {"value": value, "unit": unit, "tolerance": r(REL_TOL[tier] * value), "source": source,
         "tier": tier, "use": use}
    if note:
        t["note"] = note
    return t


# --- I1 retail banking ------------------------------------------------------------

def bank_targets():
    b = pd.read_csv(RAW / "uci_bank/extracted/bank-full.csv", sep=";")
    won = b["y"] == "yes"
    bins = [0, 1, 2, 3, 4, 5, 10, np.inf]
    labels = ["1", "2", "3", "4", "5", "6-10", "11+"]
    group = pd.cut(b["campaign"], bins=bins, labels=labels)
    dist = group.value_counts(normalize=True).reindex(labels)
    conv = won.groupby(group, observed=False).mean().reindex(labels)
    sizes = group.value_counts().reindex(labels)
    prev = b["pdays"] != -1
    return {
        "description": "Outbound phone campaigns of a Portuguese bank selling term deposits "
                       "(May 2008 - Nov 2010). Every client is an existing bank customer; the "
                       "product is new to them.",
        "targets": {
            "conversion": proportion(won.mean(), len(b), BANK, "calibrate",
                                     "Share of clients who subscribed (column y)."),
            "contacts_per_client": {
                "value": {k: r(v) for k, v in dist.items()}, "unit": "share of clients",
                "n": len(b), "tolerance": None, "source": BANK, "tier": "A", "use": "replay",
                "note": "Calls this campaign incl. the last (column campaign). How the bank's reps "
                        "actually behaved; replayed in calibration, not fitted.",
            },
            "conversion_by_contacts": {
                "value": {k: r(v) for k, v in conv.items()}, "unit": "share",
                "n": {k: int(v) for k, v in sizes.items()},
                "tolerance": {k: r(max(3 * np.sqrt(p * (1 - p) / n), 0.10 * p))
                              for (k, p), n in zip(conv.items(), sizes)},
                "source": BANK, "tier": "A", "use": "check",
                "note": "Correlational: harder clients get more calls, so this is not a causal "
                        "fatigue curve. Checked, not fitted.",
            },
            "previously_contacted": proportion(prev.mean(), len(b), BANK, "info",
                                               "Contacted in an earlier campaign (pdays != -1)."),
            "conversion_previously_contacted": proportion(won[prev].mean(), int(prev.sum()), BANK, "check"),
            "conversion_not_previously_contacted": proportion(won[~prev].mean(), int((~prev).sum()), BANK, "check"),
        },
        "excluded": ["duration (known only after the call ends)"],
    }


# --- I2 B2B marketplace onboarding ---------------------------------------------------

def olist_targets():
    m = pd.read_csv(RAW / "olist/extracted/olist_marketing_qualified_leads_dataset.csv")
    d = pd.read_csv(RAW / "olist/extracted/olist_closed_deals_dataset.csv")
    j = d.merge(m, on="mql_id")
    days = (pd.to_datetime(j["won_date"]) - pd.to_datetime(j["first_contact_date"])).dt.total_seconds() / 86400
    bad = int((days < 0).sum())
    days = days[days >= 0]
    n = len(m)
    q = days.quantile([0.25, 0.5, 0.75, 0.9])
    won_by = {f"won_within_{k}_days": proportion(
        (days <= k).sum() / n, n, OLIST, "calibrate",
        f"Share of all leads won within {k} days of first contact (every lead has at least "
        f"167 days of follow-up in the data).") for k in (30, 90, 150)}
    origin = m.assign(won=m["mql_id"].isin(d["mql_id"])).groupby("origin")["won"].agg(["mean", "size"])
    return {
        "description": "Inbound marketing-qualified leads: sellers asking to join the Olist "
                       "marketplace (Brazil, first contact Jun 2017 - May 2018).",
        "targets": {
            "lead_to_win": proportion(len(j) / n, n, OLIST, "calibrate",
                                      "Closed deals / marketing-qualified leads."),
            "days_to_win": {
                "value": {f"p{int(k * 100)}": r(v, 1) for k, v in q.items()},
                "unit": "days", "n": int(len(days)),
                "tolerance": {f"p{int(k * 100)}": r(0.25 * v, 1) for k, v in q.items()},
                "source": OLIST, "tier": "A", "use": "calibrate",
                "note": f"won_date - first_contact_date, won deals only ({bad} negative value "
                        f"dropped as a data error). Mean {days.mean():.1f} days: long tail.",
            },
            **won_by,
            "lead_to_win_by_origin": {
                "value": {o: r(row["mean"]) for o, row in origin.iterrows()},
                "n": {o: int(row["size"]) for o, row in origin.iterrows()},
                "unit": "share", "tolerance": None, "source": OLIST, "tier": "A", "use": "info",
            },
        },
    }


# --- I3 B2B SaaS (benchmark level only) ---------------------------------------------

def saas_targets():
    return {
        "description": "B2B SaaS opportunities, new business vs expansion. Vendor benchmarks "
                       "only: no row-level data, so this is the least grounded industry.",
        "targets": {
            "win_rate_new_business": quoted(0.18, "share", EBSTA, "C", "calibrate",
                                            "Same chart as the 91 days; the separate headline "
                                            "'new logo win rate' is 19%."),
            "cycle_days_new_business": quoted(91, "days", EBSTA, "C", "calibrate"),
            "win_rate_expansion": quoted(0.45, "share", EBSTA, "C", "calibrate"),
            "cycle_days_expansion": quoted(52, "days", EBSTA, "C", "calibrate"),
            "prefer_rep_free": quoted(0.67, "share", GARTNER26, "C", "calibrate",
                                      "Maps onto 'prefers e-mail / digital' only as an assumption: "
                                      "preferring rep-free is not refusing all contact. 2025 "
                                      "edition: 0.61."),
            "avoid_irrelevant_outreach": quoted(0.73, "share", GARTNER25, "C", "info"),
        },
    }


# --- Shared evidence: e-mail response and rep behavior -------------------------------

def email_targets():
    h = pd.read_csv(RAW / "hillstrom/hillstrom.csv")
    arms = h.groupby("segment")[["visit", "conversion"]].mean()
    n = h.groupby("segment").size()
    base = arms.loc["No E-Mail", "visit"]
    out = {f"visit_{k.lower().replace(' ', '_').replace('-', '')}":
           proportion(arms.loc[k, "visit"], n[k], HILLSTROM, "check") for k in arms.index}
    out["visit_lift_per_email"] = {
        "value": r((arms.loc["Mens E-Mail", "visit"] + arms.loc["Womens E-Mail", "visit"]) / 2 - base),
        "unit": "share (difference)", "tolerance": None, "source": HILLSTROM, "tier": "A",
        "use": "check", "note": "Randomized, so causal: one marketing e-mail raised the 2-week "
                                "visit rate by this much over no e-mail (B2C retail).",
    }
    out["fatigue_after_second_email"] = {
        "value": None, "unit": "qualitative", "tolerance": None, "source": WANG, "tier": "B",
        "use": "check", "note": "Effect of engagement e-mails decays and shows fatigue after the "
                                "2nd e-mail. Shape only; the setting is retention, not sales.",
    }
    return out


def rep_targets():
    return {
        "first_response_within_1h": quoted(0.37, "share of firms", HBR, "B", "rep_behavior"),
        "first_response_mean_hours": quoted(42, "hours", HBR, "B", "rep_behavior",
                                            "Among firms that responded at all."),
        "qualify_multiplier_within_1h": quoted(7, "ratio", HBR, "B", "info",
                                               "Within 1 hour vs. later."),
        "leads_called_only_once": quoted(0.50, "share of leads", VELOCIFY15, "C", "rep_behavior",
                                         "Velocify cites its own earlier research for this."),
        "optimal_call_attempts": quoted(6, "calls", VELOCIFY15, "C", "rep_behavior"),
        "converted_reached_by_6th_call": quoted(0.93, "share", VELOCIFY15, "C", "check"),
        "calls_per_lead_typical": quoted(1.45, "calls", VELOCIFY14, "C", "check",
                                         "Secondary summary only: cross-check, not a target."),
        "emails_per_lead_typical": quoted(1.56, "emails", VELOCIFY14, "C", "check",
                                          "Secondary summary only: cross-check, not a target."),
        "cadence_attempts": quoted(10.6, "attempts", BRIDGE_OLD, "C", "rep_behavior",
                                   "Weak source; R2 uses a 6-10 range anchored on this and Velocify's 6."),
        "cold_call_answered": quoted(0.28, "share of calls", BAYLOR, "B", "calibrate",
                                     "Real-estate cold calls (6,264 calls, Nov 2011)."),
        "sdr_ramp_months": quoted(3.0, "months", BRIDGE, "C", "info"),
        "sdrs_at_quota": quoted(0.60, "share", BRIDGE, "C", "info"),
    }


def build() -> dict:
    """All targets as one dict (checks the raw files first)."""
    check_files()
    return {
        "about": "Calibration targets. Generated by calibration/compute_targets.py; do not edit "
                 "by hand. Sources: data/SOURCES.md and docs/SOURCE_CHECK.md.",
        "industries": {
            "I1_bank": bank_targets(),
            "I2_olist": olist_targets(),
            "I3_saas": saas_targets(),
        },
        "email": email_targets(),
        "reps": rep_targets(),
    }


def main():
    targets = build()
    OUT.write_text(yaml.safe_dump(targets, sort_keys=False, allow_unicode=True, width=100))
    print(f"wrote {OUT.relative_to(ROOT)}")
    return targets


if __name__ == "__main__":
    main()
