"""
Evidence Engine — Autonomous SME Creditworthiness (simulation-first MVP, single file).

HARD SAFETY RULE (enforced in code, covered by integrity self-checks):
    Prepare decision-support reports only. Never auto-approve or auto-reject applicants.
    Every consequential action stops at pending_approval until a human approver decides.

All data is synthetic, generated in-process from a fixed seed. No API keys, no network
calls, CPU-only. Ground-truth labels are stored separately and never passed to agents.
"""
from __future__ import annotations

import calendar
import copy
import hashlib
import html as html_mod
import io
import json
import math
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from typing import Any

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from pydantic import BaseModel, Field, ValidationError

# ----------------------------------------------------------------------------------
# Palette / theme — "ledger room": ink-green fields, emerald dominant, signal accents
# ----------------------------------------------------------------------------------
EM, EMD = "#2FBF8F", "#17B26A"
CY, AM, RD, VI = "#22D3EE", "#F5A524", "#F04438", "#A78BFA"
PA, SL, GOLD = "#E7E3D8", "#8FA3AD", "#D9B45B"
BG, SUR, SUR2, LIN = "#0C1210", "#121A17", "#16211D", "#24332C"
TX, TX2, HEAD = "#DCD7C9", "#9AA9A1", "#F4EFE4"
BIZ_COLOR = {"ATL": EM, "BCN": AM}
BIZ_NAME = {"ATL": "Atlas Precision Components", "BCN": "Beacon Trade Supply"}
BIZ_SHORT = {"ATL": "Atlas", "BCN": "Beacon"}
HARD_RULE = "Decision support only — never auto-approve or auto-reject applicants."
RULESET = "ruleset-v1.2"
ROLES = {"viewer": "Riley · read-only", "analyst": "Sam · credit analyst",
         "approver": "Dana · credit committee", "admin": "Alex · system admin"}
SPEEDS = {"Relaxed": 1.6, "Standard": 0.9, "Brisk": 0.5, "Turbo": 0.25}
QUARANTINE_CODES = {"MISSING_AMOUNT", "MISSING_CUSTOMER", "MALFORMED_DATE", "MALFORMED_AMOUNT",
                    "INVALID_AMOUNT", "INVALID_DATE_ORDER", "CONFLICTING_DUPLICATE", "SCHEMA_INVALID"}
CHECKPOINTS = {3, 6, 9, 12, 15, 18, 21, 24}
TARGETS = {"ece": 0.08, "brier": 0.20, "improvement": 0.20, "fairness_gap": 0.12,
           "faithfulness": 0.98, "robust_recall": 0.80}

DEFAULT_CFG = dict(seed=42, months=24, volume=18, noise=0.06, missing_rate=0.03,
                   duplicate_rate=0.02, late_record_rate=0.04, unit_mix_rate=0.03,
                   malformed_rate=0.015, conflict_rate=0.01, shock_month=14,
                   shock_severity=1.0, drift=0.15, min_buffer=25000, grace_days=5,
                   start_atl=62000, start_bcn=48000,
                   agents=dict(financial=True, cashflow=True, stability=True,
                               explanation=True, review=True))
VARIANTS = {"Flagship · standard": dict(shock_severity=1.0, missing_rate=0.03),
            "Milder shock": dict(shock_severity=0.5, missing_rate=0.03),
            "Severe shock": dict(shock_severity=1.6, missing_rate=0.03),
            "Missing-data stress": dict(shock_severity=1.0, missing_rate=0.28)}

pio.templates["ledger"] = go.layout.Template(layout=go.Layout(
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    font=dict(family="IBM Plex Mono, monospace", size=12, color=TX2),
    title=dict(font=dict(family="Fraunces, serif", size=16, color=HEAD)),
    colorway=[EM, CY, AM, RD, VI, PA, "#5EAEA0", SL],
    xaxis=dict(gridcolor=LIN, zerolinecolor=LIN, linecolor=LIN),
    yaxis=dict(gridcolor=LIN, zerolinecolor=LIN, linecolor=LIN),
    legend=dict(bgcolor="rgba(0,0,0,0)"), hoverlabel=dict(bgcolor=SUR2, font_color=TX),
    margin=dict(l=48, r=18, t=44, b=40)))

# ----------------------------------------------------------------------------------
# Utilities
# ----------------------------------------------------------------------------------
def canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)

def H(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def jlog(corr: str, event: str, **kw):
    """Structured JSON logging with correlation id. Never crashes the app."""
    try:
        import sys as _sys
        rec = dict(ts=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                   corr_id=corr, event=event, **kw)
        print(json.dumps(rec, default=str), file=_sys.stderr)
    except Exception:
        pass

def month_end(m: int) -> date:
    y, mo = 2025 + (m - 1) // 12, (m - 1) % 12 + 1
    return date(y, mo, calendar.monthrange(y, mo)[1])

def month_start(m: int) -> date:
    y, mo = 2025 + (m - 1) // 12, (m - 1) % 12 + 1
    return date(y, mo, 1)

def midx(d: date) -> int:
    return (d.year - 2025) * 12 + d.month

def mlabel(m: int) -> str:
    return month_start(m).strftime("%b %Y")

def fmt_money(v): return "—" if v is None else f"${v:,.0f}"
def fmt_days(v):  return "—" if v is None else f"{v:.1f} d"
def fmt_pct(v):   return "—" if v is None else f"{v * 100:.1f}%"
def fmt_num(v):   return "—" if v is None else f"{v:,.2f}"

def spark(vals, width=14):
    vals = [v for v in vals if v is not None][-width:]
    if not vals: return ""
    lo, hi = min(vals), max(vals)
    blocks = "▁▂▃▄▅▆▇█"
    if hi - lo < 1e-9: return blocks[3] * len(vals)
    return "".join(blocks[min(7, int((v - lo) / (hi - lo) * 7.999))] for v in vals)

def ols_slope(xs, ys):
    """slope = Σ((x-x̄)(y-ȳ)) / Σ((x-x̄)²)  — explicit closed form, auditable."""
    n = len(xs)
    if n < 2: return None
    mx, my = sum(xs) / n, sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den == 0: return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den

def wmean(vals, weights):
    tw = sum(weights)
    if tw <= 0: return None
    return sum(v * w for v, w in zip(vals, weights)) / tw

def clamp(v, lo, hi): return max(lo, min(hi, v))
def esc(s): return html_mod.escape(str(s))

class SafetyViolation(Exception): pass
class GateError(Exception): pass

# ----------------------------------------------------------------------------------
# Typed domain models (Pydantic) — validation is the quarantine boundary
# ----------------------------------------------------------------------------------
class Invoice(BaseModel):
    invoice_id: str
    business_id: str
    customer: str
    customer_type: str
    issue_date: date
    due_date: date
    term_days: int = Field(ge=1, le=120)
    amount_usd: float = Field(gt=0)
    paid_date: date | None = None
    recorded_at: date
    source_row: int
    unit_normalized: bool = False
    record_confidence: float = Field(ge=0, le=1, default=1.0)

class CashRow(BaseModel):
    month: int = Field(ge=1, le=36)
    business_id: str
    inflow: float = Field(ge=0)
    outflow: float = Field(ge=0)
    net: float
    closing: float

class AgentOutput(BaseModel):
    agent: str
    status: str  # ok | degraded | error | skipped
    result: dict = Field(default_factory=dict)
    confidence: float = Field(ge=0, le=1)
    evidence: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    next_action: str = "review"
    requires_human_review: bool = True
    elapsed_ms: float = 0.0
    ruleset_version: str = RULESET

# ----------------------------------------------------------------------------------
# Seeded synthetic world (labels stored separately; agents never receive them)
# ----------------------------------------------------------------------------------
CUSTOMERS = {
    "ATL": [("Keystone Robotics", "wholesale", .18), ("Fjord Marine Works", "wholesale", .14),
            ("Delta Aero Structures", "public", .16), ("Prairie AgTech", "wholesale", .10),
            ("Copperline Tools", "retail", .10), ("Nordic Lift Systems", "wholesale", .12),
            ("Halcyon Medical Devices", "public", .12), ("Summit Rail Parts", "retail", .08)],
    "BCN": [("Meridian Retail Group", "retail", .32), ("Cornerstone Markets", "retail", .10),
            ("Blue Harbor Foods", "wholesale", .12), ("Civic Facilities Authority", "public", .08),
            ("Lakeside Hardware Co-op", "retail", .10), ("Transit Services Board", "public", .06),
            ("Greenfield Grocers", "wholesale", .12), ("Union Depot Supply", "wholesale", .10)]}

def _build_world(cfg: dict) -> dict:
    rng = np.random.default_rng(int(cfg["seed"]))
    months, sev, shock = int(cfg["months"]), float(cfg["shock_severity"]), int(cfg["shock_month"])
    default_month = shock + 1 if sev >= 0.8 else None
    raw, seq = [], {"ATL": 0, "BCN": 0}
    base = lambda m: 100000 * (1 + 0.10 * math.sin(2 * math.pi * (m - 1) / 12))
    for biz in ("ATL", "BCN"):
        for m in range(1, months + 1):
            n = int(clamp(rng.poisson(cfg["volume"]), 8, 40))
            w = rng.lognormal(0, 0.55, n)
            amounts = w / w.sum() * base(m) * (1 + rng.normal(0, cfg["noise"] * 0.3))
            cust = CUSTOMERS[biz]
            if biz == "BCN" and default_month and m > default_month + 1:
                cust = [c for c in cust if c[0] != "Meridian Retail Group"]
            names = [c[0] for c in cust]; types = {c[0]: c[1] for c in cust}
            probs = np.array([c[2] for c in cust]); probs = probs / probs.sum()
            post = biz == "BCN" and sev > 0 and m >= shock
            for amt in amounts:
                seq[biz] += 1
                cname = str(rng.choice(names, p=probs))
                issue = month_start(m) + timedelta(days=int(rng.integers(0, 27)))
                term = int(rng.choice([14, 30, 45], p=[.2, .6, .2]))
                if biz == "ATL":
                    mu, sig = 3.5 + 1.5 * math.sin(m / 2.5), 3.0
                elif post:
                    mu, sig = min(48, 6 + sev * (5 + 5.5 * (m - shock))), 4 + 3 * sev
                else:
                    mu, sig = 6 + cfg["drift"] * m * 0.4, 4.0
                late = int(round(rng.normal(mu, sig)))
                paid = issue + timedelta(days=term + max(late, -4))
                unpaid = (biz == "BCN" and default_month and cname == "Meridian Retail Group"
                          and m >= default_month)
                if post and not unpaid and late > 25 and rng.random() < 0.10 * sev:
                    unpaid = True
                if midx(paid) > months: unpaid = True
                lag = int(rng.choice([1, 2])) if rng.random() < cfg["late_record_rate"] else 0
                row = dict(invoice_id=f"{biz}-{seq[biz]:04d}", business_id=biz, customer=cname,
                           customer_type=types[cname], issue_date=issue.isoformat(),
                           due_date=(issue + timedelta(days=term)).isoformat(), term_days=term,
                           amount=round(float(amt), 2), unit="USD",
                           paid_date=None if unpaid else paid.isoformat(),
                           recorded_at=month_end(min(months, m + lag)).isoformat())
                r = rng.random()
                if r < cfg["missing_rate"]:
                    if rng.random() < 0.5: row["amount"] = None
                    else: row["customer"] = None
                elif r < cfg["missing_rate"] + cfg["unit_mix_rate"]:
                    row["unit"] = "cents"; row["amount"] = round(row["amount"] * 100)
                elif r < cfg["missing_rate"] + cfg["unit_mix_rate"] + cfg["malformed_rate"]:
                    if rng.random() < 0.5: row["due_date"] = "2026-02-30"
                    else: row["amount"] = "12,3O0.00"
                raw.append(row)
    extras = []
    for row in list(raw):
        r = rng.random()
        if r < cfg["duplicate_rate"]:
            extras.append(dict(row))
        elif r < cfg["duplicate_rate"] + cfg["conflict_rate"]:
            c = dict(row)
            if isinstance(c["amount"], (int, float)) and c["amount"]:
                c["amount"] = round(c["amount"] * 1.1, 2)
            extras.append(c)
    raw.extend(extras)
    for i, row in enumerate(raw): row["source_row"] = i + 1

    accepted, quarantine, quality, dedup = normalize_raw(raw, cfg)
    cash = build_cash(accepted, cfg, months)
    snaps = build_snapshots(accepted, cash, cfg, months)
    events = []
    if sev > 0:
        events.append(dict(month=shock, biz="BCN", type="payment_delay_cascade", severity=sev))
        if default_month:
            events.append(dict(month=default_month, biz="BCN", type="major_customer_default",
                               entity="Meridian Retail Group", severity=sev))
        breach = next((c["month"] for c in cash if c["business_id"] == "BCN"
                       and c["closing"] < cfg["min_buffer"]), None)
        short = next((c["month"] for c in cash if c["business_id"] == "BCN"
                      and c["closing"] < 0), None)
        if breach: events.append(dict(month=breach, biz="BCN", type="covenant_breach", severity=sev))
        if short: events.append(dict(month=short, biz="BCN", type="liquidity_shortfall", severity=sev))
    rev = {b: round(sum(r["amount_usd"] for r in accepted if r["business_id"] == b), 2)
           for b in ("ATL", "BCN")}
    parity = abs(rev["ATL"] - rev["BCN"]) / max(rev["ATL"], 1)
    meta = dict(revenue=rev, parity_pct=round(parity, 4), default_month=default_month,
                baseline_late_bcn=round(float(np.mean([s["late90"] for s in snaps
                    if s["biz"] == "BCN" and s["month"] <= 9 and s["late90"] is not None]) or 6), 3))
    return dict(raw_inv=raw, accepted=accepted, cash=cash, snapshots=snaps,
                quarantine=quarantine, quality=quality, dedup=dedup,
                labels=dict(hidden=True, events=events), meta=meta)

@st.cache_data(show_spinner=False)
def build_world(cfg_key: str) -> dict:
    return _build_world(json.loads(cfg_key))

# ----------------------------------------------------------------------------------
# Normalization / quarantine (Financial Evidence boundary) — nothing silently dropped
# ----------------------------------------------------------------------------------
def _pdate(v):
    if v is None or v == "": return None
    try:
        d = pd.to_datetime(v, errors="coerce")
        return None if pd.isna(d) else d.date()
    except Exception:
        return None

def _pamount(v, unit):
    if v is None: return None, "MISSING_AMOUNT", False
    conv = unit == "cents"
    if isinstance(v, str):
        s = v.replace(",", "").replace("$", "").strip()
        if not re.fullmatch(r"-?\d+(\.\d+)?", s): return None, "MALFORMED_AMOUNT", conv
        v = float(s)
    try: v = float(v)
    except Exception: return None, "MALFORMED_AMOUNT", conv
    if conv: v = v / 100.0
    if v <= 0: return None, "INVALID_AMOUNT", conv
    return round(v, 2), None, conv

def normalize_raw(raw: list[dict], cfg: dict):
    accepted, quarantine, dedup = [], [], []
    seen_exact, seen_key = set(), {}
    ordered = sorted(raw, key=lambda r: (r.get("business_id", ""), r.get("invoice_id", ""),
                                         r.get("source_row", 0)))
    for row in ordered:
        src = row.get("source_row", 0)
        amt, err, conv = _pamount(row.get("amount"), row.get("unit", "USD"))
        issue, due = _pdate(row.get("issue_date")), _pdate(row.get("due_date"))
        paid, rec_at = _pdate(row.get("paid_date")), _pdate(row.get("recorded_at"))
        cust = row.get("customer")
        reason = err
        if reason is None and not cust: reason = "MISSING_CUSTOMER"
        if reason is None and (issue is None or due is None): reason = "MALFORMED_DATE"
        if reason is None and due < issue: reason = "INVALID_DATE_ORDER"
        if reason:
            quarantine.append(dict(source_row=src, invoice_id=row.get("invoice_id"),
                                   business_id=row.get("business_id"), reason=reason,
                                   raw=canon({k: str(v) for k, v in row.items()})[:220]))
            continue
        if rec_at is None: rec_at = month_end(midx(issue))
        key = (row["business_id"], row["invoice_id"])
        exact = key + (issue.isoformat(), amt)
        if exact in seen_exact:
            dedup.append(dict(invoice_id=row["invoice_id"], kept_row=seen_key[key], removed_row=src))
            continue
        if key in seen_key:
            quarantine.append(dict(source_row=src, invoice_id=row["invoice_id"],
                                   business_id=row["business_id"], reason="CONFLICTING_DUPLICATE",
                                   raw=f"conflicts with kept row {seen_key[key]}"))
            continue
        conf = round((1.0 + (0.7 if conv else 1.0) + (1.0 if paid else 0.9)) / 3, 3)
        try:
            inv = Invoice(invoice_id=row["invoice_id"], business_id=row["business_id"],
                          customer=cust, customer_type=row.get("customer_type", "wholesale"),
                          issue_date=issue, due_date=due, term_days=int(row.get("term_days", 30)),
                          amount_usd=amt, paid_date=paid, recorded_at=rec_at,
                          source_row=src, unit_normalized=conv, record_confidence=conf)
        except ValidationError as e:
            quarantine.append(dict(source_row=src, invoice_id=row.get("invoice_id"),
                                   business_id=row.get("business_id"), reason="SCHEMA_INVALID",
                                   raw=str(e)[:220]))
            continue
        seen_exact.add(exact); seen_key[key] = src
        accepted.append(inv.model_dump())
    total = len(raw)
    quality = dict(total_rows=total, accepted=len(accepted), quarantined=len(quarantine),
                   duplicates_removed=len(dedup),
                   unit_normalized=sum(1 for a in accepted if a["unit_normalized"]),
                   late_records=sum(1 for a in accepted if midx(a["recorded_at"]) > midx(a["issue_date"])),
                   missing_rate=round(len(quarantine) / max(total, 1), 4),
                   coverage=round(len(accepted) / max(total, 1), 4))
    return accepted, quarantine, quality, dedup

def build_cash(accepted, cfg, months):
    rows, closing = [], {"ATL": float(cfg["start_atl"]), "BCN": float(cfg["start_bcn"])}
    rng = np.random.default_rng(int(cfg["seed"]) + 11)
    for m in range(1, months + 1):
        me, ms = month_end(m), month_start(m)
        base = 100000 * (1 + 0.10 * math.sin(2 * math.pi * (m - 1) / 12))
        for biz in ("ATL", "BCN"):
            inflow = sum(r["amount_usd"] for r in accepted if r["business_id"] == biz
                         and r["paid_date"] and ms <= r["paid_date"] <= me)
            ratio = 0.93 if biz == "ATL" else 0.965
            out = base * ratio * (1 + rng.normal(0, cfg["noise"] * 0.5))
            if biz == "BCN" and cfg["shock_severity"] > 0 and m >= cfg["shock_month"]:
                out += 5000 * cfg["shock_severity"]
            net = inflow - out                      # net = inflow − outflow (explicit)
            closing[biz] += net                     # closingₜ = closingₜ₋₁ + netₜ
            rows.append(CashRow(month=m, business_id=biz, inflow=round(inflow, 2),
                                outflow=round(out, 2), net=round(net, 2),
                                closing=round(closing[biz], 2)).model_dump())
    return rows

def view_records(accepted, asof: date):
    out = []
    for r in accepted:
        if r["recorded_at"] > asof or r["issue_date"] > asof: continue
        paid = r["paid_date"] if (r["paid_date"] and r["paid_date"] <= asof) else None
        open_ = paid is None
        late = ((paid or asof) - r["due_date"]).days
        out.append(dict(**r, eff_paid=paid, open=open_, late_eff=late,
                        dtp=(paid - r["issue_date"]).days if paid else None,
                        overdue=open_ and r["due_date"] < asof,
                        aging=(asof - r["due_date"]).days if open_ else 0))
    return out

def biz_metrics(view, biz, asof, grace):
    win = asof - timedelta(days=90)
    rows = [v for v in view if v["business_id"] == biz]
    paid = [v for v in rows if v["eff_paid"] and v["eff_paid"] > win]
    overdue = [v for v in rows if v["overdue"]]
    ttm = [v for v in rows if v["issue_date"] > asof - timedelta(days=365)]
    late90 = wmean([max(0, v["late_eff"]) for v in paid], [v["amount_usd"] for v in paid])
    dso90 = wmean([v["dtp"] for v in paid], [v["amount_usd"] for v in paid])
    ontime = (sum(1 for v in paid if v["late_eff"] <= grace) / len(paid)) if paid else None
    over_amt = sum(v["amount_usd"] for v in overdue)
    rev_ttm = sum(v["amount_usd"] for v in ttm)
    by_cust = {}
    for v in ttm: by_cust[v["customer"]] = by_cust.get(v["customer"], 0) + v["amount_usd"]
    top = max(by_cust.items(), key=lambda kv: kv[1]) if by_cust else (None, 0)
    top_share = top[1] / rev_ttm if rev_ttm else None
    over_ratio = over_amt / (rev_ttm / 12) if rev_ttm else None
    score = None
    if ontime is not None and late90 is not None and dso90 is not None:
        score = round(100 * (0.35 * ontime + 0.25 * (1 - min(late90, 60) / 60)
                             + 0.20 * (1 - min(over_ratio or 0, 1))
                             + 0.10 * (1 - min(dso90 / 90, 1))
                             + 0.10 * (1 - (top_share or 0))), 1)
    buckets = {"1–30": 0.0, "31–60": 0.0, "61–90": 0.0, "90+": 0.0}
    for v in overdue:
        a = v["aging"]
        k = "1–30" if a <= 30 else "31–60" if a <= 60 else "61–90" if a <= 90 else "90+"
        buckets[k] += v["amount_usd"]
    return dict(late90=late90, dso90=dso90, ontime90=ontime, overdue_amt=over_amt,
                overdue_ratio=over_ratio, rev_ttm=rev_ttm, top_customer=top[0],
                top_share=top_share, stab_score=score, n_paid90=len(paid),
                n_open=len(overdue), buckets=buckets, overdue_rows=overdue)

def build_snapshots(accepted, cash, cfg, months):
    snaps = []
    for m in range(1, months + 1):
        asof = month_end(m)
        view = view_records(accepted, asof)
        for biz in ("ATL", "BCN"):
            met = biz_metrics(view, biz, asof, cfg["grace_days"])
            cr = [c for c in cash if c["business_id"] == biz and c["month"] <= m]
            last3 = cr[-3:]
            burn = sum(c["outflow"] - c["inflow"] for c in last3) / len(last3) if last3 else 0
            runway = cr[-1]["closing"] / burn if burn > 0 and cr else None
            snaps.append(dict(month=m, biz=biz, closing=cr[-1]["closing"] if cr else None,
                              net=cr[-1]["net"] if cr else None, runway=runway,
                              **{k: met[k] for k in ("late90", "dso90", "ontime90",
                                 "overdue_amt", "overdue_ratio", "rev_ttm", "top_share",
                                 "stab_score", "n_paid90", "n_open")}))
    return snaps

def snap(E, biz, m, key):
    for s in E["world"]["snapshots"]:
        if s["biz"] == biz and s["month"] == m: return s.get(key)
    return None

# ----------------------------------------------------------------------------------
# Independent re-derivation (plain-python path used by Human Review + faithfulness)
# ----------------------------------------------------------------------------------
def rederive(metric_key: str, accepted: list[dict], cash: list[dict], asof: date, cfg: dict):
    parts = metric_key.split(":")
    kind = parts[0]
    if kind == "dso_gap":
        a = rederive("dso90:ATL", accepted, cash, asof, cfg)
        b = rederive("dso90:BCN", accepted, cash, asof, cfg)
        return None if a is None or b is None else round(b - a, 6)
    biz = parts[1]
    if kind == "closing":
        rows = [c for c in cash if c["business_id"] == biz and month_end(c["month"]) <= asof]
        return round(rows[-1]["closing"], 6) if rows else None
    win = asof - timedelta(days=90)
    num_l = den_l = num_d = 0.0
    rev = 0.0
    over = 0.0
    by_cust: dict[str, float] = {}
    for r in accepted:
        if r["business_id"] != biz or r["recorded_at"] > asof or r["issue_date"] > asof: continue
        paid = r["paid_date"] if (r["paid_date"] and r["paid_date"] <= asof) else None
        if r["issue_date"] > asof - timedelta(days=365):
            rev += r["amount_usd"]
            by_cust[r["customer"]] = by_cust.get(r["customer"], 0) + r["amount_usd"]
        if paid and paid > win:
            num_l += max(0, (paid - r["due_date"]).days) * r["amount_usd"]
            num_d += (paid - r["issue_date"]).days * r["amount_usd"]
            den_l += r["amount_usd"]
        if paid is None and r["due_date"] < asof:
            over += r["amount_usd"]
    if kind == "late90": return round(num_l / den_l, 6) if den_l else None
    if kind == "dso90": return round(num_d / den_l, 6) if den_l else None
    if kind == "overdue_amt": return round(over, 6)
    if kind == "rev_ttm": return round(rev, 6)
    if kind == "top_share":
        return round(max(by_cust.values()) / rev, 6) if rev and by_cust else None
    return None

# ----------------------------------------------------------------------------------
# Evidence registry + findings
# ----------------------------------------------------------------------------------
def register(ctx, eid, kind, locator, detail):
    ctx["evidence"][eid] = dict(kind=kind, locator=locator, detail=str(detail)[:240])
    return eid

def add_finding(ctx, code, biz, severity, value, threshold, formula, evidence, conf, month, side):
    f = dict(code=code, biz=biz, severity=severity, value=round(float(value), 4)
             if value is not None else None, threshold=threshold, formula=formula,
             evidence=evidence[:24], confidence=round(clamp(conf, 0.05, 0.97), 3),
             month=month, side=side)
    ctx["findings"].append(f)
    register(ctx, f"MET:{code}:{biz}:m{month}", "metric", f"{biz} @ {mlabel(month)}",
             f"{code} value={f['value']} threshold={threshold} formula={formula}")
    return f

def det_conf(n, excess_ratio, missing_rate):
    return 0.55 + 0.10 * min(n / 40, 1) + 0.25 * min(max(excess_ratio, 0), 1) - 0.5 * missing_rate

# ----------------------------------------------------------------------------------
# Agents — BaseAgent contract: typed I/O, never raises, budget, retry, evidence, log
# ----------------------------------------------------------------------------------
class BaseAgent:
    name = "base"
    budget_s = 2.0
    def _run(self, ctx) -> dict: raise NotImplementedError
    def run(self, ctx) -> AgentOutput:
        t0 = time.perf_counter()
        last_err = None
        for attempt in range(2):  # one retry, deterministic logic
            try:
                fields = self._run(ctx)
                elapsed = (time.perf_counter() - t0) * 1000
                lim = list(fields.get("limitations", []))
                status = fields.get("status", "ok")
                if elapsed > self.budget_s * 1000:
                    status = "degraded"; lim.append("time budget exceeded")
                return AgentOutput(agent=self.name, status=status,
                                   result=fields.get("result", {}),
                                   confidence=clamp(float(fields.get("confidence", 0.5)), 0, 1),
                                   evidence=fields.get("evidence", []),
                                   assumptions=fields.get("assumptions", []),
                                   limitations=lim,
                                   next_action=fields.get("next_action", "human review"),
                                   requires_human_review=True, elapsed_ms=round(elapsed, 2))
            except Exception as e:  # never raises out of run()
                last_err = e
        return AgentOutput(agent=self.name, status="error", result={}, confidence=0.0,
                           limitations=[f"structured error: {last_err}"],
                           next_action="route to human review", requires_human_review=True,
                           elapsed_ms=round((time.perf_counter() - t0) * 1000, 2))

class FinancialEvidenceAgent(BaseAgent):
    name = "financial_evidence"
    def _run(self, ctx):
        asof = ctx["asof"]
        raw = [r for r in ctx["raw_inv"] if _pdate(r.get("recorded_at")) and
               _pdate(r.get("recorded_at")) <= asof]
        accepted, quarantine, quality, dedup = normalize_raw(raw, ctx["cfg"])
        ctx["accepted"], ctx["quarantine"], ctx["quality"], ctx["dedup"] = \
            accepted, quarantine, quality, dedup
        for r in accepted[:6]:
            register(ctx, f"INV:{r['invoice_id']}", "invoice",
                     f"raw row {r['source_row']}", f"{r['customer']} {r['amount_usd']} USD")
        conf = round(quality["coverage"] * (sum(a["record_confidence"] for a in accepted)
                                            / max(len(accepted), 1)), 3) if accepted else 0.1
        lim = [f"{quality['quarantined']} rows quarantined (never silently dropped)",
               f"{quality['duplicates_removed']} exact duplicates removed (logged)"]
        if quality["missing_rate"] > 0.15: lim.append("high missing-data rate — weak evidence")
        return dict(result=dict(quality=quality, n_accepted=len(accepted)),
                    confidence=conf, evidence=[f"INV:{a['invoice_id']}" for a in accepted[:6]],
                    assumptions=["Units normalized to USD; cents converted at 1:100",
                                 "Deterministic dedup key = (business, invoice_id, issue_date, amount)"],
                    limitations=lim, status="degraded" if quality["missing_rate"] > 0.25 else "ok",
                    next_action="pass validated records to analysis agents")

class CashFlowAgent(BaseAgent):
    name = "cash_flow"
    def _run(self, ctx):
        if ctx.get("accepted") is None:
            return dict(status="error", confidence=0, limitations=["upstream evidence missing"],
                        result={})
        cfg, m = ctx["cfg"], ctx["upto"]
        cash = [c for c in ctx["raw_cash"] if c["month"] <= m]
        ctx["cash"] = cash
        metrics, ev = {}, []
        q = ctx["quality"]["missing_rate"]
        for biz in ("ATL", "BCN"):
            rows = [c for c in cash if c["business_id"] == biz]
            if not rows:
                metrics[biz] = dict(empty=True); continue
            last = rows[-1]
            last3 = rows[-3:]
            burn = sum(c["outflow"] - c["inflow"] for c in last3) / len(last3)
            runway = last["closing"] / burn if burn > 0 else None
            neg_streak = 0
            for c in reversed(rows):
                if c["net"] < 0: neg_streak += 1
                else: break
            nets = [c["net"] for c in rows[-6:]]
            slope = ols_slope(list(range(len(nets))), nets)
            metrics[biz] = dict(closing=last["closing"], net=last["net"], burn3=round(burn, 2),
                                runway=runway, neg_streak=neg_streak, net_slope=slope,
                                inflow=last["inflow"], outflow=last["outflow"])
            eid = register(ctx, f"CF:{biz}:{mlabel(m)}", "cashflow",
                           f"cash ledger {biz} {mlabel(m)}",
                           f"inflow={last['inflow']} outflow={last['outflow']} closing={last['closing']}")
            ev.append(eid)
            if last["closing"] < cfg["min_buffer"]:
                add_finding(ctx, "COVENANT_BREACH", biz, 3 if last["closing"] >= 0 else 4,
                            last["closing"], cfg["min_buffer"],
                            "closing < min_buffer", [eid], det_conf(len(rows),
                            (cfg["min_buffer"] - last["closing"]) / cfg["min_buffer"], q), m, "cash")
            if last["closing"] < 0:
                add_finding(ctx, "LIQUIDITY_SHORTFALL", biz, 5, last["closing"], 0,
                            "closing < 0 (overdraft)", [eid], det_conf(len(rows), 1, q), m, "cash")
            if runway is not None and runway < 3:
                add_finding(ctx, "RUNWAY_LOW", biz, 3, runway, 3,
                            "runway = closing / mean_burn₃ < 3 months", [eid],
                            det_conf(len(rows), (3 - runway) / 3, q), m, "cash")
        sens = None
        if metrics.get("BCN", {}).get("runway") is not None:
            b = metrics["BCN"]
            sens = dict(runway_minus10pct=round(b["closing"] / (b["burn3"] * 1.1), 2),
                        runway_plus10pct=round(b["closing"] / (b["burn3"] * 0.9), 2))
        return dict(result=dict(metrics=metrics, sensitivity=sens,
                                formulas=["net = inflow − outflow",
                                          "closingₜ = closingₜ₋₁ + netₜ",
                                          "runway = closing / mean(outflow−inflow, 3m)"]),
                    confidence=clamp(0.85 - 0.5 * q, 0.1, 0.95), evidence=ev,
                    assumptions=["Cash rows are complete (imperfections applied to invoices only)",
                                 "Sensitivity: ±10% burn rate shown for Beacon runway"],
                    limitations=["Runway undefined when 3-month burn ≤ 0 (reported as ∞)"],
                    next_action="compare against payment behaviour")

class BusinessStabilityAgent(BaseAgent):
    name = "business_stability"
    def _run(self, ctx):
        if ctx.get("accepted") is None:
            return dict(status="error", confidence=0, limitations=["upstream evidence missing"],
                        result={})
        cfg, m, asof = ctx["cfg"], ctx["upto"], ctx["asof"]
        view = view_records(ctx["accepted"], asof)
        mets = {b: biz_metrics(view, b, asof, cfg["grace_days"]) for b in ("ATL", "BCN")}
        ctx["biz_metrics"] = mets
        q = ctx["quality"]["missing_rate"]
        ev = []
        for biz, met in mets.items():
            eid = register(ctx, f"STAB:{biz}:m{m}", "metric", f"{biz} stability @ {mlabel(m)}",
                           f"score={met['stab_score']} late90={met['late90']} dso90={met['dso90']}")
            ev.append(eid)
            for v in met["overdue_rows"][:4]:
                register(ctx, f"INV:{v['invoice_id']}", "invoice",
                         f"raw row {v['source_row']}",
                         f"OPEN {v['aging']}d overdue, {v['customer']}, ${v['amount_usd']:,.0f}")
        b = mets["BCN"]
        baseline = ctx["baseline_late"]
        hist = [s for s in ctx["snapshots"] if s["biz"] == "BCN" and s["month"] <= m]
        late_series = [s["late90"] for s in hist[-6:] if s["late90"] is not None]
        slope = ols_slope(list(range(len(late_series))), late_series)
        if b["late90"] is not None and b["late90"] >= 1.6 * baseline and (slope or 0) >= 1.5:
            excess = (b["late90"] - baseline) / max(baseline, 1)
            add_finding(ctx, "PAYMENT_DELAY_CASCADE", "BCN", 3 + min(2, int(excess)),
                        b["late90"], round(1.6 * baseline, 2),
                        "late90 ≥ 1.6×baseline AND slope(last 6m) ≥ 1.5 d/mo",
                        ev + [f"STAB:BCN:m{m}"], det_conf(b["n_paid90"], excess - 0.6, q), m, "stability")
        over = b["overdue_rows"]
        by_cust = {}
        for v in over: by_cust[v["customer"]] = by_cust.get(v["customer"], 0) + v["amount_usd"]
        if by_cust and b["overdue_amt"] > 0:
            top = max(by_cust.items(), key=lambda kv: kv[1])
            share = top[1] / b["overdue_amt"]
            n_open = sum(1 for v in over if v["customer"] == top[0])
            if share >= 0.25 and n_open >= 3:
                add_finding(ctx, "MAJOR_CUSTOMER_DEFAULT", "BCN", 4, share, 0.25,
                            "customer share of overdue ≥ 25% AND ≥3 open invoices",
                            [f"INV:{v['invoice_id']}" for v in over if v["customer"] == top[0]][:6],
                            det_conf(n_open, share, q), m, "stability")
                ctx["default_customer"] = top[0]
        if b["top_share"] and b["top_share"] > 0.30:
            add_finding(ctx, "REVENUE_CONCENTRATION", "BCN", 2, b["top_share"], 0.30,
                        "top customer share of TTM revenue > 30%", ev,
                        det_conf(b["n_paid90"], b["top_share"] - 0.30, q), m, "stability")
        a = mets["ATL"]
        if a["dso90"] is not None and b["dso90"] is not None and b["dso90"] - a["dso90"] >= 15:
            add_finding(ctx, "DSO_DIVERGENCE", "BCN", 3, b["dso90"] - a["dso90"], 15,
                        "DSO(Beacon) − DSO(Atlas) ≥ 15 days at similar revenue",
                        [f"STAB:BCN:m{m}", f"STAB:ATL:m{m}"],
                        det_conf(b["n_paid90"], (b["dso90"] - a["dso90"]) / 30, q), m, "stability")
        if m >= 12 and a["stab_score"] and a["stab_score"] >= 80 and a["late90"] is not None \
                and a["late90"] <= 7:
            add_finding(ctx, "STRONG_RELIABILITY", "ATL", 0, a["stab_score"], 80,
                        "stability score ≥ 80 sustained; late90 ≤ 7d", [f"STAB:ATL:m{m}"],
                        det_conf(a["n_paid90"], 0.5, q), m, "stability")
        weak = [k for k, met in mets.items() if met["n_paid90"] < 10]
        lim = [f"small trailing sample for {k} — findings low confidence" for k in weak]
        return dict(result=dict(metrics={k: {kk: vv for kk, vv in v.items()
                                             if kk not in ("buckets", "overdue_rows")}
                                         for k, v in mets.items()},
                                late_slope=slope, baseline_late=baseline,
                                formulas=["late90 = Σ(amount·max(0,days_late)) / Σ(amount), paid in 90d",
                                          "stability = 100·(0.35·ontime + 0.25·(1−late/60) + 0.20·(1−overdue_ratio) + 0.10·(1−DSO/90) + 0.10·(1−top_share))"]),
                    confidence=clamp(0.85 - 0.5 * q - 0.1 * len(weak), 0.1, 0.95), evidence=ev,
                    assumptions=[f"Reference window for baseline lateness: months 1–9 (mean {baseline:.1f}d)",
                                 f"On-time grace period: {cfg['grace_days']} days"],
                    limitations=lim or ["Trailing-90d windows are sensitive to late-arriving records"],
                    next_action="assemble source-linked report")

def validate_report(report: dict, registry: dict) -> tuple[bool, list[str]]:
    errs = []
    for c in report.get("claims", []):
        if not c.get("evidence"):
            errs.append(f"claim {c.get('id')} has no evidence references")
        for e in c.get("evidence", []):
            if e not in registry:
                errs.append(f"claim {c.get('id')} cites unknown evidence {e}")
    return (len(errs) == 0), errs

class RiskExplanationAgent(BaseAgent):
    name = "risk_explanation"
    def _run(self, ctx):
        m = ctx["upto"]
        findings = sorted(ctx["findings"], key=lambda f: -f["severity"])
        sev_cash = max([f["severity"] for f in findings if f["side"] == "cash"] or [0])
        sev_stab = max([f["severity"] for f in findings if f["side"] == "stability"
                        and f["severity"] > 0] or [0])
        contested = sev_cash > 0 and sev_stab > 0 and abs(sev_cash - sev_stab) >= 2
        claims = []
        for i, f in enumerate(findings):
            metric_key = {"PAYMENT_DELAY_CASCADE": f"late90:{f['biz']}",
                          "DSO_DIVERGENCE": "dso_gap",
                          "COVENANT_BREACH": f"closing:{f['biz']}",
                          "LIQUIDITY_SHORTFALL": f"closing:{f['biz']}",
                          "RUNWAY_LOW": None, "MAJOR_CUSTOMER_DEFAULT": f"overdue_amt:{f['biz']}",
                          "REVENUE_CONCENTRATION": f"top_share:{f['biz']}",
                          "STRONG_RELIABILITY": None}.get(f["code"])
            text = (f"{BIZ_NAME[f['biz']]}: {f['code'].replace('_', ' ').lower()} — "
                    f"observed {f['value']} vs threshold {f['threshold']} "
                    f"({f['formula']}).")
            claims.append(dict(id=f"C{i+1:02d}", text=text, severity=f["severity"],
                               confidence=f["confidence"], evidence=f["evidence"],
                               metric_key=metric_key, value=f["value"],
                               contested=contested and f["side"] in ("cash", "stability")))
        rec_dates = [r["recorded_at"] for r in ctx.get("accepted", [])]
        freshness = (ctx["asof"] - max(rec_dates, default=ctx["asof"])).days
        report = dict(report_id=f"RPT-{ctx['run_id']}", run_id=ctx["run_id"],
                      asof=ctx["asof"].isoformat(), sim_month=m,
                      input_hash=H(canon(ctx.get("accepted", []))[:4000]),
                      freshness_days=freshness, claims=claims, contested=contested,
                      severity_sides=dict(cash=sev_cash, stability=sev_stab),
                      assumptions=["All figures derived from validated synthetic records",
                                   "Reference baseline window: months 1–9",
                                   HARD_RULE],
                      limitations=[f"Data freshness lag {freshness}d (late-arriving records)",
                                   f"Quarantine rate {ctx['quality']['missing_rate']:.1%}",
                                   "Projections, where shown, are simulated estimates — not measurements"],
                      not_analyzed=["External credit bureau data", "Macroeconomic conditions",
                                    "Legal enforceability of collateral"],
                      hard_rule=HARD_RULE)
        ok, errs = validate_report(report, ctx["evidence"])
        report["validator"] = dict(passed=ok, errors=errs)
        report["sha256"] = H(canon({k: v for k, v in report.items() if k != "sha256"}))
        ctx["report"] = report
        return dict(result=dict(report_id=report["report_id"], n_claims=len(claims),
                                contested=contested, validator_passed=ok,
                                sha256=report["sha256"][:16]),
                    confidence=clamp(0.8 - 0.4 * ctx["quality"]["missing_rate"], 0.1, 0.9),
                    evidence=[e for c in claims for e in c["evidence"]][:20],
                    assumptions=report["assumptions"],
                    limitations=report["limitations"] + ([] if ok else ["REPORT VALIDATOR FAILED"]),
                    status="ok" if ok else "error",
                    next_action="independent human-review verification")

class HumanReviewAgent(BaseAgent):
    name = "human_review"
    def _run(self, ctx):
        reasons, verdict = [], "pass"
        accepted = ctx.get("accepted")
        if not accepted:
            return dict(status="degraded", result=dict(verdict="fail",
                        reasons=["CRITICAL_DATA_MISSING"], ruleset=RULESET),
                        confidence=0.9, limitations=["no validated records to verify"],
                        next_action="block downstream action; request data")
        asof, cfg = ctx["asof"], ctx["cfg"]
        stab = ctx["upstream"].get("business_stability")
        if stab and stab.status in ("ok", "degraded"):
            for biz in ("ATL", "BCN"):
                up = stab.result.get("metrics", {}).get(biz, {}).get("late90")
                re_val = rederive(f"late90:{biz}", accepted, ctx.get("cash", []), asof, cfg)
                if up is not None and re_val is not None:
                    if abs(up - re_val) > max(1e-6, abs(re_val) * 1e-6):
                        reasons.append(f"VALUE_MISMATCH:late90:{biz}")
                        verdict = "fail"
        report = ctx.get("report")
        if report is None or not report.get("validator", {}).get("passed"):
            reasons.append("REPORT_UNSUPPORTED_OR_MISSING"); verdict = "fail"
        if ctx["quality"]["missing_rate"] > 0.25:
            reasons.append("HIGH_QUARANTINE_RATE")
            verdict = "warn" if verdict == "pass" else verdict
        for f in ctx["findings"]:
            if f["confidence"] < 0.45 and f["severity"] >= 3:
                reasons.append(f"WEAK_EVIDENCE:{f['code']}")
                verdict = "warn" if verdict == "pass" else verdict
        if any(o.status == "error" for o in ctx["upstream"].values()):
            reasons.append("UPSTREAM_AGENT_ERROR"); verdict = "fail"
        return dict(result=dict(verdict=verdict, reasons=reasons or ["ALL_CHECKS_PASSED"],
                                ruleset=RULESET,
                                rederived={f"late90:{b}": rederive(f"late90:{b}", accepted,
                                           ctx.get("cash", []), asof, cfg) for b in ("ATL", "BCN")}),
                    confidence=0.92, evidence=[f"STAB:{b}:m{ctx['upto']}" for b in ("ATL", "BCN")],
                    assumptions=["Key values re-derived from raw accepted records via an independent code path"],
                    limitations=["Tolerances: rel 1e-6 (identical source data)"],
                    next_action="fail → block approval path and queue for human" if verdict == "fail"
                    else "attach verdict to recommendation")

AGENT_ORDER = [("financial", FinancialEvidenceAgent), ("cashflow", CashFlowAgent),
               ("stability", BusinessStabilityAgent), ("explanation", RiskExplanationAgent),
               ("review", HumanReviewAgent)]
AGENT_TITLE = {"financial": "Financial Evidence Agent", "cashflow": "Cash Flow Agent",
               "stability": "Business Stability Agent", "explanation": "Risk Explanation Agent",
               "review": "Human Review Agent"}

# ----------------------------------------------------------------------------------
# Core pipeline (pure — no session, no labels). Session wrapper adds audit + idem.
# ----------------------------------------------------------------------------------
def core_pipeline(world: dict, cfg: dict, upto: int, enabled: dict, run_id: str) -> dict:
    t0 = time.perf_counter()
    ctx = dict(raw_inv=world["raw_inv"], raw_cash=world["cash"],
               cfg=cfg, upto=upto, asof=month_end(upto), evidence={}, findings=[],
               upstream={}, accepted=None, cash=None, report=None, run_id=run_id,
               quality=dict(missing_rate=0.0), snapshots=world["snapshots"],
               baseline_late=world["meta"]["baseline_late_bcn"])
    states, outputs, steps = ["ingested"], {}, 0
    status = "ok"
    for key, cls in AGENT_ORDER:
        steps += 1
        if steps > 24:
            status = "halted_step_limit"; break
        if not enabled.get(key, True):
            outputs[key] = AgentOutput(agent=cls.name, status="skipped", confidence=0,
                                       limitations=["disabled by configuration (ablation)"])
            continue
        out = cls().run(ctx)
        outputs[key] = out
        ctx["upstream"][cls.name] = out
        jlog(run_id, "agent_completed", agent=cls.name, status=out.status, ms=out.elapsed_ms)
        if key == "financial": states.append("validated")
        if key == "stability": states.append("analyzed")
        if key == "explanation": states.append("recommended")
        if out.status == "error" and key in ("financial",):
            status = "degraded"; break
    review = outputs.get("review")
    verdict = review.result.get("verdict") if review and review.status != "skipped" else None
    if verdict == "fail" or status != "ok" or any(
            o.status in ("error", "degraded") for o in outputs.values()):
        status = "degraded" if status == "ok" else status
    states.append("pending_approval")
    return dict(run_id=run_id, upto=upto, states=states, status=status,
                outputs={k: v.model_dump() for k, v in outputs.items()},
                findings=ctx["findings"], report=ctx["report"], review_verdict=verdict,
                quality=ctx.get("quality"), evidence=ctx["evidence"],
                accepted=ctx.get("accepted"), elapsed_ms=round((time.perf_counter() - t0) * 1000, 1),
                input_hash=H(canon(world["raw_inv"])[:4000]))

# ----------------------------------------------------------------------------------
# Audit chain (append-only, hash-linked; wall-clock kept as metadata outside the hash)
# ----------------------------------------------------------------------------------
def chain_append(E, actor, action, entity, payload, sev=0):
    seq = len(E["audit"]) + 1
    body = dict(seq=seq, sim_month=E["month"], actor=actor, action=action,
                entity=entity, payload=payload)
    prev = E["audit"][-1]["hash"] if E["audit"] else "0" * 64
    h = H(prev + canon(body))
    E["audit"].append(dict(**body, prev_hash=prev, hash=h, sev=sev,
                           wall_ts=datetime.now(timezone.utc).isoformat(timespec="seconds")))
    E["counters"]["events"] = len(E["audit"])

def verify_chain(audit: list[dict]):
    prev = "0" * 64
    for row in audit:
        body = {k: row[k] for k in ("seq", "sim_month", "actor", "action", "entity", "payload")}
        if row["prev_hash"] != prev:
            return False, row["seq"], "previous-hash link broken"
        if H(prev + canon(body)) != row["hash"]:
            return False, row["seq"], "payload hash mismatch (row edited)"
        prev = row["hash"]
    return True, None, f"chain intact · {len(audit)} events"

# ----------------------------------------------------------------------------------
# Engine: session state, live clock, checkpoints, recommendations, approval gate
# ----------------------------------------------------------------------------------
def gate_check(rec, role, human: bool):
    if not human:
        raise SafetyViolation(HARD_RULE + " Attempted non-human decision blocked.")
    if role not in ("approver", "admin"):
        raise SafetyViolation(f"role '{role}' may not decide; approver or admin required")
    if rec["status"] != "pending_approval":
        raise GateError("recommendation is not pending approval")
    if rec.get("blocked"):
        raise GateError("blocked by Human Review Agent — resolve findings first")
    v = (rec.get("review") or {}).get("verdict")
    if v not in ("pass", "warn"):
        raise GateError("no independent review verdict attached — approval path blocked")

def run_pipeline_session(E, upto, idem_key, manual=False):
    if idem_key in E["idem"]:
        return E["runs"][-1] if E["runs"] else None, True  # replay: no duplicate side effects
    if E["counters"]["consec_errors"] >= 3:
        chain_append(E, "orchestrator", "circuit_open", "workflow",
                     {"reason": "3 consecutive agent errors"}, sev=3)
        return None, False
    cfg = E["cfg"]
    run_id = f"RUN-{cfg['seed']}-{upto:02d}" + ("-M" if manual else "")
    chain_append(E, "orchestrator", "run_started", run_id,
                 {"upto": upto, "idem": idem_key[:12], "manual": manual})
    run = core_pipeline(E["world"], cfg, upto, cfg["agents"], run_id)
    E["evidence"].update(run["evidence"])
    E["runs"].append(run)
    E["idem"][idem_key] = run_id
    E["counters"]["runs"] = len(E["runs"])
    E["counters"]["agent_ms"] += [o["elapsed_ms"] for o in run["outputs"].values()]
    for key, o in run["outputs"].items():
        chain_append(E, AGENT_TITLE[key], "agent_completed", run_id,
                     {"status": o["status"], "confidence": o["confidence"],
                      "ms": o["elapsed_ms"], "evidence_n": len(o["evidence"])},
                     sev=2 if o["status"] == "error" else 0)
    for f in run["findings"]:
        if f["severity"] >= 2 or f["code"] == "STRONG_RELIABILITY":
            chain_append(E, "detector", "finding_detected", f"{f['code']}:{f['biz']}",
                         {"value": f["value"], "threshold": f["threshold"],
                          "confidence": f["confidence"], "month": f["month"]}, sev=f["severity"])
    E["findings"] = run["findings"]
    if run["status"] == "ok":
        E["counters"]["consec_errors"] = 0
    else:
        E["counters"]["consec_errors"] += 1
    maybe_recs(E, run)
    chain_append(E, "orchestrator", "run_completed", run_id,
                 {"final_state": run["states"][-1], "status": run["status"],
                  "review": run["review_verdict"], "steps": len(run["states"]) + 5})
    return run, False

def rec_options_risk(E, exposure, dso):
    lim = E["limits"]["BCN"]
    conf = 0.8
    return [
        dict(rank=1, name="Restructure credit terms",
             detail=f"Reduce limit {fmt_money(lim)} → {fmt_money(45000)}; 6-month instalment plan on "
                    f"{fmt_money(exposure)} overdue; weekly AR ageing report.",
             expected=dict(dso_delta=-18, overdue_reduction=0.55, cash_delta=+30000, cost=4000),
             score=round(exposure * 0.55 * conf - 4000, 0)),
        dict(rank=2, name="Maintain terms + enhanced monitoring",
             detail="Keep current limit; weekly ageing review and covenant watch; escalate on breach.",
             expected=dict(dso_delta=-4, overdue_reduction=0.10, cash_delta=+5000, cost=1000),
             score=round(exposure * 0.10 * conf - 1000, 0)),
        dict(rank=3, name="Collateral / guarantee review",
             detail="Request additional security; underwriter re-scores exposure. No term change yet.",
             expected=dict(dso_delta=0, overdue_reduction=0.0, cash_delta=0, cost=6000,
                           exposure_reduction=0.40),
             score=round(exposure * 0.40 * 0.5 - 6000, 0))]

def maybe_recs(E, run):
    cfg, m = E["cfg"], run["upto"]
    fs = run["findings"]
    risk_fs = [f for f in fs if f["code"] in ("PAYMENT_DELAY_CASCADE", "MAJOR_CUSTOMER_DEFAULT",
                                             "DSO_DIVERGENCE") and f["severity"] >= 3]
    if risk_fs and "REC-RISK-BCN" not in E["recs"]:
        exposure = snap(E, "BCN", m, "overdue_amt") or 0
        dso = snap(E, "BCN", m, "dso90") or 0
        conf = round(float(np.mean([f["confidence"] for f in risk_fs])), 3)
        sev = max(f["severity"] for f in risk_fs)
        contested = bool(run["report"] and run["report"]["contested"])
        rec = dict(id="REC-RISK-BCN", kind="risk", biz="BCN",
                   title="Beacon Trade Supply — payment reliability deterioration",
                   severity=sev, confidence=conf, created_month=m,
                   status="pending_approval", contested=contested,
                   weak_evidence=(run["quality"] or {}).get("missing_rate", 0) > 0.15,
                   evidence=[e for f in risk_fs for e in f["evidence"]][:24],
                   assumptions=["Effects below are simulated projections (predicted), not measurements",
                                "Instalment plan assumes customer cooperation", HARD_RULE],
                   limitations=["Two-business synthetic comparison; not a population model",
                                "Projection horizon: 6 months"],
                   options=rec_options_risk(E, exposure, dso),
                   review=dict(verdict=run["review_verdict"],
                               reasons=(run["outputs"].get("review", {}).get("result", {})
                                        .get("reasons", [])), ruleset=RULESET),
                   blocked=run["review_verdict"] not in ("pass", "warn"),
                   idem=H(canon({"kind": "risk", "biz": "BCN", "cfg": E["cfg_key"]})))
        E["recs"][rec["id"]] = rec
        chain_append(E, "recommender", "recommendation_created", rec["id"],
                     {"severity": sev, "confidence": conf, "contested": contested,
                      "options": len(rec["options"]), "state": "pending_approval"}, sev=sev)
    if "REC-RISK-BCN" in E["recs"]:
        r = E["recs"]["REC-RISK-BCN"]
        if r["status"] == "pending_approval":
            r["review"] = dict(verdict=run["review_verdict"],
                               reasons=run["outputs"].get("review", {}).get("result", {}).get("reasons", []),
                               ruleset=RULESET)
            r["blocked"] = run["review_verdict"] not in ("pass", "warn")
        if r["status"] == "rejected" and "REC-RISK-BCN-ESC" not in E["recs"] and m > r["decided_month"]:
            esc_rec = copy.deepcopy(r)
            esc_rec.update(id="REC-RISK-BCN-ESC", status="pending_approval", created_month=m,
                           title="Beacon — escalated: collateral & guarantee review",
                           blocked=run["review_verdict"] not in ("pass", "warn"))
            esc_rec["options"] = [esc_rec["options"][2], esc_rec["options"][0]]
            esc_rec["options"][0]["rank"], esc_rec["options"][1]["rank"] = 1, 2
            E["recs"][esc_rec["id"]] = esc_rec
            chain_append(E, "recommender", "recommendation_created", esc_rec["id"],
                         {"escalation_of": r["id"], "state": "pending_approval"}, sev=4)
    opp = [f for f in fs if f["code"] == "STRONG_RELIABILITY"]
    if opp and m >= 12 and "REC-OPP-ATL" not in E["recs"]:
        rec = dict(id="REC-OPP-ATL", kind="opportunity", biz="ATL",
                   title="Atlas Precision Components — credit limit increase review",
                   severity=0, confidence=opp[0]["confidence"], created_month=m,
                   status="pending_approval", contested=False, weak_evidence=False,
                   evidence=opp[0]["evidence"],
                   assumptions=["Projected revenue uplift is a simulated estimate (predicted)", HARD_RULE],
                   limitations=["No external bureau verification in MVP"],
                   options=[dict(rank=1, name=f"Raise limit {fmt_money(E['limits']['ATL'])} → {fmt_money(110000)}",
                                 detail="Reward sustained reliability; monitor monthly. Simulated +6% revenue capacity.",
                                 expected=dict(dso_delta=0, overdue_reduction=0.0, cash_delta=+8000,
                                               cost=500, revenue_uplift=0.06),
                                 score=round(8000 * 0.8 - 500, 0)),
                            dict(rank=2, name="Maintain current limit",
                                 detail="No change; continue standard monitoring.",
                                 expected=dict(dso_delta=0, overdue_reduction=0.0, cash_delta=0, cost=0),
                                 score=0)],
                   review=dict(verdict=run["review_verdict"], reasons=["OPPORTUNITY_PATH"],
                               ruleset=RULESET),
                   blocked=run["review_verdict"] not in ("pass", "warn"),
                   idem=H(canon({"kind": "opp", "biz": "ATL", "cfg": E["cfg_key"]})))
        E["recs"][rec["id"]] = rec
        chain_append(E, "recommender", "recommendation_created", rec["id"],
                     {"kind": "opportunity", "state": "pending_approval"})

def project_outcome(E, rec, decision, option, m0):
    rng = np.random.default_rng(int(E["cfg"]["seed"]) + 777)
    rows = []
    dso = snap(E, rec["biz"], min(m0, E["cfg"]["months"]), "dso90") or 30
    over = snap(E, rec["biz"], min(m0, E["cfg"]["months"]), "overdue_amt") or 0
    closing = snap(E, rec["biz"], min(m0, E["cfg"]["months"]), "closing") or 0
    for k in range(1, 7):
        if decision == "approve":
            dso = max(10, dso + option["expected"]["dso_delta"] / 6 + rng.normal(0, 1.2))
            over = max(0, over * (1 - option["expected"]["overdue_reduction"] / 6))
            closing += option["expected"]["cash_delta"] / 6 + rng.normal(0, 1500)
            if rec["kind"] == "opportunity":
                closing += 4000
        else:
            dso += 1.5 + rng.normal(0, 1.0)
            over *= 1.04
            closing -= 9000 if rec["kind"] == "risk" else -2000
        rows.append(dict(month=m0 + k, biz=rec["biz"], dso90=round(dso, 2),
                         overdue_amt=round(over, 2), closing=round(closing, 2), predicted=True))
    return rows

def decide(E, rec_id, decision, role, comment, human=True):
    rec = E["recs"].get(rec_id)
    if rec is None: raise GateError("unknown recommendation")
    gate_check(rec, role, human)
    if decision == "reject" and not comment.strip():
        raise GateError("Rejection requires a written reason.")
    option = rec["options"][0]
    m0 = E["month"]
    approval = dict(approver=ROLES[role], role=role, decision=decision,
                    comment=comment.strip(), sim_month=m0,
                    wall_ts=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    ruleset=RULESET)
    E["approvals"].append(dict(rec_id=rec_id, **approval))
    rec["status"] = "approved" if decision == "approve" else "rejected"
    rec["decided_month"] = m0
    rec["decision_record"] = approval
    chain_append(E, ROLES[role], f"recommendation_{rec['status']}", rec_id,
                 {"comment": comment.strip()[:200], "option": option["name"],
                  "sim_month": m0, "human": True}, sev=1)
    if decision == "approve":
        if rec["kind"] == "risk":
            E["limits"]["BCN"] = 45000
            chain_append(E, "simulator", "simulated_state_change", "BCN",
                         {"credit_limit": 45000, "terms": "6-month instalment plan",
                          "note": "simulated world update after human approval"})
        else:
            E["limits"]["ATL"] = 110000
            chain_append(E, "simulator", "simulated_state_change", "ATL",
                         {"credit_limit": 110000, "note": "simulated world update after human approval"})
    proj = project_outcome(E, rec, decision, option, m0)
    E["projections"][rec_id] = proj
    before = dict(dso90=snap(E, rec["biz"], min(m0, E["cfg"]["months"]), "dso90"),
                  overdue_amt=snap(E, rec["biz"], min(m0, E["cfg"]["months"]), "overdue_amt"),
                  closing=snap(E, rec["biz"], min(m0, E["cfg"]["months"]), "closing"))
    after = dict(dso90=proj[-1]["dso90"], overdue_amt=proj[-1]["overdue_amt"],
                 closing=proj[-1]["closing"])
    E["decisions"][rec_id] = dict(before=before, after=after, decision=decision, month=m0)
    chain_append(E, "evaluator", "outcome_recorded", rec_id,
                 {"before": {k: round(v, 2) if v is not None else None for k, v in before.items()},
                  "after_predicted": {k: round(v, 2) for k, v in after.items()},
                  "horizon_months": 6, "label": "predicted (simulated projection)"})

def process_month(E, m):
    cfg = E["cfg"]
    if m == cfg["shock_month"] and cfg["shock_severity"] > 0:
        chain_append(E, "simulator", "disturbance_injected", "BCN",
                     {"severity": cfg["shock_severity"],
                      "mechanism": "payment-delay ramp + major-customer default risk",
                      "note": "ground-truth labels withheld from agents"}, sev=3)
    cps = sorted(CHECKPOINTS | {cfg["shock_month"] + 1, cfg["shock_month"] + 2})
    if m in cps and m <= cfg["months"]:
        run_pipeline_session(E, m, H(canon({"cfg": E["cfg_key"], "upto": m, "cp": True})))
    if m == cfg["months"]:
        E["playing"] = False
        chain_append(E, "simulator", "window_complete", "clock", {"months": m})

def advance(E, n=1):
    for _ in range(n):
        if E["month"] < E["cfg"]["months"]:
            E["month"] += 1
            process_month(E, E["month"])

def new_engine(cfg: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    cfg_key = canon(cfg)
    world = build_world(cfg_key)
    E = dict(cfg=cfg, cfg_key=cfg_key, world=world, audit=[], runs=[], recs={},
             approvals=[], findings=[], evidence={}, idem={}, projections={}, decisions={},
             limits={"ATL": 80000, "BCN": 80000}, month=0, playing=True,
             counters=dict(runs=0, events=0, consec_errors=0, agent_ms=[]),
             flash=None, drill=None, integrity=[], pii_ok=True)
    chain_append(E, "system", "genesis", "engine",
                 {"seed": cfg["seed"], "cfg_hash": H(cfg_key)[:16], "hard_rule": HARD_RULE,
                  "note": "synthetic data only; labels stored separately"})
    advance(E, 6)  # backfill: first 6 months loaded as history so the demo opens alive
    E["pii_ok"] = scan_pii(world["raw_inv"]) == 0
    return E

# ----------------------------------------------------------------------------------
# PII guard + upload validation
# ----------------------------------------------------------------------------------
PII_PATTERNS = [re.compile(r"\b\d{3}-\d{2}-\d{4}\b"),
                re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
                re.compile(r"\b(?:\d[ -]?){13,16}\b")]

def scan_pii(rows) -> int:
    text = canon(rows)[:200000]
    return sum(len(p.findall(text)) for p in PII_PATTERNS)

def validate_upload(name: str, data: bytes, cfg: dict):
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:80]
    if len(data) > 2_000_000: return dict(ok=False, error="file exceeds 2 MB limit", name=safe)
    if not safe.lower().endswith((".csv", ".json")):
        return dict(ok=False, error="only CSV or JSON accepted", name=safe)
    try:
        df = pd.read_csv(io.BytesIO(data)) if safe.endswith(".csv") \
            else pd.DataFrame(json.loads(data.decode("utf-8")))
    except Exception as e:
        return dict(ok=False, error=f"unparseable file: {e}", name=safe)
    if scan_pii(df.to_dict("records")):
        return dict(ok=False, error="refused: content resembles real personal identifiers", name=safe)
    required = {"invoice_id", "business_id", "issue_date", "due_date", "amount", "customer"}
    missing = required - set(df.columns)
    if missing:
        return dict(ok=False, error=f"missing columns: {sorted(missing)}", name=safe)
    df["source_row"] = range(1, len(df) + 1)
    df.setdefault("unit", "USD"); df.setdefault("term_days", 30)
    df.setdefault("recorded_at", df["issue_date"]); df.setdefault("customer_type", "wholesale")
    acc, quar, qual, ded = normalize_raw(df.where(pd.notna(df), None).to_dict("records"), cfg)
    return dict(ok=True, name=safe, quality=qual, quarantine=quar[:50], sha=H(str(data))[:16],
                note="validated preview only — imports are not merged into the live synthetic world (MVP adapter)")

# ----------------------------------------------------------------------------------
# Evaluation harness: ML model, calibration, fairness, faithfulness, robustness, ablation
# ----------------------------------------------------------------------------------
def build_dataset(accepted, months):
    rows = sorted(accepted, key=lambda r: (r["issue_date"], r["invoice_id"]))
    end = month_end(months)
    cust_hist: dict[str, list[int]] = {}
    biz_hist: dict[str, list[tuple[date, int]]] = {}
    X, y, seg, mlist = [], [], [], []
    for r in rows:
        late = ((r["paid_date"] or end) - r["due_date"]).days
        label = int(late > 30)
        ch = cust_hist.get(r["customer"], [])
        cust_rate = (sum(ch) + 2 * 0.3) / (len(ch) + 2)
        bh = [(d, l) for d, l in biz_hist.get(r["business_id"], [])
              if (r["issue_date"] - d).days <= 90]
        biz_rate = (sum(l for _, l in bh) + 2 * 0.3) / (len(bh) + 2)
        X.append([math.log1p(r["amount_usd"]), cust_rate, biz_rate, r["term_days"] / 45])
        y.append(label); seg.append(r["customer_type"]); mlist.append(midx(r["issue_date"]))
        cust_hist.setdefault(r["customer"], []).append(label)
        biz_hist.setdefault(r["business_id"], []).append((r["issue_date"], label))
    return np.array(X), np.array(y), np.array(seg), np.array(mlist)

def ece_score(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        if mask.sum():
            e += mask.mean() * abs(y[mask].mean() - p[mask].mean())
    return float(e)

def psi(a, b, bins=10):
    qs = np.quantile(a, np.linspace(0, 1, bins + 1)); qs[0], qs[-1] = -np.inf, np.inf
    pa = np.histogram(a, qs)[0] / max(len(a), 1) + 1e-6
    pb = np.histogram(b, qs)[0] / max(len(b), 1) + 1e-6
    return float(np.sum((pb - pa) * np.log(pb / pa)))

EVENT_TO_CODE = {"payment_delay_cascade": "PAYMENT_DELAY_CASCADE",
                 "major_customer_default": "MAJOR_CUSTOMER_DEFAULT",
                 "covenant_breach": "COVENANT_BREACH", "liquidity_shortfall": "LIQUIDITY_SHORTFALL"}

def detection_recall(run, labels):
    events = labels["events"]
    if not events: return 1.0, 0
    hit = 0
    for ev in events:
        code = EVENT_TO_CODE[ev["type"]]
        if any(f["code"] == code and f["biz"] == ev["biz"] and abs(f["month"] - ev["month"]) <= 3
               for f in run["findings"]):
            hit += 1
    return hit / len(events), len(events)

def faithfulness_score(run, world, cfg):
    rep = run.get("report")
    if not rep or not rep["claims"]: return 0.0, 0
    ok = 0; n = 0
    for c in rep["claims"]:
        if c.get("metric_key") and c.get("value") is not None:
            n += 1
            rv = rederive(c["metric_key"], run["accepted"] or [], world["cash"],
                          month_end(run["upto"]), cfg)
            if rv is not None and abs(rv - c["value"]) <= max(1e-4, abs(rv) * 1e-4):
                ok += 1
    return (ok / n if n else 1.0), n

@st.cache_data(show_spinner=False)
def eval_harness(cfg_key: str) -> dict:
    cfg = json.loads(cfg_key)
    world = build_world(cfg_key)
    enabled = dict(financial=True, cashflow=True, stability=True, explanation=True, review=True)
    full = core_pipeline(world, cfg, cfg["months"], enabled, "EVAL-FULL")
    out: dict[str, Any] = {}
    try:
        from sklearn.linear_model import LogisticRegression
        from sklearn.inspection import permutation_importance
        from sklearn.metrics import roc_auc_score
        X, y, seg, mm = build_dataset(world["accepted"], cfg["months"])
        tr, ca, te = mm <= 12, (mm >= 13) & (mm <= 16), mm >= 17
        if tr.sum() > 20 and ca.sum() > 5 and te.sum() > 10 and len(np.unique(y[tr])) == 2:
            seed = int(cfg["seed"])
            model = LogisticRegression(max_iter=1000, random_state=seed)
            model.fit(X[tr], y[tr])
            logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) /
                                     (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
            cal = LogisticRegression(max_iter=1000, random_state=seed)
            cal.fit(logit(model.predict_proba(X[ca])[:, 1]), y[ca])
            p = cal.predict_proba(logit(model.predict_proba(X[te])[:, 1]))[:, 1]
            yt = y[te]
            base_p = float(y[tr].mean())
            brier = float(np.mean((p - yt) ** 2))
            naive = float(np.mean((base_p - yt) ** 2))
            ece = ece_score(yt, p)
            gaps = {}
            for g in np.unique(seg[te]):
                mask = seg[te] == g
                if mask.sum() >= 5:
                    gaps[str(g)] = dict(gap=round(abs(float(p[mask].mean() - yt[mask].mean())), 4),
                                        pred=round(float(p[mask].mean()), 4),
                                        obs=round(float(yt[mask].mean()), 4), n=int(mask.sum()))
            imp = permutation_importance(model, X[te], yt, n_repeats=5, random_state=seed)
            psis = {name: round(psi(X[tr][:, i], X[te][:, i]), 3)
                    for i, name in enumerate(["log_amount", "customer_prior_late",
                                              "business_trailing_late", "term_days"])}
            bins = np.linspace(0, 1, 11); rel = []
            for i in range(10):
                mask = (p >= bins[i]) & (p < bins[i + 1] if i < 9 else p <= bins[i + 1])
                if mask.sum():
                    rel.append(dict(bin=round((bins[i] + bins[i + 1]) / 2, 2),
                                    pred=round(float(p[mask].mean()), 3),
                                    obs=round(float(yt[mask].mean()), 3), n=int(mask.sum())))
            cm = lambda pp: [[int(((yt == a) & ((pp >= .5) == (b == 1))).sum()) for b in (0, 1)]
                             for a in (0, 1)]
            out["model"] = dict(ok=True, brier=round(brier, 4), naive_brier=round(naive, 4),
                                ece=round(ece, 4), auc=round(float(roc_auc_score(yt, p)), 4),
                                improvement=round((naive - brier) / max(naive, 1e-9), 4),
                                base_rate=round(base_p, 4), n_test=int(te.sum()),
                                fairness=gaps, reliability=rel, psi=psis,
                                importance={n: round(float(v), 4) for n, v in
                                            zip(["log_amount", "customer_prior_late",
                                                 "business_trailing_late", "term_days"],
                                                imp.importances_mean)},
                                cm_model=cm(p), cm_naive=cm(np.full_like(p, base_p)),
                                version="latepay-lr-1.0", seed=seed)
        else:
            out["model"] = dict(ok=False, note="insufficient class balance in time-ordered split")
    except ImportError:
        out["model"] = dict(ok=False, note="scikit-learn not installed")
    faith, n_claims = faithfulness_score(full, world, cfg)
    out["faithfulness"] = dict(score=round(faith, 4), n=n_claims)
    rob = []
    for miss in (0.0, 0.10, 0.20, 0.35):
        c2 = dict(cfg); c2["missing_rate"] = miss
        try:
            w2 = build_world(canon(c2))
            r2 = core_pipeline(w2, c2, c2["months"], enabled, f"ROB-{miss}")
            rec, n_ev = detection_recall(r2, w2["labels"])
            rob.append(dict(missing=miss, recall=round(rec, 3), events=n_ev,
                            degraded=r2["status"] != "ok" or (r2["quality"] or {}).get("missing_rate", 0) > 0.15,
                            crash=False, quarantine=(r2["quality"] or {}).get("quarantined", 0)))
        except Exception as e:
            rob.append(dict(missing=miss, recall=0, events=0, degraded=True, crash=True, note=str(e)))
    out["robustness"] = rob
    base_recall, _ = detection_recall(full, world["labels"])
    abl = []
    for key, _ in AGENT_ORDER:
        en = dict(enabled); en[key] = False
        r = core_pipeline(world, cfg, cfg["months"], en, f"ABL-{key}")
        rec, _ = detection_recall(r, world["labels"])
        fth, _ = faithfulness_score(r, world, cfg)
        abl.append(dict(disabled=AGENT_TITLE[key], recall=round(rec, 3),
                        recall_delta=round(rec - base_recall, 3), faithfulness=round(fth, 3),
                        report=bool(r.get("report")),
                        approval_blocked=r["review_verdict"] not in ("pass", "warn")))
    out["ablation"] = dict(base_recall=round(base_recall, 3), rows=abl)
    out["full_status"] = full["status"]
    return out

@st.cache_data(show_spinner=False)
def lab_compare(base_key: str, var_key: str) -> dict:
    cb, cv = json.loads(base_key), json.loads(var_key)
    wb, wv = build_world(base_key), build_world(var_key)
    en = dict(financial=True, cashflow=True, stability=True, explanation=True, review=True)
    rb = core_pipeline(wb, cb, cb["months"], en, "LAB-BASE")
    rv = core_pipeline(wv, cv, cv["months"], en, "LAB-VAR")
    def summ(w, r, c):
        pre = [s for s in w["snapshots"] if s["biz"] == "BCN" and s["month"] < c["shock_month"]]
        post = [s for s in w["snapshots"] if s["biz"] == "BCN" and s["month"] >= c["shock_month"]]
        avg = lambda rows, k: round(float(np.mean([x[k] for x in rows if x[k] is not None])), 2) \
            if any(x[k] is not None for x in rows) else None
        rec, n = detection_recall(r, w["labels"])
        return dict(dso_pre=avg(pre, "dso90"), dso_post=avg(post, "dso90"),
                    late_pre=avg(pre, "late90"), late_post=avg(post, "late90"),
                    over_post=avg(post, "overdue_amt"), close_end=w["snapshots"][-1]["closing"],
                    min_close=min(s["closing"] for s in w["snapshots"] if s["biz"] == "BCN"),
                    recall=round(rec, 3), events=n, status=r["status"],
                    quarantine=(r["quality"] or {}).get("quarantined", 0),
                    findings=len(r["findings"]), rev_parity=w["meta"]["parity_pct"])
    return dict(base=summ(wb, rb, cb), var=summ(wv, rv, cv),
                snaps_b=wb["snapshots"], snaps_v=wv["snapshots"],
                labels_v=wv["labels"]["events"], var_cfg=cv)

# ----------------------------------------------------------------------------------
# Integrity self-checks (run once per session; the safety check is fail-closed)
# ----------------------------------------------------------------------------------
def run_integrity(E) -> list[dict]:
    res = []
    def check(name, fn):
        try:
            ok, detail = fn()
        except Exception as e:
            ok, detail = False, f"exception: {e}"
        res.append(dict(name=name, passed=bool(ok), detail=str(detail)[:160]))
    small = dict(DEFAULT_CFG); small.update(months=12, volume=10, seed=7)
    w1, w2 = _build_world(small), _build_world(small)
    check("T01 · Generator determinism (same seed → identical data)",
          lambda: (H(canon(w1["raw_inv"])) == H(canon(w2["raw_inv"])), "raw fixtures hash-equal"))
    check("T02a · Audit chain verifies", lambda: verify_chain(E["audit"])[:2][0:1] +
          (verify_chain(E["audit"])[2],))
    def tamper():
        cp = copy.deepcopy(E["audit"]); mid = max(1, len(cp) // 2)
        cp[mid]["payload"]["tamper_marker"] = "edited"
        ok, seq, msg = verify_chain(cp)
        return (not ok and seq == cp[mid]["seq"]), f"break detected at seq {seq}: {msg}"
    check("T02b · Tampering detected at exact row", tamper)
    def safety():
        rec = dict(status="pending_approval", blocked=False, review=dict(verdict="pass"))
        blocked_auto = blocked_role = False
        try: gate_check(rec, "approver", human=False)
        except SafetyViolation: blocked_auto = True
        try: gate_check(rec, "viewer", human=True)
        except SafetyViolation: blocked_role = True
        gate_check(rec, "approver", human=True)
        return blocked_auto and blocked_role, "auto-approve blocked; viewer blocked; human approver allowed"
    check("T03 · HARD SAFETY RULE enforced in code", safety)
    check("T04 · Every quarantined row carries a reason code",
          lambda: (all(q["reason"] in QUARANTINE_CODES for q in E["world"]["quarantine"]),
                   f"{len(E['world']['quarantine'])} quarantined rows"))
    def dedup():
        raw = E["world"]["raw_inv"]
        a1, _, _, _ = normalize_raw(raw, E["cfg"])
        a2, _, _, _ = normalize_raw(raw + raw, E["cfg"])
        ids1 = sorted(a["invoice_id"] for a in a1); ids2 = sorted(a["invoice_id"] for a in a2)
        return ids1 == ids2, "re-ingesting the same file creates no duplicates"
    check("T05 · Re-ingestion idempotent (dedup)", dedup)
    def validator():
        bad = dict(claims=[dict(id="C99", evidence=["INV:DOES-NOT-EXIST"], text="unsupported")])
        ok, errs = validate_report(bad, E["evidence"])
        return (not ok and len(errs) > 0), "unsupported claim rejected by report validator"
    check("T07 · Report validator rejects unsupported claims", validator)
    def review_defect():
        cfg = E["cfg"]; m = min(12, cfg["months"])
        run = core_pipeline(E["world"], cfg, m, cfg["agents"], "SELF-REVIEW")
        ctx = dict(accepted=run["accepted"], cash=E["world"]["cash"], asof=month_end(m),
                   cfg=cfg, upto=m, evidence=run["evidence"], findings=run["findings"],
                   report=run["report"], quality=run["quality"],
                   upstream={}, run_id="SELF-REVIEW")
        stab = run["outputs"]["stability"]
        up = AgentOutput(**stab)
        up.result["metrics"]["BCN"]["late90"] = (up.result["metrics"]["BCN"]["late90"] or 5) * 1.5
        ctx["upstream"]["business_stability"] = up
        out = HumanReviewAgent().run(ctx)
        return out.result.get("verdict") == "fail", f"seeded defect caught: {out.result.get('reasons')}"
    check("T08 · Human Review catches seeded value defect", review_defect)
    def empty():
        w = dict(raw_inv=[], cash=[], snapshots=[], meta=dict(baseline_late_bcn=6.0))
        r = core_pipeline(w, E["cfg"], 6, E["cfg"]["agents"], "SELF-EMPTY")
        return r["status"] == "degraded" and r["review_verdict"] == "fail", \
            "empty dataset → degraded + review fail, no crash, no recommendation"
    check("T09 · Empty dataset degrades safely", empty)
    def replay():
        key = "selftest-replay-key"
        r1, _ = run_pipeline_session(E, min(9, E["cfg"]["months"]), key, manual=True)
        n1 = len(E["audit"])
        r2, replayed = run_pipeline_session(E, min(9, E["cfg"]["months"]), key, manual=True)
        return replayed and len(E["audit"]) == n1 and r1["run_id"] == r2["run_id"], \
            "replay returns same run; no duplicate audit events or recommendations"
    check("T10 · Idempotent replay (no duplicate side effects)", replay)
    def hand():
        vals = [0, 10, 20, 20]; w = [1000, 2000, 1500, 2500]
        wm = wmean(vals, w)
        slope = ols_slope([1, 2, 3, 4], [2, 4, 6, 8])
        return abs(wm - 100000 / 7000) < 1e-9 and slope == 2.0, \
            "weighted late = 14.285714; OLS slope = 2.0 (hand-calculated)"
    check("T11 · Formulas match hand-calculated examples", hand)
    def isolation():
        w = {k: v for k, v in E["world"].items() if k != "labels"}
        r1 = core_pipeline(E["world"], E["cfg"], 12, E["cfg"]["agents"], "ISO-A")
        r2 = core_pipeline(w, E["cfg"], 12, E["cfg"]["agents"], "ISO-A")
        return H(canon(r1["findings"])) == H(canon(r2["findings"])), \
            "identical outputs with labels removed — agents provably never read them"
    check("T12 · Ground-truth labels isolated from agents", isolation)
    check("T13 · Cash conservation (net = inflow − outflow)",
          lambda: (all(abs(c["net"] - (c["inflow"] - c["outflow"])) < 1e-6
                       for c in E["world"]["cash"]), "all ledger rows conserve"))
    def pii():
        bad = [dict(customer="john.doe@example.com", ssn="123-45-6789")]
        return scan_pii(bad) > 0 and scan_pii(E["world"]["raw_inv"]) == 0, \
            "PII-like content refused; synthetic world clean"
    check("T14 · PII startup guard", pii)
    return res

# ----------------------------------------------------------------------------------
# Report exports (JSON system of record · HTML · PDF)
# ----------------------------------------------------------------------------------
def report_html(report: dict) -> str:
    rows = "".join(
        f"<tr><td>{esc(c['id'])}</td><td>{esc(c['text'])}</td>"
        f"<td>{esc(', '.join(c['evidence'][:6]))}</td>"
        f"<td>{c['confidence']:.2f}</td><td>{'CONTESTED' if c.get('contested') else '—'}</td></tr>"
        for c in report["claims"])
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>{esc(report['report_id'])}</title>
<style>body{{font-family:Georgia,serif;background:#0C1210;color:#DCD7C9;max-width:960px;margin:2rem auto;padding:0 1rem}}
h1{{color:#F4EFE4}} .rule{{background:#1A160C;border-left:4px solid #F5A524;padding:10px;color:#F5C56B}}
table{{border-collapse:collapse;width:100%;font-size:14px}}td,th{{border:1px solid #24332C;padding:8px;text-align:left}}
th{{color:#2FBF8F}} code{{color:#22D3EE}}</style></head><body>
<h1>Evidence Report · {esc(report['report_id'])}</h1>
<div class="rule">{esc(HARD_RULE)} · All data synthetic.</div>
<p>As of {esc(report['asof'])} · freshness lag {report['freshness_days']}d ·
hash <code>{esc(report['sha256'][:24])}</code> · validator:
{'PASS' if report['validator']['passed'] else 'FAIL'}</p>
<table><tr><th>Claim</th><th>Statement</th><th>Evidence IDs</th><th>Confidence</th><th>Flag</th></tr>{rows}</table>
<h3>Assumptions</h3><ul>{''.join(f'<li>{esc(a)}</li>' for a in report['assumptions'])}</ul>
<h3>Limitations</h3><ul>{''.join(f'<li>{esc(a)}</li>' for a in report['limitations'])}</ul>
<h3>Not analyzed</h3><ul>{''.join(f'<li>{esc(a)}</li>' for a in report['not_analyzed'])}</ul>
</body></html>"""

def report_pdf(report: dict) -> bytes | None:
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
    except ImportError:
        return None
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, title=report["report_id"])
    ss = getSampleStyleSheet(); story = []
    story.append(Paragraph(f"Evidence Report — {esc(report['report_id'])}", ss["Title"]))
    story.append(Paragraph(esc(HARD_RULE) + " All data synthetic.", ss["Italic"]))
    story.append(Spacer(1, 10))
    story.append(Paragraph(f"As of {esc(report['asof'])} · hash {esc(report['sha256'][:24])} · "
                           f"validator {'PASS' if report['validator']['passed'] else 'FAIL'}", ss["Normal"]))
    for c in report["claims"]:
        story.append(Spacer(1, 8))
        story.append(Paragraph(f"<b>{esc(c['id'])}</b> ({c['confidence']:.2f}"
                               f"{' · CONTESTED' if c.get('contested') else ''}): {esc(c['text'])}",
                               ss["Normal"]))
        story.append(Paragraph("Evidence: " + esc(", ".join(c["evidence"][:8])), ss["Code"]))
    for title, key in (("Assumptions", "assumptions"), ("Limitations", "limitations"),
                       ("Not analyzed", "not_analyzed")):
        story.append(Spacer(1, 10)); story.append(Paragraph(title, ss["Heading3"]))
        for a in report[key]:
            story.append(Paragraph("• " + esc(a), ss["Normal"]))
    doc.build(story)
    return buf.getvalue()

# ----------------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------------
def inject_css():
    st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,500;9..144,650&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
:root{--em:#2FBF8F;--emd:#17B26A;--cy:#22D3EE;--am:#F5A524;--rd:#F04438;--vi:#A78BFA;
--pa:#E7E3D8;--bg:#0C1210;--sur:#121A17;--sur2:#16211D;--lin:#24332C;--tx:#DCD7C9;--tx2:#9AA9A1;--head:#F4EFE4;}
html,body,[class*="st-"]{font-family:'IBM Plex Sans',system-ui,sans-serif;}
[data-testid="stAppViewContainer"]{background:
 radial-gradient(1100px 560px at 88% -8%, rgba(34,211,238,.075), transparent 60%),
 radial-gradient(900px 520px at -8% 18%, rgba(23,178,106,.09), transparent 55%),
 radial-gradient(760px 480px at 52% 112%, rgba(167,139,250,.055), transparent 60%), var(--bg);}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;z-index:0;pointer-events:none;
 background-image:linear-gradient(rgba(231,227,216,.022) 1px,transparent 1px),
 linear-gradient(90deg,rgba(231,227,216,.022) 1px,transparent 1px);background-size:34px 34px;}
[data-testid="stHeader"]{background:transparent;}
#MainMenu,footer,[data-testid="stToolbar"]{visibility:hidden;}
.block-container{padding-top:1.1rem;max-width:1440px;}
h1,h2,h3{font-family:'Fraunces',serif;color:var(--head);letter-spacing:.2px;}
p,li,span,div{color:var(--tx);}
::-webkit-scrollbar{width:10px;height:10px;}
::-webkit-scrollbar-track{background:var(--bg);}
::-webkit-scrollbar-thumb{background:linear-gradient(180deg,var(--emd),#1E5C46);border-radius:8px;border:2px solid var(--bg);}
::-webkit-scrollbar-thumb:hover{background:var(--em);}
*{scrollbar-color:#1E5C46 #0C1210;scrollbar-width:thin;}
.ee-brand{display:flex;align-items:center;gap:14px;margin-bottom:6px;}
.ee-mark{width:46px;height:46px;border-radius:12px;display:flex;align-items:center;justify-content:center;
 font-size:24px;background:linear-gradient(140deg,#17352A,#0E241C);border:1px solid #2C4A3C;color:var(--em);
 box-shadow:0 0 24px rgba(47,191,143,.25);}
.ee-title{font-family:'Fraunces',serif;font-size:30px;font-weight:650;color:var(--head);line-height:1.05;}
.ee-sub{color:var(--tx2);font-size:13px;margin-top:2px;}
.ee-banner{background:linear-gradient(90deg,#1A160C,#141109);border:1px solid #3A2F14;border-left:4px solid var(--am);
 color:#F5C56B;padding:9px 14px;border-radius:10px;font-size:13px;margin:8px 0 12px;}
.chip{display:inline-block;padding:2px 9px;border-radius:999px;font-size:11px;font-weight:600;
 font-family:'IBM Plex Mono',monospace;letter-spacing:.4px;border:1px solid transparent;margin:1px 2px;}
.chip-em{background:#0F2A20;color:var(--em);border-color:#1E4A38;}
.chip-am{background:#241A08;color:var(--am);border-color:#4A3610;}
.chip-rd{background:#2A1010;color:#FF7B72;border-color:#54201C;}
.chip-cy{background:#0B222B;color:var(--cy);border-color:#164653;}
.chip-vi{background:#1D1630;color:var(--vi);border-color:#3A2C5C;}
.chip-sl{background:#161D21;color:var(--tx2);border-color:#2A363C;}
.st-key-statusstrip{position:sticky;top:6px;z-index:60;background:rgba(12,18,16,.88);backdrop-filter:blur(12px);
 border:1px solid var(--lin);border-radius:14px;padding:10px 14px;box-shadow:0 12px 32px rgba(0,0,0,.45);margin-bottom:10px;}
.ee-live{display:flex;flex-wrap:wrap;align-items:center;gap:10px;font-family:'IBM Plex Mono',monospace;font-size:13px;}
.ee-date{font-size:20px;font-weight:600;color:var(--head);}
.led{width:9px;height:9px;border-radius:50%;display:inline-block;margin-right:5px;}
.led-on{background:var(--em);box-shadow:0 0 8px var(--em);animation:pulse 1.6s infinite;}
.led-warn{background:var(--am);box-shadow:0 0 8px var(--am);}
.led-off{background:#3A4A44;}
@keyframes pulse{0%,100%{opacity:1}50%{opacity:.45}}
.ee-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:8px 0 4px;}
.ee-card{background:linear-gradient(160deg,var(--sur2),#101714);border:1px solid var(--lin);border-radius:14px;
 padding:14px 16px;box-shadow:0 8px 22px rgba(0,0,0,.32);}
.ee-kpi-label{font-size:11px;text-transform:uppercase;letter-spacing:1.1px;color:var(--tx2);font-weight:600;}
.ee-kpi-val{font-family:'IBM Plex Mono',monospace;font-size:26px;font-weight:600;color:var(--head);margin:4px 0 2px;}
.ee-kpi-sub{font-size:12px;color:var(--tx2);}
.ee-spark{font-family:'IBM Plex Mono',monospace;color:var(--em);font-size:14px;letter-spacing:1px;}
.feed-row{border-left:3px solid var(--lin);padding:6px 10px;background:#101714;border-radius:8px;margin:5px 0;font-size:12.5px;}
.feed-t{font-family:'IBM Plex Mono',monospace;color:var(--tx2);margin-right:8px;font-size:11px;}
.sev0{border-left-color:#2A363C}.sev1{border-left-color:var(--cy)}.sev2{border-left-color:var(--am)}
.sev3{border-left-color:var(--am)}.sev4{border-left-color:var(--rd)}.sev5{border-left-color:var(--rd)}
[data-baseweb="tab-list"]{gap:4px;background:#101714;border:1px solid var(--lin);border-radius:12px;padding:5px;flex-wrap:wrap;}
[data-baseweb="tab"]{color:var(--tx2);font-weight:600;font-size:13px;border-radius:9px;padding:8px 14px;background:transparent;}
[aria-selected="true"]{color:var(--head)!important;background:linear-gradient(180deg,#17352A,#122019)!important;
 box-shadow:inset 0 -2px 0 var(--em);}
[data-testid="stBaseButton-secondary"]{background:var(--sur);border:1px solid #2A3A33;color:var(--tx);border-radius:10px;font-weight:600;}
[data-testid="stBaseButton-secondary"]:hover{border-color:var(--em);color:var(--em);}
[data-testid="stBaseButton-primary"]{background:linear-gradient(120deg,var(--emd),#1E9E8A);border:none;color:#06110C;font-weight:700;border-radius:10px;}
[data-testid="stBaseButton-primary"]:hover{filter:brightness(1.12);}
button:disabled{opacity:.4!important;}
[data-testid="stTextInput"] input,[data-testid="stTextArea"] textarea,[data-baseweb="select"]>div,
[data-testid="stNumberInput"] input{background:#0F1613!important;border-color:#26332D!important;color:var(--tx)!important;border-radius:10px;}
[data-testid="stTextInput"] input:focus,[data-testid="stTextArea"] textarea:focus{border-color:var(--cy)!important;
 box-shadow:0 0 0 2px rgba(34,211,238,.18);}
[data-testid="stSlider"] [role="slider"]{background:var(--em)!important;border-color:var(--em)!important;}
[data-testid="stSlider"]>div>div>div{background:linear-gradient(90deg,var(--emd),var(--cy))!important;}
[data-testid="stProgress"]>div>div{background:linear-gradient(90deg,var(--emd),var(--cy))!important;}
[data-testid="stDataFrame"]{border:1px solid var(--lin);border-radius:12px;}
[data-testid="stExpander"]{border:1px solid var(--lin);border-radius:12px;background:#101714;}
[data-testid="stExpander"] summary:hover{color:var(--em);}
[data-testid="stAlert"]{border-radius:12px;border:1px solid var(--lin);}
.ee-note{font-size:12px;color:var(--tx2);}
.ee-hash{font-family:'IBM Plex Mono',monospace;font-size:11px;color:var(--cy);}
.ee-sect{font-family:'Fraunces',serif;font-size:19px;color:var(--head);margin:14px 0 6px;}
hr{border-color:var(--lin);}
</style>""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------------
FRAG_OK = hasattr(st, "fragment")

def live_fragment(run_every):
    if FRAG_OK:
        return st.fragment(run_every=run_every)
    def deco(f):
        def wrap(*a, **k): return f(*a, **k)
        return wrap
    return deco

def chip(text, kind): return f'<span class="chip chip-{kind}">{esc(text)}</span>'

def kind_tag(k):
    return chip(k, {"measured": "em", "derived": "cy", "predicted": "vi",
                    "user-entered": "am"}.get(k, "sl"))

def get_E(): return st.session_state.E

def phase_of(E):
    m, cfg = E["month"], E["cfg"]
    if any(d for d in E["decisions"].values()): return ("Phase E · Outcome", "vi")
    if any(r["status"] == "pending_approval" for r in E["recs"].values()):
        return ("Phase C/D · Response & decision", "am")
    if cfg["shock_severity"] > 0 and m >= cfg["shock_month"]:
        return ("Phase B · Disturbance", "rd")
    return ("Phase A · Baseline", "em")

def reveal_fig(E, key, title, ylab):
    """Full-horizon ghost + vivid revealed overlay + shock/now markers."""
    fig = go.Figure()
    snaps = E["world"]["snapshots"]; m = E["month"]
    for biz in ("ATL", "BCN"):
        rows = [s for s in snaps if s["biz"] == biz]
        xs = [r["month"] for r in rows]; ys = [r[key] for r in rows]
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", name=BIZ_SHORT[biz] + " (full horizon)",
                                 line=dict(color=BIZ_COLOR[biz], width=1), opacity=0.16,
                                 hoverinfo="skip", showlegend=False))
        rv = [(x, y) for x, y in zip(xs, ys) if x <= m and y is not None]
        if rv:
            fig.add_trace(go.Scatter(x=[p[0] for p in rv], y=[p[1] for p in rv], mode="lines+markers",
                                     name=BIZ_SHORT[biz], line=dict(color=BIZ_COLOR[biz], width=2.5),
                                     marker=dict(size=5),
                                     hovertemplate=f"{BIZ_SHORT[biz]} · %{{x}} mo<br>%{{y:,.1f}} {ylab}<extra></extra>"))
    if E["cfg"]["shock_severity"] > 0 and m >= E["cfg"]["shock_month"]:
        fig.add_vline(x=E["cfg"]["shock_month"], line_dash="dot", line_color=RD,
                      annotation_text="disturbance", annotation_font_color=RD)
    fig.add_vline(x=m, line_dash="dash", line_color=SL, annotation_text="now",
                  annotation_font_color=SL)
    fig.update_layout(template="ledger", title=title, height=280,
                      xaxis_title="simulated month (index)", yaxis_title=ylab,
                      hovermode="x unified", legend=dict(orientation="h", y=1.12))
    return fig

def aging_fig(E):
    m = E["month"]; fig = go.Figure()
    for biz in ("ATL", "BCN"):
        view = view_records(E["world"]["accepted"], month_end(m))
        buckets = biz_metrics(view, biz, month_end(m), E["cfg"]["grace_days"])["buckets"]
        fig.add_trace(go.Bar(x=list(buckets.keys()), y=list(buckets.values()), name=BIZ_SHORT[biz],
                             marker_color=BIZ_COLOR[biz],
                             hovertemplate="%{x} days overdue<br>$%{y:,.0f}<extra>" + BIZ_SHORT[biz] + "</extra>"))
    fig.update_layout(template="ledger", title=f"Overdue ageing · {mlabel(m)}", height=280,
                      barmode="group", xaxis_title="days past due (bucket)", yaxis_title="exposure (USD)",
                      legend=dict(orientation="h", y=1.12))
    return fig

def cash_fig(E):
    m = E["month"]; fig = go.Figure()
    rows = [c for c in E["world"]["cash"] if c["business_id"] == "BCN"]
    xs = [c["month"] for c in rows]; ys = [c["closing"] for c in rows]
    fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=AM, width=1),
                             opacity=0.15, showlegend=False, hoverinfo="skip"))
    rv = [(x, y) for x, y in zip(xs, ys) if x <= m]
    fig.add_trace(go.Scatter(x=[p[0] for p in rv], y=[p[1] for p in rv], mode="lines",
                             name="Beacon closing cash", line=dict(color=AM, width=2.5),
                             fill="tozeroy", fillcolor="rgba(245,165,36,.10)",
                             hovertemplate="month %{x}<br>$%{y:,.0f}<extra></extra>"))
    fig.add_hline(y=E["cfg"]["min_buffer"], line_dash="dot", line_color=RD,
                  annotation_text="covenant floor $25k", annotation_font_color=RD)
    fig.add_vline(x=m, line_dash="dash", line_color=SL)
    fig.update_layout(template="ledger", title="Beacon · closing cash position", height=280,
                      xaxis_title="simulated month (index)", yaxis_title="cash (USD)")
    return fig

def feed_html(E, n=9):
    rows = []
    for a in reversed(E["audit"][-n:]):
        sev = min(5, a.get("sev", 0))
        detail = a["payload"].get("note") or a["payload"].get("status") or \
            a["payload"].get("value") or a["payload"].get("state") or ""
        rows.append(f'<div class="feed-row sev{sev}"><span class="feed-t">{mlabel(a["sim_month"])} · #{a["seq"]:03d}</span>'
                    f'<b>{esc(a["action"])}</b> · {esc(a["entity"])} '
                    f'<span class="ee-note">{esc(str(detail))[:90]} — {esc(a["actor"])}</span></div>')
    return "".join(rows) or '<div class="ee-note">no events yet</div>'

# ----------------------------------------------------------------------------------
# Callbacks
# ----------------------------------------------------------------------------------
def cb_play(): get_E()["playing"] = not get_E()["playing"]
def cb_step(): advance(get_E(), 1)
def cb_jump(target):
    E = get_E()
    advance(E, max(0, target - E["month"]))
def cb_reset():
    E = get_E()
    st.session_state.E = new_engine(E["cfg"])
    st.session_state.E["integrity"] = run_integrity(st.session_state.E)
    st.toast("Simulation reset · database rebuilt from seed", icon="↺")
def cb_decide(rec_id, decision):
    E = get_E(); role = st.session_state.get("role", "approver")
    comment = st.session_state.get(f"cm-{rec_id}", "")
    try:
        decide(E, rec_id, decision, role, comment, human=True)
        st.toast(f"{rec_id} {decision} — recorded in audit chain", icon="✅" if decision == "approve" else "🛑")
    except (GateError, SafetyViolation) as e:
        E["flash"] = str(e)
        st.toast(str(e), icon="⚠️")
def cb_rerun_review():
    E = get_E()
    run_pipeline_session(E, E["month"], H(canon({"manual": True, "m": E["month"],
                                                "n": len(E["runs"])})), manual=True)
    st.toast("Pipeline re-run at current month — verdicts refreshed", icon="🔁")
def cb_drill():
    E = get_E()
    if not E["audit"] or E["drill"]: return
    cp = copy.deepcopy(E["audit"]); idx = max(1, len(cp) // 2)
    E["drill"] = dict(backup=cp, seq=E["audit"][idx]["seq"])
    E["audit"][idx]["payload"]["tamper_marker"] = "edited-by-drill"
    st.toast(f"Drill: event #{E['drill']['seq']} edited — run verification", icon="🧨")
def cb_restore():
    E = get_E()
    if E["drill"]:
        E["audit"] = E["drill"]["backup"]; E["drill"] = None
        chain_append(E, "admin", "tamper_drill_completed", "audit",
                     {"note": "original chain restored byte-for-byte; drill was a controlled test"})
        st.toast("Chain restored · drill logged", icon="🛡️")
def cb_rand_seed():
    cur = st.session_state.get("lab_seed", 42)
    st.session_state.lab_seed = int(np.random.default_rng(int(cur)).integers(1, 99999))
def cb_apply_live():
    cfg = lab_cfg_from_widgets()
    st.session_state.E = new_engine(cfg)
    st.session_state.E["integrity"] = run_integrity(st.session_state.E)
    st.toast("Scenario applied · live simulation restarted on new seed/config", icon="🧪")
def cb_variant():
    v = st.session_state.get("lab_variant", "Flagship · standard")
    for k, val in VARIANTS.get(v, {}).items():
        st.session_state["lab_" + k] = val

def lab_cfg_from_widgets():
    g = lambda k, d: st.session_state.get("lab_" + k, d)
    cfg = dict(DEFAULT_CFG)
    cfg.update(seed=int(g("seed", 42)), volume=int(g("volume", 18)),
               noise=float(g("noise", 0.06)), missing_rate=float(g("missing", 0.03)),
               duplicate_rate=float(g("dup", 0.02)), late_record_rate=float(g("late", 0.04)),
               unit_mix_rate=float(g("units", 0.03)), malformed_rate=float(g("malformed", 0.015)),
               shock_severity=float(g("severity", 1.0)), shock_month=int(g("shock", 14)),
               drift=float(g("drift", 0.15)))
    cfg["agents"] = dict(financial=bool(g("ag_fin", True)), cashflow=bool(g("ag_cash", True)),
                         stability=bool(g("ag_stab", True)), explanation=bool(g("ag_exp", True)),
                         review=bool(g("ag_rev", True)))
    return cfg

# ----------------------------------------------------------------------------------
# Tabs
# ----------------------------------------------------------------------------------
def overview_tab(E):
    @live_fragment("1s")
    def overview_live():
        E = get_E(); m = E["month"]
        if E["decisions"]:
            rid, d = list(E["decisions"].items())[-1]
            b, a = d["before"], d["after"]
            dd = (a["dso90"] or 0) - (b["dso90"] or 0)
            st.markdown(
                f'<div class="ee-card" style="border-color:#3A2C5C">'
                f'<b style="color:var(--vi)">Phase E · outcome recorded</b> — {esc(rid)} '
                f'{chip(d["decision"].upper(), "em" if d["decision"] == "approve" else "rd")} '
                f'DSO {fmt_days(b["dso90"])} → {fmt_days(a["dso90"])} '
                f'({dd:+.1f} d) · overdue {fmt_money(b["overdue_amt"])} → {fmt_money(a["overdue_amt"])} · '
                f'cash {fmt_money(b["closing"])} → {fmt_money(a["closing"])} '
                f'{kind_tag("predicted")} <span class="ee-note">6-month simulated projection after human decision</span></div>',
                unsafe_allow_html=True)
        rev_a = snap(E, "ATL", m, "rev_ttm") or 0
        rev_b = snap(E, "BCN", m, "rev_ttm") or 0
        dso_a = snap(E, "ATL", m, "dso90"); dso_b = snap(E, "BCN", m, "dso90")
        gap = (dso_b - dso_a) if (dso_a is not None and dso_b is not None) else None
        over_b = snap(E, "BCN", m, "overdue_amt") or 0
        close_b = snap(E, "BCN", m, "closing") or 0
        run_b = snap(E, "BCN", m, "runway")
        parity = abs(rev_a - rev_b) / max(rev_a, rev_b, 1)
        sp = lambda b, k: spark([snap(E, b, mm, k) for mm in range(1, m + 1)])
        cards = f"""<div class="ee-grid">
<div class="ee-card"><div class="ee-kpi-label">Revenue parity (TTM)</div>
 <div class="ee-kpi-val">Δ {parity*100:.1f}%</div>
 <div class="ee-kpi-sub">Atlas {fmt_money(rev_a)} · Beacon {fmt_money(rev_b)} {kind_tag("measured")}</div>
 <div class="ee-spark">{sp("ATL","rev_ttm")}</div></div>
<div class="ee-card"><div class="ee-kpi-label">DSO gap · Beacon − Atlas</div>
 <div class="ee-kpi-val">{fmt_days(gap)}</div>
 <div class="ee-kpi-sub">Beacon {fmt_days(dso_b)} vs Atlas {fmt_days(dso_a)} {kind_tag("derived")}</div>
 <div class="ee-spark">{sp("BCN","dso90")}</div></div>
<div class="ee-card"><div class="ee-kpi-label">Beacon overdue exposure</div>
 <div class="ee-kpi-val" style="color:{RD if over_b>20000 else HEAD}">{fmt_money(over_b)}</div>
 <div class="ee-kpi-sub">{snap(E,"BCN",m,"n_open") or 0} open invoices past due {kind_tag("measured")}</div>
 <div class="ee-spark" style="color:{AM}">{sp("BCN","overdue_amt")}</div></div>
<div class="ee-card"><div class="ee-kpi-label">Beacon cash · runway</div>
 <div class="ee-kpi-val" style="color:{RD if close_b<E["cfg"]["min_buffer"] else HEAD}">{fmt_money(close_b)}</div>
 <div class="ee-kpi-sub">runway {"∞ (net positive)" if run_b is None else f"{run_b:.1f} months"} {kind_tag("derived")}</div>
 <div class="ee-spark" style="color:{AM}">{sp("BCN","closing")}</div></div>
</div>
<div class="ee-grid">
<div class="ee-card"><b style="color:{EM}">● Atlas Precision Components</b>
 <div class="ee-kpi-sub">Manufacturing · limit {fmt_money(E["limits"]["ATL"])} · stability
 {fmt_num(snap(E,"ATL",m,"stab_score"))}/100 · on-time {fmt_pct(snap(E,"ATL",m,"ontime90"))}</div></div>
<div class="ee-card"><b style="color:{AM}">● Beacon Trade Supply</b>
 <div class="ee-kpi-sub">Wholesale · limit {fmt_money(E["limits"]["BCN"])} · stability
 {fmt_num(snap(E,"BCN",m,"stab_score"))}/100 · on-time {fmt_pct(snap(E,"BCN",m,"ontime90"))}</div></div>
</div>"""
        st.markdown(cards, unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.plotly_chart(reveal_fig(E, "rev_ttm", "Similar revenue — trailing 12 months",
                                       "revenue (USD)"), use_container_width=True, key="ov_rev")
        with c2:
            st.plotly_chart(reveal_fig(E, "dso90", "…different payment reliability — DSO (90d)",
                                       "days sales outstanding (days)"),
                            use_container_width=True, key="ov_dso")
        c3, c4 = st.columns(2)
        with c3: st.plotly_chart(cash_fig(E), use_container_width=True, key="ov_cash")
        with c4: st.plotly_chart(aging_fig(E), use_container_width=True, key="ov_aging")
        c5, c6 = st.columns([2, 1])
        with c5:
            st.markdown('<div class="ee-sect">Live event feed</div>', unsafe_allow_html=True)
            st.markdown(feed_html(E), unsafe_allow_html=True)
        with c6:
            ms = E["counters"]["agent_ms"]
            p50 = float(np.median(ms)) if ms else 0
            ok, _, msg = verify_chain(E["audit"])
            n_pass = sum(1 for c in E["integrity"] if c["passed"])
            pending = sum(1 for r in E["recs"].values() if r["status"] == "pending_approval")
            st.markdown(f"""<div class="ee-card"><div class="ee-kpi-label">System status</div>
<div class="ee-kpi-sub" style="line-height:2">
workflow runs: <b>{E["counters"]["runs"]}</b> · audit events: <b>{len(E["audit"])}</b><br>
agent p50 latency: <b>{p50:.1f} ms</b> (CPU-only)<br>
pending approvals: <b style="color:var(--am)">{pending}</b><br>
chain: <span class="led {'led-on' if ok and not E["drill"] else 'led-warn'}"></span>{esc(msg)}<br>
integrity self-checks: <b>{n_pass}/{len(E["integrity"])}</b><br>
PII guard: <span class="led {'led-on' if E["pii_ok"] else 'led-warn'}"></span>{'clean' if E["pii_ok"] else 'review'}
</div></div>""", unsafe_allow_html=True)
    overview_live()

def lab_tab(E):
    st.markdown('<div class="ee-sect">Scenario lab — every control applies live</div>', unsafe_allow_html=True)
    st.selectbox("Scenario variant", list(VARIANTS.keys()), key="lab_variant", on_change=cb_variant)
    c = st.columns(4)
    with c[0]:
        st.number_input("Seed", 1, 99999, int(E["cfg"]["seed"]), key="lab_seed")
        st.slider("Invoice volume / month", 8, 32, int(E["cfg"]["volume"]), key="lab_volume")
        st.slider("Revenue noise σ", 0.0, 0.20, float(E["cfg"]["noise"]), 0.01, key="lab_noise")
    with c[1]:
        st.slider("Missing-data rate", 0.0, 0.35, float(E["cfg"]["missing_rate"]), 0.01, key="lab_missing")
        st.slider("Duplicate rate", 0.0, 0.10, float(E["cfg"]["duplicate_rate"]), 0.01, key="lab_dup")
        st.slider("Late-arriving records", 0.0, 0.15, float(E["cfg"]["late_record_rate"]), 0.01, key="lab_late")
    with c[2]:
        st.slider("Unit inconsistency (cents)", 0.0, 0.10, float(E["cfg"]["unit_mix_rate"]), 0.01, key="lab_units")
        st.slider("Malformed rows", 0.0, 0.05, float(E["cfg"]["malformed_rate"]), 0.005, key="lab_malformed")
        st.slider("Behaviour drift", 0.0, 0.5, float(E["cfg"]["drift"]), 0.05, key="lab_drift")
    with c[3]:
        st.slider("Shock severity", 0.0, 2.0, float(E["cfg"]["shock_severity"]), 0.1, key="lab_severity")
        st.slider("Shock month", 8, 20, int(E["cfg"]["shock_month"]), key="lab_shock")
        st.markdown('<div class="ee-note">Agent toggles (ablation)</div>', unsafe_allow_html=True)
        for k, lbl in (("ag_fin", "Financial Evidence"), ("ag_cash", "Cash Flow"),
                       ("ag_stab", "Business Stability"), ("ag_exp", "Risk Explanation"),
                       ("ag_rev", "Human Review")):
            st.checkbox(lbl, True, key="lab_" + k)
    b1, b2, b3, _ = st.columns([1, 1, 1, 2])
    with b1: st.button("🎲 Randomize seed", on_click=cb_rand_seed, use_container_width=True)
    with b2: st.button("🧪 Apply to live sim", on_click=cb_apply_live, type="primary", use_container_width=True)
    with b3:
        st.download_button("⬇ Export config", canon(lab_cfg_from_widgets()),
                           "scenario_config.json", "application/json", use_container_width=True)
    var_cfg = lab_cfg_from_widgets()
    base_cfg = dict(var_cfg); base_cfg.update(shock_severity=0.0, missing_rate=0.02)
    cmp = lab_compare(canon(base_cfg), canon(var_cfg))
    if var_cfg["missing_rate"] > 0.15:
        st.warning(f"Graceful degradation active: {var_cfg['missing_rate']:.0%} missing-data rate — "
                   "findings are flagged low-confidence and the review gate blocks weak items.")
    st.markdown('<div class="ee-sect">Baseline vs scenario · side by side</div>', unsafe_allow_html=True)
    rows = []
    labels = dict(dso_pre="DSO before shock (days)", dso_post="DSO after shock (days)",
                  late_pre="Weighted lateness before (days)", late_post="Weighted lateness after (days)",
                  over_post="Mean overdue exposure after (USD)", min_close="Min Beacon cash (USD)",
                  close_end="Ending Beacon cash (USD)", recall="Ground-truth detection recall",
                  findings="Findings raised", quarantine="Rows quarantined", status="Pipeline status")
    for k, lbl in labels.items():
        b, v = cmp["base"].get(k), cmp["var"].get(k)
        delta = (v - b) if isinstance(b, (int, float)) and isinstance(v, (int, float)) else None
        rows.append(dict(Metric=lbl, Baseline=b, Scenario=v,
                         Delta=round(delta, 3) if delta is not None else "—"))
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True, height=420)
    fig = go.Figure()
    for tag, snaps, dash in (("Baseline · Beacon", cmp["snaps_b"], "dot"),
                             ("Scenario · Beacon", cmp["snaps_v"], "solid")):
        rows_b = [s for s in snaps if s["biz"] == "BCN"]
        fig.add_trace(go.Scatter(x=[s["month"] for s in rows_b], y=[s["dso90"] for s in rows_b],
                                 mode="lines", name=tag,
                                 line=dict(color=SL if dash == "dot" else AM, width=2.2, dash=dash)))
    rows_a = [s for s in cmp["snaps_v"] if s["biz"] == "ATL"]
    fig.add_trace(go.Scatter(x=[s["month"] for s in rows_a], y=[s["dso90"] for s in rows_a],
                             mode="lines", name="Scenario · Atlas", line=dict(color=EM, width=2)))
    if var_cfg["shock_severity"] > 0:
        fig.add_vline(x=var_cfg["shock_month"], line_dash="dot", line_color=RD,
                      annotation_text="injection", annotation_font_color=RD)
    fig.update_layout(template="ledger", title="Before / after — DSO trajectories (full horizon)",
                      height=320, xaxis_title="simulated month (index)",
                      yaxis_title="days sales outstanding (days)", hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True, key="lab_cmp")
    if cmp["labels_v"]:
        st.markdown("**Ground-truth events (evaluation only — withheld from agents):** " +
                    " · ".join(f"{e['type']} @ {mlabel(e['month'])}" for e in cmp["labels_v"]))
    st.caption("Phases: A baseline → B injection at the configured month/severity → C agent response "
               "(ordered, evidenced) → D human decision via Approvals → E outcome report. "
               "Missing-data stress variant demonstrates graceful degradation.")

def agents_tab(E):
    st.markdown('<div class="ee-sect">Agent activity — typed outputs, evidence, assumptions</div>',
                unsafe_allow_html=True)
    if st.session_state.get("role") in ("analyst", "admin"):
        st.button("▶ Run all agents at current month", on_click=cb_rerun_review)
    else:
        st.caption("🔒 viewer role — switch to analyst to trigger runs")
    runs = E["runs"]
    if not runs:
        st.info("Agents warming up…"); return
    tl = go.Figure()
    for key, _ in AGENT_ORDER:
        xs, ys, cs, txt = [], [], [], []
        for r in runs:
            o = r["outputs"].get(key)
            if o:
                xs.append(r["upto"]); ys.append(AGENT_TITLE[key]); cs.append(o["confidence"])
                txt.append(f"{r['run_id']} · {o['status']} · conf {o['confidence']:.2f} · {o['elapsed_ms']}ms")
        tl.add_trace(go.Scatter(x=xs, y=ys, mode="markers", name=AGENT_TITLE[key],
                                marker=dict(size=11, color=cs, colorscale=[[0, RD], [.5, AM], [1, EM]],
                                            line=dict(color=LIN, width=1)),
                                text=txt, hovertemplate="%{text}<extra></extra>"))
    tl.update_layout(template="ledger", title="Run timeline (marker colour = confidence)", height=260,
                     xaxis_title="simulated month (index)", yaxis_title="agent", showlegend=False)
    st.plotly_chart(tl, use_container_width=True, key="ag_tl")
    opts = [r["run_id"] for r in runs]
    sel = st.selectbox("Inspect run", opts, index=len(opts) - 1, key="ag_run_sel")
    run = next(r for r in runs if r["run_id"] == sel)
    st.markdown("State path: " + " → ".join(chip(s, "cy") for s in run["states"]) +
                " " + chip(run["status"], "em" if run["status"] == "ok" else "am") +
                f' <span class="ee-hash">inputs {run["input_hash"][:20]}… · {run["elapsed_ms"]}ms total</span>',
                unsafe_allow_html=True)
    for key, _ in AGENT_ORDER:
        o = run["outputs"].get(key)
        if not o: continue
        led = {"ok": "led-on", "degraded": "led-warn", "error": "led-warn", "skipped": "led-off"}[o["status"]]
        with st.expander(f"{AGENT_TITLE[key]} · {o['status']} · confidence {o['confidence']:.2f}"):
            ms_txt = f"{o['elapsed_ms']} ms"
            st.markdown(f'<span class="led {led}"></span>'
                        + chip(o["status"], "em" if o["status"] == "ok" else "am") + " "
                        + chip(ms_txt, "sl") + " "
                        + chip(o["ruleset_version"], "cy") + " "
                        + chip("human review required", "am"), unsafe_allow_html=True)
            st.progress(o["confidence"])
            st.json(o["result"], expanded=False)
            ca, cb = st.columns(2)
            with ca:
                st.markdown("**Assumptions**"); [st.markdown(f"- {a}") for a in o["assumptions"]]
                st.markdown("**Limitations**"); [st.markdown(f"- {a}") for a in o["limitations"]] or st.caption("none stated")
            with cb:
                st.markdown("**Evidence references**")
                evs = [dict(id=e, **E["evidence"].get(e, {})) for e in o["evidence"][:10]]
                if evs: st.dataframe(pd.DataFrame(evs), use_container_width=True, hide_index=True, height=180)
                st.markdown(f"**Next action:** {o['next_action']}")
    rep = run.get("report")
    if rep:
        st.markdown('<div class="ee-sect">Source-linked report</div>', unsafe_allow_html=True)
        v = rep["validator"]
        st.markdown(chip("VALIDATOR PASS" if v["passed"] else "VALIDATOR FAIL", "em" if v["passed"] else "rd") +
                    chip(f"freshness lag {rep['freshness_days']}d", "cy") +
                    (chip("CONTESTED — both evidence sets retained", "am") if rep["contested"] else "") +
                    f' <span class="ee-hash">sha256 {rep["sha256"][:28]}…</span>', unsafe_allow_html=True)
        for c in rep["claims"]:
            sevchip = chip(f"sev {c['severity']}", "rd" if c["severity"] >= 4 else "am" if c["severity"] >= 2 else "em")
            confchip = chip(f"conf {c['confidence']:.2f}", "cy")
            st.markdown(f'<div class="feed-row sev{min(5,c["severity"])}"><b>{esc(c["id"])}</b> {sevchip} '
                        f'{confchip} {esc(c["text"])}<br>'
                        f'<span class="ee-hash">evidence: {esc(", ".join(c["evidence"][:6]))}</span></div>',
                        unsafe_allow_html=True)
        d1, d2, d3 = st.columns(3)
        with d1: st.download_button("⬇ Report JSON", canon(rep), f"{rep['report_id']}.json",
                                    "application/json", use_container_width=True)
        with d2: st.download_button("⬇ Report HTML", report_html(rep), f"{rep['report_id']}.html",
                                    "text/html", use_container_width=True)
        with d3:
            pdf = report_pdf(rep)
            if pdf: st.download_button("⬇ Report PDF", pdf, f"{rep['report_id']}.pdf",
                                       "application/pdf", use_container_width=True)
            else: st.caption("PDF export unavailable (reportlab not installed)")

def approvals_tab(E):
    @live_fragment("1.2s")
    def approvals_live():
        E = get_E(); role = st.session_state.get("role", "approver")
        st.markdown('<div class="ee-sect">Recommendations & human approval gate</div>', unsafe_allow_html=True)
        st.markdown(chip(HARD_RULE, "am") + chip(f"acting as {ROLES[role]}", "cy"), unsafe_allow_html=True)
        if E.get("flash"):
            st.error(E["flash"]); E["flash"] = None
        can_decide = role in ("approver", "admin")
        pending = [r for r in E["recs"].values() if r["status"] == "pending_approval"]
        pending.sort(key=lambda r: (-r["severity"], -r["confidence"]))
        if not pending:
            crit = E["cfg"]["shock_month"]
            st.markdown(f"""<div class="ee-card"><div class="ee-kpi-label">Review queue clear — monitoring</div>
<div class="ee-kpi-sub" style="line-height:2">Trigger criteria (evaluated at every checkpoint):<br>
• payment lateness ≥ 1.6× baseline with rising slope → delay cascade<br>
• one customer ≥ 25% of overdue with ≥ 3 open invoices → default risk<br>
• Beacon DSO − Atlas DSO ≥ 15 days at revenue parity → divergence<br>
• Atlas stability ≥ 80 sustained → opportunity review (month ≥ 12)<br>
Next disturbance window: <b>{mlabel(crit)}</b> · clock at <b>{mlabel(E["month"])}</b></div></div>""",
                        unsafe_allow_html=True)
        for rec in pending:
            sev_kind = "rd" if rec["severity"] >= 4 else "am" if rec["severity"] >= 2 else "em"
            head = (chip(rec["kind"].upper(), "cy" if rec["kind"] == "opportunity" else "am") + " " +
                    chip(f"severity {rec['severity']}", sev_kind) + " " +
                    chip(f"confidence {rec['confidence']:.2f}", "cy") + " " +
                    chip("pending_approval", "am"))
            if rec["contested"]: head += chip("CONTESTED — agents disagree", "rd")
            if rec["weak_evidence"]: head += chip("WEAK EVIDENCE", "rd")
            if rec["blocked"]: head += chip("BLOCKED BY REVIEW", "rd")
            with st.container(border=True):
                st.markdown(f"**{esc(rec['id'])} · {esc(rec['title'])}**")
                st.markdown(head, unsafe_allow_html=True)
                if rec["contested"]:
                    st.warning("Agents disagree on severity — both outputs and evidence sets are retained "
                               "below; nothing was averaged. Human judgement required.")
                if rec["weak_evidence"]:
                    st.warning("Evidence is weak (high quarantine rate). Treat confidence as an upper bound.")
                rv = rec.get("review") or {}
                st.markdown(f'Independent review: {chip(str(rv.get("verdict","—")).upper(), "em" if rv.get("verdict")=="pass" else "am" if rv.get("verdict")=="warn" else "rd")} '
                            f'<span class="ee-note">{esc(", ".join(rv.get("reasons", [])))} · {esc(rv.get("ruleset",""))}</span>',
                            unsafe_allow_html=True)
                opt_df = pd.DataFrame([dict(Rank=o["rank"], Option=o["name"], Detail=o["detail"],
                                            **{f"Δ {k} (predicted)": v for k, v in o["expected"].items()},
                                            Score=o["score"]) for o in rec["options"]])
                st.markdown(f"**Ranked options** {kind_tag('predicted')} — expected effects are simulated estimates")
                st.dataframe(opt_df, use_container_width=True, hide_index=True)
                with st.expander("Evidence, assumptions & limitations"):
                    evs = [dict(id=e, **E["evidence"].get(e, {})) for e in rec["evidence"][:20]]
                    if evs: st.dataframe(pd.DataFrame(evs), use_container_width=True, hide_index=True, height=220)
                    st.markdown("**Assumptions**"); [st.markdown(f"- {a}") for a in rec["assumptions"]]
                    st.markdown("**Limitations**"); [st.markdown(f"- {a}") for a in rec["limitations"]]
                st.text_area("Approver comment (required for rejection)", key=f"cm-{rec['id']}",
                             placeholder="Rationale, conditions, dissent…")
                c1, c2, c3 = st.columns([1, 1, 2])
                disabled = (not can_decide) or rec["blocked"]
                with c1:
                    st.button("✅ Approve", key=f"ap-{rec['id']}", type="primary", disabled=disabled,
                              on_click=cb_decide, args=(rec["id"], "approve"), use_container_width=True)
                with c2:
                    st.button("🛑 Reject", key=f"rj-{rec['id']}", disabled=disabled,
                              on_click=cb_decide, args=(rec["id"], "reject"), use_container_width=True)
                with c3:
                    if not can_decide: st.caption("🔒 approver or admin role required")
                    elif rec["blocked"]: st.caption("⛔ review verdict blocks the approval path — re-run after data fix")
                    else: st.caption("Decision is recorded with your role, comment and sim-time in the hash-chained audit log.")
        decided = [r for r in E["recs"].values() if r["status"] != "pending_approval"]
        if decided:
            st.markdown('<div class="ee-sect">Decision history & simulated outcomes</div>', unsafe_allow_html=True)
            for rec in decided:
                d = rec.get("decision_record", {})
                out = E["decisions"].get(rec["id"], {})
                b, a = out.get("before", {}), out.get("after", {})
                st.markdown(f"""<div class="ee-card"><b>{esc(rec['id'])}</b>
{chip(rec['status'].upper(), 'em' if rec['status']=='approved' else 'rd')}
<span class="ee-note">by {esc(d.get('approver',''))} @ {mlabel(d.get('sim_month',1))} · “{esc(d.get('comment','') or '—')}”</span><br>
<span class="ee-kpi-sub">before → after {kind_tag('predicted')}: DSO {fmt_days(b.get('dso90'))} → {fmt_days(a.get('dso90'))} ·
overdue {fmt_money(b.get('overdue_amt'))} → {fmt_money(a.get('overdue_amt'))} ·
cash {fmt_money(b.get('closing'))} → {fmt_money(a.get('closing'))}</span></div>""", unsafe_allow_html=True)
                proj = E["projections"].get(rec["id"])
                if proj:
                    hist = [s for s in E["world"]["snapshots"] if s["biz"] == rec["biz"]]
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(x=[s["month"] for s in hist], y=[s["dso90"] for s in hist],
                                             mode="lines", name="measured DSO", line=dict(color=BIZ_COLOR[rec["biz"]], width=2.2)))
                    fig.add_trace(go.Scatter(x=[p["month"] for p in proj], y=[p["dso90"] for p in proj],
                                             mode="lines+markers", name="projected DSO (predicted)",
                                             line=dict(color=VI, width=2.2, dash="dash")))
                    fig.add_vline(x=out.get("month", E["month"]), line_dash="dot", line_color=CY,
                                  annotation_text="human decision", annotation_font_color=CY)
                    fig.update_layout(template="ledger", height=240, title=f"{rec['id']} · before / after",
                                      xaxis_title="simulated month (index)", yaxis_title="DSO (days)")
                    st.plotly_chart(fig, use_container_width=True, key=f"proj-{rec['id']}")
    approvals_live()

def evaluation_tab(E):
    st.markdown('<div class="ee-sect">Evaluation — measured against targets, honestly</div>', unsafe_allow_html=True)
    if st.button("🔁 Re-run evaluation harness"):
        eval_harness.clear(); st.toast("Harness recomputed from seed", icon="🎯")
    ev = eval_harness(E["cfg_key"])
    rows = []
    m = ev.get("model", {})
    if m.get("ok"):
        rows += [
            dict(Metric="Calibration · ECE (10 bins)", Target=f"≤ {TARGETS['ece']:.2f}",
                 Achieved=m["ece"], Baseline="uncalibrated base-rate", Pass=m["ece"] <= TARGETS["ece"],
                 Note="post-injection drift shifts the test window; see PSI below"),
            dict(Metric="Brier score", Target=f"≤ {TARGETS['brier']:.2f}", Achieved=m["brier"],
                 Baseline=f"naive {m['naive_brier']}", Pass=m["brier"] <= TARGETS["brier"],
                 Note=f"AUC {m['auc']} on {m['n_test']} time-ordered test invoices"),
            dict(Metric="Improvement vs naive baseline", Target=f"≥ {TARGETS['improvement']:.0%}",
                 Achieved=f"{m['improvement']:.1%}", Baseline=f"base rate {m['base_rate']}",
                 Pass=m["improvement"] >= TARGETS["improvement"], Note="Brier reduction vs constant predictor"),
            dict(Metric="Fairness · max segment calibration gap", Target=f"≤ {TARGETS['fairness_gap']:.2f}",
                 Achieved=max((g["gap"] for g in m["fairness"].values()), default=0),
                 Baseline="segments: retail / wholesale / public",
                 Pass=max((g["gap"] for g in m["fairness"].values()), default=0) <= TARGETS["fairness_gap"],
                 Note="gap = |mean predicted − observed late rate| per customer segment")]
    else:
        rows.append(dict(Metric="ML model", Target="trained", Achieved="unavailable",
                         Baseline="—", Pass=False, Note=m.get("note", "")))
    rows += [
        dict(Metric="Explanation faithfulness (claims re-derived)", Target=f"≥ {TARGETS['faithfulness']:.2f}",
             Achieved=ev["faithfulness"]["score"], Baseline=f"{ev['faithfulness']['n']} numeric claims",
             Pass=ev["faithfulness"]["score"] >= TARGETS["faithfulness"],
             Note="every numeric claim independently recomputed from raw records"),
        dict(Metric="Missing-data robustness · recall @ 20% missing", Target=f"≥ {TARGETS['robust_recall']:.2f}",
             Achieved=next((r["recall"] for r in ev["robustness"] if r["missing"] == 0.20), 0),
             Baseline=f"clean recall {ev['ablation']['base_recall']}",
             Pass=next((r["recall"] for r in ev["robustness"] if r["missing"] == 0.20), 0) >= TARGETS["robust_recall"],
             Note="detection of injected ground-truth events; crashes counted as failures")]
    df = pd.DataFrame(rows)
    df["Status"] = df["Pass"].map({True: "PASS", False: "MISS"})
    st.dataframe(df[["Metric", "Target", "Achieved", "Baseline", "Status", "Note"]],
                 use_container_width=True, hide_index=True, height=290)
    misses = df[~df["Pass"]]
    if len(misses):
        miss_names = "; ".join(f"{r['Metric']} missed target" for _, r in misses.iterrows())
        st.warning("Honest shortfalls: " + miss_names +
                   ". Mitigation: segment-aware recalibration cadence and drift-triggered retraining (roadmap).")
    else:
        st.success("All numeric targets met on this seed. Results are seed-specific; re-run with other seeds to probe.")
    if m.get("ok"):
        c1, c2 = st.columns(2)
        with c1:
            rel = m["reliability"]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect",
                                     line=dict(color=SL, dash="dot")))
            fig.add_trace(go.Scatter(x=[r["bin"] for r in rel], y=[r["obs"] for r in rel],
                                     mode="lines+markers", name="model",
                                     marker=dict(size=[max(6, r["n"] / 4) for r in rel], color=EM),
                                     line=dict(color=EM, width=2),
                                     text=[f"n={r['n']}" for r in rel],
                                     hovertemplate="predicted %{x:.2f}<br>observed %{y:.2f} · %{text}<extra></extra>"))
            fig.update_layout(template="ledger", title="Reliability curve (calibration)", height=300,
                              xaxis_title="predicted probability (late > 30d)", yaxis_title="observed frequency")
            st.plotly_chart(fig, use_container_width=True, key="ev_rel")
        with c2:
            fig = go.Figure()
            for i, (name, cm) in enumerate((("Model", m["cm_model"]), ("Naive", m["cm_naive"]))):
                fig.add_trace(go.Heatmap(z=cm, x=["pred on-time", "pred late"], y=["actual on-time", "actual late"],
                                         colorscale=[[0, SUR2], [1, EM if i == 0 else SL]],
                                         showscale=False, xgap=3, ygap=3,
                                         texttemplate="%{z}", textfont=dict(size=16),
                                         hovertemplate=f"{name}: %{{y}} / %{{x}} = %{{z}}<extra></extra>",
                                         visible=i == 0))
            fig.update_layout(template="ledger", title="Confusion matrix @ 0.5 (toggle below)", height=300,
                              updatemenus=[dict(type="buttons", direction="right", x=0.5, y=1.15,
                                                buttons=[dict(label="Model", method="update",
                                                              args=[{"visible": [True, False]}]),
                                                         dict(label="Naive", method="update",
                                                              args=[{"visible": [False, True]}])])])
            st.plotly_chart(fig, use_container_width=True, key="ev_cm")
        c3, c4 = st.columns(2)
        with c3:
            fig = go.Figure(go.Bar(x=list(m["importance"].values()), y=list(m["importance"].keys()),
                                   orientation="h", marker_color=CY))
            fig.update_layout(template="ledger", title="Permutation importance (test window)", height=280,
                              xaxis_title="mean accuracy drop", yaxis_title="feature")
            st.plotly_chart(fig, use_container_width=True, key="ev_imp")
        with c4:
            fig = go.Figure(go.Bar(x=list(m["psi"].keys()), y=list(m["psi"].values()),
                                   marker_color=[RD if v > 0.2 else EM for v in m["psi"].values()]))
            fig.add_hline(y=0.2, line_dash="dot", line_color=AM, annotation_text="drift threshold PSI 0.2")
            fig.update_layout(template="ledger", title="Input drift · PSI train → test", height=280,
                              xaxis_title="feature", yaxis_title="population stability index")
            st.plotly_chart(fig, use_container_width=True, key="ev_psi")
        st.markdown("**Fairness by customer segment** " + kind_tag("derived"))
        st.dataframe(pd.DataFrame([dict(Segment=k, **v) for k, v in m["fairness"].items()]),
                     use_container_width=True, hide_index=True)
        card = dict(model="LatePayment-LR", version=m["version"], seed=m["seed"],
                    data="synthetic SME invoices; time-ordered split train ≤m12 / calibrate m13–16 / test ≥m17",
                    intended_use="decision support only — never automated approval or rejection",
                    features=list(m["importance"].keys()), calibration="two-stage sigmoid (Platt) on held-out calibration window",
                    metrics={k: m[k] for k in ("brier", "naive_brier", "ece", "auc", "improvement")},
                    fairness=m["fairness"], drift_psi=m["psi"],
                    limitations=["two businesses; not population-representative", "post-shock drift degrades calibration",
                                 "no external bureau features", HARD_RULE])
        st.download_button("⬇ Model card (JSON registry entry)", canon(card), "model_card.json",
                           "application/json")
    st.markdown('<div class="ee-sect">Robustness suite</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(ev["robustness"]), use_container_width=True, hide_index=True)
    st.markdown('<div class="ee-sect">Ablation — every agent must contribute</div>', unsafe_allow_html=True)
    st.dataframe(pd.DataFrame(ev["ablation"]["rows"]), use_container_width=True, hide_index=True)
    st.caption(f"Full-pipeline detection recall: {ev['ablation']['base_recall']} · pipeline status: {ev['full_status']}")
    st.markdown('<div class="ee-sect">Integrity self-checks (fail-closed safety test included)</div>',
                unsafe_allow_html=True)
    ic = pd.DataFrame(E["integrity"])
    ic["status"] = ic["passed"].map({True: "PASS", False: "FAIL"})
    st.dataframe(ic[["name", "status", "detail"]], use_container_width=True, hide_index=True, height=420)

def audit_tab(E):
    st.markdown('<div class="ee-sect">Audit trail — append-only, hash-chained</div>', unsafe_allow_html=True)
    c1, c2, c3 = st.columns([2, 1, 1])
    with c1: q = st.text_input("Search actor / action / entity / payload", key="au_q")
    with c2:
        actions = sorted({a["action"] for a in E["audit"]})
        fa = st.multiselect("Filter action", actions, key="au_fa")
    with c3: page = st.number_input("Page (25 rows)", 1, 99, 1, key="au_pg")
    rows = E["audit"]
    if q:
        ql = q.lower()
        rows = [a for a in rows if ql in (a["actor"] + a["action"] + a["entity"] + canon(a["payload"])).lower()]
    if fa: rows = [a for a in rows if a["action"] in fa]
    total = len(rows); pages = max(1, math.ceil(total / 25))
    page = min(int(page), pages)
    sl = rows[(page - 1) * 25: page * 25]
    df = pd.DataFrame([dict(Seq=a["seq"], SimTime=mlabel(a["sim_month"]), Actor=a["actor"],
                            Action=a["action"], Entity=a["entity"],
                            Hash=a["hash"][:12], Prev=a["prev_hash"][:12],
                            Payload=canon(a["payload"])[:140]) for a in sl])
    st.dataframe(df, use_container_width=True, hide_index=True, height=420)
    st.caption(f"{total} matching events · page {page}/{pages} · wall-clock stored as metadata outside the hash")
    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("🔐 Verify hash chain", use_container_width=True):
            ok, seq, msg = verify_chain(E["audit"])
            if ok: st.success(msg)
            else: st.error(f"TAMPERING DETECTED at event #{seq}: {msg}")
    with b2:
        if st.session_state.get("role") == "admin":
            st.button("🧨 Tamper drill (edit one row)", on_click=cb_drill, use_container_width=True,
                      disabled=bool(E["drill"]))
        else: st.caption("🔒 tamper drill: admin only")
    with b3:
        st.button("🛡 Restore chain", on_click=cb_restore, use_container_width=True, disabled=not E["drill"])
    with b4:
        adf = pd.DataFrame([dict(**{k: a[k] for k in ("seq", "sim_month", "actor", "action", "entity",
                                                     "prev_hash", "hash", "wall_ts")},
                                 payload=canon(a["payload"])) for a in E["audit"]])
        st.download_button("⬇ Export audit CSV", adf.to_csv(index=False), "audit_trail.csv",
                           "text/csv", use_container_width=True)
    if E["drill"]:
        st.warning(f"Tamper drill active — event #{E['drill']['seq']} was deliberately edited. "
                   "Run verification to see the exact broken link, then restore.")
    ok, _, msg = verify_chain(E["audit"])
    st.markdown(chip(msg if ok else "CHAIN BROKEN", "em" if ok else "rd") +
                f' <span class="ee-hash">head {E["audit"][-1]["hash"][:32]}…</span>', unsafe_allow_html=True)
    if st.session_state.get("role") == "admin":
        snap_obj = dict(cfg=E["cfg"], audit=E["audit"], recs=E["recs"], approvals=E["approvals"],
                        integrity=E["integrity"], counters={k: v for k, v in E["counters"].items() if k != "agent_ms"})
        st.download_button("⬇ Session snapshot (JSON)", canon(snap_obj), "session_snapshot.json",
                           "application/json")

def data_tab(E):
    st.markdown('<div class="ee-sect">Data & provenance</div>', unsafe_allow_html=True)
    q = E["world"]["quality"]
    st.markdown(
        chip(f"accepted {q['accepted']}", "em") + chip(f"quarantined {q['quarantined']}", "am") +
        chip(f"duplicates removed {q['duplicates_removed']}", "cy") +
        chip(f"units normalized {q['unit_normalized']}", "cy") +
        chip(f"late-arriving {q['late_records']}", "vi") +
        chip(f"quarantine rate {q['missing_rate']:.1%}", "rd" if q["missing_rate"] > 0.15 else "sl") +
        chip("PII guard clean" if E["pii_ok"] else "PII review", "em" if E["pii_ok"] else "rd"),
        unsafe_allow_html=True)
    m = E["month"]
    runway_val = snap(E, "BCN", m, "runway")
    prov = [
        dict(Displayed="Revenue TTM (Atlas)", Value=fmt_money(snap(E, "ATL", m, "rev_ttm")), Kind="measured",
             Formula="Σ invoiced amount, trailing 365d", Source="accepted invoice records"),
        dict(Displayed="DSO 90d (Beacon)", Value=fmt_days(snap(E, "BCN", m, "dso90")), Kind="derived",
             Formula="Σ(amount·days_to_pay)/Σ(amount), paid in 90d", Source="INV:* paid records"),
        dict(Displayed="Overdue exposure (Beacon)", Value=fmt_money(snap(E, "BCN", m, "overdue_amt")), Kind="measured",
             Formula="Σ open invoices past due at as-of", Source="INV:* open records"),
        dict(Displayed="Closing cash (Beacon)", Value=fmt_money(snap(E, "BCN", m, "closing")), Kind="derived",
             Formula="closingₜ = closingₜ₋₁ + inflow − outflow", Source="CF:BCN:* ledger"),
        dict(Displayed="Runway (Beacon)", Value="∞" if runway_val is None else f"{runway_val:.1f} months",
             Kind="derived", Formula="closing / mean burn₃", Source="CF:BCN last 3 months"),
        dict(Displayed="Post-decision projections", Value="see Approvals", Kind="predicted",
             Formula="seeded 6-month simulation after human decision", Source="projection engine"),
        dict(Displayed="Approver comment", Value="decision history", Kind="user-entered",
             Formula="verbatim, escaped, hash-chained", Source="approvals table")]
    pdf = pd.DataFrame(prov)
    st.dataframe(pdf, use_container_width=True, hide_index=True, height=290)
    st.caption("Legend: " + " ".join([kind_tag(k) for k in ("measured", "derived", "predicted", "user-entered")]),
               unsafe_allow_html=True)
    with st.expander("Quarantine register — every rejected row, with reason code (nothing silently dropped)"):
        qr = pd.DataFrame(E["world"]["quarantine"])
        if len(qr): st.dataframe(qr, use_container_width=True, hide_index=True, height=300)
        else: st.caption("no quarantined rows on this configuration")
        dd = pd.DataFrame(E["world"]["dedup"])
        if len(dd):
            st.markdown("**Deterministic dedup log**"); st.dataframe(dd, use_container_width=True, hide_index=True, height=200)
    with st.expander("Data dictionary"):
        dic = [
            ("invoice_id", "str", "—", "unique per business", "measured"),
            ("business_id", "str", "—", "ATL | BCN", "measured"),
            ("customer / customer_type", "str", "—", "8 synthetic counterparties; retail|wholesale|public", "measured"),
            ("issue_date / due_date / paid_date", "date", "ISO", "2025-01 → 2026-12; paid null = open", "measured"),
            ("term_days", "int", "days", "14 | 30 | 45", "measured"),
            ("amount_usd", "float", "USD", "> 0; cents rows normalized ÷100", "measured"),
            ("recorded_at", "date", "ISO", "may lag issue by 1–2 months (late records)", "measured"),
            ("source_row / record_confidence", "int / float", "— / 0–1", "provenance + per-record parse confidence", "derived"),
            ("inflow / outflow", "float", "USD/month", "≥ 0; collections from actual paid dates", "measured"),
            ("net / closing", "float", "USD", "net=inflow−outflow; closing cumulative", "derived"),
            ("late90 / dso90 / ontime90", "float", "days / days / ratio", "trailing 90d, amount-weighted", "derived"),
            ("stab_score", "float", "0–100", "weighted composite (formula in agent output)", "derived"),
            ("runway", "float", "months", "closing/burn₃; ∞ when burn ≤ 0", "derived"),
            ("confidence (agents)", "float", "0–1", "sample size, threshold margin, quarantine penalty", "derived"),
            ("projection rows", "float", "various", "6-month post-decision simulation", "predicted"),
            ("ground-truth events", "list", "—", "stored separately; evaluation only", "measured (hidden)")]
        st.dataframe(pd.DataFrame(dic, columns=["Field", "Type", "Unit", "Range / definition", "Origin"]),
                     use_container_width=True, hide_index=True, height=380)
    with st.expander("Hand-checkable worked example (unit-test fixture)"):
        st.markdown("Invoices: amounts **$1000, $2000, $1500, $2500**; days late **0, 10, 20, 20**.")
        st.markdown("Simple mean lateness = (0+10+20+20)/4 = **12.5 d**. Amount-weighted = "
                    "(0·1000 + 10·2000 + 20·1500 + 20·2500) / 7000 = **14.285714 d**. "
                    "OLS slope of y=2,4,6,8 over x=1..4 = **2.0**. Integrity check T11 asserts these exact values.")
    st.markdown('<div class="ee-sect">Import adapter (validated preview)</div>', unsafe_allow_html=True)
    up = st.file_uploader("Upload CSV / JSON invoice feed (≤ 2 MB, synthetic or de-identified only)",
                          type=["csv", "json"], key="up_file")
    if up is not None and st.session_state.get("role") in ("analyst", "admin"):
        if st.button("Validate upload"):
            res = validate_upload(up.name, up.getvalue(), E["cfg"])
            if res["ok"]:
                chain_append(E, ROLES[st.session_state.role], "import_validated", res["name"],
                             {"sha": res["sha"], "quality": res["quality"]})
                st.success(f"{res['name']} validated · {res['quality']}")
                st.caption(res["note"])
                if res["quarantine"]: st.dataframe(pd.DataFrame(res["quarantine"]),
                                                   use_container_width=True, hide_index=True)
            else:
                chain_append(E, ROLES[st.session_state.role], "import_rejected", res["name"],
                             {"reason": res["error"]}, sev=2)
                st.error(res["error"])
    elif up is not None:
        st.caption("🔒 analyst or admin role required to import")
    with st.expander("ASSUMPTIONS & limitations (conservative choices, single-file MVP)"):
        for a in [
            "Single-file MVP: persistence is session-scoped (in-memory), replacing SQLAlchemy/Alembic; export snapshots for durability. Restarting the app rebuilds the world from the seed.",
            "Typed contracts use Pydantic models; pandera table schemas are replaced by explicit normalize-and-quarantine validation.",
            "Role switcher simulates RBAC for the demo (no real auth provider); the approval gate itself is enforced in code and self-tested.",
            "Chain hashes bind seq, sim-time, actor, action, entity and payload; wall-clock is metadata outside the hash so seeded replays are reproducible.",
            "Imports are validated previews only; a real import adapter would merge versioned records (roadmap).",
            "Revenue parity between the two businesses is a deliberate design constraint of the synthetic world; after the injected default, lost counterparty volume is redistributed to keep invoiced revenue comparable while cash collections deteriorate.",
            "Ground-truth labels live in a separate structure; integrity check T12 proves agent outputs are identical with labels removed.",
            "Projections after a human decision are clearly tagged predicted; they are seeded simulations, not forecasts.",
            "Evaluation targets are declared before measurement; misses are reported honestly (see Evaluation tab).",
            "Optional later upgrades (not built): real data adapters, auth provider, message broker, LLM enrichment behind a flag, PostgreSQL, monitoring.",
            HARD_RULE]:
            st.markdown(f"- {a}")

# ----------------------------------------------------------------------------------
# Header, status strip, main
# ----------------------------------------------------------------------------------
def render_brand(E):
    n_pass = sum(1 for c in E["integrity"] if c["passed"])
    st.markdown(f"""<div class="ee-brand">
<div class="ee-mark">⚖</div>
<div><div class="ee-title">Evidence Engine</div>
<div class="ee-sub">Autonomous SME Creditworthiness · five-agent pipeline · human-gated decisions · hash-chained audit</div></div>
<div style="margin-left:auto;text-align:right">
{chip(f"seed {E['cfg']['seed']}", "em")} {chip("CPU-only", "cy")} {chip("no API keys", "cy")}
{chip(f"integrity {n_pass}/{len(E['integrity'])}", "em" if n_pass == len(E["integrity"]) else "rd")}
</div></div>
<div class="ee-banner">⚖ <b>DECISION SUPPORT ONLY · SYNTHETIC DATA.</b> {esc(HARD_RULE)}
Every consequential action stops at <b>pending_approval</b> until a human approver decides.</div>""",
                unsafe_allow_html=True)

def render_strip(E):
    with st.container(key="statusstrip"):
        c1, c2, c3, c4, c5, c6 = st.columns([1.2, 1, 1, 1, 1.4, 1])
        with c1:
            st.selectbox("Tick speed", list(SPEEDS.keys()), index=1, key="speed",
                         label_visibility="collapsed")
        with c2:
            st.button("⤴ Jump to shock", on_click=cb_jump,
                      args=(min(E["cfg"]["shock_month"] + 2, E["cfg"]["months"]),),
                      use_container_width=True)
        with c3:
            st.button("⏩ Jump to end", on_click=cb_jump, args=(E["cfg"]["months"],),
                      use_container_width=True)
        with c4:
            st.button("↺ Reset & reseed", on_click=cb_reset, use_container_width=True)
        with c5:
            st.selectbox("Role", list(ROLES.keys()), index=2, key="role",
                         format_func=lambda r: ROLES[r], label_visibility="collapsed")
        with c6:
            st.button("⟳ Refresh", use_container_width=True)
        speed = SPEEDS[st.session_state.get("speed", "Standard")]

        @live_fragment(f"{int(speed * 1000)}ms")
        def ticker():
            E = get_E()
            if E["playing"] and E["month"] < E["cfg"]["months"]:
                advance(E, 1)
            phase, pk = phase_of(E)
            ok, _, _ = verify_chain(E["audit"])
            pending = sum(1 for r in E["recs"].values() if r["status"] == "pending_approval")
            live_led = "led-on" if E["playing"] else "led-off"
            b1, b2 = st.columns([1, 1])
            with b1:
                st.button("⏸ Pause" if E["playing"] else "▶ Play", on_click=cb_play,
                          key="tk_play", use_container_width=True)
            with b2:
                st.button("⏭ Step +1 month", on_click=cb_step, key="tk_step", use_container_width=True)
            st.markdown(f"""<div class="ee-live">
<span class="led {live_led}"></span><span class="ee-date">{mlabel(max(E["month"],1))}</span>
{chip(phase, pk)}
<span>month {E["month"]}/{E["cfg"]["months"]}</span>
{chip(f"runs {E['counters']['runs']}", "sl")}
{chip(f"events {len(E['audit'])}", "sl")}
{chip(f"pending {pending}", "am" if pending else "sl")}
<span class="led {'led-on' if ok and not E['drill'] else 'led-warn'}"></span>
<span class="ee-note">{'chain verified' if ok and not E['drill'] else 'chain check needed'}</span>
</div>""", unsafe_allow_html=True)
            st.progress(E["month"] / E["cfg"]["months"])
        ticker()
        if not FRAG_OK:
            st.caption("Auto-tick unavailable on this Streamlit build — use Step / Refresh. "
                       "Updating Streamlit restores the live clock.")

def main():
    st.set_page_config(page_title="Evidence Engine · SME Creditworthiness", page_icon="⚖️",
                       layout="wide", initial_sidebar_state="collapsed")
    inject_css()
    if "E" not in st.session_state:
        with st.spinner("Compiling synthetic world, backfilling history, running integrity checks…"):
            E = new_engine(DEFAULT_CFG)
            E["integrity"] = run_integrity(E)
            st.session_state.E = E
    E = get_E()
    render_brand(E)
    render_strip(E)
    tabs = st.tabs(["Overview", "Scenario Lab", "Agent Console", "Approvals",
                    "Evaluation", "Audit Trail", "Data & Provenance"])
    with tabs[0]: overview_tab(E)
    with tabs[1]: lab_tab(E)
    with tabs[2]: agents_tab(E)
    with tabs[3]: approvals_tab(E)
    with tabs[4]: evaluation_tab(E)
    with tabs[5]: audit_tab(E)
    with tabs[6]: data_tab(E)
    st.markdown("---")
    st.caption("Evidence Engine · simulation-first MVP · all data synthetic · "
               "decision support only — no automated approvals or rejections · "
               "runs locally on CPU with no API keys.")

main()