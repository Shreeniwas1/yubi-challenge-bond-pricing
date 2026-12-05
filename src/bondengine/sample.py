"""Deterministic synthetic bonds + market data for demos, tests and benchmarks.

Everything is driven by ``random.Random(seed)``: the same arguments always give
byte-identical output. The generated term sheets cover presets and explicit
conventions, every day count, all frequencies, zero coupons, stubs (short and
long first coupons), end-of-month rolls, step-up coupons, amortisation, and a
custom holiday calendar. A small number of deliberately invalid records (ids
prefixed ``BAD-``) exercise per-row error handling.
"""

from __future__ import annotations

import json
import math
import random
from datetime import date, timedelta
from pathlib import Path

from .calendar import WEEKENDS_ONLY, Calendar, add_months, end_of_month, register_calendar
from .daycount import DayCount
from .models import PRESETS, TermSheet
from .pricing import clean_price, dirty_price

CURVE_TENORS = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30, 40]
_CURVE_ENDS = {"INR_GSEC": (0.062, 0.073), "USD_TSY": (0.040, 0.048)}
_NSE_HOLIDAYS_MD = [(1, 1), (1, 26), (3, 14), (3, 31), (4, 14), (4, 18), (5, 1), (6, 17),
                    (8, 15), (8, 27), (10, 2), (10, 20), (11, 1), (11, 5), (12, 25)]
_IN_PRESETS = ["IN_GSEC", "IN_CORP"]
_US_PRESETS = ["US_TSY", "US_CORP", "EUR_GOVT", "UK_GILT"]
_BDCS = ["MODIFIED_FOLLOWING", "FOLLOWING", "PRECEDING"]


def _zero_rate(curve: str, t: float) -> float:
    a, b = _CURVE_ENDS[curve]
    t = min(max(t, CURVE_TENORS[0]), CURVE_TENORS[-1])
    return a + (b - a) * (1 - math.exp(-(t - 0.25) / 8.0)) / (1 - math.exp(-39.75 / 8.0))


def curves_dict() -> dict:
    return {name: [{"tenor_years": t, "zero_rate": round(_zero_rate(name, t), 8)}
                   for t in CURVE_TENORS] for name in _CURVE_ENDS}


def nse_holidays(first_year: int = 2020, last_year: int = 2060) -> list[date]:
    return [date(y, m, d) for y in range(first_year, last_year + 1) for m, d in _NSE_HOLIDAYS_MD]


def _pick(rng, weighted: list[tuple]):
    total = sum(w for _, w in weighted)
    x = rng.random() * total
    for v, w in weighted:
        x -= w
        if x < 0:
            return v
    return weighted[-1][0]


def _rand_date(rng, lo: date, hi: date) -> date:
    return lo + timedelta(days=rng.randint(0, (hi - lo).days))


def _snap28(d: date) -> date:
    return date(d.year, d.month, min(d.day, 28))


def _make_term_sheet(rng, idx: int, val: date) -> dict:
    kind = _pick(rng, [("plain", 0.67), ("zero", 0.04), ("first", 0.10), ("step", 0.05),
                       ("amort", 0.05), ("eom", 0.09)])
    family = "IN" if rng.random() < 0.45 else "US"
    d: dict = {"bond_id": f"SYN{idx:05d}"}
    max_days = int(40 * 365.25) - 40
    min_mat = val + timedelta(days=30)
    max_mat = val + timedelta(days=int(40 * 365.25))

    # conventions: preset or explicit
    preset = None
    if kind == "zero":
        freq = 0
        if rng.random() < 0.8:
            preset, family = "IN_TBILL", "IN"
    else:
        if rng.random() < 0.6:
            preset = rng.choice(_IN_PRESETS if family == "IN" else _US_PRESETS)
            freq = PRESETS[preset]["frequency"]
        else:
            freq = _pick(rng, [(1, 25), (2, 45), (4, 20), (12, 10)])
    if preset:
        d["preset"] = preset
        if rng.random() < 0.3:
            d["day_count"] = rng.choice(list(DayCount)).value
        if rng.random() < 0.2:
            d["settlement_days"] = rng.choice([0, 1, 2, 3])
    else:
        d["frequency"] = freq
        d["day_count"] = rng.choice(list(DayCount)).value
        d["settlement_days"] = rng.choice([0, 1, 1, 2, 2, 3])
    d["calendar"] = _pick(rng, [("IN_NSE", 0.6), ("WEEKENDS", 0.25), ("NULL", 0.15)]) \
        if family == "IN" else _pick(rng, [("WEEKENDS", 0.7), ("NULL", 0.15), ("IN_NSE", 0.15)])
    d["family"] = family  # removed before returning

    t = 12 // freq if freq else 0
    d["coupon_rate"] = 0.0 if kind == "zero" else (
        0.0 if rng.random() < 0.02 else round(rng.uniform(0.0, 0.14), 5))
    d["face"] = 100 if rng.random() < 0.7 else 1000
    d["redemption"] = 100 if rng.random() < 0.85 else rng.choice([101, 102, 103, 104, 105])
    if rng.random() < 0.1:
        d["yield_frequency"] = rng.choice([1, 2, 4, 12])
    d["accrual_convention"] = "UNADJUSTED" if rng.random() < 0.75 else rng.choice(_BDCS)
    d["payment_convention"] = _pick(rng, [("FOLLOWING", 0.6), ("MODIFIED_FOLLOWING", 0.2),
                                          ("UNADJUSTED", 0.1), ("PRECEDING", 0.1)])

    issue_lo, issue_hi = date(2005, 1, 1), val - timedelta(days=1)

    def skewed_days(top: int, lo: int = 30) -> int:
        return lo + int(rng.random() ** 1.6 * (top - lo))

    if kind == "zero":
        mat = val + timedelta(days=skewed_days(3650))
        d["issue_date"] = _rand_date(rng, max(issue_lo, mat - timedelta(days=3700)), issue_hi)
        d["maturity_date"] = mat
    elif kind == "first":
        d["accrual_convention"] = "UNADJUSTED"
        for _ in range(200):
            issue = _rand_date(rng, issue_lo, issue_hi)
            if rng.random() < 0.6:   # short first coupon
                first = _snap28(issue + timedelta(days=rng.randint(max(5, t * 3), t * 28)))
                ok = issue < first and add_months(first, -t) < issue
            else:                    # long first coupon (1-2 tenors)
                first = _snap28(issue + timedelta(days=rng.randint(t * 31, t * 58)))
                ok = add_months(first, -t) > issue and add_months(first, -2 * t) <= issue
            if not ok:
                continue
            target = val + timedelta(days=skewed_days(max_days))
            k = max(1, round(((target.year - first.year) * 12 + target.month - first.month) / t))
            mat = add_months(first, k * t)
            while mat < min_mat:
                k += 1
                mat = add_months(first, k * t)
            if mat > max_mat:
                continue
            d["issue_date"], d["first_coupon_date"], d["maturity_date"] = issue, first, mat
            break
        else:
            raise RuntimeError("could not build first-coupon bond")
    elif kind == "amort":
        d["accrual_convention"] = "UNADJUSTED"
        for _ in range(500):
            mat = _snap28(val + timedelta(days=skewed_days(max_days, 400) + 5))
            if not (min_mat <= mat <= max_mat):
                continue
            issue = _rand_date(rng, issue_lo, issue_hi)
            rolls = []
            k = 1
            while add_months(mat, -k * t) > issue:
                rolls.append(add_months(mat, -k * t))
                k += 1
            if len(rolls) < 3:
                continue
            n_am = min(len(rolls) - 1, rng.randint(2, 4))
            dates = sorted(rng.sample(rolls, n_am))
            pcts = [round(rng.uniform(5, 15), 2) for _ in dates]
            d["issue_date"], d["maturity_date"] = issue, mat
            d["amortization"] = [{"date": x, "percent_of_face": p} for x, p in zip(dates, pcts)]
            break
        else:
            raise RuntimeError("could not build amortising bond")
    else:
        mat = val + timedelta(days=skewed_days(max_days))
        if kind == "eom":
            d["end_of_month"] = True
            mat = end_of_month(mat)
            if mat > max_mat:
                mat = end_of_month(mat - timedelta(days=31))
        issue = _rand_date(rng, issue_lo, issue_hi)
        if kind == "eom" and rng.random() < 0.5:
            issue = end_of_month(issue)
            if issue > issue_hi:
                issue = end_of_month(issue - timedelta(days=31))
        d["issue_date"], d["maturity_date"] = issue, mat
        if kind == "step":
            lo = issue + timedelta(days=30)
            hi = mat - timedelta(days=30)
            if hi > lo:
                n = rng.randint(1, 2)
                dts = sorted(_rand_date(rng, lo, hi) for _ in range(n))
                rate, steps = d["coupon_rate"], []
                for x in dts:
                    rate = round(rate + rng.uniform(0.0025, 0.015), 5)
                    steps.append({"effective_from": x, "rate": rate})
                d["step_coupons"] = steps
    return d


def _iso(o):
    if isinstance(o, date):
        return o.isoformat()
    if isinstance(o, dict):
        return {k: _iso(v) for k, v in o.items()}
    if isinstance(o, list):
        return [_iso(v) for v in o]
    return o


_ORDER = ["bond_id", "preset", "issue_date", "maturity_date", "coupon_rate", "frequency",
          "day_count", "calendar", "accrual_convention", "payment_convention", "end_of_month",
          "first_coupon_date", "settlement_days", "face", "redemption", "yield_frequency",
          "step_coupons", "amortization"]


def _ordered(d: dict) -> dict:
    return {k: d[k] for k in _ORDER if k in d}


def _make_quotes(rng, d: dict, family: str, val: date) -> list[dict]:
    bond = TermSheet.model_validate(_iso(d)).to_bond()
    settle = bond.settlement_date(val)
    curve = "INR_GSEC" if family == "IN" else "USD_TSY"
    years = max((bond.maturity_date - val).days / 365.25, 0.05)
    y = max(_zero_rate(curve, years) + rng.uniform(0.0, 0.04), 0.001)
    types = [("clean", 45), ("yield", 25), ("dirty", 15), ("z_spread", 15)]
    n = 1 if rng.random() < 0.65 else 2
    out = []
    for _ in range(n):
        qt = _pick(rng, types)
        types = [(a, w) for a, w in types if a != qt]
        q: dict = {"bond_id": bond.bond_id, "type": qt}
        if qt == "clean":
            q["value"] = round(clean_price(bond, settle, y) * (1 + rng.gauss(0, 3e-4)), 6)
        elif qt == "dirty":
            q["value"] = round(dirty_price(bond, settle, y) * (1 + rng.gauss(0, 3e-4)), 6)
        elif qt == "yield":
            q["value"] = round(y + rng.gauss(0, 2e-4), 8)
        else:
            q["value"] = round(rng.uniform(-0.002, 0.04), 6)
        if qt == "z_spread" or (qt in ("clean", "yield") and rng.random() < 0.6) \
                or (qt == "dirty" and rng.random() < 0.3):
            q["curve"] = curve
        out.append(q)
    return out


def _bad_records(n_bad: int, val: date) -> tuple[list[dict], list[dict]]:
    bonds, quotes = [], []
    for i in range(n_bad):
        k = i % 5
        j = i // 5
        if k == 0:    # maturity before issue
            bid = f"BAD-MATBEFORE-{j}"
            bonds.append({"bond_id": bid, "preset": "IN_GSEC", "issue_date": "2020-01-15",
                          "maturity_date": "2019-01-15", "coupon_rate": 0.07})
            quotes.append({"bond_id": bid, "type": "clean", "value": 100.0})
        elif k == 1:  # unknown day count
            bid = f"BAD-DAYCOUNT-{j}"
            bonds.append({"bond_id": bid, "preset": "IN_GSEC", "issue_date": "2020-01-15",
                          "maturity_date": "2030-01-15", "coupon_rate": 0.07,
                          "day_count": "ACT/999"})
            quotes.append({"bond_id": bid, "type": "clean", "value": 100.0})
        elif k == 2:  # quote for an unknown bond
            quotes.append({"bond_id": f"BAD-UNKNOWN-{j}", "type": "clean", "value": 99.5})
        elif k == 3:  # negative price quote
            bid = f"BAD-NEGPX-{j}"
            bonds.append({"bond_id": bid, "preset": "US_TSY", "issue_date": "2022-05-15",
                          "maturity_date": "2032-05-15", "coupon_rate": 0.03})
            quotes.append({"bond_id": bid, "type": "clean", "value": -500.0})
        else:         # already matured
            bid = f"BAD-MATURED-{j}"
            bonds.append({"bond_id": bid, "preset": "IN_GSEC", "issue_date": "2015-01-15",
                          "maturity_date": (val - timedelta(days=100)).isoformat(),
                          "coupon_rate": 0.07})
            quotes.append({"bond_id": bid, "type": "clean", "value": 100.0})
    return bonds, quotes


def generate(n_bonds: int = 2000, seed: int = 7,
             valuation_date: date = date(2025, 7, 21)) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    holidays = nse_holidays()
    register_calendar(Calendar("IN_NSE", WEEKENDS_ONLY.weekend, frozenset(holidays)))
    bonds: list[dict] = []
    quotes: list[dict] = []
    for i in range(n_bonds):
        d = _make_term_sheet(rng, i, valuation_date)
        family = d.pop("family")
        qs = _make_quotes(rng, d, family, valuation_date)
        bonds.append(_ordered(_iso(d)))
        quotes.extend(qs)
    n_bad = max(5, round(0.01 * n_bonds))
    bad_b, bad_q = _bad_records(n_bad, valuation_date)
    bonds.extend(bad_b)
    quotes.extend(bad_q)
    market = {
        "valuation_date": valuation_date.isoformat(),
        "curves": curves_dict(),
        "holidays": {"IN_NSE": [h.isoformat() for h in holidays]},
        "quotes": quotes,
    }
    return bonds, market


def write_sample(dir: Path, n_bonds: int = 2000, seed: int = 7) -> tuple[Path, Path]:
    dir = Path(dir)
    dir.mkdir(parents=True, exist_ok=True)
    bonds, market = generate(n_bonds, seed)
    bp, mp = dir / "sample_bonds.json", dir / "sample_market.json"
    bp.write_text(json.dumps(bonds, indent=1), encoding="utf-8")
    mp.write_text(json.dumps(market, indent=1), encoding="utf-8")
    return bp, mp
