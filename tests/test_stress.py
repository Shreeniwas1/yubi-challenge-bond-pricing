"""Stress / robustness tests: fuzzed inputs, large batches, extreme-but-valid bonds,
determinism and malformed files. Nothing here may crash the engine or the API."""

from __future__ import annotations

import json
import math
import random
import time
from datetime import date

import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

from bondengine.api import app
from bondengine.engine import parse_term_sheets, price_batch
from bondengine.io import load_term_sheets
from bondengine.models import MarketData, Quote
from bondengine.sample import generate

FUZZ = settings(max_examples=150, deadline=None,
                suppress_health_check=[HealthCheck.too_slow, HealthCheck.data_too_large,
                                       HealthCheck.filter_too_much])

ROW_FIELDS = ("ytm", "clean_price", "dirty_price", "accrued_interest", "modified_duration",
              "convexity", "dv01")


# ------------------------------------------------------------------ helpers
def check_row(r: dict) -> None:
    for k in ROW_FIELDS:
        assert isinstance(r[k], float) and math.isfinite(r[k]), (k, r)
    assert r["dirty_price"] > 0, r
    assert abs(r["clean_price"] + r["accrued_interest"] - r["dirty_price"]) <= \
        1e-9 * max(1.0, r["dirty_price"]), r
    assert r["modified_duration"] >= 0, r


def run(term_sheets: list, market_raw: dict):
    """Parse + price; asserts conservation and row invariants. Returns None if the
    market file itself is invalid (acceptable rejection)."""
    bonds, ts_errors = parse_term_sheets(term_sheets)
    assert len(bonds) + len(ts_errors) == len(term_sheets)
    assert all(e["stage"] == "term_sheet" for e in ts_errors)
    try:
        market = MarketData.model_validate(market_raw)
    except ValidationError:
        return None
    res = price_batch(bonds, market)
    assert len(res.rows) + len(res.errors) == len(market.quotes)
    for r in res.rows:
        check_row(r)
    return bonds, ts_errors, res


VALID_TS = [
    {"bond_id": "V1", "issue_date": "2020-01-15", "maturity_date": "2035-01-15",
     "coupon_rate": 0.07, "preset": "IN_GSEC"},
    {"bond_id": "V2", "issue_date": "2022-03-01", "maturity_date": "2027-03-01",
     "coupon_rate": 0.0, "frequency": 0, "day_count": "ACT/365F"},
    {"bond_id": "V3", "issue_date": "2021-06-30", "maturity_date": "2031-06-30",
     "coupon_rate": 0.05, "frequency": 4, "day_count": "30/360", "end_of_month": True,
     "amortization": [{"date": "2029-06-30", "percent_of_face": 20}],
     "step_coupons": [{"effective_from": "2026-06-30", "rate": 0.06}]},
]

# ------------------------------------------------------------------ fuzz strategies
junk_float = st.one_of(st.floats(allow_nan=True, allow_infinity=True),
                       st.sampled_from([0.0, -1.0, 1e308, -1e308, 1e-320, 99.0, 1e9]))
junk_scalar = st.one_of(st.none(), st.booleans(), st.integers(-10**20, 10**20), junk_float,
                        st.text(max_size=20))
junk_json = st.recursive(junk_scalar, lambda c: st.one_of(
    st.lists(c, max_size=4), st.dictionaries(st.text(max_size=8), c, max_size=4)), max_leaves=8)
iso_date = st.dates(date(1, 1, 1), date(9999, 12, 31)).map(lambda d: d.isoformat())
near_date = st.dates(date(2015, 1, 1), date(2060, 1, 1)).map(lambda d: d.isoformat())
bad_date = st.one_of(st.text(max_size=12), st.sampled_from(
    ["2024-02-30", "0000-01-01", "10000-01-01", "2024-13-01", "2024/01/01", "", "NaT"]),
    st.integers(-5, 10**10), junk_float)
date_field = st.one_of(near_date, near_date, iso_date, bad_date)
freq_field = st.one_of(st.sampled_from([0, 1, 2, 4, 12]), st.integers(-5, 400), junk_scalar)
dc_field = st.one_of(st.sampled_from(["30/360", "ACT/365F", "ACT/ACT-ICMA", "ACT/ACT-ISDA",
                                      "30/360-US", "ACT/360", "act/365f"]), junk_scalar)
conv_field = st.one_of(st.sampled_from(["FOLLOWING", "MODIFIED_FOLLOWING", "PRECEDING",
                                        "UNADJUSTED", "modified following"]), junk_scalar)
preset_field = st.one_of(st.sampled_from(["IN_GSEC", "US_TSY", "in_corp", "EUR_GOVT"]), junk_scalar)
cal_field = st.one_of(st.sampled_from(["WEEKENDS", "IN_NSE", "weekends"]), junk_scalar)
num_field = st.one_of(st.floats(0.0, 0.3), junk_float, junk_scalar)
step_item = st.one_of(st.fixed_dictionaries({"effective_from": date_field, "rate": num_field}),
                      junk_json)
amort_item = st.one_of(st.fixed_dictionaries({"date": date_field, "percent_of_face": num_field}),
                       junk_json)
list_field = st.one_of(st.lists(step_item, max_size=4), junk_json)
amort_field = st.one_of(st.lists(amort_item, max_size=4), junk_json)

FIELD_STRATS = {
    "bond_id": st.one_of(st.sampled_from(["V1", "V2", "A", "B", "C", ""]), junk_scalar),
    "issue_date": date_field, "maturity_date": date_field, "first_coupon_date": date_field,
    "coupon_rate": num_field, "face": num_field, "redemption": num_field,
    "preset": preset_field, "frequency": freq_field, "yield_frequency": freq_field,
    "settlement_days": st.one_of(st.integers(-5, 400), junk_scalar),
    "day_count": dc_field, "calendar": cal_field,
    "accrual_convention": conv_field, "payment_convention": conv_field,
    "end_of_month": st.one_of(st.booleans(), junk_scalar),
    "step_coupons": list_field, "amortization": amort_field,
}


@st.composite
def term_sheet(draw):
    kind = draw(st.sampled_from(["valid_mut"] * 5 + ["random", "garbage"]))
    if kind == "garbage":
        return draw(st.one_of(st.dictionaries(st.text(max_size=8), junk_json, max_size=6),
                              st.just({})))
    if kind == "valid_mut":
        base = dict(draw(st.sampled_from(VALID_TS)))
        for k in draw(st.lists(st.sampled_from(sorted(FIELD_STRATS)), max_size=2)):
            if draw(st.integers(0, 3)) == 0:
                base.pop(k, None)
            else:
                base[k] = draw(FIELD_STRATS[k])
    else:
        base = {}
        for k, s in FIELD_STRATS.items():
            if draw(st.booleans()):
                base[k] = draw(s)
    for _ in range(draw(st.integers(0, 2))):
        base[draw(st.text(min_size=1, max_size=8))] = draw(junk_json)
    return base


def _mostly(good, bad):
    """Draw from `good` ~85% of the time, else from `bad`."""
    return st.one_of(*([good] * 6), bad)


@st.composite
def quote(draw, ids):
    qtype = draw(_mostly(st.sampled_from(["clean", "dirty", "yield", "z_spread"]), junk_scalar))
    if qtype == "yield":
        val_good = st.one_of(st.floats(-0.5, 3.0), st.floats(-1e3, 1e3))
    else:
        val_good = st.one_of(st.floats(1, 200), st.floats(-5, 300), st.floats(-1e12, 1e12),
                             st.sampled_from([0, 0.0, -0.0, 1e-9, 1e300, -100]))
    q = {"bond_id": draw(_mostly(st.sampled_from(ids), st.text(max_size=6))),
         "type": qtype,
         "value": draw(_mostly(val_good, junk_scalar))}
    if draw(st.booleans()):
        q["curve"] = draw(_mostly(st.sampled_from(["INR_GSEC", "NOPE", None]), st.just(5)))
    if draw(st.booleans()):
        q["settlement_date"] = draw(_mostly(near_date, st.one_of(
            st.dates(date(1, 1, 1), date(9999, 12, 31)).map(lambda d: d.isoformat()), bad_date)))
    return q


@st.composite
def scenario(draw):
    sheets = draw(st.lists(term_sheet(), max_size=6)) + [dict(v) for v in VALID_TS]
    ids = ["V1", "V2", "V3", "A", "B", "GHOST"] + [s["bond_id"] for s in sheets
                                                   if isinstance(s.get("bond_id"), str)]
    quotes = draw(st.lists(quote(ids), min_size=3, max_size=15))
    # MarketData rejects the whole file on one bad quote, which would starve the pricing path:
    # keep the valid quotes (plus the first invalid one so rejection is still exercised).
    kept, bad = [], []
    for q in quotes:
        try:
            Quote.model_validate(q)
            kept.append(q)
        except ValidationError:
            bad.append(q)
    quotes = kept + (bad[:1] if draw(st.booleans()) else [])
    market = {
        "valuation_date": draw(st.one_of(*([st.dates(date(2022, 6, 1), date(2030, 1, 1))
                                           .map(lambda d: d.isoformat())] * 6), near_date,
                                         st.dates(date(1, 1, 1), date(9999, 12, 31))
                                         .map(lambda d: d.isoformat()), bad_date)),
        "quotes": quotes,
        # NB: calendar registry is process-wide, so only fixed-content calendars are fuzzed
        # (conflicting redefinitions are covered by a dedicated regression test).
        "curves": draw(st.one_of(st.just({}), st.just({"INR_GSEC": [
            {"tenor_years": 1, "zero_rate": 0.06}, {"tenor_years": 10, "zero_rate": 0.07}]}),
            st.just({}), st.just({}),
            st.dictionaries(st.text(max_size=5), st.lists(junk_json, min_size=1, max_size=3),
                            max_size=2))),
        "holidays": draw(st.one_of(st.just({}), st.just({}), st.just({"FZ_CAL": ["2025-01-01"]}),
                                   st.dictionaries(st.text(max_size=5), junk_json, max_size=2))),
    }
    return sheets, market


# ------------------------------------------------------------------ 1. fuzzed batch
@FUZZ
@given(scenario())
def test_fuzzed_batch_never_crashes(sc):
    sheets, market = sc
    run(sheets, market)


@FUZZ
@given(st.lists(term_sheet(), min_size=1, max_size=6), st.data())
def test_fuzzed_batch_with_valid_market(sheets, data):
    """Market side always valid, so every parsed bond reaches the pricing path."""
    sheets = sheets + [dict(v) for v in VALID_TS]
    ids = ["V1", "V2", "V3", "GHOST"] + [s["bond_id"] for s in sheets
                                         if isinstance(s.get("bond_id"), str) and s["bond_id"]]
    quotes = data.draw(st.lists(st.builds(
        lambda b, t, v, d: {"bond_id": b, "type": t, "value": v, "settlement_date": d},
        st.sampled_from(ids), st.sampled_from(["clean", "dirty", "yield", "z_spread"]),
        st.one_of(st.floats(-2, 250), st.sampled_from([0.0, 1e-12, 1e12, -1e12])),
        st.one_of(st.none(), st.dates(date(1, 1, 1), date(9999, 12, 31)).map(
            lambda d: d.isoformat()), near_date)), min_size=1, max_size=20))
    out = run(sheets, {"valuation_date": data.draw(near_date), "quotes": quotes})
    assert out is not None


# ------------------------------------------------------------------ 2. API fuzz
api = TestClient(app, raise_server_exceptions=False)
ENDPOINTS = ["/v1/analytics", "/v1/cashflows", "/v1/batch"]


@st.composite
def api_body(draw, endpoint):
    ts = draw(term_sheet())
    if draw(st.integers(0, 9)) == 0:
        return draw(junk_json)
    extra = {}
    if endpoint == "/v1/batch":
        sheets = [ts, dict(VALID_TS[0]), *draw(st.lists(term_sheet(), max_size=3))]
        ids = ["V1", "A", "GHOST"] + [s["bond_id"] for s in sheets if isinstance(s.get("bond_id"), str)]
        return {"term_sheets": sheets, "market": {
            "valuation_date": draw(near_date),
            "quotes": draw(st.lists(quote(ids), max_size=8)),
            "curves": {}, "holidays": {}}}
    extra["term_sheet"] = ts if draw(st.booleans()) else ({**VALID_TS[0], **{
        k: draw(FIELD_STRATS[k]) for k in draw(st.lists(st.sampled_from(sorted(FIELD_STRATS)), max_size=2))}})
    for k in ("settlement_date", "trade_date"):
        if draw(st.booleans()):
            extra[k] = draw(date_field)
    if endpoint == "/v1/analytics":
        for k in ("ytm", "clean", "dirty"):
            if draw(st.booleans()):
                extra[k] = draw(st.one_of(junk_float, junk_scalar, st.floats(-1, 300)))
    return extra


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_api_never_5xx(endpoint):
    @FUZZ
    @given(api_body(endpoint))
    def inner(body):
        try:
            payload = json.dumps(body, allow_nan=True)
        except (TypeError, ValueError):
            return
        r = api.post(endpoint, content=payload, headers={"content-type": "application/json"})
        assert r.status_code < 500, (r.status_code, payload[:500], r.text[:300])
    inner()


@pytest.mark.parametrize("endpoint", ENDPOINTS)
def test_api_non_json_bodies(endpoint):
    for content in (b"", b"{", b"\xff\xfe", b"null", b"[]", b'"x"', b"NaN", b'{"term_sheet": NaN}'):
        r = api.post(endpoint, content=content, headers={"content-type": "application/json"})
        assert r.status_code < 500, (endpoint, content, r.status_code)


# ------------------------------------------------------------------ 3. large batch
def test_large_batch_20000():
    bonds_raw, market_raw = generate(n_bonds=20000, seed=3)
    market = MarketData.model_validate(market_raw)
    t0 = time.perf_counter()
    bonds, ts_errors = parse_term_sheets(bonds_raw)
    res = price_batch(bonds, market)
    elapsed = time.perf_counter() - t0
    print(f"\n20000-bond batch: {len(market.quotes)} quotes in {elapsed:.2f}s")
    assert elapsed < 60
    assert len(bonds) + len(ts_errors) == len(bonds_raw)
    assert all(e["bond_id"].startswith("BAD-") for e in ts_errors)
    assert len(res.rows) + len(res.errors) == len(market.quotes)
    assert all(e["bond_id"].startswith("BAD-") for e in res.errors), \
        [e for e in res.errors if not e["bond_id"].startswith("BAD-")][:5]
    priced = {r["bond_id"] for r in res.rows}
    assert not any(b.startswith("BAD-") for b in priced)
    for q in market.quotes:
        if not q.bond_id.startswith("BAD-"):
            assert q.bond_id in priced
    for r in res.rows:
        check_row(r)


# ------------------------------------------------------------------ 4. extreme but valid
def _bond(bid, issue, mat, coupon, **kw):
    return {"bond_id": bid, "issue_date": issue, "maturity_date": mat, "coupon_rate": coupon, **kw}


def _price(bond: dict, qtype: str, value: float, settle: str | None = None, val="2025-01-02"):
    bonds, errs = parse_term_sheets([bond])
    assert not errs, errs
    q = {"bond_id": bond["bond_id"], "type": qtype, "value": value}
    if settle:
        q["settlement_date"] = settle
    res = price_batch(bonds, MarketData.model_validate({"valuation_date": val, "quotes": [q]}))
    return res


EXTREME = [
    ("100y_monthly", _bond("X", "2025-01-01", "2125-01-01", 0.06, frequency=12, day_count="30/360"),
     "yield", 0.06, "2025-01-01"),
    ("1_day_to_maturity", _bond("X", "2020-01-15", "2025-01-15", 0.07, frequency=2),
     "yield", 0.05, "2025-01-14"),
    ("coupon_0pct", _bond("X", "2020-01-15", "2035-01-15", 0.0, frequency=2), "yield", 0.04,
     "2025-01-20"),
    ("coupon_99pct", _bond("X", "2020-01-15", "2035-01-15", 0.99, frequency=2), "yield", 0.04,
     "2025-01-20"),
    ("yield_-40pct", _bond("X", "2020-01-15", "2035-01-15", 0.05, frequency=2), "yield", -0.40,
     "2025-01-20"),
    ("yield_+200pct", _bond("X", "2020-01-15", "2035-01-15", 0.05, frequency=2), "yield", 2.0,
     "2025-01-20"),
    ("face_1e9", _bond("X", "2020-01-15", "2035-01-15", 0.05, frequency=2, face=1e9,
                       redemption=1e9), "yield", 0.05, "2025-01-20"),
    ("settle_on_issue", _bond("X", "2025-01-15", "2035-01-15", 0.05, frequency=2), "yield", 0.05,
     "2025-01-15"),
    ("settle_day_before_maturity", _bond("X", "2015-01-15", "2035-01-15", 0.05, frequency=1),
     "yield", 0.05, "2035-01-14"),
    ("monthly_100y_neg_yield", _bond("X", "2025-01-01", "2125-01-01", 0.01, frequency=12), "yield",
     -0.05, "2025-01-01"),
]


@pytest.mark.parametrize("name,bond,qtype,value,settle", EXTREME, ids=[e[0] for e in EXTREME])
def test_extreme_bond_roundtrip(name, bond, qtype, value, settle):
    res = _price(bond, qtype, value, settle)
    assert not res.errors, res.errors
    (row,) = res.rows
    check_row(row)
    assert row["ytm"] == pytest.approx(value, abs=1e-12)
    if row["dv01"] <= 1e-6:
        return
    res2 = _price(bond, "clean", row["clean_price"], settle)
    assert not res2.errors, res2.errors
    (row2,) = res2.rows
    check_row(row2)
    assert abs(row2["ytm"] - row["ytm"]) <= 1e-9, (row["ytm"], row2["ytm"])
    res3 = _price(bond, "dirty", row["dirty_price"], settle)
    assert abs(res3.rows[0]["ytm"] - row["ytm"]) <= 1e-9


def test_30y_zero_coupon_near_zero_price():
    bond = _bond("Z", "2025-01-01", "2055-01-01", 0.0, frequency=0, day_count="ACT/365F",
                 yield_frequency=1)
    res = _price(bond, "clean", 0.01, "2025-01-01")
    assert not res.errors, res.errors
    row = res.rows[0]
    check_row(row)
    assert row["clean_price"] == pytest.approx(0.01, rel=1e-9)
    if row["dv01"] > 1e-6:
        back = _price(bond, "yield", row["ytm"], "2025-01-01")
        assert back.rows[0]["clean_price"] == pytest.approx(0.01, rel=1e-8)
    else:
        assert row["ytm"] > 0.3  # absurdly high yield, solver still finite


# ------------------------------------------------------------------ 5. determinism
def _key(r):
    return (r["bond_id"], r["quote_type"], r["quote_value"])


def test_duplicate_quotes_identical_rows():
    bonds, _ = parse_term_sheets(VALID_TS)
    q = {"bond_id": "V1", "type": "clean", "value": 101.25}
    res = price_batch(bonds, MarketData.model_validate(
        {"valuation_date": "2025-03-03", "quotes": [q] * 50}))
    assert len(res.rows) == 50 and not res.errors
    assert all(r == res.rows[0] for r in res.rows)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_shuffle_invariance(seed):
    bonds_raw, market_raw = generate(n_bonds=300, seed=11)
    bonds, _ = parse_term_sheets(bonds_raw)
    base = price_batch(bonds, MarketData.model_validate(market_raw))
    shuffled = dict(market_raw)
    qs = list(market_raw["quotes"])
    random.Random(seed).shuffle(qs)
    shuffled["quotes"] = qs
    other = price_batch(bonds, MarketData.model_validate(shuffled))
    assert len(base.rows) == len(other.rows) and len(base.errors) == len(other.errors)
    a = {_key(r): r for r in base.rows}
    b = {_key(r): r for r in other.rows}
    assert a.keys() == b.keys()
    for k in a:
        assert a[k] == b[k], k


# ------------------------------------------------------------------ 6. malformed CSV
def test_malformed_csv(tmp_path):
    content = (
        "﻿bond_id,issue_date,maturity_date,coupon_rate,preset,frequency,face\n"
        "OK1,2020-01-15,2035-01-15,0.07,IN_GSEC,,100\n"
        "\n"
        "RAGGED_SHORT,2020-01-15\n"
        "RAGGED_LONG,2020-01-15,2035-01-15,0.07,IN_GSEC,2,100,extra,cells,here\n"
        "NONNUM,2020-01-15,2035-01-15,seven percent,IN_GSEC,x,abc\n"
        "NAN,2020-01-15,2035-01-15,nan,IN_GSEC,2,inf\n"
        ",2020-01-15,2035-01-15,0.07,IN_GSEC,2,100\n"
        "BADDATE,15/01/2020,2035-13-45,0.07,IN_GSEC,2,100\n"
        "   \n"
        "OK2,2021-01-15,2031-01-15,0.05,US_TSY,,\n"
        "OK1,2020-01-15,2035-01-15,0.07,IN_GSEC,,100\n"
    )
    p = tmp_path / "ts.csv"
    p.write_bytes(content.encode("utf-8"))
    rows = load_term_sheets(p)
    bonds, errors = parse_term_sheets(rows)
    assert len(bonds) + len(errors) == len(rows)
    assert {"OK1", "OK2"} <= set(bonds)
    assert len(errors) >= 6
    assert all(e["stage"] == "term_sheet" and e["error"] for e in errors)
    bad_ids = {e["bond_id"] for e in errors}
    assert {"RAGGED_SHORT", "NONNUM", "NAN", "BADDATE"} <= bad_ids

    # wrong column names entirely
    p2 = tmp_path / "wrong.csv"
    p2.write_text("id,start,end,rate\nA,2020-01-01,2030-01-01,0.05\nB,1,2\n", encoding="utf-8")
    rows2 = load_term_sheets(p2)
    bonds2, errors2 = parse_term_sheets(rows2)
    assert not bonds2 and len(errors2) == len(rows2)

    # header-only and empty files
    for name, text in (("hdr.csv", "bond_id,issue_date\n"), ("empty.csv", "")):
        pp = tmp_path / name
        pp.write_text(text, encoding="utf-8")
        assert parse_term_sheets(load_term_sheets(pp)) == ({}, [])


@settings(max_examples=60, deadline=None)
@given(st.lists(st.lists(st.text(alphabet=st.characters(blacklist_categories=("Cs",),
                                                        blacklist_characters="\r\x00"),
                                 max_size=12), max_size=10), max_size=8))
def test_random_csv_never_crashes(tmp_path_factory, grid):
    import csv
    p = tmp_path_factory.mktemp("csv") / "r.csv"
    with p.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["bond_id", "issue_date", "maturity_date", "coupon_rate", "frequency", "face"])
        w.writerows(grid)
    rows = load_term_sheets(p)
    bonds, errors = parse_term_sheets(rows)
    assert len(bonds) + len(errors) == len(rows)


# ------------------------------------------------------------------ regressions for fuzz-found bugs
@pytest.mark.parametrize("endpoint", ["/v1/analytics", "/v1/cashflows"])
@pytest.mark.parametrize("dc", [5, False, [1], 1.5])
def test_non_string_day_count_is_422(endpoint, dc):
    """Regression (found by fuzzing): used to raise AttributeError -> HTTP 500."""
    body = {"term_sheet": {**VALID_TS[0], "day_count": dc}, "ytm": 0.05, "settlement_date": "2025-01-02"}
    assert api.post(endpoint, json=body).status_code == 422


@pytest.mark.parametrize("endpoint", ["/v1/analytics", "/v1/cashflows"])
def test_huge_settlement_days_is_422(endpoint):
    body = {"term_sheet": {**VALID_TS[0], "settlement_days": 10**9}}
    if endpoint == "/v1/analytics":
        body["ytm"] = 0.05
    assert api.post(endpoint, json=body).status_code == 422


def test_empty_curve_is_a_per_quote_error():
    """Regression (found by fuzzing): an empty curve used to abort the whole batch."""
    bonds, _ = parse_term_sheets(VALID_TS)
    m = MarketData.model_validate({"valuation_date": "2025-03-03", "curves": {"C": []},
                                   "quotes": [{"bond_id": "V1", "type": "clean", "value": 100, "curve": "C"},
                                              {"bond_id": "V1", "type": "clean", "value": 100}]})
    r = price_batch(bonds, m)
    assert len(r.rows) == 1 and len(r.errors) == 1 and "no points" in r.errors[0]["error"]


def test_holiday_calendar_conflict_fails_affected_quotes_only():
    """Regression (found by fuzzing): a conflicting calendar used to abort the whole batch.

    Bonds on the rejected calendar must not be priced with the other definition."""
    bonds, _ = parse_term_sheets(VALID_TS)
    m = MarketData.model_validate({"valuation_date": "2025-03-03", "holidays": {"weekends": ["2025-01-01"]},
                                   "quotes": [{"bond_id": "V1", "type": "clean", "value": 100}]})
    r = price_batch(bonds, m)
    on_weekends = bonds["V1"].calendar == "WEEKENDS"
    assert len(r.errors) == (1 if on_weekends else 0) and len(r.rows) + len(r.errors) == 1
