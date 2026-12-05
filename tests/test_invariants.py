"""Core financial invariants, checked on randomly generated bonds (no oracle needed)."""
from __future__ import annotations

import itertools
import math
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from bondengine.calendar import BusinessDayConvention as BDC
from bondengine.daycount import DayCount, year_fraction
from bondengine.engine import PackedFlows, parse_term_sheets, price_batch, solve_yields
from bondengine.instrument import Bond, build_cashflows
from bondengine.models import MarketData
from bondengine.pricing import (
    PricingError,
    accrued_interest,
    analytics,
    clean_price,
    dirty_price,
    live_flows,
    yield_from_clean,
)
from strategies import bond_and_settlement, bullet_bonds, yields

S = settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])


@S
@given(bond_and_settlement(), yields)
def test_clean_plus_accrued_is_dirty(bs, y):
    bond, settle = bs
    assert math.isclose(clean_price(bond, settle, y) + accrued_interest(bond, settle),
                        dirty_price(bond, settle, y), rel_tol=1e-13, abs_tol=1e-12)


@S
@given(bond_and_settlement(), yields, st.floats(1e-4, 0.05))
def test_price_strictly_decreasing_and_convex_in_yield(bs, y, h):
    bond, settle = bs
    a = analytics(bond, settle, ytm=y)
    if a.dv01 < 1e-6:          # price independent of yield (zero-time flows only)
        return
    p0 = dirty_price(bond, settle, y - h)
    p1 = dirty_price(bond, settle, y)
    p2 = dirty_price(bond, settle, y + h)
    assert p0 > p1 > p2
    assert p0 + p2 - 2 * p1 >= -1e-9 * p1          # convexity


@S
@given(bond_and_settlement(), yields)
def test_yield_price_round_trip(bs, y):
    bond, settle = bs
    a = analytics(bond, settle, ytm=y)
    y2 = yield_from_clean(bond, settle, a.clean_price)
    assert math.isclose(clean_price(bond, settle, y2), a.clean_price, rel_tol=1e-12, abs_tol=1e-12)


@S
@given(bond_and_settlement(), yields)
def test_dv01_and_convexity_match_finite_differences(bs, y):
    bond, settle = bs
    a = analytics(bond, settle, ytm=y)
    h = 1e-4
    up, dn = dirty_price(bond, settle, y + h), dirty_price(bond, settle, y - h)
    assert math.isclose(a.dv01, (dn - up) / 2, rel_tol=1e-5, abs_tol=1e-9)
    fd_convexity = (up + dn - 2 * a.dirty_price) / (a.dirty_price * h * h)
    assert math.isclose(a.convexity, fd_convexity, rel_tol=1e-3, abs_tol=1e-3)


@S
@given(bond_and_settlement())
def test_accrued_bounded_by_current_coupon(bs):
    bond, settle = bs
    cfs = build_cashflows(bond)
    acc_amount = live_flows(bond, settle).accrued_amount
    nxt = next(cf for cf in cfs.flows if cf.pay_date > settle)
    coupon = sum(cf.amount for cf in cfs.flows if cf.is_coupon and cf.pay_date == nxt.pay_date)
    if nxt.is_coupon and nxt.ex_date is not None and nxt.ex_date <= settle:
        assert -coupon - 1e-9 <= acc_amount <= 1e-12      # ex-coupon: rebate to the buyer
    else:
        assert -1e-12 <= acc_amount <= coupon + 1e-9


@S
@given(bullet_bonds(with_stubs=False))
def test_schedule_structure(bond):
    cfs = build_cashflows(bond)
    d = cfs.schedule.dates
    assert all(a < b for a, b in itertools.pairwise(d)), "schedule dates strictly increasing"
    assert len(cfs.schedule.is_regular) == len(d) - 1
    assert cfs.flows[-1].is_coupon is False
    pays = [cf.pay_date for cf in cfs.flows]
    assert pays == sorted(pays), "cash flows in payment order"


@S
@given(bond_and_settlement(), yields)
def test_macaulay_duration_bounds(bs, y):
    bond, settle = bs
    a = analytics(bond, settle, ytm=y)
    lf = live_flows(bond, settle)
    assert -1e-12 <= a.macaulay_duration <= lf.times[-1] + 1e-9


@S
@given(bond_and_settlement(), yields)
def test_deterministic_bitwise(bs, y):
    bond, settle = bs
    live_flows.cache_clear()
    build_cashflows.cache_clear()
    a1 = analytics(bond, settle, ytm=y)
    live_flows.cache_clear()
    build_cashflows.cache_clear()
    a2 = analytics(bond, settle, ytm=y)
    assert a1 == a2


# ---------------------------------------------------------------- identities

@pytest.mark.parametrize("dc", [DayCount.ACT_ACT_ICMA, DayCount.THIRTY_360_BOND,
                                DayCount.THIRTY_E_360])
@pytest.mark.parametrize("freq", [1, 2, 4, 12])
def test_par_bond_prices_at_par_on_coupon_dates(dc, freq):
    """Yield == coupon on a coupon date => clean price == 100 exactly."""
    bond = Bond("P", date(2020, 6, 15), date(2040, 6, 15), 0.0735, freq, dc, calendar="NULL")
    for cf in build_cashflows(bond).flows[:-2:3]:
        assert abs(clean_price(bond, cf.pay_date, 0.0735) - 100.0) < 1e-10


def test_zero_coupon_duration_equals_maturity():
    bond = Bond("Z", date(2024, 1, 1), date(2034, 1, 1), 0.0, 0, DayCount.ACT_365F,
                calendar="NULL", yield_frequency=1)
    s = date(2025, 3, 3)
    a = analytics(bond, s, ytm=0.07)
    assert math.isclose(a.macaulay_duration, year_fraction(DayCount.ACT_365F, s, date(2034, 1, 1)),
                        rel_tol=1e-12)
    assert math.isclose(a.dirty_price, 100 / 1.07 ** a.macaulay_duration, rel_tol=1e-12)
    assert a.accrued == 0.0


def test_pull_to_par():
    bond = Bond("T", date(2020, 1, 15), date(2030, 1, 15), 0.05, 2, DayCount.ACT_ACT_ICMA)
    gaps = [abs(clean_price(bond, date(y, 1, 15), 0.09) - 100) for y in range(2021, 2030)]
    assert gaps == sorted(gaps, reverse=True)


def test_settlement_on_coupon_date_excludes_that_coupon():
    bond = Bond("C", date(2020, 3, 1), date(2030, 3, 1), 0.06, 2, DayCount.THIRTY_360_BOND,
                calendar="NULL")
    on = live_flows(bond, date(2025, 3, 1))
    before = live_flows(bond, date(2025, 2, 28))
    assert len(before.amounts) == len(on.amounts) + 1
    assert accrued_interest(bond, date(2025, 3, 1)) == 0.0


def test_leap_day_maturity_end_of_month():
    bond = Bond("F", date(2020, 2, 29), date(2028, 2, 29), 0.04, 2, DayCount.ACT_ACT_ICMA,
                calendar="NULL", end_of_month=True)
    dates = build_cashflows(bond).schedule.dates
    assert date(2027, 8, 31) in dates and date(2027, 2, 28) in dates


# ---------------------------------------------------------------- term-sheet features

def test_step_up_coupon_amounts():
    bond = Bond("S", date(2024, 1, 1), date(2027, 1, 1), 0.06, 1, DayCount.THIRTY_360_BOND,
                calendar="NULL", step_coupons=((date(2025, 1, 1), 0.07), (date(2026, 1, 1), 0.08)))
    coupons = [round(cf.amount, 12) for cf in build_cashflows(bond).flows if cf.is_coupon]
    assert coupons == [6.0, 7.0, 8.0]


def test_amortising_bond_quotes_per_outstanding_and_conserves_principal():
    bond = Bond("A", date(2024, 1, 1), date(2028, 1, 1), 0.08, 1, DayCount.THIRTY_360_BOND,
                calendar="NULL", amortization=((date(2026, 1, 1), 25.0), (date(2027, 1, 1), 25.0)))
    cfs = build_cashflows(bond)
    principal = sum(cf.amount for cf in cfs.flows if not cf.is_coupon)
    assert math.isclose(principal, 100.0)
    coupons = [cf.amount for cf in cfs.flows if cf.is_coupon]
    assert [round(c, 10) for c in coupons] == [8.0, 8.0, 6.0, 4.0]
    assert cfs.notional_at(date(2026, 6, 1)) == 75.0
    # a par-coupon amortiser priced at its coupon rate on a coupon date is at par
    assert abs(clean_price(bond, date(2026, 1, 1), 0.08) - 100.0) < 1e-10


# ---------------------------------------------------------------- adversarial inputs

@pytest.mark.parametrize("kwargs, match", [
    (dict(maturity_date=date(2019, 1, 1)), "maturity"),
    (dict(frequency=3), "frequency"),
    (dict(coupon_rate=1.5), "coupon_rate"),
    (dict(face=-100.0), "positive"),
    (dict(amortization=((date(2025, 1, 1), 100.0),)), "amortisation"),
])
def test_invalid_term_sheets_rejected(kwargs, match):
    base = dict(bond_id="X", issue_date=date(2020, 1, 1), maturity_date=date(2030, 1, 1),
                coupon_rate=0.05)
    base.update(kwargs)
    with pytest.raises(ValueError, match=match):
        build_cashflows(Bond(**base))


def test_pricing_errors():
    bond = Bond("E", date(2020, 1, 1), date(2030, 1, 1), 0.05, 2, DayCount.ACT_ACT_ICMA)
    with pytest.raises(PricingError, match="matured"):
        live_flows(bond, date(2031, 1, 1))
    with pytest.raises(PricingError, match="before issue"):
        live_flows(bond, date(2019, 1, 1))
    for bad in (0.0, -5.0, float("nan"), float("inf")):
        with pytest.raises(PricingError):
            yield_from_clean(bond, date(2025, 1, 1), bad)
    with pytest.raises(PricingError):
        yield_from_clean(bond, date(2025, 1, 1), 10_000.0)   # beyond any sane yield


def test_amortization_date_must_be_coupon_date():
    bond = Bond("A", date(2024, 1, 1), date(2028, 1, 1), 0.08, 1, DayCount.THIRTY_360_BOND,
                calendar="NULL", amortization=((date(2026, 2, 1), 25.0),))
    with pytest.raises(ValueError, match="not an interim coupon date"):
        build_cashflows(bond)


# ---------------------------------------------------------------- batch engine

@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.lists(st.tuples(bond_and_settlement(), yields), min_size=1, max_size=40))
def test_vectorised_solver_matches_scalar(items):
    flows = [live_flows(b, s) for (b, s), _ in items]
    targets = np.array([analytics(b, s, ytm=y).dirty_price for (b, s), y in items])
    ys, ok = solve_yields(PackedFlows.pack(flows), targets, flows)
    for (bond, settle), y_hat, target in zip([i[0] for i in items], ys, targets):
        assert math.isclose(dirty_price(bond, settle, float(y_hat)), target,
                            rel_tol=1e-11, abs_tol=1e-11)


def _batch(quotes):
    bonds, _ = parse_term_sheets([
        {"bond_id": f"B{i}", "issue_date": "2020-01-15", "maturity_date": f"20{30 + i}-01-15",
         "coupon_rate": 0.05 + i / 1000, "preset": "IN_GSEC"} for i in range(5)])
    return bonds, MarketData.model_validate({"valuation_date": "2025-07-21", "quotes": quotes})


def test_batch_is_order_independent_and_isolates_bad_rows():
    quotes = [{"bond_id": f"B{i}", "type": "clean", "value": 95 + i} for i in range(5)]
    quotes += [{"bond_id": "NOPE", "type": "clean", "value": 99},
               {"bond_id": "B1", "type": "clean", "value": -3}]
    r1 = price_batch(*_batch(quotes))
    r2 = price_batch(*_batch(list(reversed(quotes))))
    key = lambda rows: sorted(rows, key=lambda r: r["bond_id"])
    assert key(r1.rows) == key(r2.rows)
    assert len(r1.rows) == 5 and len(r1.errors) == 2


def test_batch_matches_scalar_analytics():
    quotes = [{"bond_id": f"B{i}", "type": t, "value": v}
              for i in range(5) for t, v in (("clean", 97.0 + i), ("yield", 0.07))]
    bonds, market = _batch(quotes)
    for row in price_batch(bonds, market).rows:
        bond = bonds[row["bond_id"]]
        settle = date.fromisoformat(row["settlement_date"])
        ref = analytics(bond, settle, ytm=row["ytm"])
        assert math.isclose(row["clean_price"], ref.clean_price, rel_tol=1e-12)
        assert math.isclose(row["modified_duration"], ref.modified_duration, rel_tol=1e-11)
        assert math.isclose(row["convexity"], ref.convexity, rel_tol=1e-10)


def test_z_spread_round_trip():
    bonds, _ = _batch([])
    market = MarketData.model_validate({
        "valuation_date": "2025-07-21",
        "curves": {"G": [{"tenor_years": 1, "zero_rate": 0.06}, {"tenor_years": 10, "zero_rate": 0.07}]},
        "quotes": [{"bond_id": "B2", "type": "z_spread", "value": 0.0125, "curve": "G"}]})
    row = price_batch(bonds, market).rows[0]
    market2 = MarketData.model_validate({
        "valuation_date": "2025-07-21", "curves": market.model_dump()["curves"],
        "quotes": [{"bond_id": "B2", "type": "clean", "value": row["clean_price"], "curve": "G"}]})
    assert abs(price_batch(bonds, market2).rows[0]["z_spread"] - 0.0125) < 1e-12


def test_settlement_respects_holiday_calendar():
    bond = Bond("H", date(2020, 1, 1), date(2030, 1, 1), 0.05, 2, DayCount.ACT_ACT_ICMA,
                settlement_days=1)
    assert bond.settlement_date(date(2025, 7, 25)) == date(2025, 7, 28)   # Fri -> Mon
    assert bond.settlement_date(date(2019, 1, 1)) == date(2020, 1, 1)     # floored at issue


def test_unadjusted_vs_following_payment_dates():
    kw = dict(bond_id="P", issue_date=date(2024, 3, 2), maturity_date=date(2026, 3, 1),
              coupon_rate=0.05, frequency=1, day_count=DayCount.ACT_365F)
    pay_f = [cf.pay_date for cf in build_cashflows(Bond(**kw)).flows]
    pay_u = [cf.pay_date for cf in build_cashflows(
        Bond(**kw, payment_convention=BDC.UNADJUSTED)).flows]
    assert date(2026, 3, 2) in pay_f and date(2026, 3, 1) in pay_u   # 1 Mar 2026 is a Sunday
    assert all(d.weekday() < 5 for d in pay_f)
    assert pay_f[0] - pay_u[0] <= timedelta(days=2)


def test_non_finite_quotes_rejected_at_the_boundary():
    import pydantic
    for bad in ("nan", "inf"):
        with pytest.raises(pydantic.ValidationError):
            MarketData.model_validate({"valuation_date": "2025-07-21",
                                       "quotes": [{"bond_id": "B", "type": "yield", "value": bad}]})


def test_calendar_registry_refuses_conflicting_redefinition():
    from bondengine.calendar import Calendar, register_calendar
    register_calendar(Calendar("TEST_CAL", holidays=frozenset({date(2025, 1, 1)})))
    register_calendar(Calendar("TEST_CAL", holidays=frozenset({date(2025, 1, 1)})))   # identical: ok
    with pytest.raises(ValueError, match="different holidays"):
        register_calendar(Calendar("TEST_CAL", holidays=frozenset({date(2025, 1, 2)})))
    with pytest.raises(ValueError, match="built in"):
        register_calendar(Calendar("WEEKENDS", holidays=frozenset({date(2025, 1, 2)})))


def test_bond_hash_is_cached_and_consistent_with_equality():
    kw = dict(bond_id="H", issue_date=date(2020, 1, 1), maturity_date=date(2030, 1, 1),
              coupon_rate=0.05)
    assert Bond(**kw) == Bond(**kw) and hash(Bond(**kw)) == hash(Bond(**kw))
    assert Bond(**kw) != Bond(**{**kw, "coupon_rate": 0.051})


def test_ex_coupon_gilt_style():
    """7 business days ex-dividend: coupon excluded, negative accrued, price continuous."""
    bond = Bond("G", date(2020, 1, 22), date(2030, 1, 22), 0.04, 2, DayCount.ACT_ACT_ICMA,
                ex_coupon_days=7, ex_coupon_business=True)
    pay = date(2025, 7, 22)                        # Tuesday
    ex = date(2025, 7, 11)                         # 7 business days earlier
    assert next(cf for cf in build_cashflows(bond).flows if cf.pay_date == pay).ex_date == ex
    cum, xd = live_flows(bond, date(2025, 7, 10)), live_flows(bond, ex)
    assert cum.amounts[0] > 0 and xd.amounts[0] == 0.0
    assert accrued_interest(bond, date(2025, 7, 10)) > 0 > accrued_interest(bond, ex)
    # dirty price drops by ~the coupon across the ex date; clean price barely moves
    d_cum, d_xd = dirty_price(bond, date(2025, 7, 10), 0.05), dirty_price(bond, ex, 0.05)
    assert 1.9 < d_cum - d_xd < 2.1
    assert abs(clean_price(bond, date(2025, 7, 10), 0.05) - clean_price(bond, ex, 0.05)) < 0.02
    assert accrued_interest(bond, pay) == 0.0


# ---------------------------------------------------------------- callable bonds

def _callable(calls):
    return Bond("C", date(2020, 3, 15), date(2035, 3, 15), 0.08, 2, DayCount.THIRTY_360_BOND,
                calendar="NULL", call_schedule=tuple(calls))


def test_yield_to_call_equals_bullet_bond_maturing_on_call_date():
    """Calling at par on a coupon date == a bullet bond that matures on that date."""
    callable_ = _callable([(date(2028, 3, 15), 100.0)])
    bullet = Bond("B", date(2020, 3, 15), date(2028, 3, 15), 0.08, 2, DayCount.THIRTY_360_BOND,
                  calendar="NULL")
    s = date(2025, 7, 22)
    from bondengine.pricing import solve_yield, to_call_flows
    for clean in (92.0, 100.0, 108.0):
        dirty = clean + accrued_interest(callable_, s)
        ytc = solve_yield(to_call_flows(callable_, s, date(2028, 3, 15), 100.0), dirty)
        assert math.isclose(ytc, yield_from_clean(bullet, s, clean), abs_tol=1e-13)


def test_yield_to_worst_picks_call_when_trading_at_premium_and_maturity_at_discount():
    bond = _callable([(date(2027, 3, 15), 102.0), (date(2030, 3, 15), 101.0)])
    s = date(2025, 7, 22)
    prem = analytics(bond, s, clean=112.0)
    assert prem.yield_to_worst < prem.ytm and prem.workout_date == date(2027, 3, 15)
    disc = analytics(bond, s, clean=85.0)
    assert disc.yield_to_worst == disc.ytm and disc.workout_date == date(2035, 3, 15)


def test_past_calls_ignored_and_invalid_calls_rejected():
    bond = _callable([(date(2022, 3, 15), 100.0), (date(2030, 3, 15), 100.0)])
    a = analytics(bond, date(2025, 7, 22), clean=110.0)
    assert a.workout_date == date(2030, 3, 15)
    with pytest.raises(ValueError, match="not an interim coupon date"):
        build_cashflows(_callable([(date(2030, 4, 1), 100.0)]))
    with pytest.raises(ValueError, match="invalid call"):
        _callable([(date(2040, 3, 15), 100.0)])


def test_batch_reports_yield_to_worst():
    bonds, _ = parse_term_sheets([{
        "bond_id": "CALL", "issue_date": "2020-03-15", "maturity_date": "2035-03-15",
        "coupon_rate": 0.08, "frequency": 2, "day_count": "30/360", "calendar": "NULL",
        "call_schedule": [{"date": "2027-03-15", "price": 102.0}]}])
    market = MarketData.model_validate({"valuation_date": "2025-07-21",
                                        "quotes": [{"bond_id": "CALL", "type": "clean", "value": 112}]})
    row = price_batch(bonds, market).rows[0]
    assert row["workout_date"] == "2027-03-15" and row["yield_to_worst"] < row["ytm"]
