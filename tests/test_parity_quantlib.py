"""Exact numerical parity with QuantLib on randomly generated term sheets.

QuantLib is used only as an independent test oracle (dev dependency); the
engine shares no code with it. Thousands of random bonds across every day
count, frequency, calendar, business-day convention, end-of-month rule and
short/long first coupons must agree to ~1e-10 relative.
"""
from __future__ import annotations

import math

import pytest
from hypothesis import HealthCheck, given, settings

from bondengine.instrument import build_cashflows
from bondengine.pricing import analytics, yield_from_clean
from ql_ref import ql_analytics, ql_schedule_dates, ql_yield
from strategies import bond_and_settlement, bullet_bonds, yields

REL = 1e-10
SETTINGS = settings(max_examples=1500, deadline=None,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much])


def close(a: float, b: float, rel: float = REL) -> bool:
    return math.isclose(a, b, rel_tol=rel, abs_tol=rel)


@SETTINGS
@given(bullet_bonds())
def test_schedule_matches_quantlib(bond):
    assert list(build_cashflows(bond).schedule.dates) == ql_schedule_dates(bond)


@SETTINGS
@given(bond_and_settlement(), yields)
def test_prices_and_risk_match_quantlib(bs, y):
    bond, settle = bs
    ours = analytics(bond, settle, ytm=y)
    ref = ql_analytics(bond, settle, y)
    assert close(ours.accrued, ref["accrued"]), (ours.accrued, ref["accrued"])
    assert close(ours.clean_price, ref["clean"]), (ours.clean_price, ref["clean"])
    assert close(ours.dirty_price, ref["dirty"])
    assert close(ours.modified_duration, ref["mod"], 1e-9)
    assert close(ours.macaulay_duration, ref["mac"], 1e-9)
    assert close(ours.convexity, ref["convexity"], 1e-8)


@settings(max_examples=500, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(bond_and_settlement(), yields)
def test_yield_solver_matches_quantlib(bs, y):
    bond, settle = bs
    a = analytics(bond, settle, ytm=y)
    ours = yield_from_clean(bond, settle, a.clean_price)
    # The solved yield must always reproduce the price ...
    assert close(analytics(bond, settle, ytm=ours).clean_price, a.clean_price, 1e-12)
    # ... and is unique (so comparable) only when price actually depends on yield;
    # e.g. 30/360 counts 30-Jul -> 31-Jul as zero days, making any yield valid.
    if a.dv01 > 1e-5:
        ref = ql_yield(bond, settle, a.clean_price)
        assert abs(ours - ref) < 1e-9
        assert abs(ours - y) < 1e-9


@pytest.mark.parametrize("dc", ["ACT/ACT-ICMA", "30/360", "ACT/365F"])
def test_known_long_first_coupon_eom(dc):
    from datetime import date

    from bondengine.daycount import DayCount
    from bondengine.instrument import Bond

    bond = Bond("L", date(2024, 1, 10), date(2034, 3, 31), 0.07, 2, DayCount.parse(dc),
                end_of_month=True, first_coupon_date=date(2024, 9, 30))
    settle = date(2024, 5, 2)
    ours = analytics(bond, settle, ytm=0.0712)
    ref = ql_analytics(bond, settle, 0.0712)
    assert close(ours.accrued, ref["accrued"], 1e-12)
    assert close(ours.clean_price, ref["clean"], 1e-12)
