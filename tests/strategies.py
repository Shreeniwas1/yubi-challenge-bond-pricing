"""Hypothesis strategies generating random but valid term sheets."""
from __future__ import annotations

from datetime import date, timedelta

from hypothesis import strategies as st

from bondengine.calendar import BusinessDayConvention as BDC
from bondengine.calendar import add_months
from bondengine.daycount import DayCount
from bondengine.instrument import Bond

FREQS = [1, 2, 4, 12]


@st.composite
def bullet_bonds(draw, with_stubs: bool = True, calendars=("NULL", "WEEKENDS")) -> Bond:
    issue = draw(st.dates(date(1995, 1, 1), date(2035, 12, 31)))
    freq = draw(st.sampled_from(FREQS))
    tenor = 12 // freq
    years = draw(st.integers(1, 40))
    extra = draw(st.integers(0, 360))
    maturity = issue + timedelta(days=365 * years + extra)
    eom = draw(st.booleans())
    if eom and draw(st.booleans()):
        # month-end maturity so the end-of-month rule actually bites
        maturity = date(maturity.year, maturity.month, 1) + timedelta(days=40)
        maturity = date(maturity.year, maturity.month, 1) - timedelta(days=1)
    first = None
    if with_stubs and draw(st.integers(0, 4)) == 0:
        # a roll date k tenors before maturity, then the issue date pulled
        # inside (short stub) or beyond one extra tenor (long stub)
        k = draw(st.integers(1, max(1, years * freq - 2)))
        first = add_months(maturity, -k * tenor)
        back = draw(st.integers(1, 2 * tenor * 30 - 1))
        issue = first - timedelta(days=back)
        if first >= maturity or issue >= first:
            first = None
    return Bond(
        bond_id="H",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=draw(st.floats(0.0, 0.15, allow_nan=False).map(lambda x: round(x, 5))),
        frequency=freq,
        day_count=draw(st.sampled_from(list(DayCount))),
        calendar=draw(st.sampled_from(calendars)),
        accrual_convention=draw(st.sampled_from(list(BDC))),
        payment_convention=draw(st.sampled_from(list(BDC))),
        end_of_month=eom,
        first_coupon_date=first,
        redemption=draw(st.sampled_from([100.0, 100.0, 101.5])),
        ex_coupon_days=draw(st.sampled_from([0, 0, 0, 3, 7, 10])),
        ex_coupon_business=draw(st.booleans()),
    )


@st.composite
def bond_and_settlement(draw, **kw) -> tuple[Bond, date]:
    from bondengine.instrument import build_cashflows

    bond = draw(bullet_bonds(**kw))
    last_pay = build_cashflows(bond).flows[-1].pay_date
    span = (last_pay - bond.issue_date).days
    settle = bond.issue_date + timedelta(days=draw(st.integers(0, max(0, span - 1))))
    return bond, settle


yields = st.floats(-0.02, 0.30, allow_nan=False).map(lambda x: round(x, 6))
