"""Independent oracle: build the same bond in QuantLib and price it.

QuantLib is a dev-only dependency used for verification (tests, accuracy
report); the engine itself never imports this module.
"""
from __future__ import annotations

from datetime import date

import QuantLib as ql

from bondengine.calendar import BusinessDayConvention as B
from bondengine.daycount import DayCount as D
from bondengine.instrument import Bond

_BDC = {
    B.UNADJUSTED: ql.Unadjusted, B.FOLLOWING: ql.Following,
    B.MODIFIED_FOLLOWING: ql.ModifiedFollowing, B.PRECEDING: ql.Preceding,
    B.MODIFIED_PRECEDING: ql.ModifiedPreceding,
}
_FREQ = {1: ql.Annual, 2: ql.Semiannual, 4: ql.Quarterly, 12: ql.Monthly}


def qd(d: date) -> ql.Date:
    return ql.Date(d.day, d.month, d.year)


def day_counter(dc: D) -> ql.DayCounter:
    return {
        D.ACT_360: ql.Actual360(),
        D.ACT_365F: ql.Actual365Fixed(),
        D.ACT_ACT_ISDA: ql.ActualActual(ql.ActualActual.ISDA),
        D.ACT_ACT_ICMA: ql.ActualActual(ql.ActualActual.ISMA),
        D.THIRTY_360_BOND: ql.Thirty360(ql.Thirty360.BondBasis),
        D.THIRTY_360_US: ql.Thirty360(ql.Thirty360.USA),
        D.THIRTY_E_360: ql.Thirty360(ql.Thirty360.European),
    }[dc]


def calendar(name: str) -> ql.Calendar:
    return {"NULL": ql.NullCalendar(), "WEEKENDS": ql.WeekendsOnly()}[name]


def schedule(b: Bond) -> ql.Schedule:
    first = qd(b.first_coupon_date) if b.first_coupon_date else ql.Date()
    return ql.Schedule(qd(b.issue_date), qd(b.maturity_date), ql.Period(_FREQ[b.frequency]),
                       calendar(b.calendar), _BDC[b.accrual_convention], _BDC[b.accrual_convention],
                       ql.DateGeneration.Backward, b.end_of_month, first)


def ql_bond(b: Bond) -> ql.FixedRateBond:
    ex_cal = calendar(b.calendar) if b.ex_coupon_business else ql.NullCalendar()
    ex_period = ql.Period(b.ex_coupon_days, ql.Days) if b.ex_coupon_days else ql.Period()
    return ql.FixedRateBond(b.settlement_days, b.face, schedule(b), [b.coupon_rate],
                            day_counter(b.day_count), _BDC[b.payment_convention], b.redemption,
                            qd(b.issue_date), calendar(b.calendar), ex_period, ex_cal,
                            ql.Unadjusted, False)


def ql_analytics(b: Bond, settle: date, ytm: float) -> dict:
    qb = ql_bond(b)
    s = qd(settle)
    dc = day_counter(b.day_count)
    freq = _FREQ[b.compounding]
    rate = ql.InterestRate(ytm, dc, ql.Compounded, freq)
    clean = ql.BondFunctions.cleanPrice(qb, rate, s)
    acc = ql.BondFunctions.accruedAmount(qb, s)
    return {
        "dirty": clean + acc,
        "clean": ql.BondFunctions.cleanPrice(qb, rate, s),
        "accrued": ql.BondFunctions.accruedAmount(qb, s),
        "mod": ql.BondFunctions.duration(qb, rate, ql.Duration.Modified, s),
        "mac": ql.BondFunctions.duration(qb, rate, ql.Duration.Macaulay, s),
        "convexity": ql.BondFunctions.convexity(qb, rate, s),
    }


def ql_yield(b: Bond, settle: date, clean: float) -> float:
    qb = ql_bond(b)
    price = ql.BondPrice(clean, ql.BondPrice.Clean)
    return ql.BondFunctions.bondYield(qb, price, day_counter(b.day_count), ql.Compounded,
                                      _FREQ[b.compounding], qd(settle), 1e-14, 1000)


def ql_schedule_dates(b: Bond) -> list[date]:
    return [date(d.year(), d.month(), d.dayOfMonth()) for d in schedule(b)]
