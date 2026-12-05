"""Day-count conventions.

Every convention is a pure function ``(d1, d2, ref_start, ref_end) -> year fraction``.
The reference period is only used by ACT/ACT ICMA (it is the coupon period the
accrual belongs to, possibly notional for stub coupons).

Implementations mirror the ISDA 2006 definitions and QuantLib's day counters so
results can be verified to machine precision against an independent library.
"""

from __future__ import annotations

from datetime import date
from enum import Enum
from typing import Callable, Optional

from .calendar import add_months, days_in_month, is_leap

YearFraction = Callable[[date, date, Optional[date], Optional[date]], float]


class DayCount(str, Enum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    ACT_ACT_ISDA = "ACT/ACT-ISDA"
    ACT_ACT_ICMA = "ACT/ACT-ICMA"
    THIRTY_360_BOND = "30/360"          # 30/360 Bond Basis (ISDA 4.16(f))
    THIRTY_360_US = "30/360-US"         # 30/360 US with end-of-February rules
    THIRTY_E_360 = "30E/360"            # Eurobond basis (ISDA 4.16(g))

    @classmethod
    def parse(cls, value: "str | DayCount") -> "DayCount":
        if isinstance(value, DayCount):
            return value
        key = value.strip().upper().replace(" ", "")
        alias = _ALIASES.get(key, key)
        for member in cls:
            if member.value == alias:
                return member
        raise ValueError(f"unknown day count {value!r}; known: {[m.value for m in cls]}")


_ALIASES = {
    "ACT/365": "ACT/365F",
    "ACT/365FIXED": "ACT/365F",
    "A/365F": "ACT/365F",
    "A/360": "ACT/360",
    "ACT/ACT": "ACT/ACT-ICMA",
    "ACT/ACTICMA": "ACT/ACT-ICMA",
    "ACT/ACT-ISMA": "ACT/ACT-ICMA",
    "ISMA": "ACT/ACT-ICMA",
    "ICMA": "ACT/ACT-ICMA",
    "ACT/ACTISDA": "ACT/ACT-ISDA",
    "ISDA": "ACT/ACT-ISDA",
    "30/360BOND": "30/360",
    "30/360BONDBASIS": "30/360",
    "30U/360": "30/360-US",
    "30/360US": "30/360-US",
    "30E/360EUROBOND": "30E/360",
    "30/360E": "30E/360",
}


def _days(d1: date, d2: date) -> int:
    return d2.toordinal() - d1.toordinal()


def act_360(d1: date, d2: date, _rs=None, _re=None) -> float:
    return _days(d1, d2) / 360.0


def act_365f(d1: date, d2: date, _rs=None, _re=None) -> float:
    return _days(d1, d2) / 365.0


def act_act_isda(d1: date, d2: date, _rs=None, _re=None) -> float:
    if d1 == d2:
        return 0.0
    if d1 > d2:
        return -act_act_isda(d2, d1)
    y1, y2 = d1.year, d2.year
    dib1 = 366.0 if is_leap(y1) else 365.0
    dib2 = 366.0 if is_leap(y2) else 365.0
    s = float(y2 - y1 - 1)
    s += _days(d1, date(y1 + 1, 1, 1)) / dib1
    s += _days(date(y2, 1, 1), d2) / dib2
    return s


def act_act_icma(d1: date, d2: date, ref_start: Optional[date] = None,
                 ref_end: Optional[date] = None) -> float:
    """ACT/ACT ICMA (ISMA-251) with notional reference periods for stubs."""
    if d1 == d2:
        return 0.0
    if d1 > d2:
        return -act_act_icma(d2, d1, ref_start, ref_end)
    rs = ref_start if ref_start is not None else d1
    re = ref_end if ref_end is not None else d2
    if not (re > rs and re > d1):
        raise ValueError(f"invalid ICMA reference period [{rs}, {re}] for accrual from {d1}")

    # Length of the coupon period in whole months (3, 6, 12, ...).
    months = int(_round_half_away(12.0 * _days(rs, re) / 365.0))
    if months == 0:
        rs, re, months = d1, add_months(d1, 12), 12
    period = months / 12.0

    if d2 <= re:
        if d1 >= rs:
            # Regular case: the accrual lies within one reference period.
            return period * _days(d1, d2) / _days(rs, re)
        # Long first coupon: walk back through notional periods.
        prev_ref = add_months(rs, -months)
        if d2 > rs:
            return (act_act_icma(d1, rs, prev_ref, rs)
                    + act_act_icma(rs, d2, rs, re))
        return act_act_icma(d1, d2, prev_ref, rs)

    # Accrual starts before the reference period AND ends after it (a stub whose
    # payment is rolled past its reference end, e.g. onto the next business
    # day). QuantLib rejects this; we split at the reference start: the part
    # before it is measured on the preceding notional period, the rest as a
    # long last period.
    if rs > d1:
        prev_ref = add_months(rs, -months)
        return act_act_icma(d1, rs, prev_ref, rs) + act_act_icma(rs, d2, rs, re)
    # Long last coupon: d1 in the reference period, d2 beyond its end.
    total = act_act_icma(d1, re, rs, re)
    i = 0
    while True:
        new_rs = add_months(re, months * i)
        new_re = add_months(re, months * (i + 1))
        if d2 < new_re:
            break
        total += period
        i += 1
    return total + act_act_icma(new_rs, d2, new_rs, new_re)


def _round_half_away(x: float) -> float:
    return float(int(x + 0.5)) if x >= 0 else -float(int(-x + 0.5))


def _thirty(d1: date, d2: date, dd1: int, dd2: int) -> float:
    return (360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (dd2 - dd1)) / 360.0


def thirty_360_bond(d1: date, d2: date, _rs=None, _re=None) -> float:
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    return _thirty(d1, d2, dd1, dd2)


def _last_of_feb(d: date) -> bool:
    return d.month == 2 and d.day == days_in_month(d.year, 2)


def thirty_360_us(d1: date, d2: date, _rs=None, _re=None) -> float:
    dd1, dd2 = d1.day, d2.day
    if dd1 == 31:
        dd1 = 30
    if dd2 == 31 and dd1 >= 30:
        dd2 = 30
    if _last_of_feb(d2) and _last_of_feb(d1):
        dd2 = 30
    if _last_of_feb(d1):
        dd1 = 30
    return _thirty(d1, d2, dd1, dd2)


def thirty_e_360(d1: date, d2: date, _rs=None, _re=None) -> float:
    dd1, dd2 = min(d1.day, 30), min(d2.day, 30)
    return _thirty(d1, d2, dd1, dd2)


_IMPL: dict[DayCount, YearFraction] = {
    DayCount.ACT_360: act_360,
    DayCount.ACT_365F: act_365f,
    DayCount.ACT_ACT_ISDA: act_act_isda,
    DayCount.ACT_ACT_ICMA: act_act_icma,
    DayCount.THIRTY_360_BOND: thirty_360_bond,
    DayCount.THIRTY_360_US: thirty_360_us,
    DayCount.THIRTY_E_360: thirty_e_360,
}


def year_fraction(dc: DayCount, d1: date, d2: date,
                  ref_start: Optional[date] = None, ref_end: Optional[date] = None) -> float:
    return _IMPL[dc](d1, d2, ref_start, ref_end)


def register_day_count(dc: DayCount, fn: YearFraction) -> None:
    """Extension point: plug in a new convention without touching the pricer."""
    _IMPL[dc] = fn
