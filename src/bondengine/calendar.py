"""Business calendars, business-day conventions and month arithmetic.

All dates are ``datetime.date``. The adjustment rules follow ISDA definitions
(and are implemented to be bit-for-bit compatible with QuantLib's
``Calendar::adjust`` / ``Calendar::advance`` so parity can be tested).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import Enum

ONE_DAY = timedelta(days=1)


class BusinessDayConvention(str, Enum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


_MONTH_DAYS = (0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def is_leap(year: int) -> bool:
    return year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)


def days_in_month(year: int, month: int) -> int:
    # table lookup: calendar.monthrange also computes a weekday we never need
    if month == 2 and is_leap(year):
        return 29
    return _MONTH_DAYS[month]


def end_of_month(d: date) -> date:
    return date(d.year, d.month, days_in_month(d.year, d.month))


def is_end_of_month(d: date) -> bool:
    return d.day == days_in_month(d.year, d.month)


def add_months(d: date, months: int) -> date:
    """Calendar month shift; the day is clamped to the target month's length."""
    total = d.year * 12 + (d.month - 1) + months
    y, m = divmod(total, 12)
    m += 1
    return date(y, m, min(d.day, days_in_month(y, m)))


@dataclass(frozen=True)
class Calendar:
    """A holiday calendar: weekend days plus an explicit holiday set.

    ``weekend`` uses ``date.weekday()`` numbering (Mon=0 .. Sun=6).
    """

    name: str
    weekend: frozenset[int] = frozenset({5, 6})
    holidays: frozenset[date] = field(default_factory=frozenset)

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def is_holiday(self, d: date) -> bool:
        return not self.is_business_day(d)

    def adjust(self, d: date, bdc: BusinessDayConvention) -> date:
        if bdc is BusinessDayConvention.UNADJUSTED:
            return d
        if bdc in (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING):
            d1 = d
            while self.is_holiday(d1):
                d1 += ONE_DAY
            if bdc is BusinessDayConvention.MODIFIED_FOLLOWING and d1.month != d.month:
                return self.adjust(d, BusinessDayConvention.PRECEDING)
            return d1
        # PRECEDING / MODIFIED_PRECEDING
        d1 = d
        while self.is_holiday(d1):
            d1 -= ONE_DAY
        if bdc is BusinessDayConvention.MODIFIED_PRECEDING and d1.month != d.month:
            return self.adjust(d, BusinessDayConvention.FOLLOWING)
        return d1

    def advance_business_days(self, d: date, n: int) -> date:
        """Move ``n`` business days (QuantLib ``advance(d, n, Days)`` semantics)."""
        if n == 0:
            return self.adjust(d, BusinessDayConvention.FOLLOWING)
        step = ONE_DAY if n > 0 else -ONE_DAY
        remaining = abs(n)
        while remaining > 0:
            d += step
            while self.is_holiday(d):
                d += step
            remaining -= 1
        return d

    def is_business_end_of_month(self, d: date) -> bool:
        """True if no business day follows ``d`` within its month."""
        return self.adjust(d + ONE_DAY, BusinessDayConvention.FOLLOWING).month != d.month

    def advance_months(self, d: date, months: int, bdc: BusinessDayConvention,
                       eom: bool = False) -> date:
        """Shift by whole months, honouring the end-of-month rule, then adjust."""
        shifted = add_months(d, months)
        if eom:
            if bdc is BusinessDayConvention.UNADJUSTED:
                # stay on the calendar month end even if it is a holiday
                if is_end_of_month(d):
                    return end_of_month(shifted)
            elif self.is_business_end_of_month(d):
                return self.business_end_of_month(shifted)
        return self.adjust(shifted, bdc)

    def business_end_of_month(self, d: date) -> date:
        return self.adjust(end_of_month(d), BusinessDayConvention.PRECEDING)

    def with_holidays(self, extra: Iterable[date], name: str | None = None) -> Calendar:
        return Calendar(name or self.name, self.weekend, self.holidays | frozenset(extra))


NULL_CALENDAR = Calendar("NULL", weekend=frozenset())
WEEKENDS_ONLY = Calendar("WEEKENDS")

_REGISTRY: dict[str, Calendar] = {c.name: c for c in (NULL_CALENDAR, WEEKENDS_ONLY)}


_BUILTIN = frozenset(_REGISTRY)


def register_calendar(cal: Calendar) -> None:
    """Register a calendar (e.g. loaded from a market-data holiday file).

    The registry is process-wide, so silently replacing a definition would let
    one batch/request change another's results. Re-registering an identical
    calendar is a no-op; a conflicting definition or a built-in name is an error.
    """
    key = cal.name.upper()
    existing = _REGISTRY.get(key)
    if existing is not None and existing != cal:
        if key in _BUILTIN:
            raise ValueError(f"calendar {key!r} is built in and cannot be redefined")
        raise ValueError(f"calendar {key!r} is already defined with different holidays; "
                         f"use a new name (e.g. {key}_V2)")
    _REGISTRY[key] = cal


def get_calendar(name: str) -> Calendar:
    try:
        return _REGISTRY[name.upper()]
    except KeyError:
        raise ValueError(f"unknown calendar {name!r}; known: {sorted(_REGISTRY)}") from None
