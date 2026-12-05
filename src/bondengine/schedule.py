"""Coupon schedule generation (backward from maturity, ISDA/ICMA market standard).

The algorithm is a faithful port of QuantLib's ``Schedule`` with
``DateGeneration::Backward``: dates are rolled back from the *unadjusted*
maturity by whole tenors (never cumulatively, so month-end drift cannot occur),
an initial stub is created when the issue date does not fall on a roll date,
and an explicit ``first_coupon_date`` produces a long or short first coupon.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Optional

from .calendar import (BusinessDayConvention, Calendar, add_months,
                       end_of_month, is_end_of_month)


@dataclass(frozen=True)
class Schedule:
    dates: tuple[date, ...]
    is_regular: tuple[bool, ...]   # is_regular[i] describes period (dates[i], dates[i+1])
    tenor_months: int
    calendar: Calendar
    convention: BusinessDayConvention

    def __len__(self) -> int:
        return len(self.dates)


def _shift(d: date, months: int, eom: bool) -> date:
    shifted = add_months(d, months)
    if eom and is_end_of_month(d):
        return end_of_month(shifted)
    return shifted


def generate_schedule(
    effective: date,
    termination: date,
    tenor_months: int,
    calendar: Calendar,
    convention: BusinessDayConvention,
    termination_convention: BusinessDayConvention,
    end_of_month: bool = False,
    first_date: Optional[date] = None,
) -> Schedule:
    if termination <= effective:
        raise ValueError(f"maturity {termination} must be after issue date {effective}")
    if tenor_months <= 0:
        raise ValueError("tenor must be positive")
    if first_date is not None and not (effective < first_date <= termination):
        raise ValueError(f"first coupon date {first_date} must lie in ({effective}, {termination}]")

    adj = calendar.adjust
    dates: list[date] = [termination]
    regular: list[bool] = []
    seed = termination
    exit_date = first_date if first_date is not None else effective
    periods = 1
    while True:
        temp = _shift(seed, -periods * tenor_months, end_of_month)
        if temp < exit_date:
            if first_date is not None and adj(dates[-1], convention) != adj(first_date, convention):
                dates.append(first_date)
                regular.append(False)
            break
        if adj(dates[-1], convention) != adj(temp, convention):
            dates.append(temp)
            regular.append(True)
        periods += 1
    if adj(dates[-1], convention) != adj(effective, convention):
        dates.append(effective)
        regular.append(False)
    dates.reverse()
    regular.reverse()

    # Business-day adjustment.
    if end_of_month and _is_business_eom(calendar, seed):
        if convention is BusinessDayConvention.UNADJUSTED:
            for i in range(1, len(dates) - 1):
                dates[i] = _eom(dates[i])
        else:
            for i in range(1, len(dates) - 1):
                dates[i] = calendar.business_end_of_month(dates[i])
        d1, d2 = dates[0], dates[-1]
        if termination_convention is not BusinessDayConvention.UNADJUSTED:
            d1 = calendar.business_end_of_month(dates[0])
            d2 = calendar.business_end_of_month(dates[-1])
        else:
            d2 = _eom(dates[-1])
        if d1 != d2:
            dates[0], dates[-1] = d1, d2
    else:
        dates[0] = adj(dates[0], convention)
        for i in range(1, len(dates) - 1):
            dates[i] = adj(dates[i], convention)
        if termination_convention is not BusinessDayConvention.UNADJUSTED:
            dates[-1] = adj(dates[-1], termination_convention)

    # Remove duplicates introduced by adjustment at either end.
    if len(dates) >= 2 and dates[-2] >= dates[-1]:
        if len(regular) >= 2:
            regular[-2] = dates[-2] == dates[-1]
        dates[-2] = dates[-1]
        dates.pop()
        regular.pop()
    if len(dates) >= 2 and dates[1] <= dates[0]:
        regular[1 if len(regular) > 1 else 0] = dates[1] == dates[0]
        dates[1] = dates[0]
        dates.pop(0)
        regular.pop(0)

    return Schedule(tuple(dates), tuple(regular), tenor_months, calendar, convention)


def _eom(d: date) -> date:
    return end_of_month(d)


def _is_business_eom(calendar: Calendar, d: date) -> bool:
    return calendar.is_business_end_of_month(d)
