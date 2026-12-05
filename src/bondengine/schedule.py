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
    last_adj = adj(termination, convention)     # adjusted value of dates[-1], kept in step
    while True:
        temp = _shift(seed, -periods * tenor_months, end_of_month)
        if temp < exit_date:
            if first_date is not None and last_adj != adj(first_date, convention):
                dates.append(first_date)
                regular.append(False)
                last_adj = adj(first_date, convention)
            break
        temp_adj = adj(temp, convention)
        if last_adj != temp_adj:
            dates.append(temp)
            regular.append(True)
            last_adj = temp_adj
        periods += 1
    if last_adj != adj(effective, convention):
        dates.append(effective)
        regular.append(False)
    dates.reverse()
    regular.reverse()

    # Business-day adjustment. The effective date follows the accrual convention,
    # the maturity its own convention; interim roll dates go to month end first
    # when the end-of-month rule applies (maturity on the last business day).
    if convention is not BusinessDayConvention.UNADJUSTED:
        dates[0] = adj(dates[0], convention)
    if termination_convention is not BusinessDayConvention.UNADJUSTED:
        dates[-1] = adj(dates[-1], termination_convention)
    eom_rule = end_of_month and calendar.is_business_end_of_month(seed)
    for i in range(1, len(dates) - 1):
        dates[i] = adj(_eom(dates[i]) if eom_rule else dates[i], convention)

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

