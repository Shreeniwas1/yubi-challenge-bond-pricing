"""Day counts against published ISDA reference cases and hand-computed values."""
from __future__ import annotations

from datetime import date

import pytest

from bondengine.calendar import NULL_CALENDAR, WEEKENDS_ONLY, add_months
from bondengine.calendar import BusinessDayConvention as BDC
from bondengine.daycount import DayCount, year_fraction

D = date
ISDA, ICMA = DayCount.ACT_ACT_ISDA, DayCount.ACT_ACT_ICMA

# ISDA "EMU and market conventions" (2003) Act/Act worked examples.
ACT_ACT_CASES = [
    # d1, d2, ref_start, ref_end, isda, icma
    (D(2003, 11, 1), D(2004, 5, 1), D(2003, 11, 1), D(2004, 5, 1), 0.497724380567, 0.5),
    (D(1999, 2, 1), D(1999, 7, 1), D(1998, 7, 1), D(1999, 7, 1), 0.410958904110, 0.410958904110),
    (D(1999, 7, 1), D(2000, 7, 1), D(1999, 7, 1), D(2000, 7, 1), 1.001377348600, 1.0),
    (D(2002, 8, 15), D(2003, 7, 15), D(2003, 1, 15), D(2003, 7, 15), 0.915068493151, 0.915760869565),
    (D(2003, 7, 15), D(2004, 1, 15), D(2003, 7, 15), D(2004, 1, 15), 0.504004790778, 0.5),
    (D(2000, 1, 30), D(2000, 6, 30), D(2000, 1, 30), D(2000, 7, 30), 0.415300546448, 0.417582417582),
]


@pytest.mark.parametrize("d1,d2,rs,re,isda,icma", ACT_ACT_CASES)
def test_act_act_reference_cases(d1, d2, rs, re, isda, icma):
    assert year_fraction(ISDA, d1, d2) == pytest.approx(isda, abs=5e-12)
    assert year_fraction(ICMA, d1, d2, rs, re) == pytest.approx(icma, abs=5e-12)


@pytest.mark.parametrize("d1,d2,bond,us,euro", [
    (D(2024, 1, 31), D(2024, 3, 31), 60, 60, 60),
    (D(2024, 1, 30), D(2024, 3, 31), 60, 60, 60),
    (D(2024, 1, 15), D(2024, 3, 31), 76, 76, 75),
    (D(2024, 2, 29), D(2024, 3, 31), 32, 31, 31),     # US: last-of-Feb treated as 30th
    (D(2023, 2, 28), D(2024, 2, 29), 361, 360, 361),
    (D(2024, 3, 31), D(2024, 4, 30), 30, 30, 30),
])
def test_thirty_360_variants(d1, d2, bond, us, euro):
    assert year_fraction(DayCount.THIRTY_360_BOND, d1, d2) * 360 == pytest.approx(bond)
    assert year_fraction(DayCount.THIRTY_360_US, d1, d2) * 360 == pytest.approx(us)
    assert year_fraction(DayCount.THIRTY_E_360, d1, d2) * 360 == pytest.approx(euro)


def test_actual_fixed():
    assert year_fraction(DayCount.ACT_360, D(2024, 1, 1), D(2025, 1, 1)) == 366 / 360
    assert year_fraction(DayCount.ACT_365F, D(2024, 1, 1), D(2025, 1, 1)) == 366 / 365


@pytest.mark.parametrize("dc", list(DayCount))
def test_antisymmetric_and_zero(dc):
    a, b = D(2021, 5, 17), D(2026, 11, 3)
    assert year_fraction(dc, a, a) == 0.0
    if dc not in (DayCount.ACT_ACT_ICMA,):
        assert year_fraction(dc, b, a) == pytest.approx(-year_fraction(dc, a, b))


@pytest.mark.parametrize("alias,expected", [
    ("act/365", DayCount.ACT_365F), ("ACT/ACT", ICMA), ("isda", ISDA),
    ("30/360 US", DayCount.THIRTY_360_US), ("30E/360", DayCount.THIRTY_E_360)])
def test_aliases(alias, expected):
    assert DayCount.parse(alias) is expected


def test_unknown_day_count():
    with pytest.raises(ValueError, match="unknown day count"):
        DayCount.parse("BUS/252")


def test_business_day_conventions():
    sat = D(2024, 8, 31)                      # Saturday, month end
    assert WEEKENDS_ONLY.adjust(sat, BDC.FOLLOWING) == D(2024, 9, 2)
    assert WEEKENDS_ONLY.adjust(sat, BDC.MODIFIED_FOLLOWING) == D(2024, 8, 30)
    assert WEEKENDS_ONLY.adjust(D(2024, 6, 1), BDC.PRECEDING) == D(2024, 5, 31)
    assert WEEKENDS_ONLY.adjust(D(2024, 6, 1), BDC.MODIFIED_PRECEDING) == D(2024, 6, 3)
    assert NULL_CALENDAR.adjust(sat, BDC.FOLLOWING) == sat
    assert WEEKENDS_ONLY.with_holidays([D(2024, 9, 2)]).adjust(sat, BDC.FOLLOWING) == D(2024, 9, 3)


def test_month_arithmetic_clamps():
    assert add_months(D(2024, 1, 31), 1) == D(2024, 2, 29)
    assert add_months(D(2023, 1, 31), 1) == D(2023, 2, 28)
    assert add_months(D(2024, 3, 31), -6) == D(2023, 9, 30)
    assert add_months(D(2024, 12, 15), 1) == D(2025, 1, 15)
