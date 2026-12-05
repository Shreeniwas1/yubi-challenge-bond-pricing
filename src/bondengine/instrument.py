"""Term sheet model and cash-flow generation.

A :class:`Bond` is an immutable, validated term sheet. :func:`build_cashflows`
turns it into a deterministic list of :class:`CashFlow` objects (coupons and
redemptions). Cash flows are computed once per bond and cached; pricing at any
settlement date / yield reuses them.

Supported term-sheet features
-----------------------------
* fixed coupons with any frequency (annual .. monthly) or zero-coupon
* any registered day count / calendar / business-day convention
* short or long first coupon (``first_coupon_date``), irregular last coupon
* end-of-month roll rule
* step-up / step-down coupon schedules
* amortising (sinking-fund) principal repayment on coupon dates
* redemption premium/discount (``redemption`` as % of outstanding face)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, timedelta
from functools import lru_cache

from .calendar import BusinessDayConvention, Calendar, get_calendar
from .daycount import DayCount, year_fraction
from .schedule import Schedule, generate_schedule

_VALID_FREQ = (0, 1, 2, 4, 12)


@dataclass(frozen=True)
class Bond:
    bond_id: str
    issue_date: date
    maturity_date: date
    coupon_rate: float                     # annual, decimal (0.0725 = 7.25 %)
    frequency: int = 2                     # coupons per year; 0 = zero coupon
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    calendar: str = "WEEKENDS"
    accrual_convention: BusinessDayConvention = BusinessDayConvention.UNADJUSTED
    payment_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    end_of_month: bool = False
    first_coupon_date: date | None = None
    settlement_days: int = 1
    face: float = 100.0
    redemption: float = 100.0              # % of outstanding face repaid at maturity
    yield_frequency: int | None = None  # compounding for YTM; default = coupon freq (1 for zeros)
    # ((effective_from, annual_rate), ...) sorted; overrides coupon_rate from that date on
    step_coupons: tuple[tuple[date, float], ...] = field(default=())
    # ((date, % of original face repaid), ...); dates must be coupon dates
    amortization: tuple[tuple[date, float], ...] = field(default=())
    # Ex-coupon period: a buyer settling on/after (payment date - n days) does not
    # receive that coupon, and accrued interest turns negative.
    ex_coupon_days: int = 0
    ex_coupon_business: bool = False        # count business days (else calendar days)
    # ((call date, call price % of outstanding face), ...); dates must be coupon dates.
    # Drives yield-to-call / yield-to-worst; yield-to-maturity is unaffected.
    call_schedule: tuple[tuple[date, float], ...] = field(default=())

    def __reduce__(self):
        # Rebuild through __init__ so the cached hash is recomputed in the
        # receiving process (str hashing is salted per process).
        return (Bond, tuple(getattr(self, f) for f in _FIELDS))

    def __hash__(self) -> int:
        # Bonds key every cache; hash the 17 fields once instead of on every lookup.
        return self._hash  # type: ignore[attr-defined]

    def __post_init__(self) -> None:
        object.__setattr__(self, "_hash", hash(tuple(getattr(self, f) for f in _FIELDS)))
        if self.frequency not in _VALID_FREQ:
            raise ValueError(f"{self.bond_id}: frequency must be one of {_VALID_FREQ}")
        if self.maturity_date <= self.issue_date:
            raise ValueError(f"{self.bond_id}: maturity must be after issue date")
        if not (-0.5 < self.coupon_rate < 1.0):
            raise ValueError(f"{self.bond_id}: coupon_rate {self.coupon_rate} outside (-50%, 100%)")
        if self.face <= 0 or self.redemption <= 0:
            raise ValueError(f"{self.bond_id}: face and redemption must be positive")
        if not 0 <= self.ex_coupon_days <= 60:
            raise ValueError(f"{self.bond_id}: ex_coupon_days must be in [0, 60]")
        if not 0 <= self.settlement_days <= 30:
            raise ValueError(f"{self.bond_id}: settlement_days must be in [0, 30]")
        if self.frequency == 0 and (self.step_coupons or self.amortization):
            raise ValueError(f"{self.bond_id}: zero-coupon bonds cannot step or amortise")
        for d, px in self.call_schedule:
            if not (self.issue_date < d < self.maturity_date) or not 0 < px < 1000:
                raise ValueError(f"{self.bond_id}: invalid call ({d}, {px})")
        total_amort = sum(p for _, p in self.amortization)
        if total_amort >= 100.0 - 1e-9:
            raise ValueError(f"{self.bond_id}: amortisation must repay < 100% before maturity")
        if self.yield_frequency is not None and self.yield_frequency not in (1, 2, 4, 12):
            raise ValueError(f"{self.bond_id}: yield_frequency must be 1, 2, 4 or 12")

    @property
    def cal(self) -> Calendar:
        return get_calendar(self.calendar)

    @property
    def tenor_months(self) -> int:
        return 12 // self.frequency if self.frequency else 0

    @property
    def compounding(self) -> int:
        if self.yield_frequency:
            return self.yield_frequency
        return self.frequency or 1

    def settlement_date(self, trade_date: date) -> date:
        d = self.cal.advance_business_days(trade_date, self.settlement_days)
        return max(d, self.issue_date)

    def coupon_rate_at(self, d: date) -> float:
        rate = self.coupon_rate
        for start, r in self.step_coupons:
            if d >= start:
                rate = r
        return rate


_FIELDS = tuple(Bond.__dataclass_fields__)


@dataclass(frozen=True, slots=True)
class CashFlow:
    pay_date: date
    amount: float                     # currency amount for the bond's face
    is_coupon: bool
    nominal: float = 0.0              # outstanding face during the accrual period
    rate: float = 0.0
    accrual_start: date | None = None
    accrual_end: date | None = None
    ref_start: date | None = None
    ref_end: date | None = None
    ex_date: date | None = None    # first settlement date that no longer earns this coupon


@dataclass(frozen=True)
class CashFlowSet:
    bond: Bond
    schedule: Schedule | None
    flows: tuple[CashFlow, ...]

    def notional_at(self, d: date) -> float:
        """Outstanding face at settlement ``d`` (after redemptions paid on or before d)."""
        out = self.bond.face
        for cf in self.flows[:-1]:          # last flow is the final redemption
            if not cf.is_coupon and cf.pay_date <= d:
                out -= cf.amount
        return out


def ex_coupon_date(bond: Bond, pay_date: date) -> date | None:
    if bond.ex_coupon_days == 0:
        return None
    if bond.ex_coupon_business:
        return bond.cal.advance_business_days(pay_date, -bond.ex_coupon_days)
    return pay_date - timedelta(days=bond.ex_coupon_days)


@lru_cache(maxsize=65536)
def build_cashflows(bond: Bond) -> CashFlowSet:
    cal = bond.cal
    pay = lambda d: cal.adjust(d, bond.payment_convention)

    if bond.frequency == 0:
        maturity_pay = pay(bond.maturity_date)
        redemption = CashFlow(maturity_pay, bond.face * bond.redemption / 100.0, False)
        return CashFlowSet(bond, None, (redemption,))

    sched = generate_schedule(
        bond.issue_date, bond.maturity_date, bond.tenor_months, cal,
        bond.accrual_convention, bond.accrual_convention, bond.end_of_month,
        bond.first_coupon_date,
    )
    amort = {d: pct for d, pct in bond.amortization}
    valid_dates = set(sched.dates[1:-1])
    for d in amort:
        if d not in valid_dates:
            raise ValueError(f"{bond.bond_id}: amortisation date {d} is not an interim coupon date")
    for d, _ in bond.call_schedule:
        if d not in valid_dates:
            raise ValueError(f"{bond.bond_id}: call date {d} is not an interim coupon date")

    dates = sched.dates
    n = len(dates) - 1
    flows: list[CashFlow] = []
    outstanding = bond.face
    for i in range(n):
        start, end = dates[i], dates[i + 1]
        if i == 0 and not sched.is_regular[0]:
            rs = cal.advance_months(end, -bond.tenor_months, bond.accrual_convention, bond.end_of_month)
            re = end
        elif i == n - 1 and n > 1 and not sched.is_regular[i]:
            rs = start
            re = cal.advance_months(start, bond.tenor_months, bond.accrual_convention,
                                    bond.end_of_month)
        else:
            rs, re = start, end
        rate = bond.coupon_rate_at(start)
        amount = outstanding * rate * year_fraction(bond.day_count, start, end, rs, re)
        pay_date = pay(end)
        flows.append(CashFlow(pay_date, amount, True, outstanding, rate, start, end, rs, re,
                              ex_coupon_date(bond, pay_date)))
        if end in amort:
            principal = bond.face * amort[end] / 100.0
            flows.append(CashFlow(pay(end), principal, False))
            outstanding -= principal

    flows.append(CashFlow(pay(dates[-1]), outstanding * bond.redemption / 100.0, False))
    return CashFlowSet(bond, sched, tuple(flows))
