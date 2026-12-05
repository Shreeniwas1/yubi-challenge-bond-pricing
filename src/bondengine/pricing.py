"""Yield-based bond analytics: price <-> yield, accrued interest and risk.

Conventions (identical to QuantLib ``BondFunctions`` / ``CashFlows`` so the
numbers can be audited against an independent reference):

* Prices are quoted per 100 of outstanding face at settlement.
* The yield is compounded ``bond.compounding`` times a year; the time to each
  cash flow is accumulated period by period with the bond's own day count and
  each coupon's reference period (``stepwise discount time``). For ACT/ACT ICMA
  and 30/360 regular coupons this is exactly the street-convention formula
  ``P = sum CF_k / (1 + y/f)^(k + w)``.
* Cash flows paid on the settlement date belong to the seller (excluded).
* Sums use ``math.fsum`` (exactly rounded, order independent), so the result
  is deterministic for a given input on a given platform.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from .calendar import add_months
from .daycount import year_fraction
from .instrument import Bond, CashFlow, build_cashflows

YIELD_TOL = 1e-14
MAX_ITER = 200
MIN_YIELD = -0.5    # yields below -50% are rejected as economically meaningless


class PricingError(ValueError):
    """Raised for inputs that have no economically meaningful answer."""


@dataclass(frozen=True, slots=True)
class LiveFlows:
    """Cash flows still owed to a buyer settling on ``settlement``."""

    settlement: date
    amounts: tuple[float, ...]
    times: tuple[float, ...]       # cumulative year fractions from settlement
    pay_dates: tuple[date, ...]
    notional: float                # outstanding face at settlement
    accrued_amount: float          # currency accrued interest
    frequency: int                 # yield compounding frequency

    @property
    def scale(self) -> float:
        return 100.0 / self.notional


def _stepwise_time(bond: Bond, cf: CashFlow, npv_date: date, last_date: date) -> float:
    dc = bond.day_count
    if cf.is_coupon:
        if last_date != cf.accrual_start:
            full = year_fraction(dc, cf.accrual_start, cf.pay_date, cf.ref_start, cf.ref_end)
            done = year_fraction(dc, cf.accrual_start, last_date, cf.ref_start, cf.ref_end)
            return full - done
        return year_fraction(dc, last_date, cf.pay_date, cf.ref_start, cf.ref_end)
    ref_start = add_months(cf.pay_date, -12) if last_date == npv_date else last_date
    return year_fraction(dc, last_date, cf.pay_date, ref_start, cf.pay_date)


def _accrued(bond: Bond, flows: tuple[CashFlow, ...], settle: date) -> float:
    nxt = next((cf.pay_date for cf in flows if cf.pay_date > settle), None)
    if nxt is None:
        return 0.0
    total = 0.0
    for cf in flows:
        if cf.is_coupon and cf.pay_date == nxt and cf.accrual_start < settle <= cf.pay_date:
            end = min(settle, cf.accrual_end)
            total += cf.nominal * cf.rate * year_fraction(
                bond.day_count, cf.accrual_start, end, cf.ref_start, cf.ref_end)
    return total


@lru_cache(maxsize=262144)
def live_flows(bond: Bond, settlement: date) -> LiveFlows:
    cfs = build_cashflows(bond)
    if settlement < bond.issue_date:
        raise PricingError(f"{bond.bond_id}: settlement {settlement} before issue date {bond.issue_date}")
    if settlement >= cfs.flows[-1].pay_date:
        raise PricingError(f"{bond.bond_id}: bond has matured on or before settlement {settlement}")
    amounts, times, dates = [], [], []
    last = settlement
    t = 0.0
    for cf in cfs.flows:
        if cf.pay_date <= settlement:
            continue
        t += _stepwise_time(bond, cf, settlement, last)
        last = cf.pay_date
        amounts.append(cf.amount)
        times.append(t)
        dates.append(cf.pay_date)
    return LiveFlows(settlement, tuple(amounts), tuple(times), tuple(dates),
                     cfs.notional_at(settlement), _accrued(bond, cfs.flows, settlement),
                     bond.compounding)


def _pv_and_derivs(lf: LiveFlows, y: float) -> tuple[float, float, float]:
    """Dirty price per 100 and its first/second derivative with respect to yield."""
    f = lf.frequency
    base = 1.0 + y / f
    if base <= 0.0:
        raise PricingError(f"yield {y} is below the compounding floor {-f}")
    pv, d1, d2 = [], [], []
    for a, t in zip(lf.amounts, lf.times):
        df = base ** (-f * t)
        pv.append(a * df)
        d1.append(a * df * t)
        d2.append(a * df * t * (f * t + 1.0))
    s = lf.scale
    p = math.fsum(pv) * s
    dp = -math.fsum(d1) * s / base
    d2p = math.fsum(d2) * s / (f * base * base)
    return p, dp, d2p


def dirty_price(bond: Bond, settlement: date, y: float) -> float:
    return _pv_and_derivs(live_flows(bond, settlement), y)[0]


def accrued_interest(bond: Bond, settlement: date) -> float:
    """Accrued interest per 100 of outstanding face."""
    lf = live_flows(bond, settlement)
    return lf.accrued_amount * lf.scale


def clean_price(bond: Bond, settlement: date, y: float) -> float:
    lf = live_flows(bond, settlement)
    return _pv_and_derivs(lf, y)[0] - lf.accrued_amount * lf.scale


def solve_yield(lf: LiveFlows, target_dirty: float, guess: float | None = None) -> float:
    """Yield that reproduces ``target_dirty`` (safeguarded Newton-Raphson).

    Price is strictly decreasing and convex in yield when all live cash flows are
    positive, so the root is unique; Newton is kept inside a shrinking bracket and
    falls back to bisection whenever a step would leave it.
    """
    if not math.isfinite(target_dirty) or target_dirty <= 0.0:
        raise PricingError(f"price must be positive and finite, got {target_dirty}")
    f = lf.frequency
    lo, hi = MIN_YIELD, 1.0
    p_lo = _pv_and_derivs(lf, lo)[0] if len(lf.amounts) else 0.0
    while _pv_and_derivs(lf, hi)[0] > target_dirty:
        hi = hi * 2.0 + 1.0
        if hi > 1e6:
            raise PricingError(f"price {target_dirty} implies a yield above 1e6")
    if p_lo < target_dirty:
        raise PricingError(f"price {target_dirty} exceeds the undiscounted cash flows")

    y = guess if guess is not None and lo < guess < hi else 0.05
    if not lo < y < hi:
        y = 0.5 * (lo + hi)
    for _ in range(MAX_ITER):
        p, dp, _ = _pv_and_derivs(lf, y)
        diff = p - target_dirty
        if diff == 0.0:
            return y
        if diff > 0.0:
            lo = y          # price too high -> yield must rise
        else:
            hi = y
        step = diff / dp if dp != 0.0 else 0.0
        y_new = y - step
        if not (lo < y_new < hi) or dp == 0.0:
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) <= YIELD_TOL * max(1.0, abs(y)):
            return y_new
        y = y_new
    raise PricingError("yield solver did not converge")


def yield_from_clean(bond: Bond, settlement: date, clean: float) -> float:
    lf = live_flows(bond, settlement)
    return solve_yield(lf, clean + lf.accrued_amount * lf.scale)


@dataclass(frozen=True)
class Analytics:
    bond_id: str
    settlement: date
    ytm: float
    clean_price: float
    dirty_price: float
    accrued: float                 # per 100
    accrued_amount: float          # currency, for the outstanding face
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float                    # price change per 100 for a 1bp yield fall
    yield_elasticity: float        # (dP/P) / (dy/y)
    next_coupon_date: date | None
    remaining_cashflows: int

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["settlement"] = self.settlement.isoformat()
        d["next_coupon_date"] = self.next_coupon_date.isoformat() if self.next_coupon_date else None
        return d


def analytics(bond: Bond, settlement: date, *, ytm: float | None = None,
              clean: float | None = None, dirty: float | None = None) -> Analytics:
    """Full analytics from exactly one of ``ytm``, ``clean`` or ``dirty``."""
    if sum(v is not None for v in (ytm, clean, dirty)) != 1:
        raise PricingError("provide exactly one of ytm, clean, dirty")
    lf = live_flows(bond, settlement)
    acc = lf.accrued_amount * lf.scale
    if ytm is None:
        target = dirty if dirty is not None else clean + acc  # type: ignore[operator]
        ytm = solve_yield(lf, target)
    p, dp, d2p = _pv_and_derivs(lf, ytm)
    mod = -dp / p
    f = lf.frequency
    return Analytics(
        bond_id=bond.bond_id,
        settlement=settlement,
        ytm=ytm,
        clean_price=p - acc,
        dirty_price=p,
        accrued=acc,
        accrued_amount=lf.accrued_amount,
        macaulay_duration=mod * (1.0 + ytm / f),
        modified_duration=mod,
        convexity=d2p / p,
        dv01=-dp * 1e-4,
        yield_elasticity=-mod * ytm,
        next_coupon_date=lf.pay_dates[0] if lf.pay_dates else None,
        remaining_cashflows=len(lf.amounts),
    )
