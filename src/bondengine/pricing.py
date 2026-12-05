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

import bisect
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
            if cf.ex_date is not None and cf.ex_date <= settle:
                # ex-coupon: the seller keeps the whole coupon, so the buyer is
                # compensated for the days from settlement to the period end
                total -= cf.nominal * cf.rate * year_fraction(
                    bond.day_count, settle, max(settle, cf.accrual_end), cf.ref_start, cf.ref_end)
            else:
                end = min(settle, cf.accrual_end)
                total += cf.nominal * cf.rate * year_fraction(
                    bond.day_count, cf.accrual_start, end, cf.ref_start, cf.ref_end)
    return total


@lru_cache(maxsize=65536)
def _bond_tables(bond: Bond) -> tuple[tuple[date, ...], tuple[float, ...]]:
    """Settlement-independent part of discounting, computed once per bond.

    ``steps[k]`` is the stepwise discount time from flow ``k-1`` to flow ``k``.
    Only the first live flow's step depends on the settlement date, so pricing
    the same bond at a new settlement costs one day-count evaluation plus
    O(n) additions instead of O(n) day-count evaluations.
    """
    flows = build_cashflows(bond).flows
    pays = tuple(cf.pay_date for cf in flows)
    steps = (0.0, *(_stepwise_time(bond, flows[k], None, pays[k - 1])
                    for k in range(1, len(flows))))
    return pays, steps


@lru_cache(maxsize=262144)
def live_flows(bond: Bond, settlement: date) -> LiveFlows:
    cfs = build_cashflows(bond)
    if settlement < bond.issue_date:
        raise PricingError(f"{bond.bond_id}: settlement {settlement} before issue date {bond.issue_date}")
    pays, steps = _bond_tables(bond)
    if settlement >= pays[-1]:
        raise PricingError(f"{bond.bond_id}: bond has matured on or before settlement {settlement}")
    j = bisect.bisect_right(pays, settlement)          # first flow paid after settlement
    flows = cfs.flows
    t = _stepwise_time(bond, flows[j], settlement, settlement)
    times = [t]
    for k in range(j + 1, len(flows)):
        t += steps[k]                                   # same summation order as a direct loop
        times.append(t)
    amounts = tuple(0.0 if cf.ex_date is not None and cf.ex_date <= settlement else cf.amount
                    for cf in flows[j:])
    return LiveFlows(settlement, amounts, tuple(times), pays[j:],
                     cfs.notional_at(settlement), _accrued(bond, flows, settlement),
                     bond.compounding)


def _pv_and_derivs(lf: LiveFlows, y: float) -> tuple[float, float, float]:
    """Dirty price per 100 and its first/second derivative with respect to yield."""
    f = lf.frequency
    base = 1.0 + y / f
    if base <= 0.0:
        raise PricingError(f"yield {y} is below the compounding floor {-f}")
    lb = math.log1p(y / f)
    pv, d1, d2 = [], [], []
    for a, t in zip(lf.amounts, lf.times):
        df = math.exp(-f * t * lb)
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


def _pv_d1(lf: LiveFlows, y: float) -> tuple[float, float]:
    """Dirty price and dP/dy only (the Newton inner loop needs nothing else)."""
    f = lf.frequency
    base = 1.0 + y / f
    lb = math.log1p(y / f)
    pv, d1 = [], []
    for a, t in zip(lf.amounts, lf.times):
        x = a * math.exp(-f * t * lb)
        pv.append(x)
        d1.append(x * t)
    s = lf.scale
    return math.fsum(pv) * s, -math.fsum(d1) * s / base


def _guess(lf: LiveFlows, target: float) -> float:
    """Single-flow approximation at the cash-weighted mean time (exact for zeros)."""
    total = math.fsum(lf.amounts) * lf.scale
    if total <= 0.0:
        return 0.05
    tbar = math.fsum(a * t for a, t in zip(lf.amounts, lf.times)) * lf.scale / total
    if tbar <= 1e-9:
        return 0.05
    f = lf.frequency
    try:
        y = f * ((total / target) ** (1.0 / (f * tbar)) - 1.0)
    except (OverflowError, ZeroDivisionError):
        return 0.05
    return min(max(y, MIN_YIELD + 1e-6), 2.0)


def solve_yield(lf: LiveFlows, target_dirty: float, guess: float | None = None) -> float:
    """Yield that reproduces ``target_dirty``.

    Fast path: unbracketed Newton from a closed-form guess. Price is strictly
    decreasing and convex in yield when live cash flows are positive, so a step
    from the right of the root lands on its left and from the left Newton rises
    monotonically to the root: it cannot diverge. The result is accepted only
    if it actually reproduces the price; otherwise (degenerate or adversarial
    cash flows) a bracketed Newton/bisection solve decides, and raises if no
    yield exists.
    """
    if not math.isfinite(target_dirty) or target_dirty <= 0.0:
        raise PricingError(f"price must be positive and finite, got {target_dirty}")
    y = guess if guess is not None else _guess(lf, target_dirty)
    for _ in range(50):
        p, dp = _pv_d1(lf, y)
        if dp == 0.0:
            break
        y_new = max(y - (p - target_dirty) / dp, MIN_YIELD + 1e-6)
        if abs(y_new - y) <= YIELD_TOL * max(1.0, abs(y)):
            if abs(_pv_d1(lf, y_new)[0] - target_dirty) <= 1e-10 * max(1.0, target_dirty):
                return y_new
            break
        y = y_new
    return _solve_yield_bracketed(lf, target_dirty)


def _solve_yield_bracketed(lf: LiveFlows, target_dirty: float) -> float:
    lo, hi = MIN_YIELD, 1.0
    p_lo = _pv_d1(lf, lo)[0]
    while _pv_d1(lf, hi)[0] > target_dirty:
        hi = hi * 2.0 + 1.0
        if hi > 1e6:
            raise PricingError(f"price {target_dirty} implies a yield above 1e6")
    if p_lo < target_dirty:
        raise PricingError(f"price {target_dirty} exceeds the cash flows discounted at {MIN_YIELD:.0%}")
    y = 0.5 * (lo + hi)
    for _ in range(MAX_ITER):
        p, dp = _pv_d1(lf, y)
        diff = p - target_dirty
        if diff == 0.0:
            return y
        if diff > 0.0:
            lo = y          # price too high -> yield must rise
        else:
            hi = y
        y_new = y - diff / dp if dp != 0.0 else 0.5 * (lo + hi)
        if not (lo < y_new < hi):
            y_new = 0.5 * (lo + hi)
        if abs(y_new - y) <= YIELD_TOL * max(1.0, abs(y)) or hi - lo <= YIELD_TOL:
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
    yield_to_worst: float | None = None    # callable bonds only
    workout_date: date | None = None       # redemption date that produces the worst yield

    def as_dict(self) -> dict:
        d = self.__dict__.copy()
        d["settlement"] = self.settlement.isoformat()
        d["next_coupon_date"] = self.next_coupon_date.isoformat() if self.next_coupon_date else None
        d["workout_date"] = self.workout_date.isoformat() if self.workout_date else None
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
    ytw, workout = (yield_to_worst(bond, settlement, p, ytm) if bond.call_schedule
                    else (None, None))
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
        yield_to_worst=ytw,
        workout_date=workout,
    )


def to_call_flows(bond: Bond, settlement: date, call_date: date, call_price: float) -> LiveFlows:
    """Live flows if the issuer redeems on ``call_date`` at ``call_price`` (% of outstanding).

    Flows up to and including the call date's payments are kept unchanged (same
    stepwise times, so the call scenario is priced on exactly the same basis as
    maturity); the bond then repays its outstanding face at the call price.
    """
    lf = live_flows(bond, settlement)
    cfs = build_cashflows(bond)
    call_pay = bond.cal.adjust(call_date, bond.payment_convention)
    k = bisect.bisect_right(lf.pay_dates, call_pay)
    outstanding = cfs.notional_at(call_pay)
    amounts = (*lf.amounts[:k], outstanding * call_price / 100.0)
    times = (*lf.times[:k], lf.times[k - 1])
    return LiveFlows(settlement, amounts, times, (*lf.pay_dates[:k], call_pay), lf.notional,
                     lf.accrued_amount, lf.frequency)


def yield_to_worst(bond: Bond, settlement: date, dirty: float,
                   ytm: float | None = None) -> tuple[float, date]:
    """Lowest yield over maturity and every call date after settlement."""
    lf = live_flows(bond, settlement)
    worst_y = ytm if ytm is not None else solve_yield(lf, dirty)
    worst_d = lf.pay_dates[-1]
    for d, px in bond.call_schedule:
        if bond.cal.adjust(d, bond.payment_convention) <= settlement:
            continue
        y = solve_yield(to_call_flows(bond, settlement, d, px), dirty)
        if y < worst_y:
            worst_y, worst_d = y, d
    return worst_y, worst_d
