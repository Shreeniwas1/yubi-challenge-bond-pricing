"""Batch pricing engine.

Pipeline for a batch of quotes:

1. validate term sheets and market data (per-row error capture),
2. resolve each quote's settlement date and its live cash flows (cached per
   ``(bond, settlement)`` - schedules are built once per bond),
3. pack live flows into dense ``(n_quotes, max_flows)`` NumPy matrices,
4. solve all yields simultaneously with a vectorised Newton iteration,
5. compute all analytics in one vectorised pass.

Why vectorised Newton converges for every row: for bonds whose remaining cash
flows are all positive, price is strictly decreasing and convex in yield. A
Newton step from the right of the root lands on the left (tangent lies below a
convex curve), and from the left Newton increases monotonically to the root
without overshooting. So after at most one step every row converges
monotonically; rows that do not meet the tolerance (pathological input) are
re-solved by the scalar safeguarded solver.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .calendar import Calendar, WEEKENDS_ONLY, register_calendar
from .curve import ZeroCurve, dirty_from_spread, z_spread
from .instrument import Bond
from .models import MarketData, QuoteType, TermSheet
from .pricing import MIN_YIELD, LiveFlows, PricingError, live_flows, solve_yield

NEWTON_ITERS = 60
TOL = 1e-13


@dataclass
class PackedFlows:
    amounts: np.ndarray     # (n, m), zero-padded
    times: np.ndarray       # (n, m)
    freq: np.ndarray        # (n,)
    scale: np.ndarray       # (n,) = 100 / notional
    accrued: np.ndarray     # (n,) per 100

    @classmethod
    def pack(cls, flows: list[LiveFlows]) -> "PackedFlows":
        n = len(flows)
        m = max((len(lf.amounts) for lf in flows), default=1)
        A = np.zeros((n, m))
        T = np.zeros((n, m))
        for i, lf in enumerate(flows):
            k = len(lf.amounts)
            A[i, :k] = lf.amounts
            T[i, :k] = lf.times
        freq = np.array([lf.frequency for lf in flows], dtype=float)
        scale = np.array([lf.scale for lf in flows])
        acc = np.array([lf.accrued_amount * lf.scale for lf in flows])
        return cls(A, T, freq, scale, acc)

    def price_and_derivs(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        f = self.freq[:, None]
        base = 1.0 + y[:, None] / f
        df = base ** (-f * self.times)
        w = self.amounts * df
        p = w.sum(axis=1) * self.scale
        wt = w * self.times
        dp = -wt.sum(axis=1) * self.scale / base[:, 0]
        d2p = (wt * (f * self.times + 1.0)).sum(axis=1) * self.scale / (
            self.freq * base[:, 0] ** 2)
        return p, dp, d2p


def solve_yields(packed: PackedFlows, target_dirty: np.ndarray,
                 flows: list[LiveFlows] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Newton; returns (yields, converged_mask)."""
    n = target_dirty.shape[0]
    y = np.full(n, 0.05)
    done = np.zeros(n, dtype=bool)
    for _ in range(NEWTON_ITERS):
        p, dp, _ = packed.price_and_derivs(y)
        step = np.where(dp != 0.0, (p - target_dirty) / np.where(dp != 0.0, dp, 1.0), 0.0)
        y_new = np.maximum(y - step, MIN_YIELD + 1e-6)
        conv = np.abs(y_new - y) <= TOL * np.maximum(1.0, np.abs(y))
        y = np.where(done, y, y_new)
        done |= conv
        if done.all():
            break
    # A stalled iterate (e.g. clamped at the yield floor) is not a solution:
    # verify the residual before trusting any row.
    p, _, _ = packed.price_and_derivs(y)
    done &= np.abs(p - target_dirty) <= 1e-9 * np.maximum(1.0, target_dirty)
    if flows is not None and not done.all():
        for i in np.flatnonzero(~done):
            try:
                y[i] = solve_yield(flows[i], float(target_dirty[i]))
                done[i] = True
            except PricingError:
                y[i] = np.nan
    return y, done


@dataclass
class BatchResult:
    rows: list[dict]
    errors: list[dict]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> int:
        return len(self.rows)


def load_calendars(market: MarketData) -> None:
    for name, days in market.holidays.items():
        register_calendar(Calendar(name.upper(), WEEKENDS_ONLY.weekend, frozenset(days)))


def parse_term_sheets(raw: Iterable[dict]) -> tuple[dict[str, Bond], list[dict]]:
    bonds: dict[str, Bond] = {}
    errors: list[dict] = []
    for i, rec in enumerate(raw):
        bid = str(rec.get("bond_id", f"row{i}"))
        try:
            bond = TermSheet.model_validate(rec).to_bond()
            if bond.bond_id in bonds:
                raise ValueError(f"duplicate bond_id {bond.bond_id!r}")
            bonds[bond.bond_id] = bond
        except Exception as exc:  # noqa: BLE001 - every bad row is reported, never fatal
            errors.append({"bond_id": bid, "stage": "term_sheet", "error": _msg(exc)})
    return bonds, errors


def _msg(exc: Exception) -> str:
    text = str(exc).strip().splitlines()
    return " ".join(t.strip() for t in text[:4])[:400]


def price_batch(bonds: dict[str, Bond], market: MarketData) -> BatchResult:
    t0 = time.perf_counter()
    load_calendars(market)
    curves = {k: ZeroCurve.from_points(k, [(p.tenor_years, p.zero_rate) for p in v])
              for k, v in market.curves.items()}
    errors: list[dict] = []

    jobs: list[tuple] = []       # (quote, bond, live_flows, target_dirty or None, given_ytm or None)
    for q in market.quotes:
        try:
            bond = bonds.get(q.bond_id)
            if bond is None:
                raise PricingError(f"no term sheet for bond_id {q.bond_id!r}")
            settle = q.settlement_date or bond.settlement_date(market.valuation_date)
            lf = live_flows(bond, settle)
            curve = None
            if q.curve is not None:
                curve = curves.get(q.curve)
                if curve is None:
                    raise PricingError(f"unknown curve {q.curve!r}")
            acc = lf.accrued_amount * lf.scale
            if q.type is QuoteType.CLEAN:
                target, ytm = q.value + acc, None
            elif q.type is QuoteType.DIRTY:
                target, ytm = q.value, None
            elif q.type is QuoteType.YIELD:
                target, ytm = None, q.value
                if 1.0 + q.value / lf.frequency <= 0 or q.value <= MIN_YIELD:
                    raise PricingError(f"yield {q.value} below floor {MIN_YIELD}")
            else:
                if curve is None:
                    raise PricingError("z_spread quote requires a curve")
                target, ytm = dirty_from_spread(lf, curve, q.value), None
            if target is not None and not (target > 0 and np.isfinite(target)):
                raise PricingError(f"implied dirty price {target} is not positive")
            jobs.append((q, bond, lf, curve, target, ytm))
        except Exception as exc:  # noqa: BLE001
            errors.append({"bond_id": q.bond_id, "stage": "quote", "error": _msg(exc)})
    t1 = time.perf_counter()

    rows: list[dict] = []
    if jobs:
        flows = [j[2] for j in jobs]
        packed = PackedFlows.pack(flows)
        target = np.array([j[4] if j[4] is not None else np.nan for j in jobs])
        given = np.array([j[5] if j[5] is not None else np.nan for j in jobs])
        need = np.isnan(given)
        y = given.copy()
        if need.any():
            idx = np.flatnonzero(need)
            sub = PackedFlows(packed.amounts[idx], packed.times[idx], packed.freq[idx],
                              packed.scale[idx], packed.accrued[idx])
            ys, _ = solve_yields(sub, target[idx], [flows[i] for i in idx])
            y[idx] = ys
        t2 = time.perf_counter()
        p, dp, d2p = packed.price_and_derivs(np.nan_to_num(y, nan=0.0))
        mod = -dp / p
        t3 = time.perf_counter()
        for i, (q, bond, lf, curve, _, _) in enumerate(jobs):
            if not np.isfinite(y[i]):
                errors.append({"bond_id": q.bond_id, "stage": "solve",
                               "error": "no yield reproduces the quoted price"})
                continue
            row = {
                "bond_id": bond.bond_id,
                "quote_type": q.type.value,
                "quote_value": q.value,
                "settlement_date": lf.settlement.isoformat(),
                "ytm": float(y[i]),
                "clean_price": float(p[i] - packed.accrued[i]),
                "dirty_price": float(p[i]),
                "accrued_interest": float(packed.accrued[i]),
                "macaulay_duration": float(mod[i] * (1.0 + y[i] / lf.frequency)),
                "modified_duration": float(mod[i]),
                "convexity": float(d2p[i] / p[i]),
                "dv01": float(-dp[i] * 1e-4),
                "yield_elasticity": float(-mod[i] * y[i]),
                "next_coupon_date": lf.pay_dates[0].isoformat(),
                "z_spread": None,
            }
            if curve is not None:
                try:
                    row["z_spread"] = q.value if q.type is QuoteType.Z_SPREAD else z_spread(
                        lf, curve, float(p[i]))
                except PricingError as exc:
                    row["z_spread_error"] = str(exc)
            rows.append(row)
        t4 = time.perf_counter()
        timings = {"prepare_ms": (t1 - t0) * 1e3, "solve_ms": (t2 - t1) * 1e3,
                   "analytics_ms": (t3 - t2) * 1e3, "assemble_ms": (t4 - t3) * 1e3}
    else:
        timings = {"prepare_ms": (t1 - t0) * 1e3}
    timings["total_ms"] = (time.perf_counter() - t0) * 1e3
    return BatchResult(rows, errors, timings)

