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
    """All live cash flows of a batch in one flat (CSR-style) layout.

    ``amounts[k]``, ``times[k]`` belong to bond ``row[k]``; bond ``i`` owns the
    slice ``offsets[i]:offsets[i+1]``. Unlike a padded ``(n, max_flows)``
    matrix, work is proportional to the real number of cash flows, so one
    40-year monthly bond does not inflate the cost of every other row.
    Discount factors are ``exp(-f*t * log1p(y/f))``: one log per bond and one
    exp per flow instead of a ``pow`` per flow.
    """

    amounts: np.ndarray     # (F,)
    times: np.ndarray       # (F,) cumulative year fractions
    row: np.ndarray         # (F,) owning bond index
    offsets: np.ndarray     # (n+1,)
    freq: np.ndarray        # (n,)
    scale: np.ndarray       # (n,) = 100 / notional
    accrued: np.ndarray     # (n,) per 100

    @property
    def n(self) -> int:
        return self.freq.shape[0]

    @classmethod
    def pack(cls, flows: list[LiveFlows]) -> "PackedFlows":
        counts = np.fromiter((len(lf.amounts) for lf in flows), dtype=np.int64, count=len(flows))
        offsets = np.zeros(len(flows) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        amounts = np.fromiter((a for lf in flows for a in lf.amounts), dtype=float,
                              count=int(offsets[-1]))
        times = np.fromiter((t for lf in flows for t in lf.times), dtype=float,
                            count=int(offsets[-1]))
        row = np.repeat(np.arange(len(flows)), counts)
        freq = np.array([lf.frequency for lf in flows], dtype=float)
        scale = np.array([lf.scale for lf in flows])
        acc = np.array([lf.accrued_amount * lf.scale for lf in flows])
        return cls(amounts, times, row, offsets, freq, scale, acc)

    def take(self, idx: np.ndarray) -> "PackedFlows":
        idx = np.asarray(idx, dtype=np.int64)
        starts = self.offsets[idx]
        counts = self.offsets[idx + 1] - starts
        new_off = np.zeros(idx.size + 1, dtype=np.int64)
        np.cumsum(counts, out=new_off[1:])
        # flat positions of the selected bonds' flows, without a Python loop
        pos = np.arange(int(new_off[-1])) - np.repeat(new_off[:-1] - starts, counts)
        return PackedFlows(self.amounts[pos], self.times[pos], np.repeat(np.arange(idx.size), counts),
                           new_off, self.freq[idx], self.scale[idx], self.accrued[idx])

    def _weights(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        lb = np.log1p(y / self.freq)
        f = self.freq[self.row]
        w = self.amounts * np.exp(-(f * self.times) * lb[self.row])
        return w, f

    def price(self, y: np.ndarray) -> np.ndarray:
        """Dirty prices only (no derivatives) - the scenario-repricing hot path."""
        w, _ = self._weights(y)
        return np.bincount(self.row, w, self.n) * self.scale

    def price_and_derivs(self, y: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w, f = self._weights(y)
        base = 1.0 + y / self.freq
        wt = w * self.times
        p = np.bincount(self.row, w, self.n) * self.scale
        dp = -np.bincount(self.row, wt, self.n) * self.scale / base
        d2p = np.bincount(self.row, wt * (f * self.times + 1.0), self.n) * self.scale / (
            self.freq * base * base)
        return p, dp, d2p


def solve_yields(packed: PackedFlows, target_dirty: np.ndarray,
                 flows: list[LiveFlows] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Newton; returns (yields, converged_mask).

    Each iteration only evaluates the rows that have not yet converged, so the
    cost tracks the hardest bonds rather than ``n_rows * max_iterations``.
    """
    n = target_dirty.shape[0]
    y = np.full(n, 0.05)
    done = np.zeros(n, dtype=bool)
    active = np.arange(n)
    for _ in range(NEWTON_ITERS):
        sub = packed.take(active)
        ya = y[active]
        p, dp, _ = sub.price_and_derivs(ya)
        safe = np.where(dp != 0.0, dp, 1.0)
        step = np.where(dp != 0.0, (p - target_dirty[active]) / safe, 0.0)
        y_new = np.maximum(ya - step, MIN_YIELD + 1e-6)
        conv = np.abs(y_new - ya) <= TOL * np.maximum(1.0, np.abs(ya))
        y[active] = y_new
        done[active[conv]] = True
        active = active[~conv]
        if active.size == 0:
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
            ys, _ = solve_yields(packed.take(idx), target[idx], [flows[i] for i in idx])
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

