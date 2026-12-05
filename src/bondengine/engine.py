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
from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np

from .calendar import WEEKENDS_ONLY, Calendar, register_calendar
from .curve import ZeroCurve, dirty_from_spread, z_spread
from .instrument import Bond
from .models import MarketData, QuoteType, TermSheet
from .pricing import MIN_YIELD, LiveFlows, PricingError, live_flows, solve_yield, yield_to_worst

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
    def pack(cls, flows: list[LiveFlows]) -> PackedFlows:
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

    def take(self, idx: np.ndarray) -> PackedFlows:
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


def initial_guess(packed: PackedFlows, target_dirty: np.ndarray) -> np.ndarray:
    """Closed-form start: treat the bond as one zero-coupon flow at its cash-weighted mean time.

    With S the undiscounted total and T the cash-weighted mean time,
    P = S (1+y/f)^(-f T)  =>  y = f((S/P)^(1/(fT)) - 1). This is exact for
    zero-coupon bonds and usually within a few bp for bullets, which cuts the
    Newton iterations roughly in half.
    """
    S = np.bincount(packed.row, packed.amounts, packed.n) * packed.scale
    St = np.bincount(packed.row, packed.amounts * packed.times, packed.n) * packed.scale
    with np.errstate(divide="ignore", invalid="ignore"):
        T = np.where(S > 0, St / S, 0.0)
        y0 = packed.freq * ((S / target_dirty) ** (1.0 / (packed.freq * T)) - 1.0)
    y0 = np.where(np.isfinite(y0) & (T > 1e-9), y0, 0.05)
    return np.clip(y0, MIN_YIELD + 1e-6, 2.0)


def solve_yields(packed: PackedFlows, target_dirty: np.ndarray,
                 flows: list[LiveFlows] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised Newton; returns (yields, converged_mask).

    Each iteration only evaluates the rows that have not yet converged, so the
    cost tracks the hardest bonds rather than ``n_rows * max_iterations``.
    """
    n = target_dirty.shape[0]
    y = initial_guess(packed, target_dirty)
    done = np.zeros(n, dtype=bool)
    active = np.arange(n)
    sub = packed
    for _ in range(NEWTON_ITERS):
        if active.size != sub.n:          # re-pack only when the active set shrinks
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


def solve_z_spreads(flows: list[LiveFlows], curves: list[ZeroCurve],
                    target_dirty: np.ndarray) -> np.ndarray:
    """Vectorised Z-spread: P(s) = scale * sum a * exp(-(z(t)+s) t), t = ACT/365F.

    P is strictly decreasing and convex in s too, so the same Newton argument
    applies. Rows that fail to converge fall back to the scalar solver (NaN if
    no spread exists).
    """
    packed = PackedFlows.pack(flows)
    settle = np.repeat(np.array([lf.settlement.toordinal() for lf in flows]),
                       np.diff(packed.offsets))
    pay = np.fromiter((d.toordinal() for lf in flows for d in lf.pay_dates), dtype=float,
                      count=packed.amounts.size)
    ct = (pay - settle) / 365.0
    zr = np.empty_like(ct)
    by_curve: dict[str, list[int]] = {}
    for i, c in enumerate(curves):
        by_curve.setdefault(c.name, []).append(i)
    curve_of = {c.name: c for c in curves}
    for name, rows in by_curve.items():
        c = curve_of[name]
        m = np.isin(packed.row, rows)
        zr[m] = np.interp(ct[m], c.tenors, c.rates)        # linear, flat extrapolation
    base = packed.amounts * np.exp(-zr * ct)
    n = packed.n
    sp = np.zeros(n)
    done = np.zeros(n, dtype=bool)
    for _ in range(NEWTON_ITERS):
        e = base * np.exp(-sp[packed.row] * ct)
        p = np.bincount(packed.row, e, n) * packed.scale
        dp = -np.bincount(packed.row, e * ct, n) * packed.scale
        step = np.where(dp != 0.0, (p - target_dirty) / np.where(dp != 0.0, dp, 1.0), 0.0)
        new = np.where(done, sp, np.clip(sp - step, -1.0, 10.0))
        done |= np.abs(new - sp) <= 1e-14
        sp = new
        if done.all():
            break
    e = base * np.exp(-sp[packed.row] * ct)
    p = np.bincount(packed.row, e, n) * packed.scale
    done &= np.abs(p - target_dirty) <= 1e-9 * np.maximum(1.0, target_dirty)
    for i in np.flatnonzero(~done):
        try:
            sp[i] = z_spread(flows[i], curves[i], float(target_dirty[i]))
        except PricingError:
            sp[i] = np.nan
    return sp


@dataclass
class BatchResult:
    rows: list[dict]
    errors: list[dict]
    timings_ms: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> int:
        return len(self.rows)


def load_calendars(market: MarketData) -> dict[str, str]:
    """Register the market file's holiday calendars; returns {name: error} for rejected ones.

    A rejected calendar (built-in name, or conflicting with an existing
    definition) must not be priced with the *other* definition, so bonds that use
    it are failed per quote rather than silently priced on the wrong holidays.
    """
    bad: dict[str, str] = {}
    for name, days in market.holidays.items():
        try:
            register_calendar(Calendar(name.upper(), WEEKENDS_ONLY.weekend, frozenset(days)))
        except ValueError as exc:
            bad[name.upper()] = str(exc)
    return bad


def load_curves(market: MarketData) -> tuple[dict[str, ZeroCurve], dict[str, str]]:
    curves: dict[str, ZeroCurve] = {}
    bad: dict[str, str] = {}
    for k, v in market.curves.items():
        try:
            curves[k] = ZeroCurve.from_points(k, [(p.tenor_years, p.zero_rate) for p in v])
        except ValueError as exc:
            bad[k] = str(exc)
    return curves, bad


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
        except Exception as exc:
            errors.append({"bond_id": bid, "stage": "term_sheet", "error": _msg(exc)})
    return bonds, errors


def _msg(exc: Exception) -> str:
    text = str(exc).strip().splitlines()
    return " ".join(t.strip() for t in text[:4])[:400]


def price_batch(bonds: dict[str, Bond], market: MarketData) -> BatchResult:
    t0 = time.perf_counter()
    bad_calendars = load_calendars(market)
    curves, bad_curves = load_curves(market)
    errors: list[dict] = []

    jobs: list[tuple] = []       # (quote, bond, live_flows, target_dirty or None, given_ytm or None)
    for q in market.quotes:
        try:
            bond = bonds.get(q.bond_id)
            if bond is None:
                raise PricingError(f"no term sheet for bond_id {q.bond_id!r}")
            if bond.calendar in bad_calendars:
                raise PricingError(f"calendar {bond.calendar}: {bad_calendars[bond.calendar]}")
            settle = q.settlement_date or bond.settlement_date(market.valuation_date)
            lf = live_flows(bond, settle)
            curve = None
            if q.curve is not None:
                curve = curves.get(q.curve)
                if q.curve in bad_curves:
                    raise PricingError(bad_curves[q.curve])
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
        except Exception as exc:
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
        zs = np.full(len(jobs), np.nan)
        zrows = [i for i, j in enumerate(jobs)
                 if j[3] is not None and j[0].type is not QuoteType.Z_SPREAD and np.isfinite(y[i])]
        if zrows:
            zs[zrows] = solve_z_spreads([flows[i] for i in zrows], [jobs[i][3] for i in zrows],
                                        p[zrows])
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
            if bond.call_schedule:
                try:
                    ytw, workout = yield_to_worst(bond, lf.settlement, float(p[i]), float(y[i]))
                    row["yield_to_worst"], row["workout_date"] = ytw, workout.isoformat()
                except PricingError as exc:
                    row["yield_to_worst_error"] = str(exc)
            if curve is not None:
                if q.type is QuoteType.Z_SPREAD:
                    row["z_spread"] = q.value
                elif np.isfinite(zs[i]):
                    row["z_spread"] = float(zs[i])
                else:
                    row["z_spread_error"] = "no spread over the curve reproduces the price"
            rows.append(row)
        t4 = time.perf_counter()
        timings = {"prepare_ms": (t1 - t0) * 1e3, "solve_ms": (t2 - t1) * 1e3,
                   "analytics_and_z_ms": (t3 - t2) * 1e3, "assemble_ms": (t4 - t3) * 1e3}
    else:
        timings = {"prepare_ms": (t1 - t0) * 1e3}
    timings["total_ms"] = (time.perf_counter() - t0) * 1e3
    return BatchResult(rows, errors, timings)



# ----------------------------------------------------------------- multi-core

PARALLEL_MIN_QUOTES = 20_000


def _price_shard(args: tuple[dict[str, Bond], MarketData]) -> BatchResult:
    bonds, market = args
    return price_batch(bonds, market)


def price_batch_parallel(bonds: dict[str, Bond], market: MarketData,
                         workers: int | None = None) -> BatchResult:
    """Shard a large batch by bond across processes.

    Schedule and cash-flow construction is pure Python (GIL-bound), so threads
    would not help; processes do. Quotes are sharded by ``bond_id`` so every
    bond's cache lives in exactly one worker. Shard results are concatenated in
    shard order and each shard is internally deterministic, so output does not
    depend on scheduling. Small batches run in-process: below
    ``PARALLEL_MIN_QUOTES`` the process start-up cost outweighs the gain.
    """
    import multiprocessing as mp
    import os
    from concurrent.futures import ProcessPoolExecutor

    workers = workers or os.cpu_count() or 1
    if workers <= 1 or len(market.quotes) < PARALLEL_MIN_QUOTES:
        return price_batch(bonds, market)
    t0 = time.perf_counter()
    ids = sorted(bonds)
    shard_of = {bid: i % workers for i, bid in enumerate(ids)}
    quotes: list[list] = [[] for _ in range(workers)]
    orphan = []
    for q in market.quotes:
        k = shard_of.get(q.bond_id)
        (orphan if k is None else quotes[k]).append(q)
    quotes[0].extend(orphan)          # unknown bond ids -> reported as errors by shard 0
    jobs = []
    for k in range(workers):
        shard_bonds = {bid: bonds[bid] for bid in ids if shard_of[bid] == k}
        jobs.append((shard_bonds, market.model_copy(update={"quotes": quotes[k]})))
    ctx = mp.get_context("fork") if "fork" in mp.get_all_start_methods() else mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
        parts = list(ex.map(_price_shard, jobs))
    rows = [r for part in parts for r in part.rows]
    errors = [e for part in parts for e in part.errors]
    return BatchResult(rows, errors, {"total_ms": (time.perf_counter() - t0) * 1e3,
                                      "workers": float(workers)})
