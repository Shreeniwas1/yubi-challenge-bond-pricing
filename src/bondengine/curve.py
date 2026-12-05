"""Benchmark zero curve and Z-spread (spread over the curve).

The curve is a set of continuously-compounded zero rates by tenor, linearly
interpolated in rate and flat-extrapolated at both ends. Times from settlement
to each payment use ACT/365F, the usual curve-time convention.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass

from .pricing import LiveFlows, PricingError

MAX_ITER = 100
TOL = 1e-14


@dataclass(frozen=True)
class ZeroCurve:
    name: str
    tenors: tuple[float, ...]
    rates: tuple[float, ...]

    @classmethod
    def from_points(cls, name: str, points: list[tuple[float, float]]) -> "ZeroCurve":
        if not points:
            raise ValueError(f"curve {name!r} has no points")
        pts = sorted(points)
        tenors = tuple(p[0] for p in pts)
        if len(set(tenors)) != len(tenors):
            raise ValueError(f"curve {name!r} has duplicate tenors")
        if any(t <= 0 for t in tenors):
            raise ValueError(f"curve {name!r} tenors must be positive")
        return cls(name, tenors, tuple(p[1] for p in pts))

    def zero(self, t: float) -> float:
        ts, rs = self.tenors, self.rates
        if t <= ts[0]:
            return rs[0]
        if t >= ts[-1]:
            return rs[-1]
        i = bisect.bisect_right(ts, t)
        w = (t - ts[i - 1]) / (ts[i] - ts[i - 1])
        return rs[i - 1] + w * (rs[i] - rs[i - 1])

    def discount(self, t: float, spread: float = 0.0) -> float:
        return math.exp(-(self.zero(t) + spread) * t)


def _curve_times(lf: LiveFlows) -> list[float]:
    s = lf.settlement.toordinal()
    return [(d.toordinal() - s) / 365.0 for d in lf.pay_dates]


def dirty_from_spread(lf: LiveFlows, curve: ZeroCurve, spread: float) -> float:
    ts = _curve_times(lf)
    return math.fsum(a * curve.discount(t, spread) for a, t in zip(lf.amounts, ts)) * lf.scale


def z_spread(lf: LiveFlows, curve: ZeroCurve, target_dirty: float) -> float:
    """Constant spread over the curve that reprices ``target_dirty`` (Newton + bisection)."""
    if target_dirty <= 0 or not math.isfinite(target_dirty):
        raise PricingError(f"price must be positive and finite, got {target_dirty}")
    ts = _curve_times(lf)
    zs = [curve.zero(t) for t in ts]

    def pv(s: float) -> tuple[float, float]:
        terms = [a * math.exp(-(z + s) * t) for a, z, t in zip(lf.amounts, zs, ts)]
        p = math.fsum(terms) * lf.scale
        dp = -math.fsum(x * t for x, t in zip(terms, ts)) * lf.scale
        return p, dp

    lo, hi = -1.0, 1.0
    while pv(hi)[0] > target_dirty:
        hi *= 2.0
        if hi > 1e3:
            raise PricingError("z-spread above 100000%")
    while pv(lo)[0] < target_dirty:
        lo *= 2.0
        if lo < -1e3:
            raise PricingError("z-spread below -100000%")
    s = 0.0
    for _ in range(MAX_ITER):
        p, dp = pv(s)
        diff = p - target_dirty
        if diff == 0.0:
            return s
        if diff > 0:
            lo = s
        else:
            hi = s
        s_new = s - diff / dp if dp else 0.5 * (lo + hi)
        if not lo < s_new < hi:
            s_new = 0.5 * (lo + hi)
        if abs(s_new - s) <= TOL:
            return s_new
        s = s_new
    raise PricingError("z-spread solver did not converge")

