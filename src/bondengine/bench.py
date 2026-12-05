"""Benchmarks with repeated trials and confidence intervals.

Methodology
-----------
* Synthetic universe from :mod:`bondengine.sample` (every convention, presets,
  stubs, step-ups, amortisers), with fixed seeds so runs are reproducible.
* Throughput figures: one warm-up run, then ``trials`` timed repetitions,
  reported as the mean with a 95% Student-t confidence interval and the
  coefficient of variation (CV), so noise is visible rather than hidden.
* Latency percentiles: per-call timings over the whole universe, with 95%
  bootstrap confidence intervals for p50/p99 (1,000 resamples, fixed seed).
* Scaling: per-bond cost against batch size, to show the vector paths
  amortise their fixed overhead and stay linear.
"""

from __future__ import annotations

import os
import platform
import statistics
import time
from collections.abc import Callable

import numpy as np

from .engine import PackedFlows, parse_term_sheets, price_batch, price_batch_parallel, solve_yields
from .instrument import build_cashflows
from .models import MarketData
from .pricing import _bond_tables, analytics, live_flows

# two-sided 95% Student-t critical values by degrees of freedom
_T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306,
        9: 2.262, 10: 2.228, 14: 2.145, 19: 2.093, 29: 2.045}


def _t95(dof: int) -> float:
    return _T95.get(dof) or _T95[max(k for k in _T95 if k <= dof)]


def trials(fn: Callable[[], object], n: int = 7) -> dict:
    """Mean wall time over ``n`` timed runs after one warm-up, with a 95% CI."""
    fn()
    xs = []
    for _ in range(n):
        t = time.perf_counter()
        fn()
        xs.append(time.perf_counter() - t)
    mean = statistics.fmean(xs)
    sd = statistics.stdev(xs) if n > 1 else 0.0
    half = _t95(n - 1) * sd / n ** 0.5 if n > 1 else 0.0
    return {"mean_s": mean, "ci95_s": half, "cv": sd / mean if mean else 0.0, "n": n}


def _boot_ci(x: np.ndarray, q: float, rng: np.random.Generator, b: int = 1000) -> tuple[float, float]:
    idx = rng.integers(0, x.size, size=(b, x.size))
    qs = np.percentile(x[idx], q, axis=1)
    return float(np.percentile(qs, 2.5)), float(np.percentile(qs, 97.5))


def _latency(us: list[float], rng: np.random.Generator) -> dict:
    x = np.array(us)
    return {"p50": float(np.percentile(x, 50)), "p50_ci95": _boot_ci(x, 50, rng),
            "p99": float(np.percentile(x, 99)), "p99_ci95": _boot_ci(x, 99, rng),
            "mean": float(x.mean())}


def _clear() -> None:
    live_flows.cache_clear()
    build_cashflows.cache_clear()
    _bond_tables.cache_clear()


def run_bench(n_bonds: int = 3000, scenarios: int = 100, seed: int = 11, n_trials: int = 7,
              parallel_quotes: int = 0) -> dict:
    from .sample import generate

    sheets, market_raw = generate(n_bonds=n_bonds, seed=seed)
    market = MarketData.model_validate(market_raw)
    bonds, _ = parse_term_sheets(s for s in sheets if not s["bond_id"].startswith("BAD-"))
    blist = list(bonds.values())
    val = market.valuation_date
    rng = np.random.default_rng(seed)
    rep: dict = {"n_bonds": len(blist), "trials": n_trials, "python": platform.python_version(),
                 "numpy": np.__version__, "machine": platform.machine(), "cpu_count": os.cpu_count()}

    # single-bond latency, cold (term sheet -> schedule -> flows -> analytics) and warm
    _clear()
    cold, warm = [], []
    for b in blist:
        t = time.perf_counter()
        analytics(b, b.settlement_date(val), ytm=0.07)
        cold.append((time.perf_counter() - t) * 1e6)
    for b in blist:
        s = b.settlement_date(val)
        t = time.perf_counter()
        analytics(b, s, clean=99.0)
        warm.append((time.perf_counter() - t) * 1e6)
    rep["latency_us"] = {"cold": _latency(cold, rng), "warm_yield_solve": _latency(warm, rng)}

    flows = [live_flows(b, b.settlement_date(val)) for b in blist]
    packed = PackedFlows.pack(flows)
    n = len(flows)
    shifts = (np.arange(scenarios) - scenarios / 2) * 1e-4
    base = np.full(n, 0.07)

    def reprice() -> None:
        for sh in shifts:
            packed.price(base + sh)

    r = trials(reprice, n_trials)
    r["prices_per_sec"] = n * scenarios / r["mean_s"]
    sub = blist[: min(n, 500)]
    sc = trials(lambda: [analytics(b, flows[i].settlement, ytm=0.07) for i, b in enumerate(sub)], 3)
    r["scalar_prices_per_sec"] = len(sub) / sc["mean_s"]
    r["speedup_vs_scalar"] = r["prices_per_sec"] / r["scalar_prices_per_sec"]
    rep["vector_reprice"] = r

    targets = packed.price(np.full(n, 0.0815))
    out: dict = {}

    def solve() -> None:
        out["y"], out["ok"] = solve_yields(packed, targets, flows)

    y = trials(solve, n_trials)
    y["yields_per_sec"] = n / y["mean_s"]
    y["max_abs_yield_error"] = float(np.max(np.abs(out["y"] - 0.0815)))
    y["all_converged"] = bool(out["ok"].all())
    rep["vector_yield_solve"] = y

    # scaling: per-bond cost of a full yield solve + risk vs batch size
    scale = []
    for size in sorted({10, 100, 1000, n}):
        idx = np.arange(min(size, n))
        sp = packed.take(idx)
        tg = targets[idx]
        t = trials(lambda sp=sp, tg=tg: sp.price_and_derivs(solve_yields(sp, tg)[0]), 5)
        scale.append({"batch": int(idx.size), "us_per_bond": t["mean_s"] / idx.size * 1e6,
                      "cv": t["cv"]})
    rep["scaling"] = scale

    # end-to-end batch (cold caches) and optional multi-core sharding
    def e2e() -> None:
        _clear()
        price_batch(bonds, market)

    e = trials(e2e, 3)
    e["quotes"] = len(market.quotes)
    e["quotes_per_sec"] = len(market.quotes) / e["mean_s"]
    rep["end_to_end_cold"] = e
    if parallel_quotes:
        psheets, pmarket_raw = generate(n_bonds=parallel_quotes * 3 // 4, seed=seed + 1)
        pmarket = MarketData.model_validate(pmarket_raw)
        pbonds, _ = parse_term_sheets(psheets)
        par = []
        for w in sorted({1, 2, 4, os.cpu_count() or 1}):
            _clear()
            t = time.perf_counter()
            price_batch_parallel(pbonds, pmarket, w)
            par.append({"workers": w, "seconds": time.perf_counter() - t})
        rep["parallel"] = {"quotes": len(pmarket.quotes), "runs": par}
    return rep


def print_bench(r: dict) -> None:
    lat, v, y = r["latency_us"], r["vector_reprice"], r["vector_yield_solve"]
    print(f"    universe {r['n_bonds']} bonds | python {r['python']} numpy {r['numpy']} | "
          f"{r['machine']} x{r['cpu_count']} | {r['trials']} trials, 95% CI")
    for name, k in (("cold (schedule+flows+risk)", "cold"), ("warm (price->yield+risk)", "warm_yield_solve")):
        s = lat[k]
        print(f"    single bond {name:<27} p50 {s['p50']:7.1f} us [{s['p50_ci95'][0]:.1f}, "
              f"{s['p50_ci95'][1]:.1f}]   p99 {s['p99']:7.1f} us [{s['p99_ci95'][0]:.0f}, "
              f"{s['p99_ci95'][1]:.0f}]")
    ci = v["ci95_s"] / v["mean_s"]
    print(f"    vectorised repricing  {v['prices_per_sec']:>12,.0f} prices/s  +/-{ci:5.1%}  "
          f"(CV {v['cv']:.1%}, {v['speedup_vs_scalar']:.0f}x scalar)")
    ci = y["ci95_s"] / y["mean_s"]
    print(f"    vectorised yield solve{y['yields_per_sec']:>12,.0f} yields/s  +/-{ci:5.1%}  "
          f"(max |err| {y['max_abs_yield_error']:.1e}, converged {y['all_converged']})")
    e = r["end_to_end_cold"]
    print(f"    end-to-end cold batch {e['quotes_per_sec']:>12,.0f} quotes/s  "
          f"({e['quotes']} quotes, {e['mean_s'] * 1e3:.0f} ms +/- {e['ci95_s'] * 1e3:.0f})")
    print("    scaling (solve+risk)  " + "  ".join(
        f"n={s['batch']}: {s['us_per_bond']:.2f}us" for s in r["scaling"]))
    if "parallel" in r:
        base = r["parallel"]["runs"][0]["seconds"]
        print(f"    multi-core sharding ({r['parallel']['quotes']} quotes, cold): " + "  ".join(
            f"{p['workers']}w {p['seconds']:.2f}s ({base / p['seconds']:.1f}x)"
            for p in r["parallel"]["runs"]))
