"""Command-line entry point: ``bondengine {price,demo,bench,serve}``."""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from . import __version__
from .engine import PackedFlows, parse_term_sheets, price_batch, solve_yields
from .io import load_market, load_term_sheets, write_results
from .pricing import analytics, live_flows

RULE = "-" * 78


def cmd_price(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    raw = load_term_sheets(args.bonds)
    market = load_market(args.market)
    bonds, ts_errors = parse_term_sheets(raw)
    result = price_batch(bonds, market)
    errors = ts_errors + result.errors
    write_results(result.rows, errors, args.out)
    elapsed = time.perf_counter() - t0
    print(f"priced {result.ok} quotes for {len(bonds)} bonds in {elapsed * 1e3:.1f} ms "
          f"({len(errors)} rejected) -> {args.out}")
    return 0


def _fmt_rows(rows: list[dict], limit: int) -> str:
    hdr = f"{'bond_id':<16}{'quote':>14}{'settle':>12}{'ytm %':>9}{'clean':>11}{'accrued':>9}" \
          f"{'mod dur':>9}{'cvx':>8}{'z bp':>8}"
    out = [hdr, "-" * len(hdr)]
    for r in rows[:limit]:
        z = f"{r['z_spread'] * 1e4:8.1f}" if r.get("z_spread") is not None else f"{'':>8}"
        quote = f"{r['quote_type']}={r['quote_value']:.4f}"
        out.append(f"{r['bond_id'][:15]:<16}{quote:>14}{r['settlement_date']:>12}"
                   f"{r['ytm'] * 100:9.4f}{r['clean_price']:11.5f}{r['accrued_interest']:9.5f}"
                   f"{r['modified_duration']:9.4f}{r['convexity']:8.2f}{z}")
    return "\n".join(out)


def _pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.array(xs), q))


def run_bench(n_bonds: int = 5000, scenarios: int = 200, seed: int = 11) -> dict:
    """Benchmarks on synthetic bonds; returns a JSON-serialisable report."""
    from .sample import generate

    sheets, market_raw = generate(n_bonds=n_bonds, seed=seed)
    from .models import MarketData
    market = MarketData.model_validate(market_raw)
    bonds, _ = parse_term_sheets(s for s in sheets if not s["bond_id"].startswith("BAD-"))
    blist = list(bonds.values())
    val = market.valuation_date
    report: dict = {"n_bonds": len(blist), "scenarios": scenarios,
                    "python": platform.python_version(), "numpy": np.__version__,
                    "machine": platform.machine(), "cpu_count": os.cpu_count()}

    # 1. cold path: term sheet -> schedule -> cash flows -> analytics, per bond
    live_flows.cache_clear()
    from .instrument import build_cashflows
    build_cashflows.cache_clear()
    cold = []
    for b in blist:
        t = time.perf_counter()
        analytics(b, b.settlement_date(val), ytm=0.07)
        cold.append((time.perf_counter() - t) * 1e6)
    # 2. warm single-bond analytics (schedule cached): price -> yield -> full risk
    warm = []
    for b in blist:
        s = b.settlement_date(val)
        t = time.perf_counter()
        analytics(b, s, clean=99.0)
        warm.append((time.perf_counter() - t) * 1e6)
    report["single_bond_us"] = {
        "cold_p50": _pct(cold, 50), "cold_p99": _pct(cold, 99),
        "warm_yield_solve_p50": _pct(warm, 50), "warm_yield_solve_p99": _pct(warm, 99)}

    flows = [live_flows(b, b.settlement_date(val)) for b in blist]
    packed = PackedFlows.pack(flows)
    n = len(flows)
    # 3. vectorised scenario repricing: every bond x every parallel yield shift
    base = np.full(n, 0.07)
    t = time.perf_counter()
    for k in range(scenarios):
        packed.price(base + (k - scenarios / 2) * 1e-4)
    dt = time.perf_counter() - t
    report["vector_reprice"] = {"prices": n * scenarios, "seconds": dt,
                                "prices_per_sec": n * scenarios / dt}
    # scalar baseline on a subset for the speed-up figure
    sub = min(n, 500)
    t = time.perf_counter()
    for i in range(sub):
        analytics(blist[i], flows[i].settlement, ytm=0.07)
    scalar_rate = sub / (time.perf_counter() - t)
    report["vector_reprice"]["scalar_prices_per_sec"] = scalar_rate
    report["vector_reprice"]["speedup"] = report["vector_reprice"]["prices_per_sec"] / scalar_rate
    # 4. vectorised yield solving for the whole universe
    targets = packed.price(np.full(n, 0.0815))
    times = []
    for _ in range(5):
        t = time.perf_counter()
        ys, ok = solve_yields(packed, targets, flows)
        times.append(time.perf_counter() - t)
    best = min(times)
    report["vector_yield_solve"] = {
        "bonds": n, "seconds": best, "yields_per_sec": n / best,
        "max_abs_yield_error": float(np.max(np.abs(ys - 0.0815))), "all_converged": bool(ok.all())}
    return report


def _print_bench(r: dict) -> None:
    s, v, y = r["single_bond_us"], r["vector_reprice"], r["vector_yield_solve"]
    print(f"universe: {r['n_bonds']} bonds | python {r['python']} numpy {r['numpy']} "
          f"| {r['machine']} x{r['cpu_count']}")
    print(f"single bond, cold (schedule+cash flows+analytics): p50 {s['cold_p50']:7.1f} us "
          f"p99 {s['cold_p99']:7.1f} us")
    print(f"single bond, warm (price->yield + full risk)     : p50 {s['warm_yield_solve_p50']:7.1f} us "
          f"p99 {s['warm_yield_solve_p99']:7.1f} us")
    print(f"vectorised repricing  : {v['prices_per_sec']:>12,.0f} prices/s "
          f"({v['speedup']:.0f}x the scalar path, {v['prices']:,} prices)")
    print(f"vectorised yield solve: {y['yields_per_sec']:>12,.0f} yields/s "
          f"(max |error| {y['max_abs_yield_error']:.1e}, all converged: {y['all_converged']})")


def cmd_bench(args: argparse.Namespace) -> int:
    r = run_bench(args.bonds, args.scenarios)
    _print_bench(r)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(r, indent=2))
    return 0


def cmd_demo(args: argparse.Namespace) -> int:
    root = Path(args.data)
    out = Path(args.out)
    print(RULE)
    print(f"bondengine {__version__} - end-to-end demo")
    print(RULE)
    bonds_path, market_path = root / "sample_bonds.json", root / "sample_market.json"
    if not bonds_path.exists():
        from .sample import write_sample
        bonds_path, market_path = write_sample(root)
    t0 = time.perf_counter()
    raw = load_term_sheets(bonds_path)
    market = load_market(market_path)
    bonds, ts_errors = parse_term_sheets(raw)
    result = price_batch(bonds, market)
    errors = ts_errors + result.errors
    write_results(result.rows, errors, out / "results.csv")
    elapsed = (time.perf_counter() - t0) * 1e3
    print(f"[1] batch pricing  {bonds_path.name} + {market_path.name}")
    print(f"    {len(raw)} term sheets, {len(market.quotes)} quotes, valuation {market.valuation_date}")
    print(f"    priced {result.ok} | rejected {len(errors)} (bad term sheets / quotes, isolated per row)")
    t = result.timings_ms
    print(f"    {elapsed:.0f} ms end to end (prepare {t.get('prepare_ms', 0):.0f}, "
          f"solve {t.get('solve_ms', 0):.0f}, analytics+z {t.get('analytics_and_z_ms', 0):.1f} ms)")
    print(f"    results -> {out / 'results.csv'}\n")
    print(_fmt_rows(result.rows, 10))
    if errors:
        print("\n    sample rejections:")
        for e in errors[:4]:
            print(f"      {e['bond_id']:<14} [{e['stage']}] {e['error'][:70]}")

    print(f"\n[2] benchmarks (synthetic universe)")
    r = run_bench(args.bench_bonds, 100)
    _print_bench(r)
    (out / "bench.json").write_text(json.dumps(r, indent=2))

    rc = 0
    if not args.skip_tests:
        print(f"\n[3] invariant + QuantLib-parity test suite")
        env = dict(os.environ, HYPOTHESIS_PROFILE=os.environ.get("HYPOTHESIS_PROFILE", "demo"))
        t = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings",
                               "-p", "no:cacheprovider"], env=env)
        rc = proc.returncode
        print(f"    test suite {'PASSED' if rc == 0 else 'FAILED'} in {time.perf_counter() - t:.0f} s")
    print(RULE)
    return rc


def cmd_serve(args: argparse.Namespace) -> int:
    from .server import run
    run(host=args.host, port=args.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="bondengine", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("price", help="price a term-sheet file against market data")
    pr.add_argument("--bonds", required=True, help="term sheets (.json or .csv)")
    pr.add_argument("--market", required=True, help="market data (.json)")
    pr.add_argument("--out", default="out/results.csv", help="output (.csv or .json)")
    pr.set_defaults(fn=cmd_price)

    de = sub.add_parser("demo", help="end-to-end run on sample data + benchmarks + tests")
    de.add_argument("--data", default="data")
    de.add_argument("--out", default="out")
    de.add_argument("--bench-bonds", type=int, default=3000)
    de.add_argument("--skip-tests", action="store_true")
    de.set_defaults(fn=cmd_demo)

    be = sub.add_parser("bench", help="performance benchmarks")
    be.add_argument("--bonds", type=int, default=5000)
    be.add_argument("--scenarios", type=int, default=200)
    be.add_argument("--out", default="out/bench.json")
    be.set_defaults(fn=cmd_bench)

    se = sub.add_parser("serve", help="HTTP API + UI")
    se.add_argument("--host", default="127.0.0.1")
    se.add_argument("--port", type=int, default=8000)
    se.set_defaults(fn=cmd_serve)

    args = p.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
