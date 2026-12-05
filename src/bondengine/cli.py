"""Command-line entry point: ``bondengine {price,demo,bench,serve}``."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

from . import __version__
from .bench import print_bench, run_bench
from .engine import parse_term_sheets, price_batch, price_batch_parallel
from .io import load_market, load_term_sheets, write_results

RULE = "-" * 78


def cmd_price(args: argparse.Namespace) -> int:
    t0 = time.perf_counter()
    raw = load_term_sheets(args.bonds)
    market = load_market(args.market)
    bonds, ts_errors = parse_term_sheets(raw)
    result = price_batch_parallel(bonds, market, args.workers)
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


def cmd_bench(args: argparse.Namespace) -> int:
    r = run_bench(args.bonds, args.scenarios, n_trials=args.trials,
                  parallel_quotes=args.parallel_quotes)
    print_bench(r)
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

    print("\n[2] accuracy vs QuantLib (independent oracle, random term sheets)")
    try:
        from .validation import accuracy_report, print_accuracy
        acc = accuracy_report(args.accuracy_bonds)
        print_accuracy(acc)
        (out / "accuracy.json").write_text(json.dumps(acc, indent=2))
    except ImportError:
        print("    skipped (QuantLib not installed)")

    print("\n[3] benchmarks (synthetic universe)")
    r = run_bench(args.bench_bonds, 100, n_trials=5)
    print_bench(r)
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
    pr.add_argument("--workers", type=int, default=None,
                    help="processes for large batches (default: all cores; <20k quotes run in-process)")
    pr.set_defaults(fn=cmd_price)

    de = sub.add_parser("demo", help="end-to-end run on sample data + benchmarks + tests")
    de.add_argument("--data", default="data")
    de.add_argument("--out", default="out")
    de.add_argument("--bench-bonds", type=int, default=3000)
    de.add_argument("--accuracy-bonds", type=int, default=2000)
    de.add_argument("--skip-tests", action="store_true")
    de.set_defaults(fn=cmd_demo)

    be = sub.add_parser("bench", help="performance benchmarks")
    be.add_argument("--bonds", type=int, default=5000)
    be.add_argument("--scenarios", type=int, default=200)
    be.add_argument("--trials", type=int, default=7)
    be.add_argument("--parallel-quotes", type=int, default=40000,
                    help="size of the multi-core sharding benchmark (0 to skip)")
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
