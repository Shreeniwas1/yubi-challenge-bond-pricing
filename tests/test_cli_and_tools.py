"""Smoke tests for the CLI, benchmark/accuracy tooling, multi-core path and curve fallbacks."""
from __future__ import annotations

import json
import math
from datetime import date

import pytest

from bondengine import engine
from bondengine.cli import main
from bondengine.curve import ZeroCurve, dirty_from_spread, z_spread
from bondengine.daycount import DayCount
from bondengine.engine import parse_term_sheets, price_batch, price_batch_parallel
from bondengine.instrument import Bond
from bondengine.models import MarketData
from bondengine.pricing import PricingError, live_flows
from bondengine.sample import generate


def test_cli_price_csv_and_json(tmp_path):
    out = tmp_path / "r.json"
    assert main(["price", "--bonds", "data/sample_bonds.csv", "--market",
                 "data/sample_market_small.json", "--out", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert len(payload["results"]) == 10 and payload["errors"] == []
    out_csv = tmp_path / "r.csv"
    assert main(["price", "--bonds", "data/sample_bonds.csv", "--market",
                 "data/sample_market_small.json", "--out", str(out_csv), "--workers", "1"]) == 0
    assert out_csv.read_text().count("\n") == 11


def test_cli_bench_small(tmp_path, capsys):
    out = tmp_path / "b.json"
    assert main(["bench", "--bonds", "150", "--scenarios", "5", "--trials", "2",
                 "--parallel-quotes", "0", "--out", str(out)]) == 0
    r = json.loads(out.read_text())
    assert r["vector_yield_solve"]["all_converged"]
    assert r["vector_yield_solve"]["max_abs_yield_error"] < 1e-12
    assert "prices/s" in capsys.readouterr().out


def test_accuracy_report_small():
    from bondengine.validation import accuracy_report, print_accuracy
    r = accuracy_report(60, seed=1)
    assert r["compared"] >= 55
    assert all(v["max"] < 1e-10 for v in r["errors"].values() if v["n"])
    print_accuracy(r)


def test_cli_demo_without_tests(tmp_path):
    assert main(["demo", "--out", str(tmp_path), "--bench-bonds", "120",
                 "--accuracy-bonds", "30", "--skip-tests"]) == 0
    assert (tmp_path / "results.csv").exists() and (tmp_path / "bench.json").exists()


def test_parallel_sharding_matches_serial(monkeypatch):
    sheets, mk = generate(300, seed=9)
    market = MarketData.model_validate(mk)
    bonds, _ = parse_term_sheets(sheets)
    monkeypatch.setattr(engine, "PARALLEL_MIN_QUOTES", 1)
    par = price_batch_parallel(bonds, market, workers=2)
    ser = price_batch(bonds, market)
    key = lambda rows: sorted(rows, key=lambda r: (r["bond_id"], r["quote_type"], r["quote_value"]))
    assert key(par.rows) == key(ser.rows)
    assert len(par.errors) == len(ser.errors)


def test_scalar_z_spread_round_trip_and_bounds():
    bond = Bond("Z", date(2020, 1, 15), date(2035, 1, 15), 0.07, 2, DayCount.ACT_ACT_ICMA)
    lf = live_flows(bond, date(2025, 7, 22))
    curve = ZeroCurve.from_points("C", [(0.5, 0.055), (2, 0.06), (10, 0.068), (30, 0.07)])
    for s in (-0.01, 0.0, 0.0175, 0.08):
        assert math.isclose(z_spread(lf, curve, dirty_from_spread(lf, curve, s)), s, abs_tol=1e-12)
    assert curve.zero(0.1) == 0.055 and curve.zero(50) == 0.07     # flat extrapolation
    for bad in (0.0, -1.0, float("nan")):
        with pytest.raises(PricingError):
            z_spread(lf, curve, bad)
    with pytest.raises(ValueError):
        ZeroCurve.from_points("D", [(1.0, 0.05), (1.0, 0.06)])
    with pytest.raises(ValueError):
        ZeroCurve.from_points("E", [])
