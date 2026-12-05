from pathlib import Path

import pytest

from bondengine.engine import parse_term_sheets, price_batch
from bondengine.io import load_market, load_term_sheets, write_results
from bondengine.models import MarketData
from bondengine.sample import generate, write_sample

DATA = Path(__file__).resolve().parent.parent / "data"


@pytest.fixture(scope="module")
def priced(tmp_path_factory):
    d = tmp_path_factory.mktemp("sample")
    bp, mp = write_sample(d, n_bonds=300, seed=3)
    bonds, terrs = parse_term_sheets(load_term_sheets(bp))
    res = price_batch(bonds, load_market(mp))
    return bonds, terrs + res.errors, res.rows


def test_generator_deterministic():
    assert generate(150, seed=11) == generate(150, seed=11)
    assert generate(150, seed=11) != generate(150, seed=12)


def test_csv_round_trip():
    raw = load_term_sheets(DATA / "sample_bonds.csv")
    assert len(raw) == 10
    assert all(isinstance(r["coupon_rate"], float) for r in raw)
    assert any(isinstance(r.get("step_coupons"), list) for r in raw)
    assert any(r.get("end_of_month") is True for r in raw)
    bonds, errs = parse_term_sheets(raw)
    assert not errs and len(bonds) == 10
    res = price_batch(bonds, load_market(DATA / "sample_market_small.json"))
    assert not res.errors and res.ok == 10


def test_csv_bad_cell_reported_per_row(tmp_path):
    p = tmp_path / "b.csv"
    p.write_text("bond_id,preset,issue_date,maturity_date,coupon_rate\n"
                 "A,IN_GSEC,2020-01-01,2030-01-01,abc\nB,IN_GSEC,2020-01-01,2030-01-01,0.07\n")
    bonds, errs = parse_term_sheets(load_term_sheets(p))
    assert list(bonds) == ["B"] and errs[0]["bond_id"] == "A"


def test_valid_bonds_price_and_bad_fail(priced):
    bonds, errors, rows = priced
    assert not [e for e in errors if not e["bond_id"].startswith("BAD-")]
    assert not [r for r in rows if r["bond_id"].startswith("BAD-")]
    bad_ids = {e["bond_id"] for e in errors}
    assert len(bad_ids) >= 5
    assert any(r["z_spread"] is not None for r in rows)


def test_write_results(tmp_path):
    rows = [{"a": 1.123456789012345, "b": None}, {"a": 2.0, "b": 3, "c": "x"}]
    write_results(rows, [{"bond_id": "X", "error": "e"}], tmp_path / "o" / "r.csv")
    assert (tmp_path / "o" / "r_errors.csv").exists()
    assert (tmp_path / "o" / "r.csv").read_text().splitlines()[0] == "a,b,c"
    write_results(rows, [], tmp_path / "r.json")
    import json
    assert json.loads((tmp_path / "r.json").read_text())["results"][0]["a"] == 1.1234567890
