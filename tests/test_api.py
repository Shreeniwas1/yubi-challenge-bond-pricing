from datetime import date

from fastapi.testclient import TestClient

import bondengine
from bondengine.api import app

client = TestClient(app)

TS = {"bond_id": "G1", "issue_date": "2023-02-06", "maturity_date": "2033-02-06",
      "coupon_rate": 0.0726, "preset": "IN_GSEC"}
SETTLE = "2024-06-03"


def test_health():
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "version": bondengine.__version__}


def test_analytics_and_round_trip():
    r = client.post("/v1/analytics", json={"term_sheet": TS, "settlement_date": SETTLE, "ytm": 0.0685})
    assert r.status_code == 200, r.text
    a = r.json()
    assert abs(a["clean_price"] + a["accrued"] - a["dirty_price"]) < 1e-9
    assert a["settlement"] == SETTLE
    r2 = client.post("/v1/analytics", json={"term_sheet": TS, "settlement_date": SETTLE,
                                            "clean": a["clean_price"]})
    assert r2.status_code == 200
    assert abs(r2.json()["ytm"] - 0.0685) < 1e-10
    r3 = client.post("/v1/analytics", json={"term_sheet": TS, "settlement_date": SETTLE,
                                            "ytm": r2.json()["ytm"]})
    assert abs(r3.json()["clean_price"] - a["clean_price"]) < 1e-9


def test_analytics_trade_date():
    r = client.post("/v1/analytics", json={"term_sheet": TS, "trade_date": "2024-06-03", "ytm": 0.07})
    assert r.status_code == 200
    assert r.json()["settlement"] == "2024-06-04"


def test_two_price_inputs_422():
    r = client.post("/v1/analytics", json={"term_sheet": TS, "settlement_date": SETTLE,
                                           "ytm": 0.07, "clean": 100.0})
    assert r.status_code == 422
    assert isinstance(r.json()["detail"], str)


def test_maturity_before_issue_422():
    bad = {**TS, "maturity_date": "2020-01-01"}
    r = client.post("/v1/analytics", json={"term_sheet": bad, "settlement_date": SETTLE, "ytm": 0.07})
    assert r.status_code == 422
    assert "maturity" in str(r.json()["detail"])


def test_cashflows():
    body = {"term_sheet": TS, "settlement_date": SETTLE}
    flows = client.post("/v1/cashflows", json=body).json()
    live = [f for f in flows if f["live"]]
    a = client.post("/v1/analytics", json={**body, "ytm": 0.07}).json()
    assert len(live) == a["remaining_cashflows"]
    assert all("time" in f for f in live) and all("time" not in f for f in flows if not f["live"])
    assert flows[-1]["type"] == "redemption"
    assert all(date.fromisoformat(f["pay_date"]) > date.fromisoformat(SETTLE) for f in live)
    assert [f["time"] for f in live] == sorted(f["time"] for f in live)


def test_batch():
    bad = {**TS, "bond_id": "BAD", "maturity_date": "2020-01-01"}
    body = {"term_sheets": [TS, bad],
            "market": {"valuation_date": "2024-06-03",
                       "quotes": [{"bond_id": "G1", "type": "yield", "value": 0.07}]}}
    r = client.post("/v1/batch", json=body)
    assert r.status_code == 200, r.text
    j = r.json()
    assert len(j["results"]) == 1 and j["results"][0]["bond_id"] == "G1"
    assert len(j["errors"]) == 1 and j["errors"][0]["bond_id"] == "BAD"
    assert "total_ms" in j["timings_ms"]


def test_conventions():
    j = client.get("/v1/conventions").json()
    assert "30/360" in j["day_counts"]
    assert "FOLLOWING" in j["business_day_conventions"]
    assert "IN_GSEC" in j["presets"] and j["presets"]["IN_GSEC"]["frequency"] == 2
    assert "WEEKENDS" in j["calendars"]


def test_index_html():
    r = client.get("/")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/html")
    assert "<html" in r.text
