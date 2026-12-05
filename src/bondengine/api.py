"""HTTP API (FastAPI). Handlers are thin; all logic lives in the engine."""

from __future__ import annotations

from datetime import date
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, ConfigDict

from . import __version__
from .calendar import _REGISTRY, BusinessDayConvention
from .daycount import DayCount
from .engine import parse_term_sheets, price_batch
from .instrument import build_cashflows
from .models import PRESETS, MarketData, TermSheet
from .pricing import analytics, live_flows

MAX_QUOTES = 100_000
STATIC_DIR = Path(__file__).parent / "static"

app = FastAPI(title="bondengine", version=__version__)


@app.exception_handler(ValueError)
async def _value_error(_request, exc: ValueError) -> JSONResponse:  # includes PricingError
    return JSONResponse({"detail": str(exc)}, status_code=422)


@app.exception_handler(ArithmeticError)
async def _arithmetic_error(_request, exc: ArithmeticError) -> JSONResponse:
    # Defence in depth: dates/yields pushed beyond representable ranges by
    # extreme inputs are a client error, never a 500.
    return JSONResponse({"detail": f"input out of range: {exc}"}, status_code=422)


class AnalyticsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheet
    settlement_date: date | None = None
    trade_date: date | None = None
    ytm: float | None = None
    clean: float | None = None
    dirty: float | None = None


class CashflowsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheet: TermSheet
    settlement_date: date | None = None
    trade_date: date | None = None


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    term_sheets: list[dict]
    market: MarketData


def _settlement(bond, settlement_date, trade_date) -> date:
    return settlement_date or bond.settlement_date(trade_date or date.today())


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "version": __version__}


@app.post("/v1/analytics")
def v1_analytics(req: AnalyticsRequest) -> dict:
    bond = req.term_sheet.to_bond()
    settle = _settlement(bond, req.settlement_date, req.trade_date)
    return analytics(bond, settle, ytm=req.ytm, clean=req.clean, dirty=req.dirty).as_dict()


@app.post("/v1/cashflows")
def v1_cashflows(req: CashflowsRequest) -> list[dict]:
    bond = req.term_sheet.to_bond()
    settle = _settlement(bond, req.settlement_date, req.trade_date)
    flows = build_cashflows(bond).flows
    try:
        times = iter(live_flows(bond, settle).times)
    except ValueError:      # matured / before issue: still list the flows, none live
        times = iter(())
    out = []
    for cf in flows:
        live = cf.pay_date > settle
        iso = lambda d: d.isoformat() if d else None
        out.append({
            "pay_date": cf.pay_date.isoformat(),
            "amount": cf.amount,
            "type": "coupon" if cf.is_coupon else "redemption",
            "accrual_start": iso(cf.accrual_start),
            "accrual_end": iso(cf.accrual_end),
            "ref_start": iso(cf.ref_start),
            "ref_end": iso(cf.ref_end),
            "rate": cf.rate,
            "nominal": cf.nominal,
            "live": live,
            **({"time": next(times, None)} if live else {}),
        })
    return out


@app.post("/v1/batch")
def v1_batch(req: BatchRequest) -> JSONResponse:
    if len(req.market.quotes) > MAX_QUOTES:
        raise ValueError(f"too many quotes: {len(req.market.quotes)} > {MAX_QUOTES}")
    bonds, ts_errors = parse_term_sheets(req.term_sheets)
    res = price_batch(bonds, req.market)
    return JSONResponse({"results": res.rows, "errors": ts_errors + res.errors,
                         "timings_ms": res.timings_ms})


@app.get("/v1/conventions")
def v1_conventions() -> dict:
    return {
        "day_counts": [d.value for d in DayCount],
        "business_day_conventions": [b.value for b in BusinessDayConvention],
        "presets": PRESETS,
        "calendars": sorted(_REGISTRY),
        "frequencies": [0, 1, 2, 4, 12],
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html", media_type="text/html")
