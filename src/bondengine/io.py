"""File loading/writing helpers (JSON and CSV).

Loaders never raise for a single bad row: unparseable cells are left as raw
strings so pydantic reports the problem per row in :func:`parse_term_sheets`.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

from .models import MarketData

_INT_FIELDS = ("frequency", "settlement_days", "yield_frequency")
_FLOAT_FIELDS = ("coupon_rate", "face", "redemption")
_JSON_FIELDS = ("step_coupons", "amortization")
_TRUE = {"true", "1", "yes", "y", "t"}
_FALSE = {"false", "0", "no", "n", "f"}


def _parse_bool(s: str) -> Any:
    k = s.strip().lower()
    if k in _TRUE:
        return True
    if k in _FALSE:
        return False
    return s


def _parse_int(s: str) -> Any:
    try:
        return int(s)
    except ValueError:
        try:
            f = float(s)
        except ValueError:
            return s
        return int(f) if f.is_integer() else f


def _parse_float(s: str) -> Any:
    try:
        return float(s)
    except ValueError:
        return s


def _parse_json(s: str) -> Any:
    try:
        return json.loads(s)
    except ValueError:
        return s


def _csv_row(row: dict[str, str | None]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, raw in row.items():
        if key is None:                      # surplus cells beyond the header
            continue
        key = key.strip()
        if raw is None:
            continue
        val = raw.strip()
        if val == "":
            continue
        if key == "end_of_month":
            out[key] = _parse_bool(val)
        elif key in _INT_FIELDS:
            out[key] = _parse_int(val)
        elif key in _FLOAT_FIELDS:
            out[key] = _parse_float(val)
        elif key in _JSON_FIELDS:
            out[key] = _parse_json(val)
        else:
            out[key] = val
    return out


def load_term_sheets(path: str | Path) -> list[dict]:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".json":
        with p.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if isinstance(data, dict):
            data = data.get("bonds", [])
        if not isinstance(data, list):
            raise ValueError(f"{p}: expected a list of bonds or an object with a 'bonds' list")
        return data
    if suffix == ".csv":
        with p.open("r", encoding="utf-8-sig", newline="") as fh:
            return [_csv_row(r) for r in csv.DictReader(fh)]
    raise ValueError(f"{p}: unsupported term sheet format {suffix!r} (use .json or .csv)")


def load_market(path: str | Path) -> MarketData:
    with Path(path).open("r", encoding="utf-8") as fh:
        return MarketData.model_validate(json.load(fh))


def _round(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 10)
    if isinstance(v, dict):
        return {k: _round(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(x) for x in v]
    return v


def _columns(rows: list[dict]) -> list[str]:
    if not rows:
        return []
    cols = list(rows[0].keys())
    seen = set(cols)
    extra = sorted({k for r in rows for k in r} - seen)
    return cols + extra


def _write_csv(rows: list[dict], path: Path) -> None:
    cols = _columns(rows)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for r in rows:
            w.writerow(["" if r.get(c) is None else r.get(c) for c in cols])


def write_results(rows: list[dict], errors: list[dict], out_path: str | Path) -> None:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = [_round(r) for r in rows]
    errors = [_round(e) for e in errors]
    suffix = out.suffix.lower()
    if suffix == ".csv":
        _write_csv(rows, out)
        if errors:
            _write_csv(errors, out.with_name(f"{out.stem}_errors.csv"))
    elif suffix == ".json":
        with out.open("w", encoding="utf-8") as fh:
            json.dump({"results": rows, "errors": errors}, fh, indent=2)
    else:
        raise ValueError(f"{out}: unsupported output format {suffix!r} (use .csv or .json)")
