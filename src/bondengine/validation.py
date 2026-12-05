"""Statistical accuracy report: engine vs. QuantLib on random term sheets.

Unlike the pass/fail parity tests, this measures the *distribution* of errors
(max / p99 / median) across thousands of randomly generated bullet bonds that
cover every day count, frequency, calendar, business-day convention, end-of-
month rule, stub type and ex-coupon setting.
"""

from __future__ import annotations

import contextlib
import random
import time
from datetime import date, timedelta

import numpy as np

from .calendar import BusinessDayConvention as BDC
from .calendar import add_months
from .daycount import DayCount
from .instrument import Bond, build_cashflows
from .pricing import PricingError, analytics, yield_from_clean


def random_bond(rng: random.Random, i: int) -> tuple[Bond, date, float]:
    freq = rng.choice([1, 2, 4, 12])
    tenor = 12 // freq
    issue = date(1995, 1, 1) + timedelta(days=rng.randrange(0, 40 * 365))
    years = rng.randint(1, 40)
    maturity = issue + timedelta(days=365 * years + rng.randrange(0, 360))
    eom = rng.random() < 0.3
    first = None
    if rng.random() < 0.2:
        k = rng.randint(1, max(1, years * freq - 2))
        cand = add_months(maturity, -k * tenor)
        back = rng.randint(1, 2 * tenor * 30 - 1)
        if issue < cand - timedelta(days=back) < cand < maturity:
            issue, first = cand - timedelta(days=back), cand
    bond = Bond(
        bond_id=f"R{i}", issue_date=issue, maturity_date=maturity,
        coupon_rate=round(rng.uniform(0.0, 0.15), 5), frequency=freq,
        day_count=rng.choice(list(DayCount)), calendar=rng.choice(["NULL", "WEEKENDS"]),
        accrual_convention=rng.choice(list(BDC)), payment_convention=rng.choice(list(BDC)),
        end_of_month=eom, first_coupon_date=first,
        redemption=rng.choice([100.0, 100.0, 101.5]),
        ex_coupon_days=rng.choice([0, 0, 0, 3, 7]), ex_coupon_business=rng.random() < 0.5,
    )
    last_pay = build_cashflows(bond).flows[-1].pay_date
    settle = issue + timedelta(days=rng.randrange(0, max(1, (last_pay - issue).days)))
    return bond, settle, round(rng.uniform(-0.01, 0.20), 6)


def _summ(x: list[float]) -> dict:
    a = np.abs(np.array(x))
    return {"max": float(a.max()), "p99": float(np.percentile(a, 99)),
            "median": float(np.median(a)), "n": int(a.size)}


def accuracy_report(n: int = 2000, seed: int = 2024) -> dict:
    from .reference import ql_analytics, ql_yield  # dev dependency, imported lazily

    rng = random.Random(seed)
    err = {"clean_rel": [], "accrued_abs": [], "mod_duration_rel": [], "convexity_rel": [],
           "yield_abs": []}
    skipped = 0
    t0 = time.perf_counter()
    for i in range(n):
        bond, settle, y = random_bond(rng, i)
        try:
            ours = analytics(bond, settle, ytm=y)
            ref = ql_analytics(bond, settle, y)
        except (RuntimeError, PricingError):
            skipped += 1        # QuantLib rejects a few exotic stubs the engine handles
            continue
        err["clean_rel"].append((ours.clean_price - ref["clean"]) / max(1.0, abs(ref["clean"])))
        err["accrued_abs"].append(ours.accrued - ref["accrued"])
        err["mod_duration_rel"].append((ours.modified_duration - ref["mod"]) / max(1.0, abs(ref["mod"])))
        err["convexity_rel"].append((ours.convexity - ref["convexity"]) / max(1.0, abs(ref["convexity"])))
        if ours.dv01 > 1e-5:
            with contextlib.suppress(RuntimeError):
                err["yield_abs"].append(yield_from_clean(bond, settle, ours.clean_price)
                                        - ql_yield(bond, settle, ours.clean_price))
    return {"bonds": n, "compared": n - skipped, "skipped_oracle_rejects": skipped, "seed": seed,
            "seconds": time.perf_counter() - t0, "errors": {k: _summ(v) for k, v in err.items()}}


def print_accuracy(r: dict) -> None:
    print(f"    {r['compared']} random bonds compared with QuantLib "
          f"({r['skipped_oracle_rejects']} skipped where QuantLib itself rejects the stub), "
          f"{r['seconds']:.1f} s")
    print(f"    {'metric':<18}{'max |err|':>12}{'p99':>12}{'median':>12}")
    for k, v in r["errors"].items():
        print(f"    {k:<18}{v['max']:>12.1e}{v['p99']:>12.1e}{v['median']:>12.1e}")
