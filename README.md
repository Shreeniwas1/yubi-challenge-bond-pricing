# Bond Pricing Engine: Yubi Engineering Campus Challenge, Problem 1

A deterministic, high-throughput engine for pricing fixed-rate bonds. It takes term sheets and market quotes and produces:
- clean and dirty price, accrued interest and yield to maturity
- Macaulay and modified duration, convexity, DV01 and yield elasticity
- Z-spread over a benchmark curve

It supports every common day-count convention, business calendars, short and long stub coupons, the end-of-month rule, step-up coupons, amortising principal, ex-coupon periods and callable bonds (yield-to-worst).

The results match **QuantLib to within 5e-14** (worst case over 2,000 random bonds, printed by the demo), and a property-based suite checks about 3,500 more on every test run. QuantLib is only a test oracle: the engine shares no code with it. [CI](.github/workflows/ci.yml) runs lint, the tests, a coverage gate and the timed one-command Docker run on every push.

## Run it (one command)

```bash
make run
# or, without make:
docker build -t bondengine . && docker run --rm bondengine
```

The run builds the image, prices the sample book (2,016 term sheets, 2,700+ quotes including deliberately bad rows), runs the benchmarks and runs the full test suite inside the container. A fresh clone with no Docker build cache took about 2 minutes on a laptop; once the image is built, a run takes about 25 seconds. The results are written to `out/results.csv` inside the container. Mount a volume to keep them: `docker run --rm -v "$PWD/out:/app/out" bondengine`.

| Task | Command |
|---|---|
| Price your own data | `docker run --rm -v "$PWD:/w" bondengine bondengine price --bonds /w/bonds.csv --market /w/market.json --out /w/results.csv` (add `--workers N`; batches of 20k+ quotes are split across cores) |
| Lint / coverage | `make lint`, `make cov` |
| Tests only | `make test` (or `docker run --rm bondengine pytest`) |
| Benchmarks | `make bench` |
| HTTP API + UI | `make serve`, then open http://localhost:8000 |
| Local development | `uv sync && uv run pytest && uv run bondengine demo` |

## Inputs

**Term sheets** go in `.json` (a list) or `.csv`. See `data/sample_bonds.csv`.

| Field | Meaning |
|---|---|
| `bond_id`, `issue_date`, `maturity_date`, `coupon_rate` | Required. Coupon is a decimal (`0.0726`). |
| `preset` | `IN_GSEC`, `IN_CORP`, `IN_TBILL`, `US_TSY`, `US_CORP`, `EUR_GOVT`, `UK_GILT`. Fills in the market conventions; any explicit field overrides it. |
| `frequency` | 1, 2, 4 or 12; `0` for zero coupon |
| `day_count` | `ACT/360`, `ACT/365F`, `ACT/ACT-ISDA`, `ACT/ACT-ICMA`, `30/360`, `30/360-US`, `30E/360` (common aliases accepted) |
| `calendar` | `WEEKENDS`, `NULL`, or any calendar defined in the market file's `holidays` |
| `accrual_convention`, `payment_convention` | `UNADJUSTED`, `FOLLOWING`, `MODIFIED_FOLLOWING`, `PRECEDING`, `MODIFIED_PRECEDING` |
| `end_of_month`, `first_coupon_date` | End-of-month roll rule; short or long first coupon |
| `settlement_days`, `face`, `redemption`, `yield_frequency` | Settlement lag (T+n business days), face value, redemption (% of face) and yield compounding |
| `step_coupons` | `[{"effective_from", "rate"}]` |
| `call_schedule` | `[{"date", "price"}]` on coupon dates; adds `yield_to_worst` and `workout_date` to the output |
| `ex_coupon_days`, `ex_coupon_business` | Ex-coupon period in calendar or business days (the `UK_GILT` preset uses 7 business days) |
| `amortization` | `[{"date", "percent_of_face"}]` (on coupon dates) |

**Market data** is JSON: a `valuation_date`; `quotes` of type `clean`, `dirty`, `yield` or `z_spread`, each with an optional `curve` and `settlement_date`; `curves` as zero rates by tenor (continuously compounded); and `holidays` per calendar. See `data/sample_market.json`.

**Output** is one row per quote with: settlement date, YTM, clean, dirty, accrued, Macaulay and modified duration, convexity, DV01, yield elasticity, next coupon date and Z-spread. Rejected inputs go to `results_errors.csv` with the stage and reason. A bad row never aborts the batch.

## Architecture

```
term sheet (JSON/CSV) ──► models.TermSheet (pydantic validation, presets)
                                │ to_bond()
                                ▼
                    instrument.Bond (immutable, hashable)
                                │ build_cashflows()          [cached per bond]
          calendar.py ─► schedule.py ─► coupons, redemptions, amortisation
          daycount.py ─┘                (reference periods for stubs)
                                │ live_flows(bond, settlement) [cached]
                                ▼
            pricing.py  scalar analytics: price<->yield, accrued, risk (math.fsum)
            engine.py   batch: flat CSR arrays -> vectorised Newton -> vectorised risk
            curve.py    zero curve, Z-spread
                                │
             cli.py (price / demo / bench / serve)     api.py (FastAPI + static UI)
```

| Module | Responsibility |
|---|---|
| `calendar.py` | Holiday calendars, business-day conventions, month arithmetic and the end-of-month rule |
| `daycount.py` | Seven day-count conventions, ICMA with notional periods for stubs; a pluggable registry |
| `schedule.py` | Backward coupon-date generation from maturity (no month-end drift), stubs, de-duplication |
| `instrument.py` | Term sheet to cash flows: step-ups, amortisation, redemption premium |
| `pricing.py` | Stepwise discount times, safeguarded Newton yield solver, duration, convexity, DV01 |
| `engine.py` | Batch pipeline with per-row error isolation; vectorised NumPy solver |
| `curve.py` | Linear zero curve with flat extrapolation; Z-spread solve |
| `models.py`, `io.py` | Validated input schemas, CSV/JSON loading, deterministic output (10 dp) |
| `api.py`, `static/` | REST endpoints (`/v1/analytics`, `/v1/cashflows`, `/v1/batch`, `/v1/conventions`) and a single-page UI |
| `sample.py` | Deterministic synthetic book covering every convention, plus adversarial rows |
| `bench.py` | Benchmarks: repeated trials with 95% confidence intervals, bootstrap percentile CIs, scaling, multi-core |
| `validation.py`, `reference.py` | Accuracy report: error distributions against the QuantLib oracle (dev dependency only) |

## Tests (`tests/`, 140 tests, about 50 s, 92% line coverage)

- **`test_parity_quantlib.py`**: Hypothesis generates random bonds across every day count, frequency, calendar, business-day convention, end-of-month rule and stub type. For each one it checks the coupon schedule, clean, dirty and accrued, duration, convexity and yield against QuantLib 1.38.
- **`test_invariants.py`**: properties that need no oracle:
  - clean + accrued = dirty
  - price is strictly decreasing and convex in yield
  - yield → price → yield round trip
  - DV01 and convexity match finite differences
  - accrued interest stays within the current coupon
  - Macaulay duration lies between 0 and maturity
  - results are bit-for-bit identical across runs
  - a par bond prices at par on coupon dates
  - pull to par
  - amortisation conserves principal
  - the vectorised solver matches the scalar one
  - batch results don't depend on quote order
  - Z-spread round trip
  - adversarial inputs are rejected
- **`test_stress.py`**: Hypothesis fuzzing of term sheets, quotes, market files, CSV and API bodies (none may crash the batch or return a 5xx; every input becomes exactly one result or one error); a 20,000-bond book; extreme bonds (100 years, ±200% yields, price 0.01); determinism under shuffling and duplication. It found four real bugs, now fixed, each with a regression test.
- **`test_daycount.py`**: published ISDA Act/Act examples, 30/360 variants and business-day conventions.
- **`test_api.py`**, **`test_io_sample.py`**: the API contract, CSV/JSON loading, deterministic sample generation, and isolation of bad rows.

See [SUBMISSION.md](SUBMISSION.md) for the design write-up, [docs/DEFENSE.md](docs/DEFENSE.md) for design rationale and a guide to making live changes, and [docs/AI_AUDIT.md](docs/AI_AUDIT.md) for the AI-assistance log.
