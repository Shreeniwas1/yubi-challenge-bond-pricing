# Technical defence notes

A cheat-sheet for the live session: the questions most likely to come up, the short answer, and
where the code is.

## 1. The 60-second walkthrough
1. **Term sheet in.** `models.TermSheet` validates it with pydantic and expands presets, then produces an immutable `instrument.Bond`.
2. **Schedule.** `schedule.generate_schedule` rolls dates *backward from maturity* by whole tenors. That is the ICMA/ISDA market standard and avoids month-end drift.
3. **Cash flows.** `instrument.build_cashflows` creates coupons, amortisation and the redemption, each coupon with a *reference period*. The result is LRU-cached per bond.
4. **Per settlement.** `pricing.live_flows` keeps only flows paid after settlement and builds the *stepwise discount times*. Only the first step depends on settlement; the rest come from a per-bond table.
5. **Single bond.** `pricing.analytics`: Newton from a closed-form guess, then duration, convexity, DV01, elasticity, and YTW for callables.
6. **Batch.** `engine.price_batch` packs every live flow into flat CSR arrays, then runs a vectorised Newton, vectorised risk and vectorised Z-spread. `price_batch_parallel` shards by bond across processes.

## 2. Likely questions

**Why does your price match QuantLib to 1e-14 rather than "about the same"?**
Same conventions, implemented independently:
- the stepwise-time algorithm
- ICMA notional reference periods for stubs
- excluding flows paid on the settlement date
- the ex-coupon rule

Hypothesis generates about 3,500 random bonds per test run, and `bondengine demo` prints the error distribution: max about 5e-14, median about 1e-15.

**Why float64 and not Decimal?**
- Discounting needs `exp`/`log`, and Decimal has neither (it would need a series implementation) while being about 50× slower.
- The real precision risk is *convention* error. A wrong day count is a 1e-3 error; float rounding is 1e-15.
- Determinism comes from fixed operation order, `math.fsum` (exactly-rounded, order-independent) in the scalar path, sequential `np.bincount` sums in the batch path, and pinned builds. Output is rounded to 10 dp.
- If asked for exact money amounts: coupon *amounts* could be computed in Decimal at the cash-flow boundary, since they are rational, and discounting kept in float.

**Why can the vectorised Newton have no bracket?**
For positive cash flows, P(y) is strictly decreasing and convex.
- A tangent from the right of the root crosses zero to the *left* of the root, because the tangent lies under a convex curve.
- From the left, Newton increases monotonically to the root without overshoot.

So every row converges after at most one "crossing" step. The result is still verified: a row is accepted only if its residual is below 1e-9. Otherwise it falls back to the bracketed scalar solver, which raises if no yield exists.

**Why the closed-form initial guess?**
Treat the bond as a single zero-coupon flow S at its cash-weighted mean time T. Then y₀ = f((S/P)^{1/(fT)} − 1). This is exact for zeros and a few bp off for bullets, which roughly halves the iterations.

**Why CSR rather than a padded matrix?**
- Padding makes every row cost as much as the longest bond (a 40-year monthly bond has 480 flows). CSR work is proportional to the real flow count.
- Each iteration uses one `log1p` per bond and one `exp` per flow (`base**x` would be a `pow` per flow), with segment sums from `np.bincount`.
- Converged rows are dropped (`take`) from later iterations.

**What is the bottleneck at 10× scale?**
Cold schedule and cash-flow construction in pure Python, about 80% of a cold batch. Remedies, in order:
1. persist the packed flows per bond, invalidated only when the term sheet changes;
2. shard across processes (`price_batch_parallel`, already built);
3. port `schedule`/`daycount` to Rust/Numba, since they are pure functions with clean interfaces.

Memory is about 24 B per cash flow in packed form.

**Thread safety and concurrency?**
- Bonds are immutable and the engine keeps no request state, so it scales horizontally.
- The calendar registry is process-wide, so conflicting redefinitions are refused (`register_calendar`) rather than silently cross-contaminating requests.
- Parallel shards are keyed by `bond_id`, so each bond's cache lives in exactly one worker. Results are identical to the serial path; this is tested.

**What happens on bad input?**
Validation runs per row at the boundary (pydantic; non-finite numbers rejected). Every failure becomes a `{bond_id, stage, error}` record and the batch continues. A Hypothesis stress test checks conservation: every input ends up as exactly one result row or one error.

**Did the stress testing find anything?**
Yes, four bugs, all fixed and each pinned by a regression test:
1. A huge `settlement_days` overflowed date arithmetic: an `OverflowError`, so HTTP 500. It is now bounded to 0..30, and the API maps `ArithmeticError` to 422.
2. A non-string `day_count` raised `AttributeError` inside a pydantic validator, which pydantic doesn't wrap: HTTP 500.
3. An empty curve aborted the whole batch.
4. A holiday calendar that conflicted with an existing one aborted the batch. It now fails only the quotes on that calendar; pricing them on the other definition would be silently wrong.

**Where did AI get it wrong?**
See `docs/AI_AUDIT.md`. The headline case: the schedule end-of-month logic was "recalled" from QuantLib and was wrong. Differential property testing caught it in seconds, and reading the real source fixed it.

## 3. Live change playbook

| Ask | Where | How long |
|---|---|---|
| New day count (e.g. ACT/365L, BUS/252) | `daycount.py`: add an enum member and a function, then `register_day_count` | 5 min |
| New holiday calendar | market file `holidays: {NAME: [...]}`, or `register_calendar` | 0 min |
| Ex-coupon / record date | already supported: `ex_coupon_days`, `ex_coupon_business` | done |
| Callable: yield-to-call or worst | already supported: `call_schedule` → `yield_to_worst`, `workout_date` | done |
| Put / sinking fund / step-up | amortisation and step-ups exist; a put is a call where the *holder* picks the *highest* yield (flip `min` to `max` in `yield_to_worst`) | 10 min |
| Floating-rate note | `instrument.build_cashflows`: coupon = (projected forward from `curve` + spread) × yf; the pricer is unchanged because it only sees amounts and times | 30 min |
| Simple-yield convention in the last coupon period (US street) | `pricing._pv_d1`: when one flow is left, use 1/(1 + y·t) instead of compounding | 10 min |
| Next-to-last date / forward generation | `schedule.py`: mirror the backward loop from the effective date | 20 min |
| Different yield compounding | `yield_frequency` on the term sheet (already supported) | 0 min |
| Price per 100 vs per face | `LiveFlows.scale` is the single place | 1 min |

## 4. Numbers to remember (Docker, single thread unless noted)
- Accuracy against QuantLib: max error about 5e-14 across every metric (2,000 random bonds).
- Batch repricing about 2.2M prices/s. Batch yield solve about 200k/s, with errors around 1e-15.
- Single bond, warm: p50 about 28 µs. Cold, including schedule build: p50 about 150 µs.
- 100+ tests, 92% line coverage, CI on every push, one-command run in under 3 minutes.
