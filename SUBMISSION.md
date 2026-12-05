**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Shreeniwas Bondge
**Institution & Roll Identifier:** VIT-AP University | 23BCE7176
**GitHub Repository Link:** https://github.com/Shreeniwas1/yubi-challenge-bond-pricing
**Target Commit Hash:** 3516c3e9085a593bc420785448ec79b5646d4bf9

## 1. Problem Definition
From a term sheet and a quote (clean or dirty price, yield, or Z-spread), produce exact, reproducible prices and risk measures. The hard part is conventions, not discounting: day counts, calendars, stubs and month-end rolls differ by market, and one mistake moves the price.

## 2. Solution Approach
1. The user supplies term sheets (CSV/JSON, with presets such as `IN_GSEC`) and market data (quotes, curves, holidays).
2. Validation runs per row, so bad rows are reported without aborting the batch.
3. Schedules and cash flows are built once per bond and cached.
4. Every quote yields: YTM, clean/dirty price, accrued interest, duration, convexity, DV01, elasticity and Z-spread.
5. The engine is available through a CLI, a REST API and a UI.

**Trade-offs**
- QuantLib's conventions serve as the specification, with no shared code, so an independent oracle can check correctness.
- float64 with `math.fsum` rather than `Decimal`. `Decimal` has no `exp`/`pow` and is about 50× slower. Determinism comes from fixed operation order, exactly-rounded sums, pinned builds and 10-dp output.
- "Price elasticity" means price sensitivity to yield: duration, convexity, and elasticity = −D_mod·y. A demand model would need volume data.

## 3. User Interface
`make serve` opens a form for a term sheet. It shows analytics, cash flows and a price-yield curve.

## 4. System Architecture & Technical Approach
**Formulation.** P(y) = 100/N · Σ CFₖ(1+y/f)^(−f·tₖ). Each tₖ is built up period by period using the bond's day count and that coupon's reference period (ICMA uses notional periods for stubs). For regular coupons this equals the street formula Σ CF/(1+y/f)^(k+w).

**Schedules** are rolled backward from maturity by whole tenors, never cumulatively, so dates cannot drift.

**Solver.** P is strictly decreasing and convex in y. A Newton step from the right of the root lands to its left; from the left it converges monotonically. So vectorised Newton converges for every bond, with bracketed bisection as a fallback.

**Batch layout.** Live flows are packed into flat CSR arrays, so work is proportional to the actual number of flows; padding would charge every row for the longest bond. Each iteration uses one `log1p` per bond and one `exp` per flow, sums with `np.bincount`, and drops rows that have converged. LRU caches keyed by the immutable `Bond` hold schedules and flows.

## 5. Invariants, Concurrency & Edge Conditions
**Guarantees, enforced by 91 tests:**
- Matches QuantLib to about 1e-12 on around 3,500 random bonds per run, across all day counts, frequencies, calendars, business-day conventions, EOM rules and stubs.
- clean + accrued = dirty; price strictly decreasing and convex in yield; yield→price round trip to 1e-12.
- A par bond is at par on coupon dates; zero-coupon duration equals maturity; pull to par.
- Output is bit-identical across runs and independent of quote order; vectorised results equal scalar.

**Edge cases:**
- leap-day and month-end maturities; settlement on a coupon date
- holiday-adjusted payments, step-ups, amortisation
- NaN or negative prices, matured bonds, settlement before issue
- zero-day 30/360 accruals; stubs paid past their reference period (QuantLib rejects these)

## 6. Empirical Benchmarks
Measured in Docker (python 3.12.11, numpy 2.2.6, x86_64, single thread) on 3,000 synthetic bonds:

| Metric | Result |
|---|---|
| Vectorised repricing | 2.27M prices/s (28× scalar) |
| Vectorised yield solve | 204k yields/s, max error 1.9e-15, all converged |
| Single bond, warm (price→yield + risk) | p50 28 µs, p99 218 µs |
| Single bond, cold (including schedule build) | p50 148 µs, p99 1.3 ms |
| 2,700-quote book, end to end | 0.64 s |

Reproduce with `bondengine bench`.

## 7. Trade-Off Analysis & Scalability Limits
- Caches trade memory (about 24 B per flow) for speed; Python/NumPy trades peak speed for auditability.
- **Bottleneck at 10×:** building schedules and cash flows in pure Python is about 80% of batch time.
- **Remedies:**
  - persist packed flows per bond, invalidated only when the term sheet changes
  - port schedule generation and day counts to Rust/Numba
  - shard bonds across stateless workers
- Holiday calendars are process-global and would need per-tenant namespacing.

## 8. AI Assistance Audit Log
**Tools:** Claude Code, with Opus 5.5 for design and core maths and Sonnet 5.5 subagents for boilerplate (sample generator, API/UI).

**Flaw found:** the AI ported QuantLib's schedule generator from memory and invented an end-of-month step that moved the *issue date* to month end. The Hypothesis parity test shrank this to a minimal counter-example (issue 2000-01-01, maturity 2000-12-31, EOM).

**Fix:** QuantLib's actual source only moves *interim* roll dates to month end. I rewrote that block and the parity suite passed.

Two more cases are in `docs/AI_AUDIT.md`.
