**Submission Header:** Problem 1 – High-Precision Bond Pricing Engine
**Candidate Name:** Shreeniwas Bondge
**Institution & Roll Identifier:** VIT-AP University | 23BCE7176
**GitHub Repository Link:** https://github.com/Shreeniwas1/yubi-challenge-bond-pricing
**Target Commit Hash:** eba52a297f561aedd1ec5b813ab41a8278522ff8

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
**Guarantees, enforced by 100+ tests (92% coverage, CI on every push):**
- Matches QuantLib on about 3,500 random bonds per run across all conventions, stubs and ex-coupon rules. The demo reports the worst error over 2,000 more: 4.7e-14.
- clean + accrued = dirty; price strictly decreasing and convex; yield→price round trip to 1e-12; yield-to-call equals a bullet bond maturing on the call date.
- Fuzzed term sheets, quotes, CSV and API bodies never crash or return a 5xx. Every input becomes exactly one result or one error.
- Output is bit-identical across runs, independent of quote order, and identical serial vs multi-core.

**Edge cases:** leap-day/month-end maturities, settlement on coupon and ex-coupon dates, step-ups, amortisation, calls, NaN/negative prices, matured bonds, 100-year bonds, ±200% yields, and stubs paid past their reference period (QuantLib rejects them).

## 6. Empirical Benchmarks
Measured in Docker (python 3.12.11, numpy 2.2.6, x86_64, 6 vCPU); means of repeated trials with 95% CIs:

| Metric | Result |
|---|---|
| Vectorised repricing | 3.4M prices/s ±5% (43× scalar) |
| Vectorised yield solve | 254k yields/s ±7%, max error 1.9e-15 |
| Single bond, warm | p50 30 µs [28.7, 31.2] |
| Single bond, cold | p50 196 µs [190, 202] |
| 40k-quote cold batch | 10.7 s → 3.8 s on 6 workers (2.8×) |

`bondengine bench` reproduces these.

## 7. Trade-Off Analysis & Scalability Limits
- Caches trade memory (about 24 B per flow) for speed.
- **Bottleneck at 10×:** cold schedule construction in pure Python, about 80% of batch time. Process sharding (built) scales sub-linearly because of pickling.
- **Remedies:** persist packed flows per bond; port schedule generation and day counts to Rust/Numba; shard across stateless workers.
- Holiday calendars are process-global, and conflicting redefinitions are refused.

## 8. AI Assistance Audit Log
**Tools:** Claude Code, with Opus 5.5 for design and core maths and Sonnet 5.5 subagents for boilerplate (sample generator, API/UI).

**Flaw found:** the AI ported QuantLib's schedule generator from memory and invented an end-of-month step that moved the *issue date* to month end. The Hypothesis parity test shrank this to a minimal counter-example (issue 2000-01-01, maturity 2000-12-31, EOM).

**Fix:** QuantLib's actual source only moves *interim* roll dates to month end. I rewrote that block and the parity suite passed.

Two more cases are in `docs/AI_AUDIT.md`.
