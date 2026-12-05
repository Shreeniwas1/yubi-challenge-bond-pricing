# AI assistance audit log (working notes)

Tools: Claude Code (Claude Opus 5.5 as lead engineer; Claude Sonnet 5.5 subagents for boilerplate:
sample-data generator, FastAPI/UI layer).

## 1. Schedule end-of-month adjustment recalled incorrectly
* **What the AI produced:** a "port" of QuantLib's backward schedule generator, written from memory, that
  moved the *issue date* and the maturity to month end when the end-of-month rule applied.
* **How it was caught:** the Hypothesis parity test `test_schedule_matches_quantlib` produced a minimal
  counter-example within seconds (issue 2000-01-01, maturity 2000-12-31, EOM=True): the engine's first
  accrual date became 2000-01-31.
* **Diagnosis:** read the actual QuantLib v1.38 `schedule.cpp`. Only *interim* roll dates are sent to month end;
  the effective date takes the accrual convention and the maturity its termination convention.
* **Fix:** rewrote the adjustment block to match the source; the parity suite then passed.
* **Lesson:** a model's recollection of library internals is a hypothesis, not a spec. Property-based
  differential testing against an independent oracle is what turns it into verified behaviour.

## 2. Stub reference period ignored the end-of-month rule
* **What the AI produced:** the notional reference period for an irregular first coupon was computed as
  `adjust(first_coupon - tenor)`, without the end-of-month rule.
* **Symptom:** a long first coupon (issue 2024-01-10, first coupon 2024-09-30, EOM) had accrued interest that
  differed from QuantLib by 0.0013 per 100. Every regular bond matched to 1e-14, which narrowed it down
  to stubs.
* **Fix:** `Calendar.advance_months` now applies the EOM rule, staying on the calendar month end for
  UNADJUSTED accrual even when that day is a holiday (31 Mar 2024 is a Sunday).

## 3. Hand-written "known values" in tests were wrong
* **What the AI produced:** expected values for 30/360 Bond Basis and 30/360 US from 29 Feb 2024 to 31 Mar 2024,
  given as 31 and 30 days.
* **Symptom:** the engine returned 32 and 31, and the test failed.
* **Diagnosis:** in Bond Basis the day-31 rule only applies when the start day is 30 or later, and 29 Feb is
  not. In the US variant the end-of-February rule only rewrites the end date when both dates are the last day
  of February. QuantLib returns 32, 31 and 31, the same as the engine. The test was wrong, not the code.
* **Lesson:** expected values typed in by hand (by a person or an AI) need an independent source too.
  Every hard-coded constant in the suite is now either from a published ISDA example or cross-checked
  against QuantLib.
