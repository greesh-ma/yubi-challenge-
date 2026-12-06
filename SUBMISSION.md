Submission Header: Problem 1 – High-Precision Bond Pricing Engine

Candidate Name: Gorle Greeshma

Institution & Roll Identifier: VIT AP University | 23BCE9908

GitHub Repository Link: https://github.com/greesh-ma/yubi-challenge-

Target Commit Hash: 83a9e7801f5c8453700f3f293fed0449def5e4a4

## 1. Problem Definition
A deterministic, high-throughput engine that turns term sheets and market data into clean/dirty prices, yields and risk, honoring day-counts, holiday-adjusted schedules, accrued interest and settlement lag, and modelling price elasticity of demand.

## 2. Solution Approach with Use Case
1. A desk supplies term sheets (CSV), holiday calendar, zero curve and order-book bids.
2. Rows are validated; bad rows fail with a clear error (exit code 2), never NaN/inf.
3. `price` builds the schedule backward from maturity and returns clean, dirty and accrued prices.
4. `yield` inverts price to YTM; `risk` returns duration, convexity, DV01.
5. `elasticity` fits demand to the order book and proposes an issuance price.
6. Large portfolios use a chunked NumPy path.
7. The optional web UI prices a single bond interactively.

Trade-offs: Decimal reference plus float64 fast path (exactness vs speed); own Newton/Brent instead of SciPy (fewer dependencies); standard-library web UI (no new dependencies).

## 3. User Interface Design
CLI: `python -m src.cli` with `price`, `yield`, `risk`, `elasticity`, `bench`, `pipeline` (Docker default). Optional web UI: `python -m src.web` (standard library only), a thin layer over the same engine functions. The graded run does not depend on it.

## 4. System Architecture & Technical Approach
- PV: P_dirty = Σ CF_k·DF(t_k); P_clean = P_dirty − AI; AI = F·c·α(d_prev, d_settle); DF = (1+y/m)^(−m·t); final-period bonds use simple interest.
- YTM: Newton with analytic derivative, Brent fallback (tol 1e-12): fast convergence plus guaranteed bracketing.
- Risk: D_mod = −(1/P)dP/dy, C = (1/P)d²P/dy², DV01 = −dP/dy·1e-4; analytic, checked by finite differences.
- Elasticity: e = ∂lnQ/∂lnP. Log-log OLS (with standard error) for isoelastic demand; logit order-book fit with fixed Q_max by damped Newton. Yield semi-elasticity = −e·D_mod. Revenue R = P·min(Q, Q_issue) is evaluated at the clearing kink and the interior e = −1 optimum; the binding one is reported.
- Structures: integer dates and Decimal for schedules; float64 paths convert from the same schedules. Padded structure-of-arrays NumPy matrices in 50k-bond chunks: regular array math vectorizes well, chunking caps memory.

## 5. Invariants, Concurrency & Edge Conditions
Tests check: par pricing; clean + accrued = dirty; 0 ≤ AI ≤ coupon; price falls as yield rises; convexity > 0; pull-to-par; zero-coupon closed form; YTM round trip < 1e-10; analytic vs finite-difference risk; byte-identical repeat runs; web handler rejects bad input.
Edge cases: negative/zero/extreme yields; 30+ year tenors; stubs; Feb 28/29; month-ends; holiday settlement; colliding payment dates; malformed CSV.
Limitation: Decimal parity shares schedule code with the float path, so it validates discounting arithmetic only; day counts and schedules are checked against hand-verified ISDA/ICMA cases. Functions are pure; the only shared state is `lru_cache`.

## 6. Empirical Benchmarks & Performance Metrics
Environment: Docker python:3.12.4-slim on Apple Silicon (Linux aarch64, 11 cores), Python 3.12.4, NumPy 1.26.4, 50k chunks, single process. Not run on x86.
- Tiled (1,000 unique bonds → 1M pricings, 5 trials): 1,828,012 ± 36,719 bonds/s.
- 1M unique bonds (seeded RNG; seed 314159; issue 2020–2023, tenor 0.5–12y; settlement uniform within life; coupon 1–12% (0 if zero-coupon); frequency {annual, semi, quarterly, monthly, zero}; all 7 day-counts; Modified Following, no holiday calendar; face 100; yield 0.5–15%): pricing-only 1,542,253 bonds/s (0.648 s); end-to-end 4,519 bonds/s (221.3 s), 99.7% schedule generation. Peak RSS 1.12 GiB.
- Scalar latency p50/p95/p99: warm cache 8.9/53.4/88.2 µs; cold (with schedule) 75.0/626.6/808.3 µs. Batch is 27.8× faster than warm scalar.
- Decimal parity: max relative error 4.3e-16.

## 7. Trade-Off Analysis & Scalability Limits
- Float64 vs Decimal: ~1e-16 drift for batch speed. Caching helps repeated bonds only.
- Bottleneck at 10× (10M unique bonds): schedule construction, ~37 minutes single-threaded versus ~6.5 s pricing. Remediation: multiprocessing across chunks, tenor-bucketed schedule templates, or a Rust/Cython core.

## 8. AI Assistance Audit Log
Tools: Antigravity (Gemini 4 Hydrogen High) for code; Claude (Anthropic) for planning and review.
1. Fractional-logit R². **AI error:** it used McFadden R² (1 − ℓ_fit/ℓ_null) on fractional order-book shares. **Diagnosis:** it printed 0.3118 despite a near-exact curve; for y = Q/Q_max in (0,1) the saturated log-likelihood is negative, not zero, so R² cannot reach 1. **Fix:** deviance R² = 1 − (ℓ_sat − ℓ_fit)/(ℓ_sat − ℓ_null); a test asserts > 0.999999; sample now 0.9998.
2. Unrealistic fuzz inputs. **AI error:** its generator assumed any first-coupon date is valid. **Diagnosis:** FUZZ-27 and FUZZ-329 raised `ScheduleError`: under FOLLOWING, Sat 2023-03-11 and Mon 2023-03-13 both adjust to 2023-03-13. The engine was right to reject it (payment dates must strictly increase). **Fix:** roll-aligned stubs in the generator, plus a test that collisions raise `ScheduleError`.
3. CSV parsing: bare `ValueError`s and non-finite yields escaped the loader; now row-numbered `ValidationError` with `isfinite` checks.