# AI Assistance Audit Log Notes

Running log of real bugs, edge-case flaws, or incorrect assumptions discovered during development and testing.

---

## Entry 1: Weekend/Holiday Payment-Date Collision on Unaligned Monthly Stubs
- **Component**: `src/schedule/generator.py` & `tests/test_batch_parity.py`
- **What happened**: Seeded fuzz testing (`FUZZ-27`, `FUZZ-329`) generated `MONTHLY` bonds with an arbitrary `first_coupon_date` 1–2 days before the next regular backward coupon date across a weekend (`2023-03-11` Sat vs `2023-03-13` Mon under `FOLLOWING`, and `2021-09-10` Fri vs `2021-09-11` Sat under `PRECEDING`). Business-day adjustment mapped both accrual boundaries to the exact same `payment_date`, triggering `ScheduleError: Non-increasing payment dates`.
- **Diagnosis**: The engine was correct. Raising `ScheduleError` when business-day adjustment collapses two distinct accrual dates onto one payment date enforces the strict-monotonicity invariant, and silently merging them would change the cash-flow count and accrued interest. The flawed part was the AI-generated fuzz generator, which assumed arbitrary first-coupon dates are realistic.
- **Fix**: Changed the fuzz stub generator to build genuine short/long first stubs aligned to the coupon roll cycle (matching real market issuance), and added an explicit test that degenerate colliding dates raise `ScheduleError`.

## Entry 2: Fractional-Logit Pseudo-R² Saturation Floor
- **Component**: `src/elasticity/demand.py`
- **What happened**: Running the order-book logit calibration on `data/sample_orders.csv` printed `pseudo_R^2 = 0.3118` even though the fitted curve was a near-exact match. The value was implausibly low for such a fit, which is how it surfaced.
- **Root cause & fix**: For fractional cumulative order-book shares y_i = Q_i / Q_max in (0, 1), the saturated Bernoulli log-likelihood l_sat = sum[y_i ln y_i + (1 - y_i) ln(1 - y_i)] is strictly negative rather than zero, so unnormalized McFadden 1 - l_fit/l_null cannot reach 1.0. Replaced it with GLM deviance R² = 1 - (l_sat - l_fit)/(l_sat - l_null), which equals 1.0 on exact logistic data, and added an assertion (`pseudo_r_squared > 0.999999`) in `tests/test_curve_and_elasticity.py`. The sample book now gives 0.9998.

## Entry 3: Unhandled `ValueError` on Malformed CSV Dates/Yields in CLI Loader
- **Component**: `src/cli/main.py` (`_load_bonds_csv`)
- **What happened**: Auditing CLI ingestion revealed that `date.fromisoformat` and `float()` on CSV `settlement_date` / `ytm` / `target_price` columns raised bare `ValueError` instead of `ValidationError`, and non-finite `ytm` (`nan`/`inf`) was not caught at CSV parse time.
- **Root cause & fix**: Wrapped CSV date and numeric parsing in row-numbered `ValidationError` handlers and added explicit `math.isfinite` checks so malformed rows fail cleanly with exit code `2` and no output file or NaN leakage.