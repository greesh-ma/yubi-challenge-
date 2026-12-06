# Problem 1 – High-Precision Bond Pricing Engine

A deterministic, high-throughput bond pricing engine for the Yubi Engineering Campus Challenge. It validates term sheets, supports 7 day-count conventions and holiday-adjusted cash-flow schedules, prices bonds from a yield or a discount curve (clean, dirty and accrued), solves price to yield, computes duration, convexity and DV01, and models price elasticity of demand with an issuance price optimizer. A Decimal reference pricer and 88 automated tests back the results. It has a CLI and an optional web UI.

## Quick Start (One-Command Execution)

Requires only Docker (Docker Desktop must be running). Run from the repository root:

```bash
docker build -t yubi-bond . && docker run --rm yubi-bond
```

This builds the pinned Python `3.12.4-slim` image and runs the complete end-to-end sample pipeline (pricing, curve valuation, YTM round-trip solving, risk sensitivities, price-elasticity & issuance optimization, and the tiled 1M benchmark). It finishes in about 30 seconds with exit code `0`.

> **Windows PowerShell 5.1:** it does not support `&&`. Use `;` instead:
> `docker build -t yubi-bond . ; docker run --rm yubi-bond`

---

## Other Commands

| Purpose | Command |
| :--- | :--- |
| Run tests | `docker run --rm yubi-bond pytest -q` |
| Lint | `docker run --rm yubi-bond sh -c "ruff check src tests && ruff format --check src tests"` |
| Full benchmark (about 4 minutes, includes 1M unique bonds) | `docker run --rm yubi-bond python -m src.cli bench` |
| Optional web UI | `docker run --rm -p 8000:8000 yubi-bond python -m src.web`, then open http://localhost:8000 |

If `make` is installed, `make run`, `make test`, `make bench` and `make lint` run the same commands.

### Direct CLI examples
```bash
docker run --rm -v "$(pwd)":/work -w /work yubi-bond python -m src.cli price --input data/sample_bonds.csv --output out_prices.csv
docker run --rm -v "$(pwd)":/work -w /work yubi-bond python -m src.cli yield --input data/sample_bonds.csv --output out_yields.csv
docker run --rm -v "$(pwd)":/work -w /work yubi-bond python -m src.cli risk  --input data/sample_bonds.csv --output out_risk.csv
docker run --rm yubi-bond python -m src.cli elasticity --orders data/sample_orders.csv --bond data/sample_bonds.csv
```
(In PowerShell, replace `$(pwd)` with `${PWD}`.)

---

## Optional Web UI

A minimal web interface built on the Python standard library (no extra dependencies). It calls the same engine functions as the CLI. The graded one-command run does not depend on it.

```bash
docker run --rm -p 8000:8000 yubi-bond python -m src.web
```
Then open http://localhost:8000. Stop the server with `Ctrl+C`.

## Run Without Docker (optional)

Requires Python 3.12.

```bash
python -m venv .venv
# Windows: .\.venv\Scripts\Activate.ps1      macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.cli pipeline
python -m src.web
```

---

## Architecture & Data Flow

```text
  +-------------------------------------------------------------------+
  |  Inputs: sample_bonds.csv | sample_holidays.json | sample_curves  |
  |          sample_orders.csv                                        |
  +---------------------------------+---------------------------------+
                                    |
                                    v
  +-------------------------------------------------------------------+
  | src/termsheet  : Immutable TermSheet & strict field/date checks   |
  +---------------------------------+---------------------------------+
                                    |
                                    v
  +-------------------------------------------------------------------+
  | src/daycount   : 7 ISDA/ICMA conventions (memoized pure funcs)    |
  | src/schedule   : Data-driven HolidayCalendar, BDC, backward gen   |
  +-----------------+---------------------------------+---------------+
                    |                                 |
                    v                                 v
  +---------------------------------+ +-------------------------------+
  | Scalar Reference & Analytics    | | Chunked Vectorized Batch      |
  | - src/pricing/decimal_pricer.py | | - src/batch/engine.py         |
  |   (28-digit Decimal gold std)   | |   (SoA float64, 50k chunks,   |
  | - src/pricing/scalar_pricer.py  | |    log1p/exp kernel)          |
  | - src/pricing/solver.py         | | - src/batch/benchmark.py      |
  |   (Newton-Raphson + Brent)      | +---------------+---------------+
  | - src/pricing/risk.py           |                 |
  | - src/curve/discount_curve.py   |                 |
  +-----------------+---------------+                 |
                    |                                 |
                    +----------------+----------------+
                                     v
  +-------------------------------------------------------------------+
  | src/elasticity : Log-log OLS, Logit order book (fixed Q_max),     |
  |                  Duration/yield link, Issuance optimizer          |
  +---------------------------------+---------------------------------+
                                    |
                                    v
  +-------------------------------------------------------------------+
  | Interfaces                                                        |
  | src/cli : `python -m src.cli` (pipeline, price, yield, risk,      |
  |           elasticity, bench)                                      |
  | src/web : `python -m src.web` (optional, standard library only)   |
  +-------------------------------------------------------------------+
```

## Module Responsibilities

- `src/exceptions.py`: Typed domain exceptions (`ValidationError`, `CalendarError`, `ScheduleError`, `CurveError`, `ConvergenceError`, `ElasticityError`).
- `src/termsheet/`: Frozen `TermSheet` dataclass, enums (`Frequency`, `DayCountConvention`, `BusinessDayConvention`, `CompoundingConvention`), strict validation.
- `src/daycount/`: Pure memoized `day_count` and `year_fraction` for `30/360 US`, `30E/360`, `30E/360 ISDA`, `ACT/360`, `ACT/365 Fixed`, `ACT/ACT ISDA`, and `ACT/ACT ICMA`.
- `src/schedule/`: `HolidayCalendar` (loaded from data, zero hardcoded holidays), business-day adjusters, backward-from-maturity schedule generator with EOM rolling and short/long first stub detection.
- `src/curve/`: `DiscountCurve` supporting linear zero-rate and log-linear discount-factor interpolation, plus `price_bond_from_curve`.
- `src/pricing/`: `Decimal(28)` reference pricer, `float64` scalar pricer, safeguarded Newton-Raphson + Brent YTM solver, and analytical Macaulay duration, modified duration, convexity, and DV01.
- `src/batch/`: Structure-of-Arrays (SoA) chunked NumPy pricing/risk engine (`chunk_size=50,000`) and benchmark suite (1,000-bond-tiled 1M + 1,000,000 truly unique bonds).
- `src/elasticity/`: `IsoelasticDemand` (log-log OLS with standard errors), `LogitDemand` (damped Newton-Raphson with fixed `Q_max` on fractional logistic cross-entropy), duration/yield sensitivity coupling, and issuance optimizer (`clearing_kink` vs `interior_e_minus_1`).
- `src/cli/`: `python -m src.cli` entrypoint (`__main__.py` included).
- `src/web/`: optional standard-library web UI (`python -m src.web`, port 8000); calls the same pricing, yield, risk and elasticity functions and returns validation errors as messages, never stack traces.

---

## Input CSV Schemas

### Bond Portfolio CSV (`--input`)
| Column | Required | Type / Format | Default / Allowed Values |
| :--- | :---: | :--- | :--- |
| `bond_id` | No | string | `"BOND-1"` (non-empty) |
| `face_value` | **Yes** | decimal > 0 | e.g. `100`, `1000` |
| `coupon_rate` | **Yes** | decimal >= 0 | Annualized decimal (`0.05` = 5%); must be `0` if `frequency=Zero` |
| `frequency` | **Yes** | enum / int | `Annual` (`1`), `Semi-Annual` (`2`), `Quarterly` (`4`), `Monthly` (`12`), `Zero` (`0`) |
| `issue_date` | **Yes** | ISO `YYYY-MM-DD` | Must satisfy `issue_date < maturity_date` |
| `first_coupon_date` | No | ISO `YYYY-MM-DD` or empty | If set, `issue_date < first_coupon_date <= maturity_date` (stub support) |
| `maturity_date` | **Yes** | ISO `YYYY-MM-DD` | Strictly after `issue_date` |
| `day_count` | **Yes** | enum | `30/360 US`, `30E/360`, `30E/360 ISDA`, `ACT/360`, `ACT/365 Fixed`, `ACT/ACT ISDA`, `ACT/ACT ICMA` |
| `business_day_convention` | No | enum | `Modified Following` (default), `Unadjusted`, `Following`, `Preceding` |
| `holiday_calendar` | No | string | `"NONE"` (default) or key from `--holidays` JSON |
| `settlement_lag` | No | int >= 0 | `2` (T+n business days) |
| `redemption_value` | No | decimal > 0 | Defaults to `face_value` |
| `currency` | No | 3-letter ISO code | `"USD"` (default), `"INR"`, `"EUR"`, etc. |
| `compounding` | No | enum | `Periodic` (default), `Annual`, `Semi-Annual`, `Continuous`, `Simple` |
| `end_of_month` | No | bool | `true` (default) / `false` |
| `settlement_date` | No | ISO `YYYY-MM-DD` | Optional override; otherwise `issue_date + settlement_lag` business days |
| `ytm` | No | finite float | Defaults to `coupon_rate`; used by `price`/`risk` |
| `target_price` | No | finite float | Used by `yield` (clean or dirty per `--price-type`) |

### Order-Book CSV (`--orders`)
| Column | Required | Type / Format | Notes |
| :--- | :---: | :--- | :--- |
| `price` | **Yes** | finite float > 0 | Bond price level |
| `quantity` | **Yes** | finite float >= 0 | Cumulative demand quantity (`> 0` for log-log OLS; `<= Q_max` for logit) |

Malformed rows fail with a row-numbered `ValidationError` and exit code `2`; no output file is written.

---

## Key Conventions & Assumptions

1. **Final Coupon Period**: Coupon-bearing bonds settled within their final coupon period (`N = 1` remaining cash flow, non-continuous compounding) use the street simple-interest discount factor `1 / (1 + y·t0)`; zero-coupon bonds always use `F / (1 + y/f)^(f·t)`.
2. **Scope of the Decimal Reference**: Day counts, schedules, accrued interest and `price_bond_decimal` run in integer date arithmetic and 28-digit `Decimal` with no `float` conversions. `price_bond` and the vectorized batch path convert those same `Decimal` schedules to `float64`, so the parity tests validate the discounting arithmetic only. Day counts and schedules are checked separately against hand-verified ISDA/ICMA cases.
3. **Price Elasticity of Demand**: `e(P) = (dQ/Q)/(dP/P)`, coupled to yield shifts via `(dQ/Q)/dy = -e(P)·D_mod`. Logit order-book calibration fixes `Q_max` as total order-book size and fits `(alpha, beta)` deterministically without random initialization.
4. **Benchmarks**: Results were measured in Docker on Apple Silicon (aarch64), single process. The end-to-end unique-bond figure is dominated by schedule generation, not pricing.