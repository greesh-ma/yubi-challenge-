"""CLI subcommand dispatcher for pricing, YTM solving, risk, elasticity, pipeline, and benchmarks."""

from __future__ import annotations

import argparse
import csv
import math
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import numpy as np

from src.batch.benchmark import format_benchmark_report, run_benchmark
from src.curve.discount_curve import DiscountCurve, price_bond_from_curve
from src.elasticity.demand import (
    fit_isoelastic_ols,
    fit_logit_order_book,
    optimize_issuance,
    yield_demand_sensitivity,
)
from src.exceptions import BondPricingError, ValidationError
from src.logging_config import get_logger
from src.pricing.decimal_pricer import price_bond_decimal
from src.pricing.risk import compute_risk
from src.pricing.scalar_pricer import price_bond
from src.pricing.solver import yield_from_price
from src.schedule.calendar import HolidayCalendar
from src.termsheet.models import TermSheet

logger = get_logger(__name__)

DEFAULT_BONDS = Path("data/sample_bonds.csv")
DEFAULT_HOLIDAYS = Path("data/sample_holidays.json")
DEFAULT_CURVE = Path("data/sample_curves.json")
DEFAULT_ORDERS = Path("data/sample_orders.csv")


def _load_calendars(path: Path | None) -> dict[str, HolidayCalendar]:
    if path is not None and path.exists():
        return HolidayCalendar.load_registry(path)
    return {"NONE": HolidayCalendar(name="NONE")}


def _load_bonds_csv(
    csv_path: Path,
    calendars: dict[str, HolidayCalendar],
) -> list[tuple[TermSheet, date, float, float | None, HolidayCalendar]]:
    if not csv_path.exists():
        raise ValidationError(f"Input CSV not found: {csv_path}")

    rows: list[tuple[TermSheet, date, float, float | None, HolidayCalendar]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, raw in enumerate(reader, start=1):
            row_id = raw.get("bond_id") or f"row-{idx}"
            try:
                ts = TermSheet.from_dict(raw)
            except ValidationError as exc:
                raise ValidationError(f"Row {idx} ({row_id}): {exc}") from exc

            cal = calendars.get(ts.holiday_calendar, HolidayCalendar(name=ts.holiday_calendar))

            settle_str = (raw.get("settlement_date") or "").strip()
            if settle_str:
                try:
                    settle = date.fromisoformat(settle_str)
                except ValueError as exc:
                    raise ValidationError(
                        f"Row {idx} ({row_id}): invalid settlement_date {settle_str!r}"
                    ) from exc
            else:
                settle = cal.add_business_days(ts.issue_date, ts.settlement_lag)

            ytm_str = (raw.get("ytm") or "").strip()
            if ytm_str:
                try:
                    ytm = float(ytm_str)
                except ValueError as exc:
                    raise ValidationError(f"Row {idx} ({row_id}): invalid ytm {ytm_str!r}") from exc
                if not math.isfinite(ytm):
                    raise ValidationError(
                        f"Row {idx} ({row_id}): ytm must be finite, got {ytm_str!r}"
                    )
            else:
                ytm = float(ts.coupon_rate)

            tp_str = (raw.get("target_price") or "").strip()
            target_price: float | None = None
            if tp_str:
                try:
                    target_price = float(tp_str)
                except ValueError as exc:
                    raise ValidationError(
                        f"Row {idx} ({row_id}): invalid target_price {tp_str!r}"
                    ) from exc
                if not math.isfinite(target_price):
                    raise ValidationError(
                        f"Row {idx} ({row_id}): target_price must be finite, got {tp_str!r}"
                    )

            rows.append((ts, settle, ytm, target_price, cal))

    if not rows:
        raise ValidationError(f"Input CSV is empty: {csv_path}")
    return rows


def _load_orders_csv(csv_path: Path) -> tuple[np.ndarray, np.ndarray]:
    if not csv_path.exists():
        raise ValidationError(f"Orders CSV not found: {csv_path}")
    prices: list[float] = []
    quantities: list[float] = []
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            prices.append(float(raw["price"]))
            quantities.append(float(raw["quantity"]))
    return np.asarray(prices, dtype=np.float64), np.asarray(quantities, dtype=np.float64)


def _cmd_price(args: argparse.Namespace) -> int:
    cals = _load_calendars(Path(args.holidays) if args.holidays else None)
    rows = _load_bonds_csv(Path(args.input), cals)
    curve = DiscountCurve.from_json(args.curve) if args.curve else None

    out_rows: list[dict[str, object]] = []
    for ts, settle, ytm, _, cal in rows:
        if curve is not None:
            res = price_bond_from_curve(ts, curve, settlement_date=settle, calendar=cal)
        else:
            res = price_bond(ts, ytm=ytm, settlement_date=settle, calendar=cal)
        dec = price_bond_decimal(ts, ytm=ytm, settlement_date=settle, calendar=cal)
        out_rows.append(
            {
                "bond_id": ts.bond_id,
                "currency": ts.currency,
                "settlement_date": res.settlement_date.isoformat(),
                "ytm": f"{ytm:.6f}",
                "clean_price": f"{res.clean_price:.8f}",
                "dirty_price": f"{res.dirty_price:.8f}",
                "accrued_interest": f"{res.accrued_interest:.8f}",
                "decimal_dirty_price": f"{dec.dirty_price:.12f}",
            }
        )

    out_path = Path(args.output)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {len(out_rows)} priced bonds to {out_path}")
    return 0


def _cmd_yield(args: argparse.Namespace) -> int:
    cals = _load_calendars(Path(args.holidays) if args.holidays else None)
    rows = _load_bonds_csv(Path(args.input), cals)

    out_rows: list[dict[str, object]] = []
    for ts, settle, ytm_ref, target_price, cal in rows:
        price_in = (
            target_price
            if target_price is not None
            else (
                price_bond(ts, ytm=ytm_ref, settlement_date=settle, calendar=cal).clean_price
                if args.price_type == "clean"
                else price_bond(ts, ytm=ytm_ref, settlement_date=settle, calendar=cal).dirty_price
            )
        )
        solved_y = yield_from_price(
            ts,
            target_price=price_in,
            settlement_date=settle,
            calendar=cal,
            price_type=args.price_type,
        )
        out_rows.append(
            {
                "bond_id": ts.bond_id,
                "settlement_date": settle.isoformat(),
                "price_type": args.price_type,
                "input_price": f"{price_in:.8f}",
                "solved_ytm": f"{solved_y:.10f}",
                "reference_ytm": f"{ytm_ref:.10f}",
                "abs_diff": f"{abs(solved_y - ytm_ref):.3e}",
            }
        )

    out_path = Path(args.output)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {len(out_rows)} YTM solutions to {out_path}")
    return 0


def _cmd_risk(args: argparse.Namespace) -> int:
    cals = _load_calendars(Path(args.holidays) if args.holidays else None)
    rows = _load_bonds_csv(Path(args.input), cals)

    out_rows: list[dict[str, object]] = []
    for ts, settle, ytm, _, cal in rows:
        rk = compute_risk(ts, ytm=ytm, settlement_date=settle, calendar=cal)
        out_rows.append(
            {
                "bond_id": ts.bond_id,
                "settlement_date": rk.settlement_date.isoformat(),
                "ytm": f"{rk.ytm:.6f}",
                "dirty_price": f"{rk.dirty_price:.6f}",
                "macaulay_duration": f"{rk.macaulay_duration:.6f}",
                "modified_duration": f"{rk.modified_duration:.6f}",
                "convexity": f"{rk.convexity:.6f}",
                "dv01": f"{rk.dv01:.6f}",
            }
        )

    out_path = Path(args.output)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {len(out_rows)} risk reports to {out_path}")
    return 0


def _cmd_elasticity(args: argparse.Namespace) -> int:
    prices, quantities = _load_orders_csv(Path(args.orders))
    iso_fit = fit_isoelastic_ols(prices, quantities)
    q_max = float(args.q_max) if args.q_max is not None else float(np.max(quantities))
    logit_fit = fit_logit_order_book(prices, quantities, q_max=q_max)

    cals = _load_calendars(Path(args.holidays) if args.holidays else None)
    bonds = _load_bonds_csv(Path(args.bond), cals)
    ts, settle, ytm, _, cal = bonds[0]
    sens = yield_demand_sensitivity(
        ts, ytm=ytm, demand_model=logit_fit.model, settlement_date=settle, calendar=cal
    )
    opt = optimize_issuance(
        logit_fit.model,
        q_issue=args.q_issue,
        p_min=float(np.min(prices)),
        p_max=float(np.max(prices)),
        term_sheet=ts,
        settlement_date=settle,
        calendar=cal,
    )

    print("=== PRICE ELASTICITY OF DEMAND ===")
    print(
        f"Isoelastic OLS  : e={iso_fit.elasticity:.4f} ± {iso_fit.std_error:.4f} "
        f"(R^2={iso_fit.r_squared:.4f}, n={iso_fit.n_obs})"
    )
    print(
        f"Logit Order Book: Q_max={logit_fit.q_max:,.0f}, alpha={logit_fit.alpha:.4f}, "
        f"beta={logit_fit.beta:.6f}, pseudo_R^2={logit_fit.pseudo_r_squared:.4f}"
    )
    print(
        f"Yield Link ({ts.bond_id}): P={sens.bond_price:.4f}, D_mod={sens.modified_duration:.4f}, "
        f"e(P)={sens.price_elasticity:.4f}, yield_semi_elasticity={sens.yield_semi_elasticity:.4f} "
        f"({sens.demand_change_pct_per_1bp:+.4f}% Q per +1bp yield)"
    )
    print(
        f"Issuance Optim  : Q_issue={opt.q_issue:,.0f} | P_clear={opt.clearing_price:.4f} "
        f"| P_interior(e=-1)={opt.interior_unit_elastic_price:.4f} | "
        f"Optimal P*={opt.optimal_price:.4f} (YTM*={opt.optimal_ytm:.6f}) | "
        f"Revenue*={opt.optimal_revenue:,.2f} | Binding={opt.binding_regime}"
    )
    return 0


def _cmd_pipeline(args: argparse.Namespace) -> int:
    cals = _load_calendars(DEFAULT_HOLIDAYS)
    rows = _load_bonds_csv(DEFAULT_BONDS, cals)
    curve = DiscountCurve.from_json(DEFAULT_CURVE)

    print("=== 1. BOND PRICING, YTM ROUND-TRIP & RISK SUMMARY ===")
    header = (
        f"{'BOND_ID':<16} {'CCY':<3} {'CLEAN':>10} {'ACCRUED':>9} "
        f"{'DIRTY':>10} {'CURVE_DIRTY':>11} {'YTM_ERR':>10} {'MOD_DUR':>8} {'CONVEX':>8} {'DV01':>9}"
    )
    print(header)
    print("-" * len(header))

    for ts, settle, ytm, _, cal in rows:
        p = price_bond(ts, ytm=ytm, settlement_date=settle, calendar=cal)
        c_p = price_bond_from_curve(ts, curve, settlement_date=settle, calendar=cal)
        solved_y = yield_from_price(ts, p.clean_price, settlement_date=settle, calendar=cal)
        rk = compute_risk(ts, ytm=ytm, settlement_date=settle, calendar=cal)
        print(
            f"{ts.bond_id:<16} {ts.currency:<3} {p.clean_price:>10.4f} {p.accrued_interest:>9.4f} "
            f"{p.dirty_price:>10.4f} {c_p.dirty_price:>11.4f} {abs(solved_y - ytm):>10.2e} "
            f"{rk.modified_duration:>8.4f} {rk.convexity:>8.3f} {rk.dv01:>9.5f}"
        )

    print("\n=== 2. ORDER-BOOK ELASTICITY & ISSUANCE OPTIMIZATION ===")
    prices, quantities = _load_orders_csv(DEFAULT_ORDERS)
    iso = fit_isoelastic_ols(prices, quantities)
    q_max = 100_000_000.0
    logit = fit_logit_order_book(prices, quantities, q_max=q_max)
    ts0, settle0, ytm0, _, cal0 = rows[0]
    sens = yield_demand_sensitivity(
        ts0, ytm=ytm0, demand_model=logit.model, settlement_date=settle0, calendar=cal0
    )

    print(
        f"Log-Log OLS     : e = {iso.elasticity:.4f} ± {iso.std_error:.4f} (R^2 = {iso.r_squared:.4f})"
    )
    print(
        f"Logit Book Fit  : Q_max = {q_max:,.0f} | alpha = {logit.alpha:.4f} | beta = {logit.beta:.6f} "
        f"| pseudo-R^2 = {logit.pseudo_r_squared:.4f}"
    )
    print(
        f"Duration Link   : {ts0.bond_id} D_mod = {sens.modified_duration:.4f} | "
        f"e(P0) = {sens.price_elasticity:.4f} | Yield Semi-Elasticity = {sens.yield_semi_elasticity:.4f} "
        f"({sens.demand_change_pct_per_1bp:+.4f}% Q per +1bp)"
    )

    for q_issue in (50_000_000.0, 98_000_000.0):
        opt = optimize_issuance(
            logit.model,
            q_issue=q_issue,
            p_min=95.0,
            p_max=108.0,
            term_sheet=ts0,
            settlement_date=settle0,
            calendar=cal0,
        )
        print(
            f"Issuance Q={q_issue/1e6:>4.0f}M: P_clear={opt.clearing_price:.4f} | "
            f"P_e=-1={opt.interior_unit_elastic_price:.4f} | P*={opt.optimal_price:.4f} "
            f"(YTM*={opt.optimal_ytm:.5f}) | Rev*={opt.optimal_revenue:,.0f} | Binding={opt.binding_regime}"
        )

    print()
    rep = run_benchmark(
        total_pricings=1_000_000,
        n_templates=1000,
        chunk_size=50_000,
        trials=3,
        include_unique_1m=False,
    )
    print(format_benchmark_report(rep))
    return 0


def _cmd_bench(args: argparse.Namespace) -> int:
    rep = run_benchmark(
        total_pricings=args.total,
        n_templates=args.templates,
        chunk_size=args.chunk_size,
        trials=args.trials,
        include_unique_1m=not args.skip_unique,
        unique_total=args.unique_total,
    )
    print(format_benchmark_report(rep))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m src.cli",
        description="High-Precision Bond Pricing Engine CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_price = sub.add_parser("price", help="Price a CSV portfolio of bonds")
    p_price.add_argument("--input", required=True, help="Input bonds CSV path")
    p_price.add_argument("--output", required=True, help="Output CSV path")
    p_price.add_argument("--holidays", default=str(DEFAULT_HOLIDAYS), help="Holiday JSON path")
    p_price.add_argument("--curve", default=None, help="Optional discount curve JSON path")

    p_yield = sub.add_parser("yield", help="Solve YTM from clean or dirty price")
    p_yield.add_argument("--input", required=True, help="Input bonds CSV path")
    p_yield.add_argument("--output", required=True, help="Output CSV path")
    p_yield.add_argument("--holidays", default=str(DEFAULT_HOLIDAYS), help="Holiday JSON path")
    p_yield.add_argument("--price-type", choices=["clean", "dirty"], default="clean")

    p_risk = sub.add_parser("risk", help="Compute duration, convexity, and DV01")
    p_risk.add_argument("--input", required=True, help="Input bonds CSV path")
    p_risk.add_argument("--output", required=True, help="Output CSV path")
    p_risk.add_argument("--holidays", default=str(DEFAULT_HOLIDAYS), help="Holiday JSON path")

    p_elas = sub.add_parser("elasticity", help="Fit demand elasticity and optimize issuance")
    p_elas.add_argument("--orders", default=str(DEFAULT_ORDERS), help="Order-book CSV path")
    p_elas.add_argument("--bond", default=str(DEFAULT_BONDS), help="Reference bond CSV path")
    p_elas.add_argument("--holidays", default=str(DEFAULT_HOLIDAYS), help="Holiday JSON path")
    p_elas.add_argument("--q-issue", type=float, default=75_000_000.0, help="Target issuance size")
    p_elas.add_argument("--q-max", type=float, default=100_000_000.0, help="Total order-book size")

    sub.add_parser("pipeline", help="Run full sample pricing, risk, elasticity, and benchmark")

    p_bench = sub.add_parser("bench", help="Run high-throughput benchmark")
    p_bench.add_argument("--total", type=int, default=1_000_000)
    p_bench.add_argument("--templates", type=int, default=1000)
    p_bench.add_argument("--chunk-size", type=int, default=50_000)
    p_bench.add_argument("--trials", type=int, default=5)
    p_bench.add_argument("--unique-total", type=int, default=1_000_000)
    p_bench.add_argument("--skip-unique", action="store_true")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        dispatch = {
            "price": _cmd_price,
            "yield": _cmd_yield,
            "risk": _cmd_risk,
            "elasticity": _cmd_elasticity,
            "pipeline": _cmd_pipeline,
            "bench": _cmd_bench,
        }
        return dispatch[args.command](args)
    except BondPricingError as exc:
        logger.error("Pricing engine error: %s", exc)
        return 2
