"""Standard-library HTTP server and JSON API wrapping the bond pricing engine."""

from __future__ import annotations

import csv
import json
import math
from datetime import date, datetime
from decimal import Decimal
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, NoReturn

from src.elasticity.demand import (
    fit_isoelastic_ols,
    fit_logit_order_book,
    optimize_issuance,
)
from src.exceptions import BondPricingError, ValidationError
from src.logging_config import get_logger
from src.pricing.common import (
    PricedCashFlows,
    extract_remaining_cashflows,
    resolve_settlement_date,
)
from src.pricing.risk import compute_risk
from src.pricing.scalar_pricer import evaluate_cashflows_and_derivatives, price_bond
from src.pricing.solver import yield_from_price
from src.schedule.calendar import HolidayCalendar
from src.schedule.generator import generate_schedule
from src.termsheet.models import Frequency, TermSheet

logger = get_logger(__name__)

DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
MAX_BODY_BYTES = 1_048_576

_REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = _REPO_ROOT / "data"
DEFAULT_HOLIDAYS = DATA_DIR / "sample_holidays.json"
DEFAULT_ORDERS = DATA_DIR / "sample_orders.csv"
INDEX_HTML_PATH = Path(__file__).with_name("index.html")


def _reject_nonfinite_constant(token: str) -> NoReturn:
    raise ValidationError(f"Non-finite JSON constant is not allowed: {token}")


def _parse_json_object(raw_bytes: bytes) -> dict[str, Any]:
    if not raw_bytes:
        raise ValidationError("Request body cannot be empty")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValidationError("Request body must be valid UTF-8") from exc
    try:
        parsed = json.loads(text, parse_constant=_reject_nonfinite_constant)
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Malformed JSON payload: {exc.msg}") from exc
    if not isinstance(parsed, dict):
        raise ValidationError("JSON request body must be an object")
    return parsed


def _parse_finite_float(value: Any, field_name: str) -> float:
    if isinstance(value, bool) or value is None:
        raise ValidationError(f"{field_name} must be a finite number, got {value!r}")
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValidationError(f"{field_name} cannot be empty")
        try:
            num = float(stripped)
        except ValueError as exc:
            raise ValidationError(f"Invalid number for {field_name}: {value!r}") from exc
    elif isinstance(value, int | float):
        num = float(value)
    else:
        raise ValidationError(f"{field_name} must be a finite number, got {type(value).__name__}")
    if not math.isfinite(num):
        raise ValidationError(f"{field_name} must be finite, got {value!r}")
    return num


def _parse_iso_date(value: Any, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValidationError(f"{field_name} cannot be empty")
        try:
            return date.fromisoformat(stripped)
        except ValueError as exc:
            raise ValidationError(
                f"Invalid ISO date for {field_name}: {value!r} (expected YYYY-MM-DD)"
            ) from exc
    raise ValidationError(f"Invalid date type for {field_name}: {type(value).__name__}")


def _load_calendars() -> dict[str, HolidayCalendar]:
    if DEFAULT_HOLIDAYS.exists():
        return HolidayCalendar.load_registry(DEFAULT_HOLIDAYS)
    return {"NONE": HolidayCalendar(name="NONE")}


def _load_orders(path: Path = DEFAULT_ORDERS) -> tuple[list[float], list[float]]:
    if not path.exists():
        raise ValidationError(f"Orders CSV not found: {path}")
    prices: list[float] = []
    quantities: list[float] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            prices.append(float(raw["price"]))
            quantities.append(float(raw["quantity"]))
    if not prices:
        raise ValidationError(f"Orders CSV is empty: {path}")
    return prices, quantities


def _parse_term_sheet_and_settlement(
    payload: dict[str, Any],
) -> tuple[TermSheet, date, HolidayCalendar]:
    ts = TermSheet.from_dict(payload)
    calendars = _load_calendars()
    cal = calendars.get(ts.holiday_calendar, HolidayCalendar(name=ts.holiday_calendar))

    settle_raw = payload.get("settlement_date")
    if settle_raw is None or (isinstance(settle_raw, str) and not settle_raw.strip()):
        settle = resolve_settlement_date(ts, trade_date=ts.issue_date, calendar=cal)
    else:
        settle_dt = _parse_iso_date(settle_raw, "settlement_date")
        settle = resolve_settlement_date(ts, settlement_date=settle_dt, calendar=cal)
    return ts, settle, cal


def _validate_json_finite(obj: Any) -> Any:
    if isinstance(obj, float):
        if not math.isfinite(obj):
            raise ValidationError("Computed output contains non-finite value")
        return obj
    if isinstance(obj, dict):
        return {k: _validate_json_finite(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_validate_json_finite(v) for v in obj]
    return obj


def _serialize_json(payload: dict[str, Any]) -> bytes:
    cleaned = _validate_json_finite(payload)
    return json.dumps(cleaned, allow_nan=False).encode("utf-8")


def handle_price(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute price, risk metrics, and cash-flow schedule using existing engine functions."""
    ts, settle, cal = _parse_term_sheet_and_settlement(payload)
    if "ytm" not in payload or payload["ytm"] is None or payload["ytm"] == "":
        raise ValidationError("Missing required field: ytm")
    ytm = _parse_finite_float(payload["ytm"], "ytm")

    price_res = price_bond(ts, ytm=ytm, settlement_date=settle, calendar=cal)
    risk_res = compute_risk(ts, ytm=ytm, settlement_date=settle, calendar=cal)
    sched = generate_schedule(ts, calendar=cal)
    cf = extract_remaining_cashflows(ts, settlement_date=settle, calendar=cal, schedule=sched)

    cashflows: list[dict[str, Any]] = []
    if not cf.at_maturity:
        if ts.frequency == Frequency.ZERO:
            remaining_periods = (sched.periods[0],)
        else:
            remaining_periods = tuple(
                p for p in sched.periods if p.accrual_end > settle and p.payment_date > settle
            )

        for period, t_dec, amt_dec in zip(remaining_periods, cf.times, cf.amounts, strict=True):
            unit_cf = PricedCashFlows(
                settlement_date=cf.settlement_date,
                times=(t_dec,),
                amounts=(Decimal("1"),),
                accrued_interest=Decimal("0"),
                use_simple_interest=cf.use_simple_interest,
                compounding_freq=cf.compounding_freq,
                is_continuous=cf.is_continuous,
                at_maturity=False,
            )
            df, _, _, _ = evaluate_cashflows_and_derivatives(unit_cf, ytm)

            item_cf = PricedCashFlows(
                settlement_date=cf.settlement_date,
                times=(t_dec,),
                amounts=(amt_dec,),
                accrued_interest=Decimal("0"),
                use_simple_interest=cf.use_simple_interest,
                compounding_freq=cf.compounding_freq,
                is_continuous=cf.is_continuous,
                at_maturity=False,
            )
            pv_i, _, _, _ = evaluate_cashflows_and_derivatives(item_cf, ytm)

            cashflows.append(
                {
                    "date": period.payment_date.isoformat(),
                    "coupon": float(period.coupon_amount),
                    "principal": float(period.principal),
                    "total_cash_flow": float(amt_dec),
                    "year_fraction": float(t_dec),
                    "discount_factor": df,
                    "pv": pv_i,
                    "is_stub": period.is_stub,
                    "is_final": period.is_final,
                }
            )

    return {
        "bond_id": ts.bond_id,
        "currency": ts.currency,
        "settlement_date": settle.isoformat(),
        "ytm": ytm,
        "clean_price": price_res.clean_price,
        "dirty_price": price_res.dirty_price,
        "accrued_interest": price_res.accrued_interest,
        "macaulay_duration": risk_res.macaulay_duration,
        "modified_duration": risk_res.modified_duration,
        "convexity": risk_res.convexity,
        "dv01": risk_res.dv01,
        "cashflows": cashflows,
    }


def handle_yield(payload: dict[str, Any]) -> dict[str, Any]:
    """Solve YTM from clean or dirty price and report round-trip verification error."""
    ts, settle, cal = _parse_term_sheet_and_settlement(payload)
    if (
        "target_price" not in payload
        or payload["target_price"] is None
        or payload["target_price"] == ""
    ):
        raise ValidationError("Missing required field: target_price")
    target_price = _parse_finite_float(payload["target_price"], "target_price")

    price_type_raw = payload.get("price_type", "clean")
    if not isinstance(price_type_raw, str):
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type_raw!r}")

    solved_ytm = yield_from_price(
        ts,
        target_price=target_price,
        settlement_date=settle,
        calendar=cal,
        price_type=price_type_raw,
    )
    rt = price_bond(ts, ytm=solved_ytm, settlement_date=settle, calendar=cal)
    kind = price_type_raw.strip().lower()
    recomputed_price = rt.clean_price if kind == "clean" else rt.dirty_price
    round_trip_error = abs(recomputed_price - target_price)

    return {
        "bond_id": ts.bond_id,
        "currency": ts.currency,
        "settlement_date": settle.isoformat(),
        "price_type": kind,
        "target_price": target_price,
        "ytm": solved_ytm,
        "recomputed_price": recomputed_price,
        "round_trip_error": round_trip_error,
        "clean_price": rt.clean_price,
        "dirty_price": rt.dirty_price,
        "accrued_interest": rt.accrued_interest,
    }


def handle_elasticity(payload: dict[str, Any]) -> dict[str, Any]:
    """Fit demand models on sample_orders.csv and optimize issuance for user issue size."""
    q_issue_raw = payload.get("q_issue", 50_000_000.0)
    if q_issue_raw is None or q_issue_raw == "":
        raise ValidationError("Missing required field: q_issue")
    q_issue = _parse_finite_float(q_issue_raw, "q_issue")
    if q_issue <= 0.0:
        raise ValidationError(f"q_issue must be > 0, got {q_issue}")

    q_max_raw = payload.get("q_max", 100_000_000.0)
    q_max = _parse_finite_float(q_max_raw, "q_max")
    if q_max <= 0.0:
        raise ValidationError(f"q_max must be > 0, got {q_max}")

    p_min = _parse_finite_float(payload.get("p_min", 95.0), "p_min")
    p_max = _parse_finite_float(payload.get("p_max", 108.0), "p_max")
    if not (0.0 < p_min < p_max):
        raise ValidationError(f"Must satisfy 0 < p_min < p_max, got [{p_min}, {p_max}]")

    prices, quantities = _load_orders()
    iso = fit_isoelastic_ols(prices, quantities)
    logit = fit_logit_order_book(prices, quantities, q_max=q_max)
    opt = optimize_issuance(
        logit.model,
        q_issue=q_issue,
        p_min=p_min,
        p_max=p_max,
    )
    unit_elastic_p = logit.model.unit_elastic_price(p_min=p_min, p_max=p_max)

    n_pts = 65
    step = (p_max - p_min) / (n_pts - 1)
    curve_points: list[dict[str, float]] = []
    for i in range(n_pts):
        p = p_min + i * step
        curve_points.append(
            {
                "price": p,
                "logit_demand": logit.model.demand(p),
                "logit_elasticity": logit.model.elasticity_at(p),
                "iso_demand": iso.model.demand(p),
            }
        )

    orders = [{"price": p, "quantity": q} for p, q in zip(prices, quantities, strict=True)]

    return {
        "orders": orders,
        "curve": curve_points,
        "isoelastic": {
            "elasticity": iso.elasticity,
            "std_error": iso.std_error,
            "intercept": iso.intercept,
            "intercept_std_error": iso.intercept_std_error,
            "r_squared": iso.r_squared,
            "n_obs": iso.n_obs,
        },
        "logit": {
            "q_max": logit.q_max,
            "alpha": logit.alpha,
            "beta": logit.beta,
            "log_likelihood": logit.log_likelihood,
            "pseudo_r_squared": logit.pseudo_r_squared,
            "iterations": logit.iterations,
            "converged": logit.converged,
            "unit_elastic_price": unit_elastic_p,
        },
        "optimization": {
            "q_issue": opt.q_issue,
            "p_min": opt.p_min,
            "p_max": opt.p_max,
            "clearing_price": opt.clearing_price,
            "clearing_revenue": opt.clearing_revenue,
            "interior_unit_elastic_price": opt.interior_unit_elastic_price,
            "interior_demand": (
                logit.model.demand(opt.interior_unit_elastic_price)
                if opt.interior_unit_elastic_price is not None
                else None
            ),
            "interior_revenue": opt.interior_revenue,
            "optimal_price": opt.optimal_price,
            "optimal_quantity": opt.optimal_quantity,
            "optimal_revenue": opt.optimal_revenue,
            "elasticity_at_optimum": opt.elasticity_at_optimum,
            "binding_regime": opt.binding_regime,
        },
    }


_POST_ROUTES = {
    "/api/price": handle_price,
    "/api/yield": handle_yield,
    "/api/elasticity": handle_elasticity,
}


class BondWebHandler(BaseHTTPRequestHandler):
    """HTTP request handler serving the single-page UI and JSON pricing endpoints."""

    server_version = "YubiBondWeb/1.0"

    def log_message(self, format: str, *args: object) -> None:
        logger.info("%s - %s", self.address_string(), format % args)

    def _send_bytes(
        self,
        status: HTTPStatus,
        content_type: str,
        body: bytes,
    ) -> None:
        self.send_response(int(status))
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
        body = _serialize_json(payload)
        self._send_bytes(status, "application/json; charset=utf-8", body)

    def _read_body(self) -> bytes:
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            raise ValidationError("Missing Content-Length header")
        try:
            length = int(raw_len.strip())
        except ValueError as exc:
            raise ValidationError(f"Invalid Content-Length header: {raw_len!r}") from exc
        if length < 0:
            raise ValidationError(f"Negative Content-Length header: {length}")
        if length > MAX_BODY_BYTES:
            raise ValidationError(f"Request body exceeds maximum size ({MAX_BODY_BYTES} bytes)")
        data = self.rfile.read(length)
        if len(data) != length:
            raise ValidationError("Incomplete request body")
        return data

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            try:
                html_bytes = INDEX_HTML_PATH.read_bytes()
            except OSError:
                logger.exception("Failed to read index.html")
                self._send_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR,
                    {"error": "Web UI template unavailable"},
                )
                return
            self._send_bytes(HTTPStatus.OK, "text/html; charset=utf-8", html_bytes)
            return

        if path in _POST_ROUTES:
            self._send_json(
                HTTPStatus.METHOD_NOT_ALLOWED,
                {"error": f"Method GET not allowed for {path}; use POST"},
            )
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        handler_fn = _POST_ROUTES.get(path)
        if handler_fn is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Not found: {path}"})
            return

        try:
            raw_bytes = self._read_body()
            payload = _parse_json_object(raw_bytes)
            result = handler_fn(payload)
            self._send_json(HTTPStatus.OK, result)
        except BondPricingError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
        except Exception:
            logger.exception("Unhandled error handling POST %s", path)
            self._send_json(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                {"error": "Internal server error"},
            )


def run_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> None:
    """Start the HTTP server on `host:port` until interrupted."""
    server = ThreadingHTTPServer((host, port), BondWebHandler)
    logger.info(
        "Serving Bond Pricing Engine Web UI on %s:%d (open http://localhost:%d)", host, port, port
    )
    print(
        f"Serving Bond Pricing Engine Web UI (bound to {host}:{port}) -> Open http://localhost:{port}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
