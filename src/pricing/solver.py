"""Yield-to-Maturity (YTM) root-finder: safeguarded Newton-Raphson with Brent's-method fallback."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import date

from src.exceptions import ConvergenceError, ValidationError
from src.pricing.common import PricedCashFlows, extract_remaining_cashflows, resolve_settlement_date
from src.pricing.scalar_pricer import evaluate_cashflows_and_derivatives
from src.schedule.calendar import HolidayCalendar
from src.schedule.generator import BondSchedule
from src.termsheet.models import TermSheet


def brent_root(
    f: Callable[[float], float],
    a: float,
    b: float,
    tol: float = 1e-12,
    max_iter: int = 100,
) -> float:
    """Pure-Python Van Wijngaarden-Dekker-Brent root finder on bracket `[a, b]`."""
    fa = f(a)
    fb = f(b)
    if abs(fa) <= tol:
        return a
    if abs(fb) <= tol:
        return b
    if fa * fb > 0.0:
        raise ConvergenceError(f"Root not bracketed on [{a}, {b}]: f(a)={fa}, f(b)={fb}")

    c = a
    fc = fa
    d = b - a
    e = d

    for _ in range(max_iter):
        if fb * fc > 0.0:
            c = a
            fc = fa
            d = b - a
            e = d
        if abs(fc) < abs(fb):
            a, b, c = b, c, b
            fa, fb, fc = fb, fc, fb

        tol1 = 2.0 * 2.220446049250313e-16 * abs(b) + 0.5 * tol
        xm = 0.5 * (c - b)
        if abs(xm) <= tol1 or abs(fb) <= tol:
            return b

        if abs(e) >= tol1 and abs(fa) > abs(fb):
            s = fb / fa
            if a == c:
                p = 2.0 * xm * s
                q = 1.0 - s
            else:
                q_val = fa / fc
                r_val = fb / fc
                p = s * (2.0 * xm * q_val * (q_val - r_val) - (b - a) * (r_val - 1.0))
                q = (q_val - 1.0) * (r_val - 1.0) * (s - 1.0)
            if p > 0.0:
                q = -q
            p = abs(p)
            min1 = 3.0 * xm * q - abs(tol1 * q)
            min2 = abs(e * q)
            if 2.0 * p < (min1 if min1 < min2 else min2):
                e = d
                d = p / q
            else:
                d = xm
                e = d
        else:
            d = xm
            e = d

        a = b
        fa = fb
        if abs(d) > tol1:
            b += d
        else:
            b += tol1 if xm >= 0.0 else -tol1
        fb = f(b)

    raise ConvergenceError(f"Brent's method did not converge within {max_iter} iterations")


def _domain_lower_bound(cf: PricedCashFlows) -> float:
    if cf.is_continuous:
        return -10.0
    if cf.use_simple_interest:
        t0 = float(cf.times[0])
        if t0 <= 0.0:
            raise ValidationError("Remaining time to maturity is zero; YTM is undefined")
        return -1.0 / t0 + 1e-8
    return -float(cf.compounding_freq) + 1e-8


def _bracket_yield(
    objective: Callable[[float], float],
    y_min: float,
    y0: float,
) -> tuple[float, float]:
    """Deterministically bracket the strictly decreasing price-minus-target objective."""
    lo = max(y_min, min(y0, 0.0))
    hi = max(lo + 0.05, y0 + 0.05)

    # Expand downward toward y_min if f(lo) < 0 (price too low at lo)
    f_lo = objective(lo)
    step_down = 0
    while f_lo < 0.0 and step_down < 60:
        if cf_gap := (lo - y_min):
            lo = y_min + 0.5 * cf_gap if cf_gap > 1e-12 else y_min
        else:
            break
        f_lo = objective(lo)
        step_down += 1
        if lo == y_min and f_lo < 0.0:
            break

    # If continuous, expand further negative if needed
    if f_lo < 0.0 and y_min <= -10.0:
        for mult in (-20.0, -50.0, -100.0):
            lo = mult
            f_lo = objective(lo)
            if f_lo >= 0.0:
                break

    if f_lo < 0.0:
        raise ConvergenceError(
            "Target price exceeds maximum achievable price on valid yield domain"
        )

    f_hi = objective(hi)
    step_up = 0
    while f_hi > 0.0 and step_up < 60:
        hi = hi * 2.0 + 0.5
        f_hi = objective(hi)
        step_up += 1
        if hi > 1e4:
            break

    if f_hi > 0.0:
        raise ConvergenceError("Target price is below minimum price at extreme positive yield")

    return lo, hi


def yield_from_price(
    term_sheet: TermSheet,
    target_price: float,
    settlement_date: date | None = None,
    trade_date: date | None = None,
    calendar: HolidayCalendar | None = None,
    schedule: BondSchedule | None = None,
    price_type: str = "clean",
    tol: float = 1e-12,
    max_iter: int = 50,
    initial_guess: float | None = None,
) -> float:
    """Solve yield-to-maturity from clean or dirty price via Newton-Raphson + Brent fallback."""
    if not math.isfinite(target_price):
        raise ValidationError(f"target_price must be finite, got {target_price!r}")
    if tol <= 0.0:
        raise ValidationError(f"tol must be > 0, got {tol}")

    kind = price_type.strip().lower()
    if kind not in ("clean", "dirty"):
        raise ValidationError(f"price_type must be 'clean' or 'dirty', got {price_type!r}")

    settle = resolve_settlement_date(
        term_sheet,
        settlement_date=settlement_date,
        trade_date=trade_date,
        calendar=calendar,
    )
    cf = extract_remaining_cashflows(
        term_sheet, settlement_date=settle, calendar=calendar, schedule=schedule
    )
    if cf.at_maturity:
        raise ValidationError("Cannot solve YTM on maturity date (zero remaining time)")

    target_dirty = target_price if kind == "dirty" else target_price + float(cf.accrued_interest)
    if target_dirty <= 0.0:
        raise ValidationError(f"Target dirty price must be > 0, got {target_dirty}")

    y_min = _domain_lower_bound(cf)
    y = (
        initial_guess
        if initial_guess is not None
        else max(y_min + 0.01, float(term_sheet.coupon_rate) or 0.05)
    )
    if y <= y_min:
        y = y_min + 0.05

    # Track tightest valid bracket observed during Newton iterations
    lo_bound = y_min
    hi_bound = float("inf")
    scale = max(1.0, target_dirty)

    for _ in range(max_iter):
        try:
            pv, dp, _, _ = evaluate_cashflows_and_derivatives(cf, y)
        except ValidationError:
            break
        diff = pv - target_dirty
        if abs(diff) <= tol * scale:
            return y

        if diff > 0.0 and y > lo_bound:
            lo_bound = y
        elif diff < 0.0 and y < hi_bound:
            hi_bound = y

        if abs(dp) < 1e-18:
            break

        y_next = y - diff / dp
        if y_next <= lo_bound or y_next >= hi_bound or not math.isfinite(y_next):
            break
        if abs(y_next - y) <= tol:
            pv_next, _, _, _ = evaluate_cashflows_and_derivatives(cf, y_next)
            if abs(pv_next - target_dirty) <= tol * scale:
                return y_next
        y = y_next

    def objective(val: float) -> float:
        pv_val, _, _, _ = evaluate_cashflows_and_derivatives(cf, val)
        return pv_val - target_dirty

    a, b = _bracket_yield(objective, y_min=y_min, y0=y)
    return brent_root(objective, a, b, tol=tol, max_iter=120)
