"""Scalar float64 bond pricer and analytical derivative evaluator."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from src.exceptions import ValidationError
from src.pricing.common import PricedCashFlows, extract_remaining_cashflows, resolve_settlement_date
from src.schedule.calendar import HolidayCalendar
from src.schedule.generator import BondSchedule
from src.termsheet.models import TermSheet


@dataclass(frozen=True)
class PriceResult:
    """Scalar bond pricing result."""

    bond_id: str
    settlement_date: date
    dirty_price: float
    clean_price: float
    accrued_interest: float


def evaluate_cashflows_and_derivatives(
    cf: PricedCashFlows,
    ytm: float,
) -> tuple[float, float, float, float]:
    """Return `(dirty_price, dP/dy, d2P/dy2, time_weighted_pv)` for float64 yield `ytm`."""
    if not math.isfinite(ytm):
        raise ValidationError(f"Yield must be finite, got {ytm!r}")

    if cf.at_maturity:
        return 0.0, 0.0, 0.0, 0.0

    pv = 0.0
    dp = 0.0
    d2p = 0.0
    tw_pv = 0.0
    m = float(cf.compounding_freq)

    for t_dec, amt_dec in zip(cf.times, cf.amounts, strict=True):
        t = float(t_dec)
        amt = float(amt_dec)
        if cf.is_continuous:
            df = math.exp(-ytm * t)
            d_df = -t * df
            d2_df = t * t * df
        elif cf.use_simple_interest:
            denom = 1.0 + ytm * t
            if denom <= 0.0:
                raise ValidationError(f"Yield {ytm} outside simple-interest domain (1 + y*t <= 0)")
            df = 1.0 / denom
            d_df = -t * df * df
            d2_df = 2.0 * t * t * df * df * df
        else:
            base = 1.0 + ytm / m
            if base <= 0.0:
                raise ValidationError(f"Yield {ytm} outside compounding domain (1 + y/m <= 0)")
            df = base ** (-m * t)
            inv_base = 1.0 / base
            d_df = -t * df * inv_base
            d2_df = t * (t + 1.0 / m) * df * inv_base * inv_base

        pv_i = amt * df
        pv += pv_i
        dp += amt * d_df
        d2p += amt * d2_df
        tw_pv += t * pv_i

    return pv, dp, d2p, tw_pv


def price_bond(
    term_sheet: TermSheet,
    ytm: float,
    settlement_date: date | None = None,
    trade_date: date | None = None,
    calendar: HolidayCalendar | None = None,
    schedule: BondSchedule | None = None,
) -> PriceResult:
    """Compute dirty price, accrued interest, and clean price from yield-to-maturity."""
    if not math.isfinite(ytm):
        raise ValidationError(f"Yield must be finite, got {ytm!r}")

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
        red = float(term_sheet.effective_redemption)
        return PriceResult(
            bond_id=term_sheet.bond_id,
            settlement_date=settle,
            dirty_price=red,
            clean_price=red,
            accrued_interest=0.0,
        )

    dirty, _, _, _ = evaluate_cashflows_and_derivatives(cf, ytm)
    accrued = float(cf.accrued_interest)
    clean = dirty - accrued
    return PriceResult(
        bond_id=term_sheet.bond_id,
        settlement_date=settle,
        dirty_price=dirty,
        clean_price=clean,
        accrued_interest=accrued,
    )
