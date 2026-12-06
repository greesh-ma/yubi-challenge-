"""28-digit Decimal gold-standard reference bond pricer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from src.daycount.conventions import DECIMAL_PRECISION
from src.exceptions import ValidationError
from src.pricing.common import extract_remaining_cashflows, resolve_settlement_date
from src.schedule.calendar import HolidayCalendar
from src.schedule.generator import BondSchedule
from src.termsheet.models import TermSheet


@dataclass(frozen=True)
class DecimalPriceResult:
    """High-precision Decimal pricing output."""

    bond_id: str
    settlement_date: date
    dirty_price: Decimal
    clean_price: Decimal
    accrued_interest: Decimal


def _decimal_pow(base: Decimal, exponent: Decimal) -> Decimal:
    """Compute base**exponent cleanly using Decimal.ln() and Decimal.exp() in localcontext."""
    if exponent == Decimal("0"):
        return Decimal("1")
    if base <= Decimal("0"):
        raise ValidationError(f"Discount factor base must be > 0, got {base}")
    if exponent == exponent.to_integral_value():
        return base ** int(exponent)
    return (exponent * base.ln()).exp()


def price_bond_decimal(
    term_sheet: TermSheet,
    ytm: Decimal | float | str,
    settlement_date: date | None = None,
    trade_date: date | None = None,
    calendar: HolidayCalendar | None = None,
    schedule: BondSchedule | None = None,
) -> DecimalPriceResult:
    """Price a bond from YTM using 28-digit Decimal arithmetic."""
    y = ytm if isinstance(ytm, Decimal) else Decimal(str(ytm))
    if not y.is_finite():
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
        red = term_sheet.effective_redemption
        return DecimalPriceResult(
            bond_id=term_sheet.bond_id,
            settlement_date=settle,
            dirty_price=red,
            clean_price=red,
            accrued_interest=Decimal("0"),
        )

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION + 6
        dirty = Decimal("0")
        m = Decimal(cf.compounding_freq)
        for t, amt in zip(cf.times, cf.amounts, strict=True):
            if cf.is_continuous:
                df = (-y * t).exp()
            elif cf.use_simple_interest:
                denom = Decimal("1") + y * t
                if denom <= Decimal("0"):
                    raise ValidationError(
                        f"Yield {y} outside simple-interest domain (1 + y*t <= 0)"
                    )
                df = Decimal("1") / denom
            else:
                base = Decimal("1") + y / m
                if base <= Decimal("0"):
                    raise ValidationError(f"Yield {y} outside compounding domain (1 + y/m <= 0)")
                df = _decimal_pow(base, -m * t)
            dirty += amt * df

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        dirty_q = +dirty
        accrued_q = +cf.accrued_interest
        clean_q = dirty_q - accrued_q

    return DecimalPriceResult(
        bond_id=term_sheet.bond_id,
        settlement_date=settle,
        dirty_price=dirty_q,
        clean_price=clean_q,
        accrued_interest=accrued_q,
    )
