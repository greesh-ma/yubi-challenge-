"""Analytical bond risk sensitivities: Macaulay duration, modified duration, convexity, DV01."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

from src.exceptions import ValidationError
from src.pricing.common import extract_remaining_cashflows, resolve_settlement_date
from src.pricing.scalar_pricer import evaluate_cashflows_and_derivatives
from src.schedule.calendar import HolidayCalendar
from src.schedule.generator import BondSchedule
from src.termsheet.models import TermSheet


@dataclass(frozen=True)
class RiskMetrics:
    """Bond price and interest-rate risk metrics."""

    bond_id: str
    settlement_date: date
    ytm: float
    dirty_price: float
    clean_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


def compute_risk(
    term_sheet: TermSheet,
    ytm: float,
    settlement_date: date | None = None,
    trade_date: date | None = None,
    calendar: HolidayCalendar | None = None,
    schedule: BondSchedule | None = None,
) -> RiskMetrics:
    """Compute analytical Macaulay duration, modified duration, convexity, and DV01."""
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
        return RiskMetrics(
            bond_id=term_sheet.bond_id,
            settlement_date=settle,
            ytm=ytm,
            dirty_price=red,
            clean_price=red,
            accrued_interest=0.0,
            macaulay_duration=0.0,
            modified_duration=0.0,
            convexity=0.0,
            dv01=0.0,
        )

    pv, dp, d2p, tw_pv = evaluate_cashflows_and_derivatives(cf, ytm)
    accrued = float(cf.accrued_interest)
    clean = pv - accrued

    mac_dur = tw_pv / pv
    mod_dur = -dp / pv
    convexity = d2p / pv
    dv01 = -dp * 1e-4

    return RiskMetrics(
        bond_id=term_sheet.bond_id,
        settlement_date=settle,
        ytm=ytm,
        dirty_price=pv,
        clean_price=clean,
        accrued_interest=accrued,
        macaulay_duration=mac_dur,
        modified_duration=mod_dur,
        convexity=convexity,
        dv01=dv01,
    )
