"""Shared cash-flow extraction, settlement resolution, and accrued interest logic."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext

from src.daycount.conventions import DECIMAL_PRECISION, year_fraction
from src.exceptions import ValidationError
from src.schedule.calendar import HolidayCalendar
from src.schedule.generator import BondSchedule, generate_schedule
from src.termsheet.models import CompoundingConvention, Frequency, TermSheet


@dataclass(frozen=True)
class PricedCashFlows:
    """Extracted remaining cash flows and accrued interest as exact Decimals."""

    settlement_date: date
    times: tuple[Decimal, ...]
    amounts: tuple[Decimal, ...]
    accrued_interest: Decimal
    use_simple_interest: bool
    compounding_freq: int
    is_continuous: bool
    at_maturity: bool


def resolve_settlement_date(
    term_sheet: TermSheet,
    settlement_date: date | None = None,
    trade_date: date | None = None,
    calendar: HolidayCalendar | None = None,
) -> date:
    """Resolve and validate the settlement date from explicit date or trade_date + T+n lag."""
    if settlement_date is None and trade_date is None:
        raise ValidationError("Either settlement_date or trade_date must be provided")

    cal = calendar if calendar is not None else HolidayCalendar()
    resolved = (
        settlement_date
        if settlement_date is not None
        else cal.add_business_days(trade_date, term_sheet.settlement_lag)  # type: ignore[arg-type]
    )

    if resolved < term_sheet.issue_date:
        raise ValidationError(
            f"settlement_date ({resolved}) cannot precede issue_date ({term_sheet.issue_date})"
        )
    if resolved > term_sheet.maturity_date:
        raise ValidationError(
            f"settlement_date ({resolved}) cannot exceed maturity_date ({term_sheet.maturity_date})"
        )
    return resolved


def extract_remaining_cashflows(
    term_sheet: TermSheet,
    settlement_date: date,
    calendar: HolidayCalendar | None = None,
    schedule: BondSchedule | None = None,
) -> PricedCashFlows:
    """Compute exact remaining cash flows, year times, accrued interest, and discounting mode."""
    sched = schedule if schedule is not None else generate_schedule(term_sheet, calendar=calendar)
    is_continuous = term_sheet.compounding == CompoundingConvention.CONTINUOUS
    comp_freq = term_sheet.effective_compounding_frequency

    if settlement_date == term_sheet.maturity_date:
        return PricedCashFlows(
            settlement_date=settlement_date,
            times=(),
            amounts=(),
            accrued_interest=Decimal("0"),
            use_simple_interest=False,
            compounding_freq=comp_freq,
            is_continuous=is_continuous,
            at_maturity=True,
        )

    if term_sheet.frequency == Frequency.ZERO:
        p0 = sched.periods[0]
        icma_freq = 1 if term_sheet.day_count.value == "ACT/ACT ICMA" else None
        t_mat = year_fraction(
            settlement_date,
            term_sheet.maturity_date,
            term_sheet.day_count,
            ref_start=term_sheet.issue_date,
            ref_end=term_sheet.maturity_date,
            freq=icma_freq,
            is_maturity=True,
            as_decimal=True,
        )
        assert isinstance(t_mat, Decimal)
        use_simple = term_sheet.compounding == CompoundingConvention.SIMPLE
        return PricedCashFlows(
            settlement_date=settlement_date,
            times=(t_mat,),
            amounts=(p0.principal,),
            accrued_interest=Decimal("0"),
            use_simple_interest=use_simple,
            compounding_freq=comp_freq,
            is_continuous=is_continuous,
            at_maturity=False,
        )

    remaining = tuple(
        p
        for p in sched.periods
        if p.accrual_end > settlement_date and p.payment_date > settlement_date
    )
    if not remaining:
        return PricedCashFlows(
            settlement_date=settlement_date,
            times=(),
            amounts=(),
            accrued_interest=Decimal("0"),
            use_simple_interest=False,
            compounding_freq=comp_freq,
            is_continuous=is_continuous,
            at_maturity=True,
        )

    cur = sched.current_period(settlement_date)
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        if cur is not None and term_sheet.coupon_rate > Decimal("0"):
            acc_frac = year_fraction(
                cur.accrual_start,
                settlement_date,
                term_sheet.day_count,
                ref_start=cur.ref_start,
                ref_end=cur.ref_end,
                freq=int(term_sheet.frequency),
                is_maturity=cur.is_final,
                as_decimal=True,
            )
            assert isinstance(acc_frac, Decimal)
            accrued = term_sheet.face_value * term_sheet.coupon_rate * acc_frac
        elif cur is not None:
            acc_frac = year_fraction(
                cur.accrual_start,
                settlement_date,
                term_sheet.day_count,
                ref_start=cur.ref_start,
                ref_end=cur.ref_end,
                freq=int(term_sheet.frequency),
                is_maturity=cur.is_final,
                as_decimal=True,
            )
            assert isinstance(acc_frac, Decimal)
            accrued = Decimal("0")
        else:
            acc_frac = Decimal("0")
            accrued = Decimal("0")

        times: list[Decimal] = []
        amounts: list[Decimal] = []
        if cur is not None and cur == remaining[0]:
            t_running = max(Decimal("0"), cur.accrual_fraction - acc_frac)
            times.append(t_running)
            amounts.append(remaining[0].total_cash_flow)
            for p in remaining[1:]:
                t_running = t_running + p.accrual_fraction
                times.append(t_running)
                amounts.append(p.total_cash_flow)
        else:
            t_running = max(
                Decimal("0"), (cur.accrual_fraction - acc_frac) if cur else Decimal("0")
            )
            for p in remaining:
                t_running = t_running + p.accrual_fraction
                times.append(t_running)
                amounts.append(p.total_cash_flow)

    use_simple = term_sheet.compounding == CompoundingConvention.SIMPLE or (
        len(remaining) == 1 and not is_continuous
    )
    return PricedCashFlows(
        settlement_date=settlement_date,
        times=tuple(times),
        amounts=tuple(amounts),
        accrued_interest=accrued,
        use_simple_interest=use_simple,
        compounding_freq=comp_freq,
        is_continuous=is_continuous,
        at_maturity=False,
    )
