"""Cash-flow schedule generation by backward stepping from maturity."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from functools import lru_cache

from src.daycount.conventions import (
    DECIMAL_PRECISION,
    add_months,
    is_end_of_month,
    year_fraction,
)
from src.exceptions import ScheduleError
from src.schedule.calendar import HolidayCalendar
from src.termsheet.models import Frequency, TermSheet


@dataclass(frozen=True)
class CashFlowPeriod:
    """A single bond accrual and cash-flow period."""

    period_index: int
    accrual_start: date
    accrual_end: date
    payment_date: date
    ref_start: date
    ref_end: date
    coupon_amount: Decimal
    principal: Decimal
    accrual_fraction: Decimal
    is_stub: bool
    is_final: bool

    @property
    def total_cash_flow(self) -> Decimal:
        return self.coupon_amount + self.principal


@dataclass(frozen=True)
class BondSchedule:
    """Complete deterministic schedule of coupon and principal cash flows."""

    periods: tuple[CashFlowPeriod, ...]

    def remaining_periods(self, settlement_date: date) -> tuple[CashFlowPeriod, ...]:
        """Return periods with payment_date strictly after `settlement_date`."""
        return tuple(p for p in self.periods if p.payment_date > settlement_date)

    def current_period(self, settlement_date: date) -> CashFlowPeriod | None:
        """Return the accrual period containing `settlement_date` (accrual_start <= settle < accrual_end)."""
        for p in self.periods:
            if p.accrual_start <= settlement_date < p.accrual_end:
                return p
        return None


def _build_unadjusted_dates(term_sheet: TermSheet) -> list[date]:
    """Step backward from maturity_date to build unadjusted accrual boundary dates."""
    freq_int = int(term_sheet.frequency)
    months_step = 12 // freq_int
    eom = term_sheet.end_of_month and is_end_of_month(term_sheet.maturity_date)

    anchor_stop = (
        term_sheet.first_coupon_date
        if term_sheet.first_coupon_date is not None
        else term_sheet.issue_date
    )

    back_dates: list[date] = [term_sheet.maturity_date]
    k = 1
    while True:
        d = add_months(term_sheet.maturity_date, -k * months_step, eom=eom)
        if d <= anchor_stop:
            break
        back_dates.append(d)
        k += 1

    back_dates.reverse()

    if term_sheet.first_coupon_date is not None and term_sheet.first_coupon_date < back_dates[0]:
        back_dates.insert(0, term_sheet.first_coupon_date)

    return [term_sheet.issue_date, *back_dates]


@lru_cache(maxsize=16384)
def generate_schedule(
    term_sheet: TermSheet,
    calendar: HolidayCalendar | None = None,
) -> BondSchedule:
    """Generate the full cash-flow schedule for `term_sheet` under `calendar`.

    Stepping backward from `maturity_date` preserves end-of-month rolling when
    `term_sheet.end_of_month` is enabled, detects short/long first stub periods,
    and adjusts payment dates using `term_sheet.business_day_convention`.
    """
    cal = calendar if calendar is not None else HolidayCalendar()

    if term_sheet.frequency == Frequency.ZERO:
        pay_date = cal.adjust(term_sheet.maturity_date, term_sheet.business_day_convention)
        icma_freq = 1 if term_sheet.day_count.value == "ACT/ACT ICMA" else None
        yf = year_fraction(
            term_sheet.issue_date,
            term_sheet.maturity_date,
            term_sheet.day_count,
            ref_start=term_sheet.issue_date,
            ref_end=term_sheet.maturity_date,
            freq=icma_freq,
            is_maturity=True,
            as_decimal=True,
        )
        assert isinstance(yf, Decimal)
        period = CashFlowPeriod(
            period_index=0,
            accrual_start=term_sheet.issue_date,
            accrual_end=term_sheet.maturity_date,
            payment_date=pay_date,
            ref_start=term_sheet.issue_date,
            ref_end=term_sheet.maturity_date,
            coupon_amount=Decimal("0"),
            principal=term_sheet.effective_redemption,
            accrual_fraction=yf,
            is_stub=False,
            is_final=True,
        )
        return BondSchedule(periods=(period,))

    boundaries = _build_unadjusted_dates(term_sheet)
    freq_int = int(term_sheet.frequency)
    months_step = 12 // freq_int
    periods: list[CashFlowPeriod] = []

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        annual_coupon = term_sheet.face_value * term_sheet.coupon_rate

        prev_pay: date | None = None
        num_periods = len(boundaries) - 1
        for idx in range(num_periods):
            acc_start = boundaries[idx]
            acc_end = boundaries[idx + 1]
            is_final = idx == num_periods - 1

            period_eom = term_sheet.end_of_month and is_end_of_month(acc_end)
            expected_start = add_months(acc_end, -months_step, eom=period_eom)
            is_stub = acc_start != expected_start
            ref_start = expected_start if is_stub else acc_start
            ref_end = acc_end

            yf = year_fraction(
                acc_start,
                acc_end,
                term_sheet.day_count,
                ref_start=ref_start,
                ref_end=ref_end,
                freq=freq_int,
                is_maturity=is_final,
                as_decimal=True,
            )
            assert isinstance(yf, Decimal)

            pay_date = cal.adjust(acc_end, term_sheet.business_day_convention)
            if prev_pay is not None and pay_date <= prev_pay:
                raise ScheduleError(
                    f"Non-increasing payment dates in schedule: {prev_pay} >= {pay_date}"
                )
            prev_pay = pay_date

            coupon_amt = annual_coupon * yf
            principal = term_sheet.effective_redemption if is_final else Decimal("0")

            periods.append(
                CashFlowPeriod(
                    period_index=idx,
                    accrual_start=acc_start,
                    accrual_end=acc_end,
                    payment_date=pay_date,
                    ref_start=ref_start,
                    ref_end=ref_end,
                    coupon_amount=coupon_amt,
                    principal=principal,
                    accrual_fraction=yf,
                    is_stub=is_stub,
                    is_final=is_final,
                )
            )

    return BondSchedule(periods=tuple(periods))
