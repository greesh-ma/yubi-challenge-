"""Unit and invariant tests for TermSheet validation, HolidayCalendar, and Schedule generation."""

from datetime import date
from decimal import Decimal

import pytest

from src.exceptions import ScheduleError, ValidationError
from src.schedule import HolidayCalendar, generate_schedule
from src.termsheet import (
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    TermSheet,
)


def _make_bond(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "bond_id": "TEST-1",
        "face_value": Decimal("1000"),
        "coupon_rate": Decimal("0.05"),
        "frequency": Frequency.SEMI_ANNUAL,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2026, 1, 15),
        "day_count": DayCountConvention.ACT_ACT_ICMA,
        "business_day_convention": BusinessDayConvention.MODIFIED_FOLLOWING,
        "settlement_lag": 2,
        "redemption_value": Decimal("1000"),
        "currency": "USD",
    }
    defaults.update(overrides)
    return TermSheet.from_dict(defaults)


class TestTermSheetValidation:
    def test_valid_bond_constructs(self) -> None:
        bond = _make_bond()
        assert bond.face_value == Decimal("1000")
        assert bond.frequency == Frequency.SEMI_ANNUAL

    @pytest.mark.parametrize(
        "bad_fields",
        [
            {"face_value": Decimal("0")},
            {"face_value": Decimal("-100")},
            {"redemption_value": Decimal("0")},
            {"coupon_rate": Decimal("-0.01")},
            {"issue_date": date(2026, 1, 15), "maturity_date": date(2026, 1, 15)},
            {"issue_date": date(2027, 1, 15), "maturity_date": date(2026, 1, 15)},
            {"first_coupon_date": date(2024, 1, 15)},
            {"first_coupon_date": date(2026, 2, 1)},
            {"frequency": Frequency.ZERO, "coupon_rate": Decimal("0.05")},
            {"settlement_lag": -1},
            {"currency": "US"},
            {"coupon_rate": float("nan")},
            {"face_value": float("inf")},
        ],
    )
    def test_invalid_termsheet_raises_validation_error(self, bad_fields: dict[str, object]) -> None:
        with pytest.raises(ValidationError):
            _make_bond(**bad_fields)


class TestHolidayCalendarAndBDC:
    def test_following_modified_following_preceding(self) -> None:
        # 2024-06-30 is Sunday; 2024-06-29 is Saturday; 2024-07-01 is Monday
        cal = HolidayCalendar(holidays=frozenset({date(2024, 7, 1)}))
        sun = date(2024, 6, 30)
        assert cal.adjust(sun, BusinessDayConvention.UNADJUSTED) == sun
        # Following skips Sunday + Jul 1 holiday -> Jul 2
        assert cal.adjust(sun, BusinessDayConvention.FOLLOWING) == date(2024, 7, 2)
        # Modified Following would cross into July, so rolls back to Friday Jun 28
        assert cal.adjust(sun, BusinessDayConvention.MODIFIED_FOLLOWING) == date(2024, 6, 28)
        # Preceding -> Friday Jun 28
        assert cal.adjust(sun, BusinessDayConvention.PRECEDING) == date(2024, 6, 28)

    def test_settlement_lag_skips_weekends_and_holidays(self) -> None:
        # Friday 2024-07-05 + T+2 with Monday Jul 8 holiday -> Tuesday Jul 9 (1) -> Wednesday Jul 10 (2)
        cal = HolidayCalendar(holidays=frozenset({date(2024, 7, 8)}))
        assert cal.add_business_days(date(2024, 7, 5), 2) == date(2024, 7, 10)


class TestScheduleGenerator:
    def test_regular_semiannual_schedule(self) -> None:
        bond = _make_bond(business_day_convention=BusinessDayConvention.UNADJUSTED)
        sched = generate_schedule(bond)
        assert len(sched.periods) == 4
        dates = [p.payment_date for p in sched.periods]
        assert dates == [
            date(2024, 7, 15),
            date(2025, 1, 15),
            date(2025, 7, 15),
            date(2026, 1, 15),
        ]
        # Total cash flows = face + sum(coupons)
        total_cf = sum((p.coupon_amount + p.principal for p in sched.periods), Decimal("0"))
        assert total_cf == Decimal("1000") + Decimal("4") * Decimal("25")
        assert sched.periods[-1].principal == Decimal("1000")
        assert all(p.principal == Decimal("0") for p in sched.periods[:-1])

    def test_eom_backward_stepping_handles_feb_29(self) -> None:
        bond = _make_bond(
            issue_date=date(2023, 8, 31),
            maturity_date=date(2025, 2, 28),
            day_count=DayCountConvention.THIRTY_360_US,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
            end_of_month=True,
        )
        sched = generate_schedule(bond)
        # Backward from 2025-02-28 with EOM -> 2024-08-31, 2024-02-29, 2023-08-31
        assert [p.accrual_end for p in sched.periods] == [
            date(2024, 2, 29),
            date(2024, 8, 31),
            date(2025, 2, 28),
        ]
        assert sched.periods[0].accrual_start == date(2023, 8, 31)

    def test_short_first_stub_period(self) -> None:
        # Regular dates back from 2026-01-15: 2025-07-15, 2025-01-15, 2024-07-15
        # Issue 2024-04-15 -> short first coupon to 2024-07-15
        bond = _make_bond(
            issue_date=date(2024, 4, 15),
            first_coupon_date=date(2024, 7, 15),
            maturity_date=date(2026, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        sched = generate_schedule(bond)
        assert len(sched.periods) == 4
        first = sched.periods[0]
        assert first.accrual_start == date(2024, 4, 15)
        assert first.accrual_end == date(2024, 7, 15)
        assert first.is_stub is True
        # Coupon should be strictly less than regular 25.00
        assert Decimal("0") < first.coupon_amount < Decimal("25")

    def test_long_first_stub_period(self) -> None:
        # Issue 2023-11-15, First Coupon 2024-07-15, Maturity 2026-01-15
        bond = _make_bond(
            issue_date=date(2023, 11, 15),
            first_coupon_date=date(2024, 7, 15),
            maturity_date=date(2026, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        sched = generate_schedule(bond)
        first = sched.periods[0]
        assert first.accrual_start == date(2023, 11, 15)
        assert first.accrual_end == date(2024, 7, 15)
        assert first.is_stub is True
        assert first.coupon_amount > Decimal("25")

    def test_zero_coupon_schedule(self) -> None:
        bond = _make_bond(
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            business_day_convention=BusinessDayConvention.UNADJUSTED,
        )
        sched = generate_schedule(bond)
        assert len(sched.periods) == 1
        assert sched.periods[0].coupon_amount == Decimal("0")
        assert sched.periods[0].principal == Decimal("1000")
        assert sched.periods[0].payment_date == date(2026, 1, 15)

    def test_colliding_adjusted_payment_dates_raise_schedule_error(self) -> None:
        # Monthly bond where unaligned first_coupon_date (Sat Mar 11) and next coupon (Mon Mar 13)
        # both adjust to Mon Mar 13 under FOLLOWING.
        bond = _make_bond(
            frequency=Frequency.MONTHLY,
            issue_date=date(2023, 1, 15),
            first_coupon_date=date(2023, 3, 11),
            maturity_date=date(2024, 3, 13),
            business_day_convention=BusinessDayConvention.FOLLOWING,
            end_of_month=False,
        )
        with pytest.raises(ScheduleError):
            generate_schedule(bond)
