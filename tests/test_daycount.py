"""Unit and reference-case tests for all 7 day-count conventions."""

from datetime import date
from decimal import Decimal

import pytest

from src.daycount import day_count, year_fraction
from src.exceptions import ValidationError
from src.termsheet import DayCountConvention


class TestActConventions:
    def test_act_360_basic_and_leap(self) -> None:
        d1 = date(2024, 1, 1)
        d2 = date(2024, 7, 1)
        assert day_count(d1, d2, DayCountConvention.ACT_360) == 182
        yf = year_fraction(d1, d2, DayCountConvention.ACT_360)
        assert yf == pytest.approx(182 / 360, rel=1e-15)

    def test_act_365_fixed_ignores_leap_year(self) -> None:
        d1 = date(2024, 1, 1)
        d2 = date(2025, 1, 1)
        assert day_count(d1, d2, DayCountConvention.ACT_365_FIXED) == 366
        yf = year_fraction(d1, d2, DayCountConvention.ACT_365_FIXED)
        assert yf == pytest.approx(366 / 365, rel=1e-15)

    def test_act_act_isda_same_non_leap_year(self) -> None:
        d1 = date(2023, 3, 1)
        d2 = date(2023, 9, 1)
        assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(
            184 / 365, rel=1e-15
        )

    def test_act_act_isda_same_leap_year(self) -> None:
        d1 = date(2024, 1, 1)
        d2 = date(2025, 1, 1)
        assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(
            1.0, rel=1e-15
        )

    def test_act_act_isda_across_year_boundary_isda_example(self) -> None:
        # ISDA 2006 4.16(b): split across Dec 31 -> 2023 (365) and 2024 (366)
        d1 = date(2023, 12, 30)
        d2 = date(2024, 1, 2)
        # 2 days in 2023 (Dec 30, Dec 31) + 1 day in 2024 (Jan 1)
        expected = 2 / 365 + 1 / 366
        assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(
            expected, rel=1e-15
        )

    def test_act_act_isda_multi_year_leap_bridge(self) -> None:
        d1 = date(2023, 7, 1)
        d2 = date(2025, 7, 1)
        # 184/365 in 2023 + 1.0 full leap year 2024 + 181/365 in 2025 = 2.0
        expected = 184 / 365 + 1.0 + 181 / 365
        assert year_fraction(d1, d2, DayCountConvention.ACT_ACT_ISDA) == pytest.approx(
            expected, rel=1e-15
        )


class TestActActIcma:
    def test_icma_regular_semiannual_period(self) -> None:
        ref_start = date(2024, 1, 15)
        ref_end = date(2024, 7, 15)
        # Full regular coupon period -> exact 1/2 = 0.5
        yf = year_fraction(
            ref_start,
            ref_end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
            freq=2,
        )
        assert yf == pytest.approx(0.5, rel=1e-15)

    def test_icma_accrued_within_leap_period(self) -> None:
        # ICMA Rule 251: days in period (2024-01-15 to 2024-07-15) = 182
        ref_start = date(2024, 1, 15)
        ref_end = date(2024, 7, 15)
        settle = date(2024, 3, 1)  # 46 days from Jan 15 in leap year 2024
        yf = year_fraction(
            ref_start,
            settle,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
            freq=2,
        )
        assert yf == pytest.approx(46 / (2 * 182), rel=1e-15)

    def test_icma_short_stub_uses_notional_period(self) -> None:
        # Issue 2024-04-01, First Coupon 2024-07-01, semi-annual -> notional period Jan 1 to Jul 1 (182 days)
        ref_start = date(2024, 1, 1)
        ref_end = date(2024, 7, 1)
        issue = date(2024, 4, 1)  # 91 days to Jul 1
        yf = year_fraction(
            issue,
            ref_end,
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=ref_start,
            ref_end=ref_end,
            freq=2,
        )
        assert yf == pytest.approx(91 / (2 * 182), rel=1e-15)

    def test_icma_long_stub_multi_quasi_periods(self) -> None:
        # Long first coupon: issue 2023-11-01, first coupon 2024-07-01, semi-annual
        # Quasi-periods backwards from 2024-07-01: [2024-01-01, 2024-07-01] (182d) and [2023-07-01, 2024-01-01] (184d)
        # Overlap with [2023-11-01, 2024-01-01] = 61d; overlap with [2024-01-01, 2024-07-01] = 182d
        yf = year_fraction(
            date(2023, 11, 1),
            date(2024, 7, 1),
            DayCountConvention.ACT_ACT_ICMA,
            ref_start=date(2024, 1, 1),
            ref_end=date(2024, 7, 1),
            freq=2,
        )
        expected = 61 / (2 * 184) + 182 / (2 * 182)
        assert yf == pytest.approx(expected, rel=1e-15)

    def test_icma_requires_reference_or_freq(self) -> None:
        with pytest.raises(ValidationError):
            year_fraction(date(2024, 1, 1), date(2024, 7, 1), DayCountConvention.ACT_ACT_ICMA)


class TestThirty360Variants:
    def test_30_360_us_month_ends_and_feb_eom(self) -> None:
        # 2023-02-28 to 2023-08-31 -> Feb EOM -> 30, Aug 31 -> 30 => 180 days (0.5 yr)
        assert (
            day_count(date(2023, 2, 28), date(2023, 8, 31), DayCountConvention.THIRTY_360_US) == 180
        )
        # Leap Feb 29 to Aug 31 -> 180 days
        assert (
            day_count(date(2024, 2, 29), date(2024, 8, 31), DayCountConvention.THIRTY_360_US) == 180
        )
        # Feb 28 (non-leap) to Feb 29 (leap) -> both Feb EOM => 360 days
        assert (
            day_count(date(2023, 2, 28), date(2024, 2, 29), DayCountConvention.THIRTY_360_US) == 360
        )
        # Jan 31 to Feb 28 -> d1=30, d2=28 (d2 not adjusted unless d1 is Feb EOM) => 28 days
        assert (
            day_count(date(2023, 1, 31), date(2023, 2, 28), DayCountConvention.THIRTY_360_US) == 28
        )
        # Mar 30 to Mar 31 -> d1=30, d2=30 => 0 days
        assert (
            day_count(date(2023, 3, 30), date(2023, 3, 31), DayCountConvention.THIRTY_360_US) == 0
        )
        # Mar 29 to Mar 31 -> d1=29, d2 stays 31 => 2 days
        assert (
            day_count(date(2023, 3, 29), date(2023, 3, 31), DayCountConvention.THIRTY_360_US) == 2
        )

    def test_30e_360_eurobond(self) -> None:
        # Eurobond changes 31 -> 30 independently, never changes Feb 28/29
        assert (
            day_count(date(2023, 2, 28), date(2023, 8, 31), DayCountConvention.THIRTY_E_360) == 182
        )
        assert (
            day_count(date(2024, 2, 29), date(2024, 8, 31), DayCountConvention.THIRTY_E_360) == 181
        )
        assert day_count(date(2023, 3, 29), date(2023, 3, 31), DayCountConvention.THIRTY_E_360) == 1
        assert (
            day_count(date(2023, 1, 31), date(2023, 3, 31), DayCountConvention.THIRTY_E_360) == 60
        )

    def test_30e_360_isda(self) -> None:
        # ISDA 4.16(h): EOM of any month -> 30, EXCEPT d2 at maturity in Feb keeps 28/29
        assert (
            day_count(
                date(2024, 2, 29),
                date(2024, 8, 31),
                DayCountConvention.THIRTY_E_360_ISDA,
                is_maturity=False,
            )
            == 180
        )
        # Non-maturity Feb EOM as d2 -> becomes 30
        assert (
            day_count(
                date(2023, 8, 31),
                date(2024, 2, 29),
                DayCountConvention.THIRTY_E_360_ISDA,
                is_maturity=False,
            )
            == 180
        )
        # Maturity Feb EOM as d2 -> stays 29 (or 28)
        assert (
            day_count(
                date(2023, 8, 31),
                date(2024, 2, 29),
                DayCountConvention.THIRTY_E_360_ISDA,
                is_maturity=True,
            )
            == 179
        )

    def test_zero_and_invalid_order_and_decimal_parity(self) -> None:
        d = date(2024, 5, 15)
        for conv in DayCountConvention:
            if conv == DayCountConvention.ACT_ACT_ICMA:
                assert (
                    year_fraction(
                        d, d, conv, ref_start=date(2024, 1, 15), ref_end=date(2024, 7, 15), freq=2
                    )
                    == 0.0
                )
            else:
                assert day_count(d, d, conv) == 0
                assert year_fraction(d, d, conv) == 0.0

        with pytest.raises(ValidationError):
            day_count(date(2024, 5, 2), date(2024, 5, 1), DayCountConvention.ACT_360)

        yf_dec = year_fraction(
            date(2024, 1, 1),
            date(2024, 4, 1),
            DayCountConvention.ACT_360,
            as_decimal=True,
        )
        assert isinstance(yf_dec, Decimal)
        assert yf_dec == Decimal(91) / Decimal(360)
