"""Core pricing, YTM solver, and risk invariant tests (TDD)."""

from datetime import date
from decimal import Decimal

import pytest

from src.exceptions import ConvergenceError, ValidationError
from src.pricing import (
    compute_risk,
    price_bond,
    price_bond_decimal,
    yield_from_price,
)
from src.schedule import HolidayCalendar, generate_schedule
from src.termsheet import (
    BusinessDayConvention,
    CompoundingConvention,
    DayCountConvention,
    Frequency,
    TermSheet,
)


def _bond(**overrides: object) -> TermSheet:
    defaults: dict[str, object] = {
        "bond_id": "CORE-1",
        "face_value": Decimal("100"),
        "coupon_rate": Decimal("0.06"),
        "frequency": Frequency.SEMI_ANNUAL,
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "day_count": DayCountConvention.ACT_ACT_ICMA,
        "business_day_convention": BusinessDayConvention.UNADJUSTED,
        "settlement_lag": 2,
        "redemption_value": Decimal("100"),
        "currency": "USD",
    }
    defaults.update(overrides)
    return TermSheet.from_dict(defaults)


class TestCorePricingInvariants:
    def test_par_invariant_coupon_equals_yield(self) -> None:
        for dc in (
            DayCountConvention.ACT_ACT_ICMA,
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
        ):
            bond = _bond(day_count=dc, coupon_rate=Decimal("0.06"))
            res = price_bond(bond, ytm=0.06, settlement_date=date(2024, 1, 15))
            assert res.accrued_interest == pytest.approx(0.0, abs=1e-14)
            assert res.clean_price == pytest.approx(100.0, rel=1e-12, abs=1e-12)
            assert res.dirty_price == pytest.approx(100.0, rel=1e-12, abs=1e-12)

            # Also on a subsequent coupon date
            res_mid = price_bond(bond, ytm=0.06, settlement_date=date(2025, 7, 15))
            assert res_mid.accrued_interest == pytest.approx(0.0, abs=1e-14)
            assert res_mid.clean_price == pytest.approx(100.0, rel=1e-12, abs=1e-12)

    def test_clean_plus_accrued_equals_dirty_and_accrued_bounds(self) -> None:
        bond = _bond()
        sched = generate_schedule(bond)
        coupon = float(sched.periods[1].coupon_amount)
        for d in (
            date(2024, 1, 15),
            date(2024, 3, 20),
            date(2024, 7, 14),
            date(2024, 7, 15),
            date(2026, 11, 2),
        ):
            res = price_bond(bond, ytm=0.0525, settlement_date=d)
            assert res.clean_price + res.accrued_interest == pytest.approx(
                res.dirty_price, rel=1e-14, abs=1e-14
            )
            assert 0.0 <= res.accrued_interest <= coupon + 1e-12

    def test_zero_coupon_closed_form(self) -> None:
        bond = _bond(
            face_value=Decimal("1000"),
            redemption_value=Decimal("1000"),
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCountConvention.ACT_365_FIXED,
            compounding=CompoundingConvention.SEMI_ANNUAL,
        )
        settle = date(2024, 1, 15)
        y = 0.05
        f = 2
        t = (date(2029, 1, 15) - settle).days / 365.0
        expected = 1000.0 / ((1.0 + y / f) ** (f * t))
        res = price_bond(bond, ytm=y, settlement_date=settle)
        assert res.accrued_interest == 0.0
        assert res.dirty_price == pytest.approx(expected, rel=1e-13)
        assert res.clean_price == pytest.approx(expected, rel=1e-13)

    def test_monotonicity_across_yield_range(self) -> None:
        bond = _bond()
        settle = date(2024, 4, 10)
        yields = [-0.03, -0.005, 0.0, 0.02, 0.06, 0.12, 0.45]
        prices = [price_bond(bond, ytm=y, settlement_date=settle).dirty_price for y in yields]
        assert all(prices[i] > prices[i + 1] for i in range(len(prices) - 1))

    def test_pull_to_par_converges_at_maturity(self) -> None:
        # Premium bond (coupon 8% vs yield 4%) and discount bond (coupon 3% vs yield 7%)
        prem = _bond(coupon_rate=Decimal("0.08"))
        disc = _bond(coupon_rate=Decimal("0.03"))
        dates = [
            date(2024, 1, 15),
            date(2026, 1, 15),
            date(2028, 1, 15),
            date(2028, 12, 15),
            date(2029, 1, 14),
        ]
        prem_clean = [price_bond(prem, ytm=0.04, settlement_date=d).clean_price for d in dates]
        disc_clean = [price_bond(disc, ytm=0.07, settlement_date=d).clean_price for d in dates]
        assert prem_clean[0] > 100.0 and prem_clean[-1] == pytest.approx(100.0, abs=0.05)
        assert disc_clean[0] < 100.0 and disc_clean[-1] == pytest.approx(100.0, abs=0.05)
        # On maturity date itself
        at_mat = price_bond(prem, ytm=0.04, settlement_date=date(2029, 1, 15))
        assert at_mat.clean_price == pytest.approx(100.0, abs=1e-14)
        assert at_mat.accrued_interest == pytest.approx(0.0, abs=1e-14)

    def test_final_coupon_period_uses_simple_interest(self) -> None:
        bond = _bond(
            issue_date=date(2024, 1, 15),
            maturity_date=date(2025, 1, 15),
            coupon_rate=Decimal("0.06"),
            frequency=Frequency.SEMI_ANNUAL,
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        # Within final period [2024-07-15, 2025-01-15] (184 days)
        settle = date(2024, 10, 15)  # 92 days in, 92 days left -> w = 0.5 -> t0 = 0.25 yr
        y = 0.08
        res = price_bond(bond, ytm=y, settlement_date=settle)
        expected_dirty = 103.0 / (1.0 + y * 0.25)
        assert res.dirty_price == pytest.approx(expected_dirty, rel=1e-13)

    def test_decimal_scalar_parity(self) -> None:
        bond = _bond(
            face_value=Decimal("1000"),
            redemption_value=Decimal("1000"),
            coupon_rate=Decimal("0.0575"),
            day_count=DayCountConvention.THIRTY_360_US,
        )
        settle = date(2024, 4, 22)
        f_res = price_bond(bond, ytm=0.0635, settlement_date=settle)
        d_res = price_bond_decimal(bond, ytm=Decimal("0.0635"), settlement_date=settle)
        assert abs(f_res.dirty_price - float(d_res.dirty_price)) / float(d_res.dirty_price) < 1e-13
        assert abs(f_res.clean_price - float(d_res.clean_price)) / float(d_res.clean_price) < 1e-13
        assert abs(f_res.accrued_interest - float(d_res.accrued_interest)) < 1e-12

    def test_settlement_on_holiday_and_long_maturity_30y(self) -> None:
        cal = HolidayCalendar(holidays=frozenset({date(2025, 5, 1)}))
        bond = _bond(
            issue_date=date(2020, 1, 15),
            maturity_date=date(2055, 1, 15),  # 35 years
            business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
        )
        res = price_bond(
            bond,
            ytm=0.045,
            settlement_date=date(2025, 5, 1),  # explicit holiday
            calendar=cal,
        )
        assert res.dirty_price > 0.0
        assert res.clean_price + res.accrued_interest == pytest.approx(res.dirty_price, rel=1e-14)

    def test_settlement_out_of_bounds_rejected(self) -> None:
        bond = _bond()
        with pytest.raises(ValidationError):
            price_bond(bond, ytm=0.05, settlement_date=date(2023, 12, 31))
        with pytest.raises(ValidationError):
            price_bond(bond, ytm=0.05, settlement_date=date(2029, 1, 16))


class TestYTMSolverAndRisk:
    @pytest.mark.parametrize(
        "y_true",
        [-0.04, -0.005, 0.0, 0.001, 0.05, 0.06, 0.15, 0.85],
    )
    def test_ytm_round_trip_regular_and_stub_bonds(self, y_true: float) -> None:
        bond = _bond(
            issue_date=date(2024, 4, 1),
            first_coupon_date=date(2024, 7, 15),
            maturity_date=date(2030, 1, 15),
        )
        settle = date(2024, 5, 20)
        p = price_bond(bond, ytm=y_true, settlement_date=settle)
        y_solved = yield_from_price(
            bond,
            target_price=p.clean_price,
            settlement_date=settle,
            price_type="clean",
            tol=1e-12,
        )
        assert y_solved == pytest.approx(y_true, abs=1e-10)

    def test_ytm_round_trip_final_period_and_zero_coupon(self) -> None:
        zcb = _bond(
            coupon_rate=Decimal("0"),
            frequency=Frequency.ZERO,
            day_count=DayCountConvention.ACT_365_FIXED,
        )
        settle = date(2025, 6, 1)
        for y in (-0.02, 0.0, 0.075, 0.35):
            p = price_bond(zcb, ytm=y, settlement_date=settle)
            assert yield_from_price(zcb, p.clean_price, settlement_date=settle) == pytest.approx(
                y, abs=1e-10
            )

        # Final period coupon bond
        short_bond = _bond(issue_date=date(2024, 1, 15), maturity_date=date(2025, 1, 15))
        p_final = price_bond(short_bond, ytm=0.09, settlement_date=date(2024, 11, 1))
        assert yield_from_price(
            short_bond, p_final.clean_price, settlement_date=date(2024, 11, 1)
        ) == pytest.approx(0.09, abs=1e-10)

    def test_ytm_invalid_price_raises_convergence_or_validation_error(self) -> None:
        bond = _bond()
        with pytest.raises((ConvergenceError, ValidationError)):
            yield_from_price(
                bond, target_price=-10.0, settlement_date=date(2024, 3, 1), price_type="dirty"
            )

    @pytest.mark.parametrize(
        "compounding",
        [
            CompoundingConvention.PERIODIC,
            CompoundingConvention.ANNUAL,
            CompoundingConvention.CONTINUOUS,
        ],
    )
    def test_analytic_vs_finite_difference_duration_convexity_dv01(
        self, compounding: CompoundingConvention
    ) -> None:
        bond = _bond(compounding=compounding)
        settle = date(2024, 4, 10)
        y = 0.055
        h = 1e-6

        risk = compute_risk(bond, ytm=y, settlement_date=settle)
        p0 = price_bond(bond, ytm=y, settlement_date=settle).dirty_price
        p_up = price_bond(bond, ytm=y + h, settlement_date=settle).dirty_price
        p_dn = price_bond(bond, ytm=y - h, settlement_date=settle).dirty_price

        fd_mod_dur = -(p_up - p_dn) / (2.0 * h * p0)
        fd_convexity = (p_up - 2.0 * p0 + p_dn) / (h * h * p0)
        fd_dv01 = -(p_up - p_dn) / (2.0 * h) * 1e-4

        assert risk.macaulay_duration > 0.0
        assert risk.modified_duration == pytest.approx(fd_mod_dur, rel=1e-6)
        assert risk.convexity > 0.0
        assert risk.convexity == pytest.approx(fd_convexity, rel=1e-4)
        assert risk.dv01 == pytest.approx(fd_dv01, rel=1e-6)
