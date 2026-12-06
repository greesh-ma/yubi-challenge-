"""Tests for DiscountCurve interpolation, curve pricing, and Price Elasticity of Demand."""

from datetime import date
from decimal import Decimal

import numpy as np
import pytest

from src.curve import DiscountCurve, InterpolationMethod, price_bond_from_curve
from src.elasticity import (
    IsoelasticDemand,
    LogitDemand,
    fit_isoelastic_ols,
    fit_logit_order_book,
    optimize_issuance,
    yield_demand_sensitivity,
)
from src.exceptions import CurveError, ElasticityError
from src.pricing import price_bond
from src.termsheet import (
    BusinessDayConvention,
    CompoundingConvention,
    DayCountConvention,
    Frequency,
    TermSheet,
)


def _sample_bond() -> TermSheet:
    return TermSheet(
        bond_id="CURVE-BOND",
        face_value=Decimal("100"),
        coupon_rate=Decimal("0.05"),
        frequency=Frequency.SEMI_ANNUAL,
        issue_date=date(2024, 1, 15),
        maturity_date=date(2028, 1, 15),
        day_count=DayCountConvention.ACT_ACT_ICMA,
        business_day_convention=BusinessDayConvention.UNADJUSTED,
        compounding=CompoundingConvention.CONTINUOUS,
    )


class TestDiscountCurve:
    def test_linear_zero_interpolation_and_flat_curve_parity(self) -> None:
        curve = DiscountCurve.from_zero_rates(
            valuation_date=date(2024, 1, 15),
            points=[(0.5, 0.04), (2.0, 0.05), (5.0, 0.06)],
            interpolation=InterpolationMethod.LINEAR_ZERO,
        )
        assert curve.discount_factor(0.0) == pytest.approx(1.0)
        # At t=1.25 (midpoint of 0.5 and 2.0), zero rate = 0.045
        assert curve.zero_rate(1.25) == pytest.approx(0.045, rel=1e-12)
        assert curve.discount_factor(1.25) == pytest.approx(np.exp(-0.045 * 1.25), rel=1e-12)

        # Flat curve at 5% continuous must match scalar continuous YTM pricer
        flat_curve = DiscountCurve.from_zero_rates(
            valuation_date=date(2024, 1, 15),
            points=[(0.5, 0.05), (5.0, 0.05)],
            interpolation=InterpolationMethod.LINEAR_ZERO,
        )
        bond = _sample_bond()
        c_res = price_bond_from_curve(bond, flat_curve, settlement_date=date(2024, 1, 15))
        y_res = price_bond(bond, ytm=0.05, settlement_date=date(2024, 1, 15))
        assert c_res.dirty_price == pytest.approx(y_res.dirty_price, rel=1e-12)
        assert c_res.clean_price == pytest.approx(y_res.clean_price, rel=1e-12)

    def test_log_linear_df_interpolation(self) -> None:
        t1, t2 = 1.0, 3.0
        df1, df2 = 0.96, 0.86
        curve = DiscountCurve.from_discount_factors(
            valuation_date=date(2024, 1, 15),
            points=[(t1, df1), (t2, df2)],
            interpolation=InterpolationMethod.LOG_LINEAR_DF,
        )
        # At midpoint t=2.0, DF = sqrt(df1 * df2)
        assert curve.discount_factor(2.0) == pytest.approx(np.sqrt(df1 * df2), rel=1e-12)
        # At t=0.5 (between origin DF=1.0 and t1=1.0), DF = sqrt(df1)
        assert curve.discount_factor(0.5) == pytest.approx(np.sqrt(df1), rel=1e-12)

    def test_invalid_curve_rejected(self) -> None:
        with pytest.raises(CurveError):
            DiscountCurve.from_zero_rates(date(2024, 1, 15), [(2.0, 0.05), (1.0, 0.04)])
        with pytest.raises(CurveError):
            DiscountCurve.from_discount_factors(date(2024, 1, 15), [(1.0, -0.5)])


class TestPriceElasticityOfDemand:
    def test_isoelastic_model_and_ols_recovery(self) -> None:
        true_e = -1.8
        p0, q0 = 100.0, 1_000_000.0
        prices = np.array([94.0, 96.0, 98.0, 100.0, 102.0, 104.0, 106.0])
        quantities = q0 * (prices / p0) ** true_e
        fit = fit_isoelastic_ols(prices, quantities)
        assert fit.elasticity == pytest.approx(true_e, abs=1e-12)
        assert fit.std_error == pytest.approx(0.0, abs=1e-12)
        assert fit.r_squared == pytest.approx(1.0, abs=1e-12)
        assert fit.model.demand(100.0) == pytest.approx(q0, rel=1e-11)
        assert fit.model.clearing_price(q0) == pytest.approx(100.0, rel=1e-11)

    def test_logit_order_book_fit_recovers_parameters_deterministically(self) -> None:
        q_max = 10_000_000.0
        true_alpha = 20.0
        true_beta = -0.20  # Q(100) = 0.5 * Qmax, e(100) = -10.0
        prices = np.linspace(90.0, 110.0, 21)
        quantities = q_max / (1.0 + np.exp(-(true_alpha + true_beta * prices)))

        fit1 = fit_logit_order_book(prices, quantities, q_max=q_max)
        fit2 = fit_logit_order_book(prices, quantities, q_max=q_max)
        assert fit1.alpha == fit2.alpha
        assert fit1.beta == fit2.beta
        assert fit1.alpha == pytest.approx(true_alpha, rel=1e-6)
        assert fit1.beta == pytest.approx(true_beta, rel=1e-6)
        assert fit1.model.q_max == q_max
        assert fit1.pseudo_r_squared > 0.999999
        assert fit1.model.elasticity_at(100.0) == pytest.approx(-10.0, rel=1e-6)

    def test_yield_demand_sensitivity_links_modified_duration(self) -> None:
        bond = _sample_bond()
        model = IsoelasticDemand(p0=100.0, q0=5_000_000.0, elasticity=-2.5)
        sens = yield_demand_sensitivity(
            term_sheet=bond,
            ytm=0.05,
            demand_model=model,
            settlement_date=date(2024, 1, 15),
        )
        # yield_semi_elasticity = -e(P) * D_mod > 0 when e < 0
        expected_semi = -model.elasticity_at(sens.bond_price) * sens.modified_duration
        assert sens.yield_semi_elasticity == pytest.approx(expected_semi, rel=1e-12)
        assert sens.yield_semi_elasticity > 0.0

    def test_issuance_optimizer_evaluates_both_clearing_kink_and_interior_optimum(self) -> None:
        # Logit curve: Qmax = 1000, alpha = 10, beta = -0.1
        # At e(P) = -1: -0.1 * P * (1 - sigma(10 - 0.1*P)) = -1
        model = LogitDemand(q_max=1000.0, alpha=10.0, beta=-0.1)

        # Case A: Large issuance target (Q_issue = 900) -> clearing price is low (~78),
        # while interior e = -1 optimum is higher (~92), so interior_e_minus_1 binds!
        opt_interior = optimize_issuance(model, q_issue=900.0, p_min=60.0, p_max=130.0)
        assert opt_interior.binding_regime == "interior_e_minus_1"
        assert opt_interior.interior_unit_elastic_price is not None
        assert opt_interior.elasticity_at_optimum == pytest.approx(-1.0, abs=1e-9)
        assert opt_interior.optimal_price > opt_interior.clearing_price  # type: ignore[operator]
        assert opt_interior.optimal_revenue >= opt_interior.clearing_revenue

        # Case B: Small issuance target (Q_issue = 200) -> clearing price is high (~113.86),
        # above interior e=-1 (~92), so clearing_kink binds!
        opt_kink = optimize_issuance(model, q_issue=200.0, p_min=60.0, p_max=130.0)
        assert opt_kink.binding_regime == "clearing_kink"
        assert opt_kink.optimal_price == pytest.approx(opt_kink.clearing_price, rel=1e-12)
        assert opt_kink.optimal_revenue == pytest.approx(opt_kink.clearing_revenue, rel=1e-12)

    def test_elasticity_rejects_bad_inputs(self) -> None:
        with pytest.raises(ElasticityError):
            fit_isoelastic_ols(np.array([100.0, 100.0, 100.0]), np.array([10.0, 20.0, 30.0]))
        with pytest.raises(ElasticityError):
            fit_logit_order_book(np.array([95.0, 100.0]), np.array([120.0, 100.0]), q_max=100.0)
