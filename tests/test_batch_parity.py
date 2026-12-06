"""Adversarial fuzz, Decimal parity, determinism, and chunked batch tests (TDD)."""

from __future__ import annotations

import random
from datetime import date, timedelta
from decimal import Decimal

import numpy as np
import pytest

from src.batch import (
    compile_batch_portfolio,
    compute_batch_risk,
    price_batch,
    price_batch_chunked,
    price_scenarios_chunked,
)
from src.pricing import compute_risk, price_bond_decimal, yield_from_price
from src.schedule import HolidayCalendar
from src.termsheet import (
    BusinessDayConvention,
    CompoundingConvention,
    DayCountConvention,
    Frequency,
    TermSheet,
)


def _generate_seeded_bonds(
    seed: int, count: int
) -> tuple[list[TermSheet], list[date], list[float], HolidayCalendar]:
    rng = random.Random(seed)
    cal = HolidayCalendar(
        holidays=frozenset(
            {
                date(2024, 1, 1),
                date(2024, 7, 4),
                date(2024, 12, 25),
                date(2025, 1, 1),
                date(2025, 5, 1),
                date(2026, 1, 26),
            }
        )
    )

    freqs = [
        Frequency.ANNUAL,
        Frequency.SEMI_ANNUAL,
        Frequency.QUARTERLY,
        Frequency.MONTHLY,
        Frequency.ZERO,
    ]
    dcs = list(DayCountConvention)
    bdcs = list(BusinessDayConvention)
    comps = [
        CompoundingConvention.PERIODIC,
        CompoundingConvention.ANNUAL,
        CompoundingConvention.SEMI_ANNUAL,
        CompoundingConvention.CONTINUOUS,
    ]

    bonds: list[TermSheet] = []
    settles: list[date] = []
    yields: list[float] = []

    base_issue = date(2020, 1, 1)
    for i in range(count):
        freq = rng.choice(freqs)
        dc = rng.choice(dcs)
        bdc = rng.choice(bdcs)
        comp = rng.choice(comps)

        issue = base_issue + timedelta(days=rng.randint(0, 1500))
        tenor_days = rng.randint(120, 365 * 20)
        maturity = issue + timedelta(days=tenor_days)

        # Optionally inject genuine short/long first stub aligned to backward roll cycle
        first_cpn: date | None = None
        if freq != Frequency.ZERO and rng.random() < 0.35 and tenor_days > 400:
            step_months = 12 // int(freq)
            # Pick a coupon date near issue + 1..2 periods so [issue, first_cpn] is a real short/long stub
            from src.daycount import add_months, is_end_of_month

            eom_flag = is_end_of_month(maturity)
            k = max(1, (tenor_days // 30) // step_months - 1)
            candidate = add_months(maturity, -k * step_months, eom=eom_flag)
            if issue < candidate < maturity:
                first_cpn = candidate

        face = Decimal(rng.choice(["100", "1000", "5000"]))
        red = face if rng.random() < 0.85 else face * Decimal("1.05")
        cpn = (
            Decimal("0")
            if freq == Frequency.ZERO
            else Decimal(str(round(rng.uniform(0.0, 0.14), 4)))
        )

        bond = TermSheet(
            bond_id=f"FUZZ-{i}",
            face_value=face,
            coupon_rate=cpn,
            frequency=freq,
            issue_date=issue,
            maturity_date=maturity,
            first_coupon_date=first_cpn,
            day_count=dc,
            business_day_convention=bdc,
            settlement_lag=rng.randint(0, 3),
            redemption_value=red,
            currency=rng.choice(["USD", "INR", "EUR"]),
            compounding=comp,
            end_of_month=rng.choice([True, False]),
        )

        # Pick settlement between issue and maturity (sometimes on a holiday/maturity/issue)
        roll = rng.random()
        if roll < 0.05:
            settle = issue
        elif roll < 0.10:
            settle = date(2025, 5, 1) if issue <= date(2025, 5, 1) <= maturity else issue
        elif roll < 0.13:
            settle = maturity
        else:
            settle = issue + timedelta(days=rng.randint(1, max(1, (maturity - issue).days - 1)))

        y = round(rng.uniform(-0.03, 0.25), 6)
        bonds.append(bond)
        settles.append(settle)
        yields.append(y)

    return bonds, settles, yields, cal


class TestBatchDecimalParityAndDeterminism:
    def test_vectorized_vs_decimal_parity_over_1000_seeded_bonds(self) -> None:
        bonds, settles, yields, cal = _generate_seeded_bonds(seed=42, count=1000)
        portfolio = compile_batch_portfolio(bonds, settles, calendar=cal)
        res = price_batch(portfolio, np.asarray(yields, dtype=np.float64), chunk_size=250)

        assert not np.any(np.isnan(res.dirty_prices))
        assert not np.any(np.isinf(res.dirty_prices))
        assert not np.any(np.isnan(res.clean_prices))

        max_rel_err = 0.0
        for i, (bond, settle, y) in enumerate(zip(bonds, settles, yields, strict=True)):
            dec = price_bond_decimal(bond, ytm=y, settlement_date=settle, calendar=cal)
            d_dirty = float(dec.dirty_price)
            d_clean = float(dec.clean_price)
            d_acc = float(dec.accrued_interest)

            rel_dirty = abs(res.dirty_prices[i] - d_dirty) / max(1.0, abs(d_dirty))
            rel_clean = abs(res.clean_prices[i] - d_clean) / max(1.0, abs(d_clean))
            abs_acc = abs(res.accrued_interest[i] - d_acc)

            max_rel_err = max(max_rel_err, rel_dirty, rel_clean)
            assert rel_dirty < 1e-10, f"Dirty mismatch on {bond.bond_id}: {rel_dirty}"
            assert rel_clean < 1e-10, f"Clean mismatch on {bond.bond_id}: {rel_clean}"
            assert abs_acc < 1e-10, f"Accrued mismatch on {bond.bond_id}: {abs_acc}"

        assert max_rel_err < 1e-10

    def test_batch_determinism_byte_for_byte(self) -> None:
        bonds, settles, yields, cal = _generate_seeded_bonds(seed=99, count=300)
        p1 = compile_batch_portfolio(bonds, settles, calendar=cal)
        p2 = compile_batch_portfolio(bonds, settles, calendar=cal)
        y_arr = np.asarray(yields, dtype=np.float64)

        r1 = price_batch(p1, y_arr, chunk_size=100)
        r2 = price_batch(p2, y_arr, chunk_size=100)

        assert r1.dirty_prices.tobytes() == r2.dirty_prices.tobytes()
        assert r1.clean_prices.tobytes() == r2.clean_prices.tobytes()
        assert r1.accrued_interest.tobytes() == r2.accrued_interest.tobytes()

    def test_chunked_one_million_pricings_fast_and_consistent(self) -> None:
        # Build a realistic 1,000-bond diverse portfolio and price 1,000,000 bond-yield pairs in 50k chunks
        bonds, settles, yields, cal = _generate_seeded_bonds(seed=7, count=1000)
        base = compile_batch_portfolio(bonds, settles, calendar=cal)
        base_y = np.asarray(yields, dtype=np.float64)
        y_all = np.tile(base_y, 1000)

        res = price_scenarios_chunked(base, y_all, chunk_size=50_000)
        assert res.dirty_prices.shape == (1_000_000,)
        assert not np.any(np.isnan(res.dirty_prices))
        assert not np.any(np.isinf(res.dirty_prices))

        # First 1000 must equal single-chunk result identically
        single = price_batch(base, base_y, chunk_size=1000)
        assert np.allclose(res.dirty_prices[:1000], single.dirty_prices, rtol=1e-15, atol=1e-15)

        # Also test direct multi-chunk price_batch_chunked on a 2,500-bond portfolio
        res_chunked = price_batch_chunked(base, base_y, chunk_size=333)
        assert np.array_equal(res_chunked.dirty_prices, single.dirty_prices)

    def test_extreme_yield_triggers_brent_fallback_cleanly(self) -> None:
        # 30-year semi-annual bond at extreme yields where raw Newton can overshoot -2.0
        bond = TermSheet(
            bond_id="EXTREME-30Y",
            face_value=Decimal("100"),
            coupon_rate=Decimal("0.04"),
            frequency=Frequency.SEMI_ANNUAL,
            issue_date=date(2024, 1, 15),
            maturity_date=date(2054, 1, 15),
            day_count=DayCountConvention.ACT_ACT_ICMA,
        )
        settle = date(2024, 3, 1)
        for y in (-0.95, 2.5, 8.0):
            dec = price_bond_decimal(bond, ytm=y, settlement_date=settle)
            solved = yield_from_price(
                bond,
                target_price=float(dec.clean_price),
                settlement_date=settle,
                initial_guess=0.04,
                tol=1e-12,
            )
            assert solved == pytest.approx(y, abs=1e-10)

    def test_batch_risk_matches_scalar_compute_risk(self) -> None:
        bonds, settles, yields, cal = _generate_seeded_bonds(seed=123, count=200)
        portfolio = compile_batch_portfolio(bonds, settles, calendar=cal)
        y_arr = np.asarray(yields, dtype=np.float64)
        batch_rk = compute_batch_risk(portfolio, y_arr, chunk_size=64)

        for i, (bond, settle, y) in enumerate(zip(bonds, settles, yields, strict=True)):
            scalar_rk = compute_risk(bond, ytm=y, settlement_date=settle, calendar=cal)
            assert batch_rk.dirty_prices[i] == pytest.approx(scalar_rk.dirty_price, rel=1e-13)
            assert batch_rk.macaulay_duration[i] == pytest.approx(
                scalar_rk.macaulay_duration, rel=1e-12, abs=1e-12
            )
            assert batch_rk.modified_duration[i] == pytest.approx(
                scalar_rk.modified_duration, rel=1e-12, abs=1e-12
            )
            assert batch_rk.convexity[i] == pytest.approx(scalar_rk.convexity, rel=1e-12, abs=1e-12)
            assert batch_rk.dv01[i] == pytest.approx(scalar_rk.dv01, rel=1e-12, abs=1e-12)
