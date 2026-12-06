"""Chunked vectorized NumPy batch pricing and risk engine."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from src.exceptions import ValidationError
from src.pricing.common import extract_remaining_cashflows, resolve_settlement_date
from src.schedule.calendar import HolidayCalendar
from src.termsheet.models import TermSheet

MODE_PERIODIC = 0
MODE_CONTINUOUS = 1
MODE_SIMPLE = 2
MODE_AT_MATURITY = 3

DEFAULT_CHUNK_SIZE = 50_000


@dataclass(frozen=True)
class BatchPortfolio:
    """Contiguous Structure-of-Arrays (SoA) cash-flow representation for batch pricing."""

    times: np.ndarray
    amounts: np.ndarray
    accrued: np.ndarray
    comp_freq: np.ndarray
    mode: np.ndarray
    at_maturity_redemption: np.ndarray

    def __post_init__(self) -> None:
        n = self.times.shape[0]
        if self.times.ndim != 2 or self.amounts.shape != self.times.shape:
            raise ValidationError("times and amounts must be 2D arrays of matching shape")
        for arr in (self.accrued, self.comp_freq, self.mode, self.at_maturity_redemption):
            if arr.shape != (n,):
                raise ValidationError("BatchPortfolio 1D arrays must match number of bonds")

    @property
    def size(self) -> int:
        return int(self.times.shape[0])

    @property
    def max_cashflows(self) -> int:
        return int(self.times.shape[1])


@dataclass(frozen=True)
class BatchPriceResult:
    """Vectorized batch pricing outputs."""

    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interest: np.ndarray


@dataclass(frozen=True)
class BatchRiskResult:
    """Vectorized batch pricing and risk outputs."""

    dirty_prices: np.ndarray
    clean_prices: np.ndarray
    accrued_interest: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray


def compile_batch_portfolio(
    term_sheets: Sequence[TermSheet],
    settlement_dates: Sequence[date] | date | None = None,
    trade_dates: Sequence[date] | date | None = None,
    calendar: HolidayCalendar | None = None,
    calendars_by_name: dict[str, HolidayCalendar] | None = None,
) -> BatchPortfolio:
    """Compile heterogeneous TermSheets into padded contiguous NumPy SoA arrays."""
    n = len(term_sheets)
    if n == 0:
        raise ValidationError("Cannot compile an empty bond portfolio")

    extracted = []
    max_cf = 0
    for i, ts in enumerate(term_sheets):
        cal = (
            calendars_by_name.get(ts.holiday_calendar, calendar)
            if calendars_by_name is not None
            else calendar
        )
        s_date = settlement_dates[i] if isinstance(settlement_dates, Sequence) else settlement_dates
        t_date = trade_dates[i] if isinstance(trade_dates, Sequence) else trade_dates
        resolved = resolve_settlement_date(
            ts, settlement_date=s_date, trade_date=t_date, calendar=cal
        )
        cf = extract_remaining_cashflows(ts, settlement_date=resolved, calendar=cal)
        extracted.append((ts, cf))
        if len(cf.times) > max_cf:
            max_cf = len(cf.times)

    cols = max(1, max_cf)
    times = np.zeros((n, cols), dtype=np.float64)
    amounts = np.zeros((n, cols), dtype=np.float64)
    accrued = np.zeros(n, dtype=np.float64)
    comp_freq = np.ones(n, dtype=np.float64)
    mode = np.zeros(n, dtype=np.int8)
    at_mat_red = np.zeros(n, dtype=np.float64)

    for i, (ts, cf) in enumerate(extracted):
        accrued[i] = float(cf.accrued_interest)
        if cf.at_maturity:
            mode[i] = MODE_AT_MATURITY
            at_mat_red[i] = float(ts.effective_redemption)
            continue

        k = len(cf.times)
        if k > 0:
            times[i, :k] = [float(t) for t in cf.times]
            amounts[i, :k] = [float(a) for a in cf.amounts]

        if cf.is_continuous:
            mode[i] = MODE_CONTINUOUS
        elif cf.use_simple_interest:
            mode[i] = MODE_SIMPLE
        else:
            mode[i] = MODE_PERIODIC
            comp_freq[i] = float(cf.compounding_freq)

    return BatchPortfolio(
        times=times,
        amounts=amounts,
        accrued=accrued,
        comp_freq=comp_freq,
        mode=mode,
        at_maturity_redemption=at_mat_red,
    )


def _validate_chunk_yields(
    yields: np.ndarray,
    times: np.ndarray,
    comp_freq: np.ndarray,
    mode: np.ndarray,
) -> None:
    if not np.all(np.isfinite(yields)):
        raise ValidationError("Batch yields contain NaN or infinity")

    m0 = mode == MODE_PERIODIC
    if np.any(m0):
        if np.any(1.0 + yields[m0] / comp_freq[m0] <= 0.0):
            raise ValidationError("Batch contains periodic yield outside domain (1 + y/m <= 0)")

    m2 = mode == MODE_SIMPLE
    if np.any(m2):
        if np.any(1.0 + yields[m2] * times[m2, 0] <= 0.0):
            raise ValidationError("Batch contains simple yield outside domain (1 + y*t <= 0)")


def _price_chunk(
    times: np.ndarray,
    amounts: np.ndarray,
    accrued: np.ndarray,
    comp_freq: np.ndarray,
    mode: np.ndarray,
    at_mat_red: np.ndarray,
    yields: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _validate_chunk_yields(yields, times, comp_freq, mode)
    n = yields.shape[0]

    # Fast path when all rows in chunk share periodic compounding
    if np.all(mode == MODE_PERIODIC):
        rate = yields / comp_freq
        scale = -comp_freq * np.log1p(rate)
        df = np.exp(scale[:, None] * times)
        dirty = np.einsum("ij,ij->i", amounts, df)
        clean = dirty - accrued
        return dirty, clean, accrued.copy()

    dirty = np.zeros(n, dtype=np.float64)

    m0 = mode == MODE_PERIODIC
    if np.any(m0):
        rate = yields[m0] / comp_freq[m0]
        scale = -comp_freq[m0] * np.log1p(rate)
        df0 = np.exp(scale[:, None] * times[m0])
        dirty[m0] = np.einsum("ij,ij->i", amounts[m0], df0)

    m1 = mode == MODE_CONTINUOUS
    if np.any(m1):
        df1 = np.exp((-yields[m1])[:, None] * times[m1])
        dirty[m1] = np.einsum("ij,ij->i", amounts[m1], df1)

    m2 = mode == MODE_SIMPLE
    if np.any(m2):
        df2 = 1.0 / (1.0 + yields[m2][:, None] * times[m2])
        dirty[m2] = np.einsum("ij,ij->i", amounts[m2], df2)

    m3 = mode == MODE_AT_MATURITY
    if np.any(m3):
        dirty[m3] = at_mat_red[m3]

    clean = dirty - accrued
    return dirty, clean, accrued.copy()


def price_batch_chunked(
    portfolio: BatchPortfolio,
    yields: np.ndarray | Sequence[float],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> BatchPriceResult:
    """Price a compiled BatchPortfolio in fixed-size chunks to bound peak memory."""
    if chunk_size <= 0:
        raise ValidationError(f"chunk_size must be > 0, got {chunk_size}")
    y_arr = np.ascontiguousarray(yields, dtype=np.float64)
    n = portfolio.size
    if y_arr.shape != (n,):
        raise ValidationError(f"Expected yields shape ({n},), got {y_arr.shape}")

    dirty_out = np.empty(n, dtype=np.float64)
    clean_out = np.empty(n, dtype=np.float64)
    accrued_out = np.empty(n, dtype=np.float64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        d_c, c_c, a_c = _price_chunk(
            portfolio.times[start:end],
            portfolio.amounts[start:end],
            portfolio.accrued[start:end],
            portfolio.comp_freq[start:end],
            portfolio.mode[start:end],
            portfolio.at_maturity_redemption[start:end],
            y_arr[start:end],
        )
        dirty_out[start:end] = d_c
        clean_out[start:end] = c_c
        accrued_out[start:end] = a_c

    return BatchPriceResult(
        dirty_prices=dirty_out,
        clean_prices=clean_out,
        accrued_interest=accrued_out,
    )


def price_batch(
    portfolio: BatchPortfolio,
    yields: np.ndarray | Sequence[float],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> BatchPriceResult:
    """Alias for chunked vectorized batch pricing."""
    return price_batch_chunked(portfolio, yields=yields, chunk_size=chunk_size)


def price_scenarios_chunked(
    base_portfolio: BatchPortfolio,
    yields: np.ndarray | Sequence[float],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> BatchPriceResult:
    """Price N yield scenarios cycling across `base_portfolio` in memory-bounded chunks.

    For `N = 1,000,000` yields over `M = 1,000` bonds, only `chunk_size` (default 50,000)
    cash-flow rows are materialized in RAM at any instant.
    """
    if chunk_size <= 0:
        raise ValidationError(f"chunk_size must be > 0, got {chunk_size}")
    y_arr = np.ascontiguousarray(yields, dtype=np.float64)
    if y_arr.ndim != 1 or y_arr.shape[0] == 0:
        raise ValidationError("yields must be a non-empty 1D array")

    total = int(y_arr.shape[0])
    m = base_portfolio.size
    dirty_out = np.empty(total, dtype=np.float64)
    clean_out = np.empty(total, dtype=np.float64)
    accrued_out = np.empty(total, dtype=np.float64)

    for start in range(0, total, chunk_size):
        end = min(start + chunk_size, total)
        idx = np.arange(start, end, dtype=np.int64) % m
        d_c, c_c, a_c = _price_chunk(
            base_portfolio.times[idx],
            base_portfolio.amounts[idx],
            base_portfolio.accrued[idx],
            base_portfolio.comp_freq[idx],
            base_portfolio.mode[idx],
            base_portfolio.at_maturity_redemption[idx],
            y_arr[start:end],
        )
        dirty_out[start:end] = d_c
        clean_out[start:end] = c_c
        accrued_out[start:end] = a_c

    return BatchPriceResult(
        dirty_prices=dirty_out,
        clean_prices=clean_out,
        accrued_interest=accrued_out,
    )


def compute_batch_risk(
    portfolio: BatchPortfolio,
    yields: np.ndarray | Sequence[float],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
) -> BatchRiskResult:
    """Compute vectorized price and analytical risk sensitivities in chunks."""
    if chunk_size <= 0:
        raise ValidationError(f"chunk_size must be > 0, got {chunk_size}")
    y_arr = np.ascontiguousarray(yields, dtype=np.float64)
    n = portfolio.size
    if y_arr.shape != (n,):
        raise ValidationError(f"Expected yields shape ({n},), got {y_arr.shape}")

    dirty_out = np.empty(n, dtype=np.float64)
    clean_out = np.empty(n, dtype=np.float64)
    accrued_out = np.empty(n, dtype=np.float64)
    mac_out = np.zeros(n, dtype=np.float64)
    mod_out = np.zeros(n, dtype=np.float64)
    conv_out = np.zeros(n, dtype=np.float64)
    dv01_out = np.zeros(n, dtype=np.float64)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        t_c = portfolio.times[start:end]
        a_c = portfolio.amounts[start:end]
        acc_c = portfolio.accrued[start:end]
        f_c = portfolio.comp_freq[start:end]
        m_c = portfolio.mode[start:end]
        red_c = portfolio.at_maturity_redemption[start:end]
        y_c = y_arr[start:end]

        _validate_chunk_yields(y_c, t_c, f_c, m_c)
        b = end - start
        pv = np.zeros(b, dtype=np.float64)
        dp = np.zeros(b, dtype=np.float64)
        d2p = np.zeros(b, dtype=np.float64)
        tw_pv = np.zeros(b, dtype=np.float64)

        m0 = m_c == MODE_PERIODIC
        if np.any(m0):
            f0 = f_c[m0]
            rate = y_c[m0] / f0
            inv_base = 1.0 / (1.0 + rate)
            scale = -f0 * np.log1p(rate)
            df0 = np.exp(scale[:, None] * t_c[m0])
            cf_pv0 = a_c[m0] * df0
            t0 = t_c[m0]
            pv[m0] = cf_pv0.sum(axis=1)
            tw0 = (t0 * cf_pv0).sum(axis=1)
            tw_pv[m0] = tw0
            dp[m0] = -tw0 * inv_base
            d2p[m0] = (t0 * (t0 + 1.0 / f0[:, None]) * cf_pv0).sum(axis=1) * (inv_base * inv_base)

        m1 = m_c == MODE_CONTINUOUS
        if np.any(m1):
            t1 = t_c[m1]
            df1 = np.exp((-y_c[m1])[:, None] * t1)
            cf_pv1 = a_c[m1] * df1
            pv[m1] = cf_pv1.sum(axis=1)
            tw1 = (t1 * cf_pv1).sum(axis=1)
            tw_pv[m1] = tw1
            dp[m1] = -tw1
            d2p[m1] = (t1 * t1 * cf_pv1).sum(axis=1)

        m2 = m_c == MODE_SIMPLE
        if np.any(m2):
            t2 = t_c[m2]
            df2 = 1.0 / (1.0 + y_c[m2][:, None] * t2)
            cf_pv2 = a_c[m2] * df2
            pv[m2] = cf_pv2.sum(axis=1)
            tw_pv[m2] = (t2 * cf_pv2).sum(axis=1)
            dp[m2] = -(t2 * cf_pv2 * df2).sum(axis=1)
            d2p[m2] = (2.0 * t2 * t2 * cf_pv2 * df2 * df2).sum(axis=1)

        m3 = m_c == MODE_AT_MATURITY
        if np.any(m3):
            pv[m3] = red_c[m3]

        dirty_out[start:end] = pv
        accrued_out[start:end] = acc_c
        clean_out[start:end] = pv - acc_c

        active = ~m3
        if np.any(active):
            idx_a = np.arange(start, end)[active]
            mac_out[idx_a] = tw_pv[active] / pv[active]
            mod_out[idx_a] = -dp[active] / pv[active]
            conv_out[idx_a] = d2p[active] / pv[active]
            dv01_out[idx_a] = -dp[active] * 1e-4

    return BatchRiskResult(
        dirty_prices=dirty_out,
        clean_prices=clean_out,
        accrued_interest=accrued_out,
        macaulay_duration=mac_out,
        modified_duration=mod_out,
        convexity=conv_out,
        dv01=dv01_out,
    )
