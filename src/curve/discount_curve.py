"""Zero-rate and discount-factor market curves with deterministic interpolation."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from enum import Enum
from pathlib import Path

import numpy as np

from src.daycount.conventions import year_fraction
from src.exceptions import CurveError
from src.pricing.common import extract_remaining_cashflows, resolve_settlement_date
from src.pricing.scalar_pricer import PriceResult
from src.schedule.calendar import HolidayCalendar
from src.termsheet.models import CompoundingConvention, DayCountConvention, TermSheet


class InterpolationMethod(str, Enum):
    """Supported curve interpolation schemes."""

    LINEAR_ZERO = "linear_zero"
    LOG_LINEAR_DF = "log_linear_df"

    @classmethod
    def parse(cls, value: InterpolationMethod | str) -> InterpolationMethod:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise CurveError(f"Invalid interpolation method: {value!r}")
        norm = value.strip().lower().replace("-", "_")
        if norm in ("linear_zero", "linear"):
            return cls.LINEAR_ZERO
        if norm in ("log_linear_df", "log_linear", "loglinear"):
            return cls.LOG_LINEAR_DF
        raise CurveError(f"Unsupported curve interpolation method: {value!r}")


def _rate_to_df(rate: float, t: float, compounding: CompoundingConvention) -> float:
    if t == 0.0:
        return 1.0
    if compounding == CompoundingConvention.CONTINUOUS:
        return math.exp(-rate * t)
    if compounding == CompoundingConvention.ANNUAL:
        m = 1.0
    elif compounding == CompoundingConvention.SEMI_ANNUAL:
        m = 2.0
    elif compounding == CompoundingConvention.SIMPLE:
        denom = 1.0 + rate * t
        if denom <= 0.0:
            raise CurveError(f"Invalid simple zero rate {rate} at t={t}")
        return 1.0 / denom
    else:
        m = 1.0
    base = 1.0 + rate / m
    if base <= 0.0:
        raise CurveError(f"Invalid zero rate {rate} for compounding {compounding}")
    return base ** (-m * t)


def _df_to_continuous_rate(df: float, t: float) -> float:
    if t == 0.0:
        return 0.0
    return -math.log(df) / t


@dataclass(frozen=True)
class DiscountCurve:
    """Immutable discount curve supporting linear zero-rate and log-linear DF interpolation."""

    valuation_date: date
    tenors: tuple[float, ...]
    zero_rates: tuple[float, ...]
    dfs: tuple[float, ...]
    interpolation: InterpolationMethod = InterpolationMethod.LINEAR_ZERO
    compounding: CompoundingConvention = CompoundingConvention.CONTINUOUS
    day_count: DayCountConvention = DayCountConvention.ACT_365_FIXED

    def __post_init__(self) -> None:
        if len(self.tenors) == 0:
            raise CurveError("DiscountCurve requires at least one tenor point")
        if len(self.tenors) != len(self.zero_rates) or len(self.tenors) != len(self.dfs):
            raise CurveError("tenors, zero_rates, and dfs must have equal lengths")
        prev = -1.0
        for t, r, d in zip(self.tenors, self.zero_rates, self.dfs, strict=True):
            if not (math.isfinite(t) and math.isfinite(r) and math.isfinite(d)):
                raise CurveError("Curve points must be finite")
            if t < 0.0 or t <= prev:
                raise CurveError(
                    f"Curve tenors must be >= 0 and strictly increasing; got {self.tenors}"
                )
            if d <= 0.0:
                raise CurveError(f"Discount factors must be > 0, got {d} at t={t}")
            if t == 0.0 and abs(d - 1.0) > 1e-12:
                raise CurveError(f"Discount factor at t=0 must be 1.0, got {d}")
            prev = t

    @classmethod
    def from_zero_rates(
        cls,
        valuation_date: date,
        points: Sequence[tuple[float, float]],
        interpolation: InterpolationMethod | str = InterpolationMethod.LINEAR_ZERO,
        compounding: CompoundingConvention | str = CompoundingConvention.CONTINUOUS,
        day_count: DayCountConvention | str = DayCountConvention.ACT_365_FIXED,
    ) -> DiscountCurve:
        if not points:
            raise CurveError("At least one (tenor, zero_rate) point is required")
        interp = InterpolationMethod.parse(interpolation)
        comp = CompoundingConvention.parse(compounding)
        dc = DayCountConvention.parse(day_count)

        tenors = tuple(float(t) for t, _ in points)
        rates = tuple(float(r) for _, r in points)
        dfs = tuple(_rate_to_df(r, t, comp) for t, r in zip(tenors, rates, strict=True))
        return cls(
            valuation_date=valuation_date,
            tenors=tenors,
            zero_rates=rates,
            dfs=dfs,
            interpolation=interp,
            compounding=comp,
            day_count=dc,
        )

    @classmethod
    def from_discount_factors(
        cls,
        valuation_date: date,
        points: Sequence[tuple[float, float]],
        interpolation: InterpolationMethod | str = InterpolationMethod.LOG_LINEAR_DF,
        day_count: DayCountConvention | str = DayCountConvention.ACT_365_FIXED,
    ) -> DiscountCurve:
        if not points:
            raise CurveError("At least one (tenor, discount_factor) point is required")
        interp = InterpolationMethod.parse(interpolation)
        dc = DayCountConvention.parse(day_count)

        tenors = tuple(float(t) for t, _ in points)
        dfs = tuple(float(d) for _, d in points)
        for t, d in zip(tenors, dfs, strict=True):
            if not (math.isfinite(t) and math.isfinite(d)) or d <= 0.0:
                raise CurveError(f"Invalid discount factor point ({t}, {d})")
        rates = tuple(_df_to_continuous_rate(d, t) for t, d in zip(tenors, dfs, strict=True))
        return cls(
            valuation_date=valuation_date,
            tenors=tenors,
            zero_rates=rates,
            dfs=dfs,
            interpolation=interp,
            compounding=CompoundingConvention.CONTINUOUS,
            day_count=dc,
        )

    @classmethod
    def from_json(cls, json_path: str | Path) -> DiscountCurve:
        path = Path(json_path)
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CurveError(f"Failed to load curve file {path}: {exc}") from exc

        val_date = date.fromisoformat(payload["valuation_date"])
        interp = payload.get("interpolation", "linear_zero")
        dc = payload.get("day_count", "ACT/365 Fixed")
        if "zero_rates" in payload:
            pts = [(float(p["tenor"]), float(p["rate"])) for p in payload["zero_rates"]]
            comp = payload.get("compounding", "Continuous")
            return cls.from_zero_rates(
                val_date, pts, interpolation=interp, compounding=comp, day_count=dc
            )
        if "discount_factors" in payload:
            pts = [(float(p["tenor"]), float(p["df"])) for p in payload["discount_factors"]]
            return cls.from_discount_factors(val_date, pts, interpolation=interp, day_count=dc)
        raise CurveError("Curve JSON must define 'zero_rates' or 'discount_factors'")

    def zero_rate(self, t: float) -> float:
        """Evaluate interpolated zero rate at tenor `t` (in years)."""
        if not math.isfinite(t) or t < 0.0:
            raise CurveError(f"Tenor must be finite and >= 0, got {t}")
        if self.interpolation == InterpolationMethod.LINEAR_ZERO:
            return float(np.interp(t, self.tenors, self.zero_rates))
        if t == 0.0:
            return self.zero_rates[0]
        df = self.discount_factor(t)
        return -math.log(df) / t

    def discount_factor(self, t: float) -> float:
        """Evaluate discount factor `DF(t)` at tenor `t` (in years)."""
        if not math.isfinite(t) or t < 0.0:
            raise CurveError(f"Tenor must be finite and >= 0, got {t}")
        if t == 0.0:
            return 1.0
        if self.interpolation == InterpolationMethod.LINEAR_ZERO:
            r = float(np.interp(t, self.tenors, self.zero_rates))
            return _rate_to_df(r, t, self.compounding)

        # LOG_LINEAR_DF: anchor at (0.0, ln(1.0)=0.0) if first tenor > 0
        if self.tenors[0] > 0.0:
            xs = (0.0, *self.tenors)
            ln_dfs = (0.0, *(math.log(d) for d in self.dfs))
        else:
            xs = self.tenors
            ln_dfs = tuple(math.log(d) for d in self.dfs)

        if t <= xs[-1]:
            ln_df = float(np.interp(t, xs, ln_dfs))
            return math.exp(ln_df)
        # Flat continuous zero rate extrapolation past last tenor
        last_rate = -ln_dfs[-1] / xs[-1] if xs[-1] > 0.0 else 0.0
        return math.exp(-last_rate * t)

    def discount_factors(self, times: np.ndarray) -> np.ndarray:
        """Vectorized discount factor evaluation across `times`."""
        t_arr = np.asarray(times, dtype=np.float64)
        if np.any(~np.isfinite(t_arr)) or np.any(t_arr < 0.0):
            raise CurveError("All curve tenors must be finite and >= 0")
        return np.array(
            [self.discount_factor(float(t)) for t in t_arr.ravel()], dtype=np.float64
        ).reshape(t_arr.shape)


def price_bond_from_curve(
    term_sheet: TermSheet,
    curve: DiscountCurve,
    settlement_date: date | None = None,
    trade_date: date | None = None,
    calendar: HolidayCalendar | None = None,
) -> PriceResult:
    """Price a bond by discounting remaining cash flows on a zero/discount curve."""
    settle = resolve_settlement_date(
        term_sheet,
        settlement_date=settlement_date,
        trade_date=trade_date,
        calendar=calendar,
    )
    if settle < curve.valuation_date:
        raise CurveError(
            f"settlement_date ({settle}) precedes curve valuation_date ({curve.valuation_date})"
        )

    cf = extract_remaining_cashflows(term_sheet, settlement_date=settle, calendar=calendar)
    if cf.at_maturity:
        red = float(term_sheet.effective_redemption)
        return PriceResult(
            bond_id=term_sheet.bond_id,
            settlement_date=settle,
            dirty_price=red,
            clean_price=red,
            accrued_interest=0.0,
        )

    t_settle = float(year_fraction(curve.valuation_date, settle, curve.day_count))
    df_settle = curve.discount_factor(t_settle)

    dirty = 0.0
    for t_cf, amt in zip(cf.times, cf.amounts, strict=True):
        df_cf = curve.discount_factor(t_settle + float(t_cf))
        dirty += float(amt) * (df_cf / df_settle)

    accrued = float(cf.accrued_interest)
    return PriceResult(
        bond_id=term_sheet.bond_id,
        settlement_date=settle,
        dirty_price=dirty,
        clean_price=dirty - accrued,
        accrued_interest=accrued,
    )
