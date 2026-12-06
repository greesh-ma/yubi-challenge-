"""Deterministic implementations of all 7 fixed-income day-count conventions.

Formulas follow ISDA 2006 Definitions (Section 4.16) and ICMA Rule 251.
All functions are pure and memoized on immutable date/enum arguments.
"""

from __future__ import annotations

import calendar
from datetime import date
from decimal import Decimal, localcontext
from functools import lru_cache

from src.exceptions import ValidationError
from src.termsheet.models import DayCountConvention

DECIMAL_PRECISION = 28


def is_leap_year(year: int) -> bool:
    """Return True if `year` is a Gregorian leap year."""
    return (year % 4 == 0 and year % 100 != 0) or (year % 400 == 0)


def days_in_year(year: int) -> int:
    """Return 366 for leap years and 365 otherwise."""
    return 366 if is_leap_year(year) else 365


def days_in_month(year: int, month: int) -> int:
    """Return the calendar number of days in `(year, month)`."""
    return calendar.monthrange(year, month)[1]


def is_end_of_month(d: date) -> bool:
    """Return True if `d` is the last calendar day of its month."""
    return d.day == days_in_month(d.year, d.month)


def add_months(anchor: date, delta_months: int, eom: bool = True) -> date:
    """Shift `anchor` by `delta_months` months, optionally preserving end-of-month."""
    total_months = (anchor.year * 12 + (anchor.month - 1)) + delta_months
    if total_months < 0:
        raise ValidationError(f"Date arithmetic underflow shifting {anchor} by {delta_months}m")
    year, zero_month = divmod(total_months, 12)
    month = zero_month + 1
    last_day = days_in_month(year, month)
    day = last_day if (eom and is_end_of_month(anchor)) else min(anchor.day, last_day)
    return date(year, month, day)


def _thirty_360_us_days(d1: date, d2: date) -> int:
    """30/360 US (SIA / Bond Basis with Feb EOM adjustment).

    Rules:
    1. If d1 is the last day of February and d2 is the last day of February -> d2_day = 30.
    2. If d1 is the last day of February -> d1_day = 30.
    3. If d2_day == 31 and d1_day >= 30 -> d2_day = 30.
    4. If d1_day == 31 -> d1_day = 30.
    """
    y1, m1, d1_day = d1.year, d1.month, d1.day
    y2, m2, d2_day = d2.year, d2.month, d2.day

    d1_feb_eom = m1 == 2 and is_end_of_month(d1)
    d2_feb_eom = m2 == 2 and is_end_of_month(d2)

    if d1_feb_eom and d2_feb_eom:
        d2_day = 30
    if d1_feb_eom:
        d1_day = 30
    if d2_day == 31 and d1_day >= 30:
        d2_day = 30
    if d1_day == 31:
        d1_day = 30

    return 360 * (y2 - y1) + 30 * (m2 - m1) + (d2_day - d1_day)


def _thirty_e_360_days(d1: date, d2: date) -> int:
    """30E/360 (Eurobond Basis / ISDA 2006 4.16(g)): 31 -> 30 independently."""
    d1_day = 30 if d1.day == 31 else d1.day
    d2_day = 30 if d2.day == 31 else d2.day
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (d2_day - d1_day)


def _thirty_e_360_isda_days(d1: date, d2: date, is_maturity: bool) -> int:
    """30E/360 ISDA (ISDA 2006 4.16(h)): EOM -> 30 except Feb EOM on maturity date."""
    d1_day = 30 if is_end_of_month(d1) else d1.day
    if is_end_of_month(d2) and not (d2.month == 2 and is_maturity):
        d2_day = 30
    else:
        d2_day = d2.day
    return 360 * (d2.year - d1.year) + 30 * (d2.month - d1.month) + (d2_day - d1_day)


def _act_act_isda_decimal(d1: date, d2: date) -> Decimal:
    """ACT/ACT ISDA (ISDA 2006 4.16(b)): sum(days_in_year_y / basis_y)."""
    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        y1, y2 = d1.year, d2.year
        if y1 == y2:
            return Decimal((d2 - d1).days) / Decimal(days_in_year(y1))
        days_y1 = (date(y1 + 1, 1, 1) - d1).days
        days_y2 = (d2 - date(y2, 1, 1)).days
        full_years = y2 - y1 - 1
        return (
            Decimal(days_y1) / Decimal(days_in_year(y1))
            + Decimal(full_years)
            + Decimal(days_y2) / Decimal(days_in_year(y2))
        )


def _act_act_icma_decimal(
    d1: date,
    d2: date,
    ref_start: date | None,
    ref_end: date | None,
    freq: int | None,
) -> Decimal:
    """ACT/ACT ICMA (Rule 251 / ISDA 2006 4.16(c)) with regular and stub period support."""
    if freq is None or freq not in (1, 2, 4, 12):
        raise ValidationError(
            "ACT/ACT ICMA requires coupon frequency in {1, 2, 4, 12}; got " f"{freq!r}"
        )

    months_step = 12 // freq

    if ref_start is not None and ref_end is not None:
        if ref_end <= ref_start:
            raise ValidationError(
                f"ACT/ACT ICMA requires ref_end ({ref_end}) > ref_start ({ref_start})"
            )
        if d1 >= ref_start and d2 <= ref_end:
            with localcontext() as ctx:
                ctx.prec = DECIMAL_PRECISION
                return Decimal((d2 - d1).days) / (
                    Decimal(freq) * Decimal((ref_end - ref_start).days)
                )

        eom = is_end_of_month(ref_start) and is_end_of_month(ref_end)
        intervals: list[tuple[date, date]] = [(ref_start, ref_end)]

        # Step backward from ref_start if d1 precedes ref_start (e.g. long stub)
        k = 1
        cur_end = ref_start
        while cur_end > d1:
            cur_start = add_months(ref_start, -k * months_step, eom=eom)
            intervals.append((cur_start, cur_end))
            cur_end = cur_start
            k += 1

        # Step forward from ref_end if d2 extends past ref_end
        k = 1
        cur_start = ref_end
        while cur_start < d2:
            cur_end = add_months(ref_end, k * months_step, eom=eom)
            intervals.append((cur_start, cur_end))
            cur_start = cur_end
            k += 1
    else:
        # Derive notional periods backwards from d2
        eom = is_end_of_month(d2)
        intervals = []
        k = 1
        cur_end = d2
        while cur_end > d1:
            cur_start = add_months(d2, -k * months_step, eom=eom)
            intervals.append((cur_start, cur_end))
            cur_end = cur_start
            k += 1

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        total = Decimal("0")
        freq_dec = Decimal(freq)
        for p_start, p_end in intervals:
            ov_start = max(d1, p_start)
            ov_end = min(d2, p_end)
            if ov_end > ov_start:
                period_days = Decimal((p_end - p_start).days)
                total += Decimal((ov_end - ov_start).days) / (freq_dec * period_days)
        return total


@lru_cache(maxsize=65536)
def day_count(
    d1: date,
    d2: date,
    convention: DayCountConvention | str,
    is_maturity: bool = False,
) -> int:
    """Compute the numerator day count between `d1` and `d2` (requiring `d1 <= d2`)."""
    conv = DayCountConvention.parse(convention)
    if d1 > d2:
        raise ValidationError(f"Start date ({d1}) must be <= end date ({d2})")
    if d1 == d2:
        return 0

    if conv == DayCountConvention.THIRTY_360_US:
        return _thirty_360_us_days(d1, d2)
    if conv == DayCountConvention.THIRTY_E_360:
        return _thirty_e_360_days(d1, d2)
    if conv == DayCountConvention.THIRTY_E_360_ISDA:
        return _thirty_e_360_isda_days(d1, d2, is_maturity=is_maturity)
    return (d2 - d1).days


@lru_cache(maxsize=65536)
def _year_fraction_decimal_cached(
    d1: date,
    d2: date,
    conv: DayCountConvention,
    ref_start: date | None,
    ref_end: date | None,
    freq: int | None,
    is_maturity: bool,
) -> Decimal:
    if d1 > d2:
        raise ValidationError(f"Start date ({d1}) must be <= end date ({d2})")
    if d1 == d2:
        return Decimal("0")

    with localcontext() as ctx:
        ctx.prec = DECIMAL_PRECISION
        if conv in (
            DayCountConvention.THIRTY_360_US,
            DayCountConvention.THIRTY_E_360,
            DayCountConvention.THIRTY_E_360_ISDA,
            DayCountConvention.ACT_360,
        ):
            dc = day_count(d1, d2, conv, is_maturity=is_maturity)
            return Decimal(dc) / Decimal(360)
        if conv == DayCountConvention.ACT_365_FIXED:
            return Decimal((d2 - d1).days) / Decimal(365)
        if conv == DayCountConvention.ACT_ACT_ISDA:
            return _act_act_isda_decimal(d1, d2)
        if conv == DayCountConvention.ACT_ACT_ICMA:
            return _act_act_icma_decimal(d1, d2, ref_start=ref_start, ref_end=ref_end, freq=freq)
    raise ValidationError(f"Unsupported day-count convention: {conv!r}")


def year_fraction(
    d1: date,
    d2: date,
    convention: DayCountConvention | str,
    ref_start: date | None = None,
    ref_end: date | None = None,
    freq: int | None = None,
    is_maturity: bool = False,
    as_decimal: bool = False,
) -> float | Decimal:
    """Compute exact year fraction between `d1` and `d2` under `convention`.

    When `as_decimal=True`, returns a 28-digit `Decimal`; otherwise returns `float`.
    """
    conv = DayCountConvention.parse(convention)
    dec = _year_fraction_decimal_cached(
        d1=d1,
        d2=d2,
        conv=conv,
        ref_start=ref_start,
        ref_end=ref_end,
        freq=freq,
        is_maturity=is_maturity,
    )
    return dec if as_decimal else float(dec)
