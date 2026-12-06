"""Data-driven holiday calendar and business-day date adjustment rules."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from src.exceptions import CalendarError
from src.termsheet.models import BusinessDayConvention


@dataclass(frozen=True)
class HolidayCalendar:
    """Immutable holiday calendar backed solely by caller-supplied holiday dates."""

    holidays: frozenset[date] = frozenset()
    weekend_days: frozenset[int] = frozenset({5, 6})
    name: str = "NONE"

    def __post_init__(self) -> None:
        if len(self.weekend_days) >= 7:
            raise CalendarError("Calendar cannot mark all 7 weekdays as non-business days")
        for wd in self.weekend_days:
            if wd < 0 or wd > 6:
                raise CalendarError(f"Weekday index must be in 0..6, got {wd}")

    def is_business_day(self, d: date) -> bool:
        """Return True if `d` is neither a weekend nor a holiday."""
        return d.weekday() not in self.weekend_days and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention | str) -> date:
        """Adjust `d` according to the specified business-day convention."""
        bdc = BusinessDayConvention.parse(convention)
        if bdc == BusinessDayConvention.UNADJUSTED or self.is_business_day(d):
            return d

        if bdc == BusinessDayConvention.FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            return cur

        if bdc == BusinessDayConvention.PRECEDING:
            cur = d
            while not self.is_business_day(cur):
                cur -= timedelta(days=1)
            return cur

        if bdc == BusinessDayConvention.MODIFIED_FOLLOWING:
            cur = d
            while not self.is_business_day(cur):
                cur += timedelta(days=1)
            if cur.month != d.month:
                cur = d
                while not self.is_business_day(cur):
                    cur -= timedelta(days=1)
            return cur

        raise CalendarError(f"Unsupported business-day convention: {bdc!r}")

    def add_business_days(self, start: date, n: int) -> date:
        """Shift `start` by `n` business days (T+n when n > 0, T-n when n < 0)."""
        if n == 0:
            return start
        step = 1 if n > 0 else -1
        remaining = abs(n)
        cur = start
        while remaining > 0:
            cur += timedelta(days=step)
            if self.is_business_day(cur):
                remaining -= 1
        return cur

    @classmethod
    def from_dates(
        cls,
        dates: list[str] | tuple[str, ...] | set[str],
        name: str = "CUSTOM",
        weekend_days: tuple[int, ...] = (5, 6),
    ) -> HolidayCalendar:
        """Build a HolidayCalendar from ISO date strings."""
        parsed: set[date] = set()
        for item in dates:
            try:
                parsed.add(date.fromisoformat(item.strip()))
            except (AttributeError, ValueError) as exc:
                raise CalendarError(f"Invalid holiday ISO date: {item!r}") from exc
        return cls(
            holidays=frozenset(parsed),
            weekend_days=frozenset(weekend_days),
            name=name.strip().upper() or "CUSTOM",
        )

    @classmethod
    def load_registry(cls, json_path: str | Path) -> dict[str, HolidayCalendar]:
        """Load named holiday calendars from a JSON file mapping name -> list of ISO dates."""
        path = Path(json_path)
        try:
            raw: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CalendarError(f"Failed to load holiday calendar file {path}: {exc}") from exc

        registry: dict[str, HolidayCalendar] = {"NONE": cls(name="NONE")}
        for cal_name, payload in raw.items():
            key = cal_name.strip().upper()
            if isinstance(payload, list):
                registry[key] = cls.from_dates(payload, name=key)
            elif isinstance(payload, dict):
                dates = payload.get("holidays", [])
                weekends = tuple(payload.get("weekend_days", [5, 6]))
                registry[key] = cls.from_dates(dates, name=key, weekend_days=weekends)
            else:
                raise CalendarError(f"Invalid calendar entry for {cal_name!r}")
        return registry
