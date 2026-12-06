"""Immutable validated bond term sheet model and financial enums."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal, InvalidOperation
from enum import Enum, IntEnum
from typing import Any

from src.exceptions import ValidationError


class Frequency(IntEnum):
    """Coupon payment frequency per year."""

    ZERO = 0
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @classmethod
    def parse(cls, value: Frequency | int | str) -> Frequency:
        if isinstance(value, cls):
            return value
        if isinstance(value, bool):
            raise ValidationError(f"Invalid frequency: {value!r}")
        if isinstance(value, int):
            try:
                return cls(value)
            except ValueError as exc:
                raise ValidationError(f"Unsupported coupon frequency integer: {value}") from exc
        if isinstance(value, str):
            norm = value.strip().lower().replace("_", "-").replace(" ", "-")
            mapping = {
                "0": cls.ZERO,
                "zero": cls.ZERO,
                "zero-coupon": cls.ZERO,
                "zerocoupon": cls.ZERO,
                "none": cls.ZERO,
                "1": cls.ANNUAL,
                "annual": cls.ANNUAL,
                "annually": cls.ANNUAL,
                "2": cls.SEMI_ANNUAL,
                "semi": cls.SEMI_ANNUAL,
                "semi-annual": cls.SEMI_ANNUAL,
                "semiannual": cls.SEMI_ANNUAL,
                "4": cls.QUARTERLY,
                "quarterly": cls.QUARTERLY,
                "12": cls.MONTHLY,
                "monthly": cls.MONTHLY,
            }
            if norm in mapping:
                return mapping[norm]
        raise ValidationError(f"Unsupported coupon frequency: {value!r}")


class DayCountConvention(str, Enum):
    """Supported day-count conventions."""

    THIRTY_360_US = "30/360 US"
    THIRTY_E_360 = "30E/360"
    THIRTY_E_360_ISDA = "30E/360 ISDA"
    ACT_360 = "ACT/360"
    ACT_365_FIXED = "ACT/365 Fixed"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"

    @classmethod
    def parse(cls, value: DayCountConvention | str) -> DayCountConvention:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValidationError(f"Invalid day-count convention: {value!r}")
        norm = value.strip().upper().replace("_", " ").replace("-", " ")
        norm = " ".join(norm.split())
        aliases = {
            "30/360 US": cls.THIRTY_360_US,
            "30/360": cls.THIRTY_360_US,
            "30U/360": cls.THIRTY_360_US,
            "BOND BASIS": cls.THIRTY_360_US,
            "30/360 BOND BASIS": cls.THIRTY_360_US,
            "30E/360": cls.THIRTY_E_360,
            "EUROBOND": cls.THIRTY_E_360,
            "30E/360 EUROBOND": cls.THIRTY_E_360,
            "30E/360 ISDA": cls.THIRTY_E_360_ISDA,
            "ACT/360": cls.ACT_360,
            "ACTUAL/360": cls.ACT_360,
            "ACT/365 FIXED": cls.ACT_365_FIXED,
            "ACT/365F": cls.ACT_365_FIXED,
            "ACT/365": cls.ACT_365_FIXED,
            "ACTUAL/365 FIXED": cls.ACT_365_FIXED,
            "ACT/ACT ISDA": cls.ACT_ACT_ISDA,
            "ACTUAL/ACTUAL ISDA": cls.ACT_ACT_ISDA,
            "ACT/ACT ICMA": cls.ACT_ACT_ICMA,
            "ACT/ACT ISMA": cls.ACT_ACT_ICMA,
            "ACTUAL/ACTUAL ICMA": cls.ACT_ACT_ICMA,
        }
        if norm in aliases:
            return aliases[norm]
        raise ValidationError(f"Unsupported day-count convention: {value!r}")


class BusinessDayConvention(str, Enum):
    """Business-day date adjustment conventions."""

    UNADJUSTED = "Unadjusted"
    FOLLOWING = "Following"
    MODIFIED_FOLLOWING = "Modified Following"
    PRECEDING = "Preceding"

    @classmethod
    def parse(cls, value: BusinessDayConvention | str) -> BusinessDayConvention:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValidationError(f"Invalid business-day convention: {value!r}")
        norm = value.strip().lower().replace("_", " ").replace("-", " ")
        norm = " ".join(norm.split())
        aliases = {
            "unadjusted": cls.UNADJUSTED,
            "none": cls.UNADJUSTED,
            "following": cls.FOLLOWING,
            "modified following": cls.MODIFIED_FOLLOWING,
            "mod following": cls.MODIFIED_FOLLOWING,
            "modifiedfollowing": cls.MODIFIED_FOLLOWING,
            "preceding": cls.PRECEDING,
        }
        if norm in aliases:
            return aliases[norm]
        raise ValidationError(f"Unsupported business-day convention: {value!r}")


class CompoundingConvention(str, Enum):
    """Yield compounding conventions."""

    PERIODIC = "Periodic"
    ANNUAL = "Annual"
    SEMI_ANNUAL = "Semi-Annual"
    CONTINUOUS = "Continuous"
    SIMPLE = "Simple"

    @classmethod
    def parse(cls, value: CompoundingConvention | str) -> CompoundingConvention:
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise ValidationError(f"Invalid compounding convention: {value!r}")
        norm = value.strip().lower().replace("_", " ").replace("-", " ")
        norm = " ".join(norm.split())
        aliases = {
            "periodic": cls.PERIODIC,
            "street": cls.PERIODIC,
            "annual": cls.ANNUAL,
            "semi annual": cls.SEMI_ANNUAL,
            "semiannual": cls.SEMI_ANNUAL,
            "continuous": cls.CONTINUOUS,
            "simple": cls.SIMPLE,
        }
        if norm in aliases:
            return aliases[norm]
        raise ValidationError(f"Unsupported compounding convention: {value!r}")


def _to_decimal(value: Decimal | int | float | str, field_name: str) -> Decimal:
    if isinstance(value, bool):
        raise ValidationError(f"{field_name} must be numeric, got bool")
    if isinstance(value, Decimal):
        dec = value
    elif isinstance(value, int):
        dec = Decimal(value)
    elif isinstance(value, float):
        dec = Decimal(str(value))
    elif isinstance(value, str):
        try:
            dec = Decimal(value.strip())
        except InvalidOperation as exc:
            raise ValidationError(f"Invalid decimal for {field_name}: {value!r}") from exc
    else:
        raise ValidationError(f"Invalid type for {field_name}: {type(value).__name__}")
    if not dec.is_finite():
        raise ValidationError(f"{field_name} must be finite, got {value!r}")
    return dec


def _to_date(value: date | datetime | str, field_name: str) -> date:
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            raise ValidationError(f"{field_name} cannot be empty")
        try:
            return date.fromisoformat(stripped)
        except ValueError as exc:
            raise ValidationError(
                f"Invalid ISO date for {field_name}: {value!r} (expected YYYY-MM-DD)"
            ) from exc
    raise ValidationError(f"Invalid date type for {field_name}: {type(value).__name__}")


def _to_bool(value: bool | str | int, field_name: str) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        norm = value.strip().lower()
        if norm in ("true", "1", "yes", "y"):
            return True
        if norm in ("false", "0", "no", "n"):
            return False
    raise ValidationError(f"Invalid boolean for {field_name}: {value!r}")


@dataclass(frozen=True)
class TermSheet:
    """Validated, immutable fixed-income bond term sheet."""

    bond_id: str
    face_value: Decimal
    coupon_rate: Decimal
    frequency: Frequency
    issue_date: date
    maturity_date: date
    day_count: DayCountConvention
    business_day_convention: BusinessDayConvention = BusinessDayConvention.MODIFIED_FOLLOWING
    holiday_calendar: str = "NONE"
    settlement_lag: int = 2
    redemption_value: Decimal | None = None
    first_coupon_date: date | None = None
    currency: str = "USD"
    compounding: CompoundingConvention = CompoundingConvention.PERIODIC
    end_of_month: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.bond_id, str) or not self.bond_id.strip():
            raise ValidationError("bond_id must be a non-empty string")
        object.__setattr__(self, "bond_id", self.bond_id.strip())

        face = _to_decimal(self.face_value, "face_value")
        coupon = _to_decimal(self.coupon_rate, "coupon_rate")
        redemption = (
            face
            if self.redemption_value is None
            else _to_decimal(self.redemption_value, "redemption_value")
        )
        if face <= Decimal("0"):
            raise ValidationError(f"face_value must be > 0, got {face}")
        if redemption <= Decimal("0"):
            raise ValidationError(f"redemption_value must be > 0, got {redemption}")
        if coupon < Decimal("0"):
            raise ValidationError(f"coupon_rate must be >= 0, got {coupon}")

        freq = Frequency.parse(self.frequency)
        if freq == Frequency.ZERO and coupon > Decimal("0"):
            raise ValidationError("Zero-coupon frequency requires coupon_rate == 0")

        issue = _to_date(self.issue_date, "issue_date")
        maturity = _to_date(self.maturity_date, "maturity_date")
        if maturity <= issue:
            raise ValidationError(
                f"maturity_date ({maturity}) must be strictly after issue_date ({issue})"
            )

        first_cpn: date | None = None
        if self.first_coupon_date is not None and str(self.first_coupon_date).strip() != "":
            first_cpn = _to_date(self.first_coupon_date, "first_coupon_date")
            if first_cpn <= issue:
                raise ValidationError(
                    f"first_coupon_date ({first_cpn}) must be strictly after issue_date ({issue})"
                )
            if first_cpn > maturity:
                raise ValidationError(
                    f"first_coupon_date ({first_cpn}) must be <= maturity_date ({maturity})"
                )
            if freq == Frequency.ZERO and first_cpn != maturity:
                raise ValidationError(
                    "Zero-coupon bonds cannot have a first_coupon_date before maturity"
                )

        dc = DayCountConvention.parse(self.day_count)
        bdc = BusinessDayConvention.parse(self.business_day_convention)
        comp = CompoundingConvention.parse(self.compounding)

        if isinstance(self.settlement_lag, bool) or not isinstance(self.settlement_lag, int):
            raise ValidationError(f"settlement_lag must be an integer, got {self.settlement_lag!r}")
        if self.settlement_lag < 0:
            raise ValidationError(f"settlement_lag must be >= 0, got {self.settlement_lag}")

        if not isinstance(self.holiday_calendar, str) or not self.holiday_calendar.strip():
            raise ValidationError("holiday_calendar must be a non-empty string")
        cal_name = self.holiday_calendar.strip().upper()

        if not isinstance(self.currency, str):
            raise ValidationError("currency must be a 3-letter ISO code")
        ccy = self.currency.strip().upper()
        if len(ccy) != 3 or not ccy.isalpha():
            raise ValidationError(f"currency must be a 3-letter ISO code, got {self.currency!r}")

        eom = _to_bool(self.end_of_month, "end_of_month")

        object.__setattr__(self, "face_value", face)
        object.__setattr__(self, "coupon_rate", coupon)
        object.__setattr__(self, "redemption_value", redemption)
        object.__setattr__(self, "frequency", freq)
        object.__setattr__(self, "issue_date", issue)
        object.__setattr__(self, "maturity_date", maturity)
        object.__setattr__(self, "first_coupon_date", first_cpn)
        object.__setattr__(self, "day_count", dc)
        object.__setattr__(self, "business_day_convention", bdc)
        object.__setattr__(self, "compounding", comp)
        object.__setattr__(self, "holiday_calendar", cal_name)
        object.__setattr__(self, "currency", ccy)
        object.__setattr__(self, "end_of_month", eom)

    @property
    def effective_redemption(self) -> Decimal:
        """Non-optional redemption value."""
        assert self.redemption_value is not None
        return self.redemption_value

    @property
    def effective_compounding_frequency(self) -> int:
        """Numeric compounding periods per year (0 denotes continuous or simple)."""
        if self.compounding == CompoundingConvention.ANNUAL:
            return 1
        if self.compounding == CompoundingConvention.SEMI_ANNUAL:
            return 2
        if self.compounding == CompoundingConvention.PERIODIC:
            return 1 if self.frequency == Frequency.ZERO else int(self.frequency)
        return 0

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TermSheet:
        """Construct and validate a TermSheet from an untyped dictionary (e.g. CSV/JSON row)."""
        required = (
            "face_value",
            "coupon_rate",
            "frequency",
            "issue_date",
            "maturity_date",
            "day_count",
        )
        missing = [k for k in required if k not in raw or raw[k] is None or raw[k] == ""]
        if missing:
            raise ValidationError(f"Missing required term-sheet fields: {', '.join(missing)}")

        lag_raw = raw.get("settlement_lag", 2)
        if isinstance(lag_raw, str):
            try:
                lag = int(lag_raw.strip())
            except ValueError as exc:
                raise ValidationError(f"Invalid settlement_lag: {lag_raw!r}") from exc
        else:
            lag = lag_raw

        redemption_raw = raw.get("redemption_value")
        if redemption_raw == "":
            redemption_raw = None

        first_cpn_raw = raw.get("first_coupon_date")
        if first_cpn_raw == "":
            first_cpn_raw = None

        return cls(
            bond_id=str(raw.get("bond_id", "BOND-1")),
            face_value=raw["face_value"],
            coupon_rate=raw["coupon_rate"],
            frequency=raw["frequency"],
            issue_date=raw["issue_date"],
            maturity_date=raw["maturity_date"],
            day_count=raw["day_count"],
            business_day_convention=raw.get(
                "business_day_convention", BusinessDayConvention.MODIFIED_FOLLOWING
            ),
            holiday_calendar=str(raw.get("holiday_calendar") or "NONE"),
            settlement_lag=lag,
            redemption_value=redemption_raw,
            first_coupon_date=first_cpn_raw,
            currency=str(raw.get("currency") or "USD"),
            compounding=raw.get("compounding", CompoundingConvention.PERIODIC),
            end_of_month=raw.get("end_of_month", True),
        )
