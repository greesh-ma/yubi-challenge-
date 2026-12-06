"""Typed domain exception hierarchy for the bond pricing engine."""


class BondPricingError(Exception):
    """Base exception for all bond pricing engine errors."""


class ValidationError(BondPricingError):
    """Raised when term sheet, market quote, or CLI input validation fails."""


class CalendarError(BondPricingError):
    """Raised on invalid holiday calendar or business-day adjustment inputs."""


class ScheduleError(BondPricingError):
    """Raised when cash-flow schedule construction fails."""


class CurveError(BondPricingError):
    """Raised when discount curve construction or interpolation fails."""


class ConvergenceError(BondPricingError):
    """Raised when YTM or optimization root-finding fails to converge."""


class ElasticityError(BondPricingError):
    """Raised when demand elasticity calibration or optimization fails."""
