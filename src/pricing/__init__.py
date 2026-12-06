"""Scalar Decimal/float64 pricing, YTM root-finding, and risk sensitivities."""

from src.pricing.common import PricedCashFlows, extract_remaining_cashflows, resolve_settlement_date
from src.pricing.decimal_pricer import DecimalPriceResult, price_bond_decimal
from src.pricing.risk import RiskMetrics, compute_risk
from src.pricing.scalar_pricer import PriceResult, price_bond
from src.pricing.solver import brent_root, yield_from_price

__all__ = [
    "DecimalPriceResult",
    "PriceResult",
    "PricedCashFlows",
    "RiskMetrics",
    "brent_root",
    "compute_risk",
    "extract_remaining_cashflows",
    "price_bond",
    "price_bond_decimal",
    "resolve_settlement_date",
    "yield_from_price",
]
