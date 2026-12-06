"""Vectorized chunked NumPy batch pricing, risk, and benchmark engine."""

from src.batch.benchmark import BenchmarkReport, format_benchmark_report, run_benchmark
from src.batch.engine import (
    DEFAULT_CHUNK_SIZE,
    BatchPortfolio,
    BatchPriceResult,
    BatchRiskResult,
    compile_batch_portfolio,
    compute_batch_risk,
    price_batch,
    price_batch_chunked,
    price_scenarios_chunked,
)

__all__ = [
    "BatchPortfolio",
    "BatchPriceResult",
    "BatchRiskResult",
    "BenchmarkReport",
    "DEFAULT_CHUNK_SIZE",
    "compile_batch_portfolio",
    "compute_batch_risk",
    "format_benchmark_report",
    "price_batch",
    "price_batch_chunked",
    "price_scenarios_chunked",
    "run_benchmark",
]
