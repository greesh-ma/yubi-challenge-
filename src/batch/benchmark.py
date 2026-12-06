"""Reproducible benchmark harness measuring tiled & 1M-unique throughput, scalar latency, parity, and memory."""

from __future__ import annotations

import os
import platform
import random
import sys
import time
import tracemalloc
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

try:
    import resource
except ImportError:
    resource = None  # type: ignore[assignment]

import numpy as np

from src.batch.engine import compile_batch_portfolio, price_batch_chunked, price_scenarios_chunked
from src.daycount.conventions import _year_fraction_decimal_cached, day_count
from src.pricing.decimal_pricer import price_bond_decimal
from src.pricing.scalar_pricer import price_bond
from src.schedule.calendar import HolidayCalendar
from src.schedule.generator import generate_schedule
from src.termsheet.models import (
    BusinessDayConvention,
    DayCountConvention,
    Frequency,
    TermSheet,
)


@dataclass(frozen=True)
class BenchmarkReport:
    """Structured benchmark telemetry covering tiled, 1M-unique, scalar, and Decimal parity."""

    os_info: str
    cpu_info: str
    cpu_cores: int
    python_version: str
    numpy_version: str
    # Tiled workload (1,000 unique bonds tiled -> 1,000,000 pricings)
    tiled_total_pricings: int
    tiled_template_bonds: int
    chunk_size: int
    trials: int
    tiled_throughput_mean_bps: float
    tiled_throughput_std_bps: float
    tiled_elapsed_mean_s: float
    tiled_elapsed_std_s: float
    tiled_traced_peak_mib: float
    # Truly unique 1,000,000-bond workload (optional; enabled in `make bench`)
    unique_total_bonds: int | None
    unique_pricing_only_bps: float | None
    unique_pricing_only_s: float | None
    unique_end_to_end_bps: float | None
    unique_end_to_end_s: float | None
    unique_schedule_compile_s: float | None
    unique_traced_peak_mib: float | None
    # Scalar single-bond latency percentiles
    scalar_warm_p50_us: float
    scalar_warm_p95_us: float
    scalar_warm_p99_us: float
    scalar_warm_bps: float
    scalar_cold_p50_us: float
    scalar_cold_p95_us: float
    scalar_cold_p99_us: float
    scalar_cold_bps: float
    vectorized_speedup_vs_warm: float
    vectorized_speedup_vs_cold: float
    # Decimal(28) parity & OS RSS
    max_rel_dev_vs_decimal: float
    max_abs_dev_vs_decimal: float
    process_peak_rss_mib: float | None


def _detect_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.lower().startswith("model name") or line.lower().startswith("hardware"):
                    _, val = line.split(":", 1)
                    if val.strip():
                        return val.strip()
        except OSError:
            pass
    proc = platform.processor()
    return proc if proc else platform.machine()


def _process_peak_rss_mib() -> float | None:
    if resource is None:
        return None
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if sys.platform == "darwin":
        return rss / (1024.0 * 1024.0)
    return rss / 1024.0


def _clear_all_caches() -> None:
    generate_schedule.cache_clear()
    _year_fraction_decimal_cached.cache_clear()
    day_count.cache_clear()


def _build_unique_bonds_batch(
    rng: random.Random,
    start_idx: int,
    count: int,
    cal: HolidayCalendar,
) -> tuple[list[TermSheet], list[date], np.ndarray]:
    freqs = (
        Frequency.ANNUAL,
        Frequency.SEMI_ANNUAL,
        Frequency.QUARTERLY,
        Frequency.MONTHLY,
        Frequency.ZERO,
    )
    dcs = tuple(DayCountConvention)
    base_issue = date(2020, 1, 1)

    bonds: list[TermSheet] = []
    settles: list[date] = []
    yields = np.empty(count, dtype=np.float64)

    for offset in range(count):
        idx = start_idx + offset
        freq = freqs[rng.randrange(len(freqs))]
        dc = dcs[rng.randrange(len(dcs))]
        issue = base_issue + timedelta(days=rng.randint(0, 1460))
        tenor_days = rng.randint(180, 365 * 12)
        maturity = issue + timedelta(days=tenor_days)
        settle = issue + timedelta(days=rng.randint(1, tenor_days - 1))
        if freq == Frequency.ZERO:
            cpn = Decimal("0")
        else:
            # 6-decimal coupon ensures distinct TermSheet keys across 1M bonds
            cpn = Decimal(f"{rng.uniform(0.01, 0.12):.6f}")

        bonds.append(
            TermSheet(
                bond_id=f"U-{idx}",
                face_value=Decimal("100"),
                coupon_rate=cpn,
                frequency=freq,
                issue_date=issue,
                maturity_date=maturity,
                day_count=dc,
                business_day_convention=BusinessDayConvention.MODIFIED_FOLLOWING,
            )
        )
        settles.append(settle)
        yields[offset] = round(rng.uniform(0.005, 0.15), 6)

    return bonds, settles, yields


def _build_benchmark_portfolio(
    seed: int = 2025,
    n_templates: int = 1000,
) -> tuple[list[TermSheet], list[date], np.ndarray, HolidayCalendar]:
    rng = random.Random(seed)
    cal = HolidayCalendar(
        holidays=frozenset({date(2025, 1, 1), date(2025, 7, 4), date(2025, 12, 25)})
    )
    bonds, settles, base_yields = _build_unique_bonds_batch(rng, 0, n_templates, cal)
    return bonds, settles, base_yields, cal


def run_benchmark(
    total_pricings: int = 1_000_000,
    n_templates: int = 1000,
    chunk_size: int = 50_000,
    trials: int = 5,
    scalar_samples: int = 1000,
    include_unique_1m: bool = True,
    unique_total: int = 1_000_000,
) -> BenchmarkReport:
    """Execute warm-up + repeated benchmark trials for tiled, 1M-unique, scalar, and Decimal parity."""
    bonds, settles, base_yields, cal = _build_benchmark_portfolio(
        seed=2025, n_templates=n_templates
    )
    compiled = compile_batch_portfolio(bonds, settles, calendar=cal)

    reps = max(1, (total_pricings + n_templates - 1) // n_templates)
    actual_total = reps * n_templates
    np_rng = np.random.default_rng(2025)
    y_all = np.tile(base_yields, reps) + np_rng.uniform(-0.005, 0.005, size=actual_total)

    # 1) Tiled workload (1,000 unique bonds tiled -> 1,000,000 pricings)
    _ = price_scenarios_chunked(
        compiled, y_all[: min(actual_total, chunk_size)], chunk_size=chunk_size
    )

    elapsed_list: list[float] = []
    tput_list: list[float] = []
    for _ in range(trials):
        t0 = time.perf_counter()
        _ = price_scenarios_chunked(compiled, y_all, chunk_size=chunk_size)
        dt = time.perf_counter() - t0
        elapsed_list.append(dt)
        tput_list.append(actual_total / dt)

    tracemalloc.start()
    sample_res = price_scenarios_chunked(compiled, y_all, chunk_size=chunk_size)
    _, peak_traced_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    tiled_peak_mib = peak_traced_bytes / (1024.0 * 1024.0)

    # 2) Scalar warm-cache latency (schedule & day-count cached in @lru_cache; measures cashflow + PV)
    for i in range(n_templates):
        _ = price_bond(
            bonds[i], ytm=float(base_yields[i]), settlement_date=settles[i], calendar=cal
        )

    warm_lat_us: list[float] = []
    for i in range(scalar_samples):
        idx = i % n_templates
        t0 = time.perf_counter_ns()
        _ = price_bond(
            bonds[idx], ytm=float(y_all[idx]), settlement_date=settles[idx], calendar=cal
        )
        warm_lat_us.append((time.perf_counter_ns() - t0) / 1000.0)

    warm_arr = np.asarray(warm_lat_us, dtype=np.float64)
    warm_p50 = float(np.percentile(warm_arr, 50))
    warm_p95 = float(np.percentile(warm_arr, 95))
    warm_p99 = float(np.percentile(warm_arr, 99))
    warm_bps = 1_000_000.0 / float(np.mean(warm_arr))

    # 3) Scalar cold uncached latency (clears caches -> includes schedule gen + day-count + PV)
    cold_samples = min(500, n_templates)
    cold_lat_us: list[float] = []
    for i in range(cold_samples):
        _clear_all_caches()
        t0 = time.perf_counter_ns()
        _ = price_bond(bonds[i], ytm=float(y_all[i]), settlement_date=settles[i], calendar=cal)
        cold_lat_us.append((time.perf_counter_ns() - t0) / 1000.0)

    cold_arr = np.asarray(cold_lat_us, dtype=np.float64)
    cold_p50 = float(np.percentile(cold_arr, 50))
    cold_p95 = float(np.percentile(cold_arr, 95))
    cold_p99 = float(np.percentile(cold_arr, 99))
    cold_bps = 1_000_000.0 / float(np.mean(cold_arr))

    # 4) Decimal(28) vs vectorized float64 parity deviation across 1,000 templates
    max_rel = 0.0
    max_abs = 0.0
    for i in range(n_templates):
        dec = price_bond_decimal(
            bonds[i], ytm=float(y_all[i]), settlement_date=settles[i], calendar=cal
        )
        d_dirty = float(dec.dirty_price)
        abs_err = abs(float(sample_res.dirty_prices[i]) - d_dirty)
        rel_err = abs_err / max(1.0, abs(d_dirty))
        max_abs = max(max_abs, abs_err)
        max_rel = max(max_rel, rel_err)

    # 5) Optional 1,000,000 TRULY UNIQUE bonds workload (streamed in 50k chunks)
    u_total: int | None = None
    u_price_bps: float | None = None
    u_price_s: float | None = None
    u_e2e_bps: float | None = None
    u_e2e_s: float | None = None
    u_sched_s: float | None = None
    u_peak_mib: float | None = None

    if include_unique_1m:
        u_rng = random.Random(314159)
        sched_compile_total = 0.0
        price_only_total = 0.0
        peak_chunk_bytes = 0
        done = 0

        while done < unique_total:
            cur_n = min(chunk_size, unique_total - done)
            u_bonds, u_settles, u_yields = _build_unique_bonds_batch(u_rng, done, cur_n, cal)
            _clear_all_caches()

            # Measure peak traced memory on first chunk without distorting timing of subsequent ones
            measure_mem = done == 0
            if measure_mem:
                tracemalloc.start()

            t_s0 = time.perf_counter()
            u_port = compile_batch_portfolio(u_bonds, u_settles, calendar=cal)
            t_s1 = time.perf_counter()
            _ = price_batch_chunked(u_port, u_yields, chunk_size=cur_n)
            t_s2 = time.perf_counter()

            if measure_mem:
                _, c_peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                peak_chunk_bytes = max(peak_chunk_bytes, c_peak)

            sched_compile_total += t_s1 - t_s0
            price_only_total += t_s2 - t_s1
            done += cur_n

        e2e_total = sched_compile_total + price_only_total
        u_total = done
        u_sched_s = sched_compile_total
        u_price_s = price_only_total
        u_e2e_s = e2e_total
        u_price_bps = done / price_only_total
        u_e2e_bps = done / e2e_total
        u_peak_mib = peak_chunk_bytes / (1024.0 * 1024.0)

    mean_tput = float(np.mean(tput_list))
    std_tput = float(np.std(tput_list, ddof=1)) if trials > 1 else 0.0
    mean_dt = float(np.mean(elapsed_list))
    std_dt = float(np.std(elapsed_list, ddof=1)) if trials > 1 else 0.0

    return BenchmarkReport(
        os_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
        cpu_info=_detect_cpu_model(),
        cpu_cores=os.cpu_count() or 1,
        python_version=platform.python_version(),
        numpy_version=np.__version__,
        tiled_total_pricings=actual_total,
        tiled_template_bonds=n_templates,
        chunk_size=chunk_size,
        trials=trials,
        tiled_throughput_mean_bps=mean_tput,
        tiled_throughput_std_bps=std_tput,
        tiled_elapsed_mean_s=mean_dt,
        tiled_elapsed_std_s=std_dt,
        tiled_traced_peak_mib=tiled_peak_mib,
        unique_total_bonds=u_total,
        unique_pricing_only_bps=u_price_bps,
        unique_pricing_only_s=u_price_s,
        unique_end_to_end_bps=u_e2e_bps,
        unique_end_to_end_s=u_e2e_s,
        unique_schedule_compile_s=u_sched_s,
        unique_traced_peak_mib=u_peak_mib,
        scalar_warm_p50_us=warm_p50,
        scalar_warm_p95_us=warm_p95,
        scalar_warm_p99_us=warm_p99,
        scalar_warm_bps=warm_bps,
        scalar_cold_p50_us=cold_p50,
        scalar_cold_p95_us=cold_p95,
        scalar_cold_p99_us=cold_p99,
        scalar_cold_bps=cold_bps,
        vectorized_speedup_vs_warm=mean_tput / warm_bps,
        vectorized_speedup_vs_cold=mean_tput / cold_bps,
        max_rel_dev_vs_decimal=max_rel,
        max_abs_dev_vs_decimal=max_abs,
        process_peak_rss_mib=_process_peak_rss_mib(),
    )


def format_benchmark_report(rep: BenchmarkReport) -> str:
    """Format benchmark report cleanly for stdout."""
    lines = [
        "=== BENCHMARK REPORT ===",
        f"Environment        : {rep.os_info} | CPU: {rep.cpu_info} ({rep.cpu_cores} cores)",
        f"Runtime            : Python {rep.python_version} | NumPy {rep.numpy_version}",
        f"Workload A (Tiled) : {rep.tiled_template_bonds:,} unique bonds tiled -> "
        f"{rep.tiled_total_pricings:,} pricings (chunk_size={rep.chunk_size:,}, trials={rep.trials})",
        f"  Batch Elapsed    : {rep.tiled_elapsed_mean_s:.4f} ± {rep.tiled_elapsed_std_s:.4f} s",
        f"  Batch Throughput : {rep.tiled_throughput_mean_bps:,.0f} ± "
        f"{rep.tiled_throughput_std_bps:,.0f} bonds/sec",
        f"  Chunk Traced Peak: {rep.tiled_traced_peak_mib:.2f} MiB",
    ]
    if rep.unique_total_bonds is not None:
        lines.extend(
            [
                f"Workload B (Unique): {rep.unique_total_bonds:,} TRULY UNIQUE bonds "
                f"(streamed in {rep.chunk_size:,}-bond chunks, cache cleared per chunk)",
                f"  Schedule Compile : {rep.unique_schedule_compile_s:.3f} s",
                f"  Pricing-Only     : {rep.unique_pricing_only_bps:,.0f} bonds/sec "
                f"({rep.unique_pricing_only_s:.4f} s)",
                f"  End-to-End       : {rep.unique_end_to_end_bps:,.0f} bonds/sec "
                f"({rep.unique_end_to_end_s:.3f} s)  [schedule gen + SoA compile + pricing]",
                f"  Chunk Traced Peak: {rep.unique_traced_peak_mib:.2f} MiB",
            ]
        )
    rss_str = (
        f"{rep.process_peak_rss_mib:.2f} MiB" if rep.process_peak_rss_mib is not None else "n/a"
    )
    lines.extend(
        [
            "Scalar Latency (warm @lru_cache; excludes schedule gen, measures cashflow+PV):",
            f"  p50={rep.scalar_warm_p50_us:.1f} us | p95={rep.scalar_warm_p95_us:.1f} us | "
            f"p99={rep.scalar_warm_p99_us:.1f} us ({rep.scalar_warm_bps:,.0f} bonds/sec)",
            "Scalar Latency (cold uncached; includes schedule gen + day-count + PV):",
            f"  p50={rep.scalar_cold_p50_us:.1f} us | p95={rep.scalar_cold_p95_us:.1f} us | "
            f"p99={rep.scalar_cold_p99_us:.1f} us ({rep.scalar_cold_bps:,.0f} bonds/sec)",
            f"Vectorized Speedup : {rep.vectorized_speedup_vs_warm:.1f}x vs warm-cache scalar | "
            f"{rep.vectorized_speedup_vs_cold:.1f}x vs cold scalar",
            f"Decimal Parity     : max_rel_err={rep.max_rel_dev_vs_decimal:.3e} | "
            f"max_abs_err={rep.max_abs_dev_vs_decimal:.3e}",
            f"Process Peak RSS   : {rss_str}",
        ]
    )
    return "\n".join(lines)
