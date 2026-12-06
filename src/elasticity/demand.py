"""Price elasticity of investor demand models, estimation, duration link, and issuance optimization.

Economic definition:
    e(P) = (dQ / Q) / (dP / P) = d(ln Q) / d(ln P)
where P is bond price and Q is investor demand quantity (downward-sloping => e < 0).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from typing import Protocol

import numpy as np

from src.exceptions import ElasticityError
from src.pricing.risk import compute_risk
from src.pricing.solver import brent_root, yield_from_price
from src.schedule.calendar import HolidayCalendar
from src.termsheet.models import TermSheet


class DemandModel(Protocol):
    """Protocol implemented by all configurable demand curves."""

    def demand(self, price: float) -> float: ...

    def elasticity_at(self, price: float) -> float: ...

    def clearing_price(self, q_target: float) -> float | None: ...


def _sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class IsoelasticDemand:
    """Constant-elasticity demand model: Q(P) = Q0 * (P / P0)^e."""

    p0: float
    q0: float
    elasticity: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.p0) and self.p0 > 0.0):
            raise ElasticityError(f"p0 must be finite and > 0, got {self.p0}")
        if not (math.isfinite(self.q0) and self.q0 > 0.0):
            raise ElasticityError(f"q0 must be finite and > 0, got {self.q0}")
        if not math.isfinite(self.elasticity):
            raise ElasticityError(f"elasticity must be finite, got {self.elasticity}")

    def demand(self, price: float) -> float:
        if not math.isfinite(price) or price <= 0.0:
            raise ElasticityError(f"price must be finite and > 0, got {price}")
        return self.q0 * ((price / self.p0) ** self.elasticity)

    def elasticity_at(self, price: float) -> float:
        if not math.isfinite(price) or price <= 0.0:
            raise ElasticityError(f"price must be finite and > 0, got {price}")
        return self.elasticity

    def clearing_price(self, q_target: float) -> float | None:
        if not math.isfinite(q_target) or q_target <= 0.0:
            raise ElasticityError(f"q_target must be finite and > 0, got {q_target}")
        if abs(self.elasticity) < 1e-15:
            return None
        return self.p0 * ((q_target / self.q0) ** (1.0 / self.elasticity))


@dataclass(frozen=True)
class LogitDemand:
    """Order-book logit demand curve: Q(P) = Q_max / (1 + exp(-(alpha + beta * P)))."""

    q_max: float
    alpha: float
    beta: float

    def __post_init__(self) -> None:
        if not (math.isfinite(self.q_max) and self.q_max > 0.0):
            raise ElasticityError(f"q_max must be finite and > 0, got {self.q_max}")
        if not (math.isfinite(self.alpha) and math.isfinite(self.beta)):
            raise ElasticityError("alpha and beta must be finite")

    def demand(self, price: float) -> float:
        if not math.isfinite(price) or price <= 0.0:
            raise ElasticityError(f"price must be finite and > 0, got {price}")
        return self.q_max * _sigmoid(self.alpha + self.beta * price)

    def elasticity_at(self, price: float) -> float:
        if not math.isfinite(price) or price <= 0.0:
            raise ElasticityError(f"price must be finite and > 0, got {price}")
        frac = _sigmoid(self.alpha + self.beta * price)
        return self.beta * price * (1.0 - frac)

    def clearing_price(self, q_target: float) -> float | None:
        if not math.isfinite(q_target) or q_target <= 0.0:
            raise ElasticityError(f"q_target must be finite and > 0, got {q_target}")
        if q_target >= self.q_max or abs(self.beta) < 1e-15:
            return None
        logit_ratio = math.log(q_target / (self.q_max - q_target))
        p = (logit_ratio - self.alpha) / self.beta
        return p if p > 0.0 else None

    def unit_elastic_price(self, p_min: float = 1e-4, p_max: float = 1e6) -> float | None:
        """Solve e(P) = -1 on P > 0 via Brent's method when beta < 0."""
        if self.beta >= 0.0:
            return None

        def f(p: float) -> float:
            return self.elasticity_at(p) + 1.0

        lo = max(1e-6, p_min)
        if f(lo) < 0.0:
            lo = 1e-6
            while f(lo) < 0.0 and lo > 1e-12:
                lo *= 0.1
        if f(lo) < 0.0:
            return None

        hi = max(lo * 2.0, min(p_max, -2.0 / self.beta + max(0.0, -self.alpha / self.beta)))
        while f(hi) > 0.0 and hi < 1e8:
            hi *= 2.0
        if f(hi) > 0.0:
            return None
        return brent_root(f, lo, hi, tol=1e-12, max_iter=100)


@dataclass(frozen=True)
class IsoelasticFitResult:
    """Result of deterministic log-log OLS elasticity estimation."""

    model: IsoelasticDemand
    elasticity: float
    std_error: float
    intercept: float
    intercept_std_error: float
    r_squared: float
    n_obs: int


@dataclass(frozen=True)
class LogitFitResult:
    """Result of deterministic damped Newton-Raphson (IRLS) order-book logit calibration."""

    model: LogitDemand
    q_max: float
    alpha: float
    beta: float
    log_likelihood: float
    pseudo_r_squared: float
    iterations: int
    converged: bool


@dataclass(frozen=True)
class YieldDemandSensitivity:
    """Coupling between bond yield/duration and demand elasticity."""

    bond_id: str
    ytm: float
    bond_price: float
    modified_duration: float
    convexity: float
    demand: float
    price_elasticity: float
    yield_semi_elasticity: float
    demand_change_pct_per_1bp: float
    shock_bps: float
    shocked_price_up: float
    shocked_demand_up: float
    shocked_price_dn: float
    shocked_demand_dn: float


@dataclass(frozen=True)
class IssuanceOptimizationResult:
    """Issuance optimization evaluating clearing-price kink and interior e = -1 optimum."""

    q_issue: float
    p_min: float
    p_max: float
    clearing_price: float | None
    clearing_revenue: float | None
    interior_unit_elastic_price: float | None
    interior_revenue: float | None
    optimal_price: float
    optimal_quantity: float
    optimal_revenue: float
    elasticity_at_optimum: float
    binding_regime: str
    clearing_ytm: float | None = None
    optimal_ytm: float | None = None


def fit_isoelastic_ols(
    prices: Sequence[float] | np.ndarray,
    quantities: Sequence[float] | np.ndarray,
) -> IsoelasticFitResult:
    """Estimate constant price elasticity via log-log OLS: ln(Q) = a + e * ln(P)."""
    p_arr = np.asarray(prices, dtype=np.float64)
    q_arr = np.asarray(quantities, dtype=np.float64)

    if p_arr.ndim != 1 or q_arr.ndim != 1 or p_arr.shape != q_arr.shape:
        raise ElasticityError("prices and quantities must be 1D arrays of equal length")
    n = int(p_arr.shape[0])
    if n < 3:
        raise ElasticityError("At least 3 (price, quantity) observations are required for OLS + SE")
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise ElasticityError("prices and quantities must be finite")
    if np.any(p_arr <= 0.0) or np.any(q_arr <= 0.0):
        raise ElasticityError("prices and quantities must be strictly positive for log-log OLS")

    x = np.log(p_arr)
    y = np.log(q_arr)
    x_bar = float(np.mean(x))
    y_bar = float(np.mean(y))
    dx = x - x_bar
    dy = y - y_bar
    sxx = float(np.dot(dx, dx))
    if sxx <= 1e-18:
        raise ElasticityError("Price variance is too small to identify elasticity")

    sxy = float(np.dot(dx, dy))
    sst = float(np.dot(dy, dy))
    slope = sxy / sxx
    intercept = y_bar - slope * x_bar

    resid = y - (intercept + slope * x)
    sse = float(np.dot(resid, resid))
    s2 = sse / (n - 2)
    se_slope = math.sqrt(max(0.0, s2 / sxx))
    se_intercept = math.sqrt(max(0.0, s2 * (1.0 / n + (x_bar * x_bar) / sxx)))
    r2 = 1.0 - (sse / sst) if sst > 1e-18 else 1.0

    p0 = math.exp(x_bar)
    q0 = math.exp(intercept + slope * x_bar)
    model = IsoelasticDemand(p0=p0, q0=q0, elasticity=slope)
    return IsoelasticFitResult(
        model=model,
        elasticity=slope,
        std_error=se_slope,
        intercept=intercept,
        intercept_std_error=se_intercept,
        r_squared=r2,
        n_obs=n,
    )


def fit_logit_order_book(
    prices: Sequence[float] | np.ndarray,
    quantities: Sequence[float] | np.ndarray,
    q_max: float | None = None,
    max_iter: int = 100,
    tol: float = 1e-12,
) -> LogitFitResult:
    """Fit Q(P) = Q_max * sigmoid(alpha + beta*P) with fixed Q_max deterministically.

    Uses damped Newton-Raphson (IRLS) on the fractional logistic cross-entropy
    log-likelihood with standardized price covariates and Armijo backtracking line search.
    """
    p_arr = np.asarray(prices, dtype=np.float64)
    q_arr = np.asarray(quantities, dtype=np.float64)
    if p_arr.ndim != 1 or q_arr.ndim != 1 or p_arr.shape != q_arr.shape:
        raise ElasticityError("prices and quantities must be 1D arrays of equal length")
    if p_arr.shape[0] < 2:
        raise ElasticityError("At least 2 observations are required to fit logit demand")
    if not (np.all(np.isfinite(p_arr)) and np.all(np.isfinite(q_arr))):
        raise ElasticityError("prices and quantities must be finite")
    if np.any(p_arr <= 0.0) or np.any(q_arr < 0.0):
        raise ElasticityError("prices must be > 0 and quantities >= 0")

    fixed_q_max = float(np.max(q_arr)) if q_max is None else float(q_max)
    if not math.isfinite(fixed_q_max) or fixed_q_max <= 0.0:
        raise ElasticityError(f"q_max must be finite and > 0, got {fixed_q_max}")
    if np.any(q_arr > fixed_q_max + 1e-12):
        raise ElasticityError("Observed demand quantity exceeds fixed total order-book size q_max")

    y = np.clip(q_arr / fixed_q_max, 0.0, 1.0)
    p_mean = float(np.mean(p_arr))
    p_std = float(np.std(p_arr))
    if p_std <= 1e-12:
        raise ElasticityError("Price variance is too small to fit logit demand")

    z_p = (p_arr - p_mean) / p_std
    x_mat = np.column_stack([np.ones_like(z_p), z_p])

    # Tiny L2 stabilization prevents divergence when observations are perfectly separable
    ridge = 1e-12

    def log_lik(theta: np.ndarray) -> float:
        eta = np.clip(x_mat @ theta, -60.0, 60.0)
        ll = np.sum(y * eta - np.logaddexp(0.0, eta))
        return float(ll - 0.5 * ridge * np.dot(theta, theta))

    theta = np.array([0.0, 0.0], dtype=np.float64)
    cur_ll = log_lik(theta)
    converged = False
    iters = 0

    for it in range(1, max_iter + 1):
        iters = it
        eta = np.clip(x_mat @ theta, -60.0, 60.0)
        probs = 1.0 / (1.0 + np.exp(-eta))
        grad = x_mat.T @ (y - probs) - ridge * theta
        if float(np.linalg.norm(grad, ord=np.inf)) < tol:
            converged = True
            break

        weights = np.maximum(probs * (1.0 - probs), 1e-14)
        hess_neg = (x_mat.T * weights) @ x_mat + ridge * np.eye(2)
        step = np.linalg.solve(hess_neg, grad)

        alpha_step = 1.0
        slope_dir = float(np.dot(grad, step))
        while alpha_step > 1e-12:
            cand = theta + alpha_step * step
            cand_ll = log_lik(cand)
            if cand_ll >= cur_ll + 1e-4 * alpha_step * slope_dir:
                theta = cand
                cur_ll = cand_ll
                break
            alpha_step *= 0.5

        if float(np.linalg.norm(alpha_step * step, ord=np.inf)) < tol:
            converged = True
            break

    # Map standardized parameters back to raw price scale:
    # a_z + b_z * ((P - mean)/std) = (a_z - b_z*mean/std) + (b_z/std)*P
    beta = float(theta[1] / p_std)
    alpha = float(theta[0] - beta * p_mean)

    # Deviance R^2 = 1 - D_fit / D_null = 1 - (ll_sat - ll_fit) / (ll_sat - ll_null),
    # which properly reaches 1.0 for exact fractional logistic curves (where ll_sat < 0).
    y_bar = float(np.clip(np.mean(y), 1e-15, 1.0 - 1e-15))
    ll_null = float(np.sum(y * math.log(y_bar) + (1.0 - y) * math.log(1.0 - y_bar)))
    y_safe = np.clip(y, 1e-15, 1.0 - 1e-15)
    ll_sat = float(
        np.sum(
            np.where(
                (y > 0.0) & (y < 1.0), y * np.log(y_safe) + (1.0 - y) * np.log(1.0 - y_safe), 0.0
            )
        )
    )
    eta_final = np.clip(alpha + beta * p_arr, -60.0, 60.0)
    ll_fit = float(np.sum(y * eta_final - np.logaddexp(0.0, eta_final)))
    dev_null = ll_sat - ll_null
    dev_fit = ll_sat - ll_fit
    pseudo_r2 = 1.0 - (dev_fit / dev_null) if dev_null > 1e-15 else 1.0

    model = LogitDemand(q_max=fixed_q_max, alpha=alpha, beta=beta)
    return LogitFitResult(
        model=model,
        q_max=fixed_q_max,
        alpha=alpha,
        beta=beta,
        log_likelihood=ll_fit,
        pseudo_r_squared=pseudo_r2,
        iterations=iters,
        converged=converged,
    )


def yield_demand_sensitivity(
    term_sheet: TermSheet,
    ytm: float,
    demand_model: DemandModel,
    settlement_date: date | None = None,
    trade_date: date | None = None,
    calendar: HolidayCalendar | None = None,
    price_basis: str = "dirty",
    shock_bps: float = 10.0,
) -> YieldDemandSensitivity:
    """Link price elasticity of demand to bond modified duration and convexity."""
    risk = compute_risk(
        term_sheet,
        ytm=ytm,
        settlement_date=settlement_date,
        trade_date=trade_date,
        calendar=calendar,
    )
    basis = price_basis.strip().lower()
    if basis not in ("dirty", "clean"):
        raise ElasticityError(f"price_basis must be 'dirty' or 'clean', got {price_basis!r}")
    p0 = risk.dirty_price if basis == "dirty" else risk.clean_price
    q0 = demand_model.demand(p0)
    e0 = demand_model.elasticity_at(p0)

    # dQ/Q / dy = (dQ/Q / dP/P) * (dP/P / dy) = -e(P) * D_mod
    yield_semi = -e0 * risk.modified_duration
    pct_per_1bp = yield_semi * 1e-4 * 100.0

    dy = shock_bps * 1e-4
    rel_up = -risk.modified_duration * dy + 0.5 * risk.convexity * dy * dy
    rel_dn = risk.modified_duration * dy + 0.5 * risk.convexity * dy * dy
    p_up = p0 * (1.0 + rel_up)
    p_dn = p0 * (1.0 + rel_dn)

    return YieldDemandSensitivity(
        bond_id=term_sheet.bond_id,
        ytm=ytm,
        bond_price=p0,
        modified_duration=risk.modified_duration,
        convexity=risk.convexity,
        demand=q0,
        price_elasticity=e0,
        yield_semi_elasticity=yield_semi,
        demand_change_pct_per_1bp=pct_per_1bp,
        shock_bps=shock_bps,
        shocked_price_up=p_up,
        shocked_demand_up=demand_model.demand(p_up),
        shocked_price_dn=p_dn,
        shocked_demand_dn=demand_model.demand(p_dn),
    )


def optimize_issuance(
    demand_model: DemandModel,
    q_issue: float,
    p_min: float,
    p_max: float,
    term_sheet: TermSheet | None = None,
    settlement_date: date | None = None,
    calendar: HolidayCalendar | None = None,
) -> IssuanceOptimizationResult:
    """Maximize issuance proceeds R(P) = P * min(Q(P), Q_issue) on [p_min, p_max].

    Explicitly evaluates both the clearing-price kink Q(P_clear) = Q_issue and
    the interior unit-elasticity optimum e(P) = -1, plus interval endpoints,
    and reports which regime binds.
    """
    if not (math.isfinite(q_issue) and q_issue > 0.0):
        raise ElasticityError(f"q_issue must be finite and > 0, got {q_issue}")
    if not (math.isfinite(p_min) and math.isfinite(p_max) and 0.0 < p_min < p_max):
        raise ElasticityError(f"Must satisfy 0 < p_min < p_max, got [{p_min}, {p_max}]")

    def revenue(p: float) -> float:
        return p * min(demand_model.demand(p), q_issue)

    p_clear = demand_model.clearing_price(q_issue)
    rev_clear = revenue(p_clear) if (p_clear is not None and p_min <= p_clear <= p_max) else None

    p_interior: float | None = None
    rev_interior: float | None = None
    if isinstance(demand_model, LogitDemand):
        p_int = demand_model.unit_elastic_price(p_min=p_min, p_max=p_max)
        if p_int is not None:
            p_interior = p_int
            if p_min <= p_int <= p_max:
                rev_interior = revenue(p_int)

    candidates: list[tuple[str, float, float]] = [
        ("lower_bound_p_min", p_min, revenue(p_min)),
        ("upper_bound_p_max", p_max, revenue(p_max)),
    ]
    if p_clear is not None and p_min <= p_clear <= p_max:
        candidates.append(("clearing_kink", p_clear, revenue(p_clear)))
    if p_interior is not None and p_min <= p_interior <= p_max:
        candidates.append(("interior_e_minus_1", p_interior, revenue(p_interior)))

    # Tie-break prefers interior/kink deterministically on exact ties within 1e-12
    best_regime, best_p, best_rev = max(candidates, key=lambda item: item[2])
    opt_q = min(demand_model.demand(best_p), q_issue)
    opt_e = demand_model.elasticity_at(best_p)

    clearing_ytm: float | None = None
    optimal_ytm: float | None = None
    if term_sheet is not None and settlement_date is not None:
        if p_clear is not None:
            try:
                clearing_ytm = yield_from_price(
                    term_sheet,
                    target_price=p_clear,
                    settlement_date=settlement_date,
                    calendar=calendar,
                )
            except Exception:
                clearing_ytm = None
        try:
            optimal_ytm = yield_from_price(
                term_sheet, target_price=best_p, settlement_date=settlement_date, calendar=calendar
            )
        except Exception:
            optimal_ytm = None

    return IssuanceOptimizationResult(
        q_issue=q_issue,
        p_min=p_min,
        p_max=p_max,
        clearing_price=p_clear,
        clearing_revenue=rev_clear,
        interior_unit_elastic_price=p_interior,
        interior_revenue=rev_interior,
        optimal_price=best_p,
        optimal_quantity=opt_q,
        optimal_revenue=best_rev,
        elasticity_at_optimum=opt_e,
        binding_regime=best_regime,
        clearing_ytm=clearing_ytm,
        optimal_ytm=optimal_ytm,
    )
