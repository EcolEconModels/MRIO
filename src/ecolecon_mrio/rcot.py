"""Rectangular Choice-of-Technology (RCOT) linear programming for sparse MRIOs.

Dataset-agnostic, fail-closed primitives for static flow-balanced multi-regional
input-output (MRIO) choice-of-technology optimization with historically bounded
production alternatives:

1. Sparse Leontief solvers with separated linear-residual and Neumann-series
   convergence flags, parallel adjoint solves with residual verification, and
   Collatz-Wielandt productivity certification (``rho(A) < 1``).
2. Product aggregation ``product_aggregation_matrix``, active-cell purchaser
   final-use operator ``D^fin``, regional essential-consumption floor audits,
   and fixed bilateral supplier-share lifting ``U_j``.
3. Bounded-by-construction production alternatives from three unified sources
   (own historical snapshots, own nonnegative historical continuations, and
   contemporary cross-regional peers) scaled radially into each recipient's
   historical envelope ``(h_plus, h_minus, h_l1)`` BEFORE deduplication and
   Leontief projection.  Because every alternative in the finite library is
   individually admissible, any convex mixture ``sum_o xi_{j,o} <= x_{1,j}``
   satisfies all local directional and L1 bounds automatically without adding
   coefficient-level directional LP rows.
4. Direct finite-library RCOT + final-demand LP with inner lazy ``x_1 >= 0``
   (and optional ``x_1 == 0`` on baseline-inactive cells) cuts, clean 2-stage
   lexicographic tie-breaking that never discards a verified primary optimum,
   and independent full-economy reconstruction and validation.

Exact symmetric multi-pressure structural decomposition (SDA) lives in
``ecolecon_mrio.mrio_extension_sda``.
"""
from __future__ import annotations

import hashlib
import math
import resource
import sys
import threading
import warnings
import weakref
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any, cast

import numpy as np
from scipy.optimize import OptimizeResult, linprog
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, eye, hstack, vstack
from scipy.sparse.linalg import LinearOperator, bicgstab, gmres, spsolve

VALID_PRIMAL_OPTIMA: frozenset[str] = frozenset({
    "optimal",
    "primary_only_secondary_failed",
})

# HiGHS default small-matrix threshold (1e-9): preserves 8+ digits of accuracy on dense
# Leontief-projected matrices while avoiding 5x-10x fill-in from 1e-11 multi-hop noise.
# Full sparse (I - A1) x1 = y1 reconstruction verifies exact accounting independently.
HIGHS_SMALL_MATRIX_VALUE: float = 1.0e-9

RECIPE_SOURCE_SPATIAL = "spatial"
RECIPE_SOURCE_HIST_SNAP = "historical_snapshot"
RECIPE_SOURCE_HIST_CONT = "historical_continuation"
ALL_RECIPE_SOURCES: tuple[str, ...] = (
    RECIPE_SOURCE_HIST_SNAP,
    RECIPE_SOURCE_HIST_CONT,
    RECIPE_SOURCE_SPATIAL,
)
VALID_RECIPE_SOURCES: frozenset[str] = frozenset(ALL_RECIPE_SOURCES)

RECIPE_UNIVERSE_PRESETS: dict[str, tuple[str, ...]] = {
    "fixed": (),
    "spatial": (RECIPE_SOURCE_SPATIAL,),
    "historical_snapshot": (RECIPE_SOURCE_HIST_SNAP,),
    "historical_continuation": (RECIPE_SOURCE_HIST_CONT,),
    "historical_only": (RECIPE_SOURCE_HIST_SNAP, RECIPE_SOURCE_HIST_CONT),
    "spatial_historical": (RECIPE_SOURCE_HIST_SNAP, RECIPE_SOURCE_SPATIAL),
    "spatial_historical_continuation": ALL_RECIPE_SOURCES,
    "all": ALL_RECIPE_SOURCES,
}

# Bounded weakref caches for large immutable baseline matrices (e.g. 9800x9800 EXIOBASE)
_LARGE_SPARSE_CACHE_MAX = 4
_SPARSE_T_CSR_CACHE: dict[tuple[int, int, int, int, int, int], csr_matrix] = {}
_SPARSE_CSC_CACHE: dict[tuple[int, int, int, int, int, int], csc_matrix] = {}
_SPARSE_ZCW_CACHE: dict[tuple[int, int, int, int, int, int], tuple[np.ndarray, bool, float]] = {}


def normalize_recipe_sources(
    sources: Sequence[str] | str | None,
    *,
    default: tuple[str, ...] = ALL_RECIPE_SOURCES,
) -> tuple[str, ...]:
    """Normalize recipe source names or presets into canonical deduplicated order."""
    if sources is None:
        return tuple(default)
    if isinstance(sources, str):
        raw = sources.strip().lower()
        if not raw:
            return tuple(default)
        if raw in RECIPE_UNIVERSE_PRESETS:
            return RECIPE_UNIVERSE_PRESETS[raw]
        tokens = [tok.strip().lower() for tok in raw.split(",") if tok.strip()]
    else:
        tokens = [str(tok).strip().lower() for tok in sources if str(tok).strip()]
    out: list[str] = []
    for tok in tokens:
        if tok in RECIPE_UNIVERSE_PRESETS:
            for item in RECIPE_UNIVERSE_PRESETS[tok]:
                if item not in out:
                    out.append(item)
        elif tok in VALID_RECIPE_SOURCES:
            if tok not in out:
                out.append(tok)
        else:
            raise ValueError(
                f"Unknown recipe source {tok!r}; valid sources: {sorted(VALID_RECIPE_SOURCES)}, "
                f"presets: {sorted(RECIPE_UNIVERSE_PRESETS)}"
            )
    return tuple(s for s in ALL_RECIPE_SOURCES if s in out)


def is_valid_primal_optimum(status: str) -> bool:
    """Return True iff ``status`` represents a validated primal solution."""
    return str(status) in VALID_PRIMAL_OPTIMA


def _peak_rss_mb() -> float:
    raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return (raw / (1024.0 * 1024.0)) if sys.platform == "darwin" else (raw / 1024.0)


def product_aggregation_matrix(
    row_products: Sequence[str],
    products: Sequence[str],
) -> csr_matrix:
    """Build exact sparse product-aggregation matrix ``R in {0, 1}^{P x N}``."""
    p_map = {str(p): idx for idx, p in enumerate(products)}
    n = len(row_products)
    p = len(products)
    rows = np.empty(n, dtype=np.int64)
    for j, prod in enumerate(row_products):
        key = str(prod)
        if key not in p_map:
            raise ValueError(f"Unknown product {key!r} at cell index {j}")
        rows[j] = p_map[key]
    cols = np.arange(n, dtype=np.int64)
    data = np.ones(n, dtype=np.float64)
    return coo_matrix((data, (rows, cols)), shape=(p, n), dtype=np.float64).tocsr()


# ============================================================================
# Core Data Contracts
# ============================================================================


@dataclass(frozen=True)
class RcotValidationTolerances:
    """Explicit numerical tolerances for independent full-economy validation."""

    balance_abs: float = 1.0e-3
    balance_rel: float = 1.0e-7
    target_abs: float = 1.0e-2
    target_rel: float = 1.0e-5
    sign_guard_tol: float = 1.0e-2
    envelope_abs: float = 1.0e-2
    envelope_rel: float = 1.0e-5
    recipe_abs: float = 1.0e-2
    recipe_rel: float = 1.0e-5
    dir_recipe_abs: float = 1.0e-4
    dir_recipe_rel: float = 1.0e-6
    dir_recipe_coeff_tol: float = 1.0e-5
    pressure_abs: float = 1.0e-2
    pressure_rel: float = 1.0e-5
    va_abs_frac: float = 1.0e-5
    obj_abs: float = 1.0e-4
    obj_rel: float = 1.0e-4
    x1_min: float = 1.0e-2
    y1_min: float = 1.0e-2
    A1_min_entry: float = 1.0e-9
    inactive_x0_zero: float = 1.0e-3
    frozen_dx_abs_frac: float = 1.0e-2
    frozen_dx_pressure_rel_tol: float = 1.0e-4
    cost_share_tol: float = 1.0e-5


DEFAULT_RCOT_TOLERANCES = RcotValidationTolerances()


@dataclass(frozen=True)
class PeerRecipeOption:
    """One historically bounded production-recipe alternative for active cell ``col_j``."""

    col_j: int
    act_pos: int
    peer_col: int                    # donor cell index for spatial peers; -1 for own-history options
    source_label: str
    b_col: np.ndarray                # (P,) bounded product-level recipe b_{j,o}^H
    db_col: np.ndarray               # (P,) bounded recipe change d_{j,o} = b_{j,o}^H - b_{j,0}
    recipe_l1_dist: float            # ||d_{j,o}||_1 (always <= h_j by construction)
    pressure_intensities: np.ndarray # (N_pr,) direct intensities (own intensities under primary fixed convention)
    source_type: str = RECIPE_SOURCE_SPATIAL
    option_id: str = ""              # canonical id: 'hist_snap:{yr}', 'hist_cont:{ya}_{yb}', 'spatial:{col}'
    bound_scale: float = 1.0         # radial scaling factor s_{j,o} in (0, 1] applied to raw candidate
    source_year: int | None = None
    source_interval: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.source_type not in VALID_RECIPE_SOURCES:
            raise ValueError(f"Unknown PeerRecipeOption source_type: {self.source_type!r}")
        if not self.option_id:
            if self.source_type == RECIPE_SOURCE_SPATIAL:
                object.__setattr__(self, "option_id", f"spatial:{int(self.peer_col)}")
            elif self.source_type == RECIPE_SOURCE_HIST_SNAP and self.source_year is not None:
                object.__setattr__(self, "option_id", f"hist_snap:{int(self.source_year)}")
            elif self.source_type == RECIPE_SOURCE_HIST_CONT and self.source_interval is not None:
                object.__setattr__(
                    self,
                    "option_id",
                    f"hist_cont:{int(self.source_interval[0])}_{int(self.source_interval[1])}",
                )
            else:
                raise ValueError(f"PeerRecipeOption missing canonical option_id for {self.source_type!r}")


@dataclass(frozen=True)
class RcotModelInputs:
    """Dataset-agnostic baseline sparse MRIO state, operators, and historical recipes."""

    A0: csr_matrix
    B0: np.ndarray                      # (P, N) baseline product-level recipes
    R: csr_matrix                       # (P, N) product aggregation matrix
    x0: np.ndarray                      # (N,) baseline gross output (MEUR)
    y0_bal: np.ndarray                  # (N,) exact balanced final use (I - A0) x0
    F0_pos: np.ndarray                  # (P,) ordinary nonnegative adjustable baseline final use
    D_fin: csr_matrix                   # (N, P) active-cell purchaser final-use distribution operator
    pressure_intensities: np.ndarray    # (N_pr, N) direct pressure intensities
    baseline_pressure_totals: np.ndarray
    W_pressures: np.ndarray             # (N, N_pr) adjoints (I - A0^T)^{-1} pressure_intensities^T
    frozen_zero_mask: np.ndarray        # (N,) cells forced x_1 == 0
    endowment_prod_mask: np.ndarray     # (P,) endowment/extraction products excluded from recipe substitution
    cell_labels: tuple[str, ...]
    product_names: tuple[str, ...]
    pressure_names: tuple[str, ...]
    y0_adj_pos: np.ndarray | None = None
    frozen_delta_x_mask: np.ndarray | None = None
    W_frozen_dx: np.ndarray | None = None
    # Own historical product-level recipe observations (Section 5.1)
    hist_years: tuple[int, ...] | None = None
    hist_B: np.ndarray | None = None            # (T, P, N) observed product recipes
    hist_x: np.ndarray | None = None            # (T, N) gross outputs
    hist_valid_obs: np.ndarray | None = None    # (T, N) valid observation mask
    hist_db_norm: np.ndarray | None = None      # (T-1, P, N) cost-share-normalized annual changes
    hist_db_valid: np.ndarray | None = None     # (T-1, N) valid interval mask
    pressure_fd_coeffs: np.ndarray | None = None  # (N_pr, P) optional linear direct final-use pressure coeffs omega


@dataclass(frozen=True)
class RcotEnvelope:
    """Historical demand and recipe adjustment envelopes."""

    F_plus: np.ndarray                  # (P,) >= 0 max annual final-demand increase (MEUR)
    F_minus: np.ndarray                 # (P,) >= 0 max annual final-demand decrease (MEUR)
    H_F_primary: float                  # strict-group gross annual final-demand change (MEUR)
    H_F_secondary: float                # surrounding-group gross annual final-demand change (MEUR)
    delta_hist: np.ndarray              # (N,) >= 0 per-cell max annual L1 recipe change h_j
    H_rec_all: float                    # global annual recipe adjustment benchmark H_rec (MEUR)
    H_F_all: float | None = None        # all-product gross annual final-demand change (MEUR)
    recipe_dir_plus: np.ndarray | None = None    # (P, N) >= 0 max annual increase h_{p,j}^+
    recipe_dir_minus: np.ndarray | None = None   # (P, N) >= 0 max annual decrease h_{p,j}^-
    hist_snapshot_year_mask: np.ndarray | None = None  # (T,) valid snapshot years for sample
    hist_interval_mask: np.ndarray | None = None       # (T-1,) valid annual intervals for sample


@dataclass
class RcotActiveContext:
    """Finite frozen library of bounded recipe alternatives and precomputed L0 projections."""

    active_cols: np.ndarray
    primary_product_mask: np.ndarray
    S0_csc: csc_matrix
    fallback_shares: tuple[tuple[np.ndarray, np.ndarray], ...]
    U_lift_mats: list[csr_matrix]
    flat_peers: list[PeerRecipeOption]
    peer_act_idx: np.ndarray            # (m_peer,) active_pos index of each option
    rec_dists: np.ndarray               # (m_peer,) ||b_{j,o}^H - b_{j,0}||_1
    W_act: np.ndarray                   # (N, K) adjoints (I - A0^T)^{-1} e_{active_cols}
    M_act_xi: np.ndarray                # (K, m_peer) active-output response to bounded recipe activities
    M_act_p: np.ndarray                 # (K, n_p) active-output response to strict demand
    M_act_s: np.ndarray                 # (K, n_s) active-output response to surrounding demand
    M_press_xi: np.ndarray              # (N_pr, m_peer) pressure response to bounded recipe activities
    M_press_p: np.ndarray               # (N_pr, n_p) pressure response to strict demand
    M_press_s: np.ndarray               # (N_pr, n_s) pressure response to surrounding demand
    peer_mode: str = "cost_share_conserving"
    comove_direct_intensities: bool = False
    recipe_sources: tuple[str, ...] = ALL_RECIPE_SOURCES
    enforce_directional_bounds: bool = True
    library_census: dict[str, Any] = field(default_factory=dict)
    max_adjoint_residual: float = 0.0
    pressure_fd_coeffs_digest: str = ""
    _A_xi_cache: list[np.ndarray] | None = field(default=None, repr=False)
    _A_xi_sparse: csc_matrix | None = field(default=None, repr=False)
    _D_p: csr_matrix | None = field(default=None, repr=False)
    _D_s: csr_matrix | None = field(default=None, repr=False)
    _proj_cache: dict[tuple[bool, tuple[int, int], bytes], tuple[np.ndarray | None, np.ndarray, np.ndarray]] = field(
        default_factory=dict, repr=False,
    )
    _mix_csr_cache: dict[tuple[float, bool], csr_matrix] = field(default_factory=dict, repr=False)
    _cache_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


@dataclass(frozen=True)
class RcotLPProblemSpec:
    """Specification of one specialization of the unified Figure 10 master LP."""

    objective: str                      # 'min_common_stretch' | 'min_recipe_turnover' | 'min_pressure' | 'max_va' | 'max_tau' | 'min_product_fd' | 'max_product_fd'
    target_matrix: csr_matrix
    target_rhs: np.ndarray
    W_targets: np.ndarray
    allow_recipes: bool = True
    allow_secondary_fd: bool = True
    nu: float = 1.0                     # mixture cap sum_o xi_{j,o} <= nu * x_{1,j}; default 1.0 (no arbitrary cap)
    recipe_lambda: float = 1.0          # global recipe allowance beta in [0, 1]
    common_stretch_cap: float | None = None
    protected_floor_mask: np.ndarray | None = None
    expansion_cap_mask: np.ndarray | None = None
    sign_guard_matrix: csr_matrix | None = None
    W_sign_guards: np.ndarray | None = None
    primary_fd_sign_mask: np.ndarray | None = None
    pressure_upper_bounds: Mapping[int, float] | None = None
    pressure_equalities: Mapping[int, float] | None = None
    objective_pressure_idx: int = 0
    objective_product_idx: int = 0
    va_noncontracting: bool = False
    va_floor_frac: float | None = None
    fixed_secondary_fd: np.ndarray | None = None
    fixed_fd_all: np.ndarray | None = None
    fd_ineq_matrix: csr_matrix | np.ndarray | None = None
    fd_ineq_rhs: np.ndarray | None = None
    allow_inactive_activation: bool = False
    verify_directional_recipe_bounds: bool = True


@dataclass
class RcotReconstructedState:
    """Independently reconstructed full-economy counterfactual MRIO state."""

    A1: csr_matrix | None
    B1: np.ndarray | None
    x1: np.ndarray
    y1: np.ndarray
    dx: np.ndarray
    dF_all: np.ndarray
    pressure_intensities_1: np.ndarray
    delta_pressures: np.ndarray
    va_change_frac: float
    lambda_rec_realized: float
    common_stretch_realized: float
    strict_agg_ratio: float
    nonstrict_agg_ratio: float
    all_agg_ratio: float
    common_cell_max_ratio: float
    binding_common_product_idx: int
    binding_common_component: str
    max_balance_error: float
    min_x1_all: float
    min_y1_adj_pos: float
    max_fixed_y_drift: float
    min_A1_entry: float
    max_A1_modified_colsum: float
    max_cost_share_drift: float
    linear_solve_converged: bool
    neumann_series_converged: bool
    productivity_certified: bool
    collatz_wielandt_bound: float
    max_target_error: float
    max_abs_frozen_x1: float
    max_abs_inactive_x0_x1: float
    max_fd_agg_error: float
    max_recipe_balance_error: float
    max_supplier_lift_error: float
    va_col_residual_error: float
    max_abs_frozen_dx: float
    max_rel_frozen_dx: float
    frozen_dx_pressure_abs_err: np.ndarray
    frozen_dx_pressure_rel_err: np.ndarray
    frozen_dx_max_pressure_rel_err: float
    max_dir_recipe_violation: float
    max_dir_recipe_local_ratio: float
    max_dir_coeff_violation: float
    max_local_l1_violation: float
    max_local_recipe_id_err: float
    max_b1_clip_amount: float
    l0_activity_solve_ok: bool
    max_activity_vs_reconstructed_x1_diff: float
    tau_realized: float = math.nan


@dataclass(frozen=True)
class RcotValidationReport:
    """Structured fail-closed validation report computed independently on ``recon``."""

    passed: bool
    checks: dict[str, bool]
    failed_checks: tuple[str, ...]
    target_error_max: float
    objective_lp: float
    objective_reconstructed: float
    objective_gap: float


@dataclass
class RcotSolveResult:
    """Clean result record for a single or 2-stage lexicographic RCOT LP solve."""

    status: str                         # 'optimal' | 'primary_only_secondary_failed' | 'infeasible' | 'time_limit' | 'solver_failed'
    message: str
    objective_value: float
    xi_opt: np.ndarray
    dF_primary: np.ndarray
    dF_secondary: np.ndarray
    tau_opt: float = math.nan
    reconstructed: RcotReconstructedState | None = None
    validation: RcotValidationReport | None = None
    active_cols_final: int = 0
    active_options_final: int = 0
    active_nonbaseline_options: int = 0
    lazy_cut_rounds: int = 0
    internal_lp_solves: int = 0
    solve_seconds: float = 0.0
    peak_rss_mb: float = 0.0
    primary_status: str = ""
    secondary_status: str = ""
    primary_objective_value: float = math.nan
    secondary_objective_value: float = math.nan
    primary_lock_tol: float = math.nan
    requested_time_limit: float = math.nan
    solver_method_used: str = ""


# ============================================================================
# Sparse Leontief Solvers, Parallel Adjoints, and Collatz-Wielandt Productivity
# ============================================================================


def _sparse_cache_key(A: csr_matrix) -> tuple[int, int, int, int, int, int]:
    return (
        id(A),
        int(A.data.ctypes.data),
        int(A.indices.ctypes.data),
        int(A.indptr.ctypes.data),
        int(cast(tuple[int, int], A.shape)[0]),
        int(A.nnz),
    )


def _cached_transpose_csr(A: csr_matrix) -> csr_matrix:
    if A.nnz < 100_000:
        return A.T.tocsr()
    key = _sparse_cache_key(A)
    hit = _SPARSE_T_CSR_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SPARSE_T_CSR_CACHE) >= _LARGE_SPARSE_CACHE_MAX:
        _SPARSE_T_CSR_CACHE.pop(next(iter(_SPARSE_T_CSR_CACHE)))
    out = A.T.tocsr()
    _SPARSE_T_CSR_CACHE[key] = out
    weakref.finalize(A, _SPARSE_T_CSR_CACHE.pop, key, None)
    return out


def _cached_csc(A: csr_matrix) -> csc_matrix:
    if A.nnz < 100_000:
        return A.tocsc()
    key = _sparse_cache_key(A)
    hit = _SPARSE_CSC_CACHE.get(key)
    if hit is not None:
        return hit
    if len(_SPARSE_CSC_CACHE) >= _LARGE_SPARSE_CACHE_MAX:
        _SPARSE_CSC_CACHE.pop(next(iter(_SPARSE_CSC_CACHE)))
    out = A.tocsc()
    _SPARSE_CSC_CACHE[key] = out
    weakref.finalize(A, _SPARSE_CSC_CACHE.pop, key, None)
    return out


def solve_leontief_sparse(
    A: csr_matrix,
    rhs: np.ndarray,
    *,
    transpose: bool = False,
    tol: float = 1.0e-10,
    max_neumann_iters: int = 250,
    x0_guess: np.ndarray | None = None,
) -> tuple[np.ndarray, bool, bool]:
    """Solve ``(I - A) x = rhs`` (or transposed) sparsely.

    Returns ``(solution, linear_solve_converged, neumann_series_converged)``.
    ``neumann_series_converged`` is True ONLY when the Neumann power series
    converged within ``tol``; it is NEVER set to True by a Krylov/direct fallback.
    """
    n = cast(tuple[int, int], A.shape)[0]
    arr = np.asarray(rhs, dtype=np.float64)
    is_1d = arr.ndim == 1
    b = arr.reshape(n, 1) if is_1d else arr
    M = _cached_transpose_csr(A) if transpose else (A if isinstance(A, csr_matrix) else A.tocsr())
    scale = np.maximum(1.0, np.max(np.abs(b), axis=0))

    # Fast Krylov path for large semi-dense MRIOs (e.g. EXIOBASE 9800x9800)
    if n >= 500 and M.nnz >= 1_000_000:
        x = np.empty_like(b, dtype=np.float64)
        g_mat: np.ndarray | None = None
        if x0_guess is not None:
            g_arr = np.asarray(x0_guess, dtype=np.float64)
            g_mat = g_arr.reshape(n, 1) if g_arr.ndim == 1 else g_arr
            if g_mat.shape != b.shape:
                g_mat = None
        op = LinearOperator((n, n), matvec=lambda v: v - M.dot(v), dtype=np.float64)
        krylov_rtol = tol / max(10.0, math.sqrt(float(n)))
        I_minus_lazy: csc_matrix | None = None
        for c_i in range(b.shape[1]):
            bc = b[:, c_i]
            sc_i = float(scale[c_i])
            x0_c = g_mat[:, c_i] if (g_mat is not None and np.all(np.isfinite(g_mat[:, c_i]))) else None
            if x0_c is not None:
                r0 = x0_c - M.dot(x0_c) - bc
                rel0 = float(np.max(np.abs(r0), initial=0.0)) / max(sc_i, float(np.max(np.abs(x0_c), initial=1.0)))
                if math.isfinite(rel0) and rel0 <= tol * 0.5:
                    x[:, c_i] = x0_c
                    continue
            sol_c, info = gmres(op, bc, x0=x0_c, rtol=krylov_rtol, atol=0.0, restart=30, maxiter=100)
            accepted = False
            if info == 0 and np.all(np.isfinite(sol_c)):
                rc = sol_c - M.dot(sol_c) - bc
                rel_c = float(np.max(np.abs(rc), initial=0.0)) / max(sc_i, float(np.max(np.abs(sol_c), initial=1.0)))
                if math.isfinite(rel_c) and rel_c <= tol:
                    x[:, c_i] = sol_c
                    accepted = True
            if not accepted:
                x0_b = sol_c if np.all(np.isfinite(sol_c)) else x0_c
                sol_b, info_b = bicgstab(op, bc, x0=x0_b, rtol=krylov_rtol, atol=0.0, maxiter=250)
                if info_b == 0 and np.all(np.isfinite(sol_b)):
                    rb = sol_b - M.dot(sol_b) - bc
                    rel_b = float(np.max(np.abs(rb), initial=0.0)) / max(sc_i, float(np.max(np.abs(sol_b), initial=1.0)))
                    if math.isfinite(rel_b) and rel_b <= tol:
                        x[:, c_i] = sol_b
                        accepted = True
            if not accepted:
                if I_minus_lazy is None:
                    I_minus_lazy = (eye(n, format="csc") - M.tocsc()).tocsc()
                x[:, c_i] = np.asarray(spsolve(I_minus_lazy, bc), dtype=np.float64)
        res = x - M @ x - b
        rel_err = np.max(np.abs(res), axis=0) / np.maximum(scale, np.max(np.abs(x), axis=0))
        linear_ok = bool(np.all(np.isfinite(x)) and float(np.max(rel_err)) <= tol)
        return (x.reshape(-1) if is_1d else x), linear_ok, False

    x = b.copy()
    term = b.copy()
    neumann_ok = False
    for _ in range(max_neumann_iters):
        term = M @ term
        if not np.all(np.isfinite(term)):
            break
        x += term
        rel_step = float(np.max(np.max(np.abs(term), axis=0) / scale))
        if rel_step > 1.0e12:
            break
        if rel_step < tol * 0.1:
            neumann_ok = True
            break

    res = x - M @ x - b
    rel_err = np.max(np.abs(res), axis=0) / np.maximum(scale, np.max(np.abs(x), axis=0))
    linear_ok = bool(np.all(np.isfinite(x)) and float(np.max(rel_err)) <= tol)
    neumann_ok = bool(neumann_ok and linear_ok)

    if not linear_ok:
        I_minus = (eye(n, format="csc") - M.tocsc()).tocsc()
        for c_i in range(b.shape[1]):
            if not np.isfinite(rel_err[c_i]) or rel_err[c_i] > tol:
                x0_c = np.zeros(n, dtype=np.float64) if not np.all(np.isfinite(x[:, c_i])) else x[:, c_i]
                sol_c, info = bicgstab(I_minus, b[:, c_i], x0=x0_c, rtol=tol * 0.1, atol=0.0, maxiter=500)
                x[:, c_i] = (
                    sol_c
                    if (info == 0 and np.all(np.isfinite(sol_c)))
                    else np.asarray(spsolve(I_minus, b[:, c_i]), dtype=np.float64)
                )
        res2 = x - M @ x - b
        rel_err2 = np.max(np.abs(res2), axis=0) / np.maximum(scale, np.max(np.abs(x), axis=0))
        linear_ok = bool(np.all(np.isfinite(x)) and float(np.max(rel_err2)) <= tol)

    return (x.reshape(-1) if is_1d else x), linear_ok, neumann_ok


def replace_csc_columns_fast(
    A0_csc: csc_matrix,
    col_updates: Mapping[int, np.ndarray],
) -> tuple[csc_matrix, csr_matrix]:
    """Replace selected columns of a CSC matrix in one contiguous-slice pass."""
    if not col_updates:
        A_csc = A0_csc.copy()
        A_csr = A_csc.tocsr()
        A_csr.eliminate_zeros()
        return A_csc, A_csr

    n_rows, n_cols = cast(tuple[int, int], A0_csc.shape)
    mod_sorted = sorted(int(c) for c in col_updates)
    data_parts: list[np.ndarray] = []
    idx_parts: list[np.ndarray] = []
    indptr_out = np.zeros(n_cols + 1, dtype=np.int64)
    idx_dtype = A0_csc.indices.dtype
    prev = 0
    nnz_cur = 0
    for cj in mod_sorted:
        if cj > prev:
            p0, p1 = int(A0_csc.indptr[prev]), int(A0_csc.indptr[cj])
            data_parts.append(A0_csc.data[p0:p1])
            idx_parts.append(A0_csc.indices[p0:p1])
            indptr_out[prev + 1 : cj + 1] = (A0_csc.indptr[prev + 1 : cj + 1] - p0) + nnz_cur
            nnz_cur += p1 - p0
        col_v = np.asarray(col_updates[cj], dtype=np.float64).reshape(-1)
        nz = np.flatnonzero(col_v)
        data_parts.append(col_v[nz])
        idx_parts.append(nz.astype(idx_dtype, copy=False))
        nnz_cur += int(nz.size)
        indptr_out[cj + 1] = nnz_cur
        prev = cj + 1
    if prev < n_cols:
        p0, p1 = int(A0_csc.indptr[prev]), int(A0_csc.indptr[n_cols])
        data_parts.append(A0_csc.data[p0:p1])
        idx_parts.append(A0_csc.indices[p0:p1])
        indptr_out[prev + 1 : n_cols + 1] = (A0_csc.indptr[prev + 1 : n_cols + 1] - p0) + nnz_cur
        nnz_cur += p1 - p0

    data_all = np.concatenate(data_parts) if data_parts else np.zeros(0, dtype=np.float64)
    idx_all = np.concatenate(idx_parts) if idx_parts else np.zeros(0, dtype=idx_dtype)
    A1_csc = csc_matrix((data_all, idx_all, indptr_out), shape=(n_rows, n_cols))
    A1_csr = A1_csc.tocsr()
    A1_csr.eliminate_zeros()
    return A1_csc, A1_csr


def certify_productivity_collatz_wielandt(
    A: csr_matrix,
    *,
    tol: float = 1.0e-7,
    z_precomputed: np.ndarray | None = None,
) -> tuple[bool, float]:
    """Certify productivity ``rho(A) < 1`` for nonnegative ``A`` via Collatz-Wielandt."""
    n = cast(tuple[int, int], A.shape)[0]
    if A.nnz > 0 and float(A.data.min()) < -1.0e-12:
        return False, math.inf
    ones = np.ones(n, dtype=np.float64)
    if z_precomputed is not None:
        z = np.asarray(z_precomputed, dtype=np.float64).reshape(-1)
        lin_ok = z.size == n and bool(np.all(np.isfinite(z)))
    else:
        z, lin_ok, _ = solve_leontief_sparse(A, ones, transpose=False, tol=1.0e-10)
    if not lin_ok or not np.all(np.isfinite(z)) or float(np.min(z)) <= 1.0e-12:
        return False, math.inf
    Az = np.asarray(A.dot(z), dtype=np.float64).reshape(-1)
    res = float(np.max(np.abs((z - Az) - ones), initial=0.0))
    if res > tol * max(1.0, float(np.max(np.abs(z), initial=1.0))):
        return False, math.inf
    rho_cw = float(np.max(Az / z, initial=0.0))
    return bool(math.isfinite(rho_cw) and rho_cw < 1.0 - 1.0e-12), rho_cw


def _cached_z_cw(A: csr_matrix) -> tuple[np.ndarray, bool, float]:
    n = cast(tuple[int, int], A.shape)[0]
    ones = np.ones(n, dtype=np.float64)
    if A.nnz < 100_000:
        z_cw, lin_ok, _ = solve_leontief_sparse(A, ones, transpose=False, tol=1.0e-11)
        prod_ok, rho_cw = certify_productivity_collatz_wielandt(A, tol=1.0e-7, z_precomputed=z_cw if lin_ok else None)
        return z_cw, prod_ok, rho_cw
    key = _sparse_cache_key(A)
    hit = _SPARSE_ZCW_CACHE.get(key)
    if hit is not None:
        return hit
    z_cw, lin_ok, _ = solve_leontief_sparse(A, ones, transpose=False, tol=1.0e-11)
    prod_ok, rho_cw = certify_productivity_collatz_wielandt(A, tol=1.0e-7, z_precomputed=z_cw if lin_ok else None)
    if lin_ok and prod_ok:
        if len(_SPARSE_ZCW_CACHE) >= _LARGE_SPARSE_CACHE_MAX:
            _SPARSE_ZCW_CACHE.pop(next(iter(_SPARSE_ZCW_CACHE)))
        _SPARSE_ZCW_CACHE[key] = (z_cw, prod_ok, rho_cw)
        weakref.finalize(A, _SPARSE_ZCW_CACHE.pop, key, None)
    return z_cw, prod_ok, rho_cw


def verify_adjoint_matrix_residuals(
    A0: csr_matrix,
    W: np.ndarray,
    *,
    col_indices: Sequence[int] | np.ndarray | None = None,
    rhs_matrix: np.ndarray | None = None,
    tol: float = 1.0e-9,
    label: str = "W",
) -> float:
    """Fail-closed verification of ``(I - A_0^T) W = E`` once per loaded/built context."""
    n = cast(tuple[int, int], A0.shape)[0]
    W_arr = np.asarray(W, dtype=np.float64)
    if W_arr.ndim != 2 or W_arr.shape[0] != n:
        raise ValueError(f"{label} shape {W_arr.shape} incompatible with A0 dimension {n}")
    m = int(W_arr.shape[1])
    if (col_indices is None) == (rhs_matrix is None):
        raise ValueError("Specify exactly one of col_indices or rhs_matrix")
    if m == 0:
        return 0.0
    if not bool(np.all(np.isfinite(W_arr))):
        raise ValueError(f"{label} contains NaN/Inf entries")
    A0_T = _cached_transpose_csr(A0)
    R = W_arr - np.asarray(A0_T @ W_arr, dtype=np.float64)
    if col_indices is not None:
        idx_arr = np.asarray(col_indices, dtype=np.int64).reshape(-1)
        if idx_arr.size != m or int(idx_arr.min()) < 0 or int(idx_arr.max()) >= n:
            raise ValueError(f"{label} col_indices invalid")
        R[idx_arr, np.arange(m, dtype=np.int64)] -= 1.0
        rhs_norm = np.ones(m, dtype=np.float64)
    else:
        E_arr = np.asarray(rhs_matrix, dtype=np.float64)
        if E_arr.shape != W_arr.shape or not bool(np.all(np.isfinite(E_arr))):
            raise ValueError(f"{label} rhs_matrix shape/finiteness mismatch")
        R -= E_arr
        rhs_norm = np.max(np.abs(E_arr), axis=0)
    denom = np.maximum(1.0, np.maximum(rhs_norm, np.max(np.abs(W_arr), axis=0)))
    col_err = np.max(np.abs(R), axis=0) / denom
    max_err = float(np.max(col_err, initial=0.0))
    if (not math.isfinite(max_err)) or max_err > float(tol):
        bad = np.flatnonzero((~np.isfinite(col_err)) | (col_err > float(tol)))[:10].tolist()
        raise ValueError(
            f"Adjoint verification failed for {label}: max_rel_residual={max_err:.3e} > tol={tol:.2e} on cols {bad}"
        )
    return max_err


def solve_adjoint_leontief_parallel(
    A0: csr_matrix,
    E: np.ndarray,
    *,
    workers: int = 8,
    tol: float = 1.0e-10,
    max_neumann_iters: int = 250,
) -> np.ndarray:
    """Solve ``(I - A_0^T) W = E`` in parallel with fail-closed residual verification."""
    E_arr = np.asarray(E, dtype=np.float64)
    is_1d = E_arr.ndim == 1
    E_mat = E_arr.reshape(-1, 1) if is_1d else E_arr
    n, m = E_mat.shape
    if m == 0:
        return np.zeros((n, 0), dtype=np.float64)

    A0_T = _cached_transpose_csr(A0)
    if n >= 500 and A0_T.nnz >= 1_000_000 and m <= 64:
        op = LinearOperator((n, n), matvec=lambda v: v - A0_T.dot(v), dtype=np.float64)
        krylov_rtol = tol / max(10.0, math.sqrt(float(n)))

        def _solve_one(c_idx: int) -> tuple[int, np.ndarray, bool]:
            bc = E_mat[:, c_idx]
            if not np.all(np.isfinite(bc)):
                return c_idx, np.full(n, math.nan, dtype=np.float64), False
            sol_c, info = gmres(op, bc, rtol=krylov_rtol, atol=0.0, restart=30, maxiter=100)
            if info == 0 and np.all(np.isfinite(sol_c)):
                rc = sol_c - A0_T.dot(sol_c) - bc
                rel = float(np.max(np.abs(rc), initial=0.0)) / max(
                    1.0, float(np.max(np.abs(bc), initial=1.0)), float(np.max(np.abs(sol_c), initial=1.0))
                )
                if math.isfinite(rel) and rel <= tol:
                    return c_idx, sol_c, True
            fb_c, fb_ok, _ = solve_leontief_sparse(A0, bc, transpose=True, tol=tol)
            return c_idx, fb_c, bool(fb_ok and np.all(np.isfinite(fb_c)))

        W_fast = np.zeros((n, m), dtype=np.float64)
        n_w = max(1, min(int(workers), m))
        failed: list[int] = []
        if n_w == 1:
            for c_i in range(m):
                _, vec, ok_c = _solve_one(c_i)
                W_fast[:, c_i] = vec
                if not ok_c:
                    failed.append(c_i)
        else:
            with ThreadPoolExecutor(max_workers=n_w) as ex:
                for c_i, vec, ok_c in ex.map(_solve_one, range(m)):
                    W_fast[:, c_i] = vec
                    if not ok_c:
                        failed.append(c_i)
        if failed:
            raise RuntimeError(f"solve_adjoint_leontief_parallel failed on columns {failed[:10]}")
        verify_adjoint_matrix_residuals(A0, W_fast, rhs_matrix=E_mat, tol=tol, label="W_gmres")
        return W_fast.reshape(-1) if is_1d else W_fast

    n_workers = max(1, min(int(workers), m))
    col_chunks = [c for c in np.array_split(np.arange(m, dtype=np.int64), n_workers) if c.size > 0]

    def _solve_chunk(cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
        rhs_c = E_mat[:, cols]
        W_c = rhs_c.copy()
        term = rhs_c.copy()
        rhs_scale = np.maximum(1.0, np.max(np.abs(rhs_c), axis=0))
        conv = False
        for _ in range(max_neumann_iters):
            term = A0_T @ term
            if not np.all(np.isfinite(term)):
                break
            W_c += term
            step_ratio = np.max(np.abs(term), axis=0) / rhs_scale
            if not np.all(np.isfinite(step_ratio)) or float(np.max(step_ratio)) > 1.0e12:
                break
            if float(np.max(step_ratio)) < tol * 0.1:
                conv = True
                break
        res = W_c - A0_T @ W_c - rhs_c
        col_err = np.max(np.abs(res), axis=0) / np.maximum(rhs_scale, np.max(np.abs(W_c), axis=0))
        bad_mask = (~np.all(np.isfinite(W_c), axis=0)) | (~np.isfinite(col_err)) | (col_err > tol)
        bad = np.flatnonzero(bad_mask).tolist() if (not conv or bool(np.any(bad_mask))) else []
        return cols, W_c, bad

    W_out = np.zeros((n, m), dtype=np.float64)
    fallback_cols: list[int] = []
    if len(col_chunks) == 1:
        cols, W_c, bad = _solve_chunk(col_chunks[0])
        W_out[:, cols] = W_c
        fallback_cols.extend(int(cols[i]) for i in bad)
    else:
        with ThreadPoolExecutor(max_workers=len(col_chunks)) as ex:
            for cols, W_c, bad in ex.map(_solve_chunk, col_chunks):
                W_out[:, cols] = W_c
                fallback_cols.extend(int(cols[i]) for i in bad)

    if fallback_cols:
        fb = np.asarray(fallback_cols, dtype=np.int64)
        W_fb, fb_ok, _ = solve_leontief_sparse(A0, E_mat[:, fb], transpose=True, tol=tol)
        if not fb_ok or not np.all(np.isfinite(W_fb)):
            raise RuntimeError(f"solve_adjoint_leontief_parallel fallback failed on columns {fallback_cols[:10]}")
        W_out[:, fb] = W_fb

    verify_adjoint_matrix_residuals(A0, W_out, rhs_matrix=E_mat, tol=tol, label="W_parallel")
    return W_out.reshape(-1) if is_1d else W_out


# ============================================================================
# Operators: Final Use D^fin, Regional Floors, Supplier Shares, Bounded Recipes
# ============================================================================


def build_uniform_final_use_operator(
    y0_bal: np.ndarray,
    sigma_r: np.ndarray,
    R: csr_matrix,
    x0: np.ndarray | None = None,
) -> tuple[csr_matrix, np.ndarray]:
    """Build active-cell uniform final-use operator ``D^fin in R_+^{N x P}``."""
    n = y0_bal.size
    p = cast(tuple[int, int], R.shape)[0]
    row_prod = R.tocsc().indices
    active_mask = (np.asarray(x0, dtype=np.float64) > 1.0e-12) if x0 is not None else np.ones(n, dtype=bool)
    y_pos = np.where(active_mask, np.maximum(y0_bal, 0.0), 0.0)
    F0_pos = np.asarray(R.dot(y_pos), dtype=np.float64).reshape(-1)

    rr: list[np.ndarray] = []
    cc: list[np.ndarray] = []
    vv: list[np.ndarray] = []
    for pid in range(p):
        r_rows = np.flatnonzero(row_prod == pid)
        if F0_pos[pid] > 0.0:
            w = y_pos[r_rows] / F0_pos[pid]
        else:
            sig = np.where(active_mask[r_rows], np.maximum(sigma_r[r_rows], 0.0), 0.0)
            s_tot = float(sig.sum())
            w = (sig / s_tot) if s_tot > 0.0 else np.zeros(r_rows.size, dtype=np.float64)
        nz = w > 0.0
        if np.any(nz):
            rr.append(r_rows[nz])
            cc.append(np.full(int(nz.sum()), pid, dtype=np.int64))
            vv.append(w[nz])

    D_fin = (
        coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(n, p), dtype=np.float64).tocsr()
        if rr
        else csr_matrix((n, p), dtype=np.float64)
    )
    return D_fin, F0_pos


def build_purchaser_final_use_operator(
    y0_adj_pos: np.ndarray,
    R: csr_matrix,
    x0: np.ndarray,
    *,
    tol: float = 1.0e-12,
) -> tuple[csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Build purchaser-weighted final-use allocation operator ``D^fin`` on ordinary adjustable final use."""
    arr = np.asarray(y0_adj_pos, dtype=np.float64)
    if arr.ndim not in (1, 2):
        raise ValueError(f"y0_adj_pos must be 1D or 2D, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("y0_adj_pos contains non-finite values")
    if float(np.min(arr, initial=0.0)) < -tol:
        raise ValueError("y0_adj_pos contains negative entries; hold signed flows fixed separately")
    y_cell = np.sum(np.maximum(arr, 0.0), axis=1, dtype=np.float64) if arr.ndim == 2 else np.maximum(arr, 0.0)

    x0_arr = np.asarray(x0, dtype=np.float64).reshape(-1)
    n = x0_arr.size
    p = cast(tuple[int, int], R.shape)[0]
    if y_cell.size != n or cast(tuple[int, int], R.shape)[1] != n:
        raise ValueError("y0_adj_pos, R, and x0 dimensions are misaligned")
    inact_pos = (x0_arr <= tol) & (y_cell > tol)
    if np.any(inact_pos):
        raise ValueError(
            f"Baseline-inactive producer cells have positive adjustable final use (first: {np.flatnonzero(inact_pos)[:5].tolist()})"
        )

    row_prod = R.tocsc().indices
    F0_adj_pos = np.asarray(R.dot(y_cell), dtype=np.float64).reshape(-1)
    supported = F0_adj_pos > tol
    rr: list[np.ndarray] = []
    cc: list[np.ndarray] = []
    vv: list[np.ndarray] = []
    for pid in range(p):
        if not supported[pid]:
            continue
        r_rows = np.flatnonzero(row_prod == pid)
        w = y_cell[r_rows] / F0_adj_pos[pid]
        nz = w > 0.0
        if np.any(nz):
            rr.append(r_rows[nz])
            cc.append(np.full(int(nz.sum()), pid, dtype=np.int64))
            vv.append(w[nz])

    D_fin = (
        coo_matrix((np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))), shape=(n, p), dtype=np.float64).tocsr()
        if rr
        else csr_matrix((n, p), dtype=np.float64)
    )
    col_sums = np.asarray(D_fin.sum(axis=0), dtype=np.float64).reshape(-1)
    if np.any(supported) and float(np.max(np.abs(col_sums[supported] - 1.0), initial=0.0)) > 1.0e-12:
        raise RuntimeError("Purchaser-weighted D_fin failed unit column-sum check on supported products")
    if np.any(~supported) and float(np.max(np.abs(col_sums[~supported]), initial=0.0)) > 0.0:
        raise RuntimeError("Purchaser-weighted D_fin has nonzero column on unsupported product")
    return D_fin, F0_adj_pos, y_cell, supported


def verify_regional_consumption_floors(
    F0_cons_by_prod_reg: np.ndarray,
    F0_adj_pos: np.ndarray,
    dF_all: np.ndarray,
    protected_mask: np.ndarray,
    *,
    tol: float = 1.0e-5,
) -> dict[str, Any]:
    """Independently verify per-consuming-region non-deterioration across all regions."""
    F_cr = np.asarray(F0_cons_by_prod_reg, dtype=np.float64)
    F0_a = np.asarray(F0_adj_pos, dtype=np.float64).reshape(-1)
    f = np.asarray(dF_all, dtype=np.float64).reshape(-1)
    prot = np.asarray(protected_mask, dtype=bool).reshape(-1)
    if F_cr.ndim != 2 or F_cr.shape[0] != F0_a.size or f.size != F0_a.size or prot.size != F0_a.size:
        raise ValueError("verify_regional_consumption_floors inputs are misaligned")

    n_regs = F_cr.shape[1]
    min_change = math.inf
    worst_violation = 0.0
    zero_provision_pairs = 0
    vacuous_prods: list[int] = []
    violated_pairs: list[tuple[int, int, float]] = []
    for pid in np.flatnonzero(prot).tolist():
        cons_tot = float(F_cr[pid, :].sum())
        if cons_tot <= 1.0e-12 or F0_a[pid] <= 1.0e-12:
            vacuous_prods.append(int(pid))
            zero_provision_pairs += n_regs
            continue
        reg_changes = (F_cr[pid, :] / F0_a[pid]) * float(f[pid])
        zero_provision_pairs += int(np.count_nonzero(F_cr[pid, :] <= 1.0e-12))
        pos_mask = F_cr[pid, :] > 1.0e-12
        if np.any(pos_mask):
            min_change = min(min_change, float(np.min(reg_changes[pos_mask])))
        for q_idx in np.flatnonzero(reg_changes < -tol).tolist():
            viol = float(-reg_changes[q_idx])
            worst_violation = max(worst_violation, viol)
            violated_pairs.append((int(pid), int(q_idx), float(reg_changes[q_idx])))

    return {
        "passed": len(violated_pairs) == 0,
        "min_regional_change": float(min_change) if math.isfinite(min_change) else 0.0,
        "worst_violation": float(worst_violation),
        "zero_provision_pairs": int(zero_provision_pairs),
        "vacuous_protected_products": vacuous_prods,
        "violated_pairs_count": len(violated_pairs),
        "violated_pairs_sample": violated_pairs[:10],
    }


def verify_linear_fd_inequalities(
    fd_ineq_matrix: csr_matrix | np.ndarray,
    fd_ineq_rhs: np.ndarray | None,
    dF_all: np.ndarray,
    *,
    abs_tol: float = 1.0e-4,
    rel_tol: float = 1.0e-5,
    row_labels: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Independently verify generic linear final-demand inequalities ``H f >= h``."""
    H = csr_matrix(fd_ineq_matrix, dtype=np.float64)
    f = np.asarray(dF_all, dtype=np.float64).reshape(-1)
    H_shape = cast(tuple[int, int], H.shape)
    if H.ndim != 2 or H_shape[1] != f.size:
        raise ValueError(f"verify_linear_fd_inequalities shape mismatch: H={H_shape}, f={f.shape}")
    m = int(H_shape[0])
    h = np.zeros(m, dtype=np.float64) if fd_ineq_rhs is None else np.asarray(fd_ineq_rhs, dtype=np.float64).reshape(-1)
    if h.size != m:
        raise ValueError(f"verify_linear_fd_inequalities rhs length {h.size} != {m}")
    if m == 0:
        return {
            "passed": True,
            "row_count": 0,
            "active_row_count": 0,
            "zero_row_count": 0,
            "min_slack": 0.0,
            "worst_violation": 0.0,
            "violated_rows_count": 0,
            "violated_rows_sample": [],
        }

    vals = np.asarray(H.dot(f), dtype=np.float64).reshape(-1)
    H_abs = abs(H)
    row_l1 = np.asarray(H_abs.sum(axis=1), dtype=np.float64).reshape(-1)
    row_abs_dot = np.asarray(H_abs.dot(np.abs(f)), dtype=np.float64).reshape(-1)
    row_tols = float(abs_tol) * np.maximum(1.0, row_l1) + float(rel_tol) * np.maximum(1.0, np.maximum(np.abs(h), row_abs_dot))
    slacks = vals - h
    zero_rows = row_l1 <= 1.0e-15
    violated_idx = np.flatnonzero((~np.isfinite(slacks)) | (slacks < -row_tols))

    worst_viol = 0.0
    sample: list[dict[str, Any]] = []
    for r_i in violated_idx.tolist():
        sl = float(slacks[r_i])
        viol = float(-sl) if math.isfinite(sl) else math.inf
        worst_viol = max(worst_viol, viol)
        if len(sample) < 10:
            lbl = str(row_labels[r_i]) if (row_labels is not None and r_i < len(row_labels)) else f"row_{r_i}"
            sample.append({
                "row_idx": int(r_i),
                "label": lbl,
                "lhs": float(vals[r_i]),
                "rhs": float(h[r_i]),
                "slack": sl,
                "tol": float(row_tols[r_i]),
            })

    active_slacks = slacks[~zero_rows]
    min_slack = float(np.min(active_slacks)) if active_slacks.size > 0 else float(np.min(slacks))
    return {
        "passed": len(violated_idx) == 0,
        "row_count": m,
        "active_row_count": int(np.sum(~zero_rows)),
        "zero_row_count": int(np.sum(zero_rows)),
        "min_slack": min_slack,
        "worst_violation": float(worst_viol),
        "violated_rows_count": int(violated_idx.size),
        "violated_rows_sample": sample,
    }


def verify_source_specific_recipe_options(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    *,
    option_indices: Sequence[int] | None = None,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
) -> dict[str, Any]:
    """Independently verify source-specific recipe bounds across library or active options.

    Every option must obey nonnegativity, local L1 speed ``||d_{j,o}||_1 <= h_j``, and
    (under ``cost_share_conserving``) recipient intermediate expenditure-share conservation.
    ``historical_continuation`` options additionally MUST satisfy their stricter signed
    historical directional bounds ``-h_{p,j}^- <= d_{p,j,o} <= h_{p,j}^+`` even when
    realized snapshots and spatial peers are admitted under L1-only Option A.
    """
    indices = range(len(ctx.flat_peers)) if option_indices is None else [int(i) for i in option_indices]
    checked_by_src: dict[str, int] = {s: 0 for s in ALL_RECIPE_SOURCES}
    cont_dir_violations: list[dict[str, Any]] = []
    l1_violations: list[dict[str, Any]] = []
    nonneg_violations: list[dict[str, Any]] = []
    cs_violations: list[dict[str, Any]] = []
    peer_or_snap_dir_exceedances = 0

    max_cont_dir_viol = 0.0
    max_l1_viol = 0.0
    max_cs_drift = 0.0
    max_neg_entry = 0.0

    has_dir_env = env.recipe_dir_plus is not None and env.recipe_dir_minus is not None
    coeff_tol = float(tols.dir_recipe_coeff_tol)
    cs_tol = float(tols.cost_share_tol)

    for oi in indices:
        opt = ctx.flat_peers[oi]
        cj = int(opt.col_j)
        src = str(opt.source_type)
        checked_by_src[src] = checked_by_src.get(src, 0) + 1
        b0_j = model.B0[:, cj]
        b_col = opt.b_col
        db_col = opt.db_col

        neg_v = max(0.0, float(-np.min(b_col, initial=0.0)))
        max_neg_entry = max(max_neg_entry, neg_v)
        if neg_v > 1.0e-9 and len(nonneg_violations) < 10:
            nonneg_violations.append({"option_idx": oi, "col_j": cj, "source_type": src, "min_entry": -neg_v})

        if ctx.peer_mode == "cost_share_conserving":
            cs_d = abs(float(b_col.sum()) - float(b0_j.sum()))
            max_cs_drift = max(max_cs_drift, cs_d)
            if cs_d > cs_tol and len(cs_violations) < 10:
                cs_violations.append({"option_idx": oi, "col_j": cj, "source_type": src, "cost_share_drift": cs_d})

        l1_v = float(np.sum(np.abs(db_col))) - float(env.delta_hist[cj])
        max_l1_viol = max(max_l1_viol, l1_v)
        if l1_v > coeff_tol and len(l1_violations) < 10:
            l1_violations.append({"option_idx": oi, "col_j": cj, "source_type": src, "l1_excess": l1_v})

        if has_dir_env and env.recipe_dir_plus is not None and env.recipe_dir_minus is not None:
            hp = env.recipe_dir_plus[:, cj]
            hm = env.recipe_dir_minus[:, cj]
            dir_v = max(
                0.0,
                float(np.max(db_col - hp, initial=0.0)),
                float(np.max(-db_col - hm, initial=0.0)),
            )
            if src == RECIPE_SOURCE_HIST_CONT:
                max_cont_dir_viol = max(max_cont_dir_viol, dir_v)
                if dir_v > coeff_tol and len(cont_dir_violations) < 10:
                    cont_dir_violations.append({
                        "option_idx": oi,
                        "col_j": cj,
                        "option_id": opt.option_id,
                        "dir_violation": dir_v,
                    })
            elif dir_v > coeff_tol:
                peer_or_snap_dir_exceedances += 1

    passed = (
        len(cont_dir_violations) == 0
        and len(l1_violations) == 0
        and len(nonneg_violations) == 0
        and len(cs_violations) == 0
    )
    return {
        "passed": passed,
        "checked_by_source": checked_by_src,
        "continuation_directional_passed": len(cont_dir_violations) == 0,
        "max_continuation_dir_violation": float(max_cont_dir_viol),
        "continuation_dir_violations_sample": cont_dir_violations,
        "max_local_l1_violation": float(max(0.0, max_l1_viol)),
        "l1_violations_sample": l1_violations,
        "max_cost_share_drift": float(max_cs_drift),
        "cost_share_violations_sample": cs_violations,
        "max_neg_entry": float(max_neg_entry),
        "nonneg_violations_sample": nonneg_violations,
        "peer_or_snapshot_dir_exceedances_allowed_under_option_a": int(peer_or_snap_dir_exceedances),
    }


def build_supplier_shares_and_fallback(
    A0: csr_matrix,
    B0: np.ndarray,
    R: csr_matrix,
    x0: np.ndarray,
) -> tuple[csc_matrix, tuple[tuple[np.ndarray, np.ndarray], ...]]:
    """Build exact baseline bilateral supplier shares ``S_0`` and zero-safe sales fallback."""
    n = x0.size
    p = cast(tuple[int, int], R.shape)[0]
    row_prod = R.tocsc().indices
    A0_csc = A0.tocsc()
    s_data = np.empty_like(A0_csc.data)
    for j in range(n):
        lp, rp = int(A0_csc.indptr[j]), int(A0_csc.indptr[j + 1])
        if lp == rp:
            continue
        rows_j = A0_csc.indices[lp:rp]
        vals_j = A0_csc.data[lp:rp]
        den = B0[row_prod[rows_j], j]
        s_data[lp:rp] = np.where(den > 0.0, vals_j / np.where(den > 0.0, den, 1.0), 0.0)
    S0_csc = csc_matrix((s_data, A0_csc.indices.copy(), A0_csc.indptr.copy()), shape=A0_csc.shape)

    z_row_sales = np.asarray(A0.dot(x0), dtype=np.float64).reshape(-1)
    fallback: list[tuple[np.ndarray, np.ndarray]] = []
    for pid in range(p):
        rows_p = np.flatnonzero(row_prod == pid)
        wt = np.where(x0[rows_p] > 1.0e-12, np.maximum(z_row_sales[rows_p], 0.0), 0.0)
        tot = float(wt.sum())
        if tot <= 0.0:
            wt = np.maximum(x0[rows_p], 0.0)
            tot = float(wt.sum())
        if tot > 0.0:
            nz = wt > 0.0
            fallback.append((rows_p[nz], wt[nz] / tot))
        else:
            fallback.append((np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float64)))
    return S0_csc, tuple(fallback)


def build_column_lift_operator(
    col_j: int,
    S0_csc: csc_matrix,
    fallback_shares: Sequence[tuple[np.ndarray, np.ndarray]],
    row_prod: np.ndarray,
    n: int,
    p: int,
) -> csr_matrix:
    """Build sparse fixed-sourcing lifting matrix ``U_j in R_+^{N x P}`` for cell ``col_j``."""
    lp, rp = int(S0_csc.indptr[col_j]), int(S0_csc.indptr[col_j + 1])
    s_rows = S0_csc.indices[lp:rp]
    s_vals = S0_csc.data[lp:rp]
    s_prods = row_prod[s_rows]

    rr: list[np.ndarray] = []
    cc: list[np.ndarray] = []
    vv: list[np.ndarray] = []
    present = np.zeros(p, dtype=bool)
    if s_rows.size:
        rr.append(s_rows)
        cc.append(s_prods)
        vv.append(s_vals)
        present[s_prods] = True
    for mp in np.flatnonzero(~present).tolist():
        fb_r, fb_w = fallback_shares[int(mp)]
        if fb_r.size:
            rr.append(fb_r)
            cc.append(np.full(fb_r.size, int(mp), dtype=np.int64))
            vv.append(fb_w)
    if not rr:
        return csr_matrix((n, p), dtype=np.float64)
    U_j = coo_matrix(
        (np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
        shape=(n, p),
        dtype=np.float64,
    ).tocsr()
    U_j.sum_duplicates()
    return U_j


def construct_nonnegative_continuation_recipe(
    b0_j: np.ndarray,
    db_raw: np.ndarray,
    *,
    chi_j: float,
    peer_mode: str = "cost_share_conserving",
) -> tuple[np.ndarray | None, bool]:
    """Construct a balanced nonnegative continuation recipe from an observed annual change ``db_raw``.

    Clips decreases at available baseline headroom ``d_neg_feas = min(max(-db_raw, 0), b0_j)``
    and balances total increases against feasible decreases under ``cost_share_conserving`` so
    ``b_cont >= 0``, ``sum(b_cont) == chi_j``, and every entry stays within observed historical
    directional and L1 limits.  This is a constructed continuation, not an observed recipe.
    """
    b0 = np.asarray(b0_j, dtype=np.float64).reshape(-1)
    db = np.asarray(db_raw, dtype=np.float64).reshape(-1)
    if b0.shape != db.shape or not (bool(np.all(np.isfinite(b0))) and bool(np.all(np.isfinite(db)))):
        return None, False
    b0_nn = np.maximum(b0, 0.0)
    d_pos = np.maximum(db, 0.0)
    d_neg = np.maximum(-db, 0.0)
    d_neg_feas = np.minimum(d_neg, b0_nn)

    if peer_mode == "cost_share_conserving":
        m_neg = float(np.sum(d_neg_feas))
        m_pos = float(np.sum(d_pos))
        if m_neg <= 1.0e-14 or m_pos <= 1.0e-14:
            return None, False
        if m_neg <= m_pos:
            d_pos_use = d_pos * (m_neg / m_pos)
            d_neg_use = d_neg_feas
        else:
            d_pos_use = d_pos
            d_neg_use = d_neg_feas * (m_pos / m_neg)
        b_cont = np.maximum(0.0, b0_nn + d_pos_use - d_neg_use)
        cs = float(b_cont.sum())
        if cs >= 1.0 - 1.0e-4 or abs(cs - float(chi_j)) > 1.0e-9 * max(1.0, float(chi_j)):
            return None, False
        return b_cont, True
    if peer_mode in ("unrescaled", "unrescaled_20pct"):
        b_cont = np.maximum(0.0, b0_nn + d_pos - d_neg_feas)
        cs = float(b_cont.sum())
        if cs >= 1.0 - 1.0e-4 or abs(cs - float(chi_j)) > 0.20 * float(chi_j):
            return None, False
        return b_cont, True
    raise ValueError(f"Unknown peer_mode: {peer_mode!r}")


def bound_recipe_to_historical_envelope(
    b0_j: np.ndarray,
    b_tilde: np.ndarray,
    *,
    h_plus_j: np.ndarray | None,
    h_minus_j: np.ndarray | None,
    h_l1_j: float,
    enforce_directional: bool = True,
    zero_change_tol: float = 1.0e-14,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Scale candidate ``b_tilde`` radially into recipient ``j``'s historical envelope by construction.

    Computes ``delta = b_tilde - b0_j`` and:
      - when ``enforce_directional=True``:
            s = min(1, min_{p: delta_p > 0} h_plus_j[p] / delta_p,
                       min_{p: delta_p < 0} h_minus_j[p] / (-delta_p),
                       h_l1_j / ||delta||_1)
      - when ``enforce_directional=False`` (matched magnitude-only sensitivity):
            s = min(1, h_l1_j / ||delta||_1)
    and returns ``(b_H, d_H, s, ||d_H||_1)`` with ``b_H = b0_j + s * delta``.

    Unchanged candidates (``||delta||_1 <= zero_change_tol``) are discarded before dividing.
    Genuine observed zero bounds (``h_plus == 0`` with ``delta > 0`` or ``h_minus == 0`` with
    ``delta < 0``) yield exact ``s = 0.0`` (zero admissible movement).
    """
    b0 = np.maximum(0.0, np.asarray(b0_j, dtype=np.float64).reshape(-1))
    bt = np.maximum(0.0, np.asarray(b_tilde, dtype=np.float64).reshape(-1))
    if b0.shape != bt.shape or not (bool(np.all(np.isfinite(b0))) and bool(np.all(np.isfinite(bt)))):
        return b0.copy(), np.zeros_like(b0), 0.0, 0.0
    delta = bt - b0
    l1_raw = float(np.sum(np.abs(delta)))
    if (not math.isfinite(l1_raw)) or l1_raw <= zero_change_tol:
        return b0.copy(), np.zeros_like(b0), 0.0, 0.0
    if (not math.isfinite(float(h_l1_j))) or float(h_l1_j) <= 0.0:
        return b0.copy(), np.zeros_like(b0), 0.0, 0.0

    s_val = min(1.0, float(h_l1_j) / l1_raw)

    if enforce_directional:
        if h_plus_j is None or h_minus_j is None:
            raise ValueError("enforce_directional=True requires non-None h_plus_j and h_minus_j")
        hp = np.asarray(h_plus_j, dtype=np.float64).reshape(-1)
        hm = np.asarray(h_minus_j, dtype=np.float64).reshape(-1)
        if hp.shape != b0.shape or hm.shape != b0.shape:
            raise ValueError("h_plus_j / h_minus_j shape mismatch with b0_j")
        if not (bool(np.all(np.isfinite(hp))) and bool(np.all(np.isfinite(hm)))):
            raise ValueError("h_plus_j / h_minus_j contains non-finite values")
        if float(np.min(hp, initial=0.0)) < 0.0 or float(np.min(hm, initial=0.0)) < 0.0:
            raise ValueError("h_plus_j / h_minus_j contains negative values")

        pos = delta > 0.0
        if np.any(pos):
            if np.any(hp[pos] <= 0.0):
                return b0.copy(), np.zeros_like(b0), 0.0, 0.0
            s_val = min(s_val, float(np.min(hp[pos] / delta[pos])))
        neg = delta < 0.0
        if np.any(neg):
            if np.any(hm[neg] <= 0.0):
                return b0.copy(), np.zeros_like(b0), 0.0, 0.0
            s_val = min(s_val, float(np.min(hm[neg] / (-delta[neg]))))

    if (not math.isfinite(s_val)) or s_val <= 0.0:
        return b0.copy(), np.zeros_like(b0), 0.0, 0.0

    # Construct bounded recipe and guard against 1-ULP float64 overshoot on any bound
    b_H = np.maximum(0.0, b0 + s_val * delta)
    d_H = b_H - b0
    l1_H = float(np.sum(np.abs(d_H)))
    if enforce_directional and h_plus_j is not None and h_minus_j is not None:
        hp = np.asarray(h_plus_j, dtype=np.float64).reshape(-1)
        hm = np.asarray(h_minus_j, dtype=np.float64).reshape(-1)
        if (
            float(np.max(d_H - hp, initial=0.0)) > 1.0e-15
            or float(np.max(-d_H - hm, initial=0.0)) > 1.0e-15
            or l1_H > float(h_l1_j) * (1.0 + 1.0e-14)
        ):
            s_val *= 1.0 - 1.0e-12
            b_H = np.maximum(0.0, b0 + s_val * delta)
            d_H = b_H - b0
            l1_H = float(np.sum(np.abs(d_H)))
    elif l1_H > float(h_l1_j) * (1.0 + 1.0e-14):
        s_val *= 1.0 - 1.0e-12
        b_H = np.maximum(0.0, b0 + s_val * delta)
        d_H = b_H - b0
        l1_H = float(np.sum(np.abs(d_H)))

    return b_H, d_H, float(s_val), float(l1_H)


def eligible_peer_recipes_for_column(
    col_j: int,
    *,
    candidate_peer_cols: np.ndarray,
    B0: np.ndarray,
    chi_all: np.ndarray,
    x0: np.ndarray,
    x0_prod_total: float,
    cell_labels: Sequence[str],
    pressure_intensities: np.ndarray,
    h_l1_j: float,
    h_plus_j: np.ndarray | None = None,
    h_minus_j: np.ndarray | None = None,
    enforce_directional_bounds: bool = True,
    peer_mode: str = "cost_share_conserving",
    min_peer_output: float = 100.0,
    min_peer_global_share: float = 0.005,
    min_chi: float = 0.05,
    max_chi: float = 0.995,
    min_nonzero_inputs: int = 5,
    min_bounded_l1: float = 1.0e-10,
    dedup_l1_tol: float = 1.0e-11,
    dedup_linf_tol: float = 1.0e-12,
    max_peers_per_col: int = 0,
    comove_direct_intensities: bool = False,
    act_pos: int = 0,
    recipe_sources: Sequence[str] | str = ALL_RECIPE_SOURCES,
    hist_years: tuple[int, ...] | None = None,
    hist_B: np.ndarray | None = None,
    hist_x: np.ndarray | None = None,
    hist_valid_obs: np.ndarray | None = None,
    hist_snapshot_year_mask: np.ndarray | None = None,
    hist_interval_mask: np.ndarray | None = None,
    hist_db_norm: np.ndarray | None = None,
    hist_db_valid: np.ndarray | None = None,
    stats_out: dict[str, Any] | None = None,
) -> list[PeerRecipeOption]:
    """Construct historically bounded, exact-deduplicated canonical alternatives for ``col_j``.

    Sources (evaluated in canonical priority order: own history first, then spatial peers):
      1. ``historical_snapshot``: recipient's own observed historical recipes (no international
         market-share filter; retains recipient's own direct intensities).
      2. ``historical_continuation``: balanced nonnegative continuations of recipient's own
         historical annual changes (retains recipient's own direct intensities).
      3. ``spatial``: contemporary peers in other regions producing the same product.

    Every candidate is bounded via ``bound_recipe_to_historical_envelope`` BEFORE deduplication
    and BEFORE any Leontief projection; zero-movement candidates are discarded cleanly.
    """
    sources = normalize_recipe_sources(recipe_sources)
    if not sources or (not math.isfinite(float(h_l1_j))) or float(h_l1_j) <= 0.0:
        return []
    chi_j = float(chi_all[col_j])
    if float(x0[col_j]) <= 1.0e-12 or chi_j < min_chi or chi_j > max_chi:
        return []
    b0_j = np.asarray(B0[:, col_j], dtype=np.float64)
    if not bool(np.all(np.isfinite(b0_j))):
        return []
    own_pr = np.asarray(pressure_intensities[:, col_j], dtype=np.float64).copy()

    accepted_by_src: dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]] = {
        s: [(b0_j, b0_j > 0.0, own_pr)] for s in ALL_RECIPE_SOURCES
    }
    options_by_src: dict[str, list[PeerRecipeOption]] = {s: [] for s in ALL_RECIPE_SOURCES}
    raw_by_src = {s: 0 for s in ALL_RECIPE_SOURCES}
    kept_by_src = {s: 0 for s in ALL_RECIPE_SOURCES}
    zero_move_by_src = {s: 0 for s in ALL_RECIPE_SOURCES}
    dedup_dropped = 0

    def _try_accept(
        *,
        source_type: str,
        option_id: str,
        peer_col: int,
        source_label: str,
        b_tilde: np.ndarray,
        raw_pr_vec: np.ndarray,
        source_year: int | None = None,
        source_interval: tuple[int, int] | None = None,
    ) -> None:
        nonlocal dedup_dropped
        if not bool(np.all(np.isfinite(b_tilde))):
            return
        if float(b_tilde.sum()) >= 1.0 - 1.0e-4 or float(b_tilde.min()) < -1.0e-12:
            return
        raw_by_src[source_type] += 1
        b_H, d_H, s_val, l1_H = bound_recipe_to_historical_envelope(
            b0_j,
            b_tilde,
            h_plus_j=h_plus_j,
            h_minus_j=h_minus_j,
            h_l1_j=h_l1_j,
            enforce_directional=enforce_directional_bounds,
        )
        if s_val <= 0.0 or l1_H <= min_bounded_l1:
            zero_move_by_src[source_type] += 1
            return
        if float(b_H.sum()) >= 1.0 - 1.0e-4:
            zero_move_by_src[source_type] += 1
            return
        if comove_direct_intensities and source_type == RECIPE_SOURCE_SPATIAL:
            pr_use = (1.0 - s_val) * own_pr + s_val * raw_pr_vec
        else:
            pr_use = own_pr
        supp = b_H > 0.0
        for prev_b, prev_supp, prev_pr in accepted_by_src[source_type]:
            if not np.array_equal(supp, prev_supp):
                continue
            if comove_direct_intensities and float(np.max(np.abs(pr_use - prev_pr), initial=0.0)) > 1.0e-12:
                continue
            diff = np.abs(b_H - prev_b)
            if float(np.max(diff, initial=0.0)) <= dedup_linf_tol and float(np.sum(diff)) <= dedup_l1_tol:
                dedup_dropped += 1
                return
        accepted_by_src[source_type].append((b_H, supp, pr_use.copy()))
        options_by_src[source_type].append(PeerRecipeOption(
            col_j=int(col_j),
            act_pos=int(act_pos),
            peer_col=int(peer_col),
            source_label=source_label,
            b_col=b_H,
            db_col=d_H,
            recipe_l1_dist=l1_H,
            pressure_intensities=pr_use.copy(),
            source_type=source_type,
            option_id=option_id,
            bound_scale=s_val,
            source_year=source_year,
            source_interval=source_interval,
        ))

    # 1. Recipient's own observed historical snapshots (no international market-share filter)
    if (
        RECIPE_SOURCE_HIST_SNAP in sources
        and hist_B is not None
        and hist_years is not None
        and len(hist_years) > 0
    ):
        n_yr = len(hist_years)
        snap_mask = (
            np.asarray(hist_snapshot_year_mask, dtype=bool).reshape(-1)
            if hist_snapshot_year_mask is not None
            else np.ones(n_yr, dtype=bool)
        )
        for t_idx in range(n_yr):
            if not bool(snap_mask[t_idx]):
                continue
            if hist_valid_obs is not None and not bool(hist_valid_obs[t_idx, col_j]):
                continue
            if hist_x is not None and (not math.isfinite(float(hist_x[t_idx, col_j])) or float(hist_x[t_idx, col_j]) <= 1.0e-12):
                continue
            b_t = np.asarray(hist_B[t_idx, :, col_j], dtype=np.float64)
            if not bool(np.all(np.isfinite(b_t))) or float(b_t.min()) < -1.0e-12:
                continue
            b_t_nn = np.maximum(b_t, 0.0)
            chi_t = float(b_t_nn.sum())
            if chi_t <= 1.0e-12:
                continue
            if peer_mode == "cost_share_conserving":
                b_tilde = b_t_nn * (chi_j / chi_t)
            elif peer_mode in ("unrescaled", "unrescaled_20pct"):
                if abs(chi_t - chi_j) > 0.20 * chi_j:
                    continue
                b_tilde = b_t_nn
            else:
                raise ValueError(f"Unknown peer_mode: {peer_mode!r}")
            yr_val = int(hist_years[t_idx])
            _try_accept(
                source_type=RECIPE_SOURCE_HIST_SNAP,
                option_id=f"hist_snap:{yr_val}",
                peer_col=-1,
                source_label=f"{cell_labels[col_j]}@{yr_val}",
                b_tilde=b_tilde,
                raw_pr_vec=own_pr,
                source_year=yr_val,
            )

    # 2. Constructed nonnegative continuations from recipient's own annual historical changes
    if (
        RECIPE_SOURCE_HIST_CONT in sources
        and hist_years is not None
        and len(hist_years) >= 2
        and (hist_B is not None or hist_db_norm is not None)
    ):
        n_int = len(hist_years) - 1
        int_mask = (
            np.asarray(hist_interval_mask, dtype=bool).reshape(-1)
            if hist_interval_mask is not None
            else np.ones(n_int, dtype=bool)
        )
        for i_int in range(n_int):
            if not bool(int_mask[i_int]):
                continue
            db_step: np.ndarray | None = None
            if peer_mode == "cost_share_conserving" and hist_db_norm is not None:
                if hist_db_valid is not None and not bool(hist_db_valid[i_int, col_j]):
                    continue
                cand_db = np.asarray(hist_db_norm[i_int, :, col_j], dtype=np.float64)
                if bool(np.all(np.isfinite(cand_db))):
                    db_step = cand_db
            elif hist_B is not None:
                if hist_valid_obs is not None and not (bool(hist_valid_obs[i_int, col_j]) and bool(hist_valid_obs[i_int + 1, col_j])):
                    continue
                if hist_x is not None:
                    xa_v, xb_v = float(hist_x[i_int, col_j]), float(hist_x[i_int + 1, col_j])
                    if not (math.isfinite(xa_v) and math.isfinite(xb_v) and xa_v > 1.0e-12 and xb_v > 1.0e-12):
                        continue
                ba = np.asarray(hist_B[i_int, :, col_j], dtype=np.float64)
                bb = np.asarray(hist_B[i_int + 1, :, col_j], dtype=np.float64)
                if not (bool(np.all(np.isfinite(ba))) and bool(np.all(np.isfinite(bb)))):
                    continue
                if float(ba.min()) < -1.0e-12 or float(bb.min()) < -1.0e-12:
                    continue
                ba_nn, bb_nn = np.maximum(ba, 0.0), np.maximum(bb, 0.0)
                if peer_mode == "cost_share_conserving":
                    chi_a, chi_b = float(ba_nn.sum()), float(bb_nn.sum())
                    if chi_a <= 1.0e-12 or chi_b <= 1.0e-12:
                        continue
                    db_step = bb_nn * (chi_j / chi_b) - ba_nn * (chi_j / chi_a)
                else:
                    db_step = bb_nn - ba_nn
            if db_step is None:
                continue
            b_cont, ok_cont = construct_nonnegative_continuation_recipe(
                b0_j, db_step, chi_j=chi_j, peer_mode=peer_mode,
            )
            if not ok_cont or b_cont is None:
                continue
            ya, yb = int(hist_years[i_int]), int(hist_years[i_int + 1])
            _try_accept(
                source_type=RECIPE_SOURCE_HIST_CONT,
                option_id=f"hist_cont:{ya}_{yb}",
                peer_col=-1,
                source_label=f"{cell_labels[col_j]}:cont_{ya}_{yb}",
                b_tilde=b_cont,
                raw_pr_vec=own_pr,
                source_interval=(ya, yb),
            )

    # 3. Contemporary cross-regional spatial peers producing the same product
    if RECIPE_SOURCE_SPATIAL in sources:
        min_out = max(float(min_peer_output), float(min_peer_global_share) * float(x0_prod_total))
        spatial_cands: list[tuple[float, int, np.ndarray, np.ndarray]] = []
        for peer_j in candidate_peer_cols.tolist():
            if peer_j == col_j or float(x0[peer_j]) < min_out:
                continue
            chi_p = float(chi_all[peer_j])
            if chi_p < min_chi or chi_p > max_chi:
                continue
            b_p = B0[:, peer_j]
            if not bool(np.all(np.isfinite(b_p))) or float(b_p.min()) < -1.0e-12:
                continue
            if int(np.count_nonzero(b_p > 1.0e-12)) < min_nonzero_inputs:
                continue
            if peer_mode == "cost_share_conserving":
                b_tilde = b_p * (chi_j / chi_p)
            elif peer_mode in ("unrescaled", "unrescaled_20pct"):
                if abs(chi_p - chi_j) > 0.20 * chi_j:
                    continue
                b_tilde = b_p.copy()
            else:
                raise ValueError(f"Unknown peer_mode: {peer_mode!r}")
            src_p = peer_j if comove_direct_intensities else col_j
            spatial_cands.append((
                float(x0[peer_j]),
                int(peer_j),
                b_tilde,
                np.asarray(pressure_intensities[:, src_p], dtype=np.float64),
            ))
        spatial_cands.sort(key=lambda t: t[0], reverse=True)
        for _, peer_j, b_tilde, pr_vec in spatial_cands:
            _try_accept(
                source_type=RECIPE_SOURCE_SPATIAL,
                option_id=f"spatial:{peer_j}",
                peer_col=peer_j,
                source_label=str(cell_labels[peer_j]),
                b_tilde=b_tilde,
                raw_pr_vec=pr_vec,
            )

    # Apply per-source cap independently BEFORE cross-source deduplication so no source
    # crowds out another and every source subset S' <= S is an exact nested subset of S.
    cap_per_src = max(1, (int(max_peers_per_col) + len(ALL_RECIPE_SOURCES) - 1) // len(ALL_RECIPE_SOURCES)) if max_peers_per_col > 0 else 0
    options: list[PeerRecipeOption] = []
    merged_b: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = [(b0_j, b0_j > 0.0, own_pr)]
    for src_name in (RECIPE_SOURCE_HIST_SNAP, RECIPE_SOURCE_HIST_CONT, RECIPE_SOURCE_SPATIAL):
        cand_list = options_by_src[src_name]
        if cap_per_src > 0 and len(cand_list) > cap_per_src:
            cand_list = sorted(cand_list, key=lambda o: (-float(o.recipe_l1_dist), o.option_id))[:cap_per_src]
        for opt in cand_list:
            supp = opt.b_col > 0.0
            is_dup = False
            for prev_b, prev_supp, prev_pr in merged_b:
                if not np.array_equal(supp, prev_supp):
                    continue
                if comove_direct_intensities and float(np.max(np.abs(opt.pressure_intensities - prev_pr), initial=0.0)) > 1.0e-12:
                    continue
                diff = np.abs(opt.b_col - prev_b)
                if float(np.max(diff, initial=0.0)) <= dedup_linf_tol and float(np.sum(diff)) <= dedup_l1_tol:
                    is_dup = True
                    break
            if is_dup:
                dedup_dropped += 1
                continue
            merged_b.append((opt.b_col, supp, opt.pressure_intensities))
            kept_by_src[src_name] += 1
            options.append(opt)

    if stats_out is not None:
        stats_out["raw_by_source"] = raw_by_src
        stats_out["kept_by_source"] = kept_by_src
        stats_out["zero_move_by_source"] = zero_move_by_src
        stats_out["dedup_dropped_exact"] = dedup_dropped
    return options


def compute_bounded_recipe_library_census(
    model: RcotModelInputs,
    env: RcotEnvelope,
    *,
    primary_product_mask: np.ndarray,
    recipe_sources: Sequence[str] | str = ALL_RECIPE_SOURCES,
    enforce_directional_bounds: bool = True,
    peer_mode: str = "cost_share_conserving",
    min_peer_output: float = 100.0,
    min_peer_global_share: float = 0.005,
    min_nonzero_inputs: int = 5,
    max_peers_per_col: int = 0,
    comove_direct_intensities: bool = False,
) -> tuple[dict[int, list[PeerRecipeOption]], dict[str, Any]]:
    """Construct bounded alternatives across all eligible cells BEFORE any Leontief projection.

    Returns ``(options_by_col, census_summary)`` covering recipient counts, option counts,
    source shares, strict vs surrounding breakdown, and regional output shares.
    """
    sources = normalize_recipe_sources(recipe_sources)
    n = model.x0.size
    p = cast(tuple[int, int], model.R.shape)[0]
    row_prod = model.R.tocsc().indices
    chi_all = np.asarray(model.B0.sum(axis=0), dtype=np.float64)
    x0_prod = np.asarray(model.R.dot(model.x0), dtype=np.float64).reshape(-1)
    cols_by_prod = [np.flatnonzero(row_prod == pid) for pid in range(p)]
    prim_mask = np.asarray(primary_product_mask, dtype=bool).reshape(-1)
    endow_mask = np.asarray(model.endowment_prod_mask, dtype=bool).reshape(-1)
    fr_dx_mask = (
        np.asarray(model.frozen_delta_x_mask, dtype=bool).reshape(-1)
        if model.frozen_delta_x_mask is not None
        else np.zeros(n, dtype=bool)
    )

    total_x0 = float(np.sum(np.maximum(model.x0, 0.0)))
    non_endow_active_x0 = 0.0
    eligible_x0 = 0.0
    strict_elig_cells = 0
    surr_elig_cells = 0
    raw_by_src = {s: 0 for s in ALL_RECIPE_SOURCES}
    kept_by_src = {s: 0 for s in ALL_RECIPE_SOURCES}
    zero_move_by_src = {s: 0 for s in ALL_RECIPE_SOURCES}
    cells_with_src = {s: 0 for s in ALL_RECIPE_SOURCES}
    scales_by_src: dict[str, list[float]] = {s: [] for s in ALL_RECIPE_SOURCES}
    l1_by_src: dict[str, list[float]] = {s: [] for s in ALL_RECIPE_SOURCES}
    dedup_total = 0

    options_by_col: dict[int, list[PeerRecipeOption]] = {}
    for cj in range(n):
        if float(model.x0[cj]) <= 1.0e-12 or bool(model.frozen_zero_mask[cj]) or bool(fr_dx_mask[cj]):
            continue
        pid = int(row_prod[cj])
        if bool(endow_mask[pid]):
            continue
        non_endow_active_x0 += float(model.x0[cj])
        st: dict[str, Any] = {}
        opts = eligible_peer_recipes_for_column(
            cj,
            candidate_peer_cols=cols_by_prod[pid],
            B0=model.B0,
            chi_all=chi_all,
            x0=model.x0,
            x0_prod_total=float(x0_prod[pid]),
            cell_labels=model.cell_labels,
            pressure_intensities=model.pressure_intensities,
            h_l1_j=float(env.delta_hist[cj]),
            h_plus_j=(env.recipe_dir_plus[:, cj] if env.recipe_dir_plus is not None else None),
            h_minus_j=(env.recipe_dir_minus[:, cj] if env.recipe_dir_minus is not None else None),
            enforce_directional_bounds=enforce_directional_bounds,
            peer_mode=peer_mode,
            min_peer_output=min_peer_output,
            min_peer_global_share=min_peer_global_share,
            min_nonzero_inputs=min_nonzero_inputs,
            max_peers_per_col=max_peers_per_col,
            comove_direct_intensities=comove_direct_intensities,
            recipe_sources=sources,
            hist_years=model.hist_years,
            hist_B=model.hist_B,
            hist_x=model.hist_x,
            hist_valid_obs=model.hist_valid_obs,
            hist_snapshot_year_mask=env.hist_snapshot_year_mask,
            hist_interval_mask=env.hist_interval_mask,
            hist_db_norm=model.hist_db_norm,
            hist_db_valid=model.hist_db_valid,
            stats_out=st,
        )
        dedup_total += int(st.get("dedup_dropped_exact", 0))
        for s in ALL_RECIPE_SOURCES:
            raw_by_src[s] += int(st.get("raw_by_source", {}).get(s, 0))
            kept_by_src[s] += int(st.get("kept_by_source", {}).get(s, 0))
            zero_move_by_src[s] += int(st.get("zero_move_by_source", {}).get(s, 0))
        if opts:
            options_by_col[cj] = opts
            eligible_x0 += float(model.x0[cj])
            if bool(prim_mask[pid]):
                strict_elig_cells += 1
            else:
                surr_elig_cells += 1
            seen_s: set[str] = set()
            for o in opts:
                seen_s.add(o.source_type)
                scales_by_src[o.source_type].append(float(o.bound_scale))
                l1_by_src[o.source_type].append(float(o.recipe_l1_dist))
            for s in seen_s:
                cells_with_src[s] += 1

    by_source_summary: dict[str, dict[str, Any]] = {}
    for s in ALL_RECIPE_SOURCES:
        sc = np.asarray(scales_by_src[s], dtype=np.float64)
        l1s = np.asarray(l1_by_src[s], dtype=np.float64)
        by_source_summary[s] = {
            "raw_candidates": int(raw_by_src[s]),
            "zero_movement_dropped": int(zero_move_by_src[s]),
            "kept_bounded_options": int(kept_by_src[s]),
            "recipient_cells_covered": int(cells_with_src[s]),
            "median_bound_scale": float(np.median(sc)) if sc.size else math.nan,
            "frac_unclipped_scale_eq_1": float(np.mean(sc >= 1.0 - 1.0e-9)) if sc.size else math.nan,
            "median_bounded_l1": float(np.median(l1s)) if l1s.size else math.nan,
        }

    census = {
        "recipe_sources": list(sources),
        "enforce_directional_bounds": bool(enforce_directional_bounds),
        "peer_mode": str(peer_mode),
        "eligible_recipient_cells": int(len(options_by_col)),
        "strict_eligible_cells": int(strict_elig_cells),
        "surrounding_eligible_cells": int(surr_elig_cells),
        "total_bounded_options": int(sum(len(v) for v in options_by_col.values())),
        "eligible_output_share_of_total": (eligible_x0 / total_x0) if total_x0 > 0.0 else 0.0,
        "eligible_output_share_of_non_endowment": (
            eligible_x0 / non_endow_active_x0 if non_endow_active_x0 > 0.0 else 0.0
        ),
        "dedup_dropped_exact": int(dedup_total),
        "by_source": by_source_summary,
    }
    return options_by_col, census


def _validate_pressure_fd_coeffs(model: RcotModelInputs) -> np.ndarray | None:
    """Validate optional product-level direct final-use pressure coefficients ``omega``."""
    if model.pressure_fd_coeffs is None:
        return None
    n_pr = int(model.W_pressures.shape[1])
    p = int(model.B0.shape[0])
    arr = np.asarray(model.pressure_fd_coeffs, dtype=np.float64)
    if arr.shape != (n_pr, p):
        raise ValueError(f"pressure_fd_coeffs shape {arr.shape} incompatible with (N_pr={n_pr}, P={p})")
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("pressure_fd_coeffs contains non-finite values")
    d_fin_colsum = np.asarray(model.D_fin.sum(axis=0), dtype=np.float64).reshape(-1)
    unsup_prod = d_fin_colsum <= 1.0e-12
    if bool(np.any(unsup_prod)) and float(np.max(np.abs(arr[:, unsup_prod]), initial=0.0)) > 1.0e-12:
        raise ValueError("pressure_fd_coeffs must be zero on unsupported final-demand products (D_fin colsum == 0)")
    return arr


def _pressure_fd_coeffs_digest(fd_coeffs: np.ndarray | None) -> str:
    """Return deterministic SHA-256 prefix binding a context to ``model.pressure_fd_coeffs``."""
    if fd_coeffs is None:
        return ""
    arr = np.ascontiguousarray(fd_coeffs, dtype=np.float64)
    h = hashlib.sha256()
    h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    h.update(arr.tobytes())
    return h.hexdigest()[:16]


def build_rcot_active_context(
    model: RcotModelInputs,
    env: RcotEnvelope,
    *,
    primary_product_mask: np.ndarray,
    recipe_sources: Sequence[str] | str = ALL_RECIPE_SOURCES,
    enforce_directional_bounds: bool = True,
    max_active_cols: int | None = None,
    max_peers_per_col: int = 0,
    active_cols_override: np.ndarray | None = None,
    W_act_precomputed: np.ndarray | None = None,
    peer_mode: str = "cost_share_conserving",
    min_peer_output: float = 100.0,
    min_peer_global_share: float = 0.005,
    min_nonzero_inputs: int = 5,
    comove_direct_intensities: bool = False,
    workers: int = 8,
) -> RcotActiveContext:
    """Build ONE deterministic finite library of historically bounded recipes and L0 projections.

    Steps:
      1. Construct bounded alternatives for all non-endowment active producers BEFORE any
         Leontief projection (zero-movement producers consume zero slots).
      2. If ``max_active_cols`` is None/<=0 or covers all eligible producers, retain the
         COMPLETE eligible bounded library; otherwise select deterministically by empirical
         baseline economic relevance (strict transition producers first by output, then
         surrounding producers by output * local historical envelope ``x0_j * h_j`` —
         NEVER by environmental intensity or desired environmental outcome).
      3. Solve adjoint rows ``W_act`` once, verify adjoint residuals, and precompute
         ``M_act_*`` and ``M_press_*`` projections.
    """
    sources = normalize_recipe_sources(recipe_sources)
    n = model.x0.size
    p = cast(tuple[int, int], model.R.shape)[0]
    row_prod = model.R.tocsc().indices
    prim_mask = np.asarray(primary_product_mask, dtype=bool).reshape(-1)
    p_idx = np.flatnonzero(prim_mask)
    s_idx = np.flatnonzero(~prim_mask)

    options_by_col, census = compute_bounded_recipe_library_census(
        model,
        env,
        primary_product_mask=prim_mask,
        recipe_sources=sources,
        enforce_directional_bounds=enforce_directional_bounds,
        peer_mode=peer_mode,
        min_peer_output=min_peer_output,
        min_peer_global_share=min_peer_global_share,
        min_nonzero_inputs=min_nonzero_inputs,
        max_peers_per_col=max_peers_per_col,
        comove_direct_intensities=comove_direct_intensities,
    )

    orig_override_cols: list[int] | None = None
    if active_cols_override is not None:
        orig_override_cols = [int(c) for c in np.asarray(active_cols_override, dtype=np.int64).reshape(-1).tolist()]
        sel_cols = np.array(
            sorted({c for c in orig_override_cols if c in options_by_col}),
            dtype=np.int64,
        )
        selection_rule = "explicit_override"
    else:
        elig_cols = sorted(options_by_col.keys())
        if max_active_cols is None or int(max_active_cols) <= 0 or len(elig_cols) <= int(max_active_cols):
            sel_cols = np.asarray(elig_cols, dtype=np.int64)
            selection_rule = "complete_eligible_bounded_library"
        else:
            # Deterministic empirical relevance ranking (output & historical turnover potential; no pressure bias)
            cap = int(max_active_cols)
            strict_c = [c for c in elig_cols if bool(prim_mask[int(row_prod[c])])]
            surr_c = [c for c in elig_cols if not bool(prim_mask[int(row_prod[c])])]
            strict_c.sort(key=lambda c: (-float(model.x0[c] * max(1.0e-6, float(env.delta_hist[c]))), c))
            surr_c.sort(key=lambda c: (-float(model.x0[c] * max(1.0e-6, float(env.delta_hist[c]))), c))
            # Reserve up to half the cap (or all available) for strict transition producers, rest for largest surrounding
            chosen_strict = strict_c[: min(len(strict_c), max(cap // 2, cap - len(surr_c)))]
            rem = cap - len(chosen_strict)
            chosen_surr = surr_c[:rem]
            if len(chosen_strict) + len(chosen_surr) < cap:
                extra = [c for c in strict_c[len(chosen_strict) :] + surr_c[len(chosen_surr) :]]
                chosen = (chosen_strict + chosen_surr + extra)[:cap]
            else:
                chosen = chosen_strict + chosen_surr
            sel_cols = np.asarray(sorted(chosen), dtype=np.int64)
            selection_rule = f"deterministic_economic_relevance_top_{cap}"

    k_act = int(sel_cols.size)
    if W_act_precomputed is not None:
        W_pre = np.asarray(W_act_precomputed, dtype=np.float64)
        if k_act == 0:
            W_act = np.zeros((n, 0), dtype=np.float64)
            max_adj_res = 0.0
        else:
            if orig_override_cols is not None and W_pre.shape == (n, len(orig_override_cols)):
                col_to_wpos = {c: idx for idx, c in enumerate(orig_override_cols)}
                W_act = W_pre[:, [col_to_wpos[int(c)] for c in sel_cols.tolist()]].copy()
            else:
                W_act = W_pre
            max_adj_res = verify_adjoint_matrix_residuals(
                model.A0, W_act, col_indices=sel_cols, tol=1.0e-9, label="W_act_precomputed",
            )
    elif k_act > 0:
        E_act = np.zeros((n, k_act), dtype=np.float64)
        E_act[sel_cols, np.arange(k_act, dtype=np.int64)] = 1.0
        W_act = solve_adjoint_leontief_parallel(model.A0, E_act, workers=workers, tol=1.0e-10)
        max_adj_res = verify_adjoint_matrix_residuals(
            model.A0, W_act, col_indices=sel_cols, tol=1.0e-9, label="W_act",
        )
    else:
        W_act = np.zeros((n, 0), dtype=np.float64)
        max_adj_res = 0.0

    S0_csc, fallback = build_supplier_shares_and_fallback(model.A0, model.B0, model.R, model.x0)
    U_lift_mats: list[csr_matrix] = []
    flat_peers: list[PeerRecipeOption] = []
    A_xi_cols: list[np.ndarray] = []

    for a_pos, cj in enumerate(sel_cols.tolist()):
        U_j = build_column_lift_operator(cj, S0_csc, fallback, row_prod, n, p)
        U_lift_mats.append(U_j)
        for opt in options_by_col.get(cj, ()):
            opt_a = replace(opt, act_pos=int(a_pos))
            flat_peers.append(opt_a)
            A_xi_cols.append(np.asarray(U_j.dot(opt_a.db_col), dtype=np.float64).reshape(-1))

    m_peer = len(flat_peers)
    peer_act_idx = np.array([o.act_pos for o in flat_peers], dtype=np.int64) if m_peer else np.zeros(0, dtype=np.int64)
    rec_dists = np.array([o.recipe_l1_dist for o in flat_peers], dtype=np.float64) if m_peer else np.zeros(0, dtype=np.float64)

    D_csc = model.D_fin.tocsc()
    D_p = D_csc[:, p_idx].tocsr()
    D_s = D_csc[:, s_idx].tocsr()

    if m_peer > 0:
        A_xi_mat = np.column_stack(A_xi_cols)  # (N, m_peer)
        M_act_xi = (W_act.T @ A_xi_mat) if k_act > 0 else np.zeros((0, m_peer), dtype=np.float64)
        M_press_xi = model.W_pressures.T @ A_xi_mat
        if comove_direct_intensities:
            for o_i, opt in enumerate(flat_peers):
                if opt.source_type == RECIPE_SOURCE_SPATIAL:
                    M_press_xi[:, o_i] += opt.pressure_intensities - model.pressure_intensities[:, opt.col_j]
    else:
        M_act_xi = np.zeros((k_act, 0), dtype=np.float64)
        M_press_xi = np.zeros((model.W_pressures.shape[1], 0), dtype=np.float64)

    M_act_p = np.asarray(W_act.T @ D_p, dtype=np.float64) if k_act > 0 else np.zeros((0, p_idx.size), dtype=np.float64)
    M_act_s = np.asarray(W_act.T @ D_s, dtype=np.float64) if k_act > 0 else np.zeros((0, s_idx.size), dtype=np.float64)
    M_press_p = np.asarray(model.W_pressures.T @ D_p, dtype=np.float64)
    M_press_s = np.asarray(model.W_pressures.T @ D_s, dtype=np.float64)
    fd_coeffs = _validate_pressure_fd_coeffs(model)
    if fd_coeffs is not None:
        M_press_p = M_press_p + fd_coeffs[:, p_idx]
        M_press_s = M_press_s + fd_coeffs[:, s_idx]

    sel_x0 = float(np.sum(model.x0[sel_cols])) if k_act > 0 else 0.0
    tot_x0 = float(np.sum(np.maximum(model.x0, 0.0)))
    census_full = dict(census)
    census_full.update({
        "selection_rule": selection_rule,
        "selected_active_cols": int(k_act),
        "selected_bounded_options": int(m_peer),
        "selected_output_share_of_total": (sel_x0 / tot_x0) if tot_x0 > 0.0 else 0.0,
        "max_adjoint_residual": float(max_adj_res),
    })

    return RcotActiveContext(
        active_cols=sel_cols,
        primary_product_mask=prim_mask.copy(),
        S0_csc=S0_csc,
        fallback_shares=fallback,
        U_lift_mats=U_lift_mats,
        flat_peers=flat_peers,
        peer_act_idx=peer_act_idx,
        rec_dists=rec_dists,
        W_act=W_act,
        M_act_xi=M_act_xi,
        M_act_p=M_act_p,
        M_act_s=M_act_s,
        M_press_xi=M_press_xi,
        M_press_p=M_press_p,
        M_press_s=M_press_s,
        peer_mode=str(peer_mode),
        comove_direct_intensities=bool(comove_direct_intensities),
        recipe_sources=sources,
        enforce_directional_bounds=bool(enforce_directional_bounds),
        library_census=census_full,
        max_adjoint_residual=float(max_adj_res),
        pressure_fd_coeffs_digest=_pressure_fd_coeffs_digest(fd_coeffs),
        _A_xi_cache=A_xi_cols,
        _D_p=D_p,
        _D_s=D_s,
    )


def refresh_rcot_context_pressures(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
) -> RcotActiveContext:
    """Recompute pressure projections on an existing context for an updated pressure stack or ``pressure_fd_coeffs``."""
    n = int(model.x0.size)
    p = int(model.B0.shape[0])
    if ctx.primary_product_mask.size != p:
        raise ValueError(f"Context primary_product_mask length {ctx.primary_product_mask.size} != model P={p}")
    if ctx.W_act.shape[0] != n:
        raise ValueError(f"Context W_act rows {ctx.W_act.shape[0]} != model N={n}")

    p_idx = np.flatnonzero(ctx.primary_product_mask)
    s_idx = np.flatnonzero(~ctx.primary_product_mask)
    D_p = ctx._D_p if ctx._D_p is not None else model.D_fin.tocsc()[:, p_idx].tocsr()
    D_s = ctx._D_s if ctx._D_s is not None else model.D_fin.tocsc()[:, s_idx].tocsr()

    fd_coeffs = _validate_pressure_fd_coeffs(model)
    new_peers: list[PeerRecipeOption] = []
    for opt in ctx.flat_peers:
        own_pr = model.pressure_intensities[:, int(opt.col_j)]
        if ctx.comove_direct_intensities and opt.source_type == RECIPE_SOURCE_SPATIAL and int(opt.peer_col) >= 0:
            s_val = float(opt.bound_scale)
            pr_use = (1.0 - s_val) * own_pr + s_val * model.pressure_intensities[:, int(opt.peer_col)]
        else:
            pr_use = own_pr
        new_peers.append(replace(opt, pressure_intensities=np.asarray(pr_use, dtype=np.float64).copy()))
    m_peer = len(new_peers)
    n_pr = int(model.W_pressures.shape[1])
    if m_peer > 0:
        A_xi_sp = _get_or_build_A_xi_sparse(ctx)
        M_press_xi = np.asarray(model.W_pressures.T @ A_xi_sp, dtype=np.float64)
        if ctx.comove_direct_intensities:
            for o_i, opt in enumerate(new_peers):
                if opt.source_type == RECIPE_SOURCE_SPATIAL:
                    M_press_xi[:, o_i] += opt.pressure_intensities - model.pressure_intensities[:, opt.col_j]
    else:
        M_press_xi = np.zeros((n_pr, 0), dtype=np.float64)

    M_press_p = np.asarray(model.W_pressures.T @ D_p, dtype=np.float64)
    M_press_s = np.asarray(model.W_pressures.T @ D_s, dtype=np.float64)
    if fd_coeffs is not None:
        M_press_p = M_press_p + fd_coeffs[:, p_idx]
        M_press_s = M_press_s + fd_coeffs[:, s_idx]

    return replace(
        ctx,
        flat_peers=new_peers,
        M_press_xi=M_press_xi,
        M_press_p=M_press_p,
        M_press_s=M_press_s,
        pressure_fd_coeffs_digest=_pressure_fd_coeffs_digest(fd_coeffs),
        _D_p=D_p,
        _D_s=D_s,
    )


def _get_or_build_A_xi_sparse(ctx: RcotActiveContext) -> csc_matrix:
    """Build and cache sparse ``A_xi`` (N x m_peer) once per context (avoids dense 690 MB stacks)."""
    if ctx._A_xi_sparse is not None:
        return ctx._A_xi_sparse
    with ctx._cache_lock:
        if ctx._A_xi_sparse is not None:
            return ctx._A_xi_sparse
        if ctx._A_xi_cache is None:
            ctx._A_xi_cache = [
                np.asarray(ctx.U_lift_mats[opt.act_pos].dot(opt.db_col), dtype=np.float64).reshape(-1)
                for opt in ctx.flat_peers
            ]
        n_rows = int(ctx.W_act.shape[0])
        m_cols = len(ctx._A_xi_cache)
        if m_cols == 0:
            ctx._A_xi_sparse = csc_matrix((n_rows, 0), dtype=np.float64)
            return ctx._A_xi_sparse
        indptr = np.zeros(m_cols + 1, dtype=np.int64)
        idx_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []
        nnz_acc = 0
        for j, col in enumerate(ctx._A_xi_cache):
            nz = np.flatnonzero(np.abs(col) > 1.0e-15)
            idx_chunks.append(nz.astype(np.int32, copy=False))
            val_chunks.append(col[nz].astype(np.float64, copy=False))
            nnz_acc += int(nz.size)
            indptr[j + 1] = nnz_acc
        indices = np.concatenate(idx_chunks) if idx_chunks else np.zeros(0, dtype=np.int32)
        data = np.concatenate(val_chunks) if val_chunks else np.zeros(0, dtype=np.float64)
        ctx._A_xi_sparse = csc_matrix((data, indices, indptr), shape=(n_rows, m_cols), dtype=np.float64)
        return ctx._A_xi_sparse


def _project_matrix_on_context(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    W_mat: np.ndarray,
    *,
    use_rec: bool,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Project an adjoint matrix ``W_mat in R^{N x R}`` onto ``(xi, dF_p, dF_s)`` with immutable caching."""
    W_arr = np.ascontiguousarray(W_mat, dtype=np.float64)
    cache_key = (bool(use_rec), W_arr.shape, hashlib.blake2b(W_arr.view(np.uint8), digest_size=12).digest())
    with ctx._cache_lock:
        hit = ctx._proj_cache.get(cache_key)
        if hit is not None:
            return hit
        if ctx._D_p is None or ctx._D_s is None:
            p_idx = np.flatnonzero(ctx.primary_product_mask)
            s_idx = np.flatnonzero(~ctx.primary_product_mask)
            D_csc = model.D_fin.tocsc()
            ctx._D_p = D_csc[:, p_idx].tocsr()
            ctx._D_s = D_csc[:, s_idx].tocsr()
        D_p, D_s = ctx._D_p, ctx._D_s

    M_p = np.asarray(W_arr.T @ D_p, dtype=np.float64)
    M_s = np.asarray(W_arr.T @ D_s, dtype=np.float64)
    if not use_rec or not ctx.flat_peers:
        res = (None, M_p, M_s)
    else:
        A_xi_sp = _get_or_build_A_xi_sparse(ctx)
        M_xi = np.asarray(A_xi_sp.T.dot(W_arr).T, dtype=np.float64)
        res = (M_xi, M_p, M_s)

    with ctx._cache_lock:
        if len(ctx._proj_cache) < 64:
            ctx._proj_cache[cache_key] = res
    return res


# ============================================================================
# Independent Full-Economy Reconstruction and Fail-Closed Validation
# ============================================================================


def reconstruct_rcot_state(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    *,
    xi_opt: np.ndarray,
    dF_primary: np.ndarray,
    dF_secondary: np.ndarray,
    target_matrix: csr_matrix,
    target_rhs: np.ndarray,
    A0_csc: csc_matrix | None = None,
    tau_opt: float | None = None,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
) -> RcotReconstructedState:
    """Reconstruct exact full-economy ``(A_1, B_1, x_1, y_1)`` and certify productivity."""
    n = model.x0.size
    p = cast(tuple[int, int], model.R.shape)[0]
    p_idx = np.flatnonzero(ctx.primary_product_mask)
    s_idx = np.flatnonzero(~ctx.primary_product_mask)

    dF_all = np.zeros(p, dtype=np.float64)
    dF_all[p_idx] = dF_primary
    dF_all[s_idx] = dF_secondary
    dy_fin = np.asarray(model.D_fin.dot(dF_all), dtype=np.float64).reshape(-1)
    y1 = model.y0_bal + dy_fin

    delta_Ax_from_xi = np.zeros(n, dtype=np.float64)
    col_db_weighted: dict[int, np.ndarray] = {}
    if xi_opt.size > 0 and ctx.flat_peers:
        for o_i, opt in enumerate(ctx.flat_peers):
            xv = float(xi_opt[o_i])
            if xv <= 1.0e-15:
                continue
            if opt.act_pos not in col_db_weighted:
                col_db_weighted[opt.act_pos] = xv * opt.db_col
            else:
                col_db_weighted[opt.act_pos] = col_db_weighted[opt.act_pos] + xv * opt.db_col
        for a_pos, db_sum in col_db_weighted.items():
            delta_Ax_from_xi += np.asarray(ctx.U_lift_mats[a_pos].dot(db_sum), dtype=np.float64).reshape(-1)

    # Exact activity-form output response Delta x = L_0 (D^fin dF + sum U_j d_{j,o} xi_{j,o})
    dx_activity, l0_act_ok, _ = solve_leontief_sparse(model.A0, dy_fin + delta_Ax_from_xi, transpose=False, tol=1.0e-10)
    l0_act_ok = bool(l0_act_ok and np.all(np.isfinite(dx_activity)))
    x1_l0 = model.x0 + dx_activity

    max_mod_colsum = 0.0
    max_b1_clip = 0.0
    max_cs_drift = 0.0
    modified_b1: dict[int, tuple[int, np.ndarray]] = {}
    col_updates: dict[int, np.ndarray] = {}
    if col_db_weighted and l0_act_ok:
        for a_pos, db_sum in col_db_weighted.items():
            cj = int(ctx.active_cols[a_pos])
            xj = float(x1_l0[cj])
            if xj <= 1.0e-12:
                continue
            b1_raw = model.B0[:, cj] + db_sum / xj
            max_b1_clip = max(max_b1_clip, float(max(0.0, -float(np.min(b1_raw, initial=0.0)))))
            b1_j = np.maximum(0.0, b1_raw)
            if ctx.peer_mode == "cost_share_conserving":
                max_cs_drift = max(max_cs_drift, abs(float(b1_j.sum()) - float(model.B0[:, cj].sum())))
            col_vec = np.asarray(ctx.U_lift_mats[a_pos].dot(b1_j), dtype=np.float64).reshape(-1)
            col_updates[cj] = col_vec
            max_mod_colsum = max(max_mod_colsum, float(col_vec.sum()))
            modified_b1[a_pos] = (cj, b1_j)

    if col_updates:
        A0_csc_use = _cached_csc(model.A0) if A0_csc is None else A0_csc
        A1_csc_ro, A1 = replace_csc_columns_fast(A0_csc_use, col_updates)
        B1 = model.B0.copy()
        for cj, col_vec in col_updates.items():
            B1[:, cj] = np.asarray(model.R.dot(col_vec), dtype=np.float64).reshape(-1)
        z_cw_guess, _, _ = _cached_z_cw(model.A0)
        xz_mat, lin_ok, neumann_ok = solve_leontief_sparse(
            A1,
            np.column_stack([y1, np.ones(n, dtype=np.float64)]),
            transpose=False,
            tol=1.0e-10,
            x0_guess=np.column_stack([x1_l0, z_cw_guess]),
        )
        x1 = np.asarray(xz_mat[:, 0], dtype=np.float64).reshape(-1)
        z_cw = np.asarray(xz_mat[:, 1], dtype=np.float64).reshape(-1)
        prod_ok, rho_cw = certify_productivity_collatz_wielandt(A1, tol=1.0e-7, z_precomputed=z_cw)
        A1_x1 = np.asarray(A1.dot(x1), dtype=np.float64).reshape(-1)
    else:
        A1_csc_ro = None
        A1 = model.A0
        B1 = model.B0
        x1, lin_ok, neumann_ok = solve_leontief_sparse(
            model.A0, y1, transpose=False, tol=1.0e-10, x0_guess=x1_l0 if l0_act_ok else model.x0,
        )
        _, prod_ok, rho_cw = _cached_z_cw(model.A0)
        A1_x1 = np.asarray(model.A0.dot(x1), dtype=np.float64).reshape(-1)

    lin_ok = bool(lin_ok and l0_act_ok)
    act_vs_recon_diff = (
        float(np.max(np.abs(x1_l0 - x1), initial=0.0)) if (l0_act_ok and np.all(np.isfinite(x1))) else math.inf
    )
    bal_err = float(np.max(np.abs(x1 - A1_x1 - y1), initial=0.0))
    dx = dx_activity if (l0_act_ok and math.isfinite(act_vs_recon_diff)) else (x1 - model.x0)

    fd_agg_err = float(
        np.max(np.abs(np.asarray(model.R.dot(y1 - model.y0_bal), dtype=np.float64).reshape(-1) - dF_all), initial=0.0)
    )
    rec_bal_err = (
        float(np.max(np.abs(A1_x1 - (np.asarray(model.A0.dot(x1), dtype=np.float64).reshape(-1) + delta_Ax_from_xi)), initial=0.0))
        if (col_updates or col_db_weighted)
        else 0.0
    )
    sup_lift_err = 0.0
    if modified_b1 and A1_csc_ro is not None:
        for _, (cj, b1_j) in modified_b1.items():
            sup_lift_err = max(
                sup_lift_err,
                float(np.max(np.abs(A1_csc_ro[:, cj].toarray().reshape(-1) - col_updates[cj]), initial=0.0)),
                float(np.max(np.abs(B1[:, cj] - b1_j), initial=0.0)),
            )

    pr_1 = model.pressure_intensities.copy()
    if ctx.comove_direct_intensities and xi_opt.size > 0 and ctx.flat_peers:
        for o_i, opt in enumerate(ctx.flat_peers):
            if opt.source_type != RECIPE_SOURCE_SPATIAL:
                continue
            xv = float(xi_opt[o_i])
            if xv <= 1.0e-15:
                continue
            xj = float(x1[opt.col_j])
            if xj <= 1.0e-12:
                continue
            pr_1[:, opt.col_j] += (xv / xj) * (opt.pressure_intensities - model.pressure_intensities[:, opt.col_j])
        delta_pr = pr_1 @ x1 - model.pressure_intensities @ model.x0
    else:
        delta_pr = model.pressure_intensities @ dx
    fd_coeffs = _validate_pressure_fd_coeffs(model)
    if fd_coeffs is not None:
        delta_pr = delta_pr + fd_coeffs @ dF_all

    va0 = float(np.sum(model.y0_bal))
    va_frac = float(np.sum(y1 - model.y0_bal)) / va0 if abs(va0) > 1.0e-12 else 0.0
    col_sums_A1 = np.asarray(A1.sum(axis=0), dtype=np.float64).reshape(-1)
    va_col_err = abs(float(np.dot(1.0 - col_sums_A1, x1)) - float(np.sum(y1)))

    def _safe_ratio(num: float, den: float, zero_tol: float = 1.0e-12) -> float:
        if num <= zero_tol:
            return 0.0
        return (num / den) if den > 0.0 else math.inf

    rec_num = float(np.dot(ctx.rec_dists, xi_opt)) if xi_opt.size > 0 else 0.0
    lam_rec = _safe_ratio(rec_num, float(env.H_rec_all))

    all_ratios = np.zeros(p, dtype=np.float64)
    for pid in range(p):
        vp = float(dF_all[pid])
        if vp > 1.0e-12:
            all_ratios[pid] = _safe_ratio(vp, float(env.F_plus[pid]))
        elif vp < -1.0e-12:
            all_ratios[pid] = _safe_ratio(-vp, float(env.F_minus[pid]))
    common_cell_max = float(np.max(all_ratios, initial=0.0))
    bind_all_pid = int(np.argmax(np.where(np.isfinite(all_ratios), all_ratios, 1.0e30))) if (p > 0 and common_cell_max > 0.0) else -1
    strict_agg = _safe_ratio(float(np.sum(np.abs(dF_primary))), float(env.H_F_primary))
    nonstrict_agg = _safe_ratio(float(np.sum(np.abs(dF_secondary))), float(env.H_F_secondary))
    all_agg = _safe_ratio(float(np.sum(np.abs(dF_all))), float(env.H_F_all)) if env.H_F_all is not None else math.nan
    comp_candidates: list[tuple[str, float]] = [
        ("product_directional", common_cell_max),
        ("strict_aggregate", strict_agg),
        ("nonstrict_aggregate", nonstrict_agg),
    ]
    if env.H_F_all is not None:
        comp_candidates.append(("all_aggregate", all_agg))
    common_stretch = max(val for _, val in comp_candidates)
    binding_comp = (
        max(comp_candidates, key=lambda item: (item[1] if math.isfinite(item[1]) else 1.0e300))[0]
        if common_stretch > 0.0
        else "zero"
    )

    if model.y0_adj_pos is not None:
        y0_ap = np.asarray(model.y0_adj_pos, dtype=np.float64).reshape(-1)
        y1_ap = y0_ap + dy_fin
        min_y1_adj_pos = float(np.min(y1_ap, initial=0.0))
        max_fixed_y_drift = float(np.max(np.abs((y1 - y1_ap) - (model.y0_bal - y0_ap)), initial=0.0))
    else:
        y0_nn = model.y0_bal >= -1.0e-9
        min_y1_adj_pos = float(np.min(y1[y0_nn])) if y0_nn.any() else 0.0
        y0_neg = ~y0_nn
        max_fixed_y_drift = float(np.max(np.maximum(0.0, model.y0_bal[y0_neg] - y1[y0_neg]))) if y0_neg.any() else 0.0

    min_A1 = float(A1.data.min()) if A1.nnz else 0.0
    eff_target_rhs = (float(tau_opt) * target_rhs) if tau_opt is not None else target_rhs
    err_t = float(np.max(np.abs(np.asarray(target_matrix.dot(dx), dtype=np.float64).reshape(-1) - eff_target_rhs), initial=0.0))
    fr_idx = np.flatnonzero(model.frozen_zero_mask)
    err_fr = float(np.max(np.abs(x1[fr_idx]), initial=0.0)) if fr_idx.size else 0.0
    inact_idx = np.flatnonzero(model.x0 <= 1.0e-12)
    err_inact = float(np.max(np.abs(x1[inact_idx]), initial=0.0)) if inact_idx.size else 0.0

    n_pr = model.pressure_intensities.shape[0]
    frdx_pr_abs = np.zeros(n_pr, dtype=np.float64)
    frdx_pr_rel = np.zeros(n_pr, dtype=np.float64)
    frdx_pr_max_rel = 0.0
    err_frdx_abs = 0.0
    err_frdx_rel = 0.0
    if model.frozen_delta_x_mask is not None and np.any(model.frozen_delta_x_mask):
        frdx_idx = np.flatnonzero(model.frozen_delta_x_mask)
        abs_frdx = np.abs(dx[frdx_idx])
        err_frdx_abs = float(np.max(abs_frdx, initial=0.0))
        err_frdx_rel = float(np.max(abs_frdx / np.minimum(1.0, np.maximum(1.0e-15, model.x0[frdx_idx])), initial=0.0))
        frdx_pr_abs = np.asarray(np.abs(model.pressure_intensities[:, frdx_idx]) @ abs_frdx, dtype=np.float64).reshape(-1)
        frdx_pr_rel = frdx_pr_abs / np.maximum(1.0, np.abs(np.asarray(model.baseline_pressure_totals, dtype=np.float64).reshape(-1)))
        frdx_pr_max_rel = float(np.max(frdx_pr_rel, initial=0.0))

    # Independent verification of local recipe identities, local L1 bounds, and directional bounds
    max_dir_viol = 0.0
    max_dir_local_ratio = 0.0
    max_dir_coeff_viol = 0.0
    max_local_l1_viol = 0.0
    max_local_rec_err = 0.0
    if col_db_weighted:
        for a_pos, db_sum in col_db_weighted.items():
            cj = int(ctx.active_cols[a_pos])
            xj = max(0.0, float(x1[cj]))
            dB1_j = B1[:, cj] - model.B0[:, cj]
            max_local_rec_err = max(max_local_rec_err, float(np.max(np.abs(xj * dB1_j - db_sum), initial=0.0)))
            dh_j = float(env.delta_hist[cj])
            max_local_l1_viol = max(
                max_local_l1_viol,
                float(np.sum(np.abs(db_sum))) - dh_j * xj,
                float(np.sum(np.abs(dB1_j)) * xj) - dh_j * xj,
            )
            if env.recipe_dir_plus is not None and env.recipe_dir_minus is not None:
                hp_raw = env.recipe_dir_plus[:, cj]
                hm_raw = env.recipe_dir_minus[:, cj]
                v_eff = max(
                    0.0,
                    float(np.max(db_sum - hp_raw * xj, initial=0.0)),
                    float(np.max(-db_sum - hm_raw * xj, initial=0.0)),
                    float(np.max(xj * dB1_j - hp_raw * xj, initial=0.0)),
                    float(np.max(-xj * dB1_j - hm_raw * xj, initial=0.0)),
                )
                max_dir_viol = max(max_dir_viol, v_eff)
                local_tol_j = tols.dir_recipe_abs + tols.dir_recipe_rel * xj
                max_dir_local_ratio = max(max_dir_local_ratio, v_eff / max(1.0e-15, local_tol_j))
                if xj > 1.0e-3:
                    max_dir_coeff_viol = max(
                        max_dir_coeff_viol,
                        float(np.max(dB1_j - hp_raw, initial=0.0)),
                        float(np.max(-dB1_j - hm_raw, initial=0.0)),
                    )

    return RcotReconstructedState(
        A1=A1,
        B1=B1,
        x1=x1,
        y1=y1,
        dx=dx,
        dF_all=dF_all,
        pressure_intensities_1=pr_1,
        delta_pressures=np.asarray(delta_pr, dtype=np.float64),
        va_change_frac=va_frac,
        lambda_rec_realized=lam_rec,
        common_stretch_realized=common_stretch,
        strict_agg_ratio=strict_agg,
        nonstrict_agg_ratio=nonstrict_agg,
        all_agg_ratio=all_agg,
        common_cell_max_ratio=common_cell_max,
        binding_common_product_idx=bind_all_pid,
        binding_common_component=binding_comp,
        max_balance_error=bal_err,
        min_x1_all=float(np.min(x1)),
        min_y1_adj_pos=min_y1_adj_pos,
        max_fixed_y_drift=max_fixed_y_drift,
        min_A1_entry=min_A1,
        max_A1_modified_colsum=max_mod_colsum,
        max_cost_share_drift=max_cs_drift,
        linear_solve_converged=lin_ok,
        neumann_series_converged=neumann_ok,
        productivity_certified=prod_ok,
        collatz_wielandt_bound=rho_cw,
        max_target_error=err_t,
        max_abs_frozen_x1=err_fr,
        max_abs_inactive_x0_x1=err_inact,
        max_fd_agg_error=fd_agg_err,
        max_recipe_balance_error=rec_bal_err,
        max_supplier_lift_error=sup_lift_err,
        va_col_residual_error=va_col_err,
        max_abs_frozen_dx=err_frdx_abs,
        max_rel_frozen_dx=err_frdx_rel,
        frozen_dx_pressure_abs_err=frdx_pr_abs,
        frozen_dx_pressure_rel_err=frdx_pr_rel,
        frozen_dx_max_pressure_rel_err=frdx_pr_max_rel,
        max_dir_recipe_violation=max_dir_viol,
        max_dir_recipe_local_ratio=max_dir_local_ratio,
        max_dir_coeff_violation=max_dir_coeff_viol,
        max_local_l1_violation=max(0.0, max_local_l1_viol),
        max_local_recipe_id_err=max_local_rec_err,
        max_b1_clip_amount=max_b1_clip,
        l0_activity_solve_ok=l0_act_ok,
        max_activity_vs_reconstructed_x1_diff=act_vs_recon_diff,
        tau_realized=float(tau_opt) if tau_opt is not None else math.nan,
    )


def validate_rcot_solution(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    recon: RcotReconstructedState,
    spec: RcotLPProblemSpec,
    *,
    xi_opt: np.ndarray,
    dF_primary: np.ndarray,
    dF_secondary: np.ndarray,
    lp_obj_reconstructed_units: float,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
    tau_opt: float | None = None,
    raw_lp_bound_viol: float = 0.0,
) -> RcotValidationReport:
    """Central fail-closed validator checking EVERY accounting and empirical invariant on ``recon``."""
    checks: dict[str, bool] = {}

    finite_ok = bool(
        np.all(np.isfinite(recon.x1))
        and np.all(np.isfinite(recon.y1))
        and np.all(np.isfinite(recon.dx))
        and np.all(np.isfinite(recon.dF_all))
        and np.all(np.isfinite(recon.delta_pressures))
        and (recon.A1 is None or recon.A1.nnz == 0 or np.all(np.isfinite(recon.A1.data)))
        and np.all(np.isfinite(xi_opt))
        and np.all(np.isfinite(dF_primary))
        and np.all(np.isfinite(dF_secondary))
        and math.isfinite(recon.va_change_frac)
        and math.isfinite(recon.lambda_rec_realized)
        and math.isfinite(recon.common_stretch_realized)
        and math.isfinite(recon.max_balance_error)
        and math.isfinite(lp_obj_reconstructed_units)
        and math.isfinite(float(raw_lp_bound_viol))
        and (True if tau_opt is None else math.isfinite(float(tau_opt)))
    )
    checks["finite_ok"] = finite_ok
    checks["raw_lp_bounds_ok"] = bool(finite_ok and float(raw_lp_bound_viol) <= 1.0e-3)

    x1_inf = max(1.0, float(np.max(np.abs(recon.x1), initial=1.0))) if np.all(np.isfinite(recon.x1)) else math.inf
    bal_tol = tols.balance_abs + tols.balance_rel * x1_inf
    checks["balance_ok"] = bool(
        finite_ok
        and recon.linear_solve_converged
        and recon.l0_activity_solve_ok
        and recon.max_balance_error <= bal_tol
        and recon.max_activity_vs_reconstructed_x1_diff <= max(bal_tol * 10.0, 1.0e-3 + 1.0e-7 * x1_inf)
    )
    checks["x1_nonneg_ok"] = bool(finite_ok and recon.min_x1_all >= -tols.x1_min)

    inact_ok = bool(finite_ok and recon.max_abs_frozen_x1 <= tols.inactive_x0_zero)
    if not spec.allow_inactive_activation:
        inact_ok = inact_ok and bool(recon.max_abs_inactive_x0_x1 <= tols.inactive_x0_zero)
    checks["inactive_x0_ok"] = inact_ok
    if model.frozen_delta_x_mask is not None and np.any(model.frozen_delta_x_mask):
        checks["frozen_dx_ok"] = bool(
            finite_ok
            and recon.max_rel_frozen_dx <= tols.frozen_dx_abs_frac
            and recon.max_abs_frozen_dx <= max(1.0e-3, tols.frozen_dx_abs_frac)
            and recon.frozen_dx_max_pressure_rel_err <= tols.frozen_dx_pressure_rel_tol
        )

    checks["y1_admissible_ok"] = bool(
        finite_ok
        and math.isfinite(recon.min_y1_adj_pos)
        and recon.min_y1_adj_pos >= -tols.y1_min
        and recon.max_fixed_y_drift <= tols.y1_min
    )
    dF_inf = max(1.0, float(np.max(np.abs(recon.dF_all), initial=1.0))) if np.all(np.isfinite(recon.dF_all)) else math.inf
    fd_agg_tol = tols.envelope_abs + tols.envelope_rel * dF_inf
    unsup_mask = np.asarray(model.D_fin.sum(axis=0), dtype=np.float64).reshape(-1) <= 1.0e-12
    unsup_ok = (not np.any(unsup_mask)) or bool(float(np.max(np.abs(recon.dF_all[unsup_mask]), initial=0.0)) <= tols.envelope_abs)
    checks["fd_agg_ok"] = bool(finite_ok and recon.max_fd_agg_error <= fd_agg_tol and unsup_ok)

    checks["A1_nonneg_ok"] = bool(finite_ok and recon.min_A1_entry >= -tols.A1_min_entry)
    checks["cost_share_ok"] = bool(finite_ok and recon.max_cost_share_drift <= tols.cost_share_tol)
    checks["productivity_ok"] = bool(
        finite_ok and recon.productivity_certified and math.isfinite(recon.collatz_wielandt_bound) and recon.collatz_wielandt_bound < 1.0
    )
    checks["recipe_identity_ok"] = bool(finite_ok and recon.max_recipe_balance_error <= bal_tol)
    checks["supplier_lift_ok"] = bool(finite_ok and recon.max_supplier_lift_error <= 1.0e-7)

    eff_target_rhs = (float(tau_opt) * spec.target_rhs) if tau_opt is not None else spec.target_rhs
    t_eval = np.asarray(spec.target_matrix.dot(recon.dx), dtype=np.float64).reshape(-1)
    t_err = np.abs(t_eval - eff_target_rhs)
    t_tol = tols.target_abs + tols.target_rel * np.maximum(1.0, np.abs(eff_target_rhs))
    tgt_ok = bool(finite_ok and np.all(np.isfinite(t_err)) and np.all(t_err <= t_tol))
    if tau_opt is not None:
        tgt_ok = tgt_ok and bool(-1.0e-6 <= float(tau_opt) <= 1.0 + 1.0e-6)
    if spec.sign_guard_matrix is not None:
        g_eval = np.asarray(spec.sign_guard_matrix.dot(recon.dx), dtype=np.float64).reshape(-1)
        tgt_ok = tgt_ok and bool(np.all(np.isfinite(g_eval)) and float(np.min(g_eval, initial=0.0)) >= -tols.sign_guard_tol)
    if spec.primary_fd_sign_mask is not None:
        tgt_ok = tgt_ok and bool(float(np.min(spec.primary_fd_sign_mask * dF_primary, initial=0.0)) >= -tols.sign_guard_tol)
    checks["target_ok"] = tgt_ok

    # Common historical demand stretch envelope
    if not finite_ok:
        checks["demand_envelope_ok"] = False
    else:
        d_lim = recon.common_stretch_realized if spec.objective == "min_common_stretch" else spec.common_stretch_cap
        c_ok = True
        if spec.fixed_fd_all is not None:
            fixed_all = np.asarray(spec.fixed_fd_all, dtype=np.float64).reshape(-1)
            if fixed_all.size != recon.dF_all.size:
                c_ok = False
            elif bool(np.all(fixed_all == 0.0)):
                c_ok = bool(float(np.max(np.abs(recon.dF_all), initial=0.0)) <= 1.0e-9)
            else:
                a_tol = tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, np.abs(fixed_all))
                c_ok = bool(np.all(np.abs(recon.dF_all - fixed_all) <= a_tol))
        elif spec.fixed_secondary_fd is not None:
            fixed_s = np.asarray(spec.fixed_secondary_fd, dtype=np.float64).reshape(-1)
            s_tol = tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, np.abs(fixed_s))
            c_ok = bool(fixed_s.size == dF_secondary.size and np.all(np.abs(dF_secondary - fixed_s) <= s_tol))
        elif not spec.allow_secondary_fd:
            c_ok = bool(float(np.max(np.abs(dF_secondary), initial=0.0)) <= tols.envelope_abs)
        if spec.fixed_fd_all is None:
            zero_p = env.F_plus <= 0.0
            zero_m = env.F_minus <= 0.0
            if np.any(zero_p):
                c_ok = c_ok and bool(float(np.max(recon.dF_all[zero_p], initial=0.0)) <= tols.envelope_abs)
            if np.any(zero_m):
                c_ok = c_ok and bool(float(np.max(-recon.dF_all[zero_m], initial=0.0)) <= tols.envelope_abs)
            c_ok = c_ok and bool(np.all(-recon.dF_all <= model.F0_pos + tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, model.F0_pos)))
            if d_lim is not None:
                up_all = d_lim * env.F_plus
                lo_all = np.minimum(model.F0_pos, d_lim * env.F_minus)
                c_ok = c_ok and bool(
                    np.all(recon.dF_all <= up_all + tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, up_all))
                    and np.all(-recon.dF_all <= lo_all + tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, lo_all))
                    and float(np.sum(np.abs(dF_primary))) <= d_lim * env.H_F_primary + tols.envelope_abs + tols.envelope_rel * max(1.0, d_lim * env.H_F_primary)
                    and (
                        spec.fixed_secondary_fd is not None
                        or float(np.sum(np.abs(dF_secondary))) <= d_lim * env.H_F_secondary + tols.envelope_abs + tols.envelope_rel * max(1.0, d_lim * env.H_F_secondary)
                    )
                )
                if env.H_F_all is not None:
                    c_ok = c_ok and bool(
                        float(np.sum(np.abs(recon.dF_all))) <= d_lim * env.H_F_all + tols.envelope_abs + tols.envelope_rel * max(1.0, d_lim * env.H_F_all)
                    )
        checks["demand_envelope_ok"] = c_ok

    fl_ok = finite_ok
    if fl_ok and spec.protected_floor_mask is not None:
        pm = np.asarray(spec.protected_floor_mask, dtype=bool)
        if pm.any():
            fl_ok = fl_ok and bool(float(np.min(recon.dF_all[pm], initial=0.0)) >= -tols.envelope_abs)
    if fl_ok and spec.expansion_cap_mask is not None:
        em = np.asarray(spec.expansion_cap_mask, dtype=bool)
        if em.any():
            fl_ok = fl_ok and bool(float(np.max(recon.dF_all[em], initial=0.0)) <= tols.envelope_abs)
    checks["floors_and_caps_ok"] = fl_ok

    if spec.fd_ineq_matrix is not None:
        if not finite_ok:
            checks["fd_ineq_ok"] = False
        else:
            fd_rep = verify_linear_fd_inequalities(
                spec.fd_ineq_matrix,
                spec.fd_ineq_rhs,
                recon.dF_all,
                abs_tol=tols.envelope_abs,
                rel_tol=tols.envelope_rel,
            )
            checks["fd_ineq_ok"] = bool(fd_rep["passed"])

    # Recipe mixture, local L1, global H_rec, and (when enabled) convex-mixture directional check
    if not finite_ok:
        rec_ok = False
    elif not spec.allow_recipes or spec.recipe_lambda <= 0.0:
        rec_ok = bool(float(np.max(np.abs(xi_opt), initial=0.0)) <= tols.recipe_abs)
    else:
        rec_ok = bool(float(np.min(xi_opt, initial=0.0)) >= -tols.recipe_abs)
        if xi_opt.size > 0 and ctx.flat_peers:
            k_act = ctx.active_cols.size
            xi_sum = np.zeros(k_act, dtype=np.float64)
            xi_dist = np.zeros(k_act, dtype=np.float64)
            np.add.at(xi_sum, ctx.peer_act_idx, xi_opt)
            np.add.at(xi_dist, ctx.peer_act_idx, xi_opt * ctx.rec_dists)
            x_act = recon.x1[ctx.active_cols]
            nu_lim = spec.nu * x_act
            dh_lim = env.delta_hist[ctx.active_cols] * x_act
            hrec_lim = spec.recipe_lambda * env.H_rec_all
            rec_ok = rec_ok and bool(
                np.all(xi_sum <= nu_lim + tols.recipe_abs + tols.recipe_rel * np.maximum(1.0, nu_lim))
                and np.all(xi_dist <= dh_lim + tols.recipe_abs + tols.recipe_rel * np.maximum(1.0, dh_lim))
                and float(xi_dist.sum()) <= hrec_lim + tols.recipe_abs + tols.recipe_rel * max(1.0, hrec_lim)
            )
            if spec.verify_directional_recipe_bounds and ctx.enforce_directional_bounds:
                dir_ok = bool(
                    recon.max_dir_recipe_local_ratio <= 1.0 + 1.0e-6
                    and recon.max_dir_coeff_violation <= tols.dir_recipe_coeff_tol
                )
                checks["dir_recipe_bounds_ok"] = dir_ok
                rec_ok = rec_ok and dir_ok
            else:
                # Under L1-only Option A, still verify source-specific construction bounds
                # (signed historical bounds on active continuation recipes + L1/nonneg/cost-share on all active options).
                active_oi = np.flatnonzero(xi_opt > 1.0e-12).tolist()
                if active_oi:
                    src_rep = verify_source_specific_recipe_options(model, ctx, env, option_indices=active_oi, tols=tols)
                    checks["source_specific_recipe_bounds_ok"] = bool(src_rep["passed"])
                    rec_ok = rec_ok and bool(src_rep["passed"])
            local_rec_tol = tols.balance_abs + tols.balance_rel * max(1.0, float(np.max(np.abs(x_act), initial=1.0)))
            local_id_ok = bool(recon.max_local_recipe_id_err <= max(local_rec_tol, 1.0e-3) and recon.max_b1_clip_amount <= 1.0e-6)
            checks["local_recipe_identity_ok"] = local_id_ok
            rec_ok = rec_ok and local_id_ok
    checks["recipe_bounds_ok"] = rec_ok

    pr_ok = finite_ok
    if pr_ok and spec.pressure_upper_bounds:
        for p_i, ub_val in spec.pressure_upper_bounds.items():
            dp_v = float(recon.delta_pressures[p_i])
            p_base = abs(float(model.baseline_pressure_totals[p_i]))
            ptol = tols.pressure_abs + tols.pressure_rel * max(1.0, p_base, abs(float(ub_val)))
            if not (math.isfinite(dp_v) and math.isfinite(float(ub_val)) and dp_v <= float(ub_val) + ptol):
                pr_ok = False
                break
    if pr_ok and spec.pressure_equalities:
        for p_i, eq_val in spec.pressure_equalities.items():
            dp_v = float(recon.delta_pressures[p_i])
            p_base = abs(float(model.baseline_pressure_totals[p_i]))
            ptol = tols.pressure_abs + tols.pressure_rel * max(1.0, p_base, abs(float(eq_val)))
            if not (math.isfinite(dp_v) and math.isfinite(float(eq_val)) and abs(dp_v - float(eq_val)) <= ptol):
                pr_ok = False
                break
    checks["pressure_bounds_ok"] = pr_ok

    eff_va_floor = spec.va_floor_frac if spec.va_floor_frac is not None else (0.0 if spec.va_noncontracting else None)
    va_id_tol = tols.balance_abs + tols.balance_rel * max(1.0, float(np.sum(np.abs(recon.x1))))
    va_ok = bool(finite_ok and recon.va_col_residual_error <= va_id_tol)
    if eff_va_floor is not None:
        va_ok = va_ok and bool(recon.va_change_frac >= float(eff_va_floor) - tols.va_abs_frac)
    checks["va_bound_ok"] = va_ok

    if spec.objective == "min_common_stretch":
        obj_rec = float(recon.common_stretch_realized)
    elif spec.objective == "min_recipe_turnover":
        obj_rec = float(recon.lambda_rec_realized)
    elif spec.objective == "min_pressure":
        obj_rec = float(recon.delta_pressures[spec.objective_pressure_idx])
    elif spec.objective == "max_va":
        obj_rec = float(recon.va_change_frac)
    elif spec.objective == "max_tau":
        obj_rec = float(recon.tau_realized)
    elif spec.objective in ("min_product_fd", "max_product_fd"):
        obj_rec = float(recon.dF_all[spec.objective_product_idx])
    else:
        obj_rec = math.nan
    obj_gap = abs(obj_rec - lp_obj_reconstructed_units)
    obj_tol = tols.obj_abs + tols.obj_rel * max(1.0, abs(lp_obj_reconstructed_units), abs(obj_rec))
    checks["objective_agreement_ok"] = bool(finite_ok and math.isfinite(obj_rec) and math.isfinite(obj_gap) and obj_gap <= obj_tol)

    failed = tuple(k for k, v in checks.items() if not v)
    return RcotValidationReport(
        passed=len(failed) == 0,
        checks=checks,
        failed_checks=failed,
        target_error_max=float(np.max(t_err, initial=0.0)) if np.all(np.isfinite(t_err)) else math.inf,
        objective_lp=float(lp_obj_reconstructed_units),
        objective_reconstructed=float(obj_rec),
        objective_gap=float(obj_gap),
    )


# ============================================================================
# Clean Bounded HiGHS Wrapper and Finite-Library LP Solver
# ============================================================================


def flow_unit_scale(x0: np.ndarray) -> float:
    """Characteristic monetary flow unit ``S`` so LP variables stay O(1)."""
    return max(1.0, float(np.max(np.abs(x0), initial=1.0)) * 1.0e-2)


def run_linprog_highs(
    c: np.ndarray,
    A_ub: csr_matrix | csc_matrix | None,
    b_ub: np.ndarray | None,
    A_eq: csr_matrix | csc_matrix | None,
    b_eq: np.ndarray | None,
    bounds: Sequence[tuple[float | None, float | None]],
    *,
    time_limit: float = 60.0,
    prefer_simplex: bool = False,
    prefer_ipm: bool = False,
    tight_polish: bool = False,
    deadline: float | None = None,
) -> Any:
    """Solve LP with HiGHS under a strict cumulative time budget."""
    c_arr = np.asarray(c, dtype=np.float64).reshape(-1)
    n_full = c_arr.size

    for lo, hi in bounds:
        if lo is not None and hi is not None and float(lo) > float(hi) + 1.0e-12:
            return OptimizeResult(success=False, status=2, message="Inconsistent variable bounds (lo > hi).", x=None, fun=None)

    all_fixed = n_full == 0 or all(
        lo is not None and hi is not None and abs(float(hi) - float(lo)) == 0.0
        for lo, hi in bounds
    )
    if all_fixed:
        x_fixed = np.array([float(lo) for lo, _ in bounds], dtype=np.float64) if n_full else np.zeros(0, dtype=np.float64)
        feas = bool(np.all(np.isfinite(x_fixed)) and np.all(np.isfinite(c_arr)))
        if feas and A_eq is not None and b_eq is not None and b_eq.size > 0:
            b_eq_a = np.asarray(b_eq, dtype=np.float64).reshape(-1)
            eq_res = np.abs(np.asarray(A_eq.dot(x_fixed), dtype=np.float64).reshape(-1) - b_eq_a)
            if not bool(np.all(eq_res <= 1.0e-5 + 1.0e-6 * np.maximum(1.0, np.abs(b_eq_a)))):
                feas = False
        if feas and A_ub is not None and b_ub is not None and b_ub.size > 0:
            b_ub_a = np.asarray(b_ub, dtype=np.float64).reshape(-1)
            ub_res = np.asarray(A_ub.dot(x_fixed), dtype=np.float64).reshape(-1) - b_ub_a
            if not bool(np.all(ub_res <= 1.0e-5 + 1.0e-6 * np.maximum(1.0, np.abs(b_ub_a)))):
                feas = False
        if not feas:
            return OptimizeResult(success=False, status=2, message="All variables fixed; constraints infeasible.", x=None, fun=None)
        return OptimizeResult(success=True, status=0, message="All variables fixed and feasible.", x=x_fixed, fun=float(np.dot(c_arr, x_fixed)))

    keep_idx = np.fromiter((i for i, (lo, hi) in enumerate(bounds) if not (lo == 0.0 and hi == 0.0)), dtype=np.int64)
    c_r = c_arr[keep_idx]
    bnds_r = [bounds[int(i)] for i in keep_idx.tolist()]
    A_ub_r = A_ub.tocsc()[:, keep_idx].tocsr() if A_ub is not None else None
    A_eq_r = A_eq.tocsc()[:, keep_idx].tocsr() if A_eq is not None else None
    total_nnz = (A_ub_r.nnz if A_ub_r is not None else 0) + (A_eq_r.nnz if A_eq_r is not None else 0)

    eff_deadline = (perf_counter() + float(time_limit)) if deadline is None else min(float(deadline), perf_counter() + float(time_limit))
    base_opts_ds_nopre = {
        "presolve": False,
        "primal_feasibility_tolerance": 1.0e-6,
        "dual_feasibility_tolerance": 1.0e-7,
        "small_matrix_value": HIGHS_SMALL_MATRIX_VALUE,
    }
    base_opts_ds_pre = {
        "presolve": True,
        "primal_feasibility_tolerance": 1.0e-6,
        "dual_feasibility_tolerance": 1.0e-7,
        "small_matrix_value": HIGHS_SMALL_MATRIX_VALUE,
    }
    base_opts_ipm = {
        "presolve": True,
        "ipm_optimality_tolerance": 1.0e-8,
        "primal_feasibility_tolerance": 1.0e-6,
        "dual_feasibility_tolerance": 1.0e-7,
        "small_matrix_value": HIGHS_SMALL_MATRIX_VALUE,
    }
    base_opts_ipm_tight = {
        "presolve": True,
        "ipm_optimality_tolerance": 1.0e-8,
        "primal_feasibility_tolerance": 1.0e-7,
        "dual_feasibility_tolerance": 1.0e-7,
        "small_matrix_value": HIGHS_SMALL_MATRIX_VALUE,
    }
    base_opts_ds_pre_tight = {
        "presolve": True,
        "primal_feasibility_tolerance": 1.0e-7,
        "dual_feasibility_tolerance": 1.0e-7,
        "small_matrix_value": HIGHS_SMALL_MATRIX_VALUE,
    }
    base_opts_relaxed = {
        "presolve": False,
        "primal_feasibility_tolerance": 1.0e-5,
        "dual_feasibility_tolerance": 1.0e-5,
        "small_matrix_value": HIGHS_SMALL_MATRIX_VALUE,
    }

    if tight_polish:
        attempts: list[tuple[str, dict[str, Any]]] = [
            ("highs-ipm", base_opts_ipm_tight),
            ("highs-ds", base_opts_ds_pre_tight),
        ]
    elif prefer_simplex:
        attempts = (
            [("highs-ds", base_opts_ds_nopre), ("highs-ds", base_opts_ds_pre), ("highs-ds", base_opts_relaxed)]
            if total_nnz >= 500_000
            else [("highs-ds", base_opts_ds_pre), ("highs-ds", base_opts_ds_nopre), ("highs-ds", base_opts_relaxed)]
        )
    elif prefer_ipm and total_nnz >= 500_000:
        # Dense reduced-space pressure LPs under true median objective scaling solve cleanly and
        # reliably via presolved interior-point first, falling back to dual simplex if needed.
        attempts = [("highs-ipm", base_opts_ipm), ("highs-ds", base_opts_ds_nopre), ("highs-ds", base_opts_ds_pre)]
    elif total_nnz >= 500_000:
        # Dense reduced-space MRIO LPs solve fastest via dual simplex without presolve; if simplex stalls,
        # hand the remaining budget directly to highs-ipm which avoids degenerate simplex cycling.
        attempts = [("highs-ds", base_opts_ds_nopre), ("highs-ipm", base_opts_ipm), ("highs-ds", base_opts_ds_pre)]
    else:
        attempts = [("highs-ds", base_opts_ds_pre), ("highs-ipm", base_opts_ipm), ("highs-ds", base_opts_ds_nopre)]

    # Scale objective vector by the median nonzero magnitude (not max) so typical columns remain O(1)
    # and outlier intensities do not crush normal reduced costs below dual_feasibility_tolerance.
    c_abs = np.abs(c_r)
    c_nz = c_abs[c_abs > 0.0]
    c_scale = float(np.median(c_nz)) if c_nz.size > 0 else 1.0
    if not math.isfinite(c_scale) or c_scale <= 1.0e-30:
        c_scale = 1.0
    c_solve = c_r / c_scale

    res: Any = None
    used_method = ""
    for idx_a, (method_name, opts_base) in enumerate(attempts):
        rem = eff_deadline - perf_counter()
        if rem < 2.0:
            if res is None:
                res = OptimizeResult(success=False, status=1, message="Cumulative optimization time limit reached.", x=None, fun=None)
            break
        attempt_cap = min(rem, max(95.0, 0.50 * rem)) if (idx_a == 0 and len(attempts) > 1 and rem > 120.0) else rem
        opts = dict(opts_base)
        opts["time_limit"] = float(attempt_cap)
        used_method = f"{method_name}(pre={opts['presolve']},tol={opts['primal_feasibility_tolerance']:.0e})"
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=r"Unrecognized options detected:.*small_matrix_value.*")
            res = linprog(
                c=c_solve, A_ub=A_ub_r, b_ub=b_ub, A_eq=A_eq_r, b_eq=b_eq, bounds=bnds_r,
                method=method_name, options=opts,
            )
        if res.success and res.fun is not None and c_scale != 1.0:
            res.fun = float(res.fun) * c_scale
        if res.success or int(res.status) in (2, 3):
            break

    if res is not None:
        res.solver_method_used = used_method
    if res is not None and res.success and res.x is not None:
        full_x = np.zeros(n_full, dtype=np.float64)
        full_x[keep_idx] = np.asarray(res.x, dtype=np.float64)
        res.x = full_x
    return res


def _classify_highs_failure(res: Any) -> str:
    """Distinguish economic infeasibility from solver timeout and numerical failure."""
    st = int(getattr(res, "status", 4))
    msg = str(getattr(res, "message", "")).lower()
    if st == 2:
        return "infeasible"
    if st == 1 or "time limit" in msg or "status 13" in msg:
        return "time_limit"
    return "solver_failed"


def solve_rcot_lp(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    spec: RcotLPProblemSpec,
    *,
    max_lazy_rounds: int = 6,
    time_limit: float = 60.0,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
    workers: int = 8,
) -> RcotSolveResult:
    """Solve one finite-library RCOT + final-demand LP with bounded recipes by construction.

    Because every recipe option in ``ctx`` is individually historically admissible, the LP
    needs ONLY ``sum_o xi_{j,o} <= nu * x_{1,j}`` (no coefficient-level directional rows and
    no separate local L1 rows) plus the single economy-wide recipe budget ``<= beta * H_rec``.
    Regional output nonnegativity ``x_1 >= 0`` (and optional baseline-inactive ``x_1 == 0``)
    is verified on all ``N`` cells and enforced via fast inner lazy cuts if violated.
    A single cumulative wall-time budget ``time_limit`` bounds all attempts and lazy rounds.
    """
    t0 = perf_counter()
    deadline = t0 + float(time_limit)
    valid_objs = {
        "min_common_stretch", "min_recipe_turnover", "min_pressure",
        "max_va", "max_tau", "min_product_fd", "max_product_fd",
    }
    if spec.objective not in valid_objs:
        raise ValueError(f"Unknown objective {spec.objective!r}; expected one of {sorted(valid_objs)}")

    n = model.x0.size
    p = cast(tuple[int, int], model.R.shape)[0]
    p_idx = np.flatnonzero(ctx.primary_product_mask)
    s_idx = np.flatnonzero(~ctx.primary_product_mask)
    n_p = int(p_idx.size)
    n_s = int(s_idx.size)
    S = flow_unit_scale(model.x0)

    k_act = int(ctx.active_cols.size)
    m_peer = len(ctx.flat_peers)
    use_rec = bool(spec.allow_recipes and spec.recipe_lambda > 0.0 and m_peer > 0 and k_act > 0)
    m_eff = m_peer if use_rec else 0

    has_lam_var = spec.objective == "min_common_stretch"
    has_tau_var = spec.objective == "max_tau"
    idx_pp = m_eff
    idx_pn = idx_pp + n_p
    idx_sp = idx_pn + n_p
    idx_sn = idx_sp + n_s
    idx_tail = idx_sn + n_s
    n_vars = idx_tail + (1 if (has_lam_var or has_tau_var) else 0)

    # Pre-project fixed operators (targets, sign guards, frozen_dx) onto the finite library
    M_tgt_xi, M_tgt_p, M_tgt_s = _project_matrix_on_context(model, ctx, spec.W_targets, use_rec=use_rec)
    M_sg_xi, M_sg_p, M_sg_s = (
        _project_matrix_on_context(model, ctx, spec.W_sign_guards, use_rec=use_rec)
        if (spec.sign_guard_matrix is not None and spec.W_sign_guards is not None)
        else (None, None, None)
    )
    frdx_idx = (
        np.flatnonzero(model.frozen_delta_x_mask)
        if (model.frozen_delta_x_mask is not None and np.any(model.frozen_delta_x_mask))
        else np.zeros(0, dtype=np.int64)
    )
    M_frdx_xi, M_frdx_p, M_frdx_s = (None, None, None)
    if frdx_idx.size > 0:
        if model.W_frozen_dx is not None and model.W_frozen_dx.shape == (n, frdx_idx.size):
            W_frdx = model.W_frozen_dx
        else:
            E_fr = np.zeros((n, frdx_idx.size), dtype=np.float64)
            E_fr[frdx_idx, np.arange(frdx_idx.size, dtype=np.int64)] = 1.0
            W_frdx = solve_adjoint_leontief_parallel(model.A0, E_fr, workers=workers, tol=1.0e-10)
        M_frdx_xi, M_frdx_p, M_frdx_s = _project_matrix_on_context(model, ctx, W_frdx, use_rec=use_rec)

    def _row_block(
        M_xi: np.ndarray | None,
        M_p: np.ndarray,
        M_s: np.ndarray,
        *,
        tail_col: np.ndarray | None = None,
    ) -> csr_matrix:
        nr = int(M_p.shape[0])
        parts: list[csr_matrix] = []
        if m_eff > 0:
            parts.append(csr_matrix(M_xi) if M_xi is not None else csr_matrix((nr, m_eff)))
        parts.extend([csr_matrix(M_p), csr_matrix(-M_p), csr_matrix(M_s), csr_matrix(-M_s)])
        if has_lam_var or has_tau_var:
            parts.append(csr_matrix(tail_col.reshape(nr, 1)) if tail_col is not None else csr_matrix((nr, 1)))
        return cast(csr_matrix, hstack(parts, format="csr"))

    def _scale_rows(blk: csr_matrix, rhs: np.ndarray) -> tuple[csr_matrix, np.ndarray]:
        if blk.shape[0] == 0:
            return blk, rhs
        r_inf = np.asarray(np.abs(blk).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
        sc = np.where(r_inf > 1.0e-12, r_inf, 1.0)
        inv = csr_matrix((1.0 / sc, (np.arange(sc.size), np.arange(sc.size))), shape=(sc.size, sc.size))
        return cast(csr_matrix, inv @ blk), rhs / sc

    # Variable bounds
    d_fin_colsum = np.asarray(model.D_fin.sum(axis=0), dtype=np.float64).reshape(-1)
    unsup_prod = d_fin_colsum <= 1.0e-12
    prot_mask = np.asarray(spec.protected_floor_mask, dtype=bool).reshape(-1) if spec.protected_floor_mask is not None else np.zeros(p, dtype=bool)
    exp_cap_mask = np.asarray(spec.expansion_cap_mask, dtype=bool).reshape(-1) if spec.expansion_cap_mask is not None else np.zeros(p, dtype=bool)
    cap_D = None if has_lam_var else spec.common_stretch_cap

    fixed_all = np.asarray(spec.fixed_fd_all, dtype=np.float64).reshape(-1) if spec.fixed_fd_all is not None else None
    fixed_s = np.asarray(spec.fixed_secondary_fd, dtype=np.float64).reshape(-1) if spec.fixed_secondary_fd is not None else None
    if fixed_all is not None and fixed_s is not None:
        raise ValueError("Cannot specify both fixed_fd_all and fixed_secondary_fd")
    if fixed_all is not None:
        if fixed_all.size != p or not bool(np.all(np.isfinite(fixed_all))):
            raise ValueError(f"fixed_fd_all must be a finite vector of length {p}")
        if has_lam_var:
            raise ValueError("Cannot use objective='min_common_stretch' when fixed_fd_all fixes the full demand vector")

    bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * m_eff
    # Primary positive & negative final-demand variables
    for k_p, pid in enumerate(p_idx.tolist()):
        if fixed_all is not None:
            v_pos = max(0.0, float(fixed_all[pid])) / S
            bounds.append((v_pos, v_pos))
        else:
            can_p = (not unsup_prod[pid]) and (not exp_cap_mask[pid]) and (float(env.F_plus[pid]) > 0.0)
            if spec.primary_fd_sign_mask is not None and float(spec.primary_fd_sign_mask[k_p]) < 0.0:
                can_p = False
            hi_p = 0.0 if not can_p else (None if cap_D is None else (float(cap_D) * float(env.F_plus[pid]) / S))
            bounds.append((0.0, hi_p))
    for k_p, pid in enumerate(p_idx.tolist()):
        if fixed_all is not None:
            v_neg = max(0.0, -float(fixed_all[pid])) / S
            bounds.append((v_neg, v_neg))
        else:
            can_n = (not unsup_prod[pid]) and (not prot_mask[pid]) and (float(env.F_minus[pid]) > 0.0) and (float(model.F0_pos[pid]) > 0.0)
            if spec.primary_fd_sign_mask is not None and float(spec.primary_fd_sign_mask[k_p]) > 0.0:
                can_n = False
            if not can_n:
                hi_n: float | None = 0.0
            else:
                f0_lim = float(model.F0_pos[pid]) / S
                hi_n = f0_lim if cap_D is None else min(f0_lim, float(cap_D) * float(env.F_minus[pid]) / S)
            bounds.append((0.0, hi_n))
    # Secondary positive & negative final-demand variables
    for k_s, pid in enumerate(s_idx.tolist()):
        if fixed_all is not None:
            v_pos = max(0.0, float(fixed_all[pid])) / S
            bounds.append((v_pos, v_pos))
        elif fixed_s is not None:
            v_pos = max(0.0, float(fixed_s[k_s])) / S
            bounds.append((v_pos, v_pos))
        else:
            can_p = spec.allow_secondary_fd and (not unsup_prod[pid]) and (not exp_cap_mask[pid]) and (float(env.F_plus[pid]) > 0.0)
            hi_p = 0.0 if not can_p else (None if cap_D is None else (float(cap_D) * float(env.F_plus[pid]) / S))
            bounds.append((0.0, hi_p))
    for k_s, pid in enumerate(s_idx.tolist()):
        if fixed_all is not None:
            v_neg = max(0.0, -float(fixed_all[pid])) / S
            bounds.append((v_neg, v_neg))
        elif fixed_s is not None:
            v_neg = max(0.0, -float(fixed_s[k_s])) / S
            bounds.append((v_neg, v_neg))
        else:
            can_n = spec.allow_secondary_fd and (not unsup_prod[pid]) and (not prot_mask[pid]) and (float(env.F_minus[pid]) > 0.0) and (float(model.F0_pos[pid]) > 0.0)
            if not can_n:
                hi_n = 0.0
            else:
                f0_lim = float(model.F0_pos[pid]) / S
                hi_n = f0_lim if cap_D is None else min(f0_lim, float(cap_D) * float(env.F_minus[pid]) / S)
            bounds.append((0.0, hi_n))
    if has_lam_var:
        bounds.append((0.0, spec.common_stretch_cap))
    elif has_tau_var:
        bounds.append((0.0, 1.0))

    # Build objective vector c (all problems solved as min c^T x)
    c_obj = np.zeros(n_vars, dtype=np.float64)
    n_pr = model.W_pressures.shape[1]
    fd_coeffs = _validate_pressure_fd_coeffs(model)
    expected_fd_digest = _pressure_fd_coeffs_digest(fd_coeffs)
    if (
        ctx.M_press_p.shape[0] != n_pr
        or ctx.M_press_s.shape[0] != n_pr
        or ctx.M_press_xi.shape[0] != n_pr
    ):
        raise ValueError(
            f"RcotActiveContext pressure rows ({ctx.M_press_p.shape[0]}, {ctx.M_press_s.shape[0]}, "
            f"{ctx.M_press_xi.shape[0]}) do not match model N_pr={n_pr}"
        )
    if ctx.pressure_fd_coeffs_digest != expected_fd_digest:
        raise ValueError(
            f"RcotActiveContext pressure_fd_coeffs_digest {ctx.pressure_fd_coeffs_digest!r} != "
            f"model digest {expected_fd_digest!r}; rebuild or refresh M_press_p/M_press_s"
        )
    pr_vecs: list[np.ndarray] = []
    pr_scales = np.ones(n_pr, dtype=np.float64)
    for pr_i in range(n_pr):
        v = np.zeros(n_vars, dtype=np.float64)
        if use_rec:
            v[:m_eff] = ctx.M_press_xi[pr_i, :]
        v[idx_pp:idx_pn] = ctx.M_press_p[pr_i, :]
        v[idx_pn:idx_sp] = -ctx.M_press_p[pr_i, :]
        v[idx_sp:idx_sn] = ctx.M_press_s[pr_i, :]
        v[idx_sn:idx_tail] = -ctx.M_press_s[pr_i, :]
        pr_vecs.append(v)
        pr_scales[pr_i] = max(1.0, float(np.max(np.abs(v), initial=1.0)))

    obj_scale = 1.0
    if spec.objective == "min_common_stretch":
        c_obj[idx_tail] = 1.0
    elif spec.objective == "max_tau":
        c_obj[idx_tail] = -1.0
    elif spec.objective == "min_recipe_turnover":
        if use_rec and env.H_rec_all > 0.0:
            c_obj[:m_eff] = ctx.rec_dists * (S / float(env.H_rec_all))
    elif spec.objective == "min_pressure":
        pi = int(spec.objective_pressure_idx)
        v_abs = np.abs(pr_vecs[pi])
        v_nz = v_abs[v_abs > 0.0]
        med = float(np.median(v_nz)) if v_nz.size > 0 else 1.0
        obj_scale = med if (math.isfinite(med) and med > 1.0e-30) else 1.0
        c_obj = pr_vecs[pi] / obj_scale
    elif spec.objective == "max_va":
        va0 = float(np.sum(model.y0_bal))
        obj_scale = abs(va0) / S if abs(va0) > 1.0e-12 else 1.0
        c_obj[idx_pp:idx_pn] = -1.0
        c_obj[idx_pn:idx_sp] = 1.0
        c_obj[idx_sp:idx_sn] = -1.0
        c_obj[idx_sn:idx_tail] = 1.0
    elif spec.objective in ("min_product_fd", "max_product_fd"):
        sgn = 1.0 if spec.objective == "min_product_fd" else -1.0
        pid_obj = int(spec.objective_product_idx)
        if bool(ctx.primary_product_mask[pid_obj]):
            k_pos = int(np.flatnonzero(p_idx == pid_obj)[0])
            c_obj[idx_pp + k_pos] = sgn
            c_obj[idx_pn + k_pos] = -sgn
        else:
            k_pos = int(np.flatnonzero(s_idx == pid_obj)[0])
            c_obj[idx_sp + k_pos] = sgn
            c_obj[idx_sn + k_pos] = -sgn

    # Static equality constraints
    base_eq_blocks: list[csr_matrix] = []
    base_eq_rhs: list[np.ndarray] = []
    if spec.target_rhs.size > 0:
        if has_tau_var:
            blk_t, rhs_t = _scale_rows(
                _row_block(M_tgt_xi, M_tgt_p, M_tgt_s, tail_col=-spec.target_rhs / S),
                np.zeros_like(spec.target_rhs),
            )
        else:
            blk_t, rhs_t = _scale_rows(_row_block(M_tgt_xi, M_tgt_p, M_tgt_s), spec.target_rhs / S)
        base_eq_blocks.append(blk_t)
        base_eq_rhs.append(rhs_t)
    if frdx_idx.size > 0 and M_frdx_p is not None and M_frdx_s is not None:
        raw_fr_blk = _row_block(M_frdx_xi, M_frdx_p, M_frdx_s)
        blk_f, rhs_f = _scale_rows(raw_fr_blk, np.zeros(frdx_idx.size, dtype=np.float64))
        # Scale up high-pressure-intensity frozen-dx equality rows (RHS = 0) so LP primal
        # feasibility tolerance keeps induced relative pressure error far below tolerance.
        r_inf_f = np.asarray(abs(raw_fr_blk).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
        r_inf_f = np.where(r_inf_f > 1.0e-12, r_inf_f, 1.0)
        pr_den = np.maximum(1.0, np.abs(np.asarray(model.baseline_pressure_totals, dtype=np.float64).reshape(-1)))[:, None]
        amp_f = np.max(np.abs(model.pressure_intensities[:, frdx_idx]) / pr_den, axis=0) * S
        boost_f = np.clip((r_inf_f * amp_f) / 1.0, 1.0, 1.0e3)
        blk_f = cast(
            csr_matrix,
            csr_matrix((boost_f, (np.arange(boost_f.size), np.arange(boost_f.size))), shape=(boost_f.size, boost_f.size)) @ blk_f,
        )
        base_eq_blocks.append(blk_f)
        base_eq_rhs.append(rhs_f)
    if spec.pressure_equalities:
        for pr_i, eq_val in spec.pressure_equalities.items():
            sc = float(pr_scales[pr_i])
            base_eq_blocks.append(csr_matrix((pr_vecs[pr_i] / sc).reshape(1, -1)))
            base_eq_rhs.append(np.array([float(eq_val) / (S * sc)], dtype=np.float64))

    # Static inequality constraints
    base_ub_blocks: list[csr_matrix] = []
    base_ub_rhs: list[np.ndarray] = []

    if use_rec:
        # Exact eliminated mixture constraint (cached once per (nu, has_tail_var) on ctx):
        #   sum_o xi_{j,o} - nu * (M_act_xi xi + M_act_p f_p + M_act_s f_s) <= nu * x_{0,j}
        # Automatically enforces x_{1,j} >= 0 (since xi >= 0, nu > 0) and all local directional & L1 bounds
        # without adding k_act dense auxiliary equality rows.
        nu_val = float(spec.nu)
        mix_key = (nu_val, bool(has_lam_var or has_tau_var))
        with ctx._cache_lock:
            mix_blk = ctx._mix_csr_cache.get(mix_key)
        if mix_blk is None:
            S_xi = coo_matrix((np.ones(m_eff, dtype=np.float64), (ctx.peer_act_idx, np.arange(m_eff))), shape=(k_act, m_eff)).tocsr()
            M_mix_xi = S_xi.toarray() - nu_val * ctx.M_act_xi
            mix_blk = _row_block(M_mix_xi, -nu_val * ctx.M_act_p, -nu_val * ctx.M_act_s)
            with ctx._cache_lock:
                ctx._mix_csr_cache[mix_key] = mix_blk
        base_ub_blocks.append(mix_blk)
        base_ub_rhs.append(nu_val * model.x0[ctx.active_cols] / S)
        # Economy-wide recipe adjustment budget sum_{j,o} ||d_{j,o}||_1 xi_{j,o} <= beta * H_rec
        h_rec_row = csr_matrix((ctx.rec_dists, (np.zeros(m_eff, dtype=np.int64), np.arange(m_eff))), shape=(1, n_vars))
        blk_hr, rhs_hr = _scale_rows(h_rec_row, np.array([float(spec.recipe_lambda) * float(env.H_rec_all) / S], dtype=np.float64))
        base_ub_blocks.append(blk_hr)
        base_ub_rhs.append(rhs_hr)

    # Epigraph constraints for common demand stretch D(f)
    if has_lam_var:
        # Product directional bounds f_p+ <= D * a_p+, f_p- <= D * a_p-
        rr_d: list[int] = []
        cc_d: list[int] = []
        vv_d: list[float] = []
        rc = 0
        for col_start, prod_list, env_lim in (
            (idx_pp, p_idx, env.F_plus),
            (idx_pn, p_idx, env.F_minus),
            (idx_sp, s_idx, env.F_plus),
            (idx_sn, s_idx, env.F_minus),
        ):
            if col_start >= idx_sp and (not spec.allow_secondary_fd or fixed_s is not None):
                continue
            for k_i, pid in enumerate(prod_list.tolist()):
                v_idx = col_start + k_i
                if bounds[v_idx] == (0.0, 0.0):
                    continue
                lim_s = float(env_lim[pid]) / S
                if lim_s > 0.0:
                    # Normalize by lim_s (floored at 1e-3 so LP coefficients stay <= 1e3)
                    # so HiGHS primal feasibility tolerance bounds f_p/env_lim - D directly in units of D.
                    sc = max(1.0e-3, lim_s)
                    rr_d.extend([rc, rc])
                    cc_d.extend([v_idx, idx_tail])
                    vv_d.extend([1.0 / sc, -lim_s / sc])
                    rc += 1
        if rc > 0:
            base_ub_blocks.append(coo_matrix((vv_d, (rr_d, cc_d)), shape=(rc, n_vars), dtype=np.float64).tocsr())
            base_ub_rhs.append(np.zeros(rc, dtype=np.float64))

        # Group L1 sums: strict, surrounding, all
        def _add_group_lam(col_slices: Sequence[tuple[int, int]], H_G: float) -> None:
            h_s = float(H_G) / S
            row = np.zeros(n_vars, dtype=np.float64)
            for a, b in col_slices:
                row[a:b] = 1.0
            row[idx_tail] = -h_s
            sc = max(1.0, abs(h_s))
            base_ub_blocks.append(csr_matrix((row / sc).reshape(1, -1)))
            base_ub_rhs.append(np.zeros(1, dtype=np.float64))

        _add_group_lam([(idx_pp, idx_sp)], float(env.H_F_primary))
        if spec.allow_secondary_fd and fixed_s is None:
            _add_group_lam([(idx_sp, idx_tail)], float(env.H_F_secondary))
        if env.H_F_all is not None and fixed_s is None:
            _add_group_lam([(idx_pp, idx_tail)], float(env.H_F_all))
    elif cap_D is not None and fixed_all is None:
        # Fixed D cap on group L1 sums (product bounds already in variable bounds)
        def _add_group_cap(col_slices: Sequence[tuple[int, int]], H_G: float) -> None:
            row = np.zeros(n_vars, dtype=np.float64)
            for a, b in col_slices:
                row[a:b] = 1.0
            base_ub_blocks.append(csr_matrix(row.reshape(1, -1)))
            base_ub_rhs.append(np.array([float(cap_D) * float(H_G) / S], dtype=np.float64))

        _add_group_cap([(idx_pp, idx_sp)], float(env.H_F_primary))
        if spec.allow_secondary_fd and fixed_s is None:
            _add_group_cap([(idx_sp, idx_tail)], float(env.H_F_secondary))
        if env.H_F_all is not None and fixed_s is None:
            _add_group_cap([(idx_pp, idx_tail)], float(env.H_F_all))

    # Generic sparse linear final-demand inequalities H f >= h -> -H (f+ - f-) <= -h
    if spec.fd_ineq_matrix is not None:
        H_mat = csr_matrix(spec.fd_ineq_matrix, dtype=np.float64)
        H_shape = cast(tuple[int, int], H_mat.shape)
        if H_mat.ndim != 2 or H_shape[1] != p:
            raise ValueError(f"fd_ineq_matrix shape {H_shape} incompatible with P={p}")
        if H_mat.nnz > 0 and not bool(np.all(np.isfinite(H_mat.data))):
            raise ValueError("fd_ineq_matrix contains non-finite values")
        m_h = int(H_shape[0])
        h_rhs = (
            np.zeros(m_h, dtype=np.float64)
            if spec.fd_ineq_rhs is None
            else np.asarray(spec.fd_ineq_rhs, dtype=np.float64).reshape(-1)
        )
        if h_rhs.size != m_h or not bool(np.all(np.isfinite(h_rhs))):
            raise ValueError(f"fd_ineq_rhs shape/finiteness mismatch with fd_ineq_matrix ({m_h} rows)")
        if m_h > 0:
            H_csc = H_mat.tocsc()
            H_p_csr = H_csc[:, p_idx].tocsr()
            H_s_csr = H_csc[:, s_idx].tocsr()
            h_parts: list[csr_matrix] = []
            if m_eff > 0:
                h_parts.append(csr_matrix((m_h, m_eff), dtype=np.float64))
            h_parts.extend([-H_p_csr, H_p_csr, -H_s_csr, H_s_csr])
            if has_lam_var or has_tau_var:
                h_parts.append(csr_matrix((m_h, 1), dtype=np.float64))
            H_full_blk = cast(csr_matrix, hstack(h_parts, format="csr"))
            blk_h, rhs_h = _scale_rows(H_full_blk, -h_rhs / S)
            base_ub_blocks.append(blk_h)
            base_ub_rhs.append(rhs_h)

    # Sign guards: s_p (C_55 dx)_p >= 0 -> -G dx <= 0
    if M_sg_p is not None and M_sg_s is not None:
        blk_sg, rhs_sg = _scale_rows(_row_block(None if M_sg_xi is None else -M_sg_xi, -M_sg_p, -M_sg_s), np.zeros(M_sg_p.shape[0], dtype=np.float64))
        base_ub_blocks.append(blk_sg)
        base_ub_rhs.append(rhs_sg)

    # Pressure upper bounds
    if spec.pressure_upper_bounds:
        for pr_i, ub_val in spec.pressure_upper_bounds.items():
            sc = float(pr_scales[pr_i])
            base_ub_blocks.append(csr_matrix((pr_vecs[pr_i] / sc).reshape(1, -1)))
            base_ub_rhs.append(np.array([float(ub_val) / (S * sc)], dtype=np.float64))

    # Value-added floor v(z) >= w -> -(1^T f) <= -w * V0
    eff_va_floor = spec.va_floor_frac if spec.va_floor_frac is not None else (0.0 if spec.va_noncontracting else None)
    if eff_va_floor is not None:
        va_row = np.zeros(n_vars, dtype=np.float64)
        va_row[idx_pp:idx_pn] = -1.0
        va_row[idx_pn:idx_sp] = 1.0
        va_row[idx_sp:idx_sn] = -1.0
        va_row[idx_sn:idx_tail] = 1.0
        va0 = float(np.sum(model.y0_bal))
        base_ub_blocks.append(csr_matrix(va_row.reshape(1, -1)))
        base_ub_rhs.append(np.array([-float(eff_va_floor) * va0 / S], dtype=np.float64))

    # Inner lazy cutting-plane loop for full-economy x_1 >= 0 (and x_1 == 0 on inactive/frozen cells)
    lazy_nn_cells: list[int] = []
    lazy_nn_W: list[np.ndarray] = []
    lazy_zero_cells: list[int] = []
    lazy_zero_W: list[np.ndarray] = []
    inact_enforce_mask = model.frozen_zero_mask if spec.allow_inactive_activation else (model.frozen_zero_mask | (model.x0 <= 1.0e-12))

    internal_solves = 0
    A0_csc = _cached_csc(model.A0)
    last_status = "solver_failed"
    last_msg = "No LP iterations executed"

    def _raw_bound_violation(raw_vec: np.ndarray) -> float:
        max_v = 0.0
        for i_b, (lo_b, hi_b) in enumerate(bounds):
            xv = float(raw_vec[i_b])
            if not math.isfinite(xv):
                return math.inf
            if lo_b is not None and xv < float(lo_b):
                max_v = max(max_v, (float(lo_b) - xv) / max(1.0, abs(float(lo_b))))
            if hi_b is not None and xv > float(hi_b):
                max_v = max(max_v, (xv - float(hi_b)) / max(1.0, abs(float(hi_b))))
        return max_v

    for lazy_round in range(max(1, int(max_lazy_rounds))):
        rem_budget = deadline - perf_counter()
        if rem_budget < 2.0:
            last_status = "time_limit"
            last_msg = f"Cumulative time limit ({time_limit:.1f}s) reached before lazy round {lazy_round + 1}"
            break

        eq_b = list(base_eq_blocks)
        eq_r = list(base_eq_rhs)
        ub_b = list(base_ub_blocks)
        ub_r = list(base_ub_rhs)

        if lazy_zero_cells:
            W_lz = np.column_stack(lazy_zero_W)
            Mz_xi, Mz_p, Mz_s = _project_matrix_on_context(model, ctx, W_lz, use_rec=use_rec)
            blk_z, rhs_z = _scale_rows(_row_block(Mz_xi, Mz_p, Mz_s), -model.x0[np.asarray(lazy_zero_cells, dtype=np.int64)] / S)
            eq_b.append(blk_z)
            eq_r.append(rhs_z)
        if lazy_nn_cells:
            W_lc = np.column_stack(lazy_nn_W)
            Mc_xi, Mc_p, Mc_s = _project_matrix_on_context(model, ctx, W_lc, use_rec=use_rec)
            blk_c, rhs_c = _scale_rows(
                _row_block(None if Mc_xi is None else -Mc_xi, -Mc_p, -Mc_s),
                model.x0[np.asarray(lazy_nn_cells, dtype=np.int64)] / S,
            )
            ub_b.append(blk_c)
            ub_r.append(rhs_c)

        A_eq_mat = cast(csr_matrix, vstack(eq_b, format="csr")) if eq_b else None
        b_eq_vec = np.concatenate(eq_r) if eq_r else None
        A_ub_mat = cast(csr_matrix, vstack(ub_b, format="csr")) if ub_b else None
        b_ub_vec = np.concatenate(ub_r) if ub_r else None

        internal_solves += 1
        res = run_linprog_highs(
            c_obj, A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec, bounds,
            time_limit=rem_budget, deadline=deadline,
            prefer_ipm=(spec.objective == "min_pressure"),
        )
        if not res.success or res.x is None:
            last_status = _classify_highs_failure(res)
            last_msg = str(getattr(res, "message", "LP solve failed"))
            return RcotSolveResult(
                status=last_status,
                message=last_msg,
                objective_value=math.nan,
                xi_opt=np.zeros(m_peer, dtype=np.float64),
                dF_primary=np.zeros(n_p, dtype=np.float64),
                dF_secondary=np.zeros(n_s, dtype=np.float64),
                active_cols_final=k_act,
                active_options_final=m_peer,
                lazy_cut_rounds=lazy_round + 1,
                internal_lp_solves=internal_solves,
                solve_seconds=perf_counter() - t0,
                peak_rss_mb=_peak_rss_mb(),
                requested_time_limit=float(time_limit),
                solver_method_used=str(getattr(res, "solver_method_used", "")),
            )

        raw_sol = np.asarray(res.x, dtype=np.float64)
        # Only clip microscopic solver noise [-1e-4, 0) for lazy-cut screening; material negatives fail raw_lp_bounds_ok
        sol = np.where((raw_sol < 0.0) & (raw_sol >= -1.0e-4), 0.0, raw_sol)
        xi_opt = np.zeros(m_peer, dtype=np.float64)
        if use_rec:
            xi_opt[:] = sol[:m_eff] * S
        dF_p = (sol[idx_pp:idx_pn] - sol[idx_pn:idx_sp]) * S
        dF_s = (sol[idx_sp:idx_sn] - sol[idx_sn:idx_tail]) * S
        tau_val = float(sol[idx_tail]) if has_tau_var else None

        # Quick activity-form x1 check across all N cells before full matrix reconstruction
        dF_all = np.zeros(p, dtype=np.float64)
        dF_all[p_idx] = dF_p
        dF_all[s_idx] = dF_s
        dq = np.asarray(model.D_fin.dot(dF_all), dtype=np.float64).reshape(-1)
        if use_rec:
            dq = dq + np.asarray(_get_or_build_A_xi_sparse(ctx).dot(xi_opt), dtype=np.float64).reshape(-1)
        dx_chk, l0_ok, _ = solve_leontief_sparse(model.A0, dq, transpose=False, tol=1.0e-10)
        x1_chk = model.x0 + dx_chk

        new_zero = [
            int(c) for c in np.flatnonzero(inact_enforce_mask & (np.abs(x1_chk) > tols.inactive_x0_zero * 0.5)).tolist()
            if int(c) not in lazy_zero_cells
        ]
        new_zero.sort(key=lambda c: -abs(float(x1_chk[c])))
        new_neg = [
            int(c) for c in np.flatnonzero((~inact_enforce_mask) & (x1_chk < -tols.x1_min * 0.5)).tolist()
            if int(c) not in lazy_nn_cells
        ]
        new_neg.sort(key=lambda c: float(x1_chk[c]))

        if l0_ok and (new_zero or new_neg) and lazy_round + 1 < max_lazy_rounds and (deadline - perf_counter()) >= 5.0:
            add_cells = new_zero[:32] + new_neg[:32]
            E_add = np.zeros((n, len(add_cells)), dtype=np.float64)
            E_add[add_cells, np.arange(len(add_cells), dtype=np.int64)] = 1.0
            W_add = solve_adjoint_leontief_parallel(model.A0, E_add, workers=workers, tol=1.0e-10)
            nz_cnt = len(new_zero[:32])
            for ii, c_id in enumerate(new_zero[:32]):
                lazy_zero_cells.append(c_id)
                lazy_zero_W.append(W_add[:, ii])
            for ii, c_id in enumerate(new_neg[:32]):
                lazy_nn_cells.append(c_id)
                lazy_nn_W.append(W_add[:, nz_cnt + ii])
            continue

        def _project_tiny_mixture_slack(xi_in: np.ndarray, x1_ref: np.ndarray) -> np.ndarray:
            if not use_rec or m_peer == 0 or k_act == 0:
                return xi_in
            xi_out = xi_in.copy()
            sum_xi = np.bincount(ctx.peer_act_idx, weights=xi_out, minlength=k_act)
            x1_act_pos = np.maximum(0.0, x1_ref[ctx.active_cols])
            cap_act = float(spec.nu) * x1_act_pos
            over = sum_xi - cap_act
            tol_slack = tols.recipe_abs + tols.recipe_rel * np.maximum(1.0, x1_act_pos)
            fix_pos = np.flatnonzero((over > 1.0e-12) & (over <= tol_slack) & (sum_xi > 0.0))
            for a_p in fix_pos.tolist():
                xi_out[ctx.peer_act_idx == a_p] *= float(cap_act[a_p] / sum_xi[a_p])
            return xi_out

        def _eval_lp_solution(lp_res: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray, float | None, float, RcotReconstructedState, RcotValidationReport]:
            raw_l = np.asarray(lp_res.x, dtype=np.float64)
            raw_bviol = _raw_bound_violation(raw_l)
            # Only clip microscopic solver noise [-1e-4, 0); larger violations are preserved and caught by raw_lp_bounds_ok
            sol_l = np.where((raw_l < 0.0) & (raw_l >= -1.0e-4), 0.0, raw_l)
            xi_l = np.zeros(m_peer, dtype=np.float64)
            if use_rec:
                xi_l[:] = sol_l[:m_eff] * S
            dF_p_l = (sol_l[idx_pp:idx_pn] - sol_l[idx_pn:idx_sp]) * S
            dF_s_l = (sol_l[idx_sp:idx_sn] - sol_l[idx_sn:idx_tail]) * S
            tau_l = float(sol_l[idx_tail]) if has_tau_var else None

            raw_fun_l = float(lp_res.fun)
            if spec.objective == "min_common_stretch":
                lp_u = raw_fun_l
            elif spec.objective == "max_tau":
                lp_u = -raw_fun_l
            elif spec.objective == "min_recipe_turnover":
                lp_u = raw_fun_l
            elif spec.objective == "min_pressure":
                lp_u = raw_fun_l * S * obj_scale
            elif spec.objective == "max_va":
                lp_u = -raw_fun_l / obj_scale
            elif spec.objective == "min_product_fd":
                lp_u = raw_fun_l * S
            else:
                lp_u = -raw_fun_l * S

            dF_all_l = np.zeros(p, dtype=np.float64)
            dF_all_l[p_idx] = dF_p_l
            dF_all_l[s_idx] = dF_s_l
            dq_l = np.asarray(model.D_fin.dot(dF_all_l), dtype=np.float64).reshape(-1)
            if use_rec:
                dq_l = dq_l + np.asarray(_get_or_build_A_xi_sparse(ctx).dot(xi_l), dtype=np.float64).reshape(-1)
            dx_l, _, _ = solve_leontief_sparse(model.A0, dq_l, transpose=False, tol=1.0e-10)
            if raw_bviol <= 1.0e-3:
                xi_l = _project_tiny_mixture_slack(xi_l, model.x0 + dx_l)

            recon_l = reconstruct_rcot_state(
                model, ctx, env, xi_opt=xi_l, dF_primary=dF_p_l, dF_secondary=dF_s_l,
                target_matrix=spec.target_matrix, target_rhs=spec.target_rhs,
                A0_csc=A0_csc, tau_opt=tau_l, tols=tols,
            )
            val_l = validate_rcot_solution(
                model, ctx, env, recon_l, spec, xi_opt=xi_l, dF_primary=dF_p_l, dF_secondary=dF_s_l,
                lp_obj_reconstructed_units=lp_u, tols=tols, tau_opt=tau_l, raw_lp_bound_viol=raw_bviol,
            )
            return xi_l, dF_p_l, dF_s_l, tau_l, lp_u, recon_l, val_l

        xi_opt, dF_p, dF_s, tau_val, lp_obj_units, recon, val = _eval_lp_solution(res)
        final_method = str(getattr(res, "solver_method_used", ""))
        if not val.passed and (deadline - perf_counter()) >= 5.0:
            internal_solves += 1
            res_ds = run_linprog_highs(
                c_obj, A_ub_mat, b_ub_vec, A_eq_mat, b_eq_vec, bounds,
                time_limit=max(5.0, deadline - perf_counter()), tight_polish=True, deadline=deadline,
            )
            if res_ds.success and res_ds.x is not None:
                xi_ds, dF_p_ds, dF_s_ds, tau_ds, lp_u_ds, recon_ds, val_ds = _eval_lp_solution(res_ds)
                if val_ds.passed:
                    xi_opt, dF_p, dF_s, tau_val, lp_obj_units, recon, val = (
                        xi_ds, dF_p_ds, dF_s_ds, tau_ds, lp_u_ds, recon_ds, val_ds,
                    )
                    final_method = str(getattr(res_ds, "solver_method_used", ""))

        status_out = "optimal" if val.passed else "solver_failed"
        msg_out = "Optimal and independently validated" if val.passed else f"Validation failed: {val.failed_checks}"
        return RcotSolveResult(
            status=status_out,
            message=msg_out,
            objective_value=float(val.objective_reconstructed if val.passed else lp_obj_units),
            xi_opt=xi_opt,
            dF_primary=dF_p,
            dF_secondary=dF_s,
            tau_opt=float(tau_val) if tau_val is not None else math.nan,
            reconstructed=recon,
            validation=val,
            active_cols_final=k_act,
            active_options_final=m_peer,
            active_nonbaseline_options=int(np.count_nonzero(xi_opt > 1.0e-6)),
            lazy_cut_rounds=lazy_round + 1,
            internal_lp_solves=internal_solves,
            solve_seconds=perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            requested_time_limit=float(time_limit),
            solver_method_used=final_method,
        )

    return RcotSolveResult(
        status=last_status,
        message=last_msg,
        objective_value=math.nan,
        xi_opt=np.zeros(m_peer, dtype=np.float64),
        dF_primary=np.zeros(n_p, dtype=np.float64),
        dF_secondary=np.zeros(n_s, dtype=np.float64),
        active_cols_final=k_act,
        active_options_final=m_peer,
        lazy_cut_rounds=max_lazy_rounds,
        internal_lp_solves=internal_solves,
        solve_seconds=perf_counter() - t0,
        peak_rss_mb=_peak_rss_mb(),
        requested_time_limit=float(time_limit),
    )


def solve_lexicographic_rcot_lp(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    primary_spec: RcotLPProblemSpec,
    *,
    secondary_objective: str,
    secondary_pressure_idx: int = 0,
    primary_lock_rel_tol: float = 2.0e-3,
    primary_lock_abs_tol: float = 1.0e-3,
    max_lazy_rounds: int = 6,
    time_limit: float = 60.0,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
    workers: int = 8,
) -> RcotSolveResult:
    """Clean 2-stage lexicographic RCOT solve that NEVER discards a verified Stage-1 solution."""
    t0 = perf_counter()
    r1 = solve_rcot_lp(
        model, ctx, env, primary_spec,
        max_lazy_rounds=max_lazy_rounds, time_limit=time_limit, tols=tols, workers=workers,
    )
    if not is_valid_primal_optimum(r1.status) or r1.reconstructed is None or r1.validation is None or not r1.validation.passed:
        r1.primary_status = r1.status
        r1.secondary_status = "skipped_primary_unsolved"
        return r1

    # Skip trivial Stage 2 when secondary is min_recipe_turnover and recipes are off or already zero
    if secondary_objective == "min_recipe_turnover" and (
        not primary_spec.allow_recipes or primary_spec.recipe_lambda <= 0.0 or r1.reconstructed.lambda_rec_realized <= 1.0e-9
    ):
        r1.primary_status = r1.status
        r1.secondary_status = "optimal"
        r1.primary_objective_value = r1.objective_value
        r1.secondary_objective_value = float(r1.reconstructed.lambda_rec_realized)
        r1.primary_lock_tol = 0.0
        return r1

    p1_val = float(r1.objective_value)
    if primary_spec.objective == "min_pressure":
        pi_ref = int(primary_spec.objective_pressure_idx)
        scale_ref = max(1.0, abs(p1_val), abs(float(model.baseline_pressure_totals[pi_ref])))
    else:
        scale_ref = max(1.0, abs(p1_val))
    lock_tol = max(float(primary_lock_abs_tol), float(primary_lock_rel_tol) * scale_ref)

    if primary_spec.objective == "min_common_stretch":
        lock_cap = p1_val + lock_tol
        if primary_spec.common_stretch_cap is not None:
            lock_cap = min(lock_cap, float(primary_spec.common_stretch_cap))
        sec_spec = replace(
            primary_spec,
            objective=secondary_objective,
            objective_pressure_idx=secondary_pressure_idx,
            common_stretch_cap=lock_cap,
        )
    elif primary_spec.objective == "min_pressure":
        pr_ub = dict(primary_spec.pressure_upper_bounds or {})
        pi = int(primary_spec.objective_pressure_idx)
        pr_ub[pi] = min(float(pr_ub.get(pi, math.inf)), p1_val + lock_tol)
        sec_spec = replace(
            primary_spec,
            objective=secondary_objective,
            objective_pressure_idx=secondary_pressure_idx,
            pressure_upper_bounds=pr_ub,
        )
    else:
        raise ValueError(f"Unsupported primary objective for lexicographic tie-breaking: {primary_spec.objective!r}")

    stage2_budget = min(float(time_limit), max(30.0, 0.75 * float(time_limit)))
    r2 = solve_rcot_lp(
        model, ctx, env, sec_spec,
        max_lazy_rounds=max_lazy_rounds, time_limit=stage2_budget, tols=tols, workers=workers,
    )
    if is_valid_primal_optimum(r2.status) and r2.reconstructed is not None and r2.validation is not None and r2.validation.passed:
        r2.primary_status = r1.status
        r2.secondary_status = r2.status
        r2.primary_objective_value = p1_val
        r2.secondary_objective_value = float(r2.objective_value)
        r2.primary_lock_tol = lock_tol
        r2.internal_lp_solves = r1.internal_lp_solves + r2.internal_lp_solves
        r2.solve_seconds = perf_counter() - t0
        return r2

    # Never discard a valid Stage-1 primary witness when Stage-2 tie-breaking fails or times out!
    r1.status = "primary_only_secondary_failed"
    r1.message = f"Primary verified ({r1.objective_value:.6g}); secondary {secondary_objective} {r2.status}: {r2.message}"
    r1.primary_status = "optimal"
    r1.secondary_status = r2.status
    r1.primary_objective_value = p1_val
    r1.secondary_objective_value = math.nan
    r1.primary_lock_tol = lock_tol
    r1.internal_lp_solves = r1.internal_lp_solves + r2.internal_lp_solves
    r1.solve_seconds = perf_counter() - t0
    return r1
