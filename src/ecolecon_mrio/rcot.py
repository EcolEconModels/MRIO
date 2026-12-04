"""Rectangular Choice-of-Technology (RCOT) linear programming for sparse MRIOs.

This module is agnostic to specific datasets (EXIOBASE, WIOD, EORA, Eurostat,
synthetic), sector taxonomies, IAM scenarios, and plotting. It provides
reusable, fail-closed mathematical primitives for static flow-balanced
multi-regional input-output (MRIO) choice-of-technology optimization:

1. Sparse Leontief solvers with separated linear-residual and Neumann-series
   convergence flags, plus an exact Collatz-Wielandt productivity certificate
   (``rho(A) < 1``) for non-negative technical matrices.
2. Product aggregation ``product_aggregation_matrix``, active-cell uniform
   final-use distribution operator ``D^fin``, fixed bilateral supplier-share
   lifting ``U_j``, and hygiene-filtered observed peer-recipe libraries
   (cost-share-conserving or unrescaled).
3. L0-reduced Rectangular Choice-of-Technology (RCOT) + final-demand linear
   programming with exact auxiliary output variables, inner lazy ``x_1 >= 0``
   cutting planes, outer Phase-I infeasibility-certificate pricing, Phase-II
   reduced-cost pricing with guaranteed final audit, exact 2-stage lexicographic
   tie-breaking, and central fail-closed reconstructed-state validation.

Exact symmetric multi-pressure structural decomposition (SDA) lives alongside
extension SDA in ``ecolecon_mrio.mrio_extension_sda``.
"""
from __future__ import annotations

import hashlib
import math
import resource
import sys
import weakref
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, replace
from time import perf_counter
from typing import Any, cast

import numpy as np
import pandas as pd
from scipy.optimize import OptimizeResult, linprog
from scipy.sparse import coo_matrix, csc_matrix, csr_matrix, eye, hstack, vstack
from scipy.sparse.linalg import LinearOperator, bicgstab, gmres, spsolve

VALID_PRIMAL_OPTIMA: frozenset[str] = frozenset({
    "full_library_certified",
    "full_library_gap_certified",
    "restricted_optimal",
    "pricing_round_limit_reached",
})

RECIPE_SOURCE_SPATIAL = "spatial"
RECIPE_SOURCE_HIST_SNAP = "historical_snapshot"
RECIPE_SOURCE_HIST_CONT = "historical_continuation"
ALL_RECIPE_SOURCES: tuple[str, ...] = (
    RECIPE_SOURCE_SPATIAL,
    RECIPE_SOURCE_HIST_SNAP,
    RECIPE_SOURCE_HIST_CONT,
)
VALID_RECIPE_SOURCES: frozenset[str] = frozenset(ALL_RECIPE_SOURCES)

RECIPE_UNIVERSE_PRESETS: Mapping[str, tuple[str, ...]] = {
    "fixed": (),
    "spatial": (RECIPE_SOURCE_SPATIAL,),
    "spatial_only": (RECIPE_SOURCE_SPATIAL,),
    "historical_only": (RECIPE_SOURCE_HIST_SNAP,),
    "historical_snapshot": (RECIPE_SOURCE_HIST_SNAP,),
    "historical_plus_continuation": (RECIPE_SOURCE_HIST_SNAP, RECIPE_SOURCE_HIST_CONT),
    "spatial_historical": (RECIPE_SOURCE_SPATIAL, RECIPE_SOURCE_HIST_SNAP),
    "spatial_plus_historical": (RECIPE_SOURCE_SPATIAL, RECIPE_SOURCE_HIST_SNAP),
    "spatial_historical_continuation": ALL_RECIPE_SOURCES,
    "spatial_plus_historical_plus_continuation": ALL_RECIPE_SOURCES,
    "unified_all": ALL_RECIPE_SOURCES,
    "all": ALL_RECIPE_SOURCES,
}


def normalize_recipe_sources(
    sources: Sequence[str] | str | None,
) -> tuple[str, ...]:
    """Canonicalize recipe-source selection into ordered tuple over ``ALL_RECIPE_SOURCES``."""
    if sources is None:
        return (RECIPE_SOURCE_SPATIAL,)
    if isinstance(sources, str):
        key = sources.strip().lower()
        if key in RECIPE_UNIVERSE_PRESETS:
            return RECIPE_UNIVERSE_PRESETS[key]
        raw_parts = [p.strip().lower() for p in key.split(",") if p.strip()]
    else:
        raw_parts = [str(p).strip().lower() for p in sources if str(p).strip()]
    expanded: set[str] = set()
    for tok in raw_parts:
        if tok in VALID_RECIPE_SOURCES:
            expanded.add(tok)
        elif tok in RECIPE_UNIVERSE_PRESETS:
            expanded.update(RECIPE_UNIVERSE_PRESETS[tok])
        else:
            raise ValueError(
                f"Unknown recipe source {tok!r}; expected subset of {ALL_RECIPE_SOURCES} "
                f"or preset in {sorted(RECIPE_UNIVERSE_PRESETS)}"
            )
    return tuple(src for src in ALL_RECIPE_SOURCES if src in expanded)


def normalize_option_id(opt_ref: int | str) -> str:
    """Normalize a legacy integer ``peer_col`` or canonical string ``option_id``."""
    if isinstance(opt_ref, (int, np.integer)):
        return f"spatial:{int(opt_ref)}"
    s = str(opt_ref).strip()
    if not s:
        raise ValueError("Recipe option identifier must be non-empty")
    if ":" in s:
        return s
    if s.lstrip("-").isdigit():
        return f"spatial:{int(s)}"
    return s


def is_valid_primal_optimum(status: str) -> bool:
    """Return True iff ``status`` denotes a primal-validated optimum."""
    return str(status) in VALID_PRIMAL_OPTIMA


def _peak_rss_mb() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / (1024.0 * 1024.0) if sys.platform == "darwin" else float(ru) / 1024.0


def product_aggregation_matrix(
    index: pd.MultiIndex,
    *,
    sector_level: str | int = "sector",
) -> tuple[csr_matrix, pd.Index]:
    """Build sparse product-aggregation operator ``R in {0,1}^{P x N}`` from a region-sector index.

    Preserves the first-seen product order in ``index`` so ``R @ x`` aggregates
    regional flows to global product totals without dense temporaries.
    """
    if not isinstance(index, pd.MultiIndex):
        raise TypeError("product_aggregation_matrix requires a pandas MultiIndex(region, sector)")
    level = sector_level if (isinstance(sector_level, str) and sector_level in index.names) else (
        1 if isinstance(sector_level, str) else int(sector_level)
    )
    sectors = index.get_level_values(level)
    unique_products = pd.Index(dict.fromkeys(sectors.tolist()), name=sectors.name or "sector")
    pos = {prod: idx for idx, prod in enumerate(unique_products.tolist())}
    row_idx = np.fromiter((pos[s] for s in sectors.tolist()), dtype=np.int64, count=len(index))
    col_idx = np.arange(len(index), dtype=np.int64)
    R = csr_matrix(
        (np.ones(len(index), dtype=np.float64), (row_idx, col_idx)),
        shape=(len(unique_products), len(index)),
    )
    return R, unique_products


# ============================================================================
# Dataclasses: Tolerances, Peer Options, Active Context, Reconstruction, Audit
# ============================================================================


@dataclass(frozen=True)
class RcotValidationTolerances:
    """Explicit abs + rel verification tolerances for fail-closed reconstructed audits."""

    balance_abs: float = 1.0e-5
    balance_rel: float = 1.0e-10
    x1_min: float = 1.0e-3
    inactive_x0_zero: float = 1.0e-4
    y1_min: float = 1.0e-6
    A1_min_entry: float = 1.0e-12
    target_abs: float = 1.0e-3
    target_rel: float = 1.0e-6
    sign_guard_tol: float = 1.0e-3
    envelope_abs: float = 1.0e-3
    envelope_rel: float = 1.0e-6
    recipe_abs: float = 1.0e-3
    recipe_rel: float = 1.0e-6
    pressure_abs: float = 1.0e-3
    pressure_rel: float = 1.0e-6
    va_abs_frac: float = 1.0e-6
    obj_abs: float = 1.0e-3
    obj_rel: float = 1.0e-5
    pricing_dual_check_tol: float = 1.0e-5
    pricing_rc_tol: float = 1.0e-6
    frozen_dx_abs_frac: float = 1.0e-3
    frozen_dx_pressure_rel_tol: float = 1.0e-5
    dir_recipe_abs: float = 1.0e-5
    dir_recipe_rel: float = 1.0e-6
    dir_recipe_coeff_tol: float = 1.0e-5
    raw_lp_monetary_abs: float = 1.0e-2
    raw_lp_scalar_tol: float = 1.0e-7
    raw_lp_row_abs: float = 1.0e-7
    raw_lp_row_rel: float = 1.0e-8
    raw_lp_clip_max_var: float = 1.0e-7
    raw_lp_clip_max_row: float = 1.0e-7
    bound_inconsistency_tol: float = 1.0e-5


DEFAULT_RCOT_TOLERANCES = RcotValidationTolerances()


@dataclass(frozen=True)
class PeerRecipeOption:
    """One deduplicated canonical recipe alternative for consuming cell ``col_j``.

    Supports all three unified recipe sources through one single option abstraction:
      - ``"spatial"``: contemporary cross-regional donor ``peer_col >= 0``,
        ``option_id = "spatial:{peer_col}"``;
      - ``"historical_snapshot"``: recipient's own observed historical recipe in year ``t``,
        ``peer_col = -1``, ``option_id = "hist_snap:{year}"``;
      - ``"historical_continuation"``: nonnegative continuation from recipient's own annual
        historical change ``y_a -> y_b``, ``peer_col = -1``, ``option_id = "hist_cont:{y_a}_{y_b}"``.
    """

    col_j: int
    act_pos: int
    peer_col: int
    source_label: str
    b_col: np.ndarray                 # (P,)
    db_col: np.ndarray                # (P,) = b_col - B0[:, col_j]
    recipe_l1_dist: float             # ||db_col||_1
    pressure_intensities: np.ndarray  # (n_pressures,) direct intensities (recipient's own for historical!)
    source_type: str = RECIPE_SOURCE_SPATIAL
    option_id: str = ""
    source_year: int | None = None
    source_interval: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        if self.source_type not in VALID_RECIPE_SOURCES:
            raise ValueError(f"Invalid PeerRecipeOption.source_type: {self.source_type!r}")
        if not self.option_id:
            if self.source_type == RECIPE_SOURCE_SPATIAL:
                object.__setattr__(self, "option_id", f"spatial:{int(self.peer_col)}")
            elif self.source_type == RECIPE_SOURCE_HIST_SNAP and self.source_year is not None:
                object.__setattr__(self, "option_id", f"hist_snap:{int(self.source_year)}")
            elif self.source_type == RECIPE_SOURCE_HIST_CONT and self.source_interval is not None:
                ya, yb = self.source_interval
                object.__setattr__(self, "option_id", f"hist_cont:{int(ya)}_{int(yb)}")
            else:
                raise ValueError(
                    f"Non-spatial PeerRecipeOption ({self.source_type!r}) requires canonical option_id"
                )


@dataclass(frozen=True)
class RcotModelInputs:
    """Role-agnostic baseline MRIO state for RCOT + final-demand optimization."""

    R: csr_matrix                     # (P, N) product aggregation matrix
    A0: csr_matrix                    # (N, N) baseline technical coefficients
    B0: np.ndarray                    # (P, N) source-aggregated recipes = R @ A0
    x0: np.ndarray                    # (N,) baseline gross output
    y0_bal: np.ndarray                # (N,) balanced final use = (I - A0) x0
    F0_pos: np.ndarray                # (P,) sum_r max(y0_bal_{r,p}, 0) on active cells
    D_fin: csr_matrix                 # (N, P) active-only uniform final-use distribution operator
    pressure_intensities: np.ndarray  # (n_pressures, N) baseline direct intensities
    pressure_names: tuple[str, ...]
    baseline_pressure_totals: np.ndarray  # (n_pressures,)
    frozen_zero_mask: np.ndarray      # (N,) bool cells constrained x_{1,i} = 0
    excluded_recipe_prod_mask: np.ndarray  # (P,) bool products excluded from peer recipes
    cell_labels: tuple[str, ...]      # (N,) printable region:product labels
    W_pressures: np.ndarray           # (N, n_pressures) adjoint multipliers (I - A0^T)^{-1} P^T
    W_frozen: np.ndarray              # (N, n_frozen) adjoint multipliers for frozen_zero_mask
    y0_adj_pos: np.ndarray | None = None          # (N,) baseline positive ordinary adjustable final use
    frozen_delta_x_mask: np.ndarray | None = None # (N,) bool cells constrained Delta x_i = 0 (x_{1,i} = x_{0,i})
    W_frozen_dx: np.ndarray | None = None         # (N, n_frozen_dx) adjoint multipliers for frozen_delta_x_mask
    # R1/R2 historical own-recipe snapshots & annual continuation vectors (optional for backward compat)
    hist_years: tuple[int, ...] | None = None     # (T,) observed historical years
    hist_B: np.ndarray | None = None              # (T, P, N) observed source-aggregated recipes
    hist_x: np.ndarray | None = None              # (T, N) observed gross outputs
    hist_valid_obs: np.ndarray | None = None      # (T, N) bool valid positive-output + finite recipe observations
    hist_snapshot_year_mask: np.ndarray | None = None  # (T,) bool sample-eligible historical snapshot donor years
    hist_interval_mask: np.ndarray | None = None       # (T-1,) bool sample-eligible annual continuation intervals
    hist_db_norm: np.ndarray | None = None             # (T-1, P, N) optional persisted normalized annual change vectors
    hist_db_valid: np.ndarray | None = None            # (T-1, N) bool valid normalized annual change pairs


@dataclass(frozen=True)
class RcotEnvelope:
    """Historical or policy adjustment bounds on product final demand and cell recipes."""

    F_plus: np.ndarray                # (P,) >= 0 max expansion
    F_minus: np.ndarray               # (P,) >= 0 max contraction magnitude
    H_F_primary: float                # aggregate L1 budget for primary_product_mask
    H_F_secondary: float              # aggregate L1 budget for secondary_product_mask
    H_rec_all: float                  # economy-wide recipe-turnover L1 budget
    delta_hist: np.ndarray            # (N,) >= 0 cell-level max recipe L1 change
    H_F_all: float | None = None      # aggregate L1 budget across all products (common_epigraph mode)
    recipe_dir_plus: np.ndarray | None = None   # (P, N) >= 0 signed upper directional recipe bounds
    recipe_dir_minus: np.ndarray | None = None  # (P, N) >= 0 signed lower directional recipe bounds


@dataclass
class RcotActiveContext:
    """Mutable active-column operators supporting outer column-generation expansion."""

    active_cols: np.ndarray           # (K,)
    peer_mode: str                    # "cost_share_conserving" | "unrescaled"
    comove_direct_intensities: bool
    primary_product_mask: np.ndarray  # (P,) bool
    W_act: np.ndarray                 # (N, K)
    U_lift_mats: list[csr_matrix]
    peers_by_act: list[tuple[PeerRecipeOption, ...]]
    flat_peers: list[PeerRecipeOption]
    M_act_xi: np.ndarray              # (K, M_peer)
    M_press_xi: np.ndarray            # (n_pressures, M_peer)
    M_frozen_xi: np.ndarray           # (n_frozen, M_peer)
    M_act_p: np.ndarray               # (K, n_prim)
    M_press_p: np.ndarray             # (n_pressures, n_prim)
    M_frozen_p: np.ndarray            # (n_frozen, n_prim)
    M_act_s: np.ndarray               # (K, n_sec)
    M_press_s: np.ndarray             # (n_pressures, n_sec)
    M_frozen_s: np.ndarray            # (n_frozen, n_sec)
    rec_dists: np.ndarray             # (M_peer,)
    peer_act_idx: np.ndarray          # (M_peer,)
    S0_csc: csc_matrix
    fallback_shares: tuple[tuple[np.ndarray, np.ndarray], ...]
    min_peer_output: float
    min_peer_global_share: float
    min_nonzero_inputs: int
    max_peers: int
    recipe_sources: tuple[str, ...] = (RECIPE_SOURCE_SPATIAL,)
    W_act_max_residual: float = 0.0
    _proj_cache: dict[tuple[Any, ...], tuple[np.ndarray | None, np.ndarray, np.ndarray]] = field(
        default_factory=dict, repr=False,
    )
    _peer_cache: dict[int, tuple[PeerRecipeOption, ...]] = field(
        default_factory=dict, repr=False,
    )
    _peer_mat_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray | None]] = field(
        default_factory=dict, repr=False,
    )


@dataclass(frozen=True)
class RcotLPProblemSpec:
    """Explicit constraint specification for one generic RCOT LP solve."""

    objective: str                    # "min_primary_stretch" | "min_common_stretch" | "min_recipe_turnover" | "min_pressure" | "max_va" | "max_tau" | "min_product_fd" | "max_product_fd"
    target_matrix: csr_matrix         # (n_targets, N) linear equality matrix C dx = target_rhs (or tau * target_rhs for max_tau)
    target_rhs: np.ndarray            # (n_targets,)
    W_targets: np.ndarray             # (N, n_targets) = (I - A0^T)^{-1} C^T
    objective_pressure_idx: int = 0
    objective_product_idx: int = 0
    secondary_pressure_idx: int | None = None
    augmecon_eps: float = 0.0
    allow_recipes: bool = True
    allow_secondary_fd: bool = True
    nu: float = 0.10
    recipe_lambda: float = 1.0
    primary_lambda_cap: float | None = 5.0
    secondary_lambda_cap: float = 1.0
    protected_floor_mask: np.ndarray | None = None    # (P,) bool: dF_p >= 0 on ALL masked products
    expansion_cap_mask: np.ndarray | None = None      # (P,) bool: dF_p <= 0 on ALL masked products
    primary_fd_sign_mask: np.ndarray | None = None    # (n_prim,) +1 / -1 / 0
    sign_guard_matrix: csr_matrix | None = None       # (n_g, N) enforcing sign_guard_matrix @ dx >= 0
    W_sign_guards: np.ndarray | None = None           # (N, n_g) = (I - A0^T)^{-1} G^T
    pressure_upper_bounds: Mapping[int, float] | None = None
    pressure_equalities: Mapping[int, float] | None = None
    va_noncontracting: bool = False
    allow_inactive_activation: bool = False
    fixed_secondary_fd: np.ndarray | None = None      # (n_sec,) fixed monetary dF_secondary vector
    stretch_mode: str = "legacy_split"                # "legacy_split" | "common_epigraph"
    common_stretch_cap: float | None = None           # optional D <= common_stretch_cap in common_epigraph mode
    use_directional_recipe_bounds: bool = False       # enforce -h_{p,j}^- x_{1,j} <= sum_o db_{p,j,o} xi_{j,o} <= h_{p,j}^+ x_{1,j}
    va_floor_frac: float | None = None                # optional explicit v >= va_floor_frac (overrides va_noncontracting when set)


@dataclass(frozen=True)
class RcotReconstructedState:
    """Exact full-dimension N-cell forward reconstruction with separated certificates."""

    A1: csr_matrix | None
    B1: np.ndarray | None
    x1: np.ndarray
    y1: np.ndarray
    dx: np.ndarray
    dF_all: np.ndarray
    pressure_intensities_1: np.ndarray | None   # (n_pressures, N) when retained; None after strip_large_matrices()
    delta_pressures: np.ndarray          # (n_pressures,)
    va_change_frac: float
    lambda_rec_realized: float
    lambda_primary_realized: float
    lambda_primary_cell_max: float
    lambda_primary_agg_ratio: float
    binding_primary_product_idx: int
    lambda_secondary_realized: float
    max_balance_error: float
    min_x1_all: float
    min_y1_nonneg_y0: float
    max_y1_neg_worsening: float
    min_A1_entry: float
    max_A1_modified_colsum: float
    linear_solve_converged: bool
    neumann_series_converged: bool
    productivity_certified: bool
    collatz_wielandt_bound: float
    max_target_error: float
    max_abs_frozen_x1: float
    max_abs_inactive_x0_x1: float
    max_fd_agg_error: float = 0.0
    max_recipe_balance_error: float = 0.0
    max_supplier_lift_error: float = 0.0
    common_stretch_realized: float = math.nan
    strict_agg_ratio: float = math.nan
    nonstrict_agg_ratio: float = math.nan
    all_agg_ratio: float = math.nan
    common_cell_max_ratio: float = math.nan
    binding_common_product_idx: int = -1
    binding_common_component: str = ""
    min_y1_adj_pos: float = math.nan
    max_fixed_y_drift: float = 0.0
    va_col_residual_error: float = 0.0
    max_abs_frozen_dx: float = 0.0
    max_rel_frozen_dx: float = 0.0
    max_dir_recipe_violation: float = 0.0
    max_dir_recipe_local_ratio: float = 0.0
    max_dir_coeff_violation: float = 0.0
    max_local_recipe_id_err: float = 0.0
    max_b1_clip_amount: float = 0.0
    l0_activity_solve_ok: bool = True
    max_activity_vs_reconstructed_x1_diff: float = 0.0
    frozen_dx_pressure_abs_err: np.ndarray | None = None
    frozen_dx_pressure_rel_err: np.ndarray | None = None
    frozen_dx_max_pressure_rel_err: float = 0.0
    tau_realized: float = math.nan

    def strip_large_matrices(self) -> RcotReconstructedState:
        """Return a memory-light copy dropping full ``A1``, ``B1``, and ``pressure_intensities_1``."""
        return replace(self, A1=None, B1=None, pressure_intensities_1=None)


@dataclass(frozen=True)
class RcotValidationReport:
    """Fail-closed per-solution check across all reconstructed constraints."""

    passed: bool
    checks: Mapping[str, bool]
    failed_checks: tuple[str, ...]
    target_error_max: float
    target_tol_max: float
    objective_reconstructed: float
    objective_lp: float
    objective_gap: float
    raw_lp_min_var: float = 0.0
    raw_lp_max_eq_err: float = 0.0
    raw_lp_max_ub_viol: float = 0.0
    raw_lp_clip_max_var: float = 0.0
    raw_lp_clip_max_eq_impact: float = 0.0
    raw_lp_clip_max_ub_impact: float = 0.0
    raw_lp_clip_obj_impact: float = 0.0


@dataclass(frozen=True)
class RcotSolveResult:
    """Complete result of one generic RCOT LP solve."""

    status: str
    objective_value: float
    xi_opt: np.ndarray
    dF_primary: np.ndarray
    dF_secondary: np.ndarray
    primary_stretch_opt: float
    reconstructed: RcotReconstructedState | None
    validation: RcotValidationReport | None
    lazy_cut_rounds: int
    lazy_cuts_added: int
    pricing_checked: bool
    pricing_certified: bool
    pricing_dual_check_err: float
    pricing_min_reduced_cost: float
    pricing_neg_rc_count: int
    pricing_rounds: int
    pricing_added_cols: int
    active_cols_final: int
    active_nonbaseline_options: int
    solve_seconds: float
    peak_rss_mb: float
    dual_summary: Mapping[str, object] | None = None
    primal_bound: float = math.nan
    dual_bound: float = math.nan
    optimality_gap: float = math.nan
    restricted_dual_obj: float = math.nan
    primal_dual_gap: float = math.nan
    dual_feasibility_err: float = math.nan
    pricing_eta_max: float = math.nan
    phase1_primal_obj: float = math.nan
    phase1_dual_lower_bound: float = math.nan
    primary_status: str | None = None
    secondary_status: str | None = None
    primary_objective_value: float = math.nan
    secondary_objective_value: float = math.nan
    primary_lock_tol: float = math.nan
    primary_lock_verified: bool | None = None
    primary_dual_bound: float = math.nan
    secondary_dual_bound: float = math.nan
    tau_opt: float = math.nan
    primary_optimality_gap: float = math.nan
    secondary_optimality_gap: float = math.nan
    secondary_certified_conditional_on_lock: bool | None = None
    internal_lp_solves: int = 0
    internal_phase1_solves: int = 0
    internal_pricing_evals: int = 0
    dual_bound_certified_ok: bool = False
    dual_unbounded_neg_rc_count: int = 0
    lp_conditioning_census: tuple[dict[str, object], ...] | None = None
    primary_fallback_result: RcotSolveResult | None = None
    stage1_reaudited_on_final_library: bool = False
    # R6/R7/R8 separated dual-quality, uncertainty, and lexicographic-qualification diagnostics
    raw_highs_dual_obj: float = math.nan
    raw_highs_dual_feas_err: float = math.nan
    repaired_dual_obj: float = math.nan
    repaired_dual_feas_err: float = math.nan
    dual_residual_correction: float = math.nan
    dual_bound_inconsistent: bool = False
    pricing_adj_residual_inf: float = math.nan
    pricing_rc_uncertainty_slope: float = math.nan
    pricing_max_act_abs_err: float = math.nan
    pricing_eta_max_raw: float = math.nan
    primary_lock_widened: bool = False
    primary_stage1_objective_value: float = math.nan
    primary_deterioration: float = math.nan
    lexicographic_qualification: str = "not_lexicographic"

    def without_large_matrices(self) -> RcotSolveResult:
        """Return a memory-light copy retaining ``(dF, xi, x1)``, bounds, and validation without ``A1``/``B1``."""
        fb_slim = (
            self.primary_fallback_result.without_large_matrices()
            if self.primary_fallback_result is not None
            else None
        )
        recon_slim = self.reconstructed.strip_large_matrices() if self.reconstructed is not None else None
        return replace(self, reconstructed=recon_slim, primary_fallback_result=fb_slim)


# ============================================================================
# Sparse Leontief, Collatz-Wielandt Productivity Certificate & Parallel Adjoints
# ============================================================================


_LARGE_SPARSE_CACHE_MAX = 4
_SPARSE_T_CSR_CACHE: dict[tuple[int, int, int, int, int, int], csr_matrix] = {}
_SPARSE_CSC_CACHE: dict[tuple[int, int, int, int, int, int], csc_matrix] = {}
_SPARSE_ZCW_CACHE: dict[tuple[int, int, int, int, int, int], tuple[np.ndarray, bool, float]] = {}
_SPARSE_ZCW_T_CACHE: dict[tuple[int, int, int, int, int, int], tuple[np.ndarray, bool, float, float]] = {}


def _sparse_cache_key(A: csr_matrix) -> tuple[int, int, int, int, int, int]:
    """Identity key for large immutable sparse matrices paired with weakref eviction."""
    return (
        id(A),
        int(A.data.ctypes.data),
        int(A.indices.ctypes.data),
        int(A.indptr.ctypes.data),
        int(A.shape[0]),
        int(A.nnz),
    )


def _cached_transpose_csr(A: csr_matrix) -> csr_matrix:
    """Return ``A.T.tocsr()``, caching up to 4 large MRIO matrices with weakref eviction."""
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
    """Return ``A.tocsc()``, caching up to 4 large MRIO matrices with weakref eviction."""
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
    ``neumann_series_converged`` is True ONLY when the Neumann power series itself
    converged within ``tol``; it is NEVER set to True by a Krylov/direct fallback.
    On large semi-dense MRIOs (``nnz >= 1_000_000``), GMRES is used directly (with
    optional ``x0_guess`` warm-start) for a ~4-20x speedup at tighter residuals.
    """
    n = cast(tuple[int, int], A.shape)[0]
    arr = np.asarray(rhs, dtype=np.float64)
    is_1d = arr.ndim == 1
    b = arr.reshape(n, 1) if is_1d else arr
    M = _cached_transpose_csr(A) if transpose else (A if isinstance(A, csr_matrix) else A.tocsr())
    scale = np.maximum(1.0, np.max(np.abs(b), axis=0))

    # Fast Krylov path for large semi-dense MRIOs (e.g. EXIOBASE 9800x9800, 33M nnz)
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
                x0_b = sol_c if (np.all(np.isfinite(sol_c))) else x0_c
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
        if b.shape[1] == 1:
            x0_init = np.zeros(n, dtype=np.float64) if not np.all(np.isfinite(x[:, 0])) else x[:, 0]
            sol_1d, info = bicgstab(I_minus, b[:, 0], x0=x0_init, rtol=tol * 0.1, atol=0.0, maxiter=500)
            if info == 0 and np.all(np.isfinite(sol_1d)):
                x[:, 0] = sol_1d
            else:
                x[:, 0] = np.asarray(spsolve(I_minus, b[:, 0]), dtype=np.float64)
        else:
            for c_i in range(b.shape[1]):
                if not np.isfinite(rel_err[c_i]) or rel_err[c_i] > tol:
                    x0_c = np.zeros(n, dtype=np.float64) if not np.all(np.isfinite(x[:, c_i])) else x[:, c_i]
                    sol_c, info = bicgstab(I_minus, b[:, c_i], x0=x0_c, rtol=tol * 0.1, atol=0.0, maxiter=500)
                    x[:, c_i] = (
                        sol_c if (info == 0 and np.all(np.isfinite(sol_c)))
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
    """Replace selected columns of a CSC matrix in one contiguous-slice pass.

    Avoids the O(K * nnz) row-shift penalty of ``tolil()`` column assignment on
    large semi-dense MRIOs while producing a bit-for-bit identical matrix.
    Returns ``(A1_csc, A1_csr)`` with explicit zeros eliminated.
    """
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
    """Certify productivity ``rho(A) < 1`` for non-negative ``A`` via Collatz-Wielandt.

    Solves ``(I - A) z = 1`` (or validates a caller-supplied ``z_precomputed``).
    If ``A >= -1e-12``, ``min(z) > 0``, residual
    ``||(I - A) z - 1||_inf <= tol * max(1, ||z||_inf)``, and
    ``rho_cw = max_i ((A z)_i / z_i) < 1``, then ``rho(A) <= rho_cw < 1`` is
    mathematically certified.
    """
    n = cast(tuple[int, int], A.shape)[0]
    if A.nnz > 0 and float(A.data.min()) < -1.0e-12:
        return False, math.inf
    ones = np.ones(n, dtype=np.float64)
    if z_precomputed is not None:
        z = np.asarray(z_precomputed, dtype=np.float64).reshape(-1)
        lin_ok = z.size == n and bool(np.all(np.isfinite(z)))
    else:
        z, lin_ok, _ = solve_leontief_sparse(A, ones, transpose=False, tol=1.0e-10)
    if not lin_ok or not np.all(np.isfinite(z)):
        return False, math.inf
    if float(np.min(z)) <= 1.0e-12:
        return False, math.inf
    Az = np.asarray(A.dot(z), dtype=np.float64).reshape(-1)
    res = float(np.max(np.abs((z - Az) - ones), initial=0.0))
    if res > tol * max(1.0, float(np.max(np.abs(z), initial=1.0))):
        return False, math.inf
    rho_cw = float(np.max(Az / z, initial=0.0))
    certified = bool(math.isfinite(rho_cw) and rho_cw < 1.0 - 1.0e-12)
    return certified, rho_cw


def _cached_z_cw(A: csr_matrix) -> tuple[np.ndarray, bool, float]:
    """Return cached ``(z_cw, prod_ok, rho_cw)`` for large immutable baseline ``A0``."""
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


def _cached_z_cw_transpose(A: csr_matrix) -> tuple[np.ndarray, bool, float, float]:
    """Return cached ``(z_T, prod_ok, rho_T, inv_norm_inf_bound)`` for ``(I - A^T) z_T = 1``.

    For nonnegative ``A`` with ``rho(A^T) < 1``, if ``(I - A^T) z_T = 1 + r`` with
    ``||r||_inf <= eps < 1`` and ``min(z_T) > 0``, then ``(I - A^T)^{-1} >= 0`` and
    ``||(I - A^T)^{-1}||_inf <= ||z_T||_inf / (1 - eps)``.  This gives a rigorous
    operator-norm upper bound for converting adjoint residuals into absolute
    reduced-cost uncertainty bounds (R7).
    """
    n = cast(tuple[int, int], A.shape)[0]
    ones = np.ones(n, dtype=np.float64)

    def _compute() -> tuple[np.ndarray, bool, float, float]:
        if A.nnz > 0 and float(A.data.min()) < -1.0e-12:
            return np.full(n, math.nan, dtype=np.float64), False, math.inf, math.inf
        A_T = _cached_transpose_csr(A)
        z_t, lin_ok, _ = solve_leontief_sparse(A, ones, transpose=True, tol=1.0e-11)
        if not lin_ok or not np.all(np.isfinite(z_t)) or float(np.min(z_t, initial=math.inf)) <= 1.0e-12:
            return z_t, False, math.inf, math.inf
        Az_t = np.asarray(A_T.dot(z_t), dtype=np.float64).reshape(-1)
        res_inf = float(np.max(np.abs((z_t - Az_t) - ones), initial=0.0))
        z_inf = float(np.max(np.abs(z_t), initial=1.0))
        if (not math.isfinite(res_inf)) or res_inf > 1.0e-7 * max(1.0, z_inf) or res_inf >= 0.5:
            return z_t, False, math.inf, math.inf
        rho_t = float(np.max(Az_t / z_t, initial=0.0))
        ok_t = bool(math.isfinite(rho_t) and rho_t < 1.0 - 1.0e-12)
        if not ok_t:
            return z_t, False, rho_t, math.inf
        inv_bound = z_inf / max(1.0e-12, 1.0 - res_inf)
        return z_t, True, rho_t, inv_bound

    if A.nnz < 100_000:
        return _compute()
    key = _sparse_cache_key(A)
    hit = _SPARSE_ZCW_T_CACHE.get(key)
    if hit is not None:
        return hit
    out = _compute()
    if out[1]:
        if len(_SPARSE_ZCW_T_CACHE) >= _LARGE_SPARSE_CACHE_MAX:
            _SPARSE_ZCW_T_CACHE.pop(next(iter(_SPARSE_ZCW_T_CACHE)))
        _SPARSE_ZCW_T_CACHE[key] = out
        weakref.finalize(A, _SPARSE_ZCW_T_CACHE.pop, key, None)
    return out


def verify_adjoint_matrix_residuals(
    A0: csr_matrix,
    W: np.ndarray,
    *,
    col_indices: Sequence[int] | np.ndarray | None = None,
    rhs_matrix: np.ndarray | None = None,
    tol: float = 1.0e-9,
    label: str = "W",
) -> float:
    """Fail-closed verification of ``(I - A_0^T) W = E`` performed ONCE per loaded/built context (R9).

    Exactly one of ``col_indices`` (for unit-basis columns ``E[:, k] = e_{col_indices[k]}``)
    or explicit ``rhs_matrix`` must be provided.  Returns the maximum normalized column
    residual and raises ``ValueError`` if shapes mismatch, any entry is non-finite, or
    any column residual exceeds ``tol``.
    """
    n = cast(tuple[int, int], A0.shape)[0]
    W_arr = np.asarray(W, dtype=np.float64)
    if W_arr.ndim != 2 or W_arr.shape[0] != n:
        raise ValueError(f"{label} shape {W_arr.shape} incompatible with A0 dimension {n}")
    m = int(W_arr.shape[1])
    if (col_indices is None) == (rhs_matrix is None):
        raise ValueError("Specify exactly one of col_indices or rhs_matrix")
    if col_indices is not None:
        idx_arr = np.asarray(col_indices, dtype=np.int64).reshape(-1)
        if idx_arr.size != m:
            raise ValueError(f"{label} column count {m} != len(col_indices) {idx_arr.size}")
        if m == 0:
            return 0.0
        if int(idx_arr.min()) < 0 or int(idx_arr.max()) >= n:
            raise ValueError(f"{label} col_indices out of range [0, {n})")
    else:
        E_arr = np.asarray(rhs_matrix, dtype=np.float64)
        if E_arr.shape != W_arr.shape:
            raise ValueError(f"{label} shape {W_arr.shape} != rhs_matrix shape {E_arr.shape}")
        if m == 0:
            return 0.0

    if not bool(np.all(np.isfinite(W_arr))):
        raise ValueError(f"{label} contains NaN/Inf entries")

    A0_T = _cached_transpose_csr(A0)
    R = W_arr - np.asarray(A0_T @ W_arr, dtype=np.float64)
    if col_indices is not None:
        idx_arr = np.asarray(col_indices, dtype=np.int64).reshape(-1)
        R[idx_arr, np.arange(m, dtype=np.int64)] -= 1.0
        rhs_norm = np.ones(m, dtype=np.float64)
    else:
        E_arr = np.asarray(rhs_matrix, dtype=np.float64)
        if not bool(np.all(np.isfinite(E_arr))):
            raise ValueError(f"{label} rhs_matrix contains NaN/Inf entries")
        R -= E_arr
        rhs_norm = np.max(np.abs(E_arr), axis=0)

    denom = np.maximum(1.0, np.maximum(rhs_norm, np.max(np.abs(W_arr), axis=0)))
    col_err = np.max(np.abs(R), axis=0) / denom
    max_err = float(np.max(col_err, initial=0.0))
    if (not math.isfinite(max_err)) or max_err > float(tol):
        bad = np.flatnonzero((~np.isfinite(col_err)) | (col_err > float(tol)))[:10].tolist()
        raise ValueError(
            f"Loaded/built adjoint verification failed for {label}: "
            f"max_rel_residual={max_err:.3e} > tol={tol:.2e} on columns {bad}"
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
    """Solve ``(I - A_0^T) W = E`` across column chunks using GIL-releasing CSR matmuls."""
    E_arr = np.asarray(E, dtype=np.float64)
    is_1d = E_arr.ndim == 1
    E_mat = E_arr.reshape(-1, 1) if is_1d else E_arr
    n, m = E_mat.shape
    if m == 0:
        return np.zeros((n, 0), dtype=np.float64)

    A0_T = _cached_transpose_csr(A0)
    # For 1-64 columns on a large MRIO (e.g., lazy cuts / frozen_dx / CG batch expansions), GMRES is ~4-6x faster than Neumann.
    if n >= 500 and A0_T.nnz >= 1_000_000 and m <= 64:
        op = LinearOperator((n, n), matvec=lambda v: v - A0_T.dot(v), dtype=np.float64)
        krylov_rtol = tol / max(10.0, math.sqrt(float(n)))

        def _solve_one_gmres(c_idx: int) -> tuple[int, np.ndarray, bool]:
            bc = E_mat[:, c_idx]
            if not np.all(np.isfinite(bc)):
                return c_idx, np.full(n, math.nan, dtype=np.float64), False
            sol_c, info = gmres(op, bc, rtol=krylov_rtol, atol=0.0, restart=30, maxiter=100)
            if info == 0 and np.all(np.isfinite(sol_c)):
                res_c = sol_c - A0_T.dot(sol_c) - bc
                rel_c = float(np.max(np.abs(res_c), initial=0.0)) / max(
                    1.0, float(np.max(np.abs(bc), initial=1.0)), float(np.max(np.abs(sol_c), initial=1.0))
                )
                if math.isfinite(rel_c) and rel_c <= tol:
                    return c_idx, sol_c, True
            fb_c, fb_ok, _ = solve_leontief_sparse(A0, bc, transpose=True, tol=tol)
            return c_idx, fb_c, bool(fb_ok and np.all(np.isfinite(fb_c)))

        W_fast = np.zeros((n, m), dtype=np.float64)
        failed_gmres: list[int] = []
        n_w = max(1, min(int(workers), m))
        if n_w == 1:
            for c_i in range(m):
                _, vec, ok_c = _solve_one_gmres(c_i)
                W_fast[:, c_i] = vec
                if not ok_c:
                    failed_gmres.append(c_i)
        else:
            with ThreadPoolExecutor(max_workers=n_w) as ex:
                for c_i, vec, ok_c in ex.map(_solve_one_gmres, range(m)):
                    W_fast[:, c_i] = vec
                    if not ok_c:
                        failed_gmres.append(c_i)
        if failed_gmres:
            raise RuntimeError(
                f"solve_adjoint_leontief_parallel failed to converge on column(s) {failed_gmres[:10]} (tol={tol:.2e})"
            )
        # Independent final residual verification across every returned column
        res_fast = W_fast - A0_T @ W_fast - E_mat
        denom_fast = np.maximum(1.0, np.maximum(np.max(np.abs(E_mat), axis=0), np.max(np.abs(W_fast), axis=0)))
        err_fast = np.max(np.abs(res_fast), axis=0) / denom_fast
        bad_fast = np.flatnonzero((~np.isfinite(err_fast)) | (err_fast > tol) | (~np.all(np.isfinite(W_fast), axis=0)))
        if bad_fast.size > 0:
            raise RuntimeError(
                f"solve_adjoint_leontief_parallel residual verification failed on column(s) {bad_fast[:10].tolist()} "
                f"(max_err={float(np.nanmax(err_fast)) if np.any(np.isfinite(err_fast)) else math.nan:.3e}, tol={tol:.2e})"
            )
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
            raise RuntimeError(
                f"solve_adjoint_leontief_parallel fallback failed to converge on column(s) {fallback_cols[:10]} (tol={tol:.2e})"
            )
        W_out[:, fb] = W_fb

    # Fail-closed independent verification of EVERY returned adjoint column (never insert invalid rows into LP!)
    res_all = W_out - A0_T @ W_out - E_mat
    denom_all = np.maximum(1.0, np.maximum(np.max(np.abs(E_mat), axis=0), np.max(np.abs(W_out), axis=0)))
    err_all = np.max(np.abs(res_all), axis=0) / denom_all
    bad_final = np.flatnonzero((~np.all(np.isfinite(W_out), axis=0)) | (~np.isfinite(err_all)) | (err_all > tol))
    if bad_final.size > 0:
        raise RuntimeError(
            f"solve_adjoint_leontief_parallel final verification failed on column(s) {bad_final[:10].tolist()} "
            f"(max_err={float(np.nanmax(err_all)) if np.any(np.isfinite(err_all)) else math.nan:.3e}, tol={tol:.2e})"
        )

    return W_out.reshape(-1) if is_1d else W_out


# ============================================================================
# Operators: Active-Only D^fin, Supplier Shares S_0, Lift U_j, Peer Library
# ============================================================================


def build_uniform_final_use_operator(
    y0_bal: np.ndarray,
    sigma_r: np.ndarray,
    R: csr_matrix,
    x0: np.ndarray | None = None,
) -> tuple[csr_matrix, np.ndarray]:
    """Build active-cell uniform final-use distribution operator ``D^fin in R_+^{N x P}``.

    Weights are strictly zero on baseline-inactive cells (``x0 <= 1e-12``) so
    completely inactive products receive an explicit zero column and cannot
    activate undefined-intensity (``0/0``) cells.
    """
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

    if rr:
        D_fin = coo_matrix(
            (np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
            shape=(n, p),
            dtype=np.float64,
        ).tocsr()
    else:
        D_fin = csr_matrix((n, p), dtype=np.float64)
    return D_fin, F0_pos


def build_purchaser_final_use_operator(
    y0_adj_pos: np.ndarray,
    R: csr_matrix,
    x0: np.ndarray,
    *,
    tol: float = 1.0e-12,
) -> tuple[csr_matrix, np.ndarray, np.ndarray, np.ndarray]:
    """Build purchaser-weighted final-use allocation operator ``D^fin`` (R02).

    Given nonnegative ordinary adjustable baseline final use ``y0_adj_pos`` summed
    across purchaser regions and ordinary adjustable categories ``C_adj`` per
    producer cell (either 1D ``(N,)`` or 2D ``(N, M_adj)``), constructs:
      - ``F0_adj_pos[p] = sum_{i: p(i)=p} y0_adj_pos[i]``
      - ``D_fin[i, p] = y0_adj_pos[i] / F0_adj_pos[p]`` for supported products
        (``F0_adj_pos[p] > tol``) and strictly ``0`` for unsupported products
        (never inventing purchaser shares from output shares).

    Fails closed if any entry is negative/nonfinite or if any baseline-inactive
    producer cell (``x0 <= tol``) has positive adjustable final use.
    """
    arr = np.asarray(y0_adj_pos, dtype=np.float64)
    if arr.ndim == 2:
        if not np.all(np.isfinite(arr)):
            raise ValueError("y0_adj_pos contains non-finite values")
        if float(np.min(arr, initial=0.0)) < -tol:
            raise ValueError("y0_adj_pos contains negative entries; hold signed flows fixed separately")
        y_cell = np.sum(np.maximum(arr, 0.0), axis=1, dtype=np.float64)
    elif arr.ndim == 1:
        if not np.all(np.isfinite(arr)):
            raise ValueError("y0_adj_pos contains non-finite values")
        if float(np.min(arr, initial=0.0)) < -tol:
            raise ValueError("y0_adj_pos contains negative entries; hold signed flows fixed separately")
        y_cell = np.maximum(arr, 0.0)
    else:
        raise ValueError(f"y0_adj_pos must be 1D or 2D, got shape {arr.shape}")

    x0_arr = np.asarray(x0, dtype=np.float64).reshape(-1)
    n = x0_arr.size
    p = cast(tuple[int, int], R.shape)[0]
    if y_cell.size != n or cast(tuple[int, int], R.shape)[1] != n:
        raise ValueError("y0_adj_pos, R, and x0 dimensions are misaligned")
    inact_pos = (x0_arr <= tol) & (y_cell > tol)
    if np.any(inact_pos):
        bad_idx = np.flatnonzero(inact_pos)[:5].tolist()
        raise ValueError(
            f"Baseline-inactive producer cells have positive adjustable final use (first indices: {bad_idx})"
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

    if rr:
        D_fin = coo_matrix(
            (np.concatenate(vv), (np.concatenate(rr), np.concatenate(cc))),
            shape=(n, p),
            dtype=np.float64,
        ).tocsr()
    else:
        D_fin = csr_matrix((n, p), dtype=np.float64)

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
    tol: float = 1.0e-6,
) -> dict[str, Any]:
    """Independently verify per-consuming-region non-deterioration ``sum_{i:p(i)=p,c in C_cons} dY_{i,q,c} >= 0``.

    With fixed purchaser weights ``W_{i,q,c,p} = Y_{0,i,q,c}^{adj+} / F_{0,p}`` and
    nonnegative ``C_cons`` flows, the regional consumption change for product ``p`` in
    purchaser region ``q`` is ``(F0_cons[p, q] / F0_adj_pos[p]) * f_p``.
    Products with ``sum_q F0_cons[p, q] == 0`` have a vacuous consumption floor and are
    reported separately rather than treated as an invented baseline need.
    """
    F_cr = np.asarray(F0_cons_by_prod_reg, dtype=np.float64)
    F0_a = np.asarray(F0_adj_pos, dtype=np.float64).reshape(-1)
    f = np.asarray(dF_all, dtype=np.float64).reshape(-1)
    prot = np.asarray(protected_mask, dtype=bool).reshape(-1)
    if F_cr.ndim != 2 or F_cr.shape[0] != F0_a.size or f.size != F0_a.size or prot.size != F0_a.size:
        raise ValueError("verify_regional_consumption_floors inputs are misaligned")
    if float(np.min(F_cr, initial=0.0)) < -1.0e-12:
        raise ValueError("F0_cons_by_prod_reg contains negative entries")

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
            mc = float(np.min(reg_changes[pos_mask]))
            if mc < min_change:
                min_change = mc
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


def build_supplier_shares_and_fallback(
    A0: csr_matrix,
    B0: np.ndarray,
    R: csr_matrix,
    x0: np.ndarray,
) -> tuple[csc_matrix, tuple[tuple[np.ndarray, np.ndarray], ...]]:
    """Build exact baseline supplier geography ``S_0`` and zero-safe sales fallback."""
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
    """Construct a nonnegative continuation recipe from an observed annual change ``db_raw`` (R1).

    Decomposes ``db_raw = d_pos - d_neg`` with ``d_pos, d_neg >= 0`` and caps each
    decrease at current baseline headroom ``d_neg_feas = min(d_neg, b0_j)``.
    Under ``peer_mode == 'cost_share_conserving'``, scales ``d_pos`` by ``M_neg / M_pos``
    (in ``(0, 1]`` up to machine precision) so the resulting recipe ``b_cont`` satisfies:
      1. ``b_cont >= 0`` everywhere;
      2. ``sum(b_cont) == chi_j`` identically (exact cost-share preservation);
      3. ``-h^- <= b_cont - b0_j <= h^+`` componentwise (exact directional & zero-bound preservation);
      4. ``||b_cont - b0_j||_1 <= ||db_raw||_1 <= delta_hist``;
      5. equals ``b0_j + db_raw`` identically whenever ``b0_j + db_raw >= 0``.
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
    peer_mode: str = "cost_share_conserving",
    min_peer_output: float = 100.0,
    min_peer_global_share: float = 0.005,
    min_chi: float = 0.05,
    max_chi: float = 0.995,
    min_nonzero_inputs: int = 5,
    dedup_l1_tol: float = 1.0e-11,
    dedup_linf_tol: float = 1.0e-12,
    max_peers: int = 0,
    comove_direct_intensities: bool = False,
    act_pos: int = 0,
    recipe_sources: Sequence[str] | str = (RECIPE_SOURCE_SPATIAL,),
    hist_years: tuple[int, ...] | None = None,
    hist_B: np.ndarray | None = None,
    hist_x: np.ndarray | None = None,
    hist_valid_obs: np.ndarray | None = None,
    hist_snapshot_year_mask: np.ndarray | None = None,
    hist_interval_mask: np.ndarray | None = None,
    hist_db_norm: np.ndarray | None = None,
    hist_db_valid: np.ndarray | None = None,
    zero_locked_prod_mask: np.ndarray | None = None,
    filter_zero_locked: bool = False,
    dedup_stats_out: dict[str, Any] | None = None,
) -> list[PeerRecipeOption]:
    """Construct exact-deduplicated canonical recipe options for ``col_j`` across enabled sources (R1-R3).

    Supports all three unified recipe sources through one code path:
      - ``"spatial"``: contemporary cross-regional peers (with market-share/output hygiene);
      - ``"historical_snapshot"``: recipient's own observed historical recipes (no international
        market-share thresholds; retains recipient's own direct environmental intensities);
      - ``"historical_continuation"``: nonnegative continuation recipes from recipient's own
        historical annual changes (exact cost-share conservation; retains recipient's own intensities).

    Uses exact-equivalence deduplication (``L_inf <= dedup_linf_tol``, ``L_1 <= dedup_l1_tol``,
    AND identical nonzero-entry support) so an approximate duplicate can NEVER remove a usable
    recipe in favor of a zero-locked prohibited one.
    """
    sources = normalize_recipe_sources(recipe_sources)
    if not sources:
        return []
    chi_j = float(chi_all[col_j])
    if x0[col_j] <= 1.0e-12 or chi_j < min_chi or chi_j > max_chi:
        return []
    b0_j = np.asarray(B0[:, col_j], dtype=np.float64)
    if not bool(np.all(np.isfinite(b0_j))):
        return []
    own_pr = np.asarray(pressure_intensities[:, col_j], dtype=np.float64).copy()
    zl_mask = (
        np.asarray(zero_locked_prod_mask, dtype=bool).reshape(-1)
        if zero_locked_prod_mask is not None
        else None
    )

    accepted_b: list[tuple[np.ndarray, np.ndarray, bool, np.ndarray]] = [
        (b0_j, b0_j > 0.0, False, own_pr),
    ]
    options: list[PeerRecipeOption] = []
    stats_raw_by_src: dict[str, int] = {s: 0 for s in ALL_RECIPE_SOURCES}
    stats_dedup_drop = 0
    stats_dedup_max_l1 = 0.0
    stats_dedup_max_linf = 0.0
    stats_zl_skipped = 0

    def _try_accept(
        *,
        source_type: str,
        option_id: str,
        peer_col: int,
        source_label: str,
        b_tilde: np.ndarray,
        pr_vec: np.ndarray,
        source_year: int | None = None,
        source_interval: tuple[int, int] | None = None,
    ) -> None:
        nonlocal stats_dedup_drop, stats_dedup_max_l1, stats_dedup_max_linf, stats_zl_skipped
        if not bool(np.all(np.isfinite(b_tilde))):
            return
        if float(b_tilde.sum()) >= 1.0 - 1.0e-4 or float(b_tilde.min()) < -1.0e-12:
            return
        b_clean = np.maximum(b_tilde, 0.0)
        db = b_clean - b0_j
        l1_dist = float(np.sum(np.abs(db)))
        linf_dist = float(np.max(np.abs(db), initial=0.0))
        pr_diff_base = (
            float(np.max(np.abs(pr_vec - own_pr), initial=0.0))
            if (comove_direct_intensities and source_type == RECIPE_SOURCE_SPATIAL)
            else 0.0
        )
        if l1_dist <= dedup_l1_tol and linf_dist <= dedup_linf_tol and pr_diff_base <= 1.0e-12:
            return
        stats_raw_by_src[source_type] += 1
        is_zl_dead = bool(zl_mask is not None and np.any(b_clean[zl_mask] > 0.0))
        if filter_zero_locked and is_zl_dead:
            stats_zl_skipped += 1
            return
        supp = b_clean > 0.0
        for prev_b, prev_supp, prev_dead, prev_pr in accepted_b:
            if prev_dead != is_zl_dead:
                continue
            if not np.array_equal(supp, prev_supp):
                continue
            if comove_direct_intensities and float(np.max(np.abs(pr_vec - prev_pr), initial=0.0)) > 1.0e-12:
                continue
            diff = np.abs(b_clean - prev_b)
            d_linf = float(np.max(diff, initial=0.0))
            if d_linf <= dedup_linf_tol:
                d_l1 = float(np.sum(diff))
                if d_l1 <= dedup_l1_tol:
                    stats_dedup_drop += 1
                    stats_dedup_max_l1 = max(stats_dedup_max_l1, d_l1)
                    stats_dedup_max_linf = max(stats_dedup_max_linf, d_linf)
                    return
        accepted_b.append((b_clean, supp, is_zl_dead, pr_vec.copy()))
        options.append(PeerRecipeOption(
            col_j=int(col_j),
            act_pos=int(act_pos),
            peer_col=int(peer_col),
            source_label=source_label,
            b_col=b_clean,
            db_col=db,
            recipe_l1_dist=l1_dist,
            pressure_intensities=pr_vec.copy(),
            source_type=source_type,
            option_id=option_id,
            source_year=source_year,
            source_interval=source_interval,
        ))

    # 1. Contemporary cross-regional spatial peers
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
            if filter_zero_locked and zl_mask is not None and bool(np.any(np.maximum(b_tilde, 0.0)[zl_mask] > 0.0)):
                stats_zl_skipped += 1
                continue
            spatial_cands.append((
                float(x0[peer_j]),
                int(peer_j),
                b_tilde,
                np.asarray(pressure_intensities[:, src_p], dtype=np.float64),
            ))
        if max_peers > 0 and len(spatial_cands) > max_peers:
            spatial_cands.sort(key=lambda t: t[0], reverse=True)
            spatial_cands = spatial_cands[:max_peers]
        for _, peer_j, b_tilde, pr_vec in spatial_cands:
            _try_accept(
                source_type=RECIPE_SOURCE_SPATIAL,
                option_id=f"spatial:{peer_j}",
                peer_col=peer_j,
                source_label=str(cell_labels[peer_j]),
                b_tilde=b_tilde,
                pr_vec=pr_vec,
            )

    # 2. Recipient's own observed historical recipes (NO international market-share thresholds!)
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
                pr_vec=own_pr,
                source_year=yr_val,
            )

    # 3. Nonnegative historical continuation recipes from recipient's own annual recipe changes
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
                    xa_v = float(hist_x[i_int, col_j])
                    xb_v = float(hist_x[i_int + 1, col_j])
                    if not (math.isfinite(xa_v) and math.isfinite(xb_v) and xa_v > 1.0e-12 and xb_v > 1.0e-12):
                        continue
                ba = np.asarray(hist_B[i_int, :, col_j], dtype=np.float64)
                bb = np.asarray(hist_B[i_int + 1, :, col_j], dtype=np.float64)
                if not (bool(np.all(np.isfinite(ba))) and bool(np.all(np.isfinite(bb)))):
                    continue
                if float(ba.min()) < -1.0e-12 or float(bb.min()) < -1.0e-12:
                    continue
                ba_nn = np.maximum(ba, 0.0)
                bb_nn = np.maximum(bb, 0.0)
                if peer_mode == "cost_share_conserving":
                    chi_a = float(ba_nn.sum())
                    chi_b = float(bb_nn.sum())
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
                pr_vec=own_pr,
                source_interval=(ya, yb),
            )

    if dedup_stats_out is not None:
        dedup_stats_out["raw_by_source"] = stats_raw_by_src
        dedup_stats_out["dedup_dropped_exact"] = stats_dedup_drop
        dedup_stats_out["dedup_max_l1_diff"] = stats_dedup_max_l1
        dedup_stats_out["dedup_max_linf_diff"] = stats_dedup_max_linf
        dedup_stats_out["zero_locked_skipped"] = stats_zl_skipped

    return options


def _eligible_options_for_model_col(
    model: RcotModelInputs,
    col_j: int,
    *,
    cols_by_prod: Sequence[np.ndarray],
    row_prod: np.ndarray,
    chi_all: np.ndarray,
    x0_prod: np.ndarray,
    peer_mode: str,
    min_peer_output: float,
    min_peer_global_share: float,
    min_nonzero_inputs: int,
    max_peers: int,
    comove_direct_intensities: bool,
    recipe_sources: Sequence[str],
    act_pos: int = 0,
    zero_locked_prod_mask: np.ndarray | None = None,
    filter_zero_locked: bool = False,
    dedup_stats_out: dict[str, Any] | None = None,
) -> list[PeerRecipeOption]:
    """Unified internal entrypoint calling ``eligible_peer_recipes_for_column`` with ``model`` history."""
    pid = int(row_prod[col_j])
    if model.excluded_recipe_prod_mask[pid]:
        return []
    return eligible_peer_recipes_for_column(
        col_j,
        candidate_peer_cols=cols_by_prod[pid],
        B0=model.B0,
        chi_all=chi_all,
        x0=model.x0,
        x0_prod_total=float(x0_prod[pid]),
        cell_labels=model.cell_labels,
        pressure_intensities=model.pressure_intensities,
        peer_mode=peer_mode,
        min_peer_output=min_peer_output,
        min_peer_global_share=min_peer_global_share,
        min_nonzero_inputs=min_nonzero_inputs,
        max_peers=max_peers,
        comove_direct_intensities=comove_direct_intensities,
        act_pos=act_pos,
        recipe_sources=recipe_sources,
        hist_years=model.hist_years,
        hist_B=model.hist_B,
        hist_x=model.hist_x,
        hist_valid_obs=model.hist_valid_obs,
        hist_snapshot_year_mask=model.hist_snapshot_year_mask,
        hist_interval_mask=model.hist_interval_mask,
        hist_db_norm=model.hist_db_norm,
        hist_db_valid=model.hist_db_valid,
        zero_locked_prod_mask=zero_locked_prod_mask,
        filter_zero_locked=filter_zero_locked,
        dedup_stats_out=dedup_stats_out,
    )


def compute_recipe_universe_compatibility_census(
    model: RcotModelInputs,
    env: RcotEnvelope,
    *,
    recipe_sources: Sequence[str] | str = ALL_RECIPE_SOURCES,
    use_directional_recipe_bounds: bool = True,
    peer_mode: str = "cost_share_conserving",
    min_peer_output: float = 100.0,
    min_peer_global_share: float = 0.005,
    min_nonzero_inputs: int = 5,
    max_peers: int = 0,
    comove_direct_intensities: bool = False,
) -> dict[str, object]:
    """Enumerate complete canonical donor universe and report compatibility statistics per source type (R3).

    Distinguishes:
      - provably zero-locked dead recipes (``b_tilde[p] > 0`` where ``B0[p,j] == 0`` and ``h^+[p,j] == 0``);
      - live recipes individually satisfying 1x directional + local magnitude bounds;
      - live recipes whose admissibility depends on partial adoption or optimized mixture.
    """
    sources = normalize_recipe_sources(recipe_sources)
    n = model.x0.size
    p = cast(tuple[int, int], model.R.shape)[0]
    row_prod = model.R.tocsc().indices
    chi_all = np.sum(model.B0, axis=0)
    x0_prod = np.asarray(model.R.dot(model.x0), dtype=np.float64).reshape(-1)
    cols_by_prod = [np.flatnonzero(row_prod == pid) for pid in range(p)]

    has_dir = bool(
        use_directional_recipe_bounds
        and env.recipe_dir_plus is not None
        and env.recipe_dir_minus is not None
        and bool(np.all(model.B0 >= 0.0))
    )
    zl_mat = ((model.B0 <= 0.0) & (env.recipe_dir_plus <= 0.0)) if has_dir and env.recipe_dir_plus is not None else None

    def _empty_bucket() -> dict[str, Any]:
        return {
            "raw_candidates": 0,
            "after_exact_dedup": 0,
            "provably_zero_locked_dead": 0,
            "live_total": 0,
            "live_individually_within_1x_dir": 0,
            "live_partial_or_mixture_dependent": 0,
            "cells_with_any_option": 0,
            "cells_with_any_live_option": 0,
            "cells_with_any_1x_option": 0,
        }

    by_source: dict[str, dict[str, Any]] = {s: _empty_bucket() for s in ALL_RECIPE_SOURCES}
    combined = _empty_bucket()
    dedup_dropped_total = 0
    dedup_max_l1 = 0.0
    dedup_max_linf = 0.0
    live_cell_indices: list[int] = []

    for j in range(n):
        pid = int(row_prod[j])
        if model.excluded_recipe_prod_mask[pid] or model.x0[j] <= 1.0e-12:
            continue
        d_stats: dict[str, Any] = {}
        opts = _eligible_options_for_model_col(
            model, j,
            cols_by_prod=cols_by_prod, row_prod=row_prod, chi_all=chi_all, x0_prod=x0_prod,
            peer_mode=peer_mode, min_peer_output=min_peer_output,
            min_peer_global_share=min_peer_global_share, min_nonzero_inputs=min_nonzero_inputs,
            max_peers=max_peers, comove_direct_intensities=comove_direct_intensities,
            recipe_sources=sources,
            zero_locked_prod_mask=zl_mat[:, j] if zl_mat is not None else None,
            filter_zero_locked=False,
            dedup_stats_out=d_stats,
        )
        dedup_dropped_total += int(d_stats.get("dedup_dropped_exact", 0))
        dedup_max_l1 = max(dedup_max_l1, float(d_stats.get("dedup_max_l1_diff", 0.0)))
        dedup_max_linf = max(dedup_max_linf, float(d_stats.get("dedup_max_linf_diff", 0.0)))
        for s_k, cnt_raw in d_stats.get("raw_by_source", {}).items():
            by_source[s_k]["raw_candidates"] += int(cnt_raw)
            combined["raw_candidates"] += int(cnt_raw)
        if not opts:
            continue

        zl_j = zl_mat[:, j] if zl_mat is not None else None
        hp_j = env.recipe_dir_plus[:, j] if (has_dir and env.recipe_dir_plus is not None) else None
        hm_j = env.recipe_dir_minus[:, j] if (has_dir and env.recipe_dir_minus is not None) else None
        dh_j = float(env.delta_hist[j])

        cell_any_src: set[str] = set()
        cell_live_src: set[str] = set()
        cell_1x_src: set[str] = set()

        for o in opts:
            st = o.source_type
            by_source[st]["after_exact_dedup"] += 1
            combined["after_exact_dedup"] += 1
            cell_any_src.add(st)

            is_dead = bool(zl_j is not None and np.any(o.b_col[zl_j] > 0.0))
            if is_dead:
                by_source[st]["provably_zero_locked_dead"] += 1
                combined["provably_zero_locked_dead"] += 1
            else:
                by_source[st]["live_total"] += 1
                combined["live_total"] += 1
                cell_live_src.add(st)
                within_1x = o.recipe_l1_dist <= dh_j + 1.0e-11
                if within_1x and hp_j is not None and hm_j is not None:
                    within_1x = bool(
                        np.all(o.db_col <= hp_j + 1.0e-11)
                        and np.all(-o.db_col <= hm_j + 1.0e-11)
                    )
                if within_1x:
                    by_source[st]["live_individually_within_1x_dir"] += 1
                    combined["live_individually_within_1x_dir"] += 1
                    cell_1x_src.add(st)
                else:
                    by_source[st]["live_partial_or_mixture_dependent"] += 1
                    combined["live_partial_or_mixture_dependent"] += 1

        if cell_any_src:
            combined["cells_with_any_option"] += 1
            for st in cell_any_src:
                by_source[st]["cells_with_any_option"] += 1
        if cell_live_src:
            combined["cells_with_any_live_option"] += 1
            live_cell_indices.append(j)
            for st in cell_live_src:
                by_source[st]["cells_with_any_live_option"] += 1
        if cell_1x_src:
            combined["cells_with_any_1x_option"] += 1
            for st in cell_1x_src:
                by_source[st]["cells_with_any_1x_option"] += 1

    return {
        "recipe_sources": list(sources),
        "use_directional_recipe_bounds": bool(use_directional_recipe_bounds),
        "peer_mode": str(peer_mode),
        "by_source": by_source,
        "combined": combined,
        "dedup_dropped_exact_total": int(dedup_dropped_total),
        "dedup_max_l1_diff": float(dedup_max_l1),
        "dedup_max_linf_diff": float(dedup_max_linf),
        "live_recipient_cell_count": len(live_cell_indices),
    }


def compute_unbiased_screening_scores(
    *,
    A0: csr_matrix,
    B0: np.ndarray,
    R: csr_matrix,
    x0: np.ndarray,
    excluded_prod_mask: np.ndarray,
    hist_scores_raw: np.ndarray,
    W_scr: np.ndarray,
    min_peer_output: float = 100.0,
    min_peer_global_share: float = 0.005,
    min_nonzero_inputs: int = 5,
    recipe_sources: Sequence[str] | str = (RECIPE_SOURCE_SPATIAL,),
    model: RcotModelInputs | None = None,
    recipe_dir_plus: np.ndarray | None = None,
    peer_mode: str = "cost_share_conserving",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rank all ``N`` columns across target & pressure adjoints with optional zero-lock & multi-source screening (R3)."""
    sources = normalize_recipe_sources(recipe_sources)
    n = x0.size
    p = cast(tuple[int, int], R.shape)[0]
    row_prod = R.tocsc().indices
    chi_all = np.sum(B0, axis=0)
    x0_prod = np.asarray(R.dot(x0), dtype=np.float64).reshape(-1)
    S0_csc, fallback = build_supplier_shares_and_fallback(A0, B0, R, x0)

    m_scr = W_scr.shape[1]
    fb_W = np.zeros((p, m_scr), dtype=np.float64)
    for mp, (fb_r, fb_w) in enumerate(fallback):
        if fb_r.size:
            fb_W[mp, :] = fb_w @ W_scr[fb_r, :]

    cols_by_prod = [np.flatnonzero(row_prod == pid) for pid in range(p)]
    zl_mat = (
        (B0 <= 0.0) & (np.asarray(recipe_dir_plus, dtype=np.float64) <= 0.0)
        if (recipe_dir_plus is not None and bool(np.all(B0 >= 0.0)))
        else None
    )
    peer_raw = np.zeros(n, dtype=np.float64)
    has_live_opt = np.zeros(n, dtype=bool)

    if model is not None:
        # Unified exact multi-source screening using canonical option generator & zero-lock pre-filter
        for j in range(n):
            pid = int(row_prod[j])
            if excluded_prod_mask[pid] or x0[j] <= 1.0e-12 or chi_all[j] < 0.05 or chi_all[j] > 0.995:
                continue
            opts = _eligible_options_for_model_col(
                model, j,
                cols_by_prod=cols_by_prod, row_prod=row_prod, chi_all=chi_all, x0_prod=x0_prod,
                peer_mode=peer_mode, min_peer_output=min_peer_output,
                min_peer_global_share=min_peer_global_share, min_nonzero_inputs=min_nonzero_inputs,
                max_peers=0, comove_direct_intensities=False,
                recipe_sources=sources,
                zero_locked_prod_mask=zl_mat[:, j] if zl_mat is not None else None,
                filter_zero_locked=zl_mat is not None,
            )
            if not opts:
                continue
            has_live_opt[j] = True
            UW = fb_W.copy()
            lp, rp = int(S0_csc.indptr[j]), int(S0_csc.indptr[j + 1])
            if rp > lp:
                s_rows = S0_csc.indices[lp:rp]
                s_vals = S0_csc.data[lp:rp]
                s_prods = row_prod[s_rows]
                UW[np.unique(s_prods), :] = 0.0
                np.add.at(UW, s_prods, s_vals[:, None] * W_scr[s_rows, :])
            dB = np.column_stack([o.db_col for o in opts])
            impacts = np.abs(UW.T @ dB) * float(x0[j])
            peer_raw[j] = float(np.max(impacts, initial=0.0))
    else:
        for pid in range(p):
            if excluded_prod_mask[pid] or x0_prod[pid] <= 0.0:
                continue
            pcols = cols_by_prod[pid]
            min_out = max(float(min_peer_output), float(min_peer_global_share) * float(x0_prod[pid]))
            valid_peers = [
                int(j) for j in pcols.tolist()
                if x0[j] >= min_out
                and 0.05 <= chi_all[j] <= 0.995
                and int(np.count_nonzero(B0[:, j] > 1.0e-12)) >= min_nonzero_inputs
            ]
            if len(valid_peers) < 2:
                continue
            B_peers = B0[:, valid_peers] / chi_all[valid_peers][None, :]
            for j in pcols.tolist():
                if x0[j] <= 1.0e-12 or chi_all[j] < 0.05 or chi_all[j] > 0.995:
                    continue
                dB_all = B_peers * chi_all[j] - B0[:, j : j + 1]
                if zl_mat is not None:
                    zl_j = zl_mat[:, j]
                    live_m = ~np.any(dB_all[zl_j, :] > 0.0, axis=0) if bool(np.any(zl_j)) else np.ones(len(valid_peers), dtype=bool)
                    live_m &= np.array([vp != j for vp in valid_peers], dtype=bool)
                    if not bool(np.any(live_m)):
                        continue
                    dB_use = dB_all[:, live_m]
                else:
                    dB_use = dB_all
                has_live_opt[j] = True
                UW = fb_W.copy()
                lp, rp = int(S0_csc.indptr[j]), int(S0_csc.indptr[j + 1])
                if rp > lp:
                    s_rows = S0_csc.indices[lp:rp]
                    s_vals = S0_csc.data[lp:rp]
                    s_prods = row_prod[s_rows]
                    UW[np.unique(s_prods), :] = 0.0
                    np.add.at(UW, s_prods, s_vals[:, None] * W_scr[s_rows, :])
                impacts = np.abs(UW.T @ dB_use) * float(x0[j])
                peer_raw[j] = float(np.max(impacts, initial=0.0))

    h_pos = np.where(excluded_prod_mask[row_prod], 0.0, np.maximum(hist_scores_raw, 0.0))
    if zl_mat is not None or model is not None:
        h_pos = np.where(has_live_opt, h_pos, 0.0)
    h_norm = h_pos / max(1.0e-12, float(np.max(h_pos, initial=0.0)))
    p_norm = peer_raw / max(1.0e-12, float(np.max(peer_raw, initial=0.0)))
    combined = 0.5 * (h_norm + p_norm)
    return h_norm, p_norm, combined


# ============================================================================
# Active-Column Context Construction & Dynamic Column-Generation Expansion
# ============================================================================


def build_rcot_active_context(
    model: RcotModelInputs,
    *,
    active_cols: np.ndarray,
    W_act: np.ndarray,
    primary_product_mask: np.ndarray,
    peer_mode: str = "cost_share_conserving",
    comove_direct_intensities: bool = False,
    min_peer_output: float = 100.0,
    min_peer_global_share: float = 0.005,
    min_nonzero_inputs: int = 5,
    max_peers: int = 0,
    initial_peers_per_col: int = 0,
    explicit_peer_pairs: Sequence[tuple[int, int | str]] | None = None,
    recipe_sources: Sequence[str] | str = (RECIPE_SOURCE_SPATIAL,),
    recipe_dir_plus: np.ndarray | None = None,
    verify_adjoints: bool = True,
    adjoint_verify_tol: float = 1.0e-9,
) -> RcotActiveContext:
    """Assemble exact L0-reduced active-column operators for ``active_cols``.

    Supports unified recipe sources (``spatial``, ``historical_snapshot``,
    ``historical_continuation``) with canonical source-aware option IDs,
    direction-aware zero-lock seed filtering (when ``recipe_dir_plus`` is provided),
    and once-per-context fail-closed adjoint verification ``(I - A_0^T) W_act = E_J`` (R9).
    """
    sources = normalize_recipe_sources(recipe_sources)
    n = model.x0.size
    p = cast(tuple[int, int], model.R.shape)[0]
    row_prod = model.R.tocsc().indices
    chi_all = np.sum(model.B0, axis=0)
    x0_prod = np.asarray(model.R.dot(model.x0), dtype=np.float64).reshape(-1)
    S0_csc, fallback = build_supplier_shares_and_fallback(model.A0, model.B0, model.R, model.x0)

    act_cols = np.asarray(active_cols, dtype=np.int64).reshape(-1)
    k = act_cols.size
    W_act_c = np.asarray(W_act, dtype=np.float64).copy()
    if W_act_c.ndim == 1 and k == 0:
        W_act_c = np.zeros((n, 0), dtype=np.float64)
    w_act_res = (
        verify_adjoint_matrix_residuals(
            model.A0, W_act_c, col_indices=act_cols, tol=adjoint_verify_tol, label="W_act",
        )
        if verify_adjoints
        else 0.0
    )

    cols_by_prod = [np.flatnonzero(row_prod == pid) for pid in range(p)]
    zl_mat = (
        (model.B0 <= 0.0) & (np.asarray(recipe_dir_plus, dtype=np.float64) <= 0.0)
        if (recipe_dir_plus is not None and bool(np.all(model.B0 >= 0.0)))
        else None
    )

    explicit_by_col: dict[int, set[str]] | None = None
    if explicit_peer_pairs is not None:
        explicit_by_col = {}
        for cj_p, opt_ref in explicit_peer_pairs:
            explicit_by_col.setdefault(int(cj_p), set()).add(normalize_option_id(opt_ref))

    U_mats: list[csr_matrix] = []
    peers_by_act: list[tuple[PeerRecipeOption, ...]] = []
    flat_peers: list[PeerRecipeOption] = []
    peer_cache: dict[int, tuple[PeerRecipeOption, ...]] = {}
    for a_pos, col_j in enumerate(act_cols.tolist()):
        U_mats.append(build_column_lift_operator(col_j, S0_csc, fallback, row_prod, n, p))
        full_opts = _eligible_options_for_model_col(
            model, col_j,
            cols_by_prod=cols_by_prod, row_prod=row_prod, chi_all=chi_all, x0_prod=x0_prod,
            peer_mode=peer_mode, min_peer_output=min_peer_output,
            min_peer_global_share=min_peer_global_share, min_nonzero_inputs=min_nonzero_inputs,
            max_peers=max_peers, comove_direct_intensities=comove_direct_intensities,
            recipe_sources=sources, act_pos=a_pos,
            zero_locked_prod_mask=zl_mat[:, col_j] if zl_mat is not None else None,
            filter_zero_locked=False,
        )
        peer_cache[int(col_j)] = tuple(full_opts)
        if explicit_by_col is not None:
            allowed_ids = explicit_by_col.get(int(col_j), set())
            opts = [o for o in full_opts if o.option_id in allowed_ids]
        elif initial_peers_per_col > 0:
            if zl_mat is not None:
                zl_j = zl_mat[:, col_j]
                cand_seed = [o for o in full_opts if not bool(np.any(o.b_col[zl_j] > 0.0))]
            else:
                cand_seed = list(full_opts)
            # Balanced per-source seeding: up to initial_peers_per_col live options per requested source
            opts = []
            for src_t in sources:
                src_opts = [o for o in cand_seed if o.source_type == src_t]
                if len(src_opts) > initial_peers_per_col:
                    if src_t == RECIPE_SOURCE_SPATIAL:
                        src_opts.sort(key=lambda o: float(model.x0[o.peer_col]), reverse=True)
                    else:
                        src_opts.sort(key=lambda o: float(o.recipe_l1_dist), reverse=True)
                    src_opts = src_opts[:initial_peers_per_col]
                opts.extend(src_opts)
        else:
            if zl_mat is not None:
                zl_j = zl_mat[:, col_j]
                opts = [o for o in full_opts if not bool(np.any(o.b_col[zl_j] > 0.0))]
            else:
                opts = full_opts
        peers_by_act.append(tuple(opts))
        flat_peers.extend(opts)

    m_peer = len(flat_peers)
    n_pr = model.pressure_intensities.shape[0]
    n_fr = model.W_frozen.shape[1]

    M_act_xi = np.zeros((k, m_peer), dtype=np.float64)
    M_press_xi = np.zeros((n_pr, m_peer), dtype=np.float64)
    M_frozen_xi = np.zeros((n_fr, m_peer), dtype=np.float64)

    W_act_T = W_act_c.T
    W_pr_T = model.W_pressures.T
    W_fr_T = model.W_frozen.T

    cursor = 0
    for a_pos, opts_t in enumerate(peers_by_act):
        if not opts_t:
            continue
        cnt = len(opts_t)
        dB = np.column_stack([o.db_col for o in opts_t])
        U_j = U_mats[a_pos]
        M_act_xi[:, cursor : cursor + cnt] = (W_act_T @ U_j) @ dB
        M_press_xi[:, cursor : cursor + cnt] = (W_pr_T @ U_j) @ dB
        if n_fr > 0:
            M_frozen_xi[:, cursor : cursor + cnt] = (W_fr_T @ U_j) @ dB
        if comove_direct_intensities:
            cj = int(act_cols[a_pos])
            base_pr = model.pressure_intensities[:, cj]
            for i_o, opt in enumerate(opts_t):
                if opt.source_type == RECIPE_SOURCE_SPATIAL:
                    M_press_xi[:, cursor + i_o] += opt.pressure_intensities - base_pr
        cursor += cnt

    p_mask = np.asarray(primary_product_mask, dtype=bool)
    p_idx = np.flatnonzero(p_mask)
    s_idx = np.flatnonzero(~p_mask)
    D_p = model.D_fin[:, p_idx]
    D_s = model.D_fin[:, s_idx]

    M_act_p = np.asarray(W_act_T @ D_p, dtype=np.float64) if k > 0 else np.zeros((0, p_idx.size), dtype=np.float64)
    M_press_p = np.asarray(W_pr_T @ D_p, dtype=np.float64)
    M_frozen_p = np.asarray(W_fr_T @ D_p, dtype=np.float64) if n_fr > 0 else np.zeros((0, p_idx.size))

    M_act_s = np.asarray(W_act_T @ D_s, dtype=np.float64) if k > 0 else np.zeros((0, s_idx.size), dtype=np.float64)
    M_press_s = np.asarray(W_pr_T @ D_s, dtype=np.float64)
    M_frozen_s = np.asarray(W_fr_T @ D_s, dtype=np.float64) if n_fr > 0 else np.zeros((0, s_idx.size))

    return RcotActiveContext(
        active_cols=act_cols,
        peer_mode=peer_mode,
        comove_direct_intensities=comove_direct_intensities,
        primary_product_mask=p_mask,
        W_act=W_act_c,
        U_lift_mats=U_mats,
        peers_by_act=peers_by_act,
        flat_peers=flat_peers,
        M_act_xi=M_act_xi,
        M_press_xi=M_press_xi,
        M_frozen_xi=M_frozen_xi,
        M_act_p=M_act_p,
        M_press_p=M_press_p,
        M_frozen_p=M_frozen_p,
        M_act_s=M_act_s,
        M_press_s=M_press_s,
        M_frozen_s=M_frozen_s,
        rec_dists=np.array([o.recipe_l1_dist for o in flat_peers], dtype=np.float64),
        peer_act_idx=np.array([o.act_pos for o in flat_peers], dtype=np.int64),
        S0_csc=S0_csc,
        fallback_shares=fallback,
        min_peer_output=float(min_peer_output),
        min_peer_global_share=float(min_peer_global_share),
        min_nonzero_inputs=int(min_nonzero_inputs),
        max_peers=int(max_peers),
        recipe_sources=sources,
        W_act_max_residual=w_act_res,
        _peer_cache=peer_cache,
    )


def _group_flat_peers_by_apos(flat_peers: Sequence[PeerRecipeOption]) -> dict[int, list[tuple[int, PeerRecipeOption]]]:
    """Group ``(flat_idx, PeerRecipeOption)`` by ``act_pos`` without assuming contiguous ordering."""
    grouped: dict[int, list[tuple[int, PeerRecipeOption]]] = {}
    for idx_o, opt in enumerate(flat_peers):
        grouped.setdefault(int(opt.act_pos), []).append((idx_o, opt))
    return grouped


def expand_rcot_active_context(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    new_cols: Sequence[int],
    *,
    workers: int = 8,
) -> RcotActiveContext:
    """Incrementally append newly priced columns (with all their eligible options) without rebuilding existing blocks."""
    existing = {int(c) for c in ctx.active_cols.tolist()}
    add_list: list[int] = []
    for c in new_cols:
        ci = int(c)
        if ci not in existing:
            existing.add(ci)
            add_list.append(ci)
    if not add_list:
        return ctx

    n = model.x0.size
    p = cast(tuple[int, int], model.R.shape)[0]
    k_old = ctx.active_cols.size
    k_add = len(add_list)
    k_new = k_old + k_add
    m_old = len(ctx.flat_peers)

    E_new = np.zeros((n, k_add), dtype=np.float64)
    for i, cj in enumerate(add_list):
        E_new[cj, i] = 1.0
    W_new = solve_adjoint_leontief_parallel(model.A0, E_new, workers=workers)
    all_cols = np.concatenate([ctx.active_cols, np.asarray(add_list, dtype=np.int64)])
    W_all = np.hstack([ctx.W_act, W_new]) if k_old > 0 else W_new

    row_prod = model.R.tocsc().indices
    chi_all = np.sum(model.B0, axis=0)
    x0_prod = np.asarray(model.R.dot(model.x0), dtype=np.float64).reshape(-1)
    cols_by_prod = [np.flatnonzero(row_prod == pid) for pid in range(p)]

    U_mats = list(ctx.U_lift_mats)
    peers_by_act = list(ctx.peers_by_act)
    flat_peers = list(ctx.flat_peers)
    new_peers_by_pos: list[tuple[PeerRecipeOption, ...]] = []
    new_flat_peers: list[PeerRecipeOption] = []
    peer_cache = dict(ctx._peer_cache)

    for rel_i, col_j in enumerate(add_list):
        a_pos = k_old + rel_i
        U_mats.append(
            build_column_lift_operator(col_j, ctx.S0_csc, ctx.fallback_shares, row_prod, n, p)
        )
        if col_j in peer_cache:
            opts = [replace(o, act_pos=a_pos) for o in peer_cache[col_j]]
        else:
            opts = _eligible_options_for_model_col(
                model, col_j,
                cols_by_prod=cols_by_prod, row_prod=row_prod, chi_all=chi_all, x0_prod=x0_prod,
                peer_mode=ctx.peer_mode, min_peer_output=ctx.min_peer_output,
                min_peer_global_share=ctx.min_peer_global_share,
                min_nonzero_inputs=ctx.min_nonzero_inputs, max_peers=ctx.max_peers,
                comove_direct_intensities=ctx.comove_direct_intensities,
                recipe_sources=ctx.recipe_sources, act_pos=a_pos,
            )
            peer_cache[col_j] = tuple(opts)
        opts_t = tuple(opts)
        peers_by_act.append(opts_t)
        new_peers_by_pos.append(opts_t)
        flat_peers.extend(opts_t)
        new_flat_peers.extend(opts_t)

    m_add = len(new_flat_peers)
    m_new = m_old + m_add
    n_pr = model.pressure_intensities.shape[0]
    n_fr = model.W_frozen.shape[1]

    M_act_xi = np.zeros((k_new, m_new), dtype=np.float64)
    if k_old > 0 and m_old > 0:
        M_act_xi[:k_old, :m_old] = ctx.M_act_xi

    # Bottom-left block: project ONLY newly added rows (W_new.T) onto existing peers (safe for non-contiguous order)
    W_new_T = W_new.T
    if m_old > 0:
        for a_pos, items in _group_flat_peers_by_apos(ctx.flat_peers).items():
            idxs = [it[0] for it in items]
            dB = np.column_stack([it[1].db_col for it in items])
            M_act_xi[k_old:, idxs] = (W_new_T @ U_mats[a_pos]) @ dB

    # Right columns: project ALL rows (W_all.T), pressures, and frozen rows onto ONLY new peers
    M_press_xi = np.zeros((n_pr, m_new), dtype=np.float64)
    M_frozen_xi = np.zeros((n_fr, m_new), dtype=np.float64)
    if m_old > 0:
        M_press_xi[:, :m_old] = ctx.M_press_xi
        if n_fr > 0:
            M_frozen_xi[:, :m_old] = ctx.M_frozen_xi

    if m_add > 0:
        W_all_T = W_all.T
        W_pr_T = model.W_pressures.T
        W_fr_T = model.W_frozen.T
        cursor = m_old
        for rel_i, opts_t in enumerate(new_peers_by_pos):
            if not opts_t:
                continue
            a_pos = k_old + rel_i
            cnt = len(opts_t)
            dB = np.column_stack([o.db_col for o in opts_t])
            U_j = U_mats[a_pos]
            M_act_xi[:, cursor : cursor + cnt] = (W_all_T @ U_j) @ dB
            M_press_xi[:, cursor : cursor + cnt] = (W_pr_T @ U_j) @ dB
            if n_fr > 0:
                M_frozen_xi[:, cursor : cursor + cnt] = (W_fr_T @ U_j) @ dB
            if ctx.comove_direct_intensities:
                cj = int(all_cols[a_pos])
                base_pr = model.pressure_intensities[:, cj]
                for i_o, opt in enumerate(opts_t):
                    if opt.source_type == RECIPE_SOURCE_SPATIAL:
                        M_press_xi[:, cursor + i_o] += opt.pressure_intensities - base_pr
            cursor += cnt

    p_idx = np.flatnonzero(ctx.primary_product_mask)
    s_idx = np.flatnonzero(~ctx.primary_product_mask)
    M_act_p_add = np.asarray(W_new_T @ model.D_fin[:, p_idx], dtype=np.float64)
    M_act_s_add = np.asarray(W_new_T @ model.D_fin[:, s_idx], dtype=np.float64)
    M_act_p = np.vstack([ctx.M_act_p, M_act_p_add]) if k_old > 0 else M_act_p_add
    M_act_s = np.vstack([ctx.M_act_s, M_act_s_add]) if k_old > 0 else M_act_s_add

    rec_dists_add = np.array([o.recipe_l1_dist for o in new_flat_peers], dtype=np.float64)
    peer_act_add = np.array([o.act_pos for o in new_flat_peers], dtype=np.int64)
    rec_dists = np.concatenate([ctx.rec_dists, rec_dists_add]) if m_old > 0 else rec_dists_add
    peer_act_idx = np.concatenate([ctx.peer_act_idx, peer_act_add]) if m_old > 0 else peer_act_add

    return RcotActiveContext(
        active_cols=all_cols,
        peer_mode=ctx.peer_mode,
        comove_direct_intensities=ctx.comove_direct_intensities,
        primary_product_mask=ctx.primary_product_mask,
        W_act=W_all,
        U_lift_mats=U_mats,
        peers_by_act=peers_by_act,
        flat_peers=flat_peers,
        M_act_xi=M_act_xi,
        M_press_xi=M_press_xi,
        M_frozen_xi=M_frozen_xi,
        M_act_p=M_act_p,
        M_press_p=ctx.M_press_p,
        M_frozen_p=ctx.M_frozen_p,
        M_act_s=M_act_s,
        M_press_s=ctx.M_press_s,
        M_frozen_s=ctx.M_frozen_s,
        rec_dists=rec_dists,
        peer_act_idx=peer_act_idx,
        S0_csc=ctx.S0_csc,
        fallback_shares=ctx.fallback_shares,
        min_peer_output=ctx.min_peer_output,
        min_peer_global_share=ctx.min_peer_global_share,
        min_nonzero_inputs=ctx.min_nonzero_inputs,
        max_peers=ctx.max_peers,
        recipe_sources=ctx.recipe_sources,
        W_act_max_residual=ctx.W_act_max_residual,
        _proj_cache={},
        _peer_cache=peer_cache,
        _peer_mat_cache=dict(ctx._peer_mat_cache),
    )


def expand_rcot_active_peers(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    new_peer_pairs: Sequence[tuple[int, int | str]],
    *,
    workers: int = 8,
) -> RcotActiveContext:
    """Incrementally append individual ``(col_j, option_id)`` recipe options (Dantzig-Wolfe peer CG).

    Accepts canonical ``(col_j, option_id_str)`` tuples across all three recipe sources
    (and legacy ``(col_j, peer_col_int)`` tuples normalized to ``"spatial:{peer_col}"``).
    Adding an omitted option for an already-active column ``col_j`` adds ZERO new
    ``x_act_def`` rows and ONLY one new column in ``M_act_xi``.
    """
    existing_keys = {(int(o.col_j), str(o.option_id)) for o in ctx.flat_peers}
    dedup_pairs: list[tuple[int, str]] = []
    for cj_raw, opt_ref in new_peer_pairs:
        key = (int(cj_raw), normalize_option_id(opt_ref))
        if key not in existing_keys:
            existing_keys.add(key)
            dedup_pairs.append(key)
    if not dedup_pairs:
        return ctx

    n = model.x0.size
    p = cast(tuple[int, int], model.R.shape)[0]
    row_prod = model.R.tocsc().indices
    chi_all = np.sum(model.B0, axis=0)
    x0_prod = np.asarray(model.R.dot(model.x0), dtype=np.float64).reshape(-1)
    cols_by_prod = [np.flatnonzero(row_prod == pid) for pid in range(p)]

    col_to_apos: dict[int, int] = {int(c): i for i, c in enumerate(ctx.active_cols.tolist())}
    k_old = ctx.active_cols.size
    m_old = len(ctx.flat_peers)

    peer_cache = dict(ctx._peer_cache)
    # Resolve requested options against canonical eligible option lists first so we never add empty columns
    resolved_opts: list[tuple[int, PeerRecipeOption]] = []
    for cj, opt_id in dedup_pairs:
        pid = int(row_prod[cj])
        if model.excluded_recipe_prod_mask[pid]:
            continue
        opts_j = peer_cache.get(cj)
        if opts_j is None:
            opts_list = _eligible_options_for_model_col(
                model, cj,
                cols_by_prod=cols_by_prod, row_prod=row_prod, chi_all=chi_all, x0_prod=x0_prod,
                peer_mode=ctx.peer_mode, min_peer_output=ctx.min_peer_output,
                min_peer_global_share=ctx.min_peer_global_share,
                min_nonzero_inputs=ctx.min_nonzero_inputs, max_peers=ctx.max_peers,
                comove_direct_intensities=ctx.comove_direct_intensities,
                recipe_sources=ctx.recipe_sources,
            )
            opts_j = tuple(opts_list)
            peer_cache[cj] = opts_j
        match = next((o for o in opts_j if o.option_id == opt_id), None)
        if match is not None:
            resolved_opts.append((cj, match))

    if not resolved_opts:
        return ctx

    add_cols: list[int] = []
    U_mats = list(ctx.U_lift_mats)
    peers_by_act_lists: list[list[PeerRecipeOption]] = [list(t) for t in ctx.peers_by_act]
    for cj, _ in resolved_opts:
        if cj not in col_to_apos:
            col_to_apos[cj] = k_old + len(add_cols)
            add_cols.append(cj)
            U_mats.append(
                build_column_lift_operator(cj, ctx.S0_csc, ctx.fallback_shares, row_prod, n, p)
            )
            peers_by_act_lists.append([])

    k_add = len(add_cols)
    k_new = k_old + k_add
    if k_add > 0:
        E_new = np.zeros((n, k_add), dtype=np.float64)
        for i, cj in enumerate(add_cols):
            E_new[cj, i] = 1.0
        W_new = solve_adjoint_leontief_parallel(model.A0, E_new, workers=workers)
        all_cols = np.concatenate([ctx.active_cols, np.asarray(add_cols, dtype=np.int64)])
        W_all = np.hstack([ctx.W_act, W_new]) if k_old > 0 else W_new
    else:
        W_new = np.zeros((n, 0), dtype=np.float64)
        all_cols = ctx.active_cols.copy()
        W_all = ctx.W_act

    new_flat_peers: list[PeerRecipeOption] = []
    for cj, opt in resolved_opts:
        a_pos = col_to_apos[cj]
        opt_bound = replace(opt, act_pos=a_pos)
        peers_by_act_lists[a_pos].append(opt_bound)
        new_flat_peers.append(opt_bound)

    flat_peers = list(ctx.flat_peers) + new_flat_peers
    peers_by_act = [tuple(lst) for lst in peers_by_act_lists]
    m_add = len(new_flat_peers)
    m_new = m_old + m_add
    n_pr = model.pressure_intensities.shape[0]
    n_fr = model.W_frozen.shape[1]

    M_act_xi = np.zeros((k_new, m_new), dtype=np.float64)
    if k_old > 0 and m_old > 0:
        M_act_xi[:k_old, :m_old] = ctx.M_act_xi

    if k_add > 0 and m_old > 0:
        W_new_T = W_new.T
        for a_pos, items in _group_flat_peers_by_apos(ctx.flat_peers).items():
            idxs = [it[0] for it in items]
            dB = np.column_stack([it[1].db_col for it in items])
            M_act_xi[k_old:, idxs] = (W_new_T @ U_mats[a_pos]) @ dB

    M_press_xi = np.zeros((n_pr, m_new), dtype=np.float64)
    M_frozen_xi = np.zeros((n_fr, m_new), dtype=np.float64)
    if m_old > 0:
        M_press_xi[:, :m_old] = ctx.M_press_xi
        if n_fr > 0:
            M_frozen_xi[:, :m_old] = ctx.M_frozen_xi

    W_all_T = W_all.T
    W_pr_T = model.W_pressures.T
    W_fr_T = model.W_frozen.T
    for a_pos, items in _group_flat_peers_by_apos(new_flat_peers).items():
        idxs = [m_old + it[0] for it in items]
        dB = np.column_stack([it[1].db_col for it in items])
        U_j = U_mats[a_pos]
        M_act_xi[:, idxs] = (W_all_T @ U_j) @ dB
        M_press_xi[:, idxs] = (W_pr_T @ U_j) @ dB
        if n_fr > 0:
            M_frozen_xi[:, idxs] = (W_fr_T @ U_j) @ dB
        if ctx.comove_direct_intensities:
            cj = int(all_cols[a_pos])
            base_pr = model.pressure_intensities[:, cj]
            for gi, opt in zip(idxs, (it[1] for it in items), strict=True):
                if opt.source_type == RECIPE_SOURCE_SPATIAL:
                    M_press_xi[:, gi] += opt.pressure_intensities - base_pr

    if k_add > 0:
        p_idx = np.flatnonzero(ctx.primary_product_mask)
        s_idx = np.flatnonzero(~ctx.primary_product_mask)
        M_act_p_add = np.asarray(W_new.T @ model.D_fin[:, p_idx], dtype=np.float64)
        M_act_s_add = np.asarray(W_new.T @ model.D_fin[:, s_idx], dtype=np.float64)
        M_act_p = np.vstack([ctx.M_act_p, M_act_p_add]) if k_old > 0 else M_act_p_add
        M_act_s = np.vstack([ctx.M_act_s, M_act_s_add]) if k_old > 0 else M_act_s_add
    else:
        M_act_p = ctx.M_act_p
        M_act_s = ctx.M_act_s

    rec_dists_add = np.array([o.recipe_l1_dist for o in new_flat_peers], dtype=np.float64)
    peer_act_add = np.array([o.act_pos for o in new_flat_peers], dtype=np.int64)
    rec_dists = np.concatenate([ctx.rec_dists, rec_dists_add]) if m_old > 0 else rec_dists_add
    peer_act_idx = np.concatenate([ctx.peer_act_idx, peer_act_add]) if m_old > 0 else peer_act_add

    return RcotActiveContext(
        active_cols=all_cols,
        peer_mode=ctx.peer_mode,
        comove_direct_intensities=ctx.comove_direct_intensities,
        primary_product_mask=ctx.primary_product_mask,
        W_act=W_all,
        U_lift_mats=U_mats,
        peers_by_act=peers_by_act,
        flat_peers=flat_peers,
        M_act_xi=M_act_xi,
        M_press_xi=M_press_xi,
        M_frozen_xi=M_frozen_xi,
        M_act_p=M_act_p,
        M_press_p=ctx.M_press_p,
        M_frozen_p=ctx.M_frozen_p,
        M_act_s=M_act_s,
        M_press_s=ctx.M_press_s,
        M_frozen_s=ctx.M_frozen_s,
        rec_dists=rec_dists,
        peer_act_idx=peer_act_idx,
        S0_csc=ctx.S0_csc,
        fallback_shares=ctx.fallback_shares,
        min_peer_output=ctx.min_peer_output,
        min_peer_global_share=ctx.min_peer_global_share,
        min_nonzero_inputs=ctx.min_nonzero_inputs,
        max_peers=ctx.max_peers,
        recipe_sources=ctx.recipe_sources,
        W_act_max_residual=ctx.W_act_max_residual,
        _proj_cache={},
        _peer_cache=peer_cache,
        _peer_mat_cache=dict(ctx._peer_mat_cache),
    )


def _project_matrix_on_context(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    W_rows: np.ndarray,
    *,
    use_rec: bool,
) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """Project adjoint rows ``W_rows (N, m)`` onto ``(xi, dF_primary, dF_secondary)`` with caching."""
    W_arr = np.ascontiguousarray(W_rows, dtype=np.float64)
    w_sig = hashlib.blake2b(W_arr.view(np.uint8), digest_size=16).digest()
    cache_key = (w_sig, W_arr.shape, int(ctx.active_cols.size), len(ctx.flat_peers), bool(use_rec))
    cached = ctx._proj_cache.get(cache_key)
    if cached is not None:
        return cached

    W_T = W_arr.T  # (m, N)
    p_idx = np.flatnonzero(ctx.primary_product_mask)
    s_idx = np.flatnonzero(~ctx.primary_product_mask)
    M_p = np.asarray(W_T @ model.D_fin[:, p_idx], dtype=np.float64)
    M_s = np.asarray(W_T @ model.D_fin[:, s_idx], dtype=np.float64)
    if not use_rec:
        out = (None, M_p, M_s)
        ctx._proj_cache[cache_key] = out
        return out
    m_rows = W_arr.shape[1]
    m_peer = len(ctx.flat_peers)
    M_xi = np.zeros((m_rows, m_peer), dtype=np.float64)
    for a_pos, items in _group_flat_peers_by_apos(ctx.flat_peers).items():
        idxs = [it[0] for it in items]
        dB = np.column_stack([it[1].db_col for it in items])
        M_xi[:, idxs] = (W_T @ ctx.U_lift_mats[a_pos]) @ dB
    out = (M_xi, M_p, M_s)
    ctx._proj_cache[cache_key] = out
    return out


# ============================================================================
# Exact Full-Dimension Reconstruction & Fail-Closed Validation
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
    """Reconstruct exact sparse ``(A_1, x_1, y_1)`` over all ``N`` cells and certify productivity."""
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
            lifted = np.asarray(ctx.U_lift_mats[a_pos].dot(db_sum), dtype=np.float64).reshape(-1)
            delta_Ax_from_xi += lifted

    # P0.7 & P0.9: Direct activity-form Delta-x solve (avoids x1 - x0 cancellation and checks convergence!)
    dq_activity = dy_fin + delta_Ax_from_xi
    dx_activity, l0_act_ok, _ = solve_leontief_sparse(model.A0, dq_activity, transpose=False, tol=1.0e-11)
    l0_act_ok = bool(l0_act_ok and np.all(np.isfinite(dx_activity)))
    x1_l0 = model.x0 + dx_activity

    max_mod_colsum = 0.0
    max_b1_clip = 0.0
    modified_b1: dict[int, tuple[int, np.ndarray]] = {}
    col_updates: dict[int, np.ndarray] = {}
    if col_db_weighted and l0_act_ok:
        for a_pos, db_sum in col_db_weighted.items():
            cj = int(ctx.active_cols[a_pos])
            xj = float(x1_l0[cj])
            if xj <= 1.0e-12:
                continue
            b1_raw = model.B0[:, cj] + db_sum / xj
            neg_clip = float(max(0.0, -float(np.min(b1_raw, initial=0.0))))
            max_b1_clip = max(max_b1_clip, neg_clip)
            b1_j = np.maximum(0.0, b1_raw)
            col_vec = np.asarray(ctx.U_lift_mats[a_pos].dot(b1_j), dtype=np.float64).reshape(-1)
            col_updates[cj] = col_vec
            max_mod_colsum = max(max_mod_colsum, float(col_vec.sum()))
            modified_b1[a_pos] = (cj, b1_j)

    if col_updates:
        A0_csc_use = _cached_csc(model.A0) if A0_csc is None else A0_csc
        A1_csc_ro, A1 = replace_csc_columns_fast(A0_csc_use, col_updates)
        # Incremental exact B1 update on modified columns only (identical to R @ A1, ~500x faster on 9800x9800)
        B1 = model.B0.copy()
        for cj, col_vec in col_updates.items():
            B1[:, cj] = np.asarray(model.R.dot(col_vec), dtype=np.float64).reshape(-1)
        z_cw_guess, _, _ = _cached_z_cw(model.A0)
        xz_mat, lin_ok, neumann_ok = solve_leontief_sparse(
            A1,
            np.column_stack([y1, np.ones(n, dtype=np.float64)]),
            transpose=False,
            tol=1.0e-11,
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
            model.A0, y1, transpose=False, tol=1.0e-11, x0_guess=x1_l0 if l0_act_ok else model.x0,
        )
        _, prod_ok, rho_cw = _cached_z_cw(model.A0)
        A1_x1 = np.asarray(model.A0.dot(x1), dtype=np.float64).reshape(-1)
    lin_ok = bool(lin_ok and l0_act_ok)
    act_vs_recon_x1_diff = float(np.max(np.abs(x1_l0 - x1), initial=0.0)) if (l0_act_ok and np.all(np.isfinite(x1))) else math.inf
    bal_err = float(np.max(np.abs(x1 - A1_x1 - y1), initial=0.0))
    # Use direct activity-form dx where l0_act_ok is verified and consistent; else x1 - x0 (always cross-checked!)
    dx = dx_activity if (l0_act_ok and math.isfinite(act_vs_recon_x1_diff)) else (x1 - model.x0)

    # Independent audit identities:
    # 1. R(y_1 - y_0) == dF_all
    fd_agg_err = float(
        np.max(np.abs(np.asarray(model.R.dot(y1 - model.y0_bal), dtype=np.float64).reshape(-1) - dF_all), initial=0.0)
    )
    # 2. A_1 x_1 == A_0 x_1 + sum_{j,o} (U_j db_{j,o}) xi_{j,o}
    if col_updates or col_db_weighted:
        A0_x1_plus_xi = np.asarray(model.A0.dot(x1), dtype=np.float64).reshape(-1) + delta_Ax_from_xi
        rec_bal_err = float(np.max(np.abs(A1_x1 - A0_x1_plus_xi), initial=0.0))
    else:
        rec_bal_err = 0.0
    # 3. Fixed supplier-share lift consistency on every modified column: R A_1[:,j] == b_{1,j} and A_1[:,j] == U_j b_{1,j}
    sup_lift_err = 0.0
    if modified_b1 and A1_csc_ro is not None:
        for a_pos, (cj, b1_j) in modified_b1.items():
            col_actual = A1_csc_ro[:, cj].toarray().reshape(-1)
            col_expected = col_updates[cj]
            b_actual = B1[:, cj]
            sup_lift_err = max(
                sup_lift_err,
                float(np.max(np.abs(col_actual - col_expected), initial=0.0)),
                float(np.max(np.abs(b_actual - b1_j), initial=0.0)),
            )

    pr_1 = model.pressure_intensities.copy()
    if ctx.comove_direct_intensities and xi_opt.size > 0 and ctx.flat_peers:
        for o_i, opt in enumerate(ctx.flat_peers):
            if opt.source_type != RECIPE_SOURCE_SPATIAL:
                continue
            xv = float(xi_opt[o_i])
            if xv <= 1.0e-15:
                continue
            cj = opt.col_j
            xj = float(x1[cj])
            if xj <= 1.0e-12:
                continue
            sh = xv / xj
            pr_1[:, cj] += sh * (opt.pressure_intensities - model.pressure_intensities[:, cj])
        delta_pr = pr_1 @ x1 - model.pressure_intensities @ model.x0
    else:
        delta_pr = model.pressure_intensities @ dx

    va0 = float(np.sum(model.y0_bal))
    va_frac = float(np.sum(y1 - model.y0_bal)) / va0 if abs(va0) > 1.0e-12 else 0.0
    col_sums_A1 = np.asarray(A1.sum(axis=0), dtype=np.float64).reshape(-1)
    va1_from_col = float(np.dot(1.0 - col_sums_A1, x1))
    va_col_err = abs(va1_from_col - float(np.sum(y1)))

    def _safe_ratio(num: float, den: float, zero_tol: float = 1.0e-12) -> float:
        if num <= zero_tol:
            return 0.0
        return (num / den) if den > 0.0 else math.inf

    rec_num = float(np.dot(ctx.rec_dists, xi_opt)) if xi_opt.size > 0 else 0.0
    lam_rec = _safe_ratio(rec_num, float(env.H_rec_all))

    p_ratios = np.zeros(p_idx.size, dtype=np.float64)
    for k_p, pid in enumerate(p_idx.tolist()):
        vp = float(dF_primary[k_p])
        if vp > 1.0e-12:
            p_ratios[k_p] = _safe_ratio(vp, float(env.F_plus[pid]))
        elif vp < -1.0e-12:
            p_ratios[k_p] = _safe_ratio(-vp, float(env.F_minus[pid]))
    lam_p_cell = float(np.max(p_ratios, initial=0.0))
    bind_k = int(np.argmax(np.where(np.isfinite(p_ratios), p_ratios, 1.0e30))) if p_ratios.size else 0
    bind_pid = int(p_idx[bind_k]) if (p_ratios.size and lam_p_cell > 0.0) else -1
    lam_p_agg = _safe_ratio(float(np.sum(np.abs(dF_primary))), float(env.H_F_primary))
    lam_p_real = max(lam_p_cell, lam_p_agg)

    s_ratios = np.zeros(s_idx.size, dtype=np.float64)
    for k_s, pid in enumerate(s_idx.tolist()):
        vs = float(dF_secondary[k_s])
        if vs > 1.0e-12:
            s_ratios[k_s] = _safe_ratio(vs, float(env.F_plus[pid]))
        elif vs < -1.0e-12:
            s_ratios[k_s] = _safe_ratio(-vs, float(env.F_minus[pid]))
    lam_s_cell = float(np.max(s_ratios, initial=0.0))
    lam_s_agg = _safe_ratio(float(np.sum(np.abs(dF_secondary))), float(env.H_F_secondary))
    lam_s_real = max(lam_s_cell, lam_s_agg)

    # Common demand stretch D(f) over individual directional ratios and all three groups (S, N_s, all)
    all_ratios = np.zeros(p, dtype=np.float64)
    all_ratios[p_idx] = p_ratios
    all_ratios[s_idx] = s_ratios
    common_cell_max = float(np.max(all_ratios, initial=0.0))
    bind_all_pid = int(np.argmax(np.where(np.isfinite(all_ratios), all_ratios, 1.0e30))) if (p > 0 and common_cell_max > 0.0) else -1
    if env.H_F_all is not None:
        all_agg_ratio = _safe_ratio(float(np.sum(np.abs(dF_all))), float(env.H_F_all))
    else:
        all_agg_ratio = math.nan
    comp_candidates: list[tuple[str, float]] = [
        ("product_directional", common_cell_max),
        ("strict_aggregate", lam_p_agg),
        ("nonstrict_aggregate", lam_s_agg),
    ]
    if env.H_F_all is not None:
        comp_candidates.append(("all_aggregate", all_agg_ratio))
    common_stretch = max(val for _, val in comp_candidates)
    binding_comp = max(comp_candidates, key=lambda item: (item[1] if math.isfinite(item[1]) else 1.0e300))[0] if common_stretch > 0.0 else "zero"

    y0_nn = model.y0_bal >= -1.0e-9
    min_y1_nn = float(np.min(y1[y0_nn])) if y0_nn.any() else 0.0
    y0_neg = ~y0_nn
    max_y1_worsen = float(np.max(np.maximum(0.0, model.y0_bal[y0_neg] - y1[y0_neg]))) if y0_neg.any() else 0.0
    if model.y0_adj_pos is not None:
        y0_ap = np.asarray(model.y0_adj_pos, dtype=np.float64).reshape(-1)
        y1_ap = y0_ap + np.asarray(model.D_fin.dot(dF_all), dtype=np.float64).reshape(-1)
        min_y1_adj_pos = float(np.min(y1_ap, initial=0.0))
        max_fixed_y_drift = float(np.max(np.abs((y1 - y1_ap) - (model.y0_bal - y0_ap)), initial=0.0))
    else:
        min_y1_adj_pos = math.nan
        max_fixed_y_drift = 0.0
    min_A1 = float(A1.data.min()) if A1.nnz else 0.0

    eff_target_rhs = (float(tau_opt) * target_rhs) if tau_opt is not None else target_rhs
    t_eval = np.asarray(target_matrix.dot(dx), dtype=np.float64).reshape(-1)
    err_t = float(np.max(np.abs(t_eval - eff_target_rhs), initial=0.0))
    fr_idx = np.flatnonzero(model.frozen_zero_mask)
    err_fr = float(np.max(np.abs(x1[fr_idx]), initial=0.0)) if fr_idx.size else 0.0
    inact_idx = np.flatnonzero(model.x0 <= 1.0e-12)
    err_inact = float(np.max(np.abs(x1[inact_idx]), initial=0.0)) if inact_idx.size else 0.0
    n_pr_r = model.pressure_intensities.shape[0]
    frdx_pr_abs = np.zeros(n_pr_r, dtype=np.float64)
    frdx_pr_rel = np.zeros(n_pr_r, dtype=np.float64)
    frdx_pr_max_rel = 0.0
    if model.frozen_delta_x_mask is not None and np.any(model.frozen_delta_x_mask):
        frdx_idx = np.flatnonzero(model.frozen_delta_x_mask)
        abs_frdx = np.abs(dx[frdx_idx])
        err_frdx_abs = float(np.max(abs_frdx, initial=0.0))
        denom_frdx = np.minimum(1.0, np.maximum(1.0e-15, model.x0[frdx_idx]))
        err_frdx_rel = float(np.max(abs_frdx / denom_frdx, initial=0.0))
        # Physical environmental error induced by frozen-cell output drift: sum_{i in frozen} |phi_{a,i} * dx_i|
        frdx_pr_abs = np.asarray(np.abs(model.pressure_intensities[:, frdx_idx]) @ abs_frdx, dtype=np.float64).reshape(-1)
        base_pr_denom = np.maximum(1.0, np.abs(np.asarray(model.baseline_pressure_totals, dtype=np.float64).reshape(-1)))
        frdx_pr_rel = frdx_pr_abs / base_pr_denom
        frdx_pr_max_rel = float(np.max(frdx_pr_rel, initial=0.0))
    else:
        err_frdx_abs = 0.0
        err_frdx_rel = 0.0

    # P0.3 & P0.8: Independent recipient-specific verification of ALL local recipe identities
    # AND both activity-form and actual reconstructed B1 coefficient directional bounds!
    max_dir_viol = 0.0
    max_dir_local_ratio = 0.0
    max_dir_coeff_viol = 0.0
    max_local_rec_err = 0.0
    if col_db_weighted:
        for a_pos, db_sum in col_db_weighted.items():
            cj = int(ctx.active_cols[a_pos])
            xj = max(0.0, float(x1[cj]))
            dB1_j = B1[:, cj] - model.B0[:, cj]
            # Local recipe identity: x_{1,j} * (b_{1,j} - b_{0,j}) == sum_o db_{j,o} xi_{j,o}
            local_err_j = float(np.max(np.abs(xj * dB1_j - db_sum), initial=0.0))
            max_local_rec_err = max(max_local_rec_err, local_err_j)
            if env.recipe_dir_plus is not None and env.recipe_dir_minus is not None:
                hp_col_raw = env.recipe_dir_plus[:, cj]
                hm_col_raw = env.recipe_dir_minus[:, cj]
                hp_col = hp_col_raw * xj
                hm_col = hm_col_raw * xj
                v_pos = float(np.max(db_sum - hp_col, initial=0.0))
                v_neg = float(np.max(-db_sum - hm_col, initial=0.0))
                v_act_j = max(0.0, v_pos, v_neg)
                # Also check reconstructed B1 in activity form (catches any clipping distortion!)
                v_b1_act_j = max(
                    0.0,
                    float(np.max(xj * dB1_j - hp_col, initial=0.0)),
                    float(np.max(-xj * dB1_j - hm_col, initial=0.0)),
                )
                v_eff_j = max(v_act_j, v_b1_act_j)
                max_dir_viol = max(max_dir_viol, v_eff_j)
                local_tol_j = tols.dir_recipe_abs + tols.dir_recipe_rel * xj
                max_dir_local_ratio = max(max_dir_local_ratio, v_eff_j / max(1.0e-15, local_tol_j))
                if xj > 1.0e-3:
                    vc_pos = float(np.max(dB1_j - hp_col_raw, initial=0.0))
                    vc_neg = float(np.max(-dB1_j - hm_col_raw, initial=0.0))
                    max_dir_coeff_viol = max(max_dir_coeff_viol, vc_pos, vc_neg)

    return RcotReconstructedState(
        A1=A1, B1=B1, x1=x1, y1=y1, dx=dx, dF_all=dF_all,
        pressure_intensities_1=pr_1,
        delta_pressures=np.asarray(delta_pr, dtype=np.float64),
        va_change_frac=va_frac,
        lambda_rec_realized=lam_rec,
        lambda_primary_realized=lam_p_real,
        lambda_primary_cell_max=lam_p_cell,
        lambda_primary_agg_ratio=lam_p_agg,
        binding_primary_product_idx=bind_pid,
        lambda_secondary_realized=lam_s_real,
        max_balance_error=bal_err,
        min_x1_all=float(np.min(x1)),
        min_y1_nonneg_y0=min_y1_nn,
        max_y1_neg_worsening=max_y1_worsen,
        min_A1_entry=min_A1,
        max_A1_modified_colsum=max_mod_colsum,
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
        common_stretch_realized=common_stretch,
        strict_agg_ratio=lam_p_agg,
        nonstrict_agg_ratio=lam_s_agg,
        all_agg_ratio=all_agg_ratio,
        common_cell_max_ratio=common_cell_max,
        binding_common_product_idx=bind_all_pid,
        binding_common_component=binding_comp,
        min_y1_adj_pos=min_y1_adj_pos,
        max_fixed_y_drift=max_fixed_y_drift,
        va_col_residual_error=va_col_err,
        max_abs_frozen_dx=err_frdx_abs,
        max_rel_frozen_dx=err_frdx_rel,
        max_dir_recipe_violation=max_dir_viol,
        max_dir_recipe_local_ratio=max_dir_local_ratio,
        max_dir_coeff_violation=max_dir_coeff_viol,
        max_local_recipe_id_err=max_local_rec_err,
        max_b1_clip_amount=max_b1_clip,
        l0_activity_solve_ok=l0_act_ok,
        max_activity_vs_reconstructed_x1_diff=act_vs_recon_x1_diff,
        frozen_dx_pressure_abs_err=frdx_pr_abs,
        frozen_dx_pressure_rel_err=frdx_pr_rel,
        frozen_dx_max_pressure_rel_err=frdx_pr_max_rel,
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
    primary_stretch_opt: float,
    lp_obj_reconstructed_units: float,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
    raw_lp_x: np.ndarray | None = None,
    A_eq: csr_matrix | None = None,
    b_eq: np.ndarray | None = None,
    A_ub: csr_matrix | None = None,
    b_ub: np.ndarray | None = None,
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    c_obj: np.ndarray | None = None,
    tau_opt: float | None = None,
) -> RcotValidationReport:
    """Central fail-closed validator checking ALL constraints directly on ``recon``."""
    p_idx = np.flatnonzero(ctx.primary_product_mask)
    s_idx = np.flatnonzero(~ctx.primary_product_mask)
    is_common_mode = spec.stretch_mode == "common_epigraph"
    checks: dict[str, bool] = {}

    # 0. Explicit finite-value guard across every state vector and scalar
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
        and (
            math.isfinite(recon.common_stretch_realized)
            if is_common_mode
            else (
                math.isfinite(recon.lambda_primary_realized)
                and (
                    (not math.isnan(recon.lambda_secondary_realized))
                    if spec.fixed_secondary_fd is not None
                    else math.isfinite(recon.lambda_secondary_realized)
                )
            )
        )
        and math.isfinite(recon.max_balance_error)
        and math.isfinite(recon.max_fd_agg_error)
        and math.isfinite(recon.max_recipe_balance_error)
        and math.isfinite(recon.max_supplier_lift_error)
        and math.isfinite(lp_obj_reconstructed_units)
        and (True if is_common_mode else math.isfinite(primary_stretch_opt))
        and (True if tau_opt is None else math.isfinite(float(tau_opt)))
    )
    checks["finite_ok"] = finite_ok

    # 1. Exact Leontief balance (abs + rel) + activity-form vs reconstructed x1 agreement (P0.7 & P0.9)
    x1_inf = max(1.0, float(np.max(np.abs(recon.x1), initial=1.0))) if np.all(np.isfinite(recon.x1)) else math.inf
    bal_tol = tols.balance_abs + tols.balance_rel * x1_inf
    checks["balance_ok"] = bool(
        finite_ok
        and recon.linear_solve_converged
        and recon.l0_activity_solve_ok
        and recon.max_balance_error <= bal_tol
        and recon.max_activity_vs_reconstructed_x1_diff <= max(bal_tol * 10.0, 1.0e-4 + 1.0e-9 * x1_inf)
    )

    # 2. Output non-negativity everywhere
    checks["x1_nonneg_ok"] = bool(finite_ok and recon.min_x1_all >= -tols.x1_min)

    # 3. Frozen & explicit baseline-inactive (x0 == 0) zero-output policy + frozen_delta_x policy (monetary & physical!)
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

    # 4. Final-use admissibility & independent product final-demand aggregation R(y1 - y0) == dF_all
    if model.y0_adj_pos is not None:
        checks["y1_admissible_ok"] = bool(
            finite_ok
            and math.isfinite(recon.min_y1_adj_pos)
            and recon.min_y1_adj_pos >= -tols.y1_min
            and recon.max_fixed_y_drift <= tols.y1_min
        )
    else:
        checks["y1_admissible_ok"] = bool(
            finite_ok
            and recon.min_y1_nonneg_y0 >= -tols.y1_min
            and recon.max_y1_neg_worsening <= tols.y1_min
        )
    dF_inf = max(1.0, float(np.max(np.abs(recon.dF_all), initial=1.0))) if np.all(np.isfinite(recon.dF_all)) else math.inf
    fd_agg_tol = tols.envelope_abs + tols.envelope_rel * dF_inf
    d_fin_colsum = np.asarray(model.D_fin.sum(axis=0), dtype=np.float64).reshape(-1)
    unsup_mask = d_fin_colsum <= 1.0e-12
    unsup_zero_ok = (not np.any(unsup_mask)) or bool(float(np.max(np.abs(recon.dF_all[unsup_mask]), initial=0.0)) <= tols.envelope_abs)
    checks["fd_agg_ok"] = bool(finite_ok and recon.max_fd_agg_error <= fd_agg_tol and unsup_zero_ok)

    # 5. Non-negative A_1, Collatz-Wielandt productivity, independent recipe-activity & supplier-lift identities
    checks["A1_nonneg_ok"] = bool(finite_ok and recon.min_A1_entry >= -tols.A1_min_entry)
    checks["productivity_ok"] = bool(
        finite_ok
        and recon.productivity_certified
        and math.isfinite(recon.collatz_wielandt_bound)
        and recon.collatz_wielandt_bound < 1.0
    )
    checks["recipe_identity_ok"] = bool(finite_ok and recon.max_recipe_balance_error <= bal_tol)
    checks["supplier_lift_ok"] = bool(finite_ok and recon.max_supplier_lift_error <= 1.0e-8)

    # 6. Linear target equalities (abs + rel) & optional output/FD sign guards
    eff_target_rhs = (float(tau_opt) * spec.target_rhs) if tau_opt is not None else spec.target_rhs
    t_eval = np.asarray(spec.target_matrix.dot(recon.dx), dtype=np.float64).reshape(-1)
    t_err = np.abs(t_eval - eff_target_rhs)
    t_tol = tols.target_abs + tols.target_rel * np.maximum(1.0, np.abs(eff_target_rhs))
    tgt_ok = bool(finite_ok and np.all(np.isfinite(t_err)) and np.all(t_err <= t_tol))
    if tau_opt is not None:
        tgt_ok = tgt_ok and bool(-1.0e-7 <= float(tau_opt) <= 1.0 + 1.0e-7)
    if spec.sign_guard_matrix is not None:
        g_eval = np.asarray(spec.sign_guard_matrix.dot(recon.dx), dtype=np.float64).reshape(-1)
        tgt_ok = tgt_ok and bool(np.all(np.isfinite(g_eval)) and float(np.min(g_eval, initial=0.0)) >= -tols.sign_guard_tol)
    if spec.primary_fd_sign_mask is not None:
        tgt_ok = tgt_ok and bool(float(np.min(spec.primary_fd_sign_mask * dF_primary, initial=0.0)) >= -tols.sign_guard_tol)
    checks["target_ok"] = tgt_ok

    # 7. Final-demand envelopes (common_epigraph or legacy_split)
    if not finite_ok:
        checks["demand_envelope_ok"] = False
    elif is_common_mode:
        d_lim = recon.common_stretch_realized if spec.objective == "min_common_stretch" else spec.common_stretch_cap
        c_ok = True
        if spec.fixed_secondary_fd is not None:
            fixed_s = np.asarray(spec.fixed_secondary_fd, dtype=np.float64).reshape(-1)
            s_tol = tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, np.abs(fixed_s))
            c_ok = bool(fixed_s.size == dF_secondary.size and np.all(np.abs(dF_secondary - fixed_s) <= s_tol))
        elif not spec.allow_secondary_fd:
            c_ok = bool(float(np.max(np.abs(dF_secondary), initial=0.0)) <= tols.envelope_abs)
        # Zero historical directional precedent must always hold (even when d_lim is None)
        zero_p = env.F_plus <= 0.0
        zero_m = env.F_minus <= 0.0
        if np.any(zero_p):
            c_ok = c_ok and bool(float(np.max(recon.dF_all[zero_p], initial=0.0)) <= tols.envelope_abs)
        if np.any(zero_m):
            c_ok = c_ok and bool(float(np.max(-recon.dF_all[zero_m], initial=0.0)) <= tols.envelope_abs)
        if env.H_F_primary <= 0.0:
            c_ok = c_ok and bool(float(np.sum(np.abs(dF_primary))) <= tols.envelope_abs)
        if env.H_F_secondary <= 0.0 and spec.fixed_secondary_fd is None:
            c_ok = c_ok and bool(float(np.sum(np.abs(dF_secondary))) <= tols.envelope_abs)
        if env.H_F_all is not None and env.H_F_all <= 0.0:
            c_ok = c_ok and bool(float(np.sum(np.abs(recon.dF_all))) <= tols.envelope_abs)
        # Ordinary lower bound f_p >= -F0_pos[p]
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
    else:
        lam_p_lim = recon.lambda_primary_realized if spec.objective == "min_primary_stretch" else spec.primary_lambda_cap
        p_ok = True
        if lam_p_lim is not None:
            up_p = lam_p_lim * env.F_plus[p_idx]
            lo_p = np.minimum(model.F0_pos[p_idx], lam_p_lim * env.F_minus[p_idx])
            p_ok = bool(
                np.all(dF_primary <= up_p + tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, up_p))
                and np.all(-dF_primary <= lo_p + tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, lo_p))
                and float(np.sum(np.abs(dF_primary))) <= lam_p_lim * env.H_F_primary + tols.envelope_abs + tols.envelope_rel * max(1.0, lam_p_lim * env.H_F_primary)
            )
        if spec.fixed_secondary_fd is not None:
            fixed_s = np.asarray(spec.fixed_secondary_fd, dtype=np.float64).reshape(-1)
            s_tol = tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, np.abs(fixed_s))
            s_ok = bool(fixed_s.size == dF_secondary.size and np.all(np.abs(dF_secondary - fixed_s) <= s_tol))
        elif not spec.allow_secondary_fd:
            s_ok = bool(float(np.max(np.abs(dF_secondary), initial=0.0)) <= tols.envelope_abs)
        else:
            up_s = spec.secondary_lambda_cap * env.F_plus[s_idx]
            lo_s = np.minimum(model.F0_pos[s_idx], spec.secondary_lambda_cap * env.F_minus[s_idx])
            s_ok = bool(
                np.all(dF_secondary <= up_s + tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, up_s))
                and np.all(-dF_secondary <= lo_s + tols.envelope_abs + tols.envelope_rel * np.maximum(1.0, lo_s))
                and float(np.sum(np.abs(dF_secondary))) <= spec.secondary_lambda_cap * env.H_F_secondary + tols.envelope_abs + tols.envelope_rel * max(1.0, spec.secondary_lambda_cap * env.H_F_secondary)
            )
        checks["demand_envelope_ok"] = bool(p_ok and s_ok)

    # 8. Protected floors & expansion caps across ALL products (primary and secondary)
    fl_ok = finite_ok
    if fl_ok and spec.protected_floor_mask is not None:
        pm_all = np.asarray(spec.protected_floor_mask, dtype=bool)
        if pm_all.any():
            fl_ok = fl_ok and bool(float(np.min(recon.dF_all[pm_all], initial=0.0)) >= -tols.envelope_abs)
    if fl_ok and spec.expansion_cap_mask is not None:
        em_all = np.asarray(spec.expansion_cap_mask, dtype=bool)
        if em_all.any():
            fl_ok = fl_ok and bool(float(np.max(recon.dF_all[em_all], initial=0.0)) <= tols.envelope_abs)
    checks["floors_and_caps_ok"] = fl_ok

    # 9. Recipe adoption, local delta_hist, signed directional bounds, and economy-wide H_rec bounds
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
            if spec.use_directional_recipe_bounds:
                # P0.3 & P0.8: Recipient-specific tolerance on BOTH activity-form AND reconstructed B1 coefficients!
                dir_ok = True
                if env.recipe_dir_plus is not None and env.recipe_dir_minus is not None:
                    act_db_map: dict[int, np.ndarray] = {}
                    for o_i, opt in enumerate(ctx.flat_peers):
                        xv = float(xi_opt[o_i])
                        if xv <= 1.0e-15:
                            continue
                        if opt.act_pos in act_db_map:
                            act_db_map[opt.act_pos] = act_db_map[opt.act_pos] + xv * opt.db_col
                        else:
                            act_db_map[opt.act_pos] = xv * opt.db_col
                    if recon.max_dir_recipe_local_ratio > 1.0 + 1.0e-9:
                        dir_ok = False
                    for a_pos_d, db_sum_d in act_db_map.items():
                        cj_d = int(ctx.active_cols[a_pos_d])
                        xj_d = max(0.0, float(recon.x1[cj_d]))
                        local_tol_d = tols.dir_recipe_abs + tols.dir_recipe_rel * xj_d
                        hp_d = env.recipe_dir_plus[:, cj_d]
                        hm_d = env.recipe_dir_minus[:, cj_d]
                        v_act_d = max(
                            0.0,
                            float(np.max(db_sum_d - hp_d * xj_d, initial=0.0)),
                            float(np.max(-db_sum_d - hm_d * xj_d, initial=0.0)),
                        )
                        if v_act_d > local_tol_d:
                            dir_ok = False
                            break
                    if dir_ok and recon.B1 is not None and ctx.active_cols.size > 0:
                        act_c = ctx.active_cols
                        xj_vec = np.maximum(0.0, recon.x1[act_c])
                        dB1_act = recon.B1[:, act_c] - model.B0[:, act_c]
                        hp_act = env.recipe_dir_plus[:, act_c]
                        hm_act = env.recipe_dir_minus[:, act_c]
                        local_tol_vec = tols.dir_recipe_abs + tols.dir_recipe_rel * xj_vec
                        v_b1_pos = np.max(dB1_act * xj_vec[None, :] - hp_act * xj_vec[None, :], axis=0)
                        v_b1_neg = np.max(-dB1_act * xj_vec[None, :] - hm_act * xj_vec[None, :], axis=0)
                        if bool(np.any(np.maximum(v_b1_pos, v_b1_neg) > local_tol_vec)):
                            dir_ok = False
                        else:
                            pos_x_mask = xj_vec > 1.0e-3
                            if np.any(pos_x_mask):
                                vc_pos = float(np.max(dB1_act[:, pos_x_mask] - hp_act[:, pos_x_mask], initial=0.0))
                                vc_neg = float(np.max(-dB1_act[:, pos_x_mask] - hm_act[:, pos_x_mask], initial=0.0))
                                if max(vc_pos, vc_neg) > tols.dir_recipe_coeff_tol:
                                    dir_ok = False
                else:
                    dir_ok = bool(recon.max_dir_recipe_violation <= tols.dir_recipe_abs)
                checks["dir_recipe_bounds_ok"] = dir_ok
                rec_ok = rec_ok and dir_ok
            # P0.8: Local per-recipient recipe identity & clipping guard
            local_rec_tol = tols.balance_abs + tols.balance_rel * max(1.0, float(np.max(np.abs(x_act), initial=1.0)))
            local_id_ok = bool(
                recon.max_local_recipe_id_err <= max(local_rec_tol, 1.0e-4)
                and recon.max_b1_clip_amount <= 1.0e-7
            )
            checks["local_recipe_identity_ok"] = local_id_ok
            rec_ok = rec_ok and local_id_ok
    checks["recipe_bounds_ok"] = rec_ok

    # 10. Pressure upper bounds and equalities (strict finite check so NaN never passes)
    pr_ok = finite_ok
    if pr_ok and spec.pressure_upper_bounds:
        for p_i, ub_val in spec.pressure_upper_bounds.items():
            dp_v = float(recon.delta_pressures[p_i])
            if not (math.isfinite(dp_v) and math.isfinite(float(ub_val))):
                pr_ok = False
                break
            p_base = abs(float(model.baseline_pressure_totals[p_i]))
            ptol = tols.pressure_abs + tols.pressure_rel * max(1.0, p_base, abs(ub_val))
            if dp_v > ub_val + ptol:
                pr_ok = False
    if pr_ok and spec.pressure_equalities:
        for p_i, eq_val in spec.pressure_equalities.items():
            dp_v = float(recon.delta_pressures[p_i])
            if not (math.isfinite(dp_v) and math.isfinite(float(eq_val))):
                pr_ok = False
                break
            p_base = abs(float(model.baseline_pressure_totals[p_i]))
            ptol = tols.pressure_abs + tols.pressure_rel * max(1.0, p_base, abs(eq_val))
            if abs(dp_v - eq_val) > ptol:
                pr_ok = False
    checks["pressure_bounds_ok"] = pr_ok

    # 11. Value-added floor & independent VA column-residual identity check
    eff_va_floor = spec.va_floor_frac if spec.va_floor_frac is not None else (0.0 if spec.va_noncontracting else None)
    va_id_tol = tols.balance_abs + tols.balance_rel * max(1.0, float(np.sum(np.abs(recon.x1))))
    va_ok = bool(finite_ok and recon.va_col_residual_error <= va_id_tol)
    if eff_va_floor is not None:
        va_ok = va_ok and bool(recon.va_change_frac >= float(eff_va_floor) - tols.va_abs_frac)
    checks["va_bound_ok"] = va_ok

    # 12. Independent objective agreement (never compare a solver variable to itself)
    if spec.objective == "min_primary_stretch":
        obj_rec = float(recon.lambda_primary_realized)
    elif spec.objective == "min_common_stretch":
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
    checks["objective_agreement_ok"] = bool(
        finite_ok and math.isfinite(obj_rec) and math.isfinite(obj_gap) and obj_gap <= obj_tol
    )

    # 13. Original unclipped LP variable bounds, constraint residuals & clipping impact (P0.2 coherent policy!)
    raw_min_var = 0.0
    raw_eq_err = 0.0
    raw_ub_viol = 0.0
    clip_max_var = 0.0
    clip_eq_impact = 0.0
    clip_ub_impact = 0.0
    clip_obj_impact = 0.0
    raw_ok = True
    if raw_lp_x is not None:
        rx = np.asarray(raw_lp_x, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(rx)):
            raw_ok = False
            raw_min_var = math.nan
            raw_eq_err = math.inf
            raw_ub_viol = math.inf
            clip_max_var = math.inf
            clip_eq_impact = math.inf
            clip_ub_impact = math.inf
        else:
            S_val = flow_unit_scale(model.x0)
            has_scalar_tail = spec.objective in ("min_primary_stretch", "min_common_stretch", "max_tau")
            n_mon_vars = rx.size - (1 if has_scalar_tail else 0)
            mon_scaled_abs_tol = min(tols.raw_lp_scalar_tol, tols.raw_lp_monetary_abs / max(1.0, S_val))
            raw_min_var = float(np.min(rx, initial=0.0))
            if bounds is not None:
                for i_b, (lo_b, hi_b) in enumerate(bounds):
                    v_b = float(rx[i_b])
                    v_abs_t = mon_scaled_abs_tol if i_b < n_mon_vars else tols.raw_lp_scalar_tol
                    if lo_b is not None and v_b < float(lo_b) - (v_abs_t + tols.raw_lp_row_rel * abs(float(lo_b))):
                        raw_ok = False
                    if hi_b is not None and v_b > float(hi_b) + (v_abs_t + tols.raw_lp_row_rel * abs(float(hi_b))):
                        raw_ok = False
            elif raw_min_var < -mon_scaled_abs_tol:
                raw_ok = False
            # Measure exact clipping delta sol = max(raw_x, 0) impact on bounds, LP rows & objective (P1-2, P2-2)
            clipped_x = np.maximum(rx, 0.0)
            delta_clip = clipped_x - rx
            clip_max_var = float(np.max(np.abs(delta_clip), initial=0.0))
            clip_mon = float(np.max(np.abs(delta_clip[:n_mon_vars]), initial=0.0)) if n_mon_vars > 0 else 0.0
            clip_scalar = float(np.max(np.abs(delta_clip[n_mon_vars:]), initial=0.0)) if n_mon_vars < rx.size else 0.0
            clip_mon_lim = min(mon_scaled_abs_tol, tols.raw_lp_clip_max_var)
            clip_sc_lim = min(tols.raw_lp_scalar_tol, tols.raw_lp_clip_max_var)
            if clip_mon > clip_mon_lim or clip_scalar > clip_sc_lim:
                raw_ok = False
            if c_obj is not None and clip_max_var > 0.0:
                c_arr = np.asarray(c_obj, dtype=np.float64).reshape(-1)
                if c_arr.size == rx.size:
                    clip_obj_impact = float(abs(np.dot(c_arr, delta_clip)))
                    if clip_obj_impact > tols.raw_lp_clip_max_row * max(1.0, float(abs(np.dot(c_arr, rx)))):
                        raw_ok = False
            if A_eq is not None and b_eq is not None and b_eq.size > 0:
                eq_r = np.abs(np.asarray(A_eq.dot(rx), dtype=np.float64).reshape(-1) - b_eq)
                raw_eq_err = float(np.max(eq_r, initial=0.0))
                row_inf_eq = np.asarray(np.abs(A_eq).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
                eq_t = tols.raw_lp_row_abs + tols.raw_lp_row_rel * np.maximum(1.0, np.maximum(np.abs(b_eq), row_inf_eq))
                if not bool(np.all(eq_r <= eq_t)):
                    raw_ok = False
                if clip_max_var > 0.0:
                    clip_eq_impact = float(np.max(np.abs(np.asarray(A_eq.dot(delta_clip), dtype=np.float64).reshape(-1)), initial=0.0))
                    post_eq_r = np.abs(np.asarray(A_eq.dot(clipped_x), dtype=np.float64).reshape(-1) - b_eq)
                    if not bool(np.all(post_eq_r <= eq_t)):
                        raw_ok = False
            if A_ub is not None and b_ub is not None and b_ub.size > 0:
                ub_r = np.maximum(0.0, np.asarray(A_ub.dot(rx), dtype=np.float64).reshape(-1) - b_ub)
                raw_ub_viol = float(np.max(ub_r, initial=0.0))
                row_inf_ub = np.asarray(np.abs(A_ub).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
                ub_t = tols.raw_lp_row_abs + tols.raw_lp_row_rel * np.maximum(1.0, np.maximum(np.abs(b_ub), row_inf_ub))
                if not bool(np.all(ub_r <= ub_t)):
                    raw_ok = False
                if clip_max_var > 0.0:
                    clip_ub_impact = float(np.max(np.abs(np.asarray(A_ub.dot(delta_clip), dtype=np.float64).reshape(-1)), initial=0.0))
                    post_ub_r = np.maximum(0.0, np.asarray(A_ub.dot(clipped_x), dtype=np.float64).reshape(-1) - b_ub)
                    if not bool(np.all(post_ub_r <= ub_t)):
                        raw_ok = False
    checks["raw_lp_ok"] = raw_ok

    failed = tuple(k for k, v in checks.items() if not v)
    return RcotValidationReport(
        passed=len(failed) == 0,
        checks=checks,
        failed_checks=failed,
        target_error_max=float(np.max(t_err, initial=0.0)) if np.all(np.isfinite(t_err)) else math.inf,
        target_tol_max=float(np.max(t_tol, initial=tols.target_abs)),
        objective_reconstructed=obj_rec,
        objective_lp=lp_obj_reconstructed_units,
        objective_gap=obj_gap,
        raw_lp_min_var=raw_min_var,
        raw_lp_max_eq_err=raw_eq_err,
        raw_lp_max_ub_viol=raw_ub_viol,
        raw_lp_clip_max_var=clip_max_var,
        raw_lp_clip_max_eq_impact=clip_eq_impact,
        raw_lp_clip_max_ub_impact=clip_ub_impact,
        raw_lp_clip_obj_impact=clip_obj_impact,
    )


# ============================================================================
# HiGHS Wrapper, Pricing Audit, Phase-I/II Column Generation & Lexicographic LP
# ============================================================================


def flow_unit_scale(x0: np.ndarray) -> float:
    """Scale monetary decision variables to O(1) for numerical conditioning."""
    return 1.0e6 if float(np.max(np.abs(x0), initial=0.0)) > 1.0e5 else 1.0


def run_linprog_highs(
    *,
    c: np.ndarray,
    A_ub: csr_matrix | csc_matrix | None,
    b_ub: np.ndarray | None,
    A_eq: csr_matrix | csc_matrix | None,
    b_eq: np.ndarray | None,
    bounds: Sequence[tuple[float | None, float | None]],
    prefer_ipm: bool = True,
    skip_presolve: bool = False,
) -> Any:
    """Solve LP with HiGHS, explicitly validating fixed-variable and inconsistent-bound edge cases."""
    c_arr = np.asarray(c, dtype=np.float64).reshape(-1)
    n_full = c_arr.size

    # Reject inconsistent bounds (lo > hi) immediately
    for lo, hi in bounds:
        if lo is not None and hi is not None and float(lo) > float(hi) + 1.0e-12:
            return OptimizeResult(
                success=False, status=2, message="Inconsistent variable bounds (lo > hi).",
                x=None, fun=None, eqlin=None, ineqlin=None, lower=None, upper=None,
                full_lower_marginals=None,
            )

    # Check if ALL variables are fixed (including the all-zero special case)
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
            eq_tol = 1.0e-8 + 1.0e-9 * np.maximum(1.0, np.abs(b_eq_a))
            if not bool(np.all(np.isfinite(eq_res)) and np.all(eq_res <= eq_tol)):
                feas = False
        if feas and A_ub is not None and b_ub is not None and b_ub.size > 0:
            b_ub_a = np.asarray(b_ub, dtype=np.float64).reshape(-1)
            ub_res = np.asarray(A_ub.dot(x_fixed), dtype=np.float64).reshape(-1) - b_ub_a
            ub_tol = 1.0e-8 + 1.0e-9 * np.maximum(1.0, np.abs(b_ub_a))
            if not bool(np.all(np.isfinite(ub_res)) and np.all(ub_res <= ub_tol)):
                feas = False
        if not feas:
            return OptimizeResult(
                success=False, status=2, message="All variables fixed; original constraints infeasible.",
                x=None, fun=None, eqlin=None, ineqlin=None, lower=None, upper=None,
                full_lower_marginals=None,
            )
        return OptimizeResult(
            success=True, status=0, message="All variables fixed and constraints satisfied.",
            x=x_fixed, fun=float(np.dot(c_arr, x_fixed)), eqlin=None, ineqlin=None,
            lower=None, upper=None, full_lower_marginals=None,
        )

    keep_idx = np.fromiter(
        (i for i, (lo, hi) in enumerate(bounds) if not (lo == 0.0 and hi == 0.0)),
        dtype=np.int64,
    )

    c_r = c_arr[keep_idx]
    bnds_r = [bounds[int(i)] for i in keep_idx.tolist()]
    A_ub_r = A_ub.tocsc()[:, keep_idx].tocsr() if A_ub is not None else None
    A_eq_r = A_eq.tocsc()[:, keep_idx].tocsr() if A_eq is not None else None

    if prefer_ipm:
        if not skip_presolve:
            res = linprog(
                c=c_r, A_ub=A_ub_r, b_ub=b_ub, A_eq=A_eq_r, b_eq=b_eq, bounds=bnds_r,
                method="highs-ipm",
                options={
                    "presolve": True,
                    "ipm_optimality_tolerance": 1.0e-10,
                    "primal_feasibility_tolerance": 1.0e-9,
                    "dual_feasibility_tolerance": 1.0e-9,
                    "time_limit": 45.0,
                },
            )
        else:
            res = OptimizeResult(success=False, status=4, message="Skipped presolve as requested.")
        if not res.success and int(res.status) not in (2, 3):
            # Try unpresolved IPM next: avoids HiGHS postsolve EKK stalls on dense real-EXIOBASE LPs
            res = linprog(
                c=c_r, A_ub=A_ub_r, b_ub=b_ub, A_eq=A_eq_r, b_eq=b_eq, bounds=bnds_r,
                method="highs-ipm",
                options={
                    "presolve": False,
                    "ipm_optimality_tolerance": 1.0e-9,
                    "primal_feasibility_tolerance": 5.0e-9,
                    "dual_feasibility_tolerance": 5.0e-9,
                    "time_limit": 60.0,
                },
            )
        if not res.success and int(res.status) not in (2, 3) and not skip_presolve:
            res = linprog(
                c=c_r, A_ub=A_ub_r, b_ub=b_ub, A_eq=A_eq_r, b_eq=b_eq, bounds=bnds_r,
                method="highs-ds",
                options={
                    "presolve": True,
                    "primal_feasibility_tolerance": 1.0e-9,
                    "dual_feasibility_tolerance": 1.0e-9,
                    "time_limit": 60.0,
                },
            )
        if not res.success and int(res.status) not in (2, 3):
            res = linprog(
                c=c_r, A_ub=A_ub_r, b_ub=b_ub, A_eq=A_eq_r, b_eq=b_eq, bounds=bnds_r,
                method="highs-ds",
                options={
                    "presolve": False,
                    "primal_feasibility_tolerance": 5.0e-9,
                    "dual_feasibility_tolerance": 5.0e-9,
                    "time_limit": 90.0,
                },
            )
    else:
        if not skip_presolve:
            res = linprog(
                c=c_r, A_ub=A_ub_r, b_ub=b_ub, A_eq=A_eq_r, b_eq=b_eq, bounds=bnds_r,
                method="highs-ds",
                options={
                    "presolve": True,
                    "primal_feasibility_tolerance": 1.0e-9,
                    "dual_feasibility_tolerance": 1.0e-9,
                    "time_limit": 60.0,
                },
            )
        else:
            res = OptimizeResult(success=False, status=4, message="Skipped presolve as requested.")
        if not res.success and int(res.status) not in (2, 3):
            res = linprog(
                c=c_r, A_ub=A_ub_r, b_ub=b_ub, A_eq=A_eq_r, b_eq=b_eq, bounds=bnds_r,
                method="highs-ds",
                options={
                    "presolve": False,
                    "primal_feasibility_tolerance": 5.0e-9,
                    "dual_feasibility_tolerance": 5.0e-9,
                    "time_limit": 90.0,
                },
            )

    if res.success and res.x is not None:
        full_x = np.zeros(n_full, dtype=np.float64)
        full_x[keep_idx] = np.asarray(res.x, dtype=np.float64)
        res.x = full_x
        keep_mask = np.zeros(n_full, dtype=bool)
        keep_mask[keep_idx] = True
        res.active_var_mask = keep_mask
        if hasattr(res, "lower") and res.lower is not None and res.lower.marginals is not None:
            full_lm = np.zeros(n_full, dtype=np.float64)
            full_lm[keep_idx] = np.asarray(res.lower.marginals, dtype=np.float64)
            res.full_lower_marginals = full_lm
        else:
            res.full_lower_marginals = None
        if hasattr(res, "upper") and res.upper is not None and res.upper.marginals is not None:
            full_um = np.zeros(n_full, dtype=np.float64)
            full_um[keep_idx] = np.asarray(res.upper.marginals, dtype=np.float64)
            res.full_upper_marginals = full_um
        else:
            res.full_upper_marginals = None
    return res


def reconstruct_highs_dual_audit(
    *,
    c: np.ndarray,
    A_eq: csr_matrix | csc_matrix | None,
    b_eq: np.ndarray | None,
    A_ub: csr_matrix | csc_matrix | None,
    b_ub: np.ndarray | None,
    bounds: Sequence[tuple[float | None, float | None]],
    res: Any,
) -> tuple[float, float, float]:
    """Reconstruct restricted-master dual objective ``D_K``, primal-dual gap, and dual-feasibility error.

    For ``min c^T x`` subject to ``A_eq x = b_eq``, ``A_ub x <= b_ub``, ``l <= x <= u``,
    SciPy HiGHS returns marginals ``y_eq``, ``y_ub <= 0``, ``s_L >= 0``, ``s_U <= 0`` satisfying
    stationarity ``c_k = (A_eq^T y_eq + A_ub^T y_ub + s_L + s_U)_k`` on all non-eliminated
    variables, with dual objective:
    ``D_K = y_eq^T b_eq + y_ub^T b_ub + sum_{l_k finite} l_k s_{L,k} + sum_{u_k finite} u_k s_{U,k}``.

    These establish numerical optimality bounds subject to HiGHS solver tolerances
    (not exact rational-arithmetic certificates).
    """
    if not (
        getattr(res, "success", False)
        and getattr(res, "fun", None) is not None
        and getattr(res, "full_lower_marginals", None) is not None
        and getattr(res, "full_upper_marginals", None) is not None
    ):
        return math.nan, math.nan, math.nan

    c_arr = np.asarray(c, dtype=np.float64).reshape(-1)
    n_full = c_arr.size
    keep_mask = getattr(res, "active_var_mask", None)
    if keep_mask is None:
        keep_mask = np.array(
            [not (lo == 0.0 and hi == 0.0) for lo, hi in bounds], dtype=bool,
        )
    sL = np.asarray(res.full_lower_marginals, dtype=np.float64).reshape(-1)
    sU = np.asarray(res.full_upper_marginals, dtype=np.float64).reshape(-1)

    dual_obj = 0.0
    grad = np.zeros(n_full, dtype=np.float64)
    grad_abs = np.zeros(n_full, dtype=np.float64)
    sign_viol = 0.0

    if A_eq is not None and b_eq is not None and b_eq.size > 0:
        if getattr(res, "eqlin", None) is None or res.eqlin.marginals is None:
            return math.nan, math.nan, math.nan
        yeq = np.asarray(res.eqlin.marginals, dtype=np.float64).reshape(-1)
        beq = np.asarray(b_eq, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(yeq)):
            return math.nan, math.nan, math.nan
        dual_obj += float(np.dot(yeq, beq))
        grad += np.asarray(A_eq.T.dot(yeq), dtype=np.float64).reshape(-1)
        grad_abs += np.asarray(np.abs(A_eq).T.dot(np.abs(yeq)), dtype=np.float64).reshape(-1)

    if A_ub is not None and b_ub is not None and b_ub.size > 0:
        if getattr(res, "ineqlin", None) is None or res.ineqlin.marginals is None:
            return math.nan, math.nan, math.nan
        yub = np.asarray(res.ineqlin.marginals, dtype=np.float64).reshape(-1)
        bub = np.asarray(b_ub, dtype=np.float64).reshape(-1)
        if not np.all(np.isfinite(yub)):
            return math.nan, math.nan, math.nan
        dual_obj += float(np.dot(yub, bub))
        grad += np.asarray(A_ub.T.dot(yub), dtype=np.float64).reshape(-1)
        grad_abs += np.asarray(np.abs(A_ub).T.dot(np.abs(yub)), dtype=np.float64).reshape(-1)
        sign_viol = max(sign_viol, float(np.max(np.maximum(0.0, yub), initial=0.0)))

    for k in np.flatnonzero(keep_mask).tolist():
        lo, hi = bounds[k]
        if lo is not None and math.isfinite(float(lo)):
            dual_obj += float(lo) * float(sL[k])
            sign_viol = max(sign_viol, float(max(0.0, -sL[k])))
        else:
            sign_viol = max(sign_viol, abs(float(sL[k])))
        if hi is not None and math.isfinite(float(hi)):
            dual_obj += float(hi) * float(sU[k])
            sign_viol = max(sign_viol, float(max(0.0, sU[k])))
        else:
            sign_viol = max(sign_viol, abs(float(sU[k])))

    if np.any(keep_mask):
        km = keep_mask
        stat_denom = np.maximum(
            1.0,
            np.abs(c_arr[km]) + grad_abs[km] + np.abs(sL[km]) + np.abs(sU[km]),
        )
        stat_err = float(np.max(np.abs(c_arr[km] - (grad[km] + sL[km] + sU[km])) / stat_denom))
    else:
        stat_err = 0.0
    dual_feas_err = max(stat_err, sign_viol)
    primal_dual_gap = abs(float(res.fun) - dual_obj)
    return dual_obj, primal_dual_gap, dual_feas_err


@dataclass(frozen=True)
class _CertifiedDualAudit:
    """Separated raw, repaired, and conservative residual-corrected dual audit (R6)."""

    d_cert: float
    raw_dual: float
    raw_pd_gap: float
    raw_dfeas: float
    repaired_dual_obj: float
    repaired_dfeas: float
    residual_correction: float
    unbounded_bad: int
    r_vec: np.ndarray | None
    yeq: np.ndarray | None
    yub_neg: np.ndarray | None


def _reconstruct_certified_dual_audit(
    *,
    c: np.ndarray,
    A_eq: csr_matrix | csc_matrix | None,
    b_eq: np.ndarray | None,
    A_ub: csr_matrix | csc_matrix | None,
    b_ub: np.ndarray | None,
    bounds: Sequence[tuple[float | None, float | None]],
    res: Any,
    valid_upper_bounds: np.ndarray | None = None,
    x_act_eq_slice: tuple[int, int] | None = None,
    x_act_var_slice: tuple[int, int] | None = None,
    epigraph_ub_slices: Sequence[tuple[int, int]] | None = None,
    lam_var_idx: int | None = None,
    phase1_art_start: int | None = None,
) -> _CertifiedDualAudit:
    """Internal R6 helper returning separated raw, repaired, and conservative weak-duality bounds.

    Performs algebraically exact, full-library-sound dual-feasibility repairs:
    - Step A (``x_act_def`` equality shift): shifts ``y_eq[x_act_def] += min(0, r_x)`` so
      ``r_x_new >= 0`` strictly on all ``x_act`` variables.
    - Step B (epigraph ``theta`` rescaling when ``c == e_{idx_lam}``): absorbs negative reduced
      costs on unbounded epigraph-covered ``f_p/f_s`` variables into their zero-RHS epigraph row
      and rescales ``(y_eq, y_ub)`` by exact ``theta = 1 / (1 - r_D) in (0, 1]`` so ``r_D >= 0``.
    - Step C (Phase-I artificial-slack ``theta`` rescaling when ``c == [0,...,0,1,...,1]``):
      rescales ``(y_eq, y_ub)`` by exact ``theta = 1 / (1 - min_r_art) in (0, 1]`` so every
      Phase-I artificial slack variable satisfies ``r_art >= 0`` strictly.
    Then evaluates exact weak duality using ONLY explicit LP bounds + mathematically valid upper
    bounds: ANY non-ULP negative stationarity residual on an unbounded variable increments
    ``unbounded_bad`` and classifies the bound as unresolved (``nan``).
    """
    raw_dual, pd_gap, dfeas = reconstruct_highs_dual_audit(
        c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, bounds=bounds, res=res,
    )
    if not (math.isfinite(raw_dual) and math.isfinite(dfeas)):
        return _CertifiedDualAudit(
            d_cert=math.nan, raw_dual=raw_dual, raw_pd_gap=pd_gap, raw_dfeas=dfeas,
            repaired_dual_obj=math.nan, repaired_dfeas=math.nan, residual_correction=math.nan,
            unbounded_bad=0, r_vec=None, yeq=None, yub_neg=None,
        )

    c_arr = np.asarray(c, dtype=np.float64).reshape(-1)
    n_full = c_arr.size
    keep_mask = getattr(res, "active_var_mask", None)
    if keep_mask is None:
        keep_mask = np.array([not (lo == 0.0 and hi == 0.0) for lo, hi in bounds], dtype=bool)

    has_eq = A_eq is not None and b_eq is not None and b_eq.size > 0
    has_ub = A_ub is not None and b_ub is not None and b_ub.size > 0
    yeq = np.asarray(res.eqlin.marginals, dtype=np.float64).reshape(-1).copy() if has_eq else None
    beq = np.asarray(b_eq, dtype=np.float64).reshape(-1) if has_eq else None
    yub_neg = np.minimum(0.0, np.asarray(res.ineqlin.marginals, dtype=np.float64).reshape(-1)) if has_ub else None
    bub = np.asarray(b_ub, dtype=np.float64).reshape(-1) if has_ub else None

    if yeq is not None and not np.all(np.isfinite(yeq)):
        return _CertifiedDualAudit(
            d_cert=math.nan, raw_dual=raw_dual, raw_pd_gap=pd_gap, raw_dfeas=dfeas,
            repaired_dual_obj=math.nan, repaired_dfeas=math.nan, residual_correction=math.nan,
            unbounded_bad=0, r_vec=None, yeq=None, yub_neg=None,
        )
    if yub_neg is not None and not np.all(np.isfinite(yub_neg)):
        return _CertifiedDualAudit(
            d_cert=math.nan, raw_dual=raw_dual, raw_pd_gap=pd_gap, raw_dfeas=dfeas,
            repaired_dual_obj=math.nan, repaired_dfeas=math.nan, residual_correction=math.nan,
            unbounded_bad=0, r_vec=None, yeq=None, yub_neg=None,
        )

    def _compute_grad_and_r(
        ye_cur: np.ndarray | None, yu_cur: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        g = np.zeros(n_full, dtype=np.float64)
        ga = np.zeros(n_full, dtype=np.float64)
        if ye_cur is not None and A_eq is not None:
            g += np.asarray(A_eq.T.dot(ye_cur), dtype=np.float64).reshape(-1)
            ga += np.asarray(np.abs(A_eq).T.dot(np.abs(ye_cur)), dtype=np.float64).reshape(-1)
        if yu_cur is not None and A_ub is not None:
            g += np.asarray(A_ub.T.dot(yu_cur), dtype=np.float64).reshape(-1)
            ga += np.asarray(np.abs(A_ub).T.dot(np.abs(yu_cur)), dtype=np.float64).reshape(-1)
        return g, ga, c_arr - g

    grad, grad_abs, r_vec = _compute_grad_and_r(yeq, yub_neg)

    # Step A: Exact x_act_def equality-multiplier shift (r_x_new >= 0 strictly!)
    if (
        yeq is not None
        and x_act_eq_slice is not None
        and x_act_var_slice is not None
    ):
        r0_x, r1_x = x_act_eq_slice
        v0_x, v1_x = x_act_var_slice
        if (r1_x - r0_x) == (v1_x - v0_x) and (r1_x - r0_x) > 0 and np.all(c_arr[v0_x:v1_x] == 0.0):
            for _pass_a in range(3):
                delta_x = np.minimum(0.0, r_vec[v0_x:v1_x])
                if not bool(np.any(delta_x < 0.0)):
                    break
                mult_a = 1.0 if _pass_a == 0 else (1.0 + 1.0e-12)
                yeq[r0_x:r1_x] += delta_x * mult_a
                grad, grad_abs, r_vec = _compute_grad_and_r(yeq, yub_neg)

    # Step B: Exact zero-RHS epigraph dual absorption + theta rescaling (valid iff c == e_{lam_var_idx})
    if (
        yub_neg is not None
        and bub is not None
        and A_ub is not None
        and lam_var_idx is not None
        and epigraph_ub_slices
        and 0 <= lam_var_idx < n_full
        and bounds[lam_var_idx][0] == 0.0
        and abs(float(c_arr[lam_var_idx]) - 1.0) <= 1.0e-15
        and float(np.max(np.abs(np.delete(c_arr, lam_var_idx)), initial=0.0)) == 0.0
    ):
        A_ub_csr = A_ub if isinstance(A_ub, csr_matrix) else A_ub.tocsr()
        for _pass_b in range(3):
            yub_changed = False
            mult_b = 1.0 if _pass_b == 0 else (1.0 + 1.0e-12)
            for r0_e, r1_e in epigraph_ub_slices:
                for ri in range(r0_e, r1_e):
                    if abs(float(bub[ri])) > 1.0e-15:
                        continue
                    row_start = int(A_ub_csr.indptr[ri])
                    row_end = int(A_ub_csr.indptr[ri + 1])
                    if row_end - row_start != 2:
                        continue
                    c0, c1 = int(A_ub_csr.indices[row_start]), int(A_ub_csr.indices[row_start + 1])
                    v0, v1 = float(A_ub_csr.data[row_start]), float(A_ub_csr.data[row_start + 1])
                    if c1 == lam_var_idx:
                        var_k, a_var, a_lam = c0, v0, v1
                    elif c0 == lam_var_idx:
                        var_k, a_var, a_lam = c1, v1, v0
                    else:
                        continue
                    if a_var <= 0.0 or a_lam >= 0.0 or not keep_mask[var_k]:
                        continue
                    _lo_k, hi_k = bounds[var_k]
                    if hi_k is not None and math.isfinite(float(hi_k)):
                        continue
                    rk_e = float(r_vec[var_k])
                    if rk_e < 0.0:
                        yub_neg[ri] += (rk_e / a_var) * mult_b
                        yub_changed = True
            if not yub_changed:
                break
            grad, grad_abs, r_vec = _compute_grad_and_r(yeq, yub_neg)
        for _pass_t in range(2):
            r_lam = float(r_vec[lam_var_idx])
            if r_lam >= 0.0:
                break
            mult_t = 1.0 if _pass_t == 0 else (1.0 + 1.0e-12)
            theta = 1.0 / (1.0 - r_lam * mult_t)
            if math.isfinite(theta) and 0.0 < theta < 1.0:
                if yeq is not None:
                    yeq *= theta
                yub_neg *= theta
                grad, grad_abs, r_vec = _compute_grad_and_r(yeq, yub_neg)
            else:
                break

    # Step C: Exact Phase-I artificial-slack theta rescaling (valid iff c[:phase1_art_start]==0, c[phase1_art_start:]==1)
    if (
        phase1_art_start is not None
        and 0 <= phase1_art_start < n_full
        and float(np.max(np.abs(c_arr[:phase1_art_start]), initial=0.0)) == 0.0
        and bool(np.all(np.abs(c_arr[phase1_art_start:] - 1.0) <= 1.0e-15))
    ):
        for _pass_p1 in range(2):
            min_r_art = float(np.min(r_vec[phase1_art_start:], initial=0.0))
            if min_r_art >= 0.0:
                break
            theta_p1 = 1.0 / (1.0 - min_r_art * (1.0 + 1.0e-12))
            if math.isfinite(theta_p1) and 0.0 < theta_p1 < 1.0:
                if yeq is not None:
                    yeq *= theta_p1
                if yub_neg is not None:
                    yub_neg *= theta_p1
                grad, grad_abs, r_vec = _compute_grad_and_r(yeq, yub_neg)
            else:
                break

        # Step C.2: Exact Phase-I strict dual-interior repair for unbounded primal variables
        # whose basis stationarity evaluates to tiny negative float roundoff (e.g. -1.3e-15)
        # when c_k == 0. A scaled dual (yeq*(1-eps), yub) or (yeq, yub*(1-eps)) is accepted
        # ONLY if it strictly eliminates EVERY negative residual on unbounded variables (r >= 0.0)
        # while maintaining yub <= 0 and r_art >= 0.0, yielding an exact weak-duality certificate.
        def _count_strict_unb_neg(rv: np.ndarray) -> int:
            cnt = 0
            for kk in np.flatnonzero(keep_mask).tolist():
                rkk = float(rv[kk])
                lo_k, hi_k = bounds[kk]
                if rkk > 0.0 and (lo_k is None or not math.isfinite(float(lo_k))):
                    cnt += 1
                elif rkk < 0.0:
                    hi_e = math.inf
                    if hi_k is not None and math.isfinite(float(hi_k)):
                        hi_e = min(hi_e, float(hi_k))
                    if valid_upper_bounds is not None and kk < valid_upper_bounds.size:
                        uv_k = float(valid_upper_bounds[kk])
                        if (
                            math.isfinite(uv_k)
                            and uv_k >= 0.0
                            and (lo_k is None or not math.isfinite(float(lo_k)) or uv_k >= float(lo_k) - 1.0e-12)
                        ):
                            hi_e = min(hi_e, uv_k)
                    if not math.isfinite(hi_e):
                        cnt += 1
            return cnt

        if _count_strict_unb_neg(r_vec) > 0:
            repaired_c2 = False
            for eps_c2 in (1.0e-12, 1.0e-11, 1.0e-10, 1.0e-9, 1.0e-8):
                candidates_c2: list[tuple[np.ndarray | None, np.ndarray | None]] = []
                if yeq is not None:
                    candidates_c2.append((yeq * (1.0 - eps_c2), yub_neg.copy() if yub_neg is not None else None))
                if yub_neg is not None:
                    candidates_c2.append((yeq.copy() if yeq is not None else None, yub_neg * (1.0 - eps_c2)))
                for ye_try, yu_try in candidates_c2:
                    g_t, ga_t, r_t = _compute_grad_and_r(ye_try, yu_try)
                    if (
                        ye_try is not None
                        and x_act_eq_slice is not None
                        and x_act_var_slice is not None
                    ):
                        r0_x, r1_x = x_act_eq_slice
                        v0_x, v1_x = x_act_var_slice
                        if (r1_x - r0_x) == (v1_x - v0_x) and (r1_x - r0_x) > 0 and np.all(c_arr[v0_x:v1_x] == 0.0):
                            for _pa in range(2):
                                dx_t = np.minimum(0.0, r_t[v0_x:v1_x])
                                if not bool(np.any(dx_t < 0.0)):
                                    break
                                ye_try[r0_x:r1_x] += dx_t * (1.0 if _pa == 0 else (1.0 + 1.0e-12))
                                g_t, ga_t, r_t = _compute_grad_and_r(ye_try, yu_try)
                    min_ra_t = float(np.min(r_t[phase1_art_start:], initial=0.0))
                    if min_ra_t < 0.0:
                        th_t = 1.0 / (1.0 - min_ra_t * (1.0 + 1.0e-12))
                        if math.isfinite(th_t) and 0.0 < th_t < 1.0:
                            if ye_try is not None:
                                ye_try *= th_t
                            if yu_try is not None:
                                yu_try *= th_t
                            g_t, ga_t, r_t = _compute_grad_and_r(ye_try, yu_try)
                    if _count_strict_unb_neg(r_t) == 0:
                        yeq, yub_neg, grad, grad_abs, r_vec = ye_try, yu_try, g_t, ga_t, r_t
                        repaired_c2 = True
                        break
                if repaired_c2:
                    break

    # Evaluate exact repaired dual base + conservative residual-to-objective correction (R6!)
    repaired_base = 0.0
    if yeq is not None and beq is not None:
        repaired_base += float(np.dot(yeq, beq))
    if yub_neg is not None and bub is not None:
        repaired_base += float(np.dot(yub_neg, bub))

    # Tight IEEE-754 float64 dot-product ULP roundoff bound (8 * eps_mach ~ 1.78e-15) ONLY for
    # detecting exact mathematical zero on unbounded variables; ANY real solver dual residual
    # (e.g. -1e-12, -1e-10, -1e-8) fails closed unless a mathematically valid finite bound exists!
    ulp_unit = 8.0 * float(np.finfo(np.float64).eps)
    lo_contrib = 0.0
    hi_explicit_contrib = 0.0
    residual_corr = 0.0
    unbounded_bad = 0
    unbounded_max_viol = 0.0
    for k in np.flatnonzero(keep_mask).tolist():
        rk = float(r_vec[k])
        ulp_tol_k = ulp_unit * (abs(float(c_arr[k])) + float(grad_abs[k]))
        lo, hi = bounds[k]
        if rk > 0.0:
            if lo is not None and math.isfinite(float(lo)):
                lo_contrib += float(lo) * rk
            elif rk > ulp_tol_k:
                unbounded_bad += 1
                unbounded_max_viol = max(unbounded_max_viol, rk)
        elif rk < 0.0:
            if hi is not None and math.isfinite(float(hi)):
                # Explicit LP finite upper bound: legitimate dual term hi * sU (not a numerical residual!)
                hi_explicit_contrib += float(hi) * rk
            else:
                # Unbounded variable in LP: accept ONLY a mathematically valid derived bound >= lo!
                uv_ok = math.inf
                if valid_upper_bounds is not None and k < valid_upper_bounds.size:
                    uv = float(valid_upper_bounds[k])
                    if (
                        math.isfinite(uv)
                        and uv >= 0.0
                        and (lo is None or not math.isfinite(float(lo)) or uv >= float(lo) - 1.0e-12)
                    ):
                        uv_ok = uv
                if math.isfinite(uv_ok):
                    residual_corr += uv_ok * rk
                elif (-rk) > ulp_tol_k:
                    unbounded_bad += 1
                    unbounded_max_viol = max(unbounded_max_viol, -rk)

    repaired_dual_uncorrected = repaired_base + lo_contrib + hi_explicit_contrib
    d_cert = repaired_dual_uncorrected + residual_corr
    repaired_dfeas = unbounded_max_viol
    if unbounded_bad > 0 or not math.isfinite(d_cert):
        return _CertifiedDualAudit(
            d_cert=math.nan,
            raw_dual=raw_dual,
            raw_pd_gap=pd_gap,
            raw_dfeas=dfeas,
            repaired_dual_obj=repaired_dual_uncorrected,
            repaired_dfeas=repaired_dfeas,
            residual_correction=residual_corr,
            unbounded_bad=unbounded_bad,
            r_vec=r_vec,
            yeq=yeq,
            yub_neg=yub_neg,
        )
    return _CertifiedDualAudit(
        d_cert=d_cert,
        raw_dual=raw_dual,
        raw_pd_gap=pd_gap,
        raw_dfeas=dfeas,
        repaired_dual_obj=repaired_dual_uncorrected,
        repaired_dfeas=0.0,
        residual_correction=residual_corr,
        unbounded_bad=0,
        r_vec=r_vec,
        yeq=yeq,
        yub_neg=yub_neg,
    )


def _reconstruct_certified_dual_bound_with_rc(
    *,
    c: np.ndarray,
    A_eq: csr_matrix | csc_matrix | None,
    b_eq: np.ndarray | None,
    A_ub: csr_matrix | csc_matrix | None,
    b_ub: np.ndarray | None,
    bounds: Sequence[tuple[float | None, float | None]],
    res: Any,
    valid_upper_bounds: np.ndarray | None = None,
    x_act_eq_slice: tuple[int, int] | None = None,
    x_act_var_slice: tuple[int, int] | None = None,
    epigraph_ub_slices: Sequence[tuple[int, int]] | None = None,
    lam_var_idx: int | None = None,
    phase1_art_start: int | None = None,
) -> tuple[float, float, float, float, int, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Backward-compatible 8-tuple wrapper around ``_reconstruct_certified_dual_audit``."""
    aud = _reconstruct_certified_dual_audit(
        c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub,
        bounds=bounds, res=res, valid_upper_bounds=valid_upper_bounds,
        x_act_eq_slice=x_act_eq_slice, x_act_var_slice=x_act_var_slice,
        epigraph_ub_slices=epigraph_ub_slices, lam_var_idx=lam_var_idx,
        phase1_art_start=phase1_art_start,
    )
    return aud.d_cert, aud.raw_dual, aud.raw_pd_gap, aud.raw_dfeas, aud.unbounded_bad, aud.r_vec, aud.yeq, aud.yub_neg


def _wrap_certified_dual_res(
    res: Any,
    yeq_cert: np.ndarray | None,
    yub_cert: np.ndarray | None,
    r_vec_cert: np.ndarray | None = None,
) -> Any:
    """Return a lightweight non-mutating wrapper exposing certified ``(yeq_cert, yub_cert, r_vec_cert)`` to pricing."""
    from types import SimpleNamespace

    eq_ns = (
        SimpleNamespace(marginals=yeq_cert)
        if yeq_cert is not None
        else getattr(res, "eqlin", None)
    )
    ub_ns = (
        SimpleNamespace(marginals=yub_cert)
        if yub_cert is not None
        else getattr(res, "ineqlin", None)
    )
    return SimpleNamespace(
        eqlin=eq_ns,
        ineqlin=ub_ns,
        full_lower_marginals=(
            r_vec_cert if r_vec_cert is not None else getattr(res, "full_lower_marginals", None)
        ),
        full_upper_marginals=getattr(res, "full_upper_marginals", None),
    )


def reconstruct_certified_dual_bound(
    *,
    c: np.ndarray,
    A_eq: csr_matrix | csc_matrix | None,
    b_eq: np.ndarray | None,
    A_ub: csr_matrix | csc_matrix | None,
    b_ub: np.ndarray | None,
    bounds: Sequence[tuple[float | None, float | None]],
    res: Any,
    valid_upper_bounds: np.ndarray | None = None,
) -> tuple[float, float, float, float, int]:
    """Conservative dual-feasible lower bound accounting for EVERY stationarity residual (R6).

    Returns ``(dual_obj_certified, dual_obj_raw, primal_dual_gap, dual_feas_err, unbounded_neg_rc_count)``.
    """
    aud = _reconstruct_certified_dual_audit(
        c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub,
        bounds=bounds, res=res, valid_upper_bounds=valid_upper_bounds,
    )
    return aud.d_cert, aud.raw_dual, aud.raw_pd_gap, aud.raw_dfeas, aud.unbounded_bad


def compute_lp_conditioning_census(
    *,
    A_eq: csr_matrix | None,
    b_eq: np.ndarray | None,
    eq_meta: Sequence[tuple[str, int, int, float]],
    eq_row_scales: Mapping[str, np.ndarray],
    A_ub: csr_matrix | None,
    b_ub: np.ndarray | None,
    ub_meta: Sequence[tuple[str, int, int, float]],
    ub_row_scales: Mapping[str, np.ndarray],
    x_sol: np.ndarray | None = None,
    valid_var_upper_bounds: np.ndarray | None = None,
    flow_unit_scale_S: float = 1.0,
) -> tuple[dict[str, object], ...]:
    """R5 per-row-family matrix conditioning, residual, and HiGHS dropped-coefficient impact census."""
    records: list[dict[str, object]] = []
    x_abs = np.abs(np.asarray(x_sol, dtype=np.float64).reshape(-1)) if (x_sol is not None and np.all(np.isfinite(x_sol))) else None
    u_vec = np.asarray(valid_var_upper_bounds, dtype=np.float64).reshape(-1) if valid_var_upper_bounds is not None else None

    def _audit_block(
        kind: str,
        mat: csr_matrix | None,
        rhs: np.ndarray | None,
        meta: Sequence[tuple[str, int, int, float]],
        scales_map: Mapping[str, np.ndarray],
    ) -> None:
        if mat is None or rhs is None or mat.shape[0] == 0:
            return
        res_all: np.ndarray | None = None
        if x_sol is not None and np.all(np.isfinite(x_sol)):
            raw_diff = np.asarray(mat.dot(x_sol), dtype=np.float64).reshape(-1) - rhs
            res_all = np.abs(raw_diff) if kind == "eq" else np.maximum(0.0, raw_diff)
        for tag, r0, r1, scalar_rsc in meta:
            nr = r1 - r0
            if nr <= 0:
                continue
            sub = mat[r0:r1, :].tocsr()
            sc_vec = scales_map.get(tag)
            if sc_vec is None or sc_vec.size != nr:
                sc_vec = np.full(nr, float(scalar_rsc), dtype=np.float64)
            max_drop_coeff = 0.0
            drop_sol_sc = 0.0
            drop_sol_unsc = 0.0
            drop_bnd_sc = 0.0
            drop_bnd_unsc = 0.0
            drop_unb_cnt = 0
            if sub.nnz > 0:
                abs_d = np.abs(sub.data)
                nz_pos = abs_d[abs_d > 0.0]
                min_nz = float(nz_pos.min()) if nz_pos.size else 0.0
                max_nz = float(nz_pos.max()) if nz_pos.size else 0.0
                lt_mask = (abs_d > 0.0) & (abs_d < 1.0e-9)
                below_1e9 = int(np.sum(lt_mask))
                if below_1e9 > 0:
                    max_drop_coeff = float(np.max(abs_d[lt_mask]))
                    sub_coo = sub.tocoo()
                    c_abs = np.abs(sub_coo.data)
                    c_lt = (c_abs > 0.0) & (c_abs < 1.0e-9)
                    d_rows = sub_coo.row[c_lt]
                    d_cols = sub_coo.col[c_lt]
                    d_vals = c_abs[c_lt]
                    if x_abs is not None and x_abs.size == sub.shape[1]:
                        imp_sol = np.zeros(nr, dtype=np.float64)
                        np.add.at(imp_sol, d_rows, d_vals * x_abs[d_cols])
                        drop_sol_sc = float(np.max(imp_sol, initial=0.0))
                        drop_sol_unsc = float(np.max(imp_sol * sc_vec, initial=0.0))
                    if u_vec is not None and u_vec.size == sub.shape[1]:
                        u_sel = u_vec[d_cols]
                        fin_u = np.isfinite(u_sel) & (u_sel >= 0.0)
                        drop_unb_cnt = int(np.sum(~fin_u))
                        if drop_unb_cnt > 0:
                            drop_bnd_sc = math.inf
                            drop_bnd_unsc = math.inf
                        else:
                            imp_bnd = np.zeros(nr, dtype=np.float64)
                            np.add.at(imp_bnd, d_rows, d_vals * u_sel)
                            drop_bnd_sc = float(np.max(imp_bnd, initial=0.0))
                            drop_bnd_unsc = float(np.max(imp_bnd * sc_vec, initial=0.0))
                    else:
                        drop_bnd_sc = math.nan
                        drop_bnd_unsc = math.nan
            else:
                min_nz = 0.0
                max_nz = 0.0
                below_1e9 = 0
            max_sc_res = math.nan
            max_unsc_res = math.nan
            if res_all is not None:
                blk_r = res_all[r0:r1]
                max_sc_res = float(np.max(blk_r, initial=0.0))
                max_unsc_res = float(np.max(blk_r * sc_vec, initial=0.0))
            records.append({
                "constraint_kind": kind,
                "row_family": tag,
                "row_count": int(nr),
                "nnz": int(sub.nnz),
                "min_abs_nz": min_nz,
                "max_abs_nz": max_nz,
                "count_below_1e9": below_1e9,
                "max_dropped_coeff": max_drop_coeff,
                "min_row_scale": float(np.min(sc_vec)),
                "max_row_scale": float(np.max(sc_vec)),
                "max_scaled_resid": max_sc_res,
                "max_unscaled_resid": max_unsc_res,
                "max_dropped_row_impact_at_sol_scaled": drop_sol_sc,
                "max_dropped_row_impact_at_sol_unscaled": drop_sol_unsc,
                "max_dropped_row_impact_bound_scaled": drop_bnd_sc,
                "max_dropped_row_impact_bound_unscaled": drop_bnd_unsc,
                "dropped_on_unbounded_var_count": int(drop_unb_cnt),
                "flow_unit_scale_S": float(flow_unit_scale_S),
            })

    _audit_block("eq", A_eq, b_eq, eq_meta, eq_row_scales)
    _audit_block("ub", A_ub, b_ub, ub_meta, ub_row_scales)
    return tuple(records)


def _min_local_dual_ab(
    nu_v: float,
    dh_v: float,
    dists: np.ndarray,
    neg_rc: np.ndarray,
) -> tuple[float, float]:
    """Solve exact 2-variable cell dual: ``min_{a,b >= 0} (nu*a + dh*b)`` s.t. ``a + b*d_o >= neg_rc_o``.

    Uses the exact upper concave envelope of ``(d_o, neg_rc_o)`` evaluated at
    ``d* = dh / nu`` with an explicit feasibility safety check guaranteeing
    ``a + b * dists >= neg_rc`` for every peer option ``o``.
    """
    if dists.size == 0 or float(np.max(neg_rc)) <= 0.0:
        return 0.0, 0.0
    d_star = dh_v / max(nu_v, 1.0e-15)
    pts = [(0.0, 0.0)] + sorted(zip(dists.tolist(), neg_rc.tolist(), strict=True))
    hull: list[tuple[float, float]] = []
    for x, y in pts:
        while hull and hull[-1][1] <= y and abs(hull[-1][0] - x) < 1.0e-15:
            hull.pop()
        if hull and abs(hull[-1][0] - x) < 1.0e-15:
            continue
        while len(hull) >= 2:
            x1, y1 = hull[-2]
            x2, y2 = hull[-1]
            if (y2 - y1) * (x - x2) <= (y - y2) * (x2 - x1):
                hull.pop()
            else:
                break
        hull.append((x, y))
    mono: list[tuple[float, float]] = [hull[0]]
    for x, y in hull[1:]:
        if y > mono[-1][1] + 1.0e-15:
            mono.append((x, y))
    if d_star >= mono[-1][0]:
        a_opt, b_opt = float(mono[-1][1]), 0.0
    else:
        a_opt, b_opt = float(np.max(neg_rc)), 0.0
        for idx in range(len(mono) - 1):
            x1, y1 = mono[idx]
            x2, y2 = mono[idx + 1]
            if x1 <= d_star <= x2:
                b_opt = (y2 - y1) / max(x2 - x1, 1.0e-15)
                a_opt = max(0.0, y1 - b_opt * x1)
                break
    viol = float(np.max(neg_rc - (a_opt + b_opt * dists)))
    if viol > 0.0:
        a_opt += viol
    return max(0.0, a_opt), max(0.0, b_opt)


def _get_cell_peer_mats(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    j: int,
    opts_j_t: tuple[PeerRecipeOption, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Return cached vectorized ``(dB_mat, dist_arr, direct_pr_delta)`` for cell ``j``."""
    cached = ctx._peer_mat_cache.get(j)
    if cached is not None:
        return cached
    dB_mat = np.column_stack([o.db_col for o in opts_j_t])
    dist_arr = np.array([o.recipe_l1_dist for o in opts_j_t], dtype=np.float64)
    if ctx.comove_direct_intensities:
        base_pr = model.pressure_intensities[:, j : j + 1]
        pr_cols = [
            (o.pressure_intensities if o.source_type == RECIPE_SOURCE_SPATIAL else model.pressure_intensities[:, j])
            for o in opts_j_t
        ]
        direct_delta: np.ndarray | None = np.column_stack(pr_cols) - base_pr
    else:
        direct_delta = None
    out = (dB_mat, dist_arr, direct_delta)
    ctx._peer_mat_cache[j] = out
    return out


def _compute_zero_locked_dead_peer_mask(
    model: RcotModelInputs,
    env: RcotEnvelope,
    spec: RcotLPProblemSpec,
    flat_peers: Sequence[PeerRecipeOption],
) -> tuple[np.ndarray, np.ndarray | None]:
    """Identify peers algebraically forced to ``xi == 0`` across the ENTIRE full library.

    When signed directional recipe bounds are active and ``model.B0 >= 0``, any product ``p``
    with ``B0[p, j] <= 0`` and ``recipe_dir_plus[p, j] <= 0`` satisfies ``db[p, j, o'] = b_peer[p, o'] >= 0``
    for EVERY possible peer ``o'`` in the full library (active or omitted). Hence
    ``sum_{o'} db[p, j, o'] xi_{j, o'} <= 0`` forces ``xi_{j, o} == 0`` identically for every peer ``o``
    with ``db[p, j, o] > 0``. Eliminating these full-library-dead peers removes degenerate all-positive
    zero-RHS rows, prevents 1e15 dual rays and HiGHS postsolve blow-ups, and prevents dead omitted peers
    from polluting full-library pricing and Lagrangian bounds.
    """
    m = len(flat_peers)
    dead = np.zeros(m, dtype=bool)
    if not (
        spec.use_directional_recipe_bounds
        and env.recipe_dir_plus is not None
        and bool(np.all(model.B0 >= 0.0))
    ):
        return dead, None
    zero_locked = (model.B0 <= 0.0) & (env.recipe_dir_plus <= 0.0)
    for o_i, opt in enumerate(flat_peers):
        cj = int(opt.col_j)
        if bool(np.any(opt.db_col[zero_locked[:, cj]] > 0.0)):
            dead[o_i] = True
    return dead, zero_locked


@dataclass(frozen=True)
class _PricingAuditOutcome:
    """Structured outcome of one full-library pricing & adjoint-uncertainty audit (R7)."""

    max_act_dual_err: float
    max_act_abs_err: float
    min_rc_global: float
    neg_cell_count: int
    eta_raw: float
    eta_cert: float
    adj_res_inf: float
    rc_unc_slope: float
    lagrangian_dual_obj: float
    candidates: list[tuple[float, float, int, str]]
    eta_candidates: list[tuple[float, float, int, str]]


def _evaluate_rcot_pricing_audit(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    spec: RcotLPProblemSpec,
    *,
    res: Any,
    recon_x1: np.ndarray | None,
    phase1_mode: bool,
    pr_row_scales: np.ndarray,
    eq_meta: Sequence[tuple[str, int, int, float]],
    ub_meta: Sequence[tuple[str, int, int, float]],
    lazy_cut_cells: Sequence[int],
    lazy_zero_cells: Sequence[int],
    frozen_idx: np.ndarray,
    row_prod: np.ndarray,
    chi_all: np.ndarray,
    x0_prod: np.ndarray,
    cols_by_prod: Sequence[np.ndarray],
    bounds: Sequence[tuple[float | None, float | None]] | None = None,
    idx_pp: int = 0,
    idx_lam: int = 0,
    has_lam_var: bool = False,
    hp_p: np.ndarray | None = None,
    hm_p: np.ndarray | None = None,
    S_scale: float = 1.0,
    B_tilde: float = 0.0,
    rm_dual_base: float = math.nan,
    compute_lagrangian_bound: bool = False,
    lagrangian_iters: int = 5,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
    frozen_dx_idx: np.ndarray | None = None,
    frdx_row_scales: np.ndarray | None = None,
    W_frdx: np.ndarray | None = None,
    dir_pos_pairs: tuple[np.ndarray, np.ndarray] | None = None,
    dir_neg_pairs: tuple[np.ndarray, np.ndarray] | None = None,
    dir_pos_scales: np.ndarray | None = None,
    dir_neg_scales: np.ndarray | None = None,
    lazy_nn_scales: np.ndarray | None = None,
    lazy_zero_scales: np.ndarray | None = None,
    act_nn_scales: np.ndarray | None = None,
    frozen_scales: np.ndarray | None = None,
    dhist_scales: np.ndarray | None = None,
    sign_guard_scales: np.ndarray | None = None,
    hp_s: np.ndarray | None = None,
    hm_s: np.ndarray | None = None,
    r_fd_cert: np.ndarray | None = None,
    r_lam_cert: float | None = None,
    dead_peer_mask: np.ndarray | None = None,
    incumbent_fd_ub: np.ndarray | None = None,
) -> _PricingAuditOutcome:
    """Fail-closed active-peer dual check + full-library reduced-cost & uncertainty-adjusted Lagrangian bound (R1/R3/R7).

    Scans ALL eligible canonical options across ALL enabled recipe sources (spatial peers,
    own historical snapshots, nonnegative historical continuations) for BOTH active and
    inactive cells — including when the restricted seed starts empty (``m_peer == 0``).
    Quantifies rigorous absolute reduced-cost uncertainty via the Leontief transpose
    operator norm ``||(I - A_0^T)^{-1}||_inf * ||(I - A_0^T) w - p||_inf`` and incorporates
    it conservatively into both ``eta_cert`` and every Lagrangian bound iteration.
    """
    def _fail_outcome(d_err_v: float = math.inf, act_abs_v: float = math.nan) -> _PricingAuditOutcome:
        return _PricingAuditOutcome(
            max_act_dual_err=d_err_v,
            max_act_abs_err=act_abs_v,
            min_rc_global=math.nan,
            neg_cell_count=-1,
            eta_raw=math.nan,
            eta_cert=math.nan,
            adj_res_inf=math.nan,
            rc_unc_slope=math.nan,
            lagrangian_dual_obj=math.nan,
            candidates=[],
            eta_candidates=[],
        )

    n = model.x0.size
    k_act = ctx.active_cols.size
    m_peer = len(ctx.flat_peers)
    has_active_xi = m_peer > 0 and any(tag == "x_act_def" for tag, _, _, _ in eq_meta)
    m_xi_lp = m_peer if has_active_xi else 0
    if bounds is not None and m_xi_lp > 0:
        for o_i in range(m_xi_lp):
            exp_b = (0.0, 0.0) if (dead_peer_mask is not None and bool(dead_peer_mask[o_i])) else (0.0, None)
            if bounds[o_i] != exp_b:
                return _fail_outcome()
    pi_all = -np.asarray(res.eqlin.marginals, dtype=np.float64)
    mu_all = np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=np.float64))
    lm_xi = np.asarray(res.full_lower_marginals[:m_xi_lp], dtype=np.float64) if m_xi_lp > 0 else np.zeros(0, dtype=np.float64)

    n_pr = model.pressure_intensities.shape[0]
    n_prod = cast(tuple[int, int], model.R.shape)[0]
    p_vec = np.zeros(n, dtype=np.float64)
    p_frdx_exact = np.zeros(n, dtype=np.float64)
    w_frdx_add: np.ndarray | None = None
    pr_dual_weights = np.zeros(n_pr, dtype=np.float64)
    c_rec = 1.0 if ((not phase1_mode) and spec.objective == "min_recipe_turnover") else 0.0
    if (not phase1_mode) and spec.objective == "min_pressure":
        p_i = spec.objective_pressure_idx
        pr_dual_weights[p_i] += 1.0 / pr_row_scales[p_i]
        p_vec += model.pressure_intensities[p_i, :] / pr_row_scales[p_i]
        if spec.secondary_pressure_idx is not None and spec.augmecon_eps > 0.0:
            s_i = spec.secondary_pressure_idx
            pr_dual_weights[s_i] += spec.augmecon_eps / pr_row_scales[s_i]
            p_vec += spec.augmecon_eps * (model.pressure_intensities[s_i, :] / pr_row_scales[s_i])

    for tag, r0, r1, rsc in eq_meta:
        pi_blk = pi_all[r0:r1]
        if tag == "target":
            p_vec += np.asarray(spec.target_matrix.T.dot(pi_blk), dtype=np.float64).reshape(-1)
        elif tag == "frozen":
            p_vec[frozen_idx] += (
                pi_blk / frozen_scales if frozen_scales is not None else pi_blk
            )
        elif tag == "frozen_dx" and frozen_dx_idx is not None and frdx_row_scales is not None:
            pi_unscaled = pi_blk / frdx_row_scales
            p_frdx_exact[frozen_dx_idx] += pi_unscaled
            if W_frdx is not None and W_frdx.shape == (n, pi_unscaled.size):
                w_frdx_add = np.asarray(W_frdx @ pi_unscaled, dtype=np.float64).reshape(-1)
            else:
                p_vec[frozen_dx_idx] += pi_unscaled
        elif tag == "x_lazy_zero":
            p_vec[np.asarray(lazy_zero_cells, dtype=np.int64)] += (
                pi_blk / lazy_zero_scales if lazy_zero_scales is not None else pi_blk
            )
        elif tag.startswith("pr_eq_"):
            p_i = int(tag.split("_")[2])
            pr_dual_weights[p_i] += float(pi_blk[0]) / rsc
            p_vec += (float(pi_blk[0]) / rsc) * model.pressure_intensities[p_i, :]
        elif tag == "x_act_def":
            p_vec[ctx.active_cols] -= pi_blk

    mu_rec = 0.0
    mu_adopt = np.zeros(k_act, dtype=np.float64)
    mu_dhist = np.zeros(k_act, dtype=np.float64)
    delta_mu_dir: dict[int, np.ndarray] = {}
    for tag, r0, r1, rsc in ub_meta:
        mu_blk = mu_all[r0:r1]
        if tag == "x_act_nn":
            p_vec[ctx.active_cols] -= (
                mu_blk / act_nn_scales if act_nn_scales is not None else mu_blk
            )
        elif tag == "x_lazy_nn":
            p_vec[np.asarray(lazy_cut_cells, dtype=np.int64)] -= (
                mu_blk / lazy_nn_scales if lazy_nn_scales is not None else mu_blk
            )
        elif tag == "adopt_nu":
            mu_adopt = mu_blk
        elif tag == "local_dhist":
            mu_dhist = mu_blk / dhist_scales if dhist_scales is not None else mu_blk
        elif tag == "dir_rec_pos" and dir_pos_pairs is not None:
            p_arr, ap_arr = dir_pos_pairs
            mu_eff = mu_blk / dir_pos_scales if dir_pos_scales is not None else mu_blk
            nz_dir = np.flatnonzero(mu_eff > 0.0)
            for k_r in nz_dir.tolist():
                ap_i = int(ap_arr[k_r])
                vec = delta_mu_dir.get(ap_i)
                if vec is None:
                    vec = np.zeros(n_prod, dtype=np.float64)
                    delta_mu_dir[ap_i] = vec
                vec[int(p_arr[k_r])] += float(mu_eff[k_r])
        elif tag == "dir_rec_neg" and dir_neg_pairs is not None:
            p_arr, ap_arr = dir_neg_pairs
            mu_eff = mu_blk / dir_neg_scales if dir_neg_scales is not None else mu_blk
            nz_dir = np.flatnonzero(mu_eff > 0.0)
            for k_r in nz_dir.tolist():
                ap_i = int(ap_arr[k_r])
                vec = delta_mu_dir.get(ap_i)
                if vec is None:
                    vec = np.zeros(n_prod, dtype=np.float64)
                    delta_mu_dir[ap_i] = vec
                vec[int(p_arr[k_r])] -= float(mu_eff[k_r])
        elif tag == "H_rec":
            mu_rec = float(mu_blk[0])
        elif tag == "sign_guard" and spec.sign_guard_matrix is not None:
            mu_sg = mu_blk / sign_guard_scales if sign_guard_scales is not None else mu_blk
            p_vec -= np.asarray(spec.sign_guard_matrix.T.dot(mu_sg), dtype=np.float64).reshape(-1)
        elif tag.startswith("pr_ub_"):
            p_i = int(tag.split("_")[2])
            pr_dual_weights[p_i] += float(mu_blk[0]) / rsc
            p_vec += (float(mu_blk[0]) / rsc) * model.pressure_intensities[p_i, :]

    w_other, w0_ok, _ = solve_leontief_sparse(model.A0, p_vec, transpose=True, tol=1.0e-11)
    w_adj = (w_other + w_frdx_add) if w_frdx_add is not None else w_other
    if not w0_ok or not np.all(np.isfinite(w_adj)):
        return _fail_outcome()

    # R7: Rigorous absolute adjoint residual & Collatz-Wielandt operator-norm reduced-cost uncertainty bound!
    A0_T_csr = _cached_transpose_csr(model.A0)
    _, prod_t_ok, _, inv_norm_t_bound = _cached_z_cw_transpose(model.A0)
    p_tot_exact = (p_vec + p_frdx_exact) if w_frdx_add is not None else p_vec

    def _compute_rc_uncertainty_slope(w_eval: np.ndarray, p_rhs: np.ndarray) -> tuple[float, float]:
        res_adj = w_eval - np.asarray(A0_T_csr.dot(w_eval), dtype=np.float64).reshape(-1) - p_rhs
        adj_res = float(np.max(np.abs(res_adj), initial=0.0))
        if (not prod_t_ok) or (not math.isfinite(inv_norm_t_bound)) or (not math.isfinite(adj_res)):
            return adj_res, math.inf
        w_inf = float(np.max(np.abs(w_eval), initial=0.0))
        # ||U_j db||_1 <= ||db||_1 = d_o => |rc_exact - rc_hat| <= (||(I - A0^T)^{-1}||_inf * ||res_adj||_inf + eps_fp * ||w||_inf) * d_o
        slope = inv_norm_t_bound * adj_res + 1.0e-13 * w_inf
        return adj_res, slope

    adj_res_r0, rc_unc_slope_r0 = _compute_rc_uncertainty_slope(w_adj, p_tot_exact)

    # Active-peer reduced-cost identity check (both relative diagnostic AND absolute error, R7!)
    max_act_dual_err = 0.0
    max_act_abs_err = 0.0
    eta_act = 0.0
    if m_xi_lp > 0:
        for a_pos, items in _group_flat_peers_by_apos(ctx.flat_peers).items():
            uw = np.asarray(ctx.U_lift_mats[a_pos].T.dot(w_adj), dtype=np.float64).reshape(-1)
            d_dir = delta_mu_dir.get(a_pos)
            uw_eff = (uw + d_dir) if d_dir is not None else uw
            cj = int(ctx.active_cols[a_pos])
            base_pr = model.pressure_intensities[:, cj]
            ma = float(mu_adopt[a_pos])
            md = float(mu_dhist[a_pos])
            for o_i, opt in items:
                if dead_peer_mask is not None and bool(dead_peer_mask[o_i]):
                    continue
                rc_direct = (
                    float(np.dot(pr_dual_weights, opt.pressure_intensities - base_pr))
                    if (ctx.comove_direct_intensities and opt.source_type == RECIPE_SOURCE_SPATIAL)
                    else 0.0
                )
                rc_f = (
                    float(np.dot(uw_eff, opt.db_col))
                    + rc_direct
                    + (c_rec + mu_rec + md) * opt.recipe_l1_dist
                    + ma
                )
                term_scale = (
                    float(np.dot(np.abs(uw_eff), np.abs(opt.db_col)))
                    + abs(rc_direct)
                    + abs(c_rec + mu_rec + md) * opt.recipe_l1_dist
                    + abs(ma)
                )
                abs_diff = abs(rc_f - float(lm_xi[o_i]))
                max_act_abs_err = max(max_act_abs_err, abs_diff)
                err_o = abs_diff / max(1.0, abs(rc_f), abs(float(lm_xi[o_i])), term_scale)
                max_act_dual_err = max(max_act_dual_err, err_o)
                if rc_f < 0.0:
                    if opt.recipe_l1_dist <= 1.0e-12:
                        eta_act = math.inf
                    elif math.isfinite(eta_act):
                        eta_act = max(eta_act, (-rc_f) / opt.recipe_l1_dist)

    if max_act_dual_err > tols.pricing_dual_check_tol:
        return _fail_outcome(max_act_dual_err, max_act_abs_err)

    col_to_apos: dict[int, int] = {int(c): i for i, c in enumerate(ctx.active_cols.tolist())}
    active_key_set = {(int(o.col_j), str(o.option_id)) for o in ctx.flat_peers} if m_xi_lp > 0 else set()

    # Populate canonical multi-source peer caches across ALL eligible cells (spatial + historical snapshots + continuations!)
    eligible_cells: list[int] = []
    for j in range(n):
        pid = int(row_prod[j])
        if model.excluded_recipe_prod_mask[pid] or model.x0[j] <= 1.0e-12:
            continue
        opts_j_t = ctx._peer_cache.get(j)
        if opts_j_t is None:
            if env.delta_hist[j] <= 1.0e-12:
                continue
            opts_j_list = _eligible_options_for_model_col(
                model, j,
                cols_by_prod=cols_by_prod, row_prod=row_prod, chi_all=chi_all, x0_prod=x0_prod,
                peer_mode=ctx.peer_mode, min_peer_output=ctx.min_peer_output,
                min_peer_global_share=ctx.min_peer_global_share,
                min_nonzero_inputs=ctx.min_nonzero_inputs, max_peers=ctx.max_peers,
                comove_direct_intensities=ctx.comove_direct_intensities,
                recipe_sources=ctx.recipe_sources,
            )
            opts_j_t = tuple(opts_j_list)
            ctx._peer_cache[j] = opts_j_t
        elif env.delta_hist[j] <= 1.0e-12 and all(o.recipe_l1_dist > 1.0e-12 for o in opts_j_t):
            continue
        if opts_j_t:
            eligible_cells.append(j)
            _get_cell_peer_mats(model, ctx, j, opts_j_t)

    def _compute_fb(w_v: np.ndarray) -> np.ndarray:
        fb_v = np.zeros(n_prod, dtype=np.float64)
        for mp, (fb_r, fb_wt) in enumerate(ctx.fallback_shares):
            if fb_r.size:
                fb_v[mp] = float(np.dot(w_v[fb_r], fb_wt))
        return fb_v

    def _cell_uw(j: int, w_v: np.ndarray, fb_v: np.ndarray) -> np.ndarray:
        uw_j = fb_v.copy()
        lp_i, rp_i = int(ctx.S0_csc.indptr[j]), int(ctx.S0_csc.indptr[j + 1])
        if rp_i > lp_i:
            s_rows = ctx.S0_csc.indices[lp_i:rp_i]
            s_vals = ctx.S0_csc.data[lp_i:rp_i]
            s_prods = row_prod[s_rows]
            uw_j[np.unique(s_prods)] = 0.0
            np.add.at(uw_j, s_prods, w_v[s_rows] * s_vals)
        return uw_j

    # Round-0 scan at w_adj: exact reduced costs across ALL omitted canonical options of active and inactive cells!
    fb_w0 = _compute_fb(w_adj)
    candidates: list[tuple[float, float, int, str]] = []
    eta_candidates: list[tuple[float, float, int, str]] = []
    min_rc_global = 0.0
    eta_omit = 0.0
    neg_cell_count = 0

    alpha_base = np.zeros(n, dtype=np.float64)
    beta_base = np.zeros(n, dtype=np.float64)
    if k_act > 0 and m_xi_lp > 0:
        alpha_base[ctx.active_cols] = mu_adopt
        beta_base[ctx.active_cols] = mu_dhist

    alpha_ex = np.zeros(n, dtype=np.float64)
    beta_ex = np.zeros(n, dtype=np.float64)
    zero_locked_mat: np.ndarray | None = (
        (model.B0 <= 0.0) & (env.recipe_dir_plus <= 0.0)
        if (
            spec.use_directional_recipe_bounds
            and env.recipe_dir_plus is not None
            and bool(np.all(model.B0 >= 0.0))
        )
        else None
    )
    cell_live_mask: dict[int, np.ndarray] = {}

    for j in eligible_cells:
        opts_j_t = ctx._peer_cache[j]
        dB_j, dists_j, direct_j = ctx._peer_mat_cache[j]
        if zero_locked_mat is not None:
            zl_j = zero_locked_mat[:, j]
            live_j = (~np.any(dB_j[zl_j, :] > 0.0, axis=0)) if bool(np.any(zl_j)) else np.ones(len(opts_j_t), dtype=bool)
        else:
            live_j = np.ones(len(opts_j_t), dtype=bool)
        cell_live_mask[j] = live_j
        if not bool(np.any(live_j)):
            continue
        uw_j = _cell_uw(j, w_adj, fb_w0)
        ap_j = col_to_apos.get(j) if m_xi_lp > 0 else None
        if ap_j is not None and ap_j in delta_mu_dir:
            uw_eff_j = uw_j + delta_mu_dir[ap_j]
        else:
            uw_eff_j = uw_j
        rc_j = uw_eff_j @ dB_j + (c_rec + mu_rec + beta_base[j]) * dists_j + alpha_base[j]
        if direct_j is not None:
            rc_j = rc_j + (pr_dual_weights @ direct_j)

        best_rc_j = 0.0
        best_eta_j = 0.0
        best_omit_rc = 0.0
        best_omit_oi = -1
        best_eta_oi = -1
        zero_dist_hit = False
        is_act_col = ap_j is not None
        for oi, opt_o in enumerate(opts_j_t):
            if not bool(live_j[oi]):
                continue
            r_val = float(rc_j[oi])
            if is_act_col and (j, str(opt_o.option_id)) in active_key_set:
                continue
            if r_val < -1.0e-12:
                if float(dists_j[oi]) <= 1.0e-12:
                    zero_dist_hit = True
                    best_eta_j = math.inf
                    best_eta_oi = oi
                    if r_val < best_omit_rc:
                        best_omit_rc = r_val
                        best_omit_oi = oi
                else:
                    eta_o = (-r_val) / float(dists_j[oi])
                    if eta_o > best_eta_j:
                        best_eta_j = eta_o
                        best_eta_oi = oi
                    if r_val < best_omit_rc:
                        best_omit_rc = r_val
                        best_omit_oi = oi
            elif r_val < 0.0 and float(dists_j[oi]) > 1.0e-12:
                eta_o = (-r_val) / float(dists_j[oi])
                if eta_o > best_eta_j:
                    best_eta_j = eta_o
                    best_eta_oi = oi
            best_rc_j = min(best_rc_j, r_val)

        min_rc_global = min(min_rc_global, best_rc_j)
        eta_omit = math.inf if (not math.isfinite(eta_omit) or not math.isfinite(best_eta_j)) else max(eta_omit, best_eta_j)
        neg_need = np.maximum(0.0, -rc_j[live_j])
        if float(np.max(neg_need)) > 0.0:
            a_j, b_j = _min_local_dual_ab(spec.nu, float(env.delta_hist[j]), dists_j[live_j], neg_need)
            alpha_ex[j] = a_j
            beta_ex[j] = b_j
        else:
            a_j, b_j = 0.0, 0.0

        # Candidate selection uses tols.pricing_rc_tol; certification margin uses exact 0 + rc_unc_slope (R7!)
        if (zero_dist_hit or best_omit_rc < -tols.pricing_rc_tol) and best_omit_oi >= 0:
            neg_cell_count += 1
            if zero_dist_hit:
                prio = math.inf
            else:
                x_scale = max(float(recon_x1[j]) if recon_x1 is not None else 0.0, float(model.x0[j]))
                prio = (spec.nu * a_j + float(env.delta_hist[j]) * b_j) * x_scale
                if prio <= 0.0:
                    cap_frac = min(spec.nu, float(env.delta_hist[j]) / max(float(dists_j[best_omit_oi]), 1.0e-12))
                    prio = (-best_omit_rc) * cap_frac * x_scale
            candidates.append((prio, best_omit_rc, j, str(opts_j_t[best_omit_oi].option_id)))
        if best_eta_j > 0.0 and best_eta_oi >= 0:
            eta_candidates.append((best_eta_j, best_omit_rc, j, str(opts_j_t[best_eta_oi].option_id)))

    eta_total_raw = math.inf if (not math.isfinite(eta_act) or not math.isfinite(eta_omit)) else max(eta_act, eta_omit)
    eta_total_cert = (
        eta_total_raw + rc_unc_slope_r0
        if (math.isfinite(eta_total_raw) and math.isfinite(rc_unc_slope_r0))
        else math.inf
    )

    # Exact omitted-cell Lagrangian weak-duality lower bound over ALL eligible cells & canonical options!
    lagrangian_dual_obj = math.nan
    scalarized_press = (
        (not phase1_mode)
        and spec.objective == "min_pressure"
        and spec.secondary_pressure_idx is not None
        and spec.augmecon_eps > 0.0
    )
    can_run_lagrangian = (
        compute_lagrangian_bound
        and (not scalarized_press)
        and math.isfinite(rm_dual_base)
        and bounds is not None
        and getattr(res, "full_lower_marginals", None) is not None
        and getattr(res, "full_upper_marginals", None) is not None
        and lagrangian_iters >= 1
        and float(np.max(alpha_ex)) + float(np.max(beta_ex)) > 1.0e-15
    )
    if can_run_lagrangian and bounds is not None:
        p_idx_loc = np.flatnonzero(ctx.primary_product_mask)
        s_idx_loc = np.flatnonzero(~ctx.primary_product_mask)
        n_p_loc = p_idx_loc.size
        n_s_loc = s_idx_loc.size
        n_fd_vars = 2 * n_p_loc + 2 * n_s_loc
        fd_end = idx_pp + n_fd_vars
        fd_bounds = bounds[idx_pp:fd_end]
        lo_all_zero = all(lo == 0.0 for lo, _ in fd_bounds)
        lam_lo_ok = (not has_lam_var) or (bounds[idx_lam][0] == 0.0)
        if not (lo_all_zero and lam_lo_ok):
            can_run_lagrangian = False

    if can_run_lagrangian and bounds is not None:
        keep_fd = np.array([not (lo == 0.0 and hi == 0.0) for lo, hi in fd_bounds], dtype=bool)
        eff_hi_fd = np.full(n_fd_vars, math.inf, dtype=np.float64)
        for i_fd, (lo_fd, hi_fd) in enumerate(fd_bounds):
            if lo_fd == 0.0 and hi_fd == 0.0:
                eff_hi_fd[i_fd] = 0.0
            elif hi_fd is not None and math.isfinite(float(hi_fd)):
                eff_hi_fd[i_fd] = float(hi_fd)
        if incumbent_fd_ub is not None and incumbent_fd_ub.size == n_fd_vars:
            for i_fd in range(n_fd_vars):
                uv = float(incumbent_fd_ub[i_fd])
                if keep_fd[i_fd] and math.isfinite(uv) and uv >= 0.0:
                    eff_hi_fd[i_fd] = min(eff_hi_fd[i_fd], uv)
        fin_u = keep_fd & np.isfinite(eff_hi_fd)
        inf_u = keep_fd & (~fin_u)
        u_fin = np.where(fin_u, eff_hi_fd, 0.0)
        if r_fd_cert is not None and r_fd_cert.size == n_fd_vars and np.all(np.isfinite(r_fd_cert)):
            s_base_fd = np.asarray(r_fd_cert, dtype=np.float64).reshape(-1)
            sU_base_fd = np.where(fin_u, np.minimum(0.0, s_base_fd), 0.0)
        else:
            sL_fd = np.asarray(res.full_lower_marginals[idx_pp:fd_end], dtype=np.float64)
            sU_fd = np.asarray(res.full_upper_marginals[idx_pp:fd_end], dtype=np.float64)
            s_base_fd = sL_fd + sU_fd
            sU_base_fd = np.where(fin_u, sU_fd, 0.0)
        D_p_loc = model.D_fin[:, p_idx_loc]
        D_s_loc = model.D_fin[:, s_idx_loc]
        if has_lam_var:
            if r_lam_cert is not None and math.isfinite(float(r_lam_cert)):
                sL_lam = max(0.0, float(r_lam_cert))
            else:
                sL_lam = max(0.0, float(res.full_lower_marginals[idx_lam]))
        else:
            sL_lam = 0.0
        if has_lam_var and spec.stretch_mode == "common_epigraph" and hp_p is not None and hm_p is not None and hp_s is not None and hm_s is not None:
            lam_coeff_fd = np.concatenate([hp_p, hm_p, hp_s, hm_s])
        elif has_lam_var and hp_p is not None and hm_p is not None:
            lam_coeff_fd = np.concatenate([hp_p, hm_p, np.zeros(2 * n_s_loc, dtype=np.float64)])
        else:
            lam_coeff_fd = np.zeros(n_fd_vars, dtype=np.float64)
        nonneg_obj = bool(
            (not phase1_mode) and (has_lam_var or spec.objective == "min_recipe_turnover")
        )

        best_D_lag = -math.inf
        p_prev = p_vec.copy()
        w_other_cur = w_other.copy()
        w_cur = w_adj.copy()
        a_ex_cur = alpha_ex.copy()
        b_ex_cur = beta_ex.copy()
        for _it in range(lagrangian_iters):
            a_eval = a_ex_cur.copy()
            b_eval = b_ex_cur.copy()
            p_next = p_vec - spec.nu * a_eval - env.delta_hist * b_eval
            dp = p_next - p_prev
            if float(np.max(np.abs(dp), initial=0.0)) > 1.0e-15:
                dw_step, step_ok, _ = solve_leontief_sparse(model.A0, dp, transpose=True, tol=1.0e-11)
                if not step_ok or not np.all(np.isfinite(dw_step)):
                    break
                w_other_cur = w_other_cur + dw_step
                p_prev = p_next
            res_w = w_other_cur - np.asarray(A0_T_csr.dot(w_other_cur), dtype=np.float64).reshape(-1) - p_prev
            w_scale = max(1.0, float(np.max(np.abs(p_prev), initial=1.0)), float(np.max(np.abs(w_other_cur), initial=1.0)))
            if float(np.max(np.abs(res_w), initial=0.0)) > 1.0e-8 * w_scale:
                w_other_cur, full_ok, _ = solve_leontief_sparse(model.A0, p_prev, transpose=True, tol=1.0e-11)
                if not full_ok or not np.all(np.isfinite(w_other_cur)):
                    break
            w_cur = (w_other_cur + w_frdx_add) if w_frdx_add is not None else w_other_cur
            p_cur_tot = (p_prev + p_frdx_exact) if w_frdx_add is not None else p_prev
            _, rc_unc_it = _compute_rc_uncertainty_slope(w_cur, p_cur_tot)
            if not math.isfinite(rc_unc_it):
                break

            fb_c = _compute_fb(w_cur)
            eta_res = 0.0
            a_next = np.zeros(n, dtype=np.float64)
            b_next = np.zeros(n, dtype=np.float64)
            for j in eligible_cells:
                live_j = cell_live_mask[j]
                if not bool(np.any(live_j)):
                    continue
                dB_j_raw, dists_j_raw, direct_j_raw = ctx._peer_mat_cache[j]
                dB_j = dB_j_raw[:, live_j]
                dists_j = dists_j_raw[live_j]
                direct_j = direct_j_raw[:, live_j] if direct_j_raw is not None else None
                uw_j = _cell_uw(j, w_cur, fb_c)
                ap_j = col_to_apos.get(j) if m_xi_lp > 0 else None
                uw_eff_j = (uw_j + delta_mu_dir[ap_j]) if (ap_j is not None and ap_j in delta_mu_dir) else uw_j
                rc_after_base = uw_eff_j @ dB_j + (c_rec + mu_rec + beta_base[j]) * dists_j + alpha_base[j]
                if direct_j is not None:
                    rc_after_base = rc_after_base + (pr_dual_weights @ direct_j)
                rc_cur = rc_after_base + a_eval[j] + b_eval[j] * dists_j
                neg_cur = np.maximum(0.0, -rc_cur)
                if float(np.max(neg_cur)) > 0.0:
                    if bool(np.any((dists_j <= 1.0e-12) & (neg_cur > 0.0))):
                        eta_res = math.inf
                    elif math.isfinite(eta_res):
                        pos_d = dists_j > 1.0e-12
                        if np.any(pos_d):
                            eta_res = max(eta_res, float(np.max(neg_cur[pos_d] / dists_j[pos_d])))
                neg_need = np.maximum(0.0, -rc_after_base)
                if float(np.max(neg_need)) > 0.0:
                    a_j, b_j = _min_local_dual_ab(spec.nu, float(env.delta_hist[j]), dists_j, neg_need)
                    a_next[j] = a_j
                    b_next[j] = b_j

            if not math.isfinite(eta_res):
                a_ex_cur = a_next
                b_ex_cur = b_next
                continue

            eta_res_cert = eta_res + rc_unc_it
            # Exact shift in final-demand variable reduced costs from dw = w_cur - w_adj,
            # shifted conservatively by the adjoint infinity-norm error bound (||D_fin[:, p]||_1 <= 1).
            dw_tot = w_cur - w_adj
            d_p_v = np.asarray(D_p_loc.T.dot(dw_tot), dtype=np.float64).reshape(-1)
            d_s_v = np.asarray(D_s_loc.T.dot(dw_tot), dtype=np.float64).reshape(-1)
            fd_adj_unc = float(rc_unc_it) + (float(rc_unc_slope_r0) if math.isfinite(rc_unc_slope_r0) else 0.0)
            s_new_fd = s_base_fd + np.concatenate([d_p_v, -d_p_v, d_s_v, -d_s_v]) - fd_adj_unc

            sU_new_fd = np.where(fin_u, np.minimum(0.0, s_new_fd), 0.0)
            fd_dD = float(np.sum(u_fin * (sU_new_fd - sU_base_fd)))
            ex_cost = float(np.sum((spec.nu * a_eval + env.delta_hist * b_eval) * (model.x0 / S_scale)))
            D_raw = rm_dual_base - ex_cost + fd_dD - eta_res_cert * B_tilde

            if np.any(inf_u):
                neg_inf = np.where(inf_u, np.maximum(0.0, -s_new_fd), 0.0)
                if float(np.max(neg_inf)) > 0.0:
                    if has_lam_var and (not phase1_mode):
                        if np.all(lam_coeff_fd[neg_inf > 0.0] > 0.0):
                            d_gamma_lam = float(np.sum(neg_inf * lam_coeff_fd))
                            theta = 1.0 / (1.0 + max(0.0, d_gamma_lam - max(0.0, sL_lam)))
                            D_cand = max(0.0, theta * D_raw)
                        else:
                            D_cand = -math.inf
                    else:
                        D_cand = -math.inf
                else:
                    D_cand = max(0.0, D_raw) if nonneg_obj else D_raw
            else:
                D_cand = max(0.0, D_raw) if nonneg_obj else D_raw

            if math.isfinite(D_cand) and D_cand > best_D_lag:
                best_D_lag = D_cand

            a_ex_cur = a_next
            b_ex_cur = b_next
            if eta_res <= 1.0e-7:
                break

        if math.isfinite(best_D_lag):
            lagrangian_dual_obj = best_D_lag

    candidates.sort(key=lambda t: (-t[0], t[1]))
    eta_candidates.sort(key=lambda t: (-t[0], t[1]))
    return _PricingAuditOutcome(
        max_act_dual_err=max_act_dual_err,
        max_act_abs_err=max_act_abs_err,
        min_rc_global=min_rc_global,
        neg_cell_count=neg_cell_count,
        eta_raw=eta_total_raw,
        eta_cert=eta_total_cert,
        adj_res_inf=adj_res_r0,
        rc_unc_slope=rc_unc_slope_r0,
        lagrangian_dual_obj=lagrangian_dual_obj,
        candidates=candidates,
        eta_candidates=eta_candidates,
    )


def _extract_rcot_dual_summary(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    *,
    res: Any,
    eq_meta: Sequence[tuple[str, int, int, float]],
    ub_meta: Sequence[tuple[str, int, int, float]],
    eq_row_scales: Mapping[str, np.ndarray] | None = None,
    ub_row_scales: Mapping[str, np.ndarray] | None = None,
    conditioning_census: Sequence[dict[str, object]] | None = None,
) -> dict[str, object] | None:
    """Summarize binding recipe, directional, adoption, demand, frozen-dx, and target shadow prices in ORIGINAL units."""
    if (
        not hasattr(res, "eqlin") or res.eqlin is None
        or not hasattr(res, "ineqlin") or res.ineqlin is None
    ):
        return None
    pi_all = -np.asarray(res.eqlin.marginals, dtype=np.float64)
    mu_all = np.maximum(0.0, -np.asarray(res.ineqlin.marginals, dtype=np.float64))
    x0_tot = max(1.0e-12, float(np.sum(np.maximum(model.x0, 0.0))))
    x0_act = model.x0[ctx.active_cols]
    eq_sc = eq_row_scales or {}
    ub_sc = ub_row_scales or {}

    def _unscale(vec: np.ndarray, tag: str, sc_map: Mapping[str, np.ndarray], scalar_rsc: float) -> np.ndarray:
        sv = sc_map.get(tag)
        if sv is not None and sv.size == vec.size:
            return vec / sv
        if scalar_rsc != 1.0 and scalar_rsc > 0.0:
            return vec / scalar_rsc
        return vec

    out: dict[str, object] = {
        "mu_H_rec": 0.0,
        "adopt_nu_binding_count": 0,
        "adopt_nu_binding_x0_share": 0.0,
        "adopt_nu_max_dual": 0.0,
        "local_dhist_binding_count": 0,
        "local_dhist_binding_x0_share": 0.0,
        "local_dhist_max_dual": 0.0,
        "dir_rec_pos_binding_count": 0,
        "dir_rec_neg_binding_count": 0,
        "dir_rec_max_dual": 0.0,
        "primary_fd_binding_count": 0,
        "secondary_fd_binding_count": 0,
        "H_F_primary_binding": False,
        "H_F_secondary_binding": False,
        "H_F_all_binding": False,
        "va_floor_dual": 0.0,
        "frozen_dx_duals_max_abs": 0.0,
        "target_duals_max_abs": 0.0,
        "target_duals": [],
    }
    for tag, r0, r1, rsc in eq_meta:
        dvals = _unscale(pi_all[r0:r1], tag, eq_sc, rsc)
        if tag == "target":
            out["target_duals_max_abs"] = float(np.max(np.abs(dvals), initial=0.0))
            out["target_duals"] = [float(v) for v in dvals[:8]]
        elif tag == "frozen_dx":
            out["frozen_dx_duals_max_abs"] = float(np.max(np.abs(dvals), initial=0.0))
    for tag, r0, r1, rsc in ub_meta:
        mu_blk = _unscale(mu_all[r0:r1], tag, ub_sc, rsc)
        if tag == "H_rec":
            out["mu_H_rec"] = float(mu_blk[0])
        elif tag == "adopt_nu":
            b_m = mu_blk > 1.0e-7
            out["adopt_nu_binding_count"] = int(np.sum(b_m))
            out["adopt_nu_binding_x0_share"] = float(x0_act[b_m].sum()) / x0_tot
            out["adopt_nu_max_dual"] = float(np.max(mu_blk, initial=0.0))
        elif tag == "local_dhist":
            b_m = mu_blk > 1.0e-7
            out["local_dhist_binding_count"] = int(np.sum(b_m))
            out["local_dhist_binding_x0_share"] = float(x0_act[b_m].sum()) / x0_tot
            out["local_dhist_max_dual"] = float(np.max(mu_blk, initial=0.0))
        elif tag == "dir_rec_pos":
            out["dir_rec_pos_binding_count"] = int(np.sum(mu_blk > 1.0e-7))
            out["dir_rec_max_dual"] = max(float(out["dir_rec_max_dual"]), float(np.max(mu_blk, initial=0.0)))
        elif tag == "dir_rec_neg":
            out["dir_rec_neg_binding_count"] = int(np.sum(mu_blk > 1.0e-7))
            out["dir_rec_max_dual"] = max(float(out["dir_rec_max_dual"]), float(np.max(mu_blk, initial=0.0)))
        elif tag in ("pr_p_lam", "pr_n_lam"):
            out["primary_fd_binding_count"] = int(out["primary_fd_binding_count"]) + int(np.sum(mu_blk > 1.0e-7))
        elif tag in ("sec_p_lam", "sec_n_lam"):
            out["secondary_fd_binding_count"] = int(out["secondary_fd_binding_count"]) + int(np.sum(mu_blk > 1.0e-7))
        elif tag in ("H_F_p_lam", "H_F_p_cap"):
            out["H_F_primary_binding"] = bool(float(mu_blk[0]) > 1.0e-7)
        elif tag in ("H_F_s_lam", "H_F_s_cap"):
            out["H_F_secondary_binding"] = bool(float(mu_blk[0]) > 1.0e-7)
        elif tag in ("H_F_all_lam", "H_F_all_cap"):
            out["H_F_all_binding"] = bool(float(mu_blk[0]) > 1.0e-7)
        elif tag in ("va_nonneg", "va_floor"):
            out["va_floor_dual"] = float(mu_blk[0])
    if conditioning_census is not None:
        out["conditioning_census"] = list(conditioning_census)
    return out


def solve_rcot_lp(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    spec: RcotLPProblemSpec,
    *,
    max_lazy_rounds: int = 25,
    enable_pricing: bool = False,
    max_pricing_rounds: int = 20,
    pricing_batch_size: int = 40,
    pricing_mode: str = "peer",
    pricing_gap_abs_tol: float = 0.0,
    pricing_gap_rel_tol: float = 0.0,
    max_active_cols: int = 0,
    lagrangian_dual_iters: int = 5,
    dual_bound_check_interval: int = 3,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
    workers: int = 8,
) -> tuple[RcotSolveResult, RcotActiveContext]:
    """Solve one generic RCOT + final-demand LP with lazy cuts, validation, and quantitative Phase-I/II pricing."""
    t_wrap = perf_counter()
    try:
        return _solve_rcot_lp_core(
            model, ctx, env, spec,
            max_lazy_rounds=max_lazy_rounds,
            enable_pricing=enable_pricing,
            max_pricing_rounds=max_pricing_rounds,
            pricing_batch_size=pricing_batch_size,
            pricing_mode=pricing_mode,
            pricing_gap_abs_tol=pricing_gap_abs_tol,
            pricing_gap_rel_tol=pricing_gap_rel_tol,
            max_active_cols=max_active_cols,
            lagrangian_dual_iters=lagrangian_dual_iters,
            dual_bound_check_interval=dual_bound_check_interval,
            tols=tols,
            workers=workers,
        )
    except RuntimeError as exc:
        if "solve_adjoint_leontief_parallel" not in str(exc):
            raise
        n_p = int(np.sum(ctx.primary_product_mask))
        n_s = int(np.sum(~ctx.primary_product_mask))
        return (
            RcotSolveResult(
                status=f"solver_failed:adjoint_leontief_failed:{exc}",
                objective_value=math.nan,
                xi_opt=np.zeros(len(ctx.flat_peers), dtype=np.float64),
                dF_primary=np.zeros(n_p, dtype=np.float64),
                dF_secondary=np.zeros(n_s, dtype=np.float64),
                primary_stretch_opt=math.nan,
                reconstructed=None,
                validation=None,
                lazy_cut_rounds=0,
                lazy_cuts_added=0,
                pricing_checked=False,
                pricing_certified=False,
                pricing_dual_check_err=math.nan,
                pricing_min_reduced_cost=math.nan,
                pricing_neg_rc_count=0,
                pricing_rounds=0,
                pricing_added_cols=0,
                active_cols_final=int(ctx.active_cols.size),
                active_nonbaseline_options=0,
                solve_seconds=perf_counter() - t_wrap,
                peak_rss_mb=_peak_rss_mb(),
            ),
            ctx,
        )


def _solve_rcot_lp_core(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    spec: RcotLPProblemSpec,
    *,
    max_lazy_rounds: int = 25,
    enable_pricing: bool = False,
    max_pricing_rounds: int = 20,
    pricing_batch_size: int = 40,
    pricing_mode: str = "peer",
    pricing_gap_abs_tol: float = 0.0,
    pricing_gap_rel_tol: float = 0.0,
    max_active_cols: int = 0,
    lagrangian_dual_iters: int = 5,
    dual_bound_check_interval: int = 3,
    tols: RcotValidationTolerances = DEFAULT_RCOT_TOLERANCES,
    workers: int = 8,
) -> tuple[RcotSolveResult, RcotActiveContext]:
    """Solve one generic RCOT + final-demand LP with lazy cuts, validation, and quantitative Phase-I/II pricing."""
    t0 = perf_counter()
    if pricing_mode not in ("peer", "column"):
        raise ValueError(f"Unknown pricing_mode: {pricing_mode!r}; expected 'peer' or 'column'")
    if spec.stretch_mode not in ("legacy_split", "common_epigraph"):
        raise ValueError(f"Unknown stretch_mode: {spec.stretch_mode!r}; expected 'legacy_split' or 'common_epigraph'")
    is_common_mode = spec.stretch_mode == "common_epigraph"
    if spec.objective == "min_common_stretch" and not is_common_mode:
        raise ValueError("objective='min_common_stretch' requires stretch_mode='common_epigraph'")
    if is_common_mode and env.H_F_all is None:
        raise ValueError("stretch_mode='common_epigraph' requires env.H_F_all to be provided")

    S = flow_unit_scale(model.x0)
    n = model.x0.size
    n_prod = cast(tuple[int, int], model.R.shape)[0]
    if spec.use_directional_recipe_bounds:
        if env.recipe_dir_plus is None or env.recipe_dir_minus is None:
            raise ValueError("use_directional_recipe_bounds=True requires env.recipe_dir_plus and env.recipe_dir_minus")
        dp_chk = np.asarray(env.recipe_dir_plus, dtype=np.float64)
        dm_chk = np.asarray(env.recipe_dir_minus, dtype=np.float64)
        if dp_chk.shape != (n_prod, n) or dm_chk.shape != (n_prod, n):
            raise ValueError(
                f"Directional recipe bound arrays must have shape {(n_prod, n)}, "
                f"got plus={dp_chk.shape}, minus={dm_chk.shape}"
            )
        if not (bool(np.all(np.isfinite(dp_chk))) and bool(np.all(np.isfinite(dm_chk)))):
            raise ValueError("Directional recipe bound arrays must contain only finite entries")
        if float(np.min(dp_chk, initial=0.0)) < 0.0 or float(np.min(dm_chk, initial=0.0)) < 0.0:
            raise ValueError("Directional recipe bound arrays must be nonnegative everywhere")
    p_idx = np.flatnonzero(ctx.primary_product_mask)
    s_idx = np.flatnonzero(~ctx.primary_product_mask)
    n_p = p_idx.size
    n_s = s_idx.size
    frozen_idx = np.flatnonzero(model.frozen_zero_mask)
    n_fr = frozen_idx.size
    frozen_dx_idx = (
        np.flatnonzero(model.frozen_delta_x_mask)
        if model.frozen_delta_x_mask is not None
        else np.empty(0, dtype=np.int64)
    )
    n_frdx = frozen_dx_idx.size
    W_frdx_use: np.ndarray | None = None
    if n_frdx > 0:
        if model.W_frozen_dx is not None and model.W_frozen_dx.shape == (n, n_frdx):
            W_frdx_use = model.W_frozen_dx
        else:
            E_frdx = np.zeros((n, n_frdx), dtype=np.float64)
            E_frdx[frozen_dx_idx, np.arange(n_frdx)] = 1.0
            W_frdx_use = solve_adjoint_leontief_parallel(model.A0, E_frdx, workers=workers)
    n_pr = model.pressure_intensities.shape[0]
    d_fin_colsum = np.asarray(model.D_fin.sum(axis=0), dtype=np.float64).reshape(-1)
    has_lam_var = spec.objective in ("min_primary_stretch", "min_common_stretch")
    has_tau_var = spec.objective == "max_tau"
    has_scalar_var = has_lam_var or has_tau_var
    A0_csc_cached: csc_matrix | None = None
    internal_lp_solves = 0
    internal_phase1_solves = 0
    internal_pricing_evals = 0

    if spec.fixed_secondary_fd is not None:
        fixed_s_arr = np.asarray(spec.fixed_secondary_fd, dtype=np.float64).reshape(-1)
        if fixed_s_arr.size != n_s:
            raise ValueError(
                f"fixed_secondary_fd length ({fixed_s_arr.size}) must equal number of secondary products ({n_s})"
            )
    else:
        fixed_s_arr = None

    cur_ctx = ctx
    lazy_cut_cells: list[int] = []
    lazy_cut_W_rows: list[np.ndarray] = []
    lazy_zero_cells: list[int] = []
    lazy_zero_W_rows: list[np.ndarray] = []
    total_lazy_rounds = 0
    pricing_checked = False
    pricing_certified = False
    pricing_dual_err = math.nan
    pricing_max_act_abs_err = math.nan
    pricing_min_rc = math.nan
    pricing_neg_rc_count = 0
    pricing_eta_max = math.nan
    pricing_eta_max_raw = math.nan
    pricing_adj_res_inf = math.nan
    pricing_rc_unc_slope = math.nan
    pricing_rounds = 0
    pricing_added = 0
    phase1_attempted = False
    phase1_primal_obj = math.nan
    phase1_dual_lb = math.nan
    simplex_retry_done = False
    force_simplex_next = False

    row_prod = model.R.tocsc().indices
    chi_all = np.sum(model.B0, axis=0)
    x0_prod = np.asarray(model.R.dot(model.x0), dtype=np.float64).reshape(-1)
    cols_by_prod = [np.flatnonzero(row_prod == pid) for pid in range(n_prod)]

    def _expand_from_pool(
        ctx_in: RcotActiveContext,
        pool_in: Sequence[tuple[float, float, int, str]],
    ) -> tuple[RcotActiveContext, int]:
        """Expand ``ctx_in`` from ``pool_in`` respecting ``pricing_mode`` and optional ``max_active_cols`` cap.

        Uses canonical source-aware ``(col_j, option_id)`` tuples across all recipe sources (R1).
        When ``max_active_cols > 0`` and ``pricing_mode == 'peer'``, once
        ``active_cols.size`` reaches ``max_active_cols``, omitted options on
        already-active columns STILL enter (zero new rows), while new columns are
        capped.  The full-library Lagrangian dual bound ALWAYS audits all cells.
        """
        if not pool_in:
            return ctx_in, 0
        if pricing_mode == "peer":
            if max_active_cols > 0:
                act_set = {int(c) for c in ctx_in.active_cols.tolist()}
                new_col_budget = max(0, int(max_active_cols) - len(act_set))
                chosen_pairs: list[tuple[int, str]] = []
                added_new_cols: set[int] = set()
                for item in pool_in:
                    cj_i, opt_id_i = int(item[2]), normalize_option_id(item[3])
                    if cj_i in act_set or cj_i in added_new_cols:
                        chosen_pairs.append((cj_i, opt_id_i))
                    elif len(added_new_cols) < new_col_budget:
                        added_new_cols.add(cj_i)
                        chosen_pairs.append((cj_i, opt_id_i))
                    if len(chosen_pairs) >= pricing_batch_size:
                        break
            else:
                chosen_pairs = [(int(c[2]), normalize_option_id(c[3])) for c in pool_in[:pricing_batch_size]]
            if not chosen_pairs:
                return ctx_in, 0
            m_prev = len(ctx_in.flat_peers)
            ctx_out = expand_rcot_active_peers(model, ctx_in, chosen_pairs, workers=workers)
            return ctx_out, max(0, len(ctx_out.flat_peers) - m_prev)

        # Legacy column-level expansion
        act_set = {int(c) for c in ctx_in.active_cols.tolist()}
        cap_new = (
            max(0, int(max_active_cols) - len(act_set))
            if max_active_cols > 0
            else pricing_batch_size
        )
        limit = min(pricing_batch_size, cap_new)
        if limit <= 0:
            return ctx_in, 0
        enter_cols: list[int] = []
        seen_new: set[int] = set()
        for item in pool_in:
            cj_i = int(item[2])
            if cj_i not in act_set and cj_i not in seen_new:
                seen_new.add(cj_i)
                enter_cols.append(cj_i)
                if len(enter_cols) >= limit:
                    break
        if not enter_cols:
            return ctx_in, 0
        ctx_out = expand_rcot_active_context(model, ctx_in, enter_cols, workers=workers)
        return ctx_out, len(enter_cols)

    while True:
        k_act = cur_ctx.active_cols.size
        m_peer = len(cur_ctx.flat_peers)
        # R3: Separate full-library recipe eligibility from currently-seeded active xi columns so
        # an empty initial seed (m_peer == 0) NEVER disables full-library pricing or Phase-I pricing!
        recipes_enabled_full_lib = bool(
            spec.allow_recipes
            and spec.recipe_lambda > 0.0
            and env.H_rec_all > 0.0
            and bool(cur_ctx.recipe_sources)
        )
        use_rec = bool(recipes_enabled_full_lib and m_peer > 0)
        m_eff = m_peer if use_rec else 0
        k_aux = k_act if use_rec else 0
        idx_x = m_eff
        idx_pp = idx_x + k_aux
        idx_pn = idx_pp + n_p
        idx_sp = idx_pn + n_p
        idx_sn = idx_sp + n_s
        n_vars = idx_sn + n_s + (1 if has_scalar_var else 0)
        idx_lam = n_vars - 1
        idx_tau = n_vars - 1
        B_tilde = float(spec.recipe_lambda) * (env.H_rec_all / S) if recipes_enabled_full_lib else 0.0

        def _row_block(
            M_xi: np.ndarray | csr_matrix | None,
            M_p: np.ndarray,
            M_s: np.ndarray,
            M_x: csr_matrix | None = None,
            *,
            _use_rec: bool = use_rec,
            _m_eff: int = m_eff,
            _k_aux: int = k_aux,
            scalar_col: np.ndarray | None = None,
        ) -> csr_matrix:
            n_rows = int(M_p.shape[0])
            parts: list[csr_matrix] = []
            if _use_rec:
                parts.append(csr_matrix((n_rows, _m_eff)) if M_xi is None else csr_matrix(M_xi))
                parts.append(csr_matrix((n_rows, _k_aux)) if M_x is None else M_x)
            parts.extend([csr_matrix(M_p), csr_matrix(-M_p), csr_matrix(M_s), csr_matrix(-M_s)])
            if has_scalar_var:
                if scalar_col is None:
                    parts.append(csr_matrix((n_rows, 1)))
                else:
                    parts.append(csr_matrix(np.asarray(scalar_col, dtype=np.float64).reshape(n_rows, 1)))
            return hstack(parts, format="csr")

        eq_blocks: list[csr_matrix] = []
        eq_rhs: list[np.ndarray] = []
        eq_meta: list[tuple[str, int, int, float]] = []
        eq_row_scales: dict[str, np.ndarray] = {}
        eq_cursor = 0

        # 1. Target equality rows: C dx = target_rhs (or C dx - tau * target_rhs = 0 for max_tau)
        M_t_xi, M_t_p, M_t_s = _project_matrix_on_context(model, cur_ctx, spec.W_targets, use_rec=use_rec)
        rhs_t = np.asarray(spec.target_rhs, dtype=np.float64) / S
        if has_tau_var:
            eq_blocks.append(_row_block(M_t_xi, M_t_p, M_t_s, scalar_col=-rhs_t))
            eq_rhs.append(np.zeros_like(rhs_t))
        else:
            eq_blocks.append(_row_block(M_t_xi, M_t_p, M_t_s))
            eq_rhs.append(rhs_t)
        eq_meta.append(("target", eq_cursor, eq_cursor + rhs_t.size, 1.0))
        eq_cursor += rhs_t.size

        # 2. Frozen zero-output cells: x_{1,i} = 0 on frozen_zero_mask (per-row L_inf scaled!)
        frozen_scales: np.ndarray | None = None
        if n_fr > 0:
            blk_fr = _row_block(cur_ctx.M_frozen_xi if use_rec else None, cur_ctx.M_frozen_p, cur_ctx.M_frozen_s)
            fr_inf = np.asarray(np.abs(blk_fr).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
            frozen_scales = np.where(fr_inf > 1.0e-12, fr_inf, 1.0)
            inv_fr = csr_matrix((1.0 / frozen_scales, (np.arange(n_fr), np.arange(n_fr))), shape=(n_fr, n_fr))
            eq_blocks.append(cast(csr_matrix, inv_fr @ blk_fr))
            eq_rhs.append((-model.x0[frozen_idx] / S) / frozen_scales)
            eq_meta.append(("frozen", eq_cursor, eq_cursor + n_fr, 1.0))
            eq_row_scales["frozen"] = frozen_scales
            eq_cursor += n_fr

        # 2a. Frozen delta-x cells: Delta x_i = 0 (x_{1,i} = x_{0,i}) with mandatory per-row scaling!
        # Scale by row_inf * 1e-2 (L_inf = 100) so tiny indirect coefficients (~1e-11) stay above HiGHS's
        # small_matrix_value=1e-9 drop cutoff while avoiding 1e4 postsolve/dual-ratio-test blow-ups.
        frdx_row_scales = np.empty(0, dtype=np.float64)
        if n_frdx > 0 and W_frdx_use is not None:
            M_fdx_xi, M_fdx_p, M_fdx_s = _project_matrix_on_context(model, cur_ctx, W_frdx_use, use_rec=use_rec)
            blk_fdx = _row_block(M_fdx_xi, M_fdx_p, M_fdx_s)
            row_inf = np.asarray(np.abs(blk_fdx).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
            frdx_row_scales = np.where(row_inf > 1.0e-12, np.maximum(1.0e-12, row_inf * 1.0e-2), 1.0)
            inv_sc = csr_matrix((1.0 / frdx_row_scales, (np.arange(n_frdx), np.arange(n_frdx))), shape=(n_frdx, n_frdx))
            eq_blocks.append(cast(csr_matrix, inv_sc @ blk_fdx))
            eq_rhs.append(np.zeros(n_frdx, dtype=np.float64))
            eq_meta.append(("frozen_dx", eq_cursor, eq_cursor + n_frdx, 1.0))
            eq_row_scales["frozen_dx"] = frdx_row_scales
            eq_cursor += n_frdx

        # 2b. Lazy equality cuts enforcing x_{1,i} = 0 on baseline-inactive cells when allow_inactive_activation=False
        lazy_zero_scales: np.ndarray | None = None
        if lazy_zero_cells:
            W_lz = np.column_stack(lazy_zero_W_rows)
            M_z_xi, M_z_p, M_z_s = _project_matrix_on_context(model, cur_ctx, W_lz, use_rec=use_rec)
            blk_lz = _row_block(M_z_xi, M_z_p, M_z_s)
            lz_inf = np.asarray(np.abs(blk_lz).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
            lazy_zero_scales = np.where(lz_inf > 1.0e-12, lz_inf, 1.0)
            n_lz = len(lazy_zero_cells)
            inv_lz = csr_matrix((1.0 / lazy_zero_scales, (np.arange(n_lz), np.arange(n_lz))), shape=(n_lz, n_lz))
            eq_blocks.append(cast(csr_matrix, inv_lz @ blk_lz))
            eq_rhs.append((-model.x0[np.asarray(lazy_zero_cells, dtype=np.int64)] / S) / lazy_zero_scales)
            eq_meta.append(("x_lazy_zero", eq_cursor, eq_cursor + n_lz, 1.0))
            eq_row_scales["x_lazy_zero"] = lazy_zero_scales
            eq_cursor += n_lz

        # Pressure coefficient vectors and numerical row scales
        pr_vecs: list[np.ndarray] = []
        pr_row_scales = np.ones(n_pr, dtype=np.float64)
        for pr_i in range(n_pr):
            v = np.zeros(n_vars, dtype=np.float64)
            if use_rec:
                v[:m_eff] = cur_ctx.M_press_xi[pr_i, :]
            v[idx_pp:idx_pn] = cur_ctx.M_press_p[pr_i, :]
            v[idx_pn:idx_sp] = -cur_ctx.M_press_p[pr_i, :]
            v[idx_sp:idx_sn] = cur_ctx.M_press_s[pr_i, :]
            v[idx_sn : idx_sn + n_s] = -cur_ctx.M_press_s[pr_i, :]
            pr_vecs.append(v)
            pr_row_scales[pr_i] = max(1.0, float(np.max(np.abs(v), initial=1.0)))

        if spec.pressure_equalities:
            for pr_i, eq_val in spec.pressure_equalities.items():
                rsc = float(pr_row_scales[pr_i])
                eq_blocks.append(csr_matrix((pr_vecs[pr_i] / rsc).reshape(1, -1)))
                eq_rhs.append(np.array([float(eq_val) / (S * rsc)], dtype=np.float64))
                eq_meta.append((f"pr_eq_{pr_i}", eq_cursor, eq_cursor + 1, rsc))
                eq_cursor += 1

        ub_blocks: list[csr_matrix] = []
        ub_rhs: list[np.ndarray] = []
        ub_meta: list[tuple[str, int, int, float]] = []
        ub_row_scales: dict[str, np.ndarray] = {}
        ub_cursor = 0
        dir_pos_pairs: tuple[np.ndarray, np.ndarray] | None = None
        dir_neg_pairs: tuple[np.ndarray, np.ndarray] | None = None
        dir_pos_scales: np.ndarray | None = None
        dir_neg_scales: np.ndarray | None = None
        act_nn_scales: np.ndarray | None = None
        lazy_nn_scales: np.ndarray | None = None
        dhist_scales: np.ndarray | None = None
        sign_guard_scales: np.ndarray | None = None

        dead_peer_mask = (
            _compute_zero_locked_dead_peer_mask(model, env, spec, cur_ctx.flat_peers)[0]
            if use_rec
            else np.zeros(0, dtype=bool)
        )
        # 3 & 5. Active outputs & recipe adoption / local historical / signed directional / aggregate budget constraints
        if use_rec:
            eq_blocks.append(_row_block(
                -cur_ctx.M_act_xi, -cur_ctx.M_act_p, -cur_ctx.M_act_s,
                M_x=eye(k_act, format="csr"),
            ))
            eq_rhs.append(model.x0[cur_ctx.active_cols] / S)
            eq_meta.append(("x_act_def", eq_cursor, eq_cursor + k_act, 1.0))
            eq_cursor += k_act

            S_xi = coo_matrix(
                (np.ones(m_eff, dtype=np.float64), (cur_ctx.peer_act_idx, np.arange(m_eff))),
                shape=(k_act, m_eff),
            ).tocsr()
            z_tail = csr_matrix((k_act, n_vars - m_eff - k_aux))
            ub_blocks.append(hstack([S_xi, -spec.nu * eye(k_act, format="csr"), z_tail], format="csr"))
            ub_rhs.append(np.zeros(k_act, dtype=np.float64))
            ub_meta.append(("adopt_nu", ub_cursor, ub_cursor + k_act, 1.0))
            ub_cursor += k_act

            D_xi = coo_matrix(
                (cur_ctx.rec_dists, (cur_ctx.peer_act_idx, np.arange(m_eff))),
                shape=(k_act, m_eff),
            ).tocsr()
            dh = env.delta_hist[cur_ctx.active_cols]
            diag_neg_dh = csr_matrix((-dh, (np.arange(k_act), np.arange(k_act))), shape=(k_act, k_act))
            blk_dh = hstack([D_xi, diag_neg_dh, z_tail], format="csr")
            dh_inf = np.asarray(np.abs(blk_dh).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
            dhist_scales = np.where(dh_inf > 1.0e-12, dh_inf, 1.0)
            inv_dh = csr_matrix((1.0 / dhist_scales, (np.arange(k_act), np.arange(k_act))), shape=(k_act, k_act))
            ub_blocks.append(cast(csr_matrix, inv_dh @ blk_dh))
            ub_rhs.append(np.zeros(k_act, dtype=np.float64))
            ub_meta.append(("local_dhist", ub_cursor, ub_cursor + k_act, 1.0))
            ub_row_scales["local_dhist"] = dhist_scales
            ub_cursor += k_act

            # Signed coefficient-level directional recipe rows (rebuilt on every active-library expansion!)
            # Prunes algebraically implied rows (nu * max_o db_+ <= h_+) and per-row L_inf scales every row
            # keeping ALL exact nonzero entries of db_col (zero recipe noise-floor distortion!).
            if spec.use_directional_recipe_bounds and env.recipe_dir_plus is not None and env.recipe_dir_minus is not None:
                dp_rows: list[int] = []
                dp_cols: list[int] = []
                dp_vals: list[float] = []
                dp_p_list: list[int] = []
                dp_ap_list: list[int] = []
                dp_scale_list: list[float] = []

                dn_rows: list[int] = []
                dn_cols: list[int] = []
                dn_vals: list[float] = []
                dn_p_list: list[int] = []
                dn_ap_list: list[int] = []
                dn_scale_list: list[float] = []

                rp_cur = 0
                rn_cur = 0
                # R5: No recipe noise floor relaxing historical directions (exact 0.0 on zero bounds!)
                db_floor = 1.0e-15
                nu_eff = float(spec.nu)
                for a_pos, items in _group_flat_peers_by_apos(cur_ctx.flat_peers).items():
                    live_items = [(o_i, opt) for o_i, opt in items if not bool(dead_peer_mask[o_i])]
                    if not live_items:
                        continue
                    cj = int(cur_ctx.active_cols[a_pos])
                    o_idxs = [it[0] for it in live_items]
                    dB_a = np.column_stack([it[1].db_col for it in live_items])  # (P, n_live_opts)
                    mx_row = np.max(dB_a, axis=1)
                    mn_row = np.min(dB_a, axis=1)
                    hp_col = env.recipe_dir_plus[:, cj]
                    hm_col = env.recipe_dir_minus[:, cj]

                    # Upper rows: exact zero-bound enforcement (mx > 0 when hp == 0) + exact nonzero bounds
                    pos_p = np.flatnonzero((mx_row > db_floor) | ((hp_col <= 0.0) & (mx_row > 0.0)))
                    for pid_r in pos_p.tolist():
                        hp_v = float(hp_col[pid_r])
                        if hp_v > 0.0 and nu_eff * float(mx_row[pid_r]) <= hp_v * (1.0 - 1.0e-12):
                            continue
                        row_v = dB_a[pid_r, :]
                        nz = np.flatnonzero(row_v != 0.0)
                        if nz.size == 0:
                            continue
                        row_max = max(db_floor, float(np.max(np.abs(row_v[nz]))), hp_v)
                        min_nz = float(np.min(np.abs(row_v[nz])))
                        if hp_v > 0.0:
                            min_nz = min(min_nz, hp_v)
                        # Lift only the ~0.5% of rows with tiny entries < 1e-7 * row_max so HiGHS's 1e-9
                        # small-matrix cutoff does not drop negative entries and spawn 1e15 dual rays!
                        if min_nz < 1.0e-7 * row_max:
                            lift = max(1.0, min(1000.0, (1.0e-7 * row_max) / max(min_nz, db_floor)))
                            r_sc = row_max / lift
                        else:
                            r_sc = row_max
                        inv_r = 1.0 / r_sc
                        for kk in nz.tolist():
                            dp_rows.append(rp_cur)
                            dp_cols.append(int(o_idxs[kk]))
                            dp_vals.append(float(row_v[kk]) * inv_r)
                        if hp_v > 0.0:
                            dp_rows.append(rp_cur)
                            dp_cols.append(idx_x + a_pos)
                            dp_vals.append(-hp_v * inv_r)
                        dp_p_list.append(pid_r)
                        dp_ap_list.append(a_pos)
                        dp_scale_list.append(r_sc)
                        rp_cur += 1

                    # Lower rows: exact zero-bound enforcement (mn < 0 when hm == 0) + exact nonzero bounds
                    neg_p = np.flatnonzero((mn_row < -db_floor) | ((hm_col <= 0.0) & (mn_row < 0.0)))
                    for pid_r in neg_p.tolist():
                        hm_v = float(hm_col[pid_r])
                        if hm_v > 0.0 and nu_eff * float(-mn_row[pid_r]) <= hm_v * (1.0 - 1.0e-12):
                            continue
                        row_v = -dB_a[pid_r, :]
                        nz = np.flatnonzero(row_v != 0.0)
                        if nz.size == 0:
                            continue
                        row_max = max(db_floor, float(np.max(np.abs(row_v[nz]))), hm_v)
                        min_nz = float(np.min(np.abs(row_v[nz])))
                        if hm_v > 0.0:
                            min_nz = min(min_nz, hm_v)
                        if min_nz < 1.0e-7 * row_max:
                            lift = max(1.0, min(1000.0, (1.0e-7 * row_max) / max(min_nz, db_floor)))
                            r_sc = row_max / lift
                        else:
                            r_sc = row_max
                        inv_r = 1.0 / r_sc
                        for kk in nz.tolist():
                            dn_rows.append(rn_cur)
                            dn_cols.append(int(o_idxs[kk]))
                            dn_vals.append(float(row_v[kk]) * inv_r)
                        if hm_v > 0.0:
                            dn_rows.append(rn_cur)
                            dn_cols.append(idx_x + a_pos)
                            dn_vals.append(-hm_v * inv_r)
                        dn_p_list.append(pid_r)
                        dn_ap_list.append(a_pos)
                        dn_scale_list.append(r_sc)
                        rn_cur += 1

                if rp_cur > 0:
                    mat_dp = coo_matrix(
                        (np.asarray(dp_vals, dtype=np.float64), (np.asarray(dp_rows, dtype=np.int64), np.asarray(dp_cols, dtype=np.int64))),
                        shape=(rp_cur, n_vars),
                        dtype=np.float64,
                    ).tocsr()
                    ub_blocks.append(mat_dp)
                    ub_rhs.append(np.zeros(rp_cur, dtype=np.float64))
                    ub_meta.append(("dir_rec_pos", ub_cursor, ub_cursor + rp_cur, 1.0))
                    ub_cursor += rp_cur
                    dir_pos_pairs = (np.asarray(dp_p_list, dtype=np.int64), np.asarray(dp_ap_list, dtype=np.int64))
                    dir_pos_scales = np.asarray(dp_scale_list, dtype=np.float64)
                    ub_row_scales["dir_rec_pos"] = dir_pos_scales
                if rn_cur > 0:
                    mat_dn = coo_matrix(
                        (np.asarray(dn_vals, dtype=np.float64), (np.asarray(dn_rows, dtype=np.int64), np.asarray(dn_cols, dtype=np.int64))),
                        shape=(rn_cur, n_vars),
                        dtype=np.float64,
                    ).tocsr()
                    ub_blocks.append(mat_dn)
                    ub_rhs.append(np.zeros(rn_cur, dtype=np.float64))
                    ub_meta.append(("dir_rec_neg", ub_cursor, ub_cursor + rn_cur, 1.0))
                    ub_cursor += rn_cur
                    dir_neg_pairs = (np.asarray(dn_p_list, dtype=np.int64), np.asarray(dn_ap_list, dtype=np.int64))
                    dir_neg_scales = np.asarray(dn_scale_list, dtype=np.float64)
                    ub_row_scales["dir_rec_neg"] = dir_neg_scales

            ub_blocks.append(csr_matrix(
                (cur_ctx.rec_dists, (np.zeros(m_eff, dtype=np.int64), np.arange(m_eff))),
                shape=(1, n_vars),
            ))
            ub_rhs.append(np.array([B_tilde], dtype=np.float64))
            ub_meta.append(("H_rec", ub_cursor, ub_cursor + 1, 1.0))
            ub_cursor += 1
        else:
            blk_ann = _row_block(None, -cur_ctx.M_act_p, -cur_ctx.M_act_s)
            ann_inf = np.asarray(np.abs(blk_ann).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
            act_nn_scales = np.where(ann_inf > 1.0e-12, ann_inf, 1.0)
            inv_ann = csr_matrix((1.0 / act_nn_scales, (np.arange(k_act), np.arange(k_act))), shape=(k_act, k_act))
            ub_blocks.append(cast(csr_matrix, inv_ann @ blk_ann))
            ub_rhs.append((model.x0[cur_ctx.active_cols] / S) / act_nn_scales)
            ub_meta.append(("x_act_nn", ub_cursor, ub_cursor + k_act, 1.0))
            ub_row_scales["x_act_nn"] = act_nn_scales
            ub_cursor += k_act

        # 4. Lazy cutting planes for any previously violated inactive cell x_{1,i} >= 0 (per-row L_inf scaled!)
        if lazy_cut_cells:
            W_cuts = np.column_stack(lazy_cut_W_rows)  # (N, n_cuts)
            M_c_xi, M_c_p, M_c_s = _project_matrix_on_context(model, cur_ctx, W_cuts, use_rec=use_rec)
            blk_lnn = _row_block(None if M_c_xi is None else -M_c_xi, -M_c_p, -M_c_s)
            lnn_inf = np.asarray(np.abs(blk_lnn).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
            lazy_nn_scales = np.where(lnn_inf > 1.0e-12, lnn_inf, 1.0)
            n_lc = len(lazy_cut_cells)
            inv_lnn = csr_matrix((1.0 / lazy_nn_scales, (np.arange(n_lc), np.arange(n_lc))), shape=(n_lc, n_lc))
            ub_blocks.append(cast(csr_matrix, inv_lnn @ blk_lnn))
            ub_rhs.append((model.x0[np.asarray(lazy_cut_cells, dtype=np.int64)] / S) / lazy_nn_scales)
            ub_meta.append(("x_lazy_nn", ub_cursor, ub_cursor + n_lc, 1.0))
            ub_row_scales["x_lazy_nn"] = lazy_nn_scales
            ub_cursor += n_lc

        # 6. Optional linear sign guards G dx >= 0 (i.e. -G dx <= 0), per-row L_inf scaled!
        if spec.sign_guard_matrix is not None and spec.W_sign_guards is not None:
            M_g_xi, M_g_p, M_g_s = _project_matrix_on_context(model, cur_ctx, spec.W_sign_guards, use_rec=use_rec)
            n_g = spec.W_sign_guards.shape[1]
            blk_sg = _row_block(None if M_g_xi is None else -M_g_xi, -M_g_p, -M_g_s)
            sg_inf = np.asarray(np.abs(blk_sg).max(axis=1).toarray(), dtype=np.float64).reshape(-1)
            sign_guard_scales = np.where(sg_inf > 1.0e-12, sg_inf, 1.0)
            inv_sg = csr_matrix((1.0 / sign_guard_scales, (np.arange(n_g), np.arange(n_g))), shape=(n_g, n_g))
            ub_blocks.append(cast(csr_matrix, inv_sg @ blk_sg))
            ub_rhs.append(np.zeros(n_g, dtype=np.float64))
            ub_meta.append(("sign_guard", ub_cursor, ub_cursor + n_g, 1.0))
            ub_row_scales["sign_guard"] = sign_guard_scales
            ub_cursor += n_g

        # 7 & 9. Final-demand envelopes & variable bounds (common_epigraph OR legacy_split)
        hp_p = env.F_plus[p_idx] / S
        hm_p = env.F_minus[p_idx] / S
        hp_s = env.F_plus[s_idx] / S
        hm_s = env.F_minus[s_idx] / S
        exp_cap = spec.expansion_cap_mask
        prot_fl = spec.protected_floor_mask
        bounds: list[tuple[float | None, float | None]] = [(0.0, None)] * (m_eff + k_aux)
        if use_rec and dead_peer_mask.size == m_eff and bool(np.any(dead_peer_mask)):
            for o_dead in np.flatnonzero(dead_peer_mask).tolist():
                bounds[o_dead] = (0.0, 0.0)

        if is_common_mode:
            H_all_val = float(env.H_F_all) if env.H_F_all is not None else 0.0
            all_zero_grp = H_all_val <= 0.0
            p_zero_grp = all_zero_grp or (env.H_F_primary <= 0.0)
            s_zero_grp = all_zero_grp or (env.H_F_secondary <= 0.0)
            d_cap_fixed = None if has_lam_var else spec.common_stretch_cap

            # Primary f_p^+, f_p^- bounds
            act_pp_k: list[int] = []
            act_pn_k: list[int] = []
            for k_p in range(n_p):
                pid = int(p_idx[k_p])
                sgn = float(spec.primary_fd_sign_mask[k_p]) if spec.primary_fd_sign_mask is not None else 0.0
                if (
                    p_zero_grp
                    or sgn < 0.0
                    or (exp_cap is not None and bool(exp_cap[pid]))
                    or hp_p[k_p] <= 0.0
                    or x0_prod[pid] <= 1.0e-12
                    or d_fin_colsum[pid] <= 1.0e-12
                ):
                    bounds.append((0.0, 0.0))
                else:
                    hi = None if (has_lam_var or d_cap_fixed is None) else float(d_cap_fixed) * float(hp_p[k_p])
                    bounds.append((0.0, hi))
                    act_pp_k.append(k_p)
            for k_p in range(n_p):
                pid = int(p_idx[k_p])
                sgn = float(spec.primary_fd_sign_mask[k_p]) if spec.primary_fd_sign_mask is not None else 0.0
                max_y = float(model.F0_pos[pid]) / S
                if (
                    p_zero_grp
                    or sgn > 0.0
                    or (prot_fl is not None and bool(prot_fl[pid]))
                    or hm_p[k_p] <= 0.0
                    or max_y <= 0.0
                    or d_fin_colsum[pid] <= 1.0e-12
                ):
                    bounds.append((0.0, 0.0))
                else:
                    hi = max_y if (has_lam_var or d_cap_fixed is None) else min(max_y, float(d_cap_fixed) * float(hm_p[k_p]))
                    bounds.append((0.0, hi))
                    act_pn_k.append(k_p)

            # Secondary f_s^+, f_s^- bounds
            act_sp_k: list[int] = []
            act_sn_k: list[int] = []
            if fixed_s_arr is not None:
                sp_bnds: list[tuple[float, float]] = []
                sn_bnds: list[tuple[float, float]] = []
                for k_s in range(n_s):
                    pid = int(s_idx[k_s])
                    v_s = float(fixed_s_arr[k_s]) / S
                    max_y = float(model.F0_pos[pid]) / S
                    if v_s >= 0.0:
                        if (x0_prod[pid] <= 1.0e-12 or d_fin_colsum[pid] <= 1.0e-12) and v_s > 1.0e-12:
                            sp_bnds.append((v_s, 0.0))
                        elif exp_cap is not None and bool(exp_cap[pid]) and v_s > 1.0e-12:
                            sp_bnds.append((v_s, 0.0))
                        else:
                            sp_bnds.append((v_s, v_s))
                        sn_bnds.append((0.0, 0.0))
                    else:
                        neg_v = -v_s
                        if neg_v > max_y + 1.0e-12 or d_fin_colsum[pid] <= 1.0e-12 or (prot_fl is not None and bool(prot_fl[pid]) and neg_v > 1.0e-12):
                            sn_bnds.append((neg_v, 0.0))
                        else:
                            sn_bnds.append((neg_v, neg_v))
                        sp_bnds.append((0.0, 0.0))
                bounds.extend(sp_bnds)
                bounds.extend(sn_bnds)
            elif not spec.allow_secondary_fd or s_zero_grp:
                bounds.extend([(0.0, 0.0)] * (2 * n_s))
            else:
                for k_s in range(n_s):
                    pid = int(s_idx[k_s])
                    if (
                        (exp_cap is not None and bool(exp_cap[pid]))
                        or hp_s[k_s] <= 0.0
                        or x0_prod[pid] <= 1.0e-12
                        or d_fin_colsum[pid] <= 1.0e-12
                    ):
                        bounds.append((0.0, 0.0))
                    else:
                        hi = None if (has_lam_var or d_cap_fixed is None) else float(d_cap_fixed) * float(hp_s[k_s])
                        bounds.append((0.0, hi))
                        act_sp_k.append(k_s)
                for k_s in range(n_s):
                    pid = int(s_idx[k_s])
                    max_y = float(model.F0_pos[pid]) / S
                    if (
                        (prot_fl is not None and bool(prot_fl[pid]))
                        or hm_s[k_s] <= 0.0
                        or max_y <= 0.0
                        or d_fin_colsum[pid] <= 1.0e-12
                    ):
                        bounds.append((0.0, 0.0))
                    else:
                        hi = max_y if (has_lam_var or d_cap_fixed is None) else min(max_y, float(d_cap_fixed) * float(hm_s[k_s]))
                        bounds.append((0.0, hi))
                        act_sn_k.append(k_s)

            # Common-stretch inequality rows (P0.6: geometric-mean row scaling when h < 1e-3 so tiny h/S stays >> 1e-9!)
            if has_lam_var:
                def _append_fd_epigraph_block(tag_ep: str, k_list: list[int], col_base: int, h_arr: np.ndarray) -> None:
                    nonlocal ub_cursor
                    if not k_list:
                        return
                    nr = len(k_list)
                    h_sel = np.asarray(h_arr[k_list], dtype=np.float64)
                    ep_sc = np.where(h_sel < 1.0e-3, np.maximum(1.0e-6, np.sqrt(np.maximum(h_sel, 1.0e-18))), 1.0)
                    r_arr = np.arange(nr, dtype=np.int64)
                    c_arr = np.concatenate([col_base + np.asarray(k_list, dtype=np.int64), np.full(nr, idx_lam, dtype=np.int64)])
                    v_arr = np.concatenate([1.0 / ep_sc, -h_sel / ep_sc])
                    ub_blocks.append(coo_matrix((v_arr, (np.concatenate([r_arr, r_arr]), c_arr)), shape=(nr, n_vars)).tocsr())
                    ub_rhs.append(np.zeros(nr, dtype=np.float64))
                    ub_meta.append((tag_ep, ub_cursor, ub_cursor + nr, 1.0))
                    ub_row_scales[tag_ep] = ep_sc
                    ub_cursor += nr

                _append_fd_epigraph_block("pr_p_lam", act_pp_k, idx_pp, hp_p)
                _append_fd_epigraph_block("pr_n_lam", act_pn_k, idx_pn, hm_p)
                _append_fd_epigraph_block("sec_p_lam", act_sp_k, idx_sp, hp_s)
                _append_fd_epigraph_block("sec_n_lam", act_sn_k, idx_sn, hm_s)

                if not p_zero_grp:
                    h_gp = float(env.H_F_primary) / S
                    sc_gp = max(1.0e-6, math.sqrt(max(h_gp, 1.0e-18))) if h_gp < 1.0e-3 else 1.0
                    row_gp = np.zeros(n_vars, dtype=np.float64)
                    row_gp[idx_pp:idx_sp] = 1.0 / sc_gp
                    row_gp[idx_lam] = -h_gp / sc_gp
                    ub_blocks.append(csr_matrix(row_gp.reshape(1, -1)))
                    ub_rhs.append(np.zeros(1, dtype=np.float64))
                    ub_meta.append(("H_F_p_lam", ub_cursor, ub_cursor + 1, sc_gp))
                    ub_row_scales["H_F_p_lam"] = np.array([sc_gp], dtype=np.float64)
                    ub_cursor += 1
                if fixed_s_arr is None and spec.allow_secondary_fd and n_s > 0 and not s_zero_grp:
                    h_gs = float(env.H_F_secondary) / S
                    sc_gs = max(1.0e-6, math.sqrt(max(h_gs, 1.0e-18))) if h_gs < 1.0e-3 else 1.0
                    row_gs = np.zeros(n_vars, dtype=np.float64)
                    row_gs[idx_sp : idx_sn + n_s] = 1.0 / sc_gs
                    row_gs[idx_lam] = -h_gs / sc_gs
                    ub_blocks.append(csr_matrix(row_gs.reshape(1, -1)))
                    ub_rhs.append(np.zeros(1, dtype=np.float64))
                    ub_meta.append(("H_F_s_lam", ub_cursor, ub_cursor + 1, sc_gs))
                    ub_row_scales["H_F_s_lam"] = np.array([sc_gs], dtype=np.float64)
                    ub_cursor += 1
                if not all_zero_grp:
                    h_ga = float(H_all_val) / S
                    sc_ga = max(1.0e-6, math.sqrt(max(h_ga, 1.0e-18))) if h_ga < 1.0e-3 else 1.0
                    row_ga = np.zeros(n_vars, dtype=np.float64)
                    row_ga[idx_pp : idx_sn + n_s] = 1.0 / sc_ga
                    row_ga[idx_lam] = -h_ga / sc_ga
                    ub_blocks.append(csr_matrix(row_ga.reshape(1, -1)))
                    ub_rhs.append(np.zeros(1, dtype=np.float64))
                    ub_meta.append(("H_F_all_lam", ub_cursor, ub_cursor + 1, sc_ga))
                    ub_row_scales["H_F_all_lam"] = np.array([sc_ga], dtype=np.float64)
                    ub_cursor += 1
            elif d_cap_fixed is not None:
                if not p_zero_grp:
                    row_gp = np.zeros(n_vars, dtype=np.float64)
                    row_gp[idx_pp:idx_sp] = 1.0
                    ub_blocks.append(csr_matrix(row_gp.reshape(1, -1)))
                    ub_rhs.append(np.array([float(d_cap_fixed) * (env.H_F_primary / S)], dtype=np.float64))
                    ub_meta.append(("H_F_p_cap", ub_cursor, ub_cursor + 1, 1.0))
                    ub_cursor += 1
                if fixed_s_arr is None and spec.allow_secondary_fd and n_s > 0 and not s_zero_grp:
                    row_gs = np.zeros(n_vars, dtype=np.float64)
                    row_gs[idx_sp : idx_sn + n_s] = 1.0
                    ub_blocks.append(csr_matrix(row_gs.reshape(1, -1)))
                    ub_rhs.append(np.array([float(d_cap_fixed) * (env.H_F_secondary / S)], dtype=np.float64))
                    ub_meta.append(("H_F_s_cap", ub_cursor, ub_cursor + 1, 1.0))
                    ub_cursor += 1
                if not all_zero_grp:
                    row_ga = np.zeros(n_vars, dtype=np.float64)
                    row_ga[idx_pp : idx_sn + n_s] = 1.0
                    ub_blocks.append(csr_matrix(row_ga.reshape(1, -1)))
                    ub_rhs.append(np.array([float(d_cap_fixed) * (H_all_val / S)], dtype=np.float64))
                    ub_meta.append(("H_F_all_cap", ub_cursor, ub_cursor + 1, 1.0))
                    ub_cursor += 1

            if has_lam_var:
                bounds.append((0.0, float(spec.common_stretch_cap) if spec.common_stretch_cap is not None else None))
            elif has_tau_var:
                bounds.append((0.0, 1.0))
        else:
            # Legacy split mode (preserved for backward compatibility with existing tests/v4 benchmarks)
            if has_lam_var:
                ub_blocks.append(hstack([
                    csr_matrix((n_p, idx_pp)), csr_matrix(np.eye(n_p)),
                    csr_matrix((n_p, n_p + 2 * n_s)), csr_matrix(-hp_p.reshape(-1, 1)),
                ], format="csr"))
                ub_rhs.append(np.zeros(n_p, dtype=np.float64))
                ub_meta.append(("pr_p_lam", ub_cursor, ub_cursor + n_p, 1.0))
                ub_cursor += n_p

                ub_blocks.append(hstack([
                    csr_matrix((n_p, idx_pn)), csr_matrix(np.eye(n_p)),
                    csr_matrix((n_p, 2 * n_s)), csr_matrix(-hm_p.reshape(-1, 1)),
                ], format="csr"))
                ub_rhs.append(np.zeros(n_p, dtype=np.float64))
                ub_meta.append(("pr_n_lam", ub_cursor, ub_cursor + n_p, 1.0))
                ub_cursor += n_p

                row_gp = np.zeros(n_vars, dtype=np.float64)
                row_gp[idx_pp:idx_sp] = 1.0
                row_gp[idx_lam] = -env.H_F_primary / S
                ub_blocks.append(csr_matrix(row_gp.reshape(1, -1)))
                ub_rhs.append(np.zeros(1, dtype=np.float64))
                ub_meta.append(("H_F_p_lam", ub_cursor, ub_cursor + 1, 1.0))
                ub_cursor += 1
            elif spec.primary_lambda_cap is not None:
                row_gp = np.zeros(n_vars, dtype=np.float64)
                row_gp[idx_pp:idx_sp] = 1.0
                ub_blocks.append(csr_matrix(row_gp.reshape(1, -1)))
                ub_rhs.append(np.array([float(spec.primary_lambda_cap) * (env.H_F_primary / S)], dtype=np.float64))
                ub_meta.append(("H_F_p_cap", ub_cursor, ub_cursor + 1, 1.0))
                ub_cursor += 1

            if fixed_s_arr is None and spec.allow_secondary_fd and n_s > 0:
                row_gs = np.zeros(n_vars, dtype=np.float64)
                row_gs[idx_sp : idx_sn + n_s] = 1.0
                ub_blocks.append(csr_matrix(row_gs.reshape(1, -1)))
                ub_rhs.append(np.array([float(spec.secondary_lambda_cap) * (env.H_F_secondary / S)], dtype=np.float64))
                ub_meta.append(("H_F_s_cap", ub_cursor, ub_cursor + 1, 1.0))
                ub_cursor += 1

            for k_p in range(n_p):
                pid = int(p_idx[k_p])
                sgn = float(spec.primary_fd_sign_mask[k_p]) if spec.primary_fd_sign_mask is not None else 0.0
                if (
                    sgn < 0.0
                    or (exp_cap is not None and bool(exp_cap[pid]))
                    or hp_p[k_p] <= 0.0
                    or x0_prod[pid] <= 1.0e-12
                    or d_fin_colsum[pid] <= 1.0e-12
                ):
                    bounds.append((0.0, 0.0))
                else:
                    hi = None if (has_lam_var or spec.primary_lambda_cap is None) else float(spec.primary_lambda_cap) * float(hp_p[k_p])
                    bounds.append((0.0, hi))
            for k_p in range(n_p):
                pid = int(p_idx[k_p])
                sgn = float(spec.primary_fd_sign_mask[k_p]) if spec.primary_fd_sign_mask is not None else 0.0
                max_y = float(model.F0_pos[pid]) / S
                if (
                    sgn > 0.0
                    or (prot_fl is not None and bool(prot_fl[pid]))
                    or hm_p[k_p] <= 0.0
                    or max_y <= 0.0
                    or d_fin_colsum[pid] <= 1.0e-12
                ):
                    bounds.append((0.0, 0.0))
                else:
                    hi = max_y if (has_lam_var or spec.primary_lambda_cap is None) else min(max_y, float(spec.primary_lambda_cap) * float(hm_p[k_p]))
                    bounds.append((0.0, hi))

            if fixed_s_arr is not None:
                sp_bnds = []
                sn_bnds = []
                for k_s in range(n_s):
                    pid = int(s_idx[k_s])
                    v_s = float(fixed_s_arr[k_s]) / S
                    max_y = float(model.F0_pos[pid]) / S
                    if v_s >= 0.0:
                        if (x0_prod[pid] <= 1.0e-12 or d_fin_colsum[pid] <= 1.0e-12) and v_s > 1.0e-12:
                            sp_bnds.append((v_s, 0.0))
                        elif exp_cap is not None and bool(exp_cap[pid]) and v_s > 1.0e-12:
                            sp_bnds.append((v_s, 0.0))
                        else:
                            sp_bnds.append((v_s, v_s))
                        sn_bnds.append((0.0, 0.0))
                    else:
                        neg_v = -v_s
                        if neg_v > max_y + 1.0e-12 or d_fin_colsum[pid] <= 1.0e-12 or (prot_fl is not None and bool(prot_fl[pid]) and neg_v > 1.0e-12):
                            sn_bnds.append((neg_v, 0.0))
                        else:
                            sn_bnds.append((neg_v, neg_v))
                        sp_bnds.append((0.0, 0.0))
                bounds.extend(sp_bnds)
                bounds.extend(sn_bnds)
            elif not spec.allow_secondary_fd:
                bounds.extend([(0.0, 0.0)] * (2 * n_s))
            else:
                for k_s in range(n_s):
                    pid = int(s_idx[k_s])
                    if (exp_cap is not None and bool(exp_cap[pid])) or hp_s[k_s] <= 0.0 or x0_prod[pid] <= 1.0e-12 or d_fin_colsum[pid] <= 1.0e-12:
                        bounds.append((0.0, 0.0))
                    else:
                        bounds.append((0.0, float(spec.secondary_lambda_cap) * float(hp_s[k_s])))
                for k_s in range(n_s):
                    pid = int(s_idx[k_s])
                    max_y = float(model.F0_pos[pid]) / S
                    if (prot_fl is not None and bool(prot_fl[pid])) or hm_s[k_s] <= 0.0 or max_y <= 0.0 or d_fin_colsum[pid] <= 1.0e-12:
                        bounds.append((0.0, 0.0))
                    else:
                        bounds.append((0.0, min(max_y, float(spec.secondary_lambda_cap) * float(hm_s[k_s]))))
            if has_lam_var:
                bounds.append((0.0, None))
            elif has_tau_var:
                bounds.append((0.0, 1.0))

        # 8. Pressure ceilings & value-added floor
        if spec.pressure_upper_bounds:
            for pr_i, ub_val in spec.pressure_upper_bounds.items():
                rsc = float(pr_row_scales[pr_i])
                ub_blocks.append(csr_matrix((pr_vecs[pr_i] / rsc).reshape(1, -1)))
                ub_rhs.append(np.array([float(ub_val) / (S * rsc)], dtype=np.float64))
                ub_meta.append((f"pr_ub_{pr_i}", ub_cursor, ub_cursor + 1, rsc))
                ub_cursor += 1

        va0_lp = float(np.sum(model.y0_bal))
        eff_va_floor = spec.va_floor_frac if spec.va_floor_frac is not None else (0.0 if spec.va_noncontracting else None)
        if eff_va_floor is not None:
            row_v = np.zeros(n_vars, dtype=np.float64)
            row_v[idx_pp:idx_pn] = -1.0
            row_v[idx_pn:idx_sp] = 1.0
            row_v[idx_sp:idx_sn] = -1.0
            row_v[idx_sn : idx_sn + n_s] = 1.0
            ub_blocks.append(csr_matrix(row_v.reshape(1, -1)))
            ub_rhs.append(np.array([-float(eff_va_floor) * (va0_lp / S)], dtype=np.float64))
            ub_meta.append(("va_floor", ub_cursor, ub_cursor + 1, 1.0))
            ub_cursor += 1

        # 10. Objective vector
        if spec.objective in ("min_primary_stretch", "min_common_stretch"):
            c_obj = np.zeros(n_vars, dtype=np.float64)
            c_obj[idx_lam] = 1.0
        elif spec.objective == "min_recipe_turnover":
            c_obj = np.zeros(n_vars, dtype=np.float64)
            if use_rec:
                c_obj[:m_eff] = cur_ctx.rec_dists
        elif spec.objective == "min_pressure":
            p_i = spec.objective_pressure_idx
            c_obj = pr_vecs[p_i] / float(pr_row_scales[p_i])
            if spec.secondary_pressure_idx is not None and spec.augmecon_eps > 0.0:
                s_i = spec.secondary_pressure_idx
                c_obj = c_obj + spec.augmecon_eps * (pr_vecs[s_i] / float(pr_row_scales[s_i]))
        elif spec.objective == "max_va":
            c_obj = np.zeros(n_vars, dtype=np.float64)
            c_obj[idx_pp:idx_pn] = -1.0
            c_obj[idx_pn:idx_sp] = 1.0
            c_obj[idx_sp:idx_sn] = -1.0
            c_obj[idx_sn : idx_sn + n_s] = 1.0
        elif spec.objective == "max_tau":
            c_obj = np.zeros(n_vars, dtype=np.float64)
            c_obj[idx_tau] = -1.0
        elif spec.objective in ("min_product_fd", "max_product_fd"):
            pid_obj = int(spec.objective_product_idx)
            if pid_obj < 0 or pid_obj >= n_prod:
                raise ValueError(f"objective_product_idx {pid_obj} out of range [0, {n_prod})")
            c_obj = np.zeros(n_vars, dtype=np.float64)
            sgn_obj = 1.0 if spec.objective == "min_product_fd" else -1.0
            if ctx.primary_product_mask[pid_obj]:
                k_obj = int(np.flatnonzero(p_idx == pid_obj)[0])
                c_obj[idx_pp + k_obj] = sgn_obj
                c_obj[idx_pn + k_obj] = -sgn_obj
            else:
                k_obj = int(np.flatnonzero(s_idx == pid_obj)[0])
                c_obj[idx_sp + k_obj] = sgn_obj
                c_obj[idx_sn + k_obj] = -sgn_obj
        else:
            raise ValueError(f"Unknown objective: {spec.objective!r}")

        A_ub_mat = cast(csr_matrix, vstack(ub_blocks, format="csr"))
        b_ub_vec = np.concatenate(ub_rhs)
        A_eq_mat = cast(csr_matrix, vstack(eq_blocks, format="csr"))
        b_eq_vec = np.concatenate(eq_rhs)

        internal_lp_solves += 1
        used_ipm = bool(use_rec and not force_simplex_next)
        res = run_linprog_highs(
            c=c_obj, A_ub=A_ub_mat, b_ub=b_ub_vec, A_eq=A_eq_mat, b_eq=b_eq_vec,
            bounds=bounds, prefer_ipm=used_ipm,
        )
        force_simplex_next = False

        def _apply_explicit_stretch_cap_valid_ub(ub_arr: np.ndarray) -> None:
            """Derive exact valid upper bounds on ``f_p, f_s`` from explicit ``common_stretch_cap`` / ``primary_lambda_cap``."""
            if is_common_mode and has_lam_var and spec.common_stretch_cap is not None and math.isfinite(float(spec.common_stretch_cap)):
                dcap = max(0.0, float(spec.common_stretch_cap))
                ub_arr[idx_lam] = min(ub_arr[idx_lam], dcap)
                ub_arr[idx_pp:idx_pn] = np.minimum(ub_arr[idx_pp:idx_pn], dcap * hp_p)
                ub_arr[idx_pn:idx_sp] = np.minimum(
                    ub_arr[idx_pn:idx_sp],
                    np.minimum(model.F0_pos[p_idx] / S, dcap * hm_p),
                )
                if fixed_s_arr is None:
                    ub_arr[idx_sp:idx_sn] = np.minimum(ub_arr[idx_sp:idx_sn], dcap * hp_s)
                    ub_arr[idx_sn : idx_sn + n_s] = np.minimum(
                        ub_arr[idx_sn : idx_sn + n_s],
                        np.minimum(model.F0_pos[s_idx] / S, dcap * hm_s),
                    )
            elif (not is_common_mode) and has_lam_var and spec.primary_lambda_cap is not None and math.isfinite(float(spec.primary_lambda_cap)):
                lcap = max(0.0, float(spec.primary_lambda_cap))
                ub_arr[idx_lam] = min(ub_arr[idx_lam], lcap)
                ub_arr[idx_pp:idx_pn] = np.minimum(ub_arr[idx_pp:idx_pn], lcap * hp_p)
                ub_arr[idx_pn:idx_sp] = np.minimum(
                    ub_arr[idx_pn:idx_sp],
                    np.minimum(model.F0_pos[p_idx] / S, lcap * hm_p),
                )

        # Infeasible master -> Phase-I feasibility-restoration pricing with quantitative dual lower bound!
        if not res.success or res.x is None:
            is_infeas = int(res.status) == 2
            # If HiGHS returned an ambiguous non-optimal status (e.g. Status 15: model_status is Unknown;
            # primal_status is Infeasible at a razor-edge boundary), run an explicit Phase-I feasibility LP
            # and promote to infeasible ONLY if weak duality certifies a strictly positive violation (D_P1 > 0).
            if not is_infeas:
                v_eq_rows = [r for tag, r0, r1, _ in eq_meta if tag != "x_act_def" for r in range(r0, r1)]
                v_ub_rows = [
                    r for tag, r0, r1, _ in ub_meta
                    if tag in ("sign_guard", "va_nonneg", "va_floor", "x_lazy_nn") or tag.startswith("pr_ub_")
                    for r in range(r0, r1)
                ]
                n_ve, n_vu = len(v_eq_rows), len(v_ub_rows)
                n_va = 2 * n_ve + n_vu
                if n_va > 0:
                    v_eq_art = coo_matrix(
                        (
                            np.concatenate([np.ones(n_ve), -np.ones(n_ve)]),
                            (np.concatenate([v_eq_rows, v_eq_rows]), np.arange(2 * n_ve, dtype=np.int64)),
                        ),
                        shape=(A_eq_mat.shape[0], n_va),
                        dtype=np.float64,
                    ).tocsr() if n_ve else csr_matrix((A_eq_mat.shape[0], n_va))
                    v_ub_art = coo_matrix(
                        (-np.ones(n_vu), (v_ub_rows, np.arange(2 * n_ve, n_va, dtype=np.int64))),
                        shape=(A_ub_mat.shape[0], n_va),
                        dtype=np.float64,
                    ).tocsr() if n_vu else csr_matrix((A_ub_mat.shape[0], n_va))
                    c_vp1 = np.concatenate([np.zeros(n_vars, dtype=np.float64), np.ones(n_va, dtype=np.float64)])
                    bnds_vp1 = list(bounds) + [(0.0, None)] * n_va
                    A_ub_vp1 = cast(csr_matrix, hstack([A_ub_mat, v_ub_art], format="csr"))
                    A_eq_vp1 = cast(csr_matrix, hstack([A_eq_mat, v_eq_art], format="csr"))
                    internal_phase1_solves += 1
                    res_vp1 = run_linprog_highs(
                        c=c_vp1, A_ub=A_ub_vp1, b_ub=b_ub_vec,
                        A_eq=A_eq_vp1, b_eq=b_eq_vec, bounds=bnds_vp1, prefer_ipm=True,
                    )
                    if res_vp1.success and res_vp1.x is not None:
                        vp1_val = float(res_vp1.fun)
                        vp1_valid_ub = np.full(c_vp1.size, math.inf, dtype=np.float64)
                        for k_b, (_, hi_b) in enumerate(bnds_vp1):
                            if hi_b is not None and math.isfinite(float(hi_b)):
                                vp1_valid_ub[k_b] = float(hi_b)
                        if use_rec and m_eff > 0:
                            pos_rd_v = cur_ctx.rec_dists > 1.0e-12
                            if np.any(pos_rd_v):
                                vp1_valid_ub[:m_eff] = np.minimum(
                                    vp1_valid_ub[:m_eff],
                                    np.where(pos_rd_v, B_tilde / np.maximum(cur_ctx.rec_dists, 1.0e-12), math.inf),
                                )
                        _apply_explicit_stretch_cap_valid_ub(vp1_valid_ub)
                        x_act_eq_sl_vp1 = next(((r0, r1) for tag, r0, r1, _ in eq_meta if tag == "x_act_def"), None)
                        x_act_var_sl_vp1 = (idx_x, idx_x + k_aux) if (use_rec and k_aux > 0) else None
                        vp1_aud = _reconstruct_certified_dual_audit(
                            c=c_vp1, A_eq=A_eq_vp1, b_eq=b_eq_vec,
                            A_ub=A_ub_vp1, b_ub=b_ub_vec, bounds=bnds_vp1, res=res_vp1,
                            valid_upper_bounds=vp1_valid_ub,
                            x_act_eq_slice=x_act_eq_sl_vp1,
                            x_act_var_slice=x_act_var_sl_vp1,
                            phase1_art_start=n_vars,
                        )
                        if vp1_aud.unbounded_bad > 0:
                            internal_phase1_solves += 1
                            res_vp1_ds = run_linprog_highs(
                                c=c_vp1, A_ub=A_ub_vp1, b_ub=b_ub_vec,
                                A_eq=A_eq_vp1, b_eq=b_eq_vec, bounds=bnds_vp1, prefer_ipm=False,
                            )
                            if res_vp1_ds.success and res_vp1_ds.x is not None:
                                aud_ds = _reconstruct_certified_dual_audit(
                                    c=c_vp1, A_eq=A_eq_vp1, b_eq=b_eq_vec,
                                    A_ub=A_ub_vp1, b_ub=b_ub_vec, bounds=bnds_vp1, res=res_vp1_ds,
                                    valid_upper_bounds=vp1_valid_ub,
                                    x_act_eq_slice=x_act_eq_sl_vp1,
                                    x_act_var_slice=x_act_var_sl_vp1,
                                    phase1_art_start=n_vars,
                                )
                                if aud_ds.unbounded_bad == 0 and math.isfinite(aud_ds.d_cert):
                                    vp1_val = float(res_vp1_ds.fun)
                                    vp1_aud = aud_ds
                        vp1_cert = vp1_aud.d_cert
                        vp1_corr = abs(vp1_aud.residual_correction) if math.isfinite(vp1_aud.residual_correction) else math.inf
                        vp1_thr = max(1.0e-7, 10.0 * vp1_corr) if math.isfinite(vp1_corr) else math.inf
                        vp1_incons_tol = tols.bound_inconsistency_tol * max(1.0, abs(vp1_val)) if math.isfinite(vp1_val) else 0.0
                        if (
                            vp1_aud.unbounded_bad == 0
                            and math.isfinite(vp1_val)
                            and vp1_val > 1.0e-7
                            and math.isfinite(vp1_cert)
                            and vp1_cert <= vp1_val + vp1_incons_tol
                            and vp1_cert > vp1_thr
                        ):
                            is_infeas = True
                            phase1_primal_obj = vp1_val
                            if not (enable_pricing and recipes_enabled_full_lib):
                                phase1_dual_lb = vp1_cert
            if is_infeas and enable_pricing and recipes_enabled_full_lib and not phase1_attempted:
                phase1_attempted = True
                eq_slack_rows: list[int] = []
                for tag, r0, r1, _ in eq_meta:
                    if tag != "x_act_def":
                        eq_slack_rows.extend(range(r0, r1))
                ub_slack_rows: list[int] = []
                for tag, r0, r1, _ in ub_meta:
                    if tag in ("sign_guard", "va_nonneg", "va_floor", "x_lazy_nn") or tag.startswith("pr_ub_"):
                        ub_slack_rows.extend(range(r0, r1))
                n_a_eq = len(eq_slack_rows)
                n_a_ub = len(ub_slack_rows)
                n_art = 2 * n_a_eq + n_a_ub
                if n_art > 0:
                    eq_art = coo_matrix(
                        (
                            np.concatenate([np.ones(n_a_eq), -np.ones(n_a_eq)]),
                            (np.concatenate([eq_slack_rows, eq_slack_rows]), np.arange(2 * n_a_eq, dtype=np.int64)),
                        ),
                        shape=(A_eq_mat.shape[0], n_art),
                        dtype=np.float64,
                    ).tocsr() if n_a_eq else csr_matrix((A_eq_mat.shape[0], n_art))
                    ub_art = coo_matrix(
                        (-np.ones(n_a_ub), (ub_slack_rows, np.arange(2 * n_a_eq, n_art, dtype=np.int64))),
                        shape=(A_ub_mat.shape[0], n_art),
                        dtype=np.float64,
                    ).tocsr() if n_a_ub else csr_matrix((A_ub_mat.shape[0], n_art))
                    c_p1 = np.concatenate([np.zeros(n_vars, dtype=np.float64), np.ones(n_art, dtype=np.float64)])
                    bnds_p1 = list(bounds) + [(0.0, None)] * n_art
                    A_ub_p1 = cast(csr_matrix, hstack([A_ub_mat, ub_art], format="csr"))
                    A_eq_p1 = cast(csr_matrix, hstack([A_eq_mat, eq_art], format="csr"))
                    internal_phase1_solves += 1
                    res_p1 = run_linprog_highs(
                        c=c_p1,
                        A_ub=A_ub_p1,
                        b_ub=b_ub_vec,
                        A_eq=A_eq_p1,
                        b_eq=b_eq_vec,
                        bounds=bnds_p1,
                        prefer_ipm=True,
                    )
                    if res_p1.success and res_p1.x is not None:
                        p1_val = float(res_p1.fun)
                        phase1_primal_obj = p1_val
                        if p1_val <= 1.0e-7:
                            # Borderline presolve false-infeasible: Phase-I proved primal feasibility to <=1e-7.
                            # Retry the original LP once without presolve and run full independent validation.
                            internal_lp_solves += 1
                            res_rec = run_linprog_highs(
                                c=c_obj, A_ub=A_ub_mat, b_ub=b_ub_vec,
                                A_eq=A_eq_mat, b_eq=b_eq_vec, bounds=bounds,
                                prefer_ipm=used_ipm, skip_presolve=True,
                            )
                            if res_rec.success and res_rec.x is not None:
                                res = res_rec
                                is_infeas = False
                                phase1_attempted = False
                                pricing_checked = False
                                phase1_primal_obj = math.nan
                                phase1_dual_lb = math.nan
                        if not res.success:
                            pricing_checked = True
                        if (
                            (not res.success)
                            and hasattr(res_p1, "eqlin") and res_p1.eqlin is not None
                            and hasattr(res_p1, "ineqlin") and res_p1.ineqlin is not None
                            and getattr(res_p1, "full_lower_marginals", None) is not None
                        ):
                            # Use ONLY full-library unconditionally valid upper bounds (explicit bounds +
                            # H_rec bound B_tilde / d_o for d_o > 0).
                            p1_valid_ub = np.full(c_p1.size, math.inf, dtype=np.float64)
                            for k_b, (_, hi_b) in enumerate(bnds_p1):
                                if hi_b is not None and math.isfinite(float(hi_b)):
                                    p1_valid_ub[k_b] = float(hi_b)
                            if use_rec and m_eff > 0:
                                pos_rd = cur_ctx.rec_dists > 1.0e-12
                                if np.any(pos_rd):
                                    p1_valid_ub[:m_eff] = np.minimum(
                                        p1_valid_ub[:m_eff],
                                        np.where(pos_rd, B_tilde / np.maximum(cur_ctx.rec_dists, 1.0e-12), math.inf),
                                    )
                            _apply_explicit_stretch_cap_valid_ub(p1_valid_ub)
                            x_act_eq_sl_p1 = next(((r0, r1) for tag, r0, r1, _ in eq_meta if tag == "x_act_def"), None)
                            x_act_var_sl_p1 = (idx_x, idx_x + k_aux) if (use_rec and k_aux > 0) else None
                            p1_aud = _reconstruct_certified_dual_audit(
                                c=c_p1, A_eq=A_eq_p1, b_eq=b_eq_vec,
                                A_ub=A_ub_p1, b_ub=b_ub_vec, bounds=bnds_p1, res=res_p1,
                                valid_upper_bounds=p1_valid_ub,
                                x_act_eq_slice=x_act_eq_sl_p1,
                                x_act_var_slice=x_act_var_sl_p1,
                                phase1_art_start=n_vars,
                            )
                            if p1_aud.unbounded_bad > 0:
                                internal_phase1_solves += 1
                                res_p1_ds = run_linprog_highs(
                                    c=c_p1, A_ub=A_ub_p1, b_ub=b_ub_vec,
                                    A_eq=A_eq_p1, b_eq=b_eq_vec, bounds=bnds_p1, prefer_ipm=False,
                                )
                                if (
                                    res_p1_ds.success and res_p1_ds.x is not None
                                    and hasattr(res_p1_ds, "eqlin") and res_p1_ds.eqlin is not None
                                    and hasattr(res_p1_ds, "ineqlin") and res_p1_ds.ineqlin is not None
                                    and getattr(res_p1_ds, "full_lower_marginals", None) is not None
                                ):
                                    aud2_p1 = _reconstruct_certified_dual_audit(
                                        c=c_p1, A_eq=A_eq_p1, b_eq=b_eq_vec,
                                        A_ub=A_ub_p1, b_ub=b_ub_vec, bounds=bnds_p1, res=res_p1_ds,
                                        valid_upper_bounds=p1_valid_ub,
                                        x_act_eq_slice=x_act_eq_sl_p1,
                                        x_act_var_slice=x_act_var_sl_p1,
                                        phase1_art_start=n_vars,
                                    )
                                    if aud2_p1.unbounded_bad == 0 and math.isfinite(aud2_p1.d_cert):
                                        res_p1 = res_p1_ds
                                        p1_val = float(res_p1.fun)
                                        phase1_primal_obj = p1_val
                                        p1_aud = aud2_p1
                            p1_dual_cert = p1_aud.d_cert
                            p1_dual_obj = p1_aud.raw_dual
                            p1_pd_gap = p1_aud.raw_pd_gap
                            p1_dfeas = p1_aud.raw_dfeas
                            p1_unb_neg = p1_aud.unbounded_bad
                            p1_r_vec = p1_aud.r_vec
                            p1_yeq_c = p1_aud.yeq
                            p1_yub_c = p1_aud.yub_neg
                            p1_incons_tol = tols.bound_inconsistency_tol * max(1.0, abs(p1_val))
                            # R6: Gate on REPAIRED certified weak duality — never reject solely because raw predecessor failed!
                            p1_inconsistent = bool(
                                p1_unb_neg == 0
                                and math.isfinite(p1_dual_cert)
                                and p1_dual_cert > p1_val + p1_incons_tol
                            )
                            dual_ok_p1 = (
                                p1_unb_neg == 0
                                and math.isfinite(p1_dual_cert)
                                and (not p1_inconsistent)
                            )
                            p1_base = p1_dual_cert if dual_ok_p1 else math.nan
                            p1_r_fd = p1_r_vec[idx_pp : idx_sn + n_s] if (p1_r_vec is not None and dual_ok_p1) else None
                            p1_r_lam = float(p1_r_vec[idx_lam]) if (p1_r_vec is not None and dual_ok_p1 and has_lam_var) else None
                            res_p1_pricing = (
                                _wrap_certified_dual_res(res_p1, p1_yeq_c, p1_yub_c, p1_r_vec)
                                if dual_ok_p1
                                else res_p1
                            )
                            internal_pricing_evals += 1
                            pa_p1 = _evaluate_rcot_pricing_audit(
                                model, cur_ctx, env, spec, res=res_p1_pricing, recon_x1=None,
                                phase1_mode=True, pr_row_scales=pr_row_scales,
                                eq_meta=eq_meta, ub_meta=ub_meta,
                                lazy_cut_cells=lazy_cut_cells, lazy_zero_cells=lazy_zero_cells,
                                frozen_idx=frozen_idx, row_prod=row_prod, chi_all=chi_all,
                                x0_prod=x0_prod, cols_by_prod=cols_by_prod,
                                bounds=bnds_p1, idx_pp=idx_pp, idx_lam=idx_lam,
                                has_lam_var=has_lam_var, hp_p=hp_p, hm_p=hm_p,
                                hp_s=hp_s, hm_s=hm_s,
                                S_scale=S, B_tilde=B_tilde, rm_dual_base=p1_base,
                                compute_lagrangian_bound=bool(dual_ok_p1 and lagrangian_dual_iters > 0),
                                lagrangian_iters=lagrangian_dual_iters,
                                tols=tols,
                                frozen_dx_idx=frozen_dx_idx if n_frdx > 0 else None,
                                frdx_row_scales=frdx_row_scales if n_frdx > 0 else None,
                                W_frdx=W_frdx_use if n_frdx > 0 else None,
                                dir_pos_pairs=dir_pos_pairs,
                                dir_neg_pairs=dir_neg_pairs,
                                dir_pos_scales=dir_pos_scales,
                                dir_neg_scales=dir_neg_scales,
                                lazy_nn_scales=lazy_nn_scales,
                                lazy_zero_scales=lazy_zero_scales,
                                act_nn_scales=act_nn_scales,
                                frozen_scales=frozen_scales,
                                dhist_scales=dhist_scales,
                                sign_guard_scales=sign_guard_scales,
                                r_fd_cert=p1_r_fd,
                                r_lam_cert=p1_r_lam,
                                dead_peer_mask=dead_peer_mask,
                            )
                            d_err = pa_p1.max_act_dual_err
                            min_rc = pa_p1.min_rc_global
                            neg_cnt = pa_p1.neg_cell_count
                            eta_max = pa_p1.eta_cert
                            p1_lag_lb = pa_p1.lagrangian_dual_obj
                            cands = pa_p1.candidates
                            eta_cands = pa_p1.eta_candidates
                            pricing_dual_err = d_err
                            pricing_max_act_abs_err = pa_p1.max_act_abs_err
                            pricing_min_rc = min_rc
                            pricing_neg_rc_count = neg_cnt
                            pricing_eta_max = eta_max
                            pricing_eta_max_raw = pa_p1.eta_raw
                            pricing_adj_res_inf = pa_p1.adj_res_inf
                            pricing_rc_unc_slope = pa_p1.rc_unc_slope
                            if d_err <= tols.pricing_dual_check_tol and dual_ok_p1:
                                p1_eta_lb = (p1_base - eta_max * B_tilde) if math.isfinite(eta_max) else -math.inf
                                phase1_dual_lb = (
                                    max(p1_eta_lb, p1_lag_lb)
                                    if (math.isfinite(p1_lag_lb) and math.isfinite(p1_eta_lb))
                                    else (p1_lag_lb if math.isfinite(p1_lag_lb) else (p1_eta_lb if math.isfinite(p1_eta_lb) else math.nan))
                                )
                                p1_corr = abs(p1_aud.residual_correction) if math.isfinite(p1_aud.residual_correction) else 0.0
                                p1_cert_thr = max(1.0e-7, 10.0 * p1_corr)
                                if p1_val > 1.0e-7 and math.isfinite(phase1_dual_lb) and phase1_dual_lb > p1_cert_thr:
                                    return (
                                        RcotSolveResult(
                                            status="infeasible_full_library_certified", objective_value=math.nan,
                                            xi_opt=np.zeros(m_peer), dF_primary=np.zeros(n_p), dF_secondary=np.zeros(n_s),
                                            primary_stretch_opt=math.nan, reconstructed=None, validation=None,
                                            lazy_cut_rounds=total_lazy_rounds,
                                            lazy_cuts_added=len(lazy_cut_cells) + len(lazy_zero_cells),
                                            pricing_checked=True, pricing_certified=True,
                                            pricing_dual_check_err=d_err, pricing_min_reduced_cost=min_rc,
                                            pricing_neg_rc_count=neg_cnt, pricing_rounds=pricing_rounds,
                                            pricing_added_cols=pricing_added, active_cols_final=k_act,
                                            active_nonbaseline_options=0, solve_seconds=perf_counter() - t0,
                                            peak_rss_mb=_peak_rss_mb(),
                                            restricted_dual_obj=p1_dual_cert,
                                            primal_dual_gap=p1_pd_gap,
                                            dual_feasibility_err=p1_dfeas,
                                            pricing_eta_max=eta_max,
                                            phase1_primal_obj=phase1_primal_obj,
                                            phase1_dual_lower_bound=phase1_dual_lb,
                                            internal_lp_solves=internal_lp_solves,
                                            internal_phase1_solves=internal_phase1_solves,
                                            internal_pricing_evals=internal_pricing_evals,
                                            dual_bound_certified_ok=True,
                                            dual_unbounded_neg_rc_count=p1_unb_neg,
                                            raw_highs_dual_obj=p1_dual_obj,
                                            raw_highs_dual_feas_err=p1_dfeas,
                                            repaired_dual_obj=p1_aud.repaired_dual_obj,
                                            repaired_dual_feas_err=p1_aud.repaired_dfeas,
                                            dual_residual_correction=p1_aud.residual_correction,
                                            dual_bound_inconsistent=p1_inconsistent,
                                            pricing_adj_residual_inf=pricing_adj_res_inf,
                                            pricing_rc_uncertainty_slope=pricing_rc_unc_slope,
                                            pricing_max_act_abs_err=pricing_max_act_abs_err,
                                            pricing_eta_max_raw=pricing_eta_max_raw,
                                        ),
                                        cur_ctx,
                                    )
                                pool = cands if cands else eta_cands
                                if pool and pricing_rounds < max_pricing_rounds:
                                    cur_ctx, n_added = _expand_from_pool(cur_ctx, pool)
                                    if n_added > 0:
                                        pricing_added += n_added
                                        pricing_rounds += 1
                                        phase1_attempted = False
                                        continue
                                st_inf = (
                                    "infeasible_pricing_round_limit"
                                    if p1_val > 1.0e-7
                                    else "infeasible_restricted"
                                )
                            else:
                                phase1_dual_lb = math.nan
                                st_inf = "infeasible_restricted"
                            return (
                                RcotSolveResult(
                                    status=st_inf, objective_value=math.nan,
                                    xi_opt=np.zeros(m_peer), dF_primary=np.zeros(n_p), dF_secondary=np.zeros(n_s),
                                    primary_stretch_opt=math.nan, reconstructed=None, validation=None,
                                    lazy_cut_rounds=total_lazy_rounds,
                                    lazy_cuts_added=len(lazy_cut_cells) + len(lazy_zero_cells),
                                    pricing_checked=True, pricing_certified=False,
                                    pricing_dual_check_err=d_err, pricing_min_reduced_cost=min_rc,
                                    pricing_neg_rc_count=neg_cnt, pricing_rounds=pricing_rounds,
                                    pricing_added_cols=pricing_added, active_cols_final=k_act,
                                    active_nonbaseline_options=0, solve_seconds=perf_counter() - t0,
                                    peak_rss_mb=_peak_rss_mb(),
                                    pricing_eta_max=pricing_eta_max,
                                    phase1_primal_obj=phase1_primal_obj,
                                    phase1_dual_lower_bound=phase1_dual_lb,
                                    internal_lp_solves=internal_lp_solves,
                                    internal_phase1_solves=internal_phase1_solves,
                                    internal_pricing_evals=internal_pricing_evals,
                                    dual_bound_certified_ok=bool(dual_ok_p1),
                                    dual_unbounded_neg_rc_count=int(p1_unb_neg),
                                    raw_highs_dual_obj=p1_dual_obj,
                                    raw_highs_dual_feas_err=p1_dfeas,
                                    repaired_dual_obj=p1_aud.repaired_dual_obj,
                                    repaired_dual_feas_err=p1_aud.repaired_dfeas,
                                    dual_residual_correction=p1_aud.residual_correction,
                                    dual_bound_inconsistent=p1_inconsistent,
                                    pricing_adj_residual_inf=pricing_adj_res_inf,
                                    pricing_rc_uncertainty_slope=pricing_rc_unc_slope,
                                    pricing_max_act_abs_err=pricing_max_act_abs_err,
                                    pricing_eta_max_raw=pricing_eta_max_raw,
                                ),
                                cur_ctx,
                            )

            if not res.success:
                status = "infeasible_restricted" if is_infeas else f"solver_failed:{res.message}"
                return (
                    RcotSolveResult(
                        status=status, objective_value=math.nan,
                        xi_opt=np.zeros(m_peer), dF_primary=np.zeros(n_p), dF_secondary=np.zeros(n_s),
                        primary_stretch_opt=math.nan, reconstructed=None, validation=None,
                        lazy_cut_rounds=total_lazy_rounds,
                        lazy_cuts_added=len(lazy_cut_cells) + len(lazy_zero_cells),
                        pricing_checked=pricing_checked, pricing_certified=pricing_certified,
                        pricing_dual_check_err=pricing_dual_err, pricing_min_reduced_cost=pricing_min_rc,
                        pricing_neg_rc_count=pricing_neg_rc_count, pricing_rounds=pricing_rounds,
                        pricing_added_cols=pricing_added, active_cols_final=k_act,
                        active_nonbaseline_options=0, solve_seconds=perf_counter() - t0,
                        peak_rss_mb=_peak_rss_mb(),
                        pricing_eta_max=pricing_eta_max,
                        phase1_primal_obj=phase1_primal_obj,
                        phase1_dual_lower_bound=phase1_dual_lb,
                        internal_lp_solves=internal_lp_solves,
                        internal_phase1_solves=internal_phase1_solves,
                        internal_pricing_evals=internal_pricing_evals,
                        pricing_adj_residual_inf=pricing_adj_res_inf,
                        pricing_rc_uncertainty_slope=pricing_rc_unc_slope,
                        pricing_max_act_abs_err=pricing_max_act_abs_err,
                        pricing_eta_max_raw=pricing_eta_max_raw,
                    ),
                    cur_ctx,
                )

        raw_x = np.asarray(res.x, dtype=np.float64)
        sol = np.maximum(raw_x, 0.0)
        xi_opt = sol[:m_eff] * S if use_rec else np.zeros(m_peer, dtype=np.float64)
        dF_p = (sol[idx_pp:idx_pn] - sol[idx_pn:idx_sp]) * S
        dF_s = (sol[idx_sp:idx_sn] - sol[idx_sn : idx_sn + n_s]) * S
        lam_val = float(sol[idx_lam]) if has_lam_var else math.nan
        tau_val = float(sol[idx_tau]) if has_tau_var else None

        def _check_and_add_lazy_cuts(
            x1_vec: np.ndarray,
            *,
            _total_lazy: int = total_lazy_rounds,
            _ctx: RcotActiveContext = cur_ctx,
        ) -> bool:
            if _total_lazy >= max_lazy_rounds:
                return False
            added = False
            cut_thr = 0.5 * tols.x1_min
            if float(np.min(x1_vec, initial=0.0)) < -cut_thr:
                existing_set = set(lazy_cut_cells) | {int(c) for c in _ctx.active_cols.tolist()}
                viol_cells = [
                    int(i) for i in np.argsort(x1_vec)
                    if x1_vec[i] < -cut_thr and int(i) not in existing_set
                ][:60]
                if viol_cells:
                    E_cut = np.zeros((n, len(viol_cells)), dtype=np.float64)
                    for c_i, cell_idx in enumerate(viol_cells):
                        E_cut[cell_idx, c_i] = 1.0
                    W_new = solve_adjoint_leontief_parallel(model.A0, E_cut, workers=workers)
                    for c_i, cell_idx in enumerate(viol_cells):
                        lazy_cut_cells.append(cell_idx)
                        lazy_cut_W_rows.append(W_new[:, c_i])
                    added = True
            if not spec.allow_inactive_activation:
                inact_mask = model.x0 <= 1.0e-12
                z_thr = 0.5 * tols.inactive_x0_zero
                if np.any(inact_mask) and float(np.max(np.abs(x1_vec[inact_mask]), initial=0.0)) > z_thr:
                    existing_z = set(lazy_zero_cells) | {int(c) for c in frozen_idx.tolist()}
                    inact_viol = [
                        int(i) for i in np.flatnonzero(inact_mask)
                        if abs(float(x1_vec[i])) > z_thr and int(i) not in existing_z
                    ][:60]
                    if inact_viol:
                        E_z = np.zeros((n, len(inact_viol)), dtype=np.float64)
                        for c_i, cell_idx in enumerate(inact_viol):
                            E_z[cell_idx, c_i] = 1.0
                        W_z_new = solve_adjoint_leontief_parallel(model.A0, E_z, workers=workers)
                        for c_i, cell_idx in enumerate(inact_viol):
                            lazy_zero_cells.append(cell_idx)
                            lazy_zero_W_rows.append(W_z_new[:, c_i])
                        added = True
            return added

        # Use ONLY full-library unconditionally valid upper bounds (explicit LP bounds + H_rec bound B_tilde / d_o).
        # Incumbent-derived finite bounds for min-demand objectives are added ONLY after independent validation passes (R6)!
        opt_valid_ub = np.full(n_vars, math.inf, dtype=np.float64)
        for k_b, (_, hi_b) in enumerate(bounds):
            if hi_b is not None and math.isfinite(float(hi_b)):
                opt_valid_ub[k_b] = float(hi_b)
        if use_rec and m_eff > 0:
            pos_rd = cur_ctx.rec_dists > 1.0e-12
            if np.any(pos_rd):
                opt_valid_ub[:m_eff] = np.minimum(
                    opt_valid_ub[:m_eff],
                    np.where(pos_rd, B_tilde / np.maximum(cur_ctx.rec_dists, 1.0e-12), math.inf),
                )
        _apply_explicit_stretch_cap_valid_ub(opt_valid_ub)

        x_act_eq_sl = next(((r0, r1) for tag, r0, r1, _ in eq_meta if tag == "x_act_def"), None)
        x_act_var_sl = (idx_x, idx_x + k_aux) if (use_rec and k_aux > 0) else None
        epigraph_ub_sl = (
            [(r0, r1) for tag, r0, r1, _ in ub_meta if tag in ("pr_p_lam", "pr_n_lam", "sec_p_lam", "sec_n_lam")]
            if has_lam_var
            else None
        )
        rm_aud = _reconstruct_certified_dual_audit(
            c=c_obj, A_eq=A_eq_mat, b_eq=b_eq_vec, A_ub=A_ub_mat, b_ub=b_ub_vec,
            bounds=bounds, res=res, valid_upper_bounds=opt_valid_ub,
            x_act_eq_slice=x_act_eq_sl,
            x_act_var_slice=x_act_var_sl,
            epigraph_ub_slices=epigraph_ub_sl,
            lam_var_idx=idx_lam if has_lam_var else None,
        )

        rm_incons_tol = tols.bound_inconsistency_tol * max(1.0, abs(float(res.fun)))
        # R6: Accept valid REPAIRED dual bound without rejecting solely because unrepaired predecessor failed!
        rm_dual_inconsistent = bool(
            rm_aud.unbounded_bad == 0
            and math.isfinite(rm_aud.d_cert)
            and rm_aud.d_cert > float(res.fun) + rm_incons_tol
        )
        rm_dual_ok = (
            rm_aud.unbounded_bad == 0
            and math.isfinite(rm_aud.d_cert)
            and (not rm_dual_inconsistent)
        )
        rm_dual_cert = rm_aud.d_cert
        rm_dual_obj = rm_aud.raw_dual
        rm_pd_gap = rm_aud.raw_pd_gap
        rm_dfeas = rm_aud.raw_dfeas
        rm_unb_neg = rm_aud.unbounded_bad
        rm_r_vec = rm_aud.r_vec
        rm_yeq_c = rm_aud.yeq
        rm_yub_c = rm_aud.yub_neg
        rm_dual_base = rm_dual_cert if rm_dual_ok else math.nan
        rm_r_fd = rm_r_vec[idx_pp : idx_sn + n_s] if (rm_r_vec is not None and rm_dual_ok) else None
        rm_r_lam = float(rm_r_vec[idx_lam]) if (rm_r_vec is not None and rm_dual_ok and has_lam_var) else None
        res_for_pricing = (
            _wrap_certified_dual_res(res, rm_yeq_c, rm_yub_c, rm_r_vec)
            if rm_dual_ok
            else res
        )
        va0 = float(np.sum(model.y0_bal))
        dual_bound_inconsistent = rm_dual_inconsistent

        def _lp_dual_to_objective_bound(
            lp_dual_val: float,
            primal_val: float,
            *,
            _pr_scales: np.ndarray = pr_row_scales,
            _va0: float = va0,
        ) -> tuple[float, float, bool]:
            """Convert LP dual value to ``(bound, gap, is_inconsistent)`` WITHOUT silent primal clipping (R6)."""
            if not (math.isfinite(lp_dual_val) and math.isfinite(primal_val)):
                return math.nan, math.nan, False
            incons_tol = tols.bound_inconsistency_tol * max(1.0, abs(primal_val))
            if spec.objective in ("min_primary_stretch", "min_common_stretch"):
                if lp_dual_val > primal_val + incons_tol:
                    return math.nan, math.nan, True
                db = max(0.0, lp_dual_val)
                return db, max(0.0, primal_val - db), False
            if spec.objective == "min_recipe_turnover":
                if not recipes_enabled_full_lib or env.H_rec_all <= 0.0:
                    return 0.0, max(0.0, primal_val), False
                raw_db = lp_dual_val * S / env.H_rec_all
                if raw_db > primal_val + incons_tol:
                    return math.nan, math.nan, True
                db = max(0.0, raw_db)
                return db, max(0.0, primal_val - db), False
            if spec.objective == "min_pressure":
                if spec.secondary_pressure_idx is not None and spec.augmecon_eps > 0.0:
                    return math.nan, math.nan, False
                p_i_loc = spec.objective_pressure_idx
                rsc_loc = float(_pr_scales[p_i_loc])
                raw_db = lp_dual_val * S * rsc_loc
                if raw_db > primal_val + incons_tol:
                    return math.nan, math.nan, True
                return raw_db, max(0.0, primal_val - raw_db), False
            if spec.objective == "max_va":
                if abs(_va0) <= 1.0e-12:
                    return math.nan, math.nan, False
                raw_db = (-lp_dual_val) * S / _va0
                if raw_db < primal_val - incons_tol:
                    return math.nan, math.nan, True
                return raw_db, max(0.0, raw_db - primal_val), False
            if spec.objective == "max_tau":
                raw_db = -lp_dual_val
                if raw_db < primal_val - incons_tol:
                    return math.nan, math.nan, True
                db = min(1.0, raw_db)
                return db, max(0.0, db - primal_val), False
            if spec.objective == "min_product_fd":
                raw_db = lp_dual_val * S
                if raw_db > primal_val + incons_tol:
                    return math.nan, math.nan, True
                return raw_db, max(0.0, primal_val - raw_db), False
            if spec.objective == "max_product_fd":
                raw_db = (-lp_dual_val) * S
                if raw_db < primal_val - incons_tol:
                    return math.nan, math.nan, True
                return raw_db, max(0.0, raw_db - primal_val), False
            return math.nan, math.nan, False

        def _lp_primal_units() -> float:
            if spec.objective in ("min_primary_stretch", "min_common_stretch"):
                return lam_val
            if spec.objective == "min_recipe_turnover":
                if not use_rec or env.H_rec_all <= 0.0:
                    return 0.0
                return float(np.dot(cur_ctx.rec_dists, sol[:m_eff])) * S / env.H_rec_all
            if spec.objective == "min_pressure":
                p_i_loc = spec.objective_pressure_idx
                return float(np.dot(pr_vecs[p_i_loc], sol)) * S
            if spec.objective == "max_va":
                return (float(np.sum(dF_p) + np.sum(dF_s)) / va0) if abs(va0) > 1.0e-12 else 0.0
            if spec.objective == "max_tau":
                return float(tau_val) if tau_val is not None else math.nan
            pid_obj_loc = int(spec.objective_product_idx)
            if ctx.primary_product_mask[pid_obj_loc]:
                k_obj_loc = int(np.flatnonzero(p_idx == pid_obj_loc)[0])
                return float(dF_p[k_obj_loc])
            k_obj_loc = int(np.flatnonzero(s_idx == pid_obj_loc)[0])
            return float(dF_s[k_obj_loc])

        # Fast intermediate pricing path: skip full A_1 build + Collatz-Wielandt when continuing to price!
        # Full independent reconstruction + Collatz-Wielandt + validation STILL runs unconditionally before return.
        has_gap_target = (pricing_gap_abs_tol > 0.0) or (pricing_gap_rel_tol > 0.0)
        can_price_this_round = (
            enable_pricing
            and recipes_enabled_full_lib
            and hasattr(res, "eqlin") and res.eqlin is not None
            and hasattr(res, "ineqlin") and res.ineqlin is not None
            and getattr(res, "full_lower_marginals", None) is not None
        )
        if can_price_this_round and pricing_rounds < max_pricing_rounds:
            # Lightweight L0 solve for lazy-cut screening & x_scale (identical to exact x1 to ~1e-13)
            dF_all_tmp = np.zeros(n_prod, dtype=np.float64)
            dF_all_tmp[p_idx] = dF_p
            dF_all_tmp[s_idx] = dF_s
            rhs_tmp = model.y0_bal + np.asarray(model.D_fin.dot(dF_all_tmp), dtype=np.float64).reshape(-1)
            if xi_opt.size > 0 and cur_ctx.flat_peers:
                col_db_tmp: dict[int, np.ndarray] = {}
                for o_i, opt in enumerate(cur_ctx.flat_peers):
                    xv = float(xi_opt[o_i])
                    if xv > 1.0e-15:
                        col_db_tmp[opt.act_pos] = (
                            col_db_tmp[opt.act_pos] + xv * opt.db_col
                            if opt.act_pos in col_db_tmp
                            else xv * opt.db_col
                        )
                for a_pos, db_sum in col_db_tmp.items():
                    rhs_tmp += np.asarray(cur_ctx.U_lift_mats[a_pos].dot(db_sum), dtype=np.float64).reshape(-1)
            x1_fast, fast_ok, _ = solve_leontief_sparse(model.A0, rhs_tmp, transpose=False, tol=1.0e-11)
            if fast_ok:
                if _check_and_add_lazy_cuts(x1_fast):
                    total_lazy_rounds += 1
                    continue
                x1_feas_fast = (
                    float(np.min(x1_fast, initial=0.0)) >= -tols.x1_min
                    and (
                        spec.allow_inactive_activation
                        or float(np.max(np.abs(x1_fast[model.x0 <= 1.0e-12]), initial=0.0)) <= tols.inactive_x0_zero
                    )
                )
                if x1_feas_fast:
                    check_lag_now = bool(
                        has_gap_target
                        and lagrangian_dual_iters > 0
                        and rm_dual_ok
                        and (pricing_rounds > 0)
                        and (dual_bound_check_interval <= 1 or (pricing_rounds % dual_bound_check_interval == 0))
                    )
                    internal_pricing_evals += 1
                    pa_int = _evaluate_rcot_pricing_audit(
                        model, cur_ctx, env, spec, res=res_for_pricing, recon_x1=x1_fast,
                        phase1_mode=False, pr_row_scales=pr_row_scales,
                        eq_meta=eq_meta, ub_meta=ub_meta,
                        lazy_cut_cells=lazy_cut_cells, lazy_zero_cells=lazy_zero_cells,
                        frozen_idx=frozen_idx, row_prod=row_prod, chi_all=chi_all,
                        x0_prod=x0_prod, cols_by_prod=cols_by_prod,
                        bounds=bounds, idx_pp=idx_pp, idx_lam=idx_lam,
                        has_lam_var=has_lam_var, hp_p=hp_p, hm_p=hm_p,
                        hp_s=hp_s, hm_s=hm_s,
                        S_scale=S, B_tilde=B_tilde, rm_dual_base=rm_dual_base,
                        compute_lagrangian_bound=check_lag_now,
                        lagrangian_iters=lagrangian_dual_iters,
                        tols=tols,
                        frozen_dx_idx=frozen_dx_idx if n_frdx > 0 else None,
                        frdx_row_scales=frdx_row_scales if n_frdx > 0 else None,
                        W_frdx=W_frdx_use if n_frdx > 0 else None,
                        dir_pos_pairs=dir_pos_pairs,
                        dir_neg_pairs=dir_neg_pairs,
                        dir_pos_scales=dir_pos_scales,
                        dir_neg_scales=dir_neg_scales,
                        lazy_nn_scales=lazy_nn_scales,
                        lazy_zero_scales=lazy_zero_scales,
                        act_nn_scales=act_nn_scales,
                        frozen_scales=frozen_scales,
                        dhist_scales=dhist_scales,
                        sign_guard_scales=sign_guard_scales,
                        r_fd_cert=rm_r_fd,
                        r_lam_cert=rm_r_lam,
                        dead_peer_mask=dead_peer_mask,
                    )
                    if pa_int.max_act_dual_err <= tols.pricing_dual_check_tol:
                        lp_primal_est = _lp_primal_units()
                        eta_lp_dual = (rm_dual_base - pa_int.eta_cert * B_tilde) if (math.isfinite(rm_dual_base) and math.isfinite(pa_int.eta_cert)) else math.nan
                        best_lp_dual = max(eta_lp_dual, pa_int.lagrangian_dual_obj) if (math.isfinite(eta_lp_dual) and math.isfinite(pa_int.lagrangian_dual_obj)) else (
                            pa_int.lagrangian_dual_obj if math.isfinite(pa_int.lagrangian_dual_obj) else eta_lp_dual
                        )
                        _, est_gap, _ = _lp_dual_to_objective_bound(best_lp_dual, lp_primal_est)
                        stop_gap_tol = pricing_gap_abs_tol + pricing_gap_rel_tol * max(1.0, abs(lp_primal_est))
                        already_done = (
                            (pa_int.neg_cell_count == 0)
                            or (has_gap_target and math.isfinite(est_gap) and est_gap <= stop_gap_tol)
                        )
                        if not already_done:
                            pool = pa_int.candidates if pa_int.candidates else pa_int.eta_candidates
                            if pool:
                                cur_ctx, n_added = _expand_from_pool(cur_ctx, pool)
                                if n_added > 0:
                                    pricing_added += n_added
                                    pricing_rounds += 1
                                    continue

        # On ANY terminating round, if IPM still lacks a certified dual bound (rm_unb_neg > 0 or
        # not rm_dual_ok) even after Step A/B repair, retry once with dual simplex BEFORE final
        # reconstruction & pricing audit — zero DS cost on expanding rounds!
        if enable_pricing and (rm_unb_neg > 0 or not rm_dual_ok) and used_ipm:
            internal_lp_solves += 1
            res_ds = run_linprog_highs(
                c=c_obj, A_ub=A_ub_mat, b_ub=b_ub_vec,
                A_eq=A_eq_mat, b_eq=b_eq_vec, bounds=bounds, prefer_ipm=False,
            )
            if (
                res_ds.success and res_ds.x is not None
                and hasattr(res_ds, "eqlin") and res_ds.eqlin is not None
                and hasattr(res_ds, "ineqlin") and res_ds.ineqlin is not None
                and getattr(res_ds, "full_lower_marginals", None) is not None
            ):
                aud2 = _reconstruct_certified_dual_audit(
                    c=c_obj, A_eq=A_eq_mat, b_eq=b_eq_vec, A_ub=A_ub_mat, b_ub=b_ub_vec,
                    bounds=bounds, res=res_ds, valid_upper_bounds=opt_valid_ub,
                    x_act_eq_slice=x_act_eq_sl,
                    x_act_var_slice=x_act_var_sl,
                    epigraph_ub_slices=epigraph_ub_sl,
                    lam_var_idx=idx_lam if has_lam_var else None,
                )
                incons2 = tols.bound_inconsistency_tol * max(1.0, abs(float(res_ds.fun)))
                ok2 = (
                    aud2.unbounded_bad == 0
                    and math.isfinite(aud2.d_cert)
                    and aud2.d_cert <= float(res_ds.fun) + incons2
                )
                if ok2:
                    res = res_ds
                    raw_x = np.asarray(res.x, dtype=np.float64)
                    sol = np.maximum(raw_x, 0.0)
                    xi_opt = sol[:m_eff] * S if use_rec else np.zeros(m_peer, dtype=np.float64)
                    dF_p = (sol[idx_pp:idx_pn] - sol[idx_pn:idx_sp]) * S
                    dF_s = (sol[idx_sp:idx_sn] - sol[idx_sn : idx_sn + n_s]) * S
                    lam_val = float(sol[idx_lam]) if has_lam_var else math.nan
                    tau_val = float(sol[idx_tau]) if has_tau_var else None
                    rm_aud = aud2
                    rm_dual_cert = aud2.d_cert
                    rm_dual_obj = aud2.raw_dual
                    rm_pd_gap = aud2.raw_pd_gap
                    rm_dfeas = aud2.raw_dfeas
                    rm_unb_neg = aud2.unbounded_bad
                    rm_r_vec = aud2.r_vec
                    rm_yeq_c = aud2.yeq
                    rm_yub_c = aud2.yub_neg
                    rm_dual_ok = True
                    dual_bound_inconsistent = False
                    rm_dual_base = rm_dual_cert
                    rm_r_fd = rm_r_vec[idx_pp : idx_sn + n_s] if rm_r_vec is not None else None
                    rm_r_lam = float(rm_r_vec[idx_lam]) if (rm_r_vec is not None and has_lam_var) else None
                    res_for_pricing = _wrap_certified_dual_res(res, rm_yeq_c, rm_yub_c, rm_r_vec)
                    can_price_this_round = bool(enable_pricing and recipes_enabled_full_lib)

        # FULL INDEPENDENT RECONSTRUCTION (always executed on every returned state!)
        if use_rec and A0_csc_cached is None:
            A0_csc_cached = _cached_csc(model.A0)
        recon = reconstruct_rcot_state(
            model, cur_ctx, env,
            xi_opt=xi_opt, dF_primary=dF_p, dF_secondary=dF_s,
            target_matrix=spec.target_matrix, target_rhs=spec.target_rhs,
            A0_csc=A0_csc_cached,
            tau_opt=tau_val,
            tols=tols,
        )

        # INNER LOOP: Lazy x_{1,i} >= 0 and inactive-cell x_{1,i} = 0 cutting planes on exact reconstructed x_1
        if _check_and_add_lazy_cuts(recon.x1):
            total_lazy_rounds += 1
            continue

        # Convert objective to reconstructed physical/economic units
        lp_obj_units = _lp_primal_units()
        if spec.objective == "min_primary_stretch":
            obj_v = float(recon.lambda_primary_realized)
        elif spec.objective == "min_common_stretch":
            obj_v = float(recon.common_stretch_realized)
        elif spec.objective == "min_recipe_turnover":
            obj_v = float(recon.lambda_rec_realized)
        elif spec.objective == "min_pressure":
            obj_v = float(recon.delta_pressures[spec.objective_pressure_idx])
        elif spec.objective == "max_va":
            obj_v = float(recon.va_change_frac)
        elif spec.objective == "max_tau":
            obj_v = float(recon.tau_realized)
        else:
            obj_v = float(recon.dF_all[int(spec.objective_product_idx)])

        # INDEPENDENT VALIDATION BEFORE INCUMBENT-DERIVED DUAL BOUNDS & FINAL PRICING (R6!)
        val_rep = validate_rcot_solution(
            model, cur_ctx, env, recon, spec,
            xi_opt=xi_opt, dF_primary=dF_p, dF_secondary=dF_s,
            primary_stretch_opt=lam_val if has_lam_var else recon.lambda_primary_realized,
            lp_obj_reconstructed_units=lp_obj_units,
            tols=tols,
            raw_lp_x=raw_x, A_eq=A_eq_mat, b_eq=b_eq_vec,
            A_ub=A_ub_mat, b_ub=b_ub_vec, bounds=bounds,
            c_obj=c_obj,
            tau_opt=tau_val,
        )
        if (not val_rep.passed) and use_rec and (not simplex_retry_done):
            simplex_retry_done = True
            force_simplex_next = True
            continue

        # R6: For minimum-demand problems with an independently VALIDATED feasible incumbent,
        # derive mathematically valid upper bounds on D and demand variables whenever needed!
        incumbent_fd_ub_vec: np.ndarray | None = None
        if val_rep.passed and has_lam_var and math.isfinite(obj_v) and obj_v >= 0.0:
            u_d_inc = obj_v + (tols.obj_abs + tols.obj_rel * max(1.0, abs(obj_v)))
            inc_ub = opt_valid_ub.copy()
            inc_ub[idx_lam] = min(inc_ub[idx_lam], u_d_inc)
            inc_ub[idx_pp:idx_pn] = np.minimum(inc_ub[idx_pp:idx_pn], u_d_inc * hp_p)
            inc_ub[idx_pn:idx_sp] = np.minimum(
                inc_ub[idx_pn:idx_sp],
                np.minimum(model.F0_pos[p_idx] / S, u_d_inc * hm_p),
            )
            if is_common_mode and fixed_s_arr is None:
                inc_ub[idx_sp:idx_sn] = np.minimum(inc_ub[idx_sp:idx_sn], u_d_inc * hp_s)
                inc_ub[idx_sn : idx_sn + n_s] = np.minimum(
                    inc_ub[idx_sn : idx_sn + n_s],
                    np.minimum(model.F0_pos[s_idx] / S, u_d_inc * hm_s),
                )
            for k_b, (lo_b, _) in enumerate(bounds):
                if lo_b is not None and math.isfinite(float(lo_b)) and inc_ub[k_b] < float(lo_b):
                    inc_ub[k_b] = opt_valid_ub[k_b]
            opt_valid_ub = inc_ub
            incumbent_fd_ub_vec = inc_ub[idx_pp : idx_sn + n_s].copy()
            if not rm_dual_ok:
                aud_inc = _reconstruct_certified_dual_audit(
                    c=c_obj, A_eq=A_eq_mat, b_eq=b_eq_vec, A_ub=A_ub_mat, b_ub=b_ub_vec,
                    bounds=bounds, res=res, valid_upper_bounds=inc_ub,
                    x_act_eq_slice=x_act_eq_sl,
                    x_act_var_slice=x_act_var_sl,
                    epigraph_ub_slices=epigraph_ub_sl,
                    lam_var_idx=idx_lam,
                )
                incons_inc = tols.bound_inconsistency_tol * max(1.0, abs(float(res.fun)))
                if (
                    aud_inc.unbounded_bad == 0
                    and math.isfinite(aud_inc.d_cert)
                    and aud_inc.d_cert <= float(res.fun) + incons_inc
                ):
                    rm_aud = aud_inc
                    rm_dual_cert = aud_inc.d_cert
                    rm_dual_obj = aud_inc.raw_dual
                    rm_pd_gap = aud_inc.raw_pd_gap
                    rm_dfeas = aud_inc.raw_dfeas
                    rm_unb_neg = aud_inc.unbounded_bad
                    rm_r_vec = aud_inc.r_vec
                    rm_yeq_c = aud_inc.yeq
                    rm_yub_c = aud_inc.yub_neg
                    rm_dual_ok = True
                    dual_bound_inconsistent = False
                    rm_dual_base = rm_dual_cert
                    rm_r_fd = rm_r_vec[idx_pp : idx_sn + n_s] if rm_r_vec is not None else None
                    rm_r_lam = float(rm_r_vec[idx_lam]) if rm_r_vec is not None else None
                    res_for_pricing = _wrap_certified_dual_res(res, rm_yeq_c, rm_yub_c, rm_r_vec)

        primal_bound = obj_v
        if not recipes_enabled_full_lib:
            dual_bound, optimality_gap, db_incons = _lp_dual_to_objective_bound(rm_dual_base, primal_bound)
            dual_bound_inconsistent = bool(dual_bound_inconsistent or db_incons)
        else:
            dual_bound = math.nan
            optimality_gap = math.nan
        gap_certified_stop = False

        # FINAL OUTER PRICING AUDIT + EXACT OMITTED-CELL LAGRANGIAN DUAL BOUND (also runs when m_peer == 0!)
        if (
            can_price_this_round
            and recon.min_x1_all >= -tols.x1_min
            and (spec.allow_inactive_activation or recon.max_abs_inactive_x0_x1 <= tols.inactive_x0_zero)
        ):
            pricing_checked = True
            internal_pricing_evals += 1
            pa_fin = _evaluate_rcot_pricing_audit(
                model, cur_ctx, env, spec, res=res_for_pricing, recon_x1=recon.x1,
                phase1_mode=False, pr_row_scales=pr_row_scales,
                eq_meta=eq_meta, ub_meta=ub_meta,
                lazy_cut_cells=lazy_cut_cells, lazy_zero_cells=lazy_zero_cells,
                frozen_idx=frozen_idx, row_prod=row_prod, chi_all=chi_all,
                x0_prod=x0_prod, cols_by_prod=cols_by_prod,
                bounds=bounds, idx_pp=idx_pp, idx_lam=idx_lam,
                has_lam_var=has_lam_var, hp_p=hp_p, hm_p=hm_p,
                hp_s=hp_s, hm_s=hm_s,
                S_scale=S, B_tilde=B_tilde, rm_dual_base=rm_dual_base,
                compute_lagrangian_bound=bool(rm_dual_ok and lagrangian_dual_iters > 0),
                lagrangian_iters=lagrangian_dual_iters,
                tols=tols,
                frozen_dx_idx=frozen_dx_idx if n_frdx > 0 else None,
                frdx_row_scales=frdx_row_scales if n_frdx > 0 else None,
                W_frdx=W_frdx_use if n_frdx > 0 else None,
                dir_pos_pairs=dir_pos_pairs,
                dir_neg_pairs=dir_neg_pairs,
                dir_pos_scales=dir_pos_scales,
                dir_neg_scales=dir_neg_scales,
                lazy_nn_scales=lazy_nn_scales,
                lazy_zero_scales=lazy_zero_scales,
                act_nn_scales=act_nn_scales,
                frozen_scales=frozen_scales,
                dhist_scales=dhist_scales,
                sign_guard_scales=sign_guard_scales,
                r_fd_cert=rm_r_fd,
                r_lam_cert=rm_r_lam,
                dead_peer_mask=dead_peer_mask,
                incumbent_fd_ub=incumbent_fd_ub_vec,
            )
            d_err = pa_fin.max_act_dual_err
            min_rc = pa_fin.min_rc_global
            neg_cnt = pa_fin.neg_cell_count
            eta_max = pa_fin.eta_cert
            lag_dual = pa_fin.lagrangian_dual_obj
            cands = pa_fin.candidates
            eta_cands = pa_fin.eta_candidates
            pricing_dual_err = d_err
            pricing_max_act_abs_err = pa_fin.max_act_abs_err
            pricing_min_rc = min_rc
            pricing_neg_rc_count = neg_cnt
            pricing_eta_max = eta_max
            pricing_eta_max_raw = pa_fin.eta_raw
            pricing_adj_res_inf = pa_fin.adj_res_inf
            pricing_rc_unc_slope = pa_fin.rc_unc_slope
            if d_err <= tols.pricing_dual_check_tol:
                eta_lp_dual = (rm_dual_base - eta_max * B_tilde) if (math.isfinite(rm_dual_base) and math.isfinite(eta_max)) else math.nan
                best_lp_dual = max(eta_lp_dual, lag_dual) if (math.isfinite(eta_lp_dual) and math.isfinite(lag_dual)) else (
                    lag_dual if math.isfinite(lag_dual) else eta_lp_dual
                )
                dual_bound, optimality_gap, db_incons = _lp_dual_to_objective_bound(best_lp_dual, primal_bound)
                dual_bound_inconsistent = bool(dual_bound_inconsistent or db_incons)
                cert_gap_tol = tols.obj_abs + tols.obj_rel * max(1.0, abs(primal_bound))
                scalarized_press = (
                    spec.objective == "min_pressure"
                    and spec.secondary_pressure_idx is not None
                    and spec.augmecon_eps > 0.0
                )
                if scalarized_press:
                    gap_certified = False
                    pricing_certified = False
                else:
                    gap_certified = bool(math.isfinite(optimality_gap) and optimality_gap <= cert_gap_tol and not dual_bound_inconsistent)
                    target_gap_tol = pricing_gap_abs_tol + pricing_gap_rel_tol * max(1.0, abs(primal_bound))
                    if neg_cnt == 0 and gap_certified:
                        pricing_certified = True
                    elif has_gap_target and math.isfinite(optimality_gap) and optimality_gap <= target_gap_tol and not dual_bound_inconsistent:
                        pricing_certified = True
                        gap_certified_stop = True
                    elif pricing_rounds < max_pricing_rounds:
                        pool = cands if cands else eta_cands
                        if pool:
                            cur_ctx, n_added = _expand_from_pool(cur_ctx, pool)
                            if n_added > 0:
                                pricing_added += n_added
                                pricing_rounds += 1
                                continue
                        pricing_certified = False
                    else:
                        pricing_certified = False
            else:
                pricing_certified = False

        lp_census = compute_lp_conditioning_census(
            A_eq=A_eq_mat, b_eq=b_eq_vec, eq_meta=eq_meta, eq_row_scales=eq_row_scales,
            A_ub=A_ub_mat, b_ub=b_ub_vec, ub_meta=ub_meta, ub_row_scales=ub_row_scales,
            x_sol=raw_x,
            valid_var_upper_bounds=opt_valid_ub,
            flow_unit_scale_S=S,
        )
        dual_sum = _extract_rcot_dual_summary(
            model, cur_ctx, res=res, eq_meta=eq_meta, ub_meta=ub_meta,
            eq_row_scales=eq_row_scales, ub_row_scales=ub_row_scales,
            conditioning_census=lp_census,
        )

        if not val_rep.passed:
            final_status = "validation_failed"
            pricing_certified = False
        elif enable_pricing and recipes_enabled_full_lib:
            scalarized_excl = (
                spec.objective == "min_pressure"
                and spec.secondary_pressure_idx is not None
                and spec.augmecon_eps > 0.0
            )
            if scalarized_excl:
                pricing_certified = False
                final_status = "restricted_optimal"
            elif pricing_certified:
                final_status = "full_library_gap_certified" if gap_certified_stop else "full_library_certified"
            elif pricing_checked and math.isfinite(pricing_dual_err) and pricing_dual_err <= tols.pricing_dual_check_tol:
                final_status = "pricing_round_limit_reached"
            else:
                final_status = "restricted_optimal"
        else:
            final_status = "restricted_optimal"

        return (
            RcotSolveResult(
                status=final_status,
                objective_value=obj_v,
                xi_opt=xi_opt,
                dF_primary=dF_p,
                dF_secondary=dF_s,
                primary_stretch_opt=lam_val if has_lam_var else recon.lambda_primary_realized,
                reconstructed=recon,
                validation=val_rep,
                lazy_cut_rounds=total_lazy_rounds,
                lazy_cuts_added=len(lazy_cut_cells) + len(lazy_zero_cells),
                pricing_checked=pricing_checked,
                pricing_certified=pricing_certified,
                pricing_dual_check_err=pricing_dual_err,
                pricing_min_reduced_cost=pricing_min_rc,
                pricing_neg_rc_count=pricing_neg_rc_count,
                pricing_rounds=pricing_rounds,
                pricing_added_cols=pricing_added,
                active_cols_final=k_act,
                active_nonbaseline_options=int(np.count_nonzero(xi_opt > 1.0e-8)),
                solve_seconds=perf_counter() - t0,
                peak_rss_mb=_peak_rss_mb(),
                dual_summary=dual_sum,
                primal_bound=primal_bound,
                dual_bound=dual_bound,
                optimality_gap=optimality_gap,
                restricted_dual_obj=rm_dual_cert if math.isfinite(rm_dual_cert) else rm_dual_obj,
                primal_dual_gap=rm_pd_gap,
                dual_feasibility_err=rm_dfeas,
                pricing_eta_max=pricing_eta_max,
                phase1_primal_obj=phase1_primal_obj,
                phase1_dual_lower_bound=phase1_dual_lb,
                tau_opt=float(tau_val) if tau_val is not None else math.nan,
                internal_lp_solves=internal_lp_solves,
                internal_phase1_solves=internal_phase1_solves,
                internal_pricing_evals=internal_pricing_evals,
                dual_bound_certified_ok=bool(rm_dual_ok),
                dual_unbounded_neg_rc_count=int(rm_unb_neg),
                lp_conditioning_census=lp_census,
                raw_highs_dual_obj=rm_dual_obj,
                raw_highs_dual_feas_err=rm_dfeas,
                repaired_dual_obj=rm_aud.repaired_dual_obj,
                repaired_dual_feas_err=rm_aud.repaired_dfeas,
                dual_residual_correction=rm_aud.residual_correction,
                dual_bound_inconsistent=dual_bound_inconsistent,
                pricing_adj_residual_inf=pricing_adj_res_inf,
                pricing_rc_uncertainty_slope=pricing_rc_unc_slope,
                pricing_max_act_abs_err=pricing_max_act_abs_err,
                pricing_eta_max_raw=pricing_eta_max_raw,
            ),
            cur_ctx,
        )


def solve_lexicographic_rcot_lp(
    model: RcotModelInputs,
    ctx: RcotActiveContext,
    env: RcotEnvelope,
    spec: RcotLPProblemSpec,
    *,
    secondary_pressure_idx: int | None = None,
    secondary_objective: str | None = None,
    lex_rel_tol: float = 1.0e-7,
    lock_abs_tol: float | None = None,
    stage1_result: RcotSolveResult | None = None,
    **solve_kwargs: Any,
) -> tuple[RcotSolveResult, RcotActiveContext]:
    """Exact 2-stage lexicographic RCOT optimization with strictly separated stage bounds.

    Supports all Figure 10 v5 and legacy lexicographic pairs:
      1. ``min_common_stretch -> min_recipe_turnover`` (Panel A)
      2. ``min_common_stretch -> min_pressure`` (Panels B1/B2, C1/C2, D)
      3. ``min_pressure -> min_common_stretch`` (1x ecological anchors)
      4. ``min_pressure -> min_pressure`` (legacy v4 Pareto mode)

    If ``stage1_result`` is provided (e.g. valid Stage-1 reuse from Panel A in Panel B),
    Stage 1 is reused directly and ONLY Stage 2 is solved at the locked primary face.
    Stage 1 and Stage 2 bounds remain strictly separate, and Stage 2 failure or lock
    violation fails closed (never silently returning Stage 1).
    """
    tols = solve_kwargs.get("tols", DEFAULT_RCOT_TOLERANCES)
    sec_obj = secondary_objective or ("min_pressure" if secondary_pressure_idx is not None else None)

    if stage1_result is not None:
        sr1 = stage1_result
        ctx1 = ctx
    else:
        spec1 = replace(spec, augmecon_eps=0.0, secondary_pressure_idx=None)
        sr1, ctx1 = solve_rcot_lp(model, ctx, env, spec1, **solve_kwargs)

    if not is_valid_primal_optimum(sr1.status) or sr1.reconstructed is None:
        return (
            replace(
                sr1,
                primary_status=sr1.status,
                secondary_status="skipped_primary_not_optimal",
                primary_objective_value=sr1.objective_value,
                primary_dual_bound=sr1.dual_bound,
                primary_optimality_gap=sr1.optimality_gap,
                secondary_certified_conditional_on_lock=False,
            ),
            ctx1,
        )

    if sec_obj is None or spec.objective not in ("min_common_stretch", "min_pressure"):
        return (
            replace(
                sr1,
                primary_status=sr1.status,
                secondary_status="skipped_no_secondary_objective",
                primary_objective_value=sr1.objective_value,
                primary_dual_bound=sr1.dual_bound,
                primary_optimality_gap=sr1.optimality_gap,
                secondary_certified_conditional_on_lock=None,
            ),
            ctx1,
        )

    # Trivial zero-recipe Panel A Stage 2 skip (T == 0 identically ONLY when recipes are disabled in full library!)
    if sec_obj == "min_recipe_turnover" and not (
        spec.allow_recipes and spec.recipe_lambda > 0.0 and bool(ctx1.recipe_sources) and env.H_rec_all > 0.0
    ):
        return (
            replace(
                sr1,
                primary_status=sr1.status,
                secondary_status="trivial_zero_recipe",
                primary_objective_value=sr1.objective_value,
                secondary_objective_value=0.0,
                primary_lock_tol=0.0,
                primary_lock_verified=True,
                primary_dual_bound=sr1.dual_bound,
                primary_optimality_gap=sr1.optimality_gap,
                secondary_dual_bound=0.0,
                secondary_optimality_gap=0.0,
                secondary_certified_conditional_on_lock=True,
                primary_lock_widened=False,
                primary_stage1_objective_value=sr1.objective_value,
                primary_deterioration=0.0,
                lexicographic_qualification="exact_lock",
            ),
            ctx1,
        )

    def _build_stage2_spec(
        sr_primary: RcotSolveResult,
        *,
        rel_tol_override: float | None = None,
        abs_tol_override: float | None = None,
    ) -> tuple[RcotLPProblemSpec, float, float, float]:
        assert sr_primary.reconstructed is not None
        r_tol = lex_rel_tol if rel_tol_override is None else float(rel_tol_override)
        if spec.objective == "min_common_stretch":
            v1 = float(sr_primary.reconstructed.common_stretch_realized)
            abs_t = (1.0e-7 if lock_abs_tol is None else float(lock_abs_tol)) if abs_tol_override is None else float(abs_tol_override)
            ltol = abs_t + r_tol * max(1.0, abs(v1))
            lub = min(float(spec.common_stretch_cap), v1 + ltol) if spec.common_stretch_cap is not None else (v1 + ltol)
            if sec_obj == "min_recipe_turnover":
                s2 = replace(
                    spec,
                    objective="min_recipe_turnover",
                    stretch_mode="common_epigraph",
                    common_stretch_cap=lub,
                    secondary_pressure_idx=None,
                    augmecon_eps=0.0,
                )
            elif sec_obj == "min_pressure":
                if secondary_pressure_idx is None:
                    raise ValueError("secondary_pressure_idx required when secondary_objective='min_pressure'")
                s2 = replace(
                    spec,
                    objective="min_pressure",
                    objective_pressure_idx=int(secondary_pressure_idx),
                    stretch_mode="common_epigraph",
                    common_stretch_cap=lub,
                    secondary_pressure_idx=None,
                    augmecon_eps=0.0,
                )
            else:
                raise ValueError(f"Unsupported secondary_objective {sec_obj!r} for primary 'min_common_stretch'")
            return s2, v1, ltol, lub

        # Primary is min_pressure
        p_i_loc = spec.objective_pressure_idx
        v1 = float(sr_primary.reconstructed.delta_pressures[p_i_loc])
        base_p = abs(float(model.baseline_pressure_totals[p_i_loc]))
        abs_t = (1.0e-4 if lock_abs_tol is None else float(lock_abs_tol)) if abs_tol_override is None else float(abs_tol_override)
        ltol = abs_t + r_tol * max(1.0, abs(v1), base_p)
        ubs = dict(spec.pressure_upper_bounds or {})
        lub = min(float(ubs[p_i_loc]), v1 + ltol) if p_i_loc in ubs else (v1 + ltol)
        ubs[p_i_loc] = lub
        if sec_obj == "min_pressure":
            if secondary_pressure_idx is None:
                raise ValueError("secondary_pressure_idx required when secondary_objective='min_pressure'")
            s2 = replace(
                spec,
                objective="min_pressure",
                objective_pressure_idx=int(secondary_pressure_idx),
                secondary_pressure_idx=None,
                augmecon_eps=0.0,
                pressure_upper_bounds=ubs,
            )
        elif sec_obj == "min_common_stretch":
            s2 = replace(
                spec,
                objective="min_common_stretch",
                stretch_mode="common_epigraph",
                secondary_pressure_idx=None,
                augmecon_eps=0.0,
                pressure_upper_bounds=ubs,
            )
        else:
            raise ValueError(f"Unsupported secondary_objective {sec_obj!r} for primary 'min_pressure'")
        return s2, v1, ltol, lub

    def _extract_primary_secondary_vals(recon_s2: RcotReconstructedState) -> tuple[float, float]:
        if spec.objective == "min_common_stretch":
            v_p1 = float(recon_s2.common_stretch_realized)
        else:
            v_p1 = float(recon_s2.delta_pressures[spec.objective_pressure_idx])
        if sec_obj == "min_recipe_turnover":
            v_p2 = float(recon_s2.lambda_rec_realized)
        elif sec_obj == "min_common_stretch":
            v_p2 = float(recon_s2.common_stretch_realized)
        else:
            assert secondary_pressure_idx is not None
            v_p2 = float(recon_s2.delta_pressures[int(secondary_pressure_idx)])
        return v_p1, v_p2

    def _verify_lock(v_p1: float, lub: float) -> bool:
        if not math.isfinite(v_p1):
            return False
        if spec.objective == "min_common_stretch":
            vtol = tols.obj_abs + tols.obj_rel * max(1.0, abs(lub))
            return bool(v_p1 <= lub + vtol)
        p_i_loc = spec.objective_pressure_idx
        base_p = abs(float(model.baseline_pressure_totals[p_i_loc]))
        vtol = tols.pressure_abs + tols.pressure_rel * max(1.0, base_p, abs(lub))
        return bool(v_p1 <= lub + vtol)

    extra_lp_solves = 0
    extra_p1_solves = 0
    extra_pricing_evals = 0
    extra_seconds = 0.0

    def _solve_stage2_with_borderline_retry(
        sr_prim: RcotSolveResult,
        ctx_in: RcotActiveContext,
        kw: dict[str, Any],
    ) -> tuple[RcotSolveResult, RcotActiveContext, RcotLPProblemSpec, float, float, float, bool]:
        nonlocal extra_lp_solves, extra_p1_solves, extra_pricing_evals, extra_seconds
        s2, v1, ltol, lub = _build_stage2_spec(sr_prim)
        r2, c2 = solve_rcot_lp(model, ctx_in, env, s2, **kw)
        # R8: Missing Phase-I evidence (NaN) is NEVER evidence that infeasibility is merely borderline!
        # Require explicit finite Phase-I violation 0 <= phase1_primal_obj <= 1e-4 before widening,
        # and explicitly qualify any widened-lock solution as tolerance-qualified.
        if (
            r2.status in ("infeasible_restricted", "infeasible_pricing_round_limit")
            and math.isfinite(r2.phase1_primal_obj)
            and 0.0 <= r2.phase1_primal_obj <= 1.0e-4
            and lex_rel_tol < 5.0e-5
        ):
            retry_rel = max(2.0e-5, min(5.0e-5, 20.0 * r2.phase1_primal_obj))
            retry_abs = (
                (max(1.0e-5, float(lock_abs_tol)) if lock_abs_tol is not None else 1.0e-5)
                if spec.objective == "min_common_stretch"
                else None
            )
            s2_r, v1_r, ltol_r, lub_r = _build_stage2_spec(
                sr_prim, rel_tol_override=retry_rel, abs_tol_override=retry_abs,
            )
            if lub_r > lub + 1.0e-12:
                extra_lp_solves += r2.internal_lp_solves
                extra_p1_solves += r2.internal_phase1_solves
                extra_pricing_evals += r2.internal_pricing_evals
                extra_seconds += r2.solve_seconds
                r2_try, c2_try = solve_rcot_lp(model, c2, env, s2_r, **kw)
                if is_valid_primal_optimum(r2_try.status) and r2_try.reconstructed is not None:
                    return r2_try, c2_try, s2_r, v1_r, ltol_r, lub_r, True
                r2, c2 = r2_try, c2_try
                s2, v1, ltol, lub = s2_r, v1_r, ltol_r, lub_r
                return r2, c2, s2, v1, ltol, lub, True
        return r2, c2, s2, v1, ltol, lub, False

    ctx1_opt_keys = {(int(o.col_j), str(o.option_id)) for o in ctx1.flat_peers}
    sr2, ctx2, spec2, val1, lock_tol, lock_ub, lock_widened = _solve_stage2_with_borderline_retry(sr1, ctx1, solve_kwargs)

    # R8: If Stage 2 pricing expanded ctx1 -> ctx2, re-audit Stage 1 on the final library ctx2
    # unconditionally UNLESS Stage 1 already has a full-library certificate within lock_tol!
    stage1_reaudited = False
    stage1_reaudit_failed = False
    ctx2_opt_keys = {(int(o.col_j), str(o.option_id)) for o in ctx2.flat_peers}
    stage1_already_certified_tight = bool(
        sr1.pricing_certified
        and math.isfinite(sr1.optimality_gap)
        and sr1.optimality_gap <= lock_tol
    )
    if (
        (len(ctx2.flat_peers) > len(ctx1.flat_peers) or ctx2_opt_keys != ctx1_opt_keys)
        and (not stage1_already_certified_tight)
    ):
        spec1_resync = replace(spec, augmecon_eps=0.0, secondary_pressure_idx=None)
        resync_kwargs = dict(solve_kwargs)
        resync_kwargs["max_pricing_rounds"] = 0
        sr1_new, ctx1_new = solve_rcot_lp(model, ctx2, env, spec1_resync, **resync_kwargs)
        if is_valid_primal_optimum(sr1_new.status) and sr1_new.reconstructed is not None:
            stage1_reaudited = True
            extra_lp_solves += sr1.internal_lp_solves
            extra_p1_solves += sr1.internal_phase1_solves
            extra_pricing_evals += sr1.internal_pricing_evals
            extra_seconds += sr1.solve_seconds
            _ns2, new_val1, new_lock_tol, new_lock_ub = _build_stage2_spec(sr1_new)
            sr1 = sr1_new
            ctx1 = ctx1_new
            sr2_exceeds_new = (
                sr2.reconstructed is not None
                and not _verify_lock(
                    _extract_primary_secondary_vals(sr2.reconstructed)[0],
                    min(lock_ub, new_val1 + lock_tol),
                )
            )
            if new_val1 < val1 - lock_tol or (not is_valid_primal_optimum(sr2.status)) or sr2_exceeds_new:
                extra_lp_solves += sr2.internal_lp_solves
                extra_p1_solves += sr2.internal_phase1_solves
                extra_pricing_evals += sr2.internal_pricing_evals
                extra_seconds += sr2.solve_seconds
                sr2, ctx2, spec2, val1, lock_tol, lock_ub, lock_widened = _solve_stage2_with_borderline_retry(
                    sr1, ctx1, resync_kwargs,
                )
            else:
                val1 = min(val1, new_val1)
                lock_tol = max(lock_tol, lock_ub - val1)
        else:
            stage1_reaudit_failed = True
            extra_lp_solves += sr1_new.internal_lp_solves
            extra_p1_solves += sr1_new.internal_phase1_solves
            extra_pricing_evals += sr1_new.internal_pricing_evals
            extra_seconds += sr1_new.solve_seconds

    def _combine_max_finite(a: float, b: float) -> float:
        vals = [v for v in (a, b) if math.isfinite(v)]
        return max(vals) if vals else math.nan

    def _combine_min_finite(a: float, b: float) -> float:
        vals = [v for v in (a, b) if math.isfinite(v)]
        return min(vals) if vals else math.nan

    stage2_ok = is_valid_primal_optimum(sr2.status) and sr2.reconstructed is not None and (not stage1_reaudit_failed)
    lock_verified = False
    val2_p1 = math.nan
    val2_p2 = math.nan
    if stage2_ok and sr2.reconstructed is not None:
        val2_p1, val2_p2 = _extract_primary_secondary_vals(sr2.reconstructed)
        lock_verified = _verify_lock(val2_p1, lock_ub)

    tot_lp = sr1.internal_lp_solves + sr2.internal_lp_solves + extra_lp_solves
    tot_p1 = sr1.internal_phase1_solves + sr2.internal_phase1_solves + extra_p1_solves
    tot_pr = sr1.internal_pricing_evals + sr2.internal_pricing_evals + extra_pricing_evals
    tot_sec = sr1.solve_seconds + sr2.solve_seconds + extra_seconds

    if (not stage2_ok) or (not lock_verified):
        fail_status = (
            "lexicographic_stage1_reaudit_failed"
            if stage1_reaudit_failed
            else (
                f"lexicographic_stage2_failed:{sr2.status}"
                if not stage2_ok
                else "lexicographic_lock_violated"
            )
        )
        failed = RcotSolveResult(
            status=fail_status,
            objective_value=math.nan,
            xi_opt=np.zeros_like(sr2.xi_opt),
            dF_primary=np.zeros_like(sr2.dF_primary),
            dF_secondary=np.zeros_like(sr2.dF_secondary),
            primary_stretch_opt=math.nan,
            reconstructed=None,
            validation=sr2.validation,
            lazy_cut_rounds=sr1.lazy_cut_rounds + sr2.lazy_cut_rounds,
            lazy_cuts_added=sr1.lazy_cuts_added + sr2.lazy_cuts_added,
            pricing_checked=bool(sr1.pricing_checked or sr2.pricing_checked),
            pricing_certified=False,
            pricing_dual_check_err=_combine_max_finite(sr1.pricing_dual_check_err, sr2.pricing_dual_check_err),
            pricing_min_reduced_cost=_combine_min_finite(sr1.pricing_min_reduced_cost, sr2.pricing_min_reduced_cost),
            pricing_neg_rc_count=max(0, sr1.pricing_neg_rc_count) + max(0, sr2.pricing_neg_rc_count),
            pricing_rounds=sr1.pricing_rounds + sr2.pricing_rounds,
            pricing_added_cols=sr1.pricing_added_cols + sr2.pricing_added_cols,
            active_cols_final=sr2.active_cols_final,
            active_nonbaseline_options=0,
            solve_seconds=tot_sec,
            peak_rss_mb=max(sr1.peak_rss_mb, sr2.peak_rss_mb),
            dual_summary=sr1.dual_summary,
            primal_bound=math.nan,
            dual_bound=sr1.dual_bound,
            optimality_gap=math.nan,
            restricted_dual_obj=sr2.restricted_dual_obj,
            primal_dual_gap=_combine_max_finite(sr1.primal_dual_gap, sr2.primal_dual_gap),
            dual_feasibility_err=_combine_max_finite(sr1.dual_feasibility_err, sr2.dual_feasibility_err),
            pricing_eta_max=_combine_max_finite(sr1.pricing_eta_max, sr2.pricing_eta_max),
            phase1_primal_obj=sr2.phase1_primal_obj,
            phase1_dual_lower_bound=sr2.phase1_dual_lower_bound,
            primary_status=sr1.status,
            secondary_status=sr2.status,
            primary_objective_value=val1,
            secondary_objective_value=val2_p2,
            primary_lock_tol=lock_tol,
            primary_lock_verified=lock_verified,
            primary_dual_bound=sr1.dual_bound,
            secondary_dual_bound=sr2.dual_bound,
            primary_optimality_gap=sr1.optimality_gap,
            secondary_optimality_gap=sr2.optimality_gap,
            secondary_certified_conditional_on_lock=False,
            internal_lp_solves=tot_lp,
            internal_phase1_solves=tot_p1,
            internal_pricing_evals=tot_pr,
            lp_conditioning_census=(
                tuple(sr1.lp_conditioning_census or ()) + tuple(sr2.lp_conditioning_census or ())
            ) or None,
            primary_fallback_result=sr1,
            stage1_reaudited_on_final_library=stage1_reaudited,
            raw_highs_dual_obj=sr1.raw_highs_dual_obj,
            raw_highs_dual_feas_err=_combine_max_finite(sr1.raw_highs_dual_feas_err, sr2.raw_highs_dual_feas_err),
            repaired_dual_obj=sr1.repaired_dual_obj,
            repaired_dual_feas_err=_combine_max_finite(sr1.repaired_dual_feas_err, sr2.repaired_dual_feas_err),
            dual_residual_correction=sr1.dual_residual_correction,
            dual_bound_inconsistent=bool(sr1.dual_bound_inconsistent or sr2.dual_bound_inconsistent),
            pricing_adj_residual_inf=_combine_max_finite(sr1.pricing_adj_residual_inf, sr2.pricing_adj_residual_inf),
            pricing_rc_uncertainty_slope=_combine_max_finite(sr1.pricing_rc_uncertainty_slope, sr2.pricing_rc_uncertainty_slope),
            pricing_max_act_abs_err=_combine_max_finite(sr1.pricing_max_act_abs_err, sr2.pricing_max_act_abs_err),
            pricing_eta_max_raw=_combine_max_finite(sr1.pricing_eta_max_raw, sr2.pricing_eta_max_raw),
            primary_lock_widened=lock_widened,
            primary_stage1_objective_value=val1,
            primary_deterioration=math.nan,
            lexicographic_qualification="primary_only_fallback",
        )
        return failed, ctx2

    # Both stages succeeded and the primary objective lock is verified on Stage 2's reconstructed state!
    # R8: Widened-lock solutions are NEVER labeled "full_library_certified" and carry explicit
    # tolerance qualification + actual lock width + primary-objective deterioration!
    both_certified = bool(sr1.pricing_certified and sr2.pricing_certified)
    if (not lock_widened) and sr1.status == "full_library_certified" and sr2.status == "full_library_certified":
        combined_status = "full_library_certified"
    elif both_certified and {sr1.status, sr2.status}.issubset({"full_library_certified", "full_library_gap_certified"}):
        combined_status = "full_library_gap_certified"
    elif "pricing_round_limit_reached" in (sr1.status, sr2.status):
        combined_status = "pricing_round_limit_reached"
    else:
        combined_status = "restricted_optimal"

    dual_sum_merged: dict[str, object] | None = None
    if sr1.dual_summary is not None or sr2.dual_summary is not None:
        dual_sum_merged = dict(sr1.dual_summary or {})
        dual_sum_merged["stage2_dual_summary"] = sr2.dual_summary

    p1_gap = max(0.0, val2_p1 - sr1.dual_bound) if math.isfinite(sr1.dual_bound) else math.nan
    p2_gap = sr2.optimality_gap
    prim_det = max(0.0, val2_p1 - val1) if (math.isfinite(val2_p1) and math.isfinite(val1)) else math.nan
    lex_qual = "tolerance_qualified_widened_lock" if lock_widened else "exact_lock"

    merged = RcotSolveResult(
        status=combined_status,
        objective_value=val2_p1,
        xi_opt=sr2.xi_opt,
        dF_primary=sr2.dF_primary,
        dF_secondary=sr2.dF_secondary,
        primary_stretch_opt=sr2.primary_stretch_opt,
        reconstructed=sr2.reconstructed,
        validation=sr2.validation,
        lazy_cut_rounds=sr1.lazy_cut_rounds + sr2.lazy_cut_rounds,
        lazy_cuts_added=sr1.lazy_cuts_added + sr2.lazy_cuts_added,
        pricing_checked=bool(sr1.pricing_checked and sr2.pricing_checked),
        pricing_certified=both_certified,
        pricing_dual_check_err=_combine_max_finite(sr1.pricing_dual_check_err, sr2.pricing_dual_check_err),
        pricing_min_reduced_cost=_combine_min_finite(sr1.pricing_min_reduced_cost, sr2.pricing_min_reduced_cost),
        pricing_neg_rc_count=max(0, sr1.pricing_neg_rc_count) + max(0, sr2.pricing_neg_rc_count),
        pricing_rounds=sr1.pricing_rounds + sr2.pricing_rounds,
        pricing_added_cols=sr1.pricing_added_cols + sr2.pricing_added_cols,
        active_cols_final=sr2.active_cols_final,
        active_nonbaseline_options=sr2.active_nonbaseline_options,
        solve_seconds=tot_sec,
        peak_rss_mb=max(sr1.peak_rss_mb, sr2.peak_rss_mb),
        dual_summary=dual_sum_merged,
        primal_bound=val2_p1,
        dual_bound=sr1.dual_bound,
        optimality_gap=p1_gap,
        restricted_dual_obj=sr1.restricted_dual_obj,
        primal_dual_gap=_combine_max_finite(sr1.primal_dual_gap, sr2.primal_dual_gap),
        dual_feasibility_err=_combine_max_finite(sr1.dual_feasibility_err, sr2.dual_feasibility_err),
        pricing_eta_max=_combine_max_finite(sr1.pricing_eta_max, sr2.pricing_eta_max),
        primary_status=sr1.status,
        secondary_status=sr2.status,
        primary_objective_value=val2_p1,
        secondary_objective_value=val2_p2,
        primary_lock_tol=lock_tol,
        primary_lock_verified=True,
        primary_dual_bound=sr1.dual_bound,
        secondary_dual_bound=sr2.dual_bound,
        primary_optimality_gap=p1_gap,
        secondary_optimality_gap=p2_gap,
        secondary_certified_conditional_on_lock=bool(sr2.pricing_certified),
        internal_lp_solves=tot_lp,
        internal_phase1_solves=tot_p1,
        internal_pricing_evals=tot_pr,
        dual_bound_certified_ok=bool(sr1.dual_bound_certified_ok),
        dual_unbounded_neg_rc_count=int(sr1.dual_unbounded_neg_rc_count),
        lp_conditioning_census=(
            tuple(sr1.lp_conditioning_census or ()) + tuple(sr2.lp_conditioning_census or ())
        ) or None,
        stage1_reaudited_on_final_library=stage1_reaudited,
        raw_highs_dual_obj=sr1.raw_highs_dual_obj,
        raw_highs_dual_feas_err=_combine_max_finite(sr1.raw_highs_dual_feas_err, sr2.raw_highs_dual_feas_err),
        repaired_dual_obj=sr1.repaired_dual_obj,
        repaired_dual_feas_err=_combine_max_finite(sr1.repaired_dual_feas_err, sr2.repaired_dual_feas_err),
        dual_residual_correction=sr1.dual_residual_correction,
        dual_bound_inconsistent=bool(sr1.dual_bound_inconsistent or sr2.dual_bound_inconsistent),
        pricing_adj_residual_inf=_combine_max_finite(sr1.pricing_adj_residual_inf, sr2.pricing_adj_residual_inf),
        pricing_rc_uncertainty_slope=_combine_max_finite(sr1.pricing_rc_uncertainty_slope, sr2.pricing_rc_uncertainty_slope),
        pricing_max_act_abs_err=_combine_max_finite(sr1.pricing_max_act_abs_err, sr2.pricing_max_act_abs_err),
        pricing_eta_max_raw=_combine_max_finite(sr1.pricing_eta_max_raw, sr2.pricing_eta_max_raw),
        primary_lock_widened=lock_widened,
        primary_stage1_objective_value=val1,
        primary_deterioration=prim_det,
        lexicographic_qualification=lex_qual,
    )
    return merged, ctx2
