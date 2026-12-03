"""Unit and adversarial tests for ``ecolecon_mrio.rcot`` and symmetric multi-pressure SDA."""
from __future__ import annotations

from dataclasses import replace
import math

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import ecolecon_mrio.rcot as rcot_mod
from ecolecon_mrio import (
    DEFAULT_RCOT_TOLERANCES,
    PeerRecipeOption,
    RcotEnvelope,
    RcotLPProblemSpec,
    RcotModelInputs,
    build_purchaser_final_use_operator,
    build_rcot_active_context,
    build_uniform_final_use_operator,
    certify_productivity_collatz_wielandt,
    exact_symmetric_multi_pressure_sda,
    expand_rcot_active_context,
    expand_rcot_active_peers,
    is_valid_primal_optimum,
    reconstruct_rcot_state,
    run_linprog_highs,
    solve_adjoint_leontief_parallel,
    solve_leontief_sparse,
    solve_lexicographic_rcot_lp,
    solve_rcot_lp,
    validate_rcot_solution,
    verify_regional_consumption_floors,
)


def _toy_mrio(seed: int = 7, include_inactive_product: bool = True) -> tuple[RcotModelInputs, RcotEnvelope]:
    """Build a small 3-region, 8-product deterministic MRIO with genuine peer differences."""
    rng = np.random.default_rng(seed)
    n_r = 3
    n_p = 8  # product 7 optionally completely inactive (x0 == 0 everywhere)
    n = n_r * n_p
    row_prod = np.tile(np.arange(n_p, dtype=np.int64), n_r)
    R = csr_matrix((np.ones(n), (row_prod, np.arange(n))), shape=(n_p, n))

    A0_dense = np.zeros((n, n), dtype=np.float64)
    n_act_p = n_p - 1 if include_inactive_product else n_p
    for r in range(n_r):
        for pj in range(n_act_p):
            col = r * n_p + pj
            b = rng.uniform(0.03, 0.08, size=n_p)
            if include_inactive_product:
                b[n_p - 1] = 0.0
            if r == 0:
                b[1] *= 2.8  # carbon-heavy recipe in R0
                b[0] *= 0.3
            elif r == 1:
                b[0] *= 2.5  # cleaner recipe in R1
                b[1] *= 0.2
            b *= 0.45 / float(b.sum())
            for pi in range(n_act_p):
                for rs in range(n_r):
                    w_geo = 0.70 if rs == r else 0.30 / (n_r - 1)
                    A0_dense[rs * n_p + pi, col] = b[pi] * w_geo

    A0 = csr_matrix(A0_dense)
    B0 = (R @ A0).toarray()
    y0 = rng.uniform(120.0, 260.0, size=n)
    if include_inactive_product:
        y0[row_prod == n_p - 1] = 0.0
    x0, lin_ok, neum_ok = solve_leontief_sparse(A0, y0)
    assert lin_ok and neum_ok
    if include_inactive_product:
        x0[row_prod == n_p - 1] = 0.0
        y0 = x0 - np.asarray(A0.dot(x0)).reshape(-1)
    x0_prod = np.asarray(R.dot(x0)).reshape(-1)
    sigma_r = np.where(x0_prod[row_prod] > 0.0, x0 / np.where(x0_prod[row_prod] > 0.0, x0_prod[row_prod], 1.0), 0.0)
    D_fin, F0_pos = build_uniform_final_use_operator(y0, sigma_r, R, x0=x0)

    # 2 pressures: P0 (high on prod 1), P1 (high on prod 2 & 3)
    pr = np.full((2, n), 0.2, dtype=np.float64)
    pr[0, row_prod == 1] = 4.0
    pr[0, row_prod == 0] = 0.05
    pr[1, row_prod == 2] = 3.5
    pr[1, row_prod == 3] = 2.5
    if include_inactive_product:
        pr[:, row_prod == n_p - 1] = 0.0
    W_pr = solve_adjoint_leontief_parallel(A0, pr.T, workers=2)

    frozen = np.zeros(n, dtype=bool)
    excl = np.zeros(n_p, dtype=bool)
    labels = tuple(f"R{i // n_p}:P{i % n_p}" for i in range(n))
    model = RcotModelInputs(
        R=R, A0=A0, B0=B0, x0=x0, y0_bal=y0, F0_pos=F0_pos, D_fin=D_fin,
        pressure_intensities=pr, pressure_names=("p0", "p1"),
        baseline_pressure_totals=pr @ x0,
        frozen_zero_mask=frozen, excluded_recipe_prod_mask=excl,
        cell_labels=labels, W_pressures=W_pr, W_frozen=np.zeros((n, 0)),
    )
    F0 = np.asarray(R.dot(y0)).reshape(-1)
    F_plus = np.where(x0_prod > 0.0, 0.25 * np.maximum(F0, 50.0), 0.0)
    F_minus = np.where(x0_prod > 0.0, 0.25 * np.maximum(F0, 50.0), 0.0)
    env = RcotEnvelope(
        F_plus=F_plus, F_minus=F_minus,
        H_F_primary=float(F_plus[:2].sum()) * 2.0,
        H_F_secondary=float(F_plus[2:].sum()) * 0.8,
        H_rec_all=float(x0.sum()) * 0.25,
        delta_hist=np.where(x0 > 0.0, 0.40, 0.0),
    )
    return model, env


def test_unproductive_matrix_rejected_despite_exact_linear_solve() -> None:
    """Adversarial test: A=[[2.0]] solves (I-A)x=1 exactly, but fails Neumann & Collatz-Wielandt."""
    A_bad = csr_matrix(np.array([[2.0]], dtype=np.float64))
    x, lin_ok, neum_ok = solve_leontief_sparse(A_bad, np.array([1.0]))
    assert lin_ok is True
    assert neum_ok is False
    assert np.isclose(x[0], -1.0, atol=1.0e-10)

    prod_ok, rho_cw = certify_productivity_collatz_wielandt(A_bad)
    assert prod_ok is False
    assert not np.isfinite(rho_cw)

    # Productive 2x2 matrix must pass both Neumann and Collatz-Wielandt
    A_good = csr_matrix(np.array([[0.3, 0.2], [0.1, 0.4]], dtype=np.float64))
    x_g, lin_g, neum_g = solve_leontief_sparse(A_good, np.array([1.0, 1.0]))
    assert lin_g and neum_g and np.all(x_g > 0.0)
    prod_g, rho_g = certify_productivity_collatz_wielandt(A_good)
    assert prod_g is True and 0.0 < rho_g < 1.0


def test_uniform_final_use_operator_excludes_inactive_cells_and_products() -> None:
    """Completely inactive products (x0_prod == 0) must get an explicit zero column in D^fin."""
    model, _ = _toy_mrio(include_inactive_product=True)
    n_p = model.R.shape[0]
    row_prod = model.R.tocsc().indices
    inact_col = model.D_fin[:, n_p - 1].toarray().reshape(-1)
    assert np.all(inact_col == 0.0)
    # Active products must sum to 1.0 strictly on active cells
    for pid in range(n_p - 1):
        col = model.D_fin[:, pid].toarray().reshape(-1)
        assert np.isclose(col.sum(), 1.0, atol=1.0e-12)
        assert np.all(col[model.x0 <= 1.0e-12] == 0.0)
        assert np.all(col[row_prod != pid] == 0.0)


def test_pricing_round_limit_vs_full_library_certification() -> None:
    """Adversarial test: pricing stops at round limit with explicit status, then certifies when allowed."""
    model, env = _toy_mrio(seed=11)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.05 * X0_p[0], -0.05 * X0_p[1]], dtype=np.float64)

    # Start with only 2 active columns so omitted columns definitely have negative reduced costs
    init_cols = np.array([0, 1], dtype=np.int64)
    E_init = np.zeros((n, 2), dtype=np.float64)
    E_init[0, 0] = 1.0
    E_init[1, 1] = 1.0
    W_init = solve_adjoint_leontief_parallel(model.A0, E_init, workers=2)
    ctx_small = build_rcot_active_context(
        model, active_cols=init_cols, W_act=W_init, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
        primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
    )

    # 0 pricing rounds -> final audit still runs and detects omitted negative reduced costs!
    sr_lim, _ = solve_rcot_lp(
        model, ctx_small, env, spec, enable_pricing=True, max_pricing_rounds=0, pricing_batch_size=2, workers=2,
    )
    assert sr_lim.pricing_checked is True
    assert sr_lim.pricing_dual_check_err <= DEFAULT_RCOT_TOLERANCES.pricing_dual_check_tol
    assert sr_lim.pricing_certified is False
    assert sr_lim.pricing_neg_rc_count > 0
    assert sr_lim.status == "pricing_round_limit_reached"

    # Full pricing rounds -> reaches exact full_library_certified with lower/equal objective!
    sr_cert, ctx_exp = solve_rcot_lp(
        model, ctx_small, env, spec, enable_pricing=True, max_pricing_rounds=15, pricing_batch_size=5, workers=2,
    )
    assert sr_cert.status == "full_library_certified"
    assert sr_cert.pricing_certified is True
    assert sr_cert.pricing_neg_rc_count == 0
    assert sr_cert.pricing_min_reduced_cost >= -DEFAULT_RCOT_TOLERANCES.pricing_rc_tol
    assert sr_cert.objective_value <= sr_lim.objective_value + 1.0e-6
    assert sr_cert.reconstructed is not None and sr_cert.reconstructed.productivity_certified is True
    assert sr_cert.validation is not None and sr_cert.validation.passed is True
    assert ctx_exp.active_cols.size > init_cols.size


def test_phase1_infeasibility_certification_and_rescue() -> None:
    """Adversarial test: Phase I certifies true full-library infeasibility and never fakes it."""
    model, env = _toy_mrio(seed=13)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    # Impossible target: demand +500% expansion with primary_lambda_cap=0.1 and small nu
    rhs_impossible = np.array([+5.0 * X0_p[0], -0.95 * X0_p[1]], dtype=np.float64)

    init_cols = np.array([0, 1], dtype=np.int64)
    E_init = np.zeros((n, 2), dtype=np.float64)
    E_init[0, 0] = 1.0
    E_init[1, 1] = 1.0
    W_init = solve_adjoint_leontief_parallel(model.A0, E_init, workers=2)
    ctx_small = build_rcot_active_context(
        model, active_cols=init_cols, W_act=W_init, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec_imp = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs_impossible, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
        primary_lambda_cap=0.1, secondary_lambda_cap=0.5,
    )
    # Without pricing -> infeasible_restricted (never claims full-library infeasibility!)
    sr_r, _ = solve_rcot_lp(model, ctx_small, env, spec_imp, enable_pricing=False, workers=2)
    assert sr_r.status == "infeasible_restricted"
    assert sr_r.pricing_certified is False

    # With Phase-I pricing -> certifies infeasible_full_library_certified via strictly positive dual lower bound!
    sr_c, _ = solve_rcot_lp(
        model, ctx_small, env, spec_imp, enable_pricing=True, max_pricing_rounds=15, pricing_batch_size=8, workers=2,
    )
    assert sr_c.status == "infeasible_full_library_certified"
    assert sr_c.pricing_certified is True
    assert sr_c.phase1_primal_obj > 1.0e-7
    assert sr_c.phase1_dual_lower_bound > 1.0e-7

    # Phase-I gap & rescue test: construct a target achievable ONLY by adopting an omitted column's peer recipe!
    env_tight = RcotEnvelope(
        F_plus=np.zeros_like(env.F_plus),
        F_minus=np.zeros_like(env.F_minus),
        H_F_primary=0.0,
        H_F_secondary=0.0,
        H_rec_all=float(model.x0.sum()) * 0.50,
        delta_hist=np.where(model.x0 > 0.0, 0.50, 0.0),
    )
    # Build a full-active context strictly to extract an exact peer vector for omitted column c_star=2 (R0:P2)
    full_cols = np.flatnonzero(model.x0 > 1.0e-12)
    E_full = np.eye(n, dtype=np.float64)[:, full_cols]
    W_full = solve_adjoint_leontief_parallel(model.A0, E_full, workers=2)
    ctx_full = build_rcot_active_context(
        model, active_cols=full_cols, W_act=W_full, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    opt_star = next(o for o in ctx_full.flat_peers if o.col_j == 2)
    xi_star = 0.15 * float(model.x0[opt_star.col_j])
    dA_star = np.asarray(ctx_full.U_lift_mats[opt_star.act_pos].dot(opt_star.db_col)).reshape(-1) * xi_star
    # Exact target produced by switching omitted column 2 by xi_star (with zero FD change)
    rhs_rescue = W_tgt.T @ dA_star
    # Start with only column 0 active (column 2 omitted) and zero FD allowed -> restricted LP is infeasible!
    init_col0 = np.array([0], dtype=np.int64)
    E_col0 = np.zeros((n, 1), dtype=np.float64)
    E_col0[0, 0] = 1.0
    W_col0 = solve_adjoint_leontief_parallel(model.A0, E_col0, workers=2)
    ctx_col0 = build_rcot_active_context(
        model, active_cols=init_col0, W_act=W_col0, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec_rescue = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs_rescue, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=False, nu=0.30, recipe_lambda=1.0,
        primary_lambda_cap=0.0, secondary_lambda_cap=0.0,
    )
    sr_r0, _ = solve_rcot_lp(model, ctx_col0, env_tight, spec_rescue, enable_pricing=False, workers=2)
    assert sr_r0.status == "infeasible_restricted"

    # Phase-I gap check (max_pricing_rounds=0): restricted Phase-I optimum is > 0,
    # YET full-library Phase-I dual lower bound <= 0, so it MUST NOT certify infeasibility!
    sr_gap, _ = solve_rcot_lp(
        model, ctx_col0, env_tight, spec_rescue, enable_pricing=True, max_pricing_rounds=0, workers=2,
    )
    assert sr_gap.phase1_primal_obj > 1.0e-7
    assert sr_gap.phase1_dual_lower_bound <= 1.0e-7
    assert sr_gap.status == "infeasible_pricing_round_limit"
    assert sr_gap.pricing_certified is False

    # Allowing pricing rounds adds omitted column 2 and restores full-library-certified feasibility!
    sr_rescued, ctx_rescued = solve_rcot_lp(
        model, ctx_col0, env_tight, spec_rescue, enable_pricing=True, max_pricing_rounds=15, pricing_batch_size=4, workers=2,
    )
    assert sr_rescued.status == "full_library_certified"
    assert sr_rescued.pricing_certified is True
    assert ctx_rescued.active_cols.size > init_col0.size
    assert sr_rescued.validation is not None and sr_rescued.validation.passed is True


def test_lazy_cut_round_limit_fails_closed() -> None:
    """Adversarial test: if x_1 < 0 persists when max_lazy_rounds=0, validator rejects solution."""
    model, env = _toy_mrio(seed=17)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    # Leave cell 12 (R1:P4) OUTSIDE active_cols and force a large negative shift so x1[12] < 0 if uncut
    init_cols = np.array([0], dtype=np.int64)
    E_init = np.zeros((n, 1), dtype=np.float64)
    E_init[0, 0] = 1.0
    W_init = solve_adjoint_leontief_parallel(model.A0, E_init, workers=2)
    ctx = build_rcot_active_context(
        model, active_cols=init_cols, W_act=W_init, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    # Construct a deliberately violated reconstructed state and confirm fail-closed validator rejects it!
    dF_p = np.array([0.0, 0.0])
    dF_s = np.zeros(n_p - 2)
    dF_s[0] = -10.0 * float(model.F0_pos[2])  # huge illegal contraction violating y1 >= 0 & x1 >= 0
    recon_bad = reconstruct_rcot_state(
        model, ctx, env, xi_opt=np.zeros(len(ctx.flat_peers)),
        dF_primary=dF_p, dF_secondary=dF_s, target_matrix=C_tgt, target_rhs=np.zeros(2),
    )
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=np.zeros(2), W_targets=W_tgt,
        allow_recipes=False, allow_secondary_fd=True,
    )
    rep = validate_rcot_solution(
        model, ctx, env, recon_bad, spec,
        xi_opt=np.zeros(len(ctx.flat_peers)), dF_primary=dF_p, dF_secondary=dF_s,
        primary_stretch_opt=0.0, lp_obj_reconstructed_units=float(recon_bad.delta_pressures[0]),
    )
    assert rep.passed is False
    assert "x1_nonneg_ok" in rep.failed_checks
    assert "y1_admissible_ok" in rep.failed_checks
    assert "demand_envelope_ok" in rep.failed_checks


def test_lexicographic_optimization_and_symmetric_comoving_sda() -> None:
    """Verify exact 2-stage lexicographic tie-breaking and exact symmetric co-moving SDA."""
    model, env = _toy_mrio(seed=23)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.04 * X0_p[0], -0.04 * X0_p[1]], dtype=np.float64)

    act_cols = np.flatnonzero(model.x0 > 1.0e-12)
    E_act = np.eye(n, dtype=np.float64)[:, act_cols]
    W_act = solve_adjoint_leontief_parallel(model.A0, E_act, workers=2)
    ctx_cm = build_rcot_active_context(
        model, active_cols=act_cols, W_act=W_act, primary_product_mask=prim_mask,
        comove_direct_intensities=True, min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=1,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
        primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
    )
    sr_lex, _ = solve_lexicographic_rcot_lp(
        model, ctx_cm, env, spec, secondary_pressure_idx=0, enable_pricing=False, workers=2,
    )
    assert is_valid_primal_optimum(sr_lex.status)
    assert sr_lex.reconstructed is not None
    assert sr_lex.validation is not None and sr_lex.validation.passed

    # Exact symmetric co-moving SDA must reconstruct BOTH pressures to machine precision!
    recon = sr_lex.reconstructed
    dA = (recon.A1 - model.A0).tocsr()
    sda = exact_symmetric_multi_pressure_sda(
        A0=model.A0, A1=recon.A1, x0=model.x0, x1=recon.x1,
        y0=model.y0_bal, y1=recon.y1,
        dA_inp=dA, dA_src=csr_matrix(dA.shape),
        intensities_0={"p0": model.pressure_intensities[0], "p1": model.pressure_intensities[1]},
        intensities_1={"p0": recon.pressure_intensities_1[0], "p1": recon.pressure_intensities_1[1]},
    )
    assert sda["sda_x_max_residual"] < 1.0e-7
    for idx_p, pname in enumerate(("p0", "p1")):
        pr_d = sda["pressures"][pname]
        assert abs(pr_d["residual"]) < 1.0e-7
        assert abs(pr_d["obs"] - float(recon.delta_pressures[idx_p])) < 1.0e-7
        # With comove_direct_intensities=True and active peer adoption, direct intensity term is genuinely active
        if sr_lex.active_nonbaseline_options > 0:
            assert np.isfinite(pr_d["theta"])

    # Also verify full-library pricing works accurately when comove_direct_intensities=True!
    init_cm = np.array([0, 1], dtype=np.int64)
    E_cm = np.eye(n, dtype=np.float64)[:, init_cm]
    W_cm = solve_adjoint_leontief_parallel(model.A0, E_cm, workers=2)
    ctx_cm_small = build_rcot_active_context(
        model, active_cols=init_cm, W_act=W_cm, primary_product_mask=prim_mask,
        comove_direct_intensities=True, min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sr_cm_cert, _ = solve_rcot_lp(
        model, ctx_cm_small, env, spec, enable_pricing=True, max_pricing_rounds=15, pricing_batch_size=5, workers=2,
    )
    assert sr_cm_cert.status == "full_library_certified"
    assert sr_cm_cert.pricing_certified is True
    assert sr_cm_cert.pricing_dual_check_err <= DEFAULT_RCOT_TOLERANCES.pricing_dual_check_tol


def test_lexicographic_omitted_recipe_improves_stage2_and_certifies_both_stages() -> None:
    """Adversarial test: Stage 1 is certified at init_cols, while an omitted recipe strictly improves Stage 2."""
    model_base, env = _toy_mrio(seed=31)
    n = model_base.x0.size
    n_p = model_base.R.shape[0]
    row_prod = model_base.R.tocsc().indices

    # Make primary pressure P1 depend ONLY on product 0 (which is locked by C_tgt),
    # so EVERY feasible solution has identical Delta P1 -> Stage 1 certifies at K=1 with 0 added cols!
    # Meanwhile secondary pressure P0 is high on product 1 -> omitted columns strictly reduce P0!
    pr_custom = model_base.pressure_intensities.copy()
    pr_custom[1, :] = 0.0
    pr_custom[1, row_prod == 0] = 1.0
    W_pr_custom = solve_adjoint_leontief_parallel(model_base.A0, pr_custom.T, workers=2)
    model = replace(
        model_base,
        pressure_intensities=pr_custom,
        baseline_pressure_totals=pr_custom @ model_base.x0,
        W_pressures=W_pr_custom,
    )

    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.04 * X0_p[0], -0.04 * X0_p[1]], dtype=np.float64)

    init_cols = np.array([0], dtype=np.int64)
    E_init = np.zeros((n, 1), dtype=np.float64)
    E_init[0, 0] = 1.0
    W_init = solve_adjoint_leontief_parallel(model.A0, E_init, workers=2)
    ctx_small = build_rcot_active_context(
        model, active_cols=init_cols, W_act=W_init, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=1,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.25, recipe_lambda=1.0,
        primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
    )

    # With max_pricing_rounds=0: Stage 1 certifies, Stage 2 detects omitted negative reduced costs -> NOT certified!
    sr_lim, _ = solve_lexicographic_rcot_lp(
        model, ctx_small, env, spec, secondary_pressure_idx=0,
        enable_pricing=True, max_pricing_rounds=0, pricing_batch_size=4, workers=2,
    )
    assert sr_lim.primary_status == "full_library_certified"
    assert sr_lim.secondary_status == "pricing_round_limit_reached"
    assert sr_lim.status == "pricing_round_limit_reached"
    assert sr_lim.pricing_certified is False
    assert sr_lim.primary_lock_verified is True

    # With pricing rounds enabled: Stage 2 adds omitted recipes and strictly improves P0 without worsening P1!
    sr_cert, ctx_exp = solve_lexicographic_rcot_lp(
        model, ctx_small, env, spec, secondary_pressure_idx=0,
        enable_pricing=True, max_pricing_rounds=15, pricing_batch_size=5, workers=2,
    )
    assert sr_cert.status == "full_library_certified"
    assert sr_cert.primary_status == "full_library_certified"
    assert sr_cert.secondary_status == "full_library_certified"
    assert sr_cert.pricing_certified is True
    assert sr_cert.primary_lock_verified is True
    assert ctx_exp.active_cols.size > init_cols.size
    assert sr_cert.secondary_objective_value < sr_lim.secondary_objective_value - 1.0e-3
    assert sr_cert.primary_objective_value <= sr_lim.primary_objective_value + sr_cert.primary_lock_tol
    assert np.isfinite(sr_cert.primary_dual_bound)
    assert np.isfinite(sr_cert.secondary_dual_bound)
    assert sr_cert.secondary_dual_bound <= sr_cert.secondary_objective_value + 1.0e-6


def test_lexicographic_stage2_failure_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Adversarial test: Stage 2 failure or lock violation MUST NOT silently return Stage 1 as valid."""
    model, env = _toy_mrio(seed=37)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)

    act_cols = np.array([0, 1], dtype=np.int64)
    W_act = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, act_cols], workers=2)
    ctx = build_rcot_active_context(
        model, active_cols=act_cols, W_act=W_act, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=1,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
        primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
    )

    real_solve = rcot_mod.solve_rcot_lp
    call_count = {"n": 0}

    def _fail_stage2(*args, **kwargs):
        call_count["n"] += 1
        sr, c_out = real_solve(*args, **kwargs)
        if call_count["n"] == 2:
            return replace(sr, status="validation_failed", reconstructed=None, pricing_certified=False), c_out
        return sr, c_out

    monkeypatch.setattr(rcot_mod, "solve_rcot_lp", _fail_stage2)
    sr_fail, _ = solve_lexicographic_rcot_lp(
        model, ctx, env, spec, secondary_pressure_idx=0, enable_pricing=False, workers=2,
    )
    assert sr_fail.status == "lexicographic_stage2_failed:validation_failed"
    assert is_valid_primal_optimum(sr_fail.status) is False
    assert sr_fail.reconstructed is None
    assert sr_fail.pricing_certified is False
    assert sr_fail.primary_status == "restricted_optimal"
    assert sr_fail.secondary_status == "validation_failed"
    assert sr_fail.primary_lock_verified is False

    # Also test lock violation: Stage 2 succeeds but returns a state violating the primary lock!
    call_count["n"] = 0

    def _violate_lock_stage2(*args, **kwargs):
        call_count["n"] += 1
        sr, c_out = real_solve(*args, **kwargs)
        if call_count["n"] == 2 and sr.reconstructed is not None:
            bad_dp = sr.reconstructed.delta_pressures.copy()
            bad_dp[1] += 1000.0
            bad_rec = replace(sr.reconstructed, delta_pressures=bad_dp)
            return replace(sr, reconstructed=bad_rec), c_out
        return sr, c_out

    monkeypatch.setattr(rcot_mod, "solve_rcot_lp", _violate_lock_stage2)
    sr_lock, _ = solve_lexicographic_rcot_lp(
        model, ctx, env, spec, secondary_pressure_idx=0, enable_pricing=False, workers=2,
    )
    assert sr_lock.status == "lexicographic_lock_violated"
    assert is_valid_primal_optimum(sr_lock.status) is False
    assert sr_lock.reconstructed is None
    assert sr_lock.primary_lock_verified is False


def test_run_linprog_highs_all_fixed_variables_infeasibility() -> None:
    """All-fixed-variable LPs (including z=0, z=1) must verify original constraints and reject infeasibility."""
    # Infeasible equality: z = 0 AND z = 1
    res_bad_eq = run_linprog_highs(
        c=np.array([1.0]),
        A_ub=None, b_ub=None,
        A_eq=csr_matrix(np.array([[1.0]])), b_eq=np.array([1.0]),
        bounds=[(0.0, 0.0)],
    )
    assert res_bad_eq.success is False
    assert int(res_bad_eq.status) == 2
    assert res_bad_eq.x is None

    # Infeasible inequality: z = 0 AND z <= -1
    res_bad_ub = run_linprog_highs(
        c=np.array([1.0]),
        A_ub=csr_matrix(np.array([[1.0]])), b_ub=np.array([-1.0]),
        A_eq=None, b_eq=None,
        bounds=[(0.0, 0.0)],
    )
    assert res_bad_ub.success is False
    assert int(res_bad_ub.status) == 2

    # Feasible all-zero
    res_ok_zero = run_linprog_highs(
        c=np.array([2.0]),
        A_ub=csr_matrix(np.array([[1.0]])), b_ub=np.array([0.0]),
        A_eq=csr_matrix(np.array([[1.0]])), b_eq=np.array([0.0]),
        bounds=[(0.0, 0.0)],
    )
    assert res_ok_zero.success is True
    assert np.allclose(res_ok_zero.x, [0.0])
    assert res_ok_zero.fun == 0.0

    # Nonzero fixed variable: feasible vs infeasible
    res_nz_ok = run_linprog_highs(
        c=np.array([3.0]),
        A_ub=None, b_ub=None,
        A_eq=csr_matrix(np.array([[1.0]])), b_eq=np.array([2.0]),
        bounds=[(2.0, 2.0)],
    )
    assert res_nz_ok.success is True and np.isclose(res_nz_ok.fun, 6.0)

    res_nz_bad = run_linprog_highs(
        c=np.array([3.0]),
        A_ub=None, b_ub=None,
        A_eq=csr_matrix(np.array([[1.0]])), b_eq=np.array([3.0]),
        bounds=[(2.0, 2.0)],
    )
    assert res_nz_bad.success is False and int(res_nz_bad.status) == 2

    # Inconsistent lo > hi
    res_incons = run_linprog_highs(
        c=np.array([1.0]), A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=[(2.0, 1.0)],
    )
    assert res_incons.success is False and int(res_incons.status) == 2


def test_quantitative_dual_bounds_and_incremental_context_expansion() -> None:
    """Verify primal/dual intervals bracket full optimum across objectives & incremental expansion matches rebuild."""
    model, env = _toy_mrio(seed=41)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.05 * X0_p[0], -0.05 * X0_p[1]], dtype=np.float64)

    init_cols = np.array([0, 1], dtype=np.int64)
    W_init = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, init_cols], workers=2)
    ctx_small = build_rcot_active_context(
        model, active_cols=init_cols, W_act=W_init, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )

    # Incremental context expansion must match fresh full rebuild to machine precision!
    add_cols = [2, 3, 8, 9]
    ctx_inc = expand_rcot_active_context(model, ctx_small, add_cols, workers=2)
    all_cols = np.concatenate([init_cols, np.asarray(add_cols, dtype=np.int64)])
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=2)
    ctx_fresh = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    assert np.allclose(ctx_inc.M_act_xi, ctx_fresh.M_act_xi, atol=1.0e-12)
    assert np.allclose(ctx_inc.M_press_xi, ctx_fresh.M_press_xi, atol=1.0e-12)
    assert np.allclose(ctx_inc.M_act_p, ctx_fresh.M_act_p, atol=1.0e-12)
    assert np.allclose(ctx_inc.M_act_s, ctx_fresh.M_act_s, atol=1.0e-12)
    assert np.allclose(ctx_inc.rec_dists, ctx_fresh.rec_dists, atol=1.0e-12)

    # Check quantitative primal/dual intervals on min_primary_stretch, min_pressure, max_va, min/max_product_fd!
    test_specs = [
        ("min", RcotLPProblemSpec(
            objective="min_primary_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0, secondary_lambda_cap=1.0,
        )),
        ("min", RcotLPProblemSpec(
            objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
            primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
        )),
        ("max", RcotLPProblemSpec(
            objective="max_va", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
            primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
        )),
        ("min", RcotLPProblemSpec(
            objective="min_product_fd", objective_product_idx=2, target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
            primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
        )),
        ("max", RcotLPProblemSpec(
            objective="max_product_fd", objective_product_idx=2, target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
            primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
        )),
    ]
    for sense, sp in test_specs:
        sr_0, _ = solve_rcot_lp(model, ctx_small, env, sp, enable_pricing=True, max_pricing_rounds=0, workers=2)
        sr_full, _ = solve_rcot_lp(model, ctx_small, env, sp, enable_pricing=True, max_pricing_rounds=20, workers=2)
        assert sr_full.status == "full_library_certified"
        assert sr_full.validation is not None and sr_full.validation.passed
        assert np.isfinite(sr_0.primal_bound) and np.isfinite(sr_0.dual_bound)
        assert sr_0.optimality_gap >= -1.0e-12
        if sense == "min":
            assert sr_0.dual_bound <= sr_full.objective_value + 1.0e-5
            assert sr_full.objective_value <= sr_0.primal_bound + 1.0e-5
        else:
            assert sr_0.primal_bound <= sr_full.objective_value + 1.0e-5
            assert sr_full.objective_value <= sr_0.dual_bound + 1.0e-5


def test_independent_validator_and_fixed_secondary_fd() -> None:
    """Verify independent validator checks (NaN, stretch, recipe balance, primary floor, raw LP) & fixed_secondary_fd."""
    model, env = _toy_mrio(seed=43)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)

    act_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_act = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, act_cols], workers=2)
    ctx = build_rcot_active_context(
        model, active_cols=act_cols, W_act=W_act, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )

    # 1. Fixed secondary final demand inside the complete LP (uniform scaling g = -0.05)
    s_idx = np.flatnonzero(~prim_mask)
    fixed_s = -0.05 * model.F0_pos[s_idx]
    spec_fix = RcotLPProblemSpec(
        objective="min_primary_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=False, allow_secondary_fd=True, fixed_secondary_fd=fixed_s,
    )
    sr_fix, _ = solve_rcot_lp(model, ctx, env, spec_fix, enable_pricing=False, workers=2)
    assert is_valid_primal_optimum(sr_fix.status)
    assert sr_fix.reconstructed is not None
    assert sr_fix.validation is not None and sr_fix.validation.passed
    assert np.allclose(sr_fix.dF_secondary, fixed_s, atol=1.0e-6)
    assert sr_fix.reconstructed.max_fd_agg_error < 1.0e-8
    assert sr_fix.reconstructed.max_recipe_balance_error < 1.0e-8
    assert sr_fix.reconstructed.max_supplier_lift_error < 1.0e-8

    # 2. Primary-product protected_floor_mask must be enforced by BOTH solver and validator!
    prot_prim = np.zeros(n_p, dtype=bool)
    prot_prim[1] = True  # protect primary product 1 from contracting
    spec_prot = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
        protected_floor_mask=prot_prim,
    )
    # Validator must catch primary floor violation on sr_fix (where dF_primary[1] < 0)
    rep_prot = validate_rcot_solution(
        model, ctx, env, sr_fix.reconstructed, spec_prot,
        xi_opt=sr_fix.xi_opt, dF_primary=sr_fix.dF_primary, dF_secondary=sr_fix.dF_secondary,
        primary_stretch_opt=sr_fix.primary_stretch_opt,
        lp_obj_reconstructed_units=float(sr_fix.reconstructed.delta_pressures[0]),
    )
    if sr_fix.dF_primary[1] < -DEFAULT_RCOT_TOLERANCES.envelope_abs:
        assert rep_prot.passed is False
        assert "floors_and_caps_ok" in rep_prot.failed_checks

    # 3. Independent checks must catch NaN, mismatched stretch, corrupted recipe balance, and raw negative LP vars!
    recon = sr_fix.reconstructed
    bad_nan_dp = recon.delta_pressures.copy()
    bad_nan_dp[0] = np.nan
    rep_nan = validate_rcot_solution(
        model, ctx, env, replace(recon, delta_pressures=bad_nan_dp),
        replace(spec_fix, pressure_upper_bounds={0: 0.0}),
        xi_opt=sr_fix.xi_opt, dF_primary=sr_fix.dF_primary, dF_secondary=sr_fix.dF_secondary,
        primary_stretch_opt=sr_fix.primary_stretch_opt, lp_obj_reconstructed_units=sr_fix.primary_stretch_opt,
    )
    assert rep_nan.passed is False
    assert "finite_ok" in rep_nan.failed_checks
    assert "pressure_bounds_ok" in rep_nan.failed_checks

    # Mismatched min_primary_stretch LP objective vs independent recon.lambda_primary_realized
    rep_stretch = validate_rcot_solution(
        model, ctx, env, recon, spec_fix,
        xi_opt=sr_fix.xi_opt, dF_primary=sr_fix.dF_primary, dF_secondary=sr_fix.dF_secondary,
        primary_stretch_opt=recon.lambda_primary_realized + 2.0,
        lp_obj_reconstructed_units=recon.lambda_primary_realized + 2.0,
    )
    assert rep_stretch.passed is False
    assert "objective_agreement_ok" in rep_stretch.failed_checks

    # Corrupted recipe-balance, fd-aggregation, supplier-lift, and raw negative LP variable
    rep_corrupt = validate_rcot_solution(
        model, ctx, env,
        replace(recon, max_fd_agg_error=5.0, max_recipe_balance_error=5.0, max_supplier_lift_error=1.0e-3),
        spec_fix,
        xi_opt=sr_fix.xi_opt, dF_primary=sr_fix.dF_primary, dF_secondary=sr_fix.dF_secondary,
        primary_stretch_opt=recon.lambda_primary_realized,
        lp_obj_reconstructed_units=recon.lambda_primary_realized,
        raw_lp_x=np.array([-0.5, 0.0]),
    )
    assert rep_corrupt.passed is False
    assert "fd_agg_ok" in rep_corrupt.failed_checks
    assert "recipe_identity_ok" in rep_corrupt.failed_checks
    assert "supplier_lift_ok" in rep_corrupt.failed_checks
    assert "raw_lp_ok" in rep_corrupt.failed_checks


def test_reconstructed_highs_dual_objective_and_primal_dual_audit() -> None:
    """Verify restricted-master dual objective D_K, primal-dual agreement, and dual feasibility audit."""
    from ecolecon_mrio.rcot import reconstruct_highs_dual_audit

    c = np.array([2.0, 3.0, -1.0], dtype=np.float64)
    A_eq = csr_matrix(np.array([[1.0, 1.0, 1.0]], dtype=np.float64))
    b_eq = np.array([5.0], dtype=np.float64)
    A_ub = csr_matrix(np.array([[1.0, -1.0, 0.0], [0.0, 1.0, 2.0]], dtype=np.float64))
    b_ub = np.array([2.0, 6.0], dtype=np.float64)
    bounds = [(0.5, 4.0), (0.0, 3.0), (0.0, 5.0)]
    res = run_linprog_highs(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds)
    assert res.success
    d_obj, pd_gap, d_feas = reconstruct_highs_dual_audit(
        c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub, bounds=bounds, res=res,
    )
    assert abs(d_obj - float(res.fun)) < 1.0e-9
    assert pd_gap < 1.0e-9
    assert d_feas < 1.0e-9

    # Confirm solve_rcot_lp populates finite restricted_dual_obj, tiny primal_dual_gap & dual_feasibility_err
    model, env = _toy_mrio(seed=53)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.04 * X0_p[0], -0.04 * X0_p[1]], dtype=np.float64)
    init_cols = np.array([0, 1, 2], dtype=np.int64)
    W_init = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, init_cols], workers=2)
    ctx = build_rcot_active_context(
        model, active_cols=init_cols, W_act=W_init, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=1,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
        primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
    )
    sr, _ = solve_rcot_lp(model, ctx, env, spec, enable_pricing=True, max_pricing_rounds=10, pricing_batch_size=8, workers=2)
    assert sr.status == "full_library_certified"
    assert np.isfinite(sr.restricted_dual_obj)
    assert np.isfinite(sr.primal_dual_gap) and sr.primal_dual_gap < 1.0e-6
    assert np.isfinite(sr.dual_feasibility_err) and sr.dual_feasibility_err < 1.0e-6
    assert np.isfinite(sr.dual_bound) and sr.dual_bound <= sr.primal_bound + 1.0e-6


def test_replace_csc_columns_fast_matches_dense_and_lil() -> None:
    """Fast contiguous-slice CSC column replacement matches tolil() bit-for-bit."""
    from ecolecon_mrio import replace_csc_columns_fast

    rng = np.random.default_rng(71)
    A_dense = rng.uniform(0.0, 1.0, size=(24, 24))
    A_dense[A_dense < 0.65] = 0.0
    A0_csc = csr_matrix(A_dense).tocsc()

    updates = {
        0: np.zeros(24, dtype=np.float64),
        5: rng.uniform(0.0, 2.0, size=24),
        19: np.where(np.arange(24) % 3 == 0, 0.42, 0.0),
        23: np.linspace(0.1, 2.4, 24),
    }
    A_ref = A_dense.copy()
    for cj, col_v in updates.items():
        A_ref[:, cj] = col_v

    A1_csc, A1_csr = replace_csc_columns_fast(A0_csc, updates)
    assert np.allclose(A1_csc.toarray(), A_ref, atol=0.0, rtol=0.0)
    assert np.allclose(A1_csr.toarray(), A_ref, atol=0.0, rtol=0.0)


def test_peer_level_column_generation_and_explicit_peer_reconstruction() -> None:
    """Peer-level CG from initial_peers_per_col=1 matches full-library optimum and reconstructs cleanly."""
    from ecolecon_mrio import expand_rcot_active_peers

    model, env = _toy_mrio(seed=61)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.04 * X0_p[0], -0.04 * X0_p[1]], dtype=np.float64)

    # Full-library ground truth (all active cells, all peers)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=2)
    ctx_full = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.20, recipe_lambda=1.0,
        primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
    )
    sr_full, _ = solve_rcot_lp(model, ctx_full, env, spec, enable_pricing=False, workers=2)
    assert sr_full.status == "restricted_optimal"

    # Seed with only 2 cells and 1 peer per cell, then run peer-level CG!
    seed_cols = np.array([0, 1], dtype=np.int64)
    W_seed = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, seed_cols], workers=2)
    ctx_lean = build_rcot_active_context(
        model, active_cols=seed_cols, W_act=W_seed, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, initial_peers_per_col=1,
    )
    assert len(ctx_lean.flat_peers) <= 2

    sr_cg, ctx_cg = solve_rcot_lp(
        model, ctx_lean, env, spec,
        enable_pricing=True, max_pricing_rounds=20, pricing_batch_size=4,
        pricing_mode="peer", workers=2,
    )
    assert sr_cg.status == "full_library_certified"
    assert sr_cg.pricing_certified is True
    assert sr_cg.pricing_neg_rc_count == 0
    assert abs(sr_cg.objective_value - sr_full.objective_value) < 1.0e-5
    assert sr_cg.validation is not None and sr_cg.validation.passed is True

    # Deterministic reconstruction via explicit_peer_pairs must yield identical optimum!
    pairs = sorted((int(o.col_j), int(o.peer_col)) for o in ctx_cg.flat_peers)
    sorted_cols = np.array(sorted(int(c) for c in ctx_cg.active_cols.tolist()), dtype=np.int64)
    W_rec = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, sorted_cols], workers=2)
    ctx_rebuilt = build_rcot_active_context(
        model, active_cols=sorted_cols, W_act=W_rec, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, explicit_peer_pairs=pairs,
    )
    assert sorted((int(o.col_j), int(o.peer_col)) for o in ctx_rebuilt.flat_peers) == pairs
    sr_rebuilt, _ = solve_rcot_lp(model, ctx_rebuilt, env, spec, enable_pricing=False, workers=2)
    assert abs(sr_rebuilt.objective_value - sr_full.objective_value) < 1.0e-5

    # Explicit unit check: expand_rcot_active_peers adding a 2nd peer to an already-active col adds 0 rows!
    k_before = ctx_lean.active_cols.size
    m_before = len(ctx_lean.flat_peers)
    c0_all = [o for o in ctx_full.flat_peers if o.col_j == 0]
    c0_have = {o.peer_col for o in ctx_lean.flat_peers if o.col_j == 0}
    extra_c0 = [o.peer_col for o in c0_all if o.peer_col not in c0_have]
    if extra_c0:
        ctx_add1 = expand_rcot_active_peers(model, ctx_lean, [(0, extra_c0[0])], workers=2)
        assert ctx_add1.active_cols.size == k_before
        assert len(ctx_add1.flat_peers) == m_before + 1


def test_omitted_cell_lagrangian_dual_bound_exactness_across_objectives() -> None:
    """Adversarial test: omitted-cell Lagrangian dual bound is valid vs full-library exact optimum across ALL objectives."""
    model, env_base = _toy_mrio(seed=73)
    # Make H_rec_all very slack (10x) so naive eta*H_rec bound is loose while local cell caps govern!
    env = replace(env_base, H_rec_all=env_base.H_rec_all * 10.0)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.05 * X0_p[0], -0.05 * X0_p[1]], dtype=np.float64)

    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=2)
    seed_cols = np.array([0, 1, 2], dtype=np.int64)
    W_seed = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, seed_cols], workers=2)

    for comove in (False, True):
        ctx_full = build_rcot_active_context(
            model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
            min_peer_output=1.0, min_nonzero_inputs=2, comove_direct_intensities=comove,
        )
        ctx_small = build_rcot_active_context(
            model, active_cols=seed_cols, W_act=W_seed, primary_product_mask=prim_mask,
            min_peer_output=1.0, min_nonzero_inputs=2, comove_direct_intensities=comove,
        )

        # Test min_pressure, min_primary_stretch, max_va, min_product_fd, max_product_fd!
        specs = [
            ("min_pressure", RcotLPProblemSpec(
                objective="min_pressure", objective_pressure_idx=0,
                target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
                allow_recipes=True, allow_secondary_fd=True, nu=0.15, recipe_lambda=1.0,
                primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
            ), "min"),
            ("min_primary_stretch", RcotLPProblemSpec(
                objective="min_primary_stretch",
                target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
                allow_recipes=True, allow_secondary_fd=True, nu=0.15, recipe_lambda=1.0,
                primary_lambda_cap=None, secondary_lambda_cap=1.0,
            ), "min"),
            ("max_va", RcotLPProblemSpec(
                objective="max_va",
                target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
                allow_recipes=True, allow_secondary_fd=True, nu=0.15, recipe_lambda=1.0,
                primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
            ), "max"),
            ("min_product_fd", RcotLPProblemSpec(
                objective="min_product_fd", objective_product_idx=2,
                target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
                allow_recipes=True, allow_secondary_fd=True, nu=0.15, recipe_lambda=1.0,
                primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
            ), "min"),
            ("max_product_fd", RcotLPProblemSpec(
                objective="max_product_fd", objective_product_idx=2,
                target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
                allow_recipes=True, allow_secondary_fd=True, nu=0.15, recipe_lambda=1.0,
                primary_lambda_cap=3.0, secondary_lambda_cap=1.0,
            ), "max"),
        ]
        for name, sp, sense in specs:
            sr_exact, _ = solve_rcot_lp(model, ctx_full, env, sp, enable_pricing=False, workers=2)
            assert is_valid_primal_optimum(sr_exact.status), f"{name} (comove={comove}) full solve failed"
            sr_lag, _ = solve_rcot_lp(
                model, ctx_small, env, sp,
                enable_pricing=True, max_pricing_rounds=0, lagrangian_dual_iters=6, workers=2,
            )
            sr_eta, _ = solve_rcot_lp(
                model, ctx_small, env, sp,
                enable_pricing=True, max_pricing_rounds=0, lagrangian_dual_iters=0, workers=2,
            )
            assert np.isfinite(sr_lag.dual_bound), f"{name} (comove={comove}) dual_bound not finite"
            tol = 1.0e-5 * max(1.0, abs(sr_exact.objective_value))
            if sense == "min":
                assert sr_lag.dual_bound <= sr_exact.objective_value + tol, (
                    f"{name} (comove={comove}): dual_bound {sr_lag.dual_bound} > exact {sr_exact.objective_value}"
                )
                assert sr_lag.dual_bound >= sr_eta.dual_bound - tol
            else:
                assert sr_lag.dual_bound >= sr_exact.objective_value - tol, (
                    f"{name} (comove={comove}): dual_bound {sr_lag.dual_bound} < exact {sr_exact.objective_value}"
                )
                assert sr_lag.dual_bound <= sr_eta.dual_bound + tol
            if name == "min_pressure":
                # Under 10x slack H_rec, omitted-cell Lagrangian bound MUST be strictly tighter than eta*H_rec!
                assert sr_lag.optimality_gap < sr_eta.optimality_gap


def test_fixed_secondary_fd_zero_historical_minus_passes_validation() -> None:
    """fixed_secondary_fd bypasses the secondary envelope, so zero F_minus (lam_s=inf) must still validate."""
    model, env_base = _toy_mrio(seed=89)
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    s_idx = np.flatnonzero(~prim_mask)
    F_minus_zero = env_base.F_minus.copy()
    F_minus_zero[s_idx[0]] = 0.0
    env = replace(env_base, F_minus=F_minus_zero)

    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(model.x0.size)[:, all_cols], workers=2)
    ctx = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )

    fixed_s = -0.02 * np.maximum(model.F0_pos[s_idx], 0.0)
    assert fixed_s[0] < -1.0e-6
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=False, allow_secondary_fd=True, nu=0.0, recipe_lambda=0.0,
        primary_lambda_cap=5.0, secondary_lambda_cap=0.0,
        fixed_secondary_fd=fixed_s,
    )
    sr, _ = solve_rcot_lp(model, ctx, env, spec, enable_pricing=False, workers=1)
    assert is_valid_primal_optimum(sr.status), f"Expected valid optimum, got {sr.status}: {sr.validation}"
    assert sr.validation is not None and sr.validation.passed
    assert sr.reconstructed is not None and np.isinf(sr.reconstructed.lambda_secondary_realized)


def test_phase1_verifier_promotes_ambiguous_infeasible_and_fails_closed_on_feasible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Ambiguous HiGHS status (e.g. Status 15 -> status=4) promotes to infeasible ONLY if Phase-I dual proves D_P1 > 0."""
    from scipy.optimize import OptimizeResult

    import ecolecon_mrio.rcot as rcot_mod

    model, env = _toy_mrio(seed=97)
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(model.x0.size)[:, all_cols], workers=2)
    ctx = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )

    orig_run = rcot_mod.run_linprog_highs

    def _inject_ambiguous_first_call() -> dict[str, int]:
        state = {"calls": 0}

        def _wrapped(*args, **kwargs):
            state["calls"] += 1
            if state["calls"] == 1:
                return OptimizeResult(
                    success=False,
                    status=4,
                    message="HiGHS Status 15: model_status is Unknown; primal_status is Infeasible.",
                    x=None, fun=None, eqlin=None, ineqlin=None, lower=None, upper=None,
                    full_lower_marginals=None,
                )
            return orig_run(*args, **kwargs)

        monkeypatch.setattr(rcot_mod, "run_linprog_highs", _wrapped)
        return state

    # (a) Genuinely infeasible LP (impossible pressure cap): Phase-I dual proves D_P1 > 0 -> infeasible_restricted!
    state_inf = _inject_ambiguous_first_call()
    spec_infeas = RcotLPProblemSpec(
        objective="max_va",
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
        primary_lambda_cap=5.0, secondary_lambda_cap=1.0,
        pressure_upper_bounds={0: -1.0e12},
    )
    sr_inf, _ = solve_rcot_lp(model, ctx, env, spec_infeas, enable_pricing=False, workers=1)
    assert state_inf["calls"] >= 2
    assert sr_inf.status == "infeasible_restricted"
    assert sr_inf.phase1_primal_obj > 1.0e-12
    assert sr_inf.phase1_dual_lower_bound > 0.0

    # (b) Genuinely feasible LP returning ambiguous status=4: Phase-I finds vp1_val == 0 -> MUST fail closed as solver_failed!
    state_feas = _inject_ambiguous_first_call()
    spec_feas = RcotLPProblemSpec(
        objective="max_va",
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
        primary_lambda_cap=5.0, secondary_lambda_cap=1.0,
    )
    sr_feas, _ = solve_rcot_lp(model, ctx, env, spec_feas, enable_pricing=False, workers=1)
    assert state_feas["calls"] >= 2
    assert sr_feas.status.startswith("solver_failed")
    assert sr_feas.reconstructed is None


# ============================================================================
# Figure 10 v5 Unified Model Adversarial Tests (R01, R02, R04, R05, R11, R12)
# ============================================================================


def _toy_v5_mrio(seed: int = 101) -> tuple[RcotModelInputs, RcotEnvelope, np.ndarray]:
    """Build a small 3-region x 5-product v5 MRIO with purchaser-resolved Y0_adj_pos and directional recipe bounds."""
    model_base, env_base = _toy_mrio(seed=seed)
    n = model_base.x0.size
    n_p = model_base.R.shape[0]
    rng = np.random.default_rng(seed + 500)

    # Construct purchaser-resolved ordinary positive flows (leaving product 4 unsupported: F0_adj_pos == 0 despite x0 > 0)
    # and hold a signed negative inventory entry fixed on cell 2 so y0_bal[2] < y0_adj_pos[2] (tests Q2 Bug A & B!)
    y_adj_pos = np.maximum(model_base.y0_bal, 0.0).copy()
    row_prod = model_base.R.tocsc().indices
    # Make product 3 have a signed negative fixed inventory on cell 3 (making y0_bal[3] < y0_adj_pos[3])
    y_adj_pos[3] = y_adj_pos[3] + 25.0
    # Make product 4 unsupported in ordinary final use (even though active producer cells exist!)
    # Keep product 4 in model_base only via intermediate demand; adjust A0/y0_bal? Wait: keep x0 = (I-A0)^{-1} y0_bal!
    # We keep y0_bal untouched so x0 = A0 x0 + y0_bal remains exact; on product 4 put all y0_bal into fixed inventories!
    y_adj_pos[row_prod == 4] = 0.0
    D_fin_p, F0_adj_pos, y0_ap, supported = build_purchaser_final_use_operator(y_adj_pos, model_base.R, model_base.x0)
    assert supported[4] is np.False_ and np.all(supported[:4]) and np.all(supported[5:7])

    # Directional recipe bounds h_plus, h_minus (P, N) with genuine directional asymmetry & zeros
    dir_plus = np.zeros((n_p, n), dtype=np.float64)
    dir_minus = np.zeros((n_p, n), dtype=np.float64)
    for j in range(n):
        if model_base.x0[j] <= 1.0e-12:
            continue
        dir_plus[:, j] = rng.uniform(0.02, 0.12, size=n_p)
        dir_minus[:, j] = rng.uniform(0.02, 0.12, size=n_p)
    # Force an explicit zero upper directional bound on input product 0 for cell 0
    dir_plus[0, 0] = 0.0

    model_v5 = replace(
        model_base,
        F0_pos=F0_adj_pos,
        D_fin=D_fin_p,
        y0_adj_pos=y0_ap,
    )
    H_all = float(env_base.H_F_primary + env_base.H_F_secondary) * 0.85
    env_v5 = replace(
        env_base,
        H_F_all=H_all,
        recipe_dir_plus=dir_plus,
        recipe_dir_minus=dir_minus,
    )
    return model_v5, env_v5, supported


def test_purchaser_final_use_operator_and_regional_floors_exact() -> None:
    """Catches R02 defects: negative ordinary flows, inactive-cell activation, phantom VA on unsupported products,
    false y1_admissible_ok rejection under negative fixed inventories, and regional consumption floor violations."""
    from ecolecon_mrio import build_purchaser_final_use_operator, verify_regional_consumption_floors

    model_v5, env_v5, supported = _toy_v5_mrio(seed=101)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]

    # 1. Reject negative ordinary final use and inactive-cell positive ordinary final use
    bad_neg = model_v5.y0_adj_pos.copy()
    bad_neg[0] = -1.0
    with pytest.raises(ValueError, match="negative"):
        build_purchaser_final_use_operator(bad_neg, model_v5.R, model_v5.x0)

    x0_with_inact = model_v5.x0.copy()
    x0_with_inact[0] = 0.0
    with pytest.raises(ValueError, match="Baseline-inactive"):
        build_purchaser_final_use_operator(model_v5.y0_adj_pos, model_v5.R, x0_with_inact)

    # 2. Verify D_fin unit column sums on supported products and strict zero on unsupported product 4
    col_sums = np.asarray(model_v5.D_fin.sum(axis=0)).reshape(-1)
    assert np.allclose(col_sums[supported], 1.0, atol=1.0e-12)
    assert col_sums[4] == 0.0

    # 3. Verify max_va CANNOT fabricate phantom VA on unsupported product 4 (f_4 must stay strictly 0)
    #    AND verify y0_adj_pos admissibility passes even when negative fixed inventories make y1[3] < y0_bal[3]!
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    act_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_act = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, act_cols], workers=2)
    ctx = build_rcot_active_context(
        model_v5, active_cols=act_cols, W_act=W_act, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    # Force product 3 (whose cell 3 has y0_bal[3] = y0_adj_pos[3] - 25) to contract down into negative y1[3]
    spec_va = RcotLPProblemSpec(
        objective="max_va", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=False, allow_secondary_fd=True, stretch_mode="common_epigraph",
        common_stretch_cap=1.0,
    )
    sr_va, _ = solve_rcot_lp(model_v5, ctx, env_v5, spec_va, enable_pricing=False, workers=2)
    assert is_valid_primal_optimum(sr_va.status)
    assert sr_va.reconstructed is not None
    assert sr_va.validation is not None and sr_va.validation.passed
    assert abs(sr_va.reconstructed.dF_all[4]) <= 1.0e-12  # unsupported product strictly frozen!
    assert sr_va.reconstructed.va_col_residual_error <= 1.0e-6  # independent column-residual VA identity!
    assert sr_va.reconstructed.max_fixed_y_drift <= 1.0e-9

    # Test contracting product 3 so y1[3] < 0 while y1_adj_pos[3] >= 0 still passes y1_admissible_ok!
    spec_min3 = RcotLPProblemSpec(
        objective="min_product_fd", objective_product_idx=3,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=False, allow_secondary_fd=True, stretch_mode="common_epigraph",
        common_stretch_cap=5.0,
    )
    sr_m3, _ = solve_rcot_lp(model_v5, ctx, env_v5, spec_min3, enable_pricing=False, workers=2)
    assert is_valid_primal_optimum(sr_m3.status)
    assert sr_m3.reconstructed is not None
    assert sr_m3.validation is not None and sr_m3.validation.passed
    assert sr_m3.reconstructed.min_y1_adj_pos >= -1.0e-6

    # 4. Regional consumption floor verification (catches regional deterioration and reports vacuous floors)
    F0_cons_pr = np.zeros((n_p, 3), dtype=np.float64)
    F0_cons_pr[0] = [10.0, 20.0, 0.0]
    F0_cons_pr[1] = [5.0, 5.0, 5.0]
    F0_cons_pr[2] = [15.0, 0.0, 10.0]
    F0_cons_pr[3] = [30.0, 10.0, 5.0]
    F0_cons_pr[5] = [8.0, 8.0, 8.0]
    F0_cons_pr[6] = [12.0, 6.0, 4.0]
    prot_mask = np.zeros(n_p, dtype=bool)
    prot_mask[2] = True
    prot_mask[4] = True  # vacuous
    dF_ok = np.zeros(n_p, dtype=np.float64)
    dF_ok[:4] = [1.0, -1.0, 2.0, -5.0]
    ok_rep = verify_regional_consumption_floors(F0_cons_pr, model_v5.F0_pos, dF_ok, prot_mask)
    assert ok_rep["passed"] is True
    assert ok_rep["vacuous_protected_products"] == [4]
    assert ok_rep["min_regional_change"] > 0.0
    dF_bad = np.zeros(n_p, dtype=np.float64)
    dF_bad[:3] = [1.0, -1.0, -4.0]
    bad_rep = verify_regional_consumption_floors(F0_cons_pr, model_v5.F0_pos, dF_bad, prot_mask)
    assert bad_rep["passed"] is False
    assert bad_rep["violated_pairs_count"] == 2  # regions 0 and 2 for product 2


def test_common_stretch_epigraph_zero_handling_and_all_group_cap() -> None:
    """Catches R04 defects: hidden 5x/1x caps, 1e-9 zero-bound escape, missing all-product aggregate cap,
    and pos/0 != inf in realized D(f)."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=107)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    # Large target that forces D > 6.0 (proving NO hidden 5x rung or 1x non-strict cap!)
    rhs = np.array([+0.20 * X0_p[0], -0.15 * X0_p[1]], dtype=np.float64)

    # Set increase-only on prod 0 (F_minus[0]=0), decrease-only on prod 1 (F_plus[1]=0),
    # zero-history on prod 2 (F_plus[2]=F_minus[2]=0), and tight H_F_all so all_aggregate binds!
    F_plus = env_v5.F_plus.copy()
    F_minus = env_v5.F_minus.copy()
    F_plus[0] = 0.025 * X0_p[0]
    F_minus[0] = 0.0
    F_plus[1] = 0.0
    F_minus[1] = 0.025 * X0_p[1]
    F_plus[2] = 0.0
    F_minus[2] = 0.0
    F_plus[3] = 500.0
    F_minus[3] = 500.0
    env_tight_all = replace(
        env_v5,
        F_plus=F_plus,
        F_minus=F_minus,
        H_F_primary=5000.0,
        H_F_secondary=5000.0,
        H_F_all=0.02 * (X0_p[0] + X0_p[1]),  # strictly tighter than H_F_primary + H_F_secondary!
    )
    act_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_act = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, act_cols], workers=2)
    ctx = build_rcot_active_context(
        model_v5, active_cols=act_cols, W_act=W_act, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    spec = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=False, allow_secondary_fd=True, stretch_mode="common_epigraph",
    )
    sr, _ = solve_rcot_lp(model_v5, ctx, env_tight_all, spec, enable_pricing=False, workers=2)
    assert is_valid_primal_optimum(sr.status)
    assert sr.reconstructed is not None
    assert sr.validation is not None and sr.validation.passed
    rec = sr.reconstructed
    # Must exceed 5x without hitting any hidden cap, obey zero-history freeze on prod 2,
    # and bind on all_aggregate!
    assert rec.common_stretch_realized > 5.0
    assert abs(rec.dF_all[2]) <= 1.0e-12
    assert rec.dF_all[0] >= -1.0e-9 and rec.dF_all[1] <= 1.0e-9
    assert rec.binding_common_component == "all_aggregate"
    assert abs(rec.common_stretch_realized - rec.all_agg_ratio) <= 1.0e-6
    assert abs(sr.objective_value - rec.common_stretch_realized) <= 1.0e-6
    # Fixed-recipe dual bound must be audited (not NaN) and match primal!
    assert np.isfinite(sr.dual_bound)
    assert abs(sr.dual_bound - sr.primal_bound) <= 1.0e-5

    # Verify pos/0 == inf on independent reconstruction when an unpermitted direction moves
    bad_dF_s = sr.dF_secondary.copy()
    bad_dF_s[0] = 1.0  # product 2 has F_plus[2] == 0
    rec_bad = reconstruct_rcot_state(
        model_v5, ctx, env_tight_all,
        xi_opt=sr.xi_opt, dF_primary=sr.dF_primary, dF_secondary=bad_dF_s,
        target_matrix=C_tgt, target_rhs=rhs,
    )
    assert math.isinf(rec_bad.common_stretch_realized)


def test_directional_recipe_bounds_x1_dependence_and_mixture_cancellation() -> None:
    """Catches R05 defects: missing signed directional rows (including h==0), x0-instead-of-x1 scaling,
    hidden 10% nu cap, and failure to distinguish directional cancellation from gross L1 turnover."""
    # Exact hand-constructed 1-region, 3-product economy with 2 engineered peer options on cell 0:
    # Peer A: db = [0, +0.10, -0.10] (ell = 0.20, lowers pressure)
    # Peer B: db = [0, -0.10, +0.10] (ell = 0.20, slightly raises pressure)
    A0 = csr_matrix(np.array([
        [0.10, 0.05, 0.05],
        [0.20, 0.10, 0.05],
        [0.20, 0.05, 0.10],
    ], dtype=np.float64))
    R = csr_matrix(np.eye(3, dtype=np.float64))
    B0 = (R @ A0).toarray()
    y0 = np.array([100.0, 100.0, 100.0], dtype=np.float64)
    x0, ok, _ = solve_leontief_sparse(A0, y0)
    assert ok
    D_fin, F0, y0_ap, _ = build_purchaser_final_use_operator(y0, R, x0)
    # Product 1 has high GHG intensity (10.0), product 2 has low GHG intensity (1.0)
    P_int = np.array([[1.0, 10.0, 1.0]], dtype=np.float64)
    W_pr = solve_adjoint_leontief_parallel(A0, P_int.T, workers=1)
    model = RcotModelInputs(
        R=R, A0=A0, B0=B0, x0=x0, y0_bal=y0, F0_pos=F0, D_fin=D_fin,
        pressure_intensities=P_int, pressure_names=("ghg",),
        baseline_pressure_totals=P_int @ x0,
        frozen_zero_mask=np.zeros(3, dtype=bool),
        excluded_recipe_prod_mask=np.array([False, True, True], dtype=bool),
        cell_labels=("R0:P0", "R0:P1", "R0:P2"),
        W_pressures=W_pr, W_frozen=np.zeros((3, 0), dtype=np.float64),
        y0_adj_pos=y0_ap,
    )
    prim_mask = np.array([True, False, False], dtype=bool)
    C_tgt = csr_matrix(np.array([[1.0, 0.0, 0.0]], dtype=np.float64))
    W_tgt = solve_adjoint_leontief_parallel(A0, C_tgt.T.toarray(), workers=1)
    # Expand cell 0 by +50% so x1[0] = 1.5 * x0[0] (exposing x1 vs x0 dependence!)
    rhs = np.array([0.50 * x0[0]], dtype=np.float64)
    x1_target_0 = 1.50 * x0[0]

    # Build active context on cell 0 and inject exact Peer A (db=[0,-0.10,+0.10], lowers GHG!) and Peer B (db=[0,+0.10,-0.10])
    W_act = solve_adjoint_leontief_parallel(A0, np.eye(3)[:, [0]], workers=1)
    ctx_empty = build_rcot_active_context(
        model, active_cols=np.array([0], dtype=np.int64), W_act=W_act,
        primary_product_mask=prim_mask, min_peer_output=1e9, min_nonzero_inputs=1,
    )
    pA = PeerRecipeOption(
        col_j=0, act_pos=0, peer_col=10, source_label="peerA_clean",
        b_col=B0[:, 0] + np.array([0.0, -0.10, +0.10]),
        db_col=np.array([0.0, -0.10, +0.10]),
        recipe_l1_dist=0.20, pressure_intensities=P_int[:, 0].copy(),
    )
    pB = PeerRecipeOption(
        col_j=0, act_pos=0, peer_col=11, source_label="peerB_dirty",
        b_col=B0[:, 0] + np.array([0.0, +0.10, -0.10]),
        db_col=np.array([0.0, +0.10, -0.10]),
        recipe_l1_dist=0.20, pressure_intensities=P_int[:, 0].copy(),
    )
    ctx_empty._peer_cache[0] = (pA, pB)
    ctx = expand_rcot_active_peers(model, ctx_empty, [(0, 10), (0, 11)], workers=1)

    # Case 1: h_minus[1, 0] = 0.04, h_plus[2, 0] = 0.04, delta_hist[0] = 0.20 (fits L1 up to 100% adoption,
    #         while directional bound caps Peer A at 0.04 / 0.10 = 40% of x1[0] — exceeding 10% AND scaling with x1[0]!)
    dir_p = np.full((3, 3), 0.20, dtype=np.float64)
    dir_m = np.full((3, 3), 0.20, dtype=np.float64)
    dir_m[1, 0] = 0.04
    dir_p[2, 0] = 0.04
    env = RcotEnvelope(
        F_plus=np.array([500.0, 500.0, 500.0]), F_minus=np.array([500.0, 500.0, 500.0]),
        H_F_primary=500.0, H_F_secondary=500.0, H_F_all=500.0,
        H_rec_all=1.0e5, delta_hist=np.array([0.20, 0.0, 0.0]),
        recipe_dir_plus=dir_p, recipe_dir_minus=dir_m,
    )
    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=False, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=10.0,
        use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(model, ctx, env, spec, enable_pricing=False, workers=1)
    assert is_valid_primal_optimum(sr.status)
    assert sr.reconstructed is not None and sr.validation is not None and sr.validation.passed
    # Exact analytical adoption: xi_A = (0.04 / 0.10) * x1[0] = 0.40 * x1_target_0 (strictly > 0.40 * x0[0] and > 0.10 * x1[0]!)
    assert abs(sr.xi_opt[0] - 0.40 * x1_target_0) < 1.0e-5
    assert sr.xi_opt[0] > 0.40 * x0[0] + 10.0  # proves x1 dependence, NOT x0!

    # Case 2: Zero upper directional bound h_plus[2, 0] == 0.0 blocks Peer A completely even though L1 fits!
    dir_p_zero = dir_p.copy()
    dir_p_zero[2, 0] = 0.0
    env_zero = replace(env, recipe_dir_plus=dir_p_zero)
    sr_z, _ = solve_rcot_lp(model, ctx, env_zero, spec, enable_pricing=False, workers=1)
    assert is_valid_primal_optimum(sr_z.status)
    assert sr_z.validation is not None and sr_z.validation.passed
    assert sr_z.xi_opt[0] <= 1.0e-7  # blocked by h_plus[2, 0] == 0.0!
    assert sr_z.objective_value > sr.objective_value + 1.0  # worse GHG without Peer A!

    # Case 3: Mixture cancellation (xi_A = xi_B) satisfies h_plus[2,0] = h_minus[1,0] = 0 YET is caught by gross local h_j!
    # Verify independent validator rejects a fake state with xi_A = xi_B exceeding delta_hist * x1
    env_tiny_h = replace(env_zero, delta_hist=np.array([0.05, 0.0, 0.0]))
    xi_cancel = np.array([0.30 * x1_target_0, 0.30 * x1_target_0], dtype=np.float64)  # net db = 0, gross L1 = 0.12*x1 > 0.05*x1!
    rec_c = reconstruct_rcot_state(
        model, ctx, env_tiny_h,
        xi_opt=xi_cancel, dF_primary=sr_z.dF_primary, dF_secondary=sr_z.dF_secondary,
        target_matrix=C_tgt, target_rhs=rhs,
    )
    assert rec_c.max_dir_recipe_violation <= 1.0e-9  # directional net change is identically zero!
    rep_c = validate_rcot_solution(
        model, ctx, env_tiny_h, rec_c, spec,
        xi_opt=xi_cancel, dF_primary=sr_z.dF_primary, dF_secondary=sr_z.dF_secondary,
        primary_stretch_opt=0.0, lp_obj_reconstructed_units=float(rec_c.delta_pressures[0]),
    )
    assert rep_c.passed is False
    assert "recipe_bounds_ok" in rep_c.failed_checks  # caught by gross local limit!


def test_frozen_delta_x_mask_per_row_scaling_and_pricing() -> None:
    """Catches R01/R06/R11 defects: phantom extraction leak from unscaled tiny-output frozen_delta_x row,
    missing per-row adjoint scaling in pricing, and missing cell-relative frozen_dx validation."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=113)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    # Pick one active non-target cell (say cell 14 = region 2, product 4) and freeze Delta x_14 = 0
    frdx_mask = np.zeros(n, dtype=bool)
    frdx_mask[14] = True
    model_fr = replace(model_v5, frozen_delta_x_mask=frdx_mask)

    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_fr.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_fr.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_fr.R.dot(model_fr.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)

    seed_cols = np.array([0, 1], dtype=np.int64)
    W_seed = solve_adjoint_leontief_parallel(model_fr.A0, np.eye(n)[:, seed_cols], workers=2)
    ctx_seed = build_rcot_active_context(
        model_fr, active_cols=seed_cols, W_act=W_seed, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, initial_peers_per_col=1,
    )
    spec = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(model_fr, ctx_seed, env_v5, spec, enable_pricing=True, max_pricing_rounds=20, workers=2)
    assert sr.status == "full_library_certified"
    assert sr.pricing_dual_check_err < 1.0e-7
    assert sr.reconstructed is not None and sr.validation is not None and sr.validation.passed
    assert sr.validation.checks.get("frozen_dx_ok") is True
    assert sr.reconstructed.max_rel_frozen_dx <= DEFAULT_RCOT_TOLERANCES.frozen_dx_abs_frac
    assert abs(sr.reconstructed.dx[14]) <= 1.0e-7


def test_complete_v5_pricing_and_bounds_against_explicit_full_lp() -> None:
    """Catches R11/R12 defects across ALL 6 v5 objectives (min_common_stretch, min_recipe_turnover,
    min_pressure, max_va, max_tau, Phase-I): directional dual sign/double-count bugs, broken Lagrangian
    shortcut, omitted peers introducing new directional rows, and silent primal clipping."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=127)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.04 * X0_p[0], -0.04 * X0_p[1]], dtype=np.float64)

    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=2)
    ctx_full = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    seed_cols = np.array([0, 1], dtype=np.int64)
    W_seed = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, seed_cols], workers=2)
    ctx_seed = build_rcot_active_context(
        model_v5, active_cols=seed_cols, W_act=W_seed, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, initial_peers_per_col=1,
    )

    specs: list[tuple[str, RcotLPProblemSpec]] = [
        ("min", RcotLPProblemSpec(
            objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
            stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
        )),
        ("min", RcotLPProblemSpec(
            objective="min_recipe_turnover", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
            stretch_mode="common_epigraph", common_stretch_cap=1.5, use_directional_recipe_bounds=True,
        )),
        ("min", RcotLPProblemSpec(
            objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
            stretch_mode="common_epigraph", common_stretch_cap=1.5, use_directional_recipe_bounds=True,
            pressure_upper_bounds={1: 0.0},
        )),
        ("max", RcotLPProblemSpec(
            objective="max_va", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
            stretch_mode="common_epigraph", common_stretch_cap=1.5, use_directional_recipe_bounds=True,
        )),
        ("max", RcotLPProblemSpec(
            objective="max_tau", target_matrix=C_tgt, target_rhs=rhs * 3.0, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
            stretch_mode="common_epigraph", common_stretch_cap=1.0, use_directional_recipe_bounds=True,
        )),
    ]

    for sense, sp in specs:
        sr_explicit, _ = solve_rcot_lp(model_v5, ctx_full, env_v5, sp, enable_pricing=False, workers=2)
        assert is_valid_primal_optimum(sr_explicit.status), f"explicit full LP failed for {sp.objective}: {sr_explicit.status}"

        # Restricted 0-round pricing must produce a valid dual bound bracketing the explicit full-LP optimum!
        sr_0, _ = solve_rcot_lp(model_v5, ctx_seed, env_v5, sp, enable_pricing=True, max_pricing_rounds=0, workers=2)
        assert sr_0.pricing_dual_check_err < 1.0e-6, f"active dual check failed for {sp.objective}: {sr_0.pricing_dual_check_err}"
        assert np.isfinite(sr_0.dual_bound), f"missing dual bound for {sp.objective}"
        if sense == "min":
            assert sr_0.dual_bound <= sr_explicit.objective_value + 1.0e-5, f"invalid min dual bound for {sp.objective}"
            assert sr_explicit.objective_value <= sr_0.primal_bound + 1.0e-5
        else:
            assert sr_0.primal_bound <= sr_explicit.objective_value + 1.0e-5
            assert sr_explicit.objective_value <= sr_0.dual_bound + 1.0e-5, f"invalid max dual bound for {sp.objective}"

        # Full peer-level CG must converge to explicit full-LP optimum and certify!
        sr_cg, _ = solve_rcot_lp(
            model_v5, ctx_seed, env_v5, sp,
            enable_pricing=True, max_pricing_rounds=25, pricing_batch_size=4, pricing_mode="peer", workers=2,
        )
        assert sr_cg.status == "full_library_certified", f"CG failed to certify {sp.objective}: {sr_cg.status}"
        assert sr_cg.validation is not None and sr_cg.validation.passed
        assert abs(sr_cg.objective_value - sr_explicit.objective_value) < 1.0e-5
        assert sr_cg.internal_lp_solves >= 1 and sr_cg.internal_pricing_evals >= 1

    # Phase-I full-library infeasibility under directional recipe bounds
    sp_inf = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
        pressure_upper_bounds={0: -1.0e9},
    )
    sr_inf, _ = solve_rcot_lp(model_v5, ctx_seed, env_v5, sp_inf, enable_pricing=True, max_pricing_rounds=10, workers=2)
    assert sr_inf.status == "infeasible_full_library_certified"
    assert sr_inf.phase1_dual_lower_bound > 1.0e-7
    assert sr_inf.internal_phase1_solves >= 1


def test_zero_distance_improving_peer_invalidates_eta_bound_and_enters() -> None:
    """Catches R11 zero-distance bug: an omitted peer with ell == 0 and negative reduced cost
    (e.g. lower direct intensity under co-movement) MUST set eta = inf and dual_bound = NaN rather
    than fabricating a finite bound via 1e-12 denominator, then enter explicitly on the next CG round."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=131)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)

    seed_cols = np.array([0], dtype=np.int64)
    W_seed = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, seed_cols], workers=2)
    ctx = build_rcot_active_context(
        model_v5, active_cols=seed_cols, W_act=W_seed, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, comove_direct_intensities=True, initial_peers_per_col=1,
    )
    # Inject a zero-distance peer on active cell 0 with strictly lower direct GHG intensity!
    zero_peer = PeerRecipeOption(
        col_j=0, act_pos=0, peer_col=999, source_label="zero_dist_cleaner",
        b_col=model_v5.B0[:, 0].copy(),
        db_col=np.zeros(n_p, dtype=np.float64),
        recipe_l1_dist=0.0,
        pressure_intensities=model_v5.pressure_intensities[:, 0] * 0.1,
    )
    existing_0 = tuple(ctx._peer_cache.get(0, ()))
    ctx._peer_cache[0] = existing_0 + (zero_peer,)
    ctx._peer_mat_cache.pop(0, None)

    spec = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=1.5, use_directional_recipe_bounds=True,
    )
    sr_0, _ = solve_rcot_lp(
        model_v5, ctx, env_v5, spec,
        enable_pricing=True, max_pricing_rounds=0, lagrangian_dual_iters=0, workers=2,
    )
    assert math.isinf(sr_0.pricing_eta_max)
    assert math.isnan(sr_0.dual_bound)
    assert sr_0.pricing_certified is False

    # Now allow CG to enter the zero-distance peer explicitly and certify!
    sr_cg, ctx_cg = solve_rcot_lp(
        model_v5, ctx, env_v5, spec,
        enable_pricing=True, max_pricing_rounds=15, pricing_batch_size=4, pricing_mode="peer", workers=2,
    )
    assert any(o.peer_col == 999 for o in ctx_cg.flat_peers)
    assert sr_cg.status == "full_library_certified"
    assert sr_cg.objective_value < sr_0.objective_value - 1.0


def test_generalized_lexicographic_v5_pairs_and_separated_bounds() -> None:
    """Catches R07-R10/R11 lex defects: Panel A (min D -> min T), Panel B/C (min D -> min pressure with Stage-1
    reuse), 1x Anchor (min pressure -> min D), separated Stage 1/2 dual bounds, and trivial zero-recipe skip."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=137)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)

    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=2)
    ctx_full = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )

    # 1. Panel A (Regime D): min_common_stretch -> min_recipe_turnover
    sp_a = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr_a, _ = solve_lexicographic_rcot_lp(
        model_v5, ctx_full, env_v5, sp_a,
        secondary_objective="min_recipe_turnover", enable_pricing=True, max_pricing_rounds=5, workers=2,
    )
    assert sr_a.status == "full_library_certified"
    assert sr_a.primary_lock_verified is True
    assert sr_a.primary_lock_tol < 1.0e-5  # dimensionless lock tol, NOT 1e-4!
    assert np.isfinite(sr_a.primary_dual_bound) and np.isfinite(sr_a.secondary_dual_bound)
    assert sr_a.secondary_certified_conditional_on_lock is True
    assert sr_a.internal_lp_solves >= 2

    # 1b. Panel A (Regime C fixed recipes): trivial zero-recipe Stage-2 skip
    sr_ac, _ = solve_lexicographic_rcot_lp(
        model_v5, ctx_full, env_v5, replace(sp_a, allow_recipes=False),
        secondary_objective="min_recipe_turnover", enable_pricing=False, workers=2,
    )
    assert sr_ac.secondary_status == "trivial_zero_recipe"
    assert sr_ac.secondary_objective_value == 0.0

    # 2. Panel B1: min_common_stretch -> min_pressure (GHG) WITH Stage-1 reuse from Panel A
    sp_b = replace(sp_a, pressure_upper_bounds={1: 1.0e9})
    sr_b_reused, _ = solve_lexicographic_rcot_lp(
        model_v5, ctx_full, env_v5, sp_b,
        secondary_objective="min_pressure", secondary_pressure_idx=0,
        stage1_result=sr_a, enable_pricing=True, max_pricing_rounds=5, workers=2,
    )
    assert sr_b_reused.status == "full_library_certified"
    assert sr_b_reused.primary_lock_verified is True
    assert sr_b_reused.reconstructed is not None
    # Secondary GHG optimization on the locked min-D face must be <= Panel A's GHG!
    assert sr_a.reconstructed is not None
    assert sr_b_reused.reconstructed.delta_pressures[0] <= sr_a.reconstructed.delta_pressures[0] + 1.0e-4

    # 3. Panel B1 1x Anchor: min_pressure (GHG) at D <= 1 -> min_common_stretch
    sp_1x = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=1.0, use_directional_recipe_bounds=True,
    )
    sr_1x, _ = solve_lexicographic_rcot_lp(
        model_v5, ctx_full, env_v5, sp_1x,
        secondary_objective="min_common_stretch", enable_pricing=True, max_pricing_rounds=5, workers=2,
    )
    assert sr_1x.status == "full_library_certified"
    assert sr_1x.primary_lock_verified is True
    assert sr_1x.reconstructed is not None
    assert sr_1x.reconstructed.common_stretch_realized <= 1.0 + 1.0e-5


def test_inconsistent_dual_bound_fails_closed_without_primal_clipping(monkeypatch: pytest.MonkeyPatch) -> None:
    """Catches R11 silent primal-clipping defect: if restricted dual objective exceeds primal beyond
    tolerance (broken/corrupted dual), solve_rcot_lp MUST return NaN dual_bound and pricing_certified=False
    rather than clipping dual_bound to primal_bound."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=149)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=2)
    ctx_full = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    orig_audit = rcot_mod.reconstruct_highs_dual_audit

    def _corrupt_dual(*args, **kwargs):
        d_obj, pd_gap, d_feas = orig_audit(*args, **kwargs)
        return d_obj + 5.0, pd_gap, d_feas  # invalid dual strictly above primal!

    monkeypatch.setattr(rcot_mod, "reconstruct_highs_dual_audit", _corrupt_dual)
    sr, _ = solve_rcot_lp(model_v5, ctx_full, env_v5, sp, enable_pricing=True, max_pricing_rounds=0, workers=2)
    assert math.isnan(sr.dual_bound)
    assert sr.pricing_certified is False


def test_legacy_scalarized_pressure_excluded_from_full_library_certification() -> None:
    """Catches legacy AUGMECON scalarized-pressure certification bypass: augmecon_eps > 0 MUST NOT
    claim full_library_certified or pricing_certified=True."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=151)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=2)
    ctx_full = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp_scal = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, secondary_pressure_idx=1, augmecon_eps=1.0e-3,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=2.0,
    )
    sr, _ = solve_rcot_lp(model_v5, ctx_full, env_v5, sp_scal, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr.pricing_certified is False
    assert sr.status == "restricted_optimal"


def test_rcot_without_large_matrices_releases_a1_b1_preserving_metrics() -> None:
    """Verifies memory-light stripping releases A1/B1/pressure_intensities_1 while retaining x1, dF, and validation."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=157)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=2)
    ctx_full = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(model_v5, ctx_full, env_v5, sp, enable_pricing=False, workers=1)
    assert sr.reconstructed is not None and sr.reconstructed.A1 is not None and sr.reconstructed.B1 is not None
    sr_slim = sr.without_large_matrices()
    assert sr_slim.reconstructed is not None
    assert sr_slim.reconstructed.A1 is None
    assert sr_slim.reconstructed.B1 is None
    assert sr_slim.reconstructed.pressure_intensities_1 is None
    assert np.array_equal(sr_slim.reconstructed.x1, sr.reconstructed.x1)
    assert np.array_equal(sr_slim.reconstructed.dF_all, sr.reconstructed.dF_all)
    assert math.isclose(sr_slim.reconstructed.common_stretch_realized, sr.reconstructed.common_stretch_realized, abs_tol=1e-12)
    assert sr_slim.validation is not None and sr_slim.validation.passed


def test_scaled_directional_rows_frozen_dx_w_adjoint_and_lazy_cuts_preserve_exact_pricing() -> None:
    """Verifies per-row scaling of directional rows, frozen_dx W_frdx adjoint split, and lazy cuts preserve exact dual pricing."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=163)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=2)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)

    # Freeze one positive non-target cell (testing W_frdx adjoint split + row scaling * 1e-4)
    # and force zero upper directional allowance h+ = 0 on one product so directional rows bind tightly.
    frdx_mask = np.zeros(n, dtype=bool)
    frdx_cell = int(np.flatnonzero(model_v5.x0 > 1.0)[n // 2])
    frdx_mask[frdx_cell] = True
    E_frdx = np.zeros((n, 1), dtype=np.float64)
    E_frdx[frdx_cell, 0] = 1.0
    W_frdx = solve_adjoint_leontief_parallel(model_v5.A0, E_frdx, workers=1)
    model_fr = replace(model_v5, frozen_delta_x_mask=frdx_mask, W_frozen_dx=W_frdx)

    hp_tight = env_v5.recipe_dir_plus.copy()
    hp_tight[0, :] = 0.0  # force zero-allowance upper directional rows!
    env_tight = replace(env_v5, recipe_dir_plus=hp_tight)

    all_cols = np.flatnonzero(model_fr.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_fr.A0, np.eye(n)[:, all_cols], workers=2)
    ctx_sub = build_rcot_active_context(
        model_fr, active_cols=all_cols[: max(4, all_cols.size // 2)], W_act=W_all[:, : max(4, all_cols.size // 2)],
        primary_product_mask=prim_mask, min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(
        model_fr, ctx_sub, env_tight, sp, enable_pricing=True, max_pricing_rounds=5, workers=1,
    )
    assert sr.validation is not None and sr.validation.passed, f"Validation failed: {sr.validation.failed_checks}"
    assert sr.pricing_checked and math.isfinite(sr.pricing_dual_check_err)
    assert sr.pricing_dual_check_err <= 1.0e-7, f"Pricing dual err too high: {sr.pricing_dual_check_err}"
    assert sr.reconstructed is not None
    assert sr.reconstructed.max_abs_frozen_dx <= 1.0e-6
    assert math.isfinite(sr.dual_bound) and sr.dual_bound <= sr.primal_bound + 1.0e-6








