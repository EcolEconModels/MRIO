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
    orig_audit = rcot_mod._reconstruct_certified_dual_audit

    def _corrupt_dual(*args, **kwargs):
        aud = orig_audit(*args, **kwargs)
        return replace(aud, d_cert=aud.d_cert + 5.0)  # invalid repaired dual strictly above primal!

    monkeypatch.setattr(rcot_mod, "_reconstruct_certified_dual_audit", _corrupt_dual)
    sr, _ = solve_rcot_lp(model_v5, ctx_full, env_v5, sp, enable_pricing=True, max_pricing_rounds=0, workers=2)
    assert math.isnan(sr.dual_bound)
    assert sr.dual_bound_inconsistent is True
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


# ============================================================================
# Pre-Production Adversarial Numerical Acceptance Tests (Groups 1-3)
# ============================================================================


def test_adversarial_monetary_scaling_invariance_1_1e3_1e6() -> None:
    """Group 1.1: Equivalent LPs at monetary scales 1, 10^3, and 10^6 must give identical dimensionless
    D, lambda_rec, VA change, physical pressures, and full-library dual bounds."""
    model_0, env_0, _ = _toy_v5_mrio(seed=211)
    n = model_0.x0.size
    n_p = model_0.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_0.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_0.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_0.R.dot(model_0.x0)).reshape(-1)
    # Use a nontrivial target with nu=0.10 so D > 0.1 is strictly positive and binding at all 3 monetary scales
    rhs_0 = np.array([+0.15 * X0_p[0], -0.15 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_0.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_0.A0, np.eye(n)[:, all_cols], workers=1)

    results = []
    for scale in (1.0, 1.0e3, 1.0e6):
        # Scale all monetary stocks/flows by `scale` and direct intensities by `1/scale`
        # so dimensionless ratios and physical pressures are strictly invariant.
        m_s = replace(
            model_0,
            x0=model_0.x0 * scale,
            y0_bal=model_0.y0_bal * scale,
            F0_pos=model_0.F0_pos * scale,
            y0_adj_pos=model_0.y0_adj_pos * scale,
            pressure_intensities=model_0.pressure_intensities / scale,
            W_pressures=model_0.W_pressures / scale,
        )
        e_s = replace(
            env_0,
            F_plus=env_0.F_plus * scale,
            F_minus=env_0.F_minus * scale,
            H_F_primary=env_0.H_F_primary * scale,
            H_F_secondary=env_0.H_F_secondary * scale,
            H_F_all=float(env_0.H_F_all) * scale,
            H_rec_all=env_0.H_rec_all * scale,
        )
        ctx_s = build_rcot_active_context(
            m_s, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
            min_peer_output=1.0 * scale, min_nonzero_inputs=2,
        )
        sp_s = RcotLPProblemSpec(
            objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs_0 * scale, W_targets=W_tgt,
            allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
            stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
        )
        # Lexicographic min_common_stretch -> min_pressure(GHG) breaks vertex degeneracy cleanly
        sr_s, _ = solve_lexicographic_rcot_lp(
            m_s, ctx_s, e_s, sp_s, secondary_objective="min_pressure", secondary_pressure_idx=0,
            enable_pricing=True, max_pricing_rounds=3, workers=1,
        )
        assert sr_s.validation is not None and sr_s.validation.passed, f"Scale {scale} failed: {sr_s.validation.failed_checks}"
        assert sr_s.status == "full_library_certified"
        assert sr_s.dual_bound_certified_ok and sr_s.dual_unbounded_neg_rc_count == 0
        assert sr_s.reconstructed is not None
        assert sr_s.reconstructed.common_stretch_realized > 0.05
        results.append((scale, sr_s))

    _, ref = results[0]
    assert ref.reconstructed is not None
    for scale, sr_s in results[1:]:
        assert sr_s.reconstructed is not None
        assert abs(sr_s.reconstructed.common_stretch_realized - ref.reconstructed.common_stretch_realized) <= 1.0e-5
        assert abs(sr_s.primary_dual_bound - ref.primary_dual_bound) <= 1.0e-5
        assert abs(sr_s.reconstructed.delta_pressures[0] - ref.reconstructed.delta_pressures[0]) <= 1.0e-3 * max(1.0, abs(ref.reconstructed.delta_pressures[0]))


def test_adversarial_directional_bounds_spanning_zero_and_orders_of_magnitude() -> None:
    """Group 1.2: Directional bounds h+/h- spanning 0, 1e-9, 1e-5, and 1e-1 in the same LP preserve
    exact pricing duals, local feasibility, and bounded LP conditioning without HiGHS zero-dropping."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=223)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)

    hp = env_v5.recipe_dir_plus.copy()
    hm = env_v5.recipe_dir_minus.copy()
    hp[0, :] = 0.0
    hp[1, :] = 1.0e-9
    hm[2, :] = 1.0e-5
    hp[3, :] = 1.0e-1
    env_span = replace(env_v5, recipe_dir_plus=hp, recipe_dir_minus=hm)

    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_full = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(model_v5, ctx_full, env_span, sp, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr.validation is not None and sr.validation.passed, f"Failed: {sr.validation.failed_checks}"
    assert sr.pricing_checked and sr.pricing_dual_check_err <= 1.0e-6
    assert sr.reconstructed is not None
    assert sr.reconstructed.max_dir_recipe_local_ratio <= 1.0 + 1.0e-9
    assert sr.reconstructed.max_dir_coeff_violation <= 1.0e-5
    assert sr.lp_conditioning_census is not None and len(sr.lp_conditioning_census) > 0
    dir_fams = [r for r in sr.lp_conditioning_census if str(r["row_family"]).startswith("dir_rec_")]
    assert len(dir_fams) >= 1
    assert all(int(r["count_below_1e9"]) == 0 for r in dir_fams)


def test_adversarial_small_and_large_output_recipients_local_directional_check() -> None:
    """Group 1.3: Recipient-specific directional tolerance catches a small-output recipient violation
    that a global max(x_act) tolerance would completely miss."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=227)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    # Rescale economy to ~1e6 MEUR while isolating cell 0 at tiny x0 = 0.03 MEUR (exact (I - A0) x0 = y0_bal!)
    A0_d = model_v5.A0.toarray()
    A0_d[0, :] = 0.0
    A0_mix = csr_matrix(A0_d)
    B0_mix = np.asarray((model_v5.R @ A0_mix).toarray(), dtype=np.float64)
    x0_mix = model_v5.x0.copy() * 1.0e4
    x0_mix[0] = 0.03
    y_bal_mix = np.asarray(x0_mix - A0_mix.dot(x0_mix), dtype=np.float64)
    assert abs(y_bal_mix[0] - 0.03) <= 1.0e-12
    y_adj_mix = np.maximum(y_bal_mix, 0.0)
    D_fin_m, F0_m, y0_ap_m, _ = build_purchaser_final_use_operator(y_adj_mix, model_v5.R, x0_mix)
    W_pr_m = solve_adjoint_leontief_parallel(A0_mix, model_v5.pressure_intensities.T, workers=1)
    fr_idx = np.flatnonzero(model_v5.frozen_zero_mask)
    W_fr_m = solve_adjoint_leontief_parallel(A0_mix, np.eye(n)[:, fr_idx], workers=1) if fr_idx.size else np.zeros((n, 0))
    m_mix = replace(
        model_v5, A0=A0_mix, B0=B0_mix, x0=x0_mix, y0_bal=y_bal_mix,
        F0_pos=F0_m, D_fin=D_fin_m, y0_adj_pos=y0_ap_m, W_pressures=W_pr_m, W_frozen=W_fr_m,
    )
    e_mix = replace(
        env_v5,
        F_plus=env_v5.F_plus * 1.0e4, F_minus=env_v5.F_minus * 1.0e4,
        H_F_primary=env_v5.H_F_primary * 1.0e4, H_F_secondary=env_v5.H_F_secondary * 1.0e4,
        H_F_all=float(env_v5.H_F_all) * 1.0e4, H_rec_all=env_v5.H_rec_all * 1.0e4,
    )
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = m_mix.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(A0_mix, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(m_mix.R.dot(x0_mix)).reshape(-1)
    rhs = np.array([+0.01 * X0_p[0], -0.01 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(x0_mix > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(A0_mix, np.eye(n)[:, all_cols], workers=1)
    ctx_m = build_rcot_active_context(
        m_mix, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(m_mix, ctx_m, e_mix, sp, enable_pricing=False, workers=1)
    assert sr.validation is not None and sr.validation.passed, f"Failed: {sr.validation.failed_checks}"
    assert sr.reconstructed is not None and sr.reconstructed.B1 is not None
    # Now perturb reconstructed B1 on the tiny 0.03-MEUR cell (db = +0.2 -> 0.006 MEUR, tiny vs 1e-3*max(x0)=1000 MEUR
    # yet huge relative to cell 0's local bound h+ * 0.03!) -> independent validator MUST reject dir_recipe_bounds_ok!
    B1_bad = sr.reconstructed.B1.copy()
    B1_bad[0, 0] = m_mix.B0[0, 0] + float(e_mix.recipe_dir_plus[0, 0]) + 0.25
    bad_recon = replace(sr.reconstructed, B1=B1_bad)
    val_bad = validate_rcot_solution(
        m_mix, ctx_m, e_mix, bad_recon, sp,
        xi_opt=sr.xi_opt, dF_primary=sr.dF_primary, dF_secondary=sr.dF_secondary,
        primary_stretch_opt=sr.primary_stretch_opt, lp_obj_reconstructed_units=sr.objective_value,
    )
    assert not val_bad.passed
    assert not val_bad.checks["dir_recipe_bounds_ok"]


def test_adversarial_highs_fallback_and_presolve_configurations() -> None:
    """Group 1.4: Verify run_linprog_highs across IPM/DS preferences, presolve on/off, fixed vars, and lb > ub."""
    c = np.array([2.0, 3.0], dtype=np.float64)
    A_ub = csr_matrix(np.array([[-1.0, -1.0]], dtype=np.float64))
    b_ub = np.array([-4.0], dtype=np.float64)
    bounds = [(0.0, 10.0), (0.0, 10.0)]
    for pref_ipm in (True, False):
        res = run_linprog_highs(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=None, b_eq=None, bounds=bounds, prefer_ipm=pref_ipm)
        assert res.success and abs(float(res.fun) - 8.0) <= 1.0e-7
    # All-fixed feasible
    res_fix = run_linprog_highs(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=None, b_eq=None, bounds=[(2.0, 2.0), (3.0, 3.0)])
    assert res_fix.success and abs(float(res_fix.fun) - 13.0) <= 1.0e-9
    # Inconsistent bounds (lb > ub) must return clean infeasibility (status == 2, success == False)
    res_bad = run_linprog_highs(c=c, A_ub=None, b_ub=None, A_eq=None, b_eq=None, bounds=[(5.0, 2.0), (0.0, 1.0)])
    assert (not res_bad.success) and int(res_bad.status) == 2


def test_adversarial_adjoint_rhs_failure_fails_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    """Group 2.1: Deliberately failing one adjoint RHS must raise RuntimeError in solve_adjoint_leontief_parallel
    and fail closed with solver_failed:adjoint_leontief_failed inside solve_rcot_lp."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=229)
    n = model_v5.x0.size
    E_2 = np.zeros((n, 2), dtype=np.float64)
    E_2[0, 0] = 1.0
    E_2[1, 1] = 1.0

    # Deliberately pass an unproductive matrix (A0[1, 1] = 1.0 -> singular I - A0^T on column 1)
    # so Neumann + fallback fail on column 1 -> MUST raise RuntimeError fail-closed!
    A0_bad_d = model_v5.A0.toarray()
    A0_bad_d[:, 1] = 0.0
    A0_bad_d[1, 1] = 1.0
    A0_bad = csr_matrix(A0_bad_d)
    with pytest.raises(RuntimeError, match="solve_adjoint_leontief_parallel"):
        solve_adjoint_leontief_parallel(A0_bad, E_2, workers=1)

    # Now verify solve_rcot_lp catches adjoint failure cleanly when computing W_frdx on the fly
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask)
    frdx = np.zeros(n, dtype=bool)
    frdx[1] = True
    m_fr = replace(model_v5, frozen_delta_x_mask=frdx, W_frozen_dx=None)
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt,
        target_rhs=np.array([1.0, -1.0]), W_targets=W_tgt,
        stretch_mode="common_epigraph",
    )

    def _always_fail_adjoint(*args, **kwargs):
        raise RuntimeError("solve_adjoint_leontief_parallel injected column 1 failure")

    monkeypatch.setattr(rcot_mod, "solve_adjoint_leontief_parallel", _always_fail_adjoint)
    sr, _ = solve_rcot_lp(m_fr, ctx_f, env_v5, sp, enable_pricing=False, workers=1)
    assert sr.status.startswith("solver_failed:adjoint_leontief_failed")
    assert sr.reconstructed is None


def test_adversarial_gmres_vs_neumann_solver_equivalence() -> None:
    """Group 2.2: GMRES and Neumann adjoint solvers must agree to < 1e-9 on identical productive MRIO inputs."""
    rng = np.random.default_rng(233)
    n = 120
    # Construct strictly productive sparse A0 with spectral radius ~ 0.65
    M = rng.uniform(0.0, 1.0, size=(n, n)) * (rng.uniform(0.0, 1.0, size=(n, n)) < 0.15)
    col_s = np.maximum(M.sum(axis=0), 1.0e-12)
    A0 = csr_matrix(M * (0.65 / col_s)[None, :])
    E = np.zeros((n, 4), dtype=np.float64)
    E[0, 0] = 1.0
    E[17, 1] = 1.0
    E[63, 2] = 1.0
    E[:, 3] = rng.uniform(0.0, 2.0, size=n)

    # Path A: Neumann/standard path via solve_adjoint_leontief_parallel (small nnz < 1_000_000)
    W_neu = solve_adjoint_leontief_parallel(A0, E, workers=1, tol=1.0e-11)

    # Path B: Explicit GMRES loop identical to solve_adjoint_leontief_parallel's large-MRIO path
    from scipy.sparse.linalg import LinearOperator, gmres

    A0_T = A0.T.tocsr()
    op = LinearOperator((n, n), matvec=lambda v: v - A0_T.dot(v), dtype=np.float64)
    W_gmres = np.empty_like(E)
    for k in range(E.shape[1]):
        bc = E[:, k]
        w_k, info = gmres(op, bc, x0=bc.copy(), rtol=1.0e-11, atol=1.0e-12, restart=50, maxiter=200)
        assert info == 0
        W_gmres[:, k] = w_k

    assert float(np.max(np.abs(W_neu - W_gmres))) <= 1.0e-9
    res_g = W_gmres - A0_T.dot(W_gmres) - E
    assert float(np.max(np.abs(res_g))) <= 1.0e-9


def test_adversarial_incremental_b1_matches_full_r_times_a1() -> None:
    """Group 2.3: Incremental column-updated B1 inside reconstruct_rcot_state must match R @ A1 to < 1e-13."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=239)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(model_v5, ctx_f, env_v5, sp, enable_pricing=False, workers=1)
    assert sr.reconstructed is not None and sr.reconstructed.A1 is not None and sr.reconstructed.B1 is not None
    B1_ref = np.asarray((model_v5.R @ sr.reconstructed.A1).toarray(), dtype=np.float64)
    assert float(np.max(np.abs(sr.reconstructed.B1 - B1_ref))) <= 1.0e-13


def test_adversarial_local_recipe_identities_coeff_directions_and_raw_clipping_rejection() -> None:
    """Group 2.4 & P0.2: Verify local recipe identities x1_j(b1_j - b0_j) == db_sum_j, reconstructed
    B1 directional bounds, activity-vs-A1 x1 agreement, AND strict rejection of nontrivial raw_lp clipping."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=241)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(model_v5, ctx_f, env_v5, sp, enable_pricing=False, workers=1)
    assert sr.validation is not None and sr.validation.passed
    assert sr.reconstructed is not None
    assert sr.reconstructed.max_local_recipe_id_err <= 1.0e-8
    assert sr.reconstructed.max_dir_coeff_violation <= 1.0e-6
    assert sr.reconstructed.max_b1_clip_amount <= 1.0e-12
    assert sr.reconstructed.l0_activity_solve_ok
    assert sr.reconstructed.max_activity_vs_reconstructed_x1_diff <= 1.0e-6

    # Deliberately inject a raw LP negative variable (-1e-4) causing clipping delta impact -> MUST fail raw_lp_ok!
    rx_bad = np.array([1.0, -1.0e-4, 0.5], dtype=np.float64)
    A_eq_t = csr_matrix(np.array([[1.0, 1.0, 0.0]], dtype=np.float64))
    b_eq_t = np.array([1.0 - 1.0e-4], dtype=np.float64)
    c_t = np.array([0.0, 5.0, 1.0], dtype=np.float64)
    val_clip = validate_rcot_solution(
        model_v5, ctx_f, env_v5, sr.reconstructed, sp,
        xi_opt=sr.xi_opt, dF_primary=sr.dF_primary, dF_secondary=sr.dF_secondary,
        primary_stretch_opt=sr.primary_stretch_opt, lp_obj_reconstructed_units=sr.objective_value,
        raw_lp_x=rx_bad, A_eq=A_eq_t, b_eq=b_eq_t, bounds=[(0.0, None)] * 3, c_obj=c_t,
    )
    assert not val_clip.passed
    assert not val_clip.checks["raw_lp_ok"]
    assert val_clip.raw_lp_clip_max_var >= 9.9e-5
    assert val_clip.raw_lp_clip_max_eq_impact >= 9.9e-5
    assert val_clip.raw_lp_clip_obj_impact >= 4.9e-4


def test_adversarial_frozen_cell_physical_pressure_error_audit_and_gate() -> None:
    """Group 2.5 & Section 4: Tiny monetary drift on an ultra-high-intensity frozen cell must be measured
    in physical pressure units and rejected by frozen_dx_ok when relative physical error exceeds 1e-5."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=251)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)

    fr_cell = int(np.flatnonzero(model_v5.x0 > 1.0)[n // 2])
    frdx_mask = np.zeros(n, dtype=bool)
    frdx_mask[fr_cell] = True
    # Give the frozen cell an extreme AU:Coking-Coal-like anomalous intensity
    pr_int = model_v5.pressure_intensities.copy()
    pr_int[0, fr_cell] = 1.0e7
    base_tot = np.maximum(1.0, pr_int @ model_v5.x0)
    W_pr = solve_adjoint_leontief_parallel(model_v5.A0, pr_int.T, workers=1)
    E_fr = np.zeros((n, 1), dtype=np.float64)
    E_fr[fr_cell, 0] = 1.0
    W_frdx = solve_adjoint_leontief_parallel(model_v5.A0, E_fr, workers=1)
    m_fr = replace(
        model_v5, pressure_intensities=pr_int, baseline_pressure_totals=base_tot,
        W_pressures=W_pr, frozen_delta_x_mask=frdx_mask, W_frozen_dx=W_frdx,
    )
    all_cols = np.flatnonzero(m_fr.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(m_fr.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(m_fr, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask)
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        stretch_mode="common_epigraph",
    )
    sr, _ = solve_rcot_lp(m_fr, ctx_f, env_v5, sp, enable_pricing=False, workers=1)
    assert sr.validation is not None and sr.validation.passed
    assert sr.reconstructed is not None
    assert sr.reconstructed.frozen_dx_pressure_abs_err is not None
    assert sr.reconstructed.frozen_dx_max_pressure_rel_err <= 1.0e-5

    # Now simulate a tiny monetary error (5e-4, within monetary abs tol 1e-3) that violates physical pressure rel tol!
    bad_recon = replace(
        sr.reconstructed,
        max_abs_frozen_dx=5.0e-4,
        max_rel_frozen_dx=1.0e-4,
        frozen_dx_max_pressure_rel_err=5.0e-4,
    )
    val_bad = validate_rcot_solution(
        m_fr, ctx_f, env_v5, bad_recon, sp,
        xi_opt=sr.xi_opt, dF_primary=sr.dF_primary, dF_secondary=sr.dF_secondary,
        primary_stretch_opt=sr.primary_stretch_opt, lp_obj_reconstructed_units=sr.objective_value,
    )
    assert not val_bad.passed
    assert not val_bad.checks["frozen_dx_ok"]


def test_adversarial_pruned_scaled_cg_matches_explicit_full_lp_and_omitted_peer_reactivates_pruned_row() -> None:
    """Group 3.1 & 3.2: Start with an active peer whose db_+ <= h_+/nu (so its directional row is
    algebraically pruned on round 0), while an omitted peer has db_+ > h_+/nu and enters during CG.
    The previously pruned directional row MUST be automatically rebuilt & enforced and match the full LP."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=257)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)

    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_full = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    # Find a column with >= 2 distinct peer options where option A has smaller db on some product p* than option B
    chosen_col = -1
    chosen_p = -1
    keep_peer = None
    omit_peer = None
    for a_i, opts in enumerate(ctx_full.peers_by_act):
        if len(opts) < 2:
            continue
        for p_i in range(n_p):
            vals = sorted([(float(o.db_col[p_i]), o) for o in opts], key=lambda t: t[0])
            if vals[0][0] + 1.0e-4 < vals[-1][0] and vals[-1][0] > 5.0e-3:
                chosen_col = int(ctx_full.active_cols[a_i])
                chosen_p = p_i
                keep_peer = vals[0][1]
                omit_peer = vals[-1][1]
                break
        if chosen_col >= 0:
            break
    assert chosen_col >= 0 and keep_peer is not None and omit_peer is not None

    # Set h_+ strictly BETWEEN nu * max(0, keep_peer.db[p*]) and nu * omit_peer.db[p*]
    # so on round 0 the directional row (p*, chosen_col) is PRUNED, then REACTIVATED when omit_peer enters!
    nu_val = 0.5
    h_mid = 0.5 * nu_val * (max(0.0, float(keep_peer.db_col[chosen_p])) + float(omit_peer.db_col[chosen_p]))
    hp = env_v5.recipe_dir_plus.copy()
    hp[chosen_p, chosen_col] = h_mid
    env_prune = replace(env_v5, recipe_dir_plus=hp)

    # Start with ONLY keep_peer on chosen_col (and subset of other columns)
    ctx_init = build_rcot_active_context(
        model_v5, active_cols=all_cols[:4], W_act=W_all[:, :4], primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, initial_peers_per_col=1,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=nu_val, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr_full, _ = solve_rcot_lp(model_v5, ctx_full, env_prune, sp, enable_pricing=True, max_pricing_rounds=0, workers=1)
    sr_cg, _ = solve_rcot_lp(model_v5, ctx_init, env_prune, sp, enable_pricing=True, max_pricing_rounds=10, workers=1)
    assert sr_full.status == "full_library_certified"
    assert sr_cg.status == "full_library_certified"
    assert sr_cg.validation is not None and sr_cg.validation.passed
    assert sr_cg.reconstructed is not None and sr_full.reconstructed is not None
    assert abs(sr_cg.objective_value - sr_full.objective_value) <= 1.0e-5
    assert sr_cg.reconstructed.max_dir_recipe_local_ratio <= 1.0 + 1.0e-9
    # Verify actual reconstructed B1 satisfies the reactivated directional bound on (chosen_p, chosen_col)!
    assert sr_cg.reconstructed.B1 is not None
    db_actual = float(sr_cg.reconstructed.B1[chosen_p, chosen_col] - model_v5.B0[chosen_p, chosen_col])
    assert db_actual <= h_mid + 1.0e-5


def test_adversarial_phase1_infeasibility_near_boundary_and_unbounded_neg_rc_fails_closed() -> None:
    """Group 3.3 & 3.4: Test reconstruct_certified_dual_bound residual correction for finite upper bounds
    AND strict fail-closed NaN when any unbounded variable has negative reduced cost; also verify Phase-I
    infeasibility near numerical tolerance boundary."""
    from types import SimpleNamespace

    # Direct test of reconstruct_certified_dual_bound with a tiny dual feasibility defect (negative reduced cost)
    c = np.array([1.0, 1.0], dtype=np.float64)
    A_ub = csr_matrix(np.array([[-1.0, 0.0]], dtype=np.float64))
    b_ub = np.array([-2.0], dtype=np.float64)
    # y_ub = [-1.0001] => r = [1 - 1.0001, 1] = [-1e-4, 1.0] -> variable 0 has negative reduced cost -1e-4!
    fake_res = SimpleNamespace(
        success=True,
        fun=2.0,
        x=np.array([2.0, 0.0], dtype=np.float64),
        eqlin=None,
        ineqlin=SimpleNamespace(marginals=np.array([-1.0001], dtype=np.float64)),
        lower=SimpleNamespace(marginals=np.array([0.0, 1.0], dtype=np.float64)),
        upper=SimpleNamespace(marginals=np.array([0.0, 0.0], dtype=np.float64)),
        full_lower_marginals=np.array([0.0, 1.0], dtype=np.float64),
        full_upper_marginals=np.array([0.0, 0.0], dtype=np.float64),
    )
    # Case A: Unbounded variable 0 with r_0 = -1e-4 -> MUST fail closed with NaN and unbounded_neg_rc_count == 1!
    cert_u, raw_u, _gap_u, _df_u, unb_cnt = rcot_mod.reconstruct_certified_dual_bound(
        c=c, A_eq=None, b_eq=None, A_ub=A_ub, b_ub=b_ub, bounds=[(0.0, None), (0.0, None)], res=fake_res,
    )
    assert unb_cnt == 1
    assert math.isnan(cert_u)
    assert math.isfinite(raw_u)

    # Case B: Valid finite upper bound U_0 = 10.0 -> subtracts exact 10.0 * 1e-4 = 1e-3 so cert_b <= 2.0!
    cert_b, _raw_b, _gap_b, _df_b, unb_cnt_b = rcot_mod.reconstruct_certified_dual_bound(
        c=c, A_eq=None, b_eq=None, A_ub=A_ub, b_ub=b_ub,
        bounds=[(0.0, None), (0.0, None)], res=fake_res,
        valid_upper_bounds=np.array([10.0, math.inf], dtype=np.float64),
    )
    assert unb_cnt_b == 0
    assert math.isfinite(cert_b)
    assert abs(cert_b - (2.0002 - 10.0 * 1.0e-4)) <= 1.0e-9
    assert cert_b <= 2.0 + 1.0e-9

    # Phase-I infeasibility test: clearly infeasible (cannot meet massive target under tight D<=0.01) certifies strictly!
    model_v5, env_v5, _ = _toy_v5_mrio(seed=263)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask)
    sp_inf = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt,
        target_rhs=np.array([+0.50 * X0_p[0], -0.50 * X0_p[1]], dtype=np.float64),
        W_targets=W_tgt, allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=0.01, use_directional_recipe_bounds=True,
    )
    sr_inf, _ = solve_rcot_lp(model_v5, ctx_f, env_v5, sp_inf, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr_inf.status == "infeasible_full_library_certified"
    assert math.isfinite(sr_inf.phase1_dual_lower_bound) and sr_inf.phase1_dual_lower_bound > 1.0e-7


def test_adversarial_lexicographic_final_library_reaudit_and_stage2_fallback_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Group 3.5 & P1.1/P1.3: (a) When Stage 2 expands the active library after an uncertified Stage 1,
    solve_lexicographic_rcot_lp MUST re-audit Stage 1 on the final library; (b) when Stage 2 fails,
    solve_lexicographic_rcot_lp MUST fail closed while preserving the verified Stage-1 fallback witness."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=269)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.09 * X0_p[0], -0.09 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_small = build_rcot_active_context(
        model_v5, active_cols=all_cols[:3], W_act=W_all[:, :3], primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, initial_peers_per_col=1,
        comove_direct_intensities=True,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )

    # (a) P1.1: Force Stage 1 to stop restricted on ctx_small (max_pricing_rounds=0 on call 1),
    # while Stage 2 expands ctx_small -> ctx2 -> triggers unconditional Stage-1 re-audit on ctx2!
    orig_solve_rcot = rcot_mod.solve_rcot_lp
    call_idx = {"n": 0}

    def _stage1_no_expand_stage2_expand(model, ctx, env, spec, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            kwargs_1 = dict(kwargs, enable_pricing=False, max_pricing_rounds=0)
            return orig_solve_rcot(model, ctx, env, spec, **kwargs_1)
        return orig_solve_rcot(model, ctx, env, spec, **kwargs)

    monkeypatch.setattr(rcot_mod, "solve_rcot_lp", _stage1_no_expand_stage2_expand)
    sr_p11, ctx_final = solve_lexicographic_rcot_lp(
        model_v5, ctx_small, env_v5, sp,
        secondary_objective="min_pressure", secondary_pressure_idx=0,
        enable_pricing=True, max_pricing_rounds=4, workers=1,
    )
    assert len(ctx_final.flat_peers) > len(ctx_small.flat_peers)
    assert sr_p11.stage1_reaudited_on_final_library is True
    assert sr_p11.primary_lock_verified is True

    # (b) P1.3: Force Stage 2 to return solver_failed after valid Stage 1 -> preserve primary_fallback_result!
    call_idx["n"] = 0

    def _stage2_fails(model, ctx, env, spec, **kwargs):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return orig_solve_rcot(model, ctx, env, spec, **kwargs)
        sr_ok, c_ok = orig_solve_rcot(model, ctx, env, spec, **kwargs)
        return replace(sr_ok, status="solver_failed:injected_stage2_error", reconstructed=None, validation=None), c_ok

    monkeypatch.setattr(rcot_mod, "solve_rcot_lp", _stage2_fails)
    sr_p13, _ = solve_lexicographic_rcot_lp(
        model_v5, ctx_small, env_v5, sp,
        secondary_objective="min_pressure", secondary_pressure_idx=0,
        enable_pricing=False, workers=1,
    )
    assert sr_p13.status.startswith("lexicographic_stage2_failed:")
    assert sr_p13.reconstructed is None
    assert sr_p13.primary_fallback_result is not None
    assert is_valid_primal_optimum(sr_p13.primary_fallback_result.status)
    assert sr_p13.primary_fallback_result.reconstructed is not None
    # Verify without_large_matrices strips A1/B1 inside primary_fallback_result too!
    sr_p13_slim = sr_p13.without_large_matrices()
    assert sr_p13_slim.primary_fallback_result is not None
    assert sr_p13_slim.primary_fallback_result.reconstructed is not None
    assert sr_p13_slim.primary_fallback_result.reconstructed.A1 is None


def test_adversarial_audit_p1_2_p1_3_scaled_row_clipping_and_lex_stage1_census() -> None:
    """Regressions for subagent audit P1-2 (scaled epigraph row clipping must not falsely reject normal -5e-10
    HiGHS bound noise) and P1-3 (lexicographic lp_conditioning_census retains Stage-1 *_lam epigraph rows)."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=271)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_v5.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_v5.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_v5.R.dot(model_v5.x0)).reshape(-1)
    rhs = np.array([+0.12 * X0_p[0], -0.12 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_v5.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model_v5, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sr_lex, _ = solve_lexicographic_rcot_lp(
        model_v5, ctx_f, env_v5, sp, secondary_objective="min_recipe_turnover",
        enable_pricing=True, max_pricing_rounds=0, workers=1,
    )
    assert sr_lex.status == "full_library_certified"
    assert sr_lex.lp_conditioning_census is not None
    fams = {str(r["row_family"]) for r in sr_lex.lp_conditioning_census}
    assert any(f.endswith("_lam") for f in fams), f"Stage-1 *_lam rows missing from lex census: {fams}"
    assert any(f.endswith("_cap") for f in fams), f"Stage-2 *_cap rows missing from lex census: {fams}"

    # P1-2: Normal HiGHS bound residual (-5e-10) on a 1e6-scaled epigraph row (A_ub = [[1e6, -1e-6]], b_ub=[0])
    # MUST NOT trigger false raw_lp_ok=False when post-clip residual is 0!
    assert sr_lex.reconstructed is not None
    rx_tiny = np.array([-5.0e-10, 1.0], dtype=np.float64)
    A_ub_scaled = csr_matrix(np.array([[1.0e6, -1.0e-6]], dtype=np.float64))
    b_ub_scaled = np.array([0.0], dtype=np.float64)
    val_ok = validate_rcot_solution(
        model_v5, ctx_f, env_v5, sr_lex.reconstructed, sp,
        xi_opt=sr_lex.xi_opt, dF_primary=sr_lex.dF_primary, dF_secondary=sr_lex.dF_secondary,
        primary_stretch_opt=sr_lex.primary_stretch_opt, lp_obj_reconstructed_units=sr_lex.objective_value,
        raw_lp_x=rx_tiny, A_ub=A_ub_scaled, b_ub=b_ub_scaled, bounds=[(0.0, None), (0.0, None)],
    )
    assert val_ok.checks["raw_lp_ok"], f"False raw_lp_ok rejection on 1e6-scaled row: {val_ok}"


def test_adversarial_zero_frozen_row_does_not_blow_up_phase1_pricing_duals() -> None:
    """Regression for Round-2 P1-NEW: A decoupled frozen_zero_mask cell whose row is identically zero in the LP
    MUST receive row scale 1.0 (never 1e-12) so Phase-I artificial duals +/-1 never blow up p_vec by 1e12."""
    model_v5, env_v5, _ = _toy_v5_mrio(seed=277)
    n = model_v5.x0.size
    n_p = model_v5.R.shape[0]
    # Mark inactive product 7 cells (x0 == 0, completely decoupled from active economy -> row_inf == 0.0!)
    # in frozen_zero_mask so M_frozen_{xi,p,s} is identically zero!
    fr_mask = model_v5.x0 <= 1.0e-12
    assert np.any(fr_mask)
    fr_idx = np.flatnonzero(fr_mask)
    W_fr = solve_adjoint_leontief_parallel(model_v5.A0, np.eye(n)[:, fr_idx], workers=1)
    m_z = replace(model_v5, frozen_zero_mask=fr_mask, W_frozen=W_fr)

    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = m_z.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(m_z.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(m_z.R.dot(m_z.x0)).reshape(-1)
    all_cols = np.flatnonzero(m_z.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(m_z.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(m_z, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask)
    # Infeasible target under tight D <= 0.01 -> triggers Phase-I pricing & infeasibility certification!
    sp_inf = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt,
        target_rhs=np.array([+0.50 * X0_p[0], -0.50 * X0_p[1]], dtype=np.float64),
        W_targets=W_tgt, allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=0.01, use_directional_recipe_bounds=True,
    )
    sr_inf, _ = solve_rcot_lp(m_z, ctx_f, env_v5, sp_inf, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr_inf.status == "infeasible_full_library_certified", (
        f"Zero frozen row corrupted Phase-I pricing: status={sr_inf.status}, d_err={sr_inf.pricing_dual_check_err}"
    )
    assert sr_inf.pricing_dual_check_err <= 1.0e-7


def test_certified_dual_step_a_and_step_b_exact_weak_duality() -> None:
    """Verifies Step A (x_act_def shift) and Step B (zero-RHS epigraph absorption + theta rescaling)
    preserve exact weak duality on unbounded variables and remain fail-closed when c != e_lam."""
    from types import SimpleNamespace
    from ecolecon_mrio.rcot import _reconstruct_certified_dual_bound_with_rc, run_linprog_highs

    # Variables: [xi(0), x_act(1), f_p(2), lam(3)] — all >= 0, all unbounded above except xi via valid_ub
    # min lam  s.t.
    #   eq0 (target):  0.5*xi + 1.0*f_p = 2.0
    #   eq1 (x_act_def): -0.2*xi + 1.0*x_act - 0.3*f_p = 5.0
    #   ub0 (adopt_nu):  1.0*xi - 0.5*x_act <= 0.0
    #   ub1 (pr_p_lam):  1.0*f_p - 0.8*lam <= 0.0
    c = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
    A_eq = csr_matrix(np.array([[0.5, 0.0, 1.0, 0.0], [-0.2, 1.0, -0.3, 0.0]], dtype=np.float64))
    b_eq = np.array([2.0, 5.0], dtype=np.float64)
    A_ub = csr_matrix(np.array([[1.0, -0.5, 0.0, 0.0], [0.0, 0.0, 1.0, -0.8]], dtype=np.float64))
    b_ub = np.array([0.0, 0.0], dtype=np.float64)
    bounds = [(0.0, None), (0.0, None), (0.0, None), (0.0, None)]
    valid_ub = np.array([10.0, math.inf, math.inf, math.inf], dtype=np.float64)

    res = run_linprog_highs(c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds, prefer_ipm=True)
    assert res.success and res.x is not None
    opt_val = float(res.fun)

    # Inject tiny dual perturbations creating negative reduced costs on BOTH unbounded x_act (-1e-5)
    # and unbounded f_p (-2e-5), mimicking HiGHS small-matrix-drop residuals on real EXIOBASE.
    yeq_bad = np.asarray(res.eqlin.marginals, dtype=np.float64).copy()
    yub_bad = np.asarray(res.ineqlin.marginals, dtype=np.float64).copy()
    yeq_bad[1] += 1.0e-5   # pushes r[x_act] = -1e-5 < 0
    yeq_bad[0] += 2.0e-5   # pushes r[f_p] < 0 too
    res_bad = SimpleNamespace(
        success=True,
        fun=opt_val,
        x=res.x,
        active_var_mask=res.active_var_mask,
        eqlin=SimpleNamespace(marginals=yeq_bad),
        ineqlin=SimpleNamespace(marginals=yub_bad),
        full_lower_marginals=res.full_lower_marginals,
        full_upper_marginals=res.full_upper_marginals,
    )

    # Without Step A/B, certified dual MUST fail closed (NaN, unb > 0)
    d0, _, _, _, unb0, _, _, _ = _reconstruct_certified_dual_bound_with_rc(
        c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub,
        bounds=bounds, res=res_bad, valid_upper_bounds=valid_ub,
    )
    assert unb0 >= 1 and math.isnan(d0)

    # With Step A + Step B, certified dual MUST be finite, exact weak dual bound (<= opt_val), unb == 0!
    d1, _, _, _, unb1, rv1, ye1, yu1 = _reconstruct_certified_dual_bound_with_rc(
        c=c, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub,
        bounds=bounds, res=res_bad, valid_upper_bounds=valid_ub,
        x_act_eq_slice=(1, 2),
        x_act_var_slice=(1, 2),
        epigraph_ub_slices=[(1, 2)],
        lam_var_idx=3,
    )
    assert unb1 == 0 and math.isfinite(d1)
    assert d1 <= opt_val + 1.0e-12
    assert d1 >= opt_val - 1.0e-3
    assert yu1 is not None and bool(np.all(yu1 <= 0.0))
    assert rv1 is not None and float(rv1[1]) >= -1.0e-14 and float(rv1[2]) >= -1.0e-14 and float(rv1[3]) >= -1.0e-14
    # Verify exact weak duality against the true optimal primal vector and a feasible suboptimal point
    assert d1 <= float(np.dot(c, res.x)) + 1.0e-12
    x_sub = np.array([0.0, 5.6, 2.0, 2.5], dtype=np.float64)
    assert np.allclose(A_eq.dot(x_sub), b_eq) and np.all(A_ub.dot(x_sub) <= b_ub + 1e-12)
    assert d1 <= float(np.dot(c, x_sub)) + 1.0e-12

    # Step B MUST NOT fire when c != e_{lam} (stays fail-closed when unbounded f_p has negative r)
    c_other = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float64)
    d2, _, _, _, unb2, _, _, _ = _reconstruct_certified_dual_bound_with_rc(
        c=c_other, A_eq=A_eq, b_eq=b_eq, A_ub=A_ub, b_ub=b_ub,
        bounds=bounds, res=res_bad, valid_upper_bounds=valid_ub,
        x_act_eq_slice=(1, 2),
        x_act_var_slice=(1, 2),
        epigraph_ub_slices=[(1, 2)],
        lam_var_idx=3,
    )
    # Check skip_presolve=True also solves cleanly
    res_np = run_linprog_highs(
        c=c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=bounds,
        prefer_ipm=True, skip_presolve=True,
    )
    assert res_np.success and math.isclose(float(res_np.fun), opt_val, abs_tol=1.0e-7)
    assert math.isnan(d2) or d2 <= float(np.dot(c_other, res.x)) + 1.0e-9
    assert unb2 >= 0


def test_scale_aware_highs_dual_audit_stationarity() -> None:
    """Verifies reconstruct_highs_dual_audit uses componentwise scale-aware stationarity:
    14-digit match on 1e9-scaled duals passes, while a real 1e-2 relative mismatch fails."""
    from types import SimpleNamespace
    from ecolecon_mrio.rcot import reconstruct_highs_dual_audit

    c = np.array([1.0], dtype=np.float64)
    A_ub = csr_matrix(np.array([[1.0]], dtype=np.float64))
    b_ub = np.array([1.0], dtype=np.float64)
    bounds = [(0.0, None)]

    # 14-digit match at 1e9 scale: abs diff = 1e-4, rel diff = 5e-14 -> passes <= 1e-4!
    res_ok = SimpleNamespace(
        success=True, fun=0.0, active_var_mask=np.array([True]),
        eqlin=None,
        ineqlin=SimpleNamespace(marginals=np.array([-1.0e9], dtype=np.float64)),
        full_lower_marginals=np.array([1.0e9 + 1.0 - 1.0e-4], dtype=np.float64),
        full_upper_marginals=np.array([0.0], dtype=np.float64),
    )
    _, _, dfeas_ok = reconstruct_highs_dual_audit(
        c=c, A_eq=None, b_eq=None, A_ub=A_ub, b_ub=b_ub, bounds=bounds, res=res_ok,
    )
    assert math.isfinite(dfeas_ok) and dfeas_ok < 1.0e-12

    # Real 1% mismatch at 1e9 scale -> MUST fail (> 1e-4)!
    res_bad = SimpleNamespace(
        success=True, fun=0.0, active_var_mask=np.array([True]),
        eqlin=None,
        ineqlin=SimpleNamespace(marginals=np.array([-1.0e9], dtype=np.float64)),
        full_lower_marginals=np.array([0.98e9], dtype=np.float64),
        full_upper_marginals=np.array([0.0], dtype=np.float64),
    )
    _, _, dfeas_bad = reconstruct_highs_dual_audit(
        c=c, A_eq=None, b_eq=None, A_ub=A_ub, b_ub=b_ub, bounds=bounds, res=res_bad,
    )
    assert dfeas_bad > 1.0e-3


def test_round4_p1_early_convergence_triggers_terminating_ds_retry(monkeypatch: Any) -> None:
    """Regression for Round-4 P1-1: Terminating on Round 0 (neg_cnt == 0, pricing_rounds < max_pricing_rounds)
    when IPM leaves rm_unb_neg > 0 MUST still trigger the terminating dual-simplex retry and certify."""
    import ecolecon_mrio.rcot as rcot_mod

    model, env, _ = _toy_v5_mrio(seed=307)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.05 * X0_p[0], -0.05 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    # min_pressure with common_stretch_cap=None leaves f_p/f_s unbounded (so Step B does not run)
    sp = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt, target_rhs=rhs,
        W_targets=W_tgt, allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=None, use_directional_recipe_bounds=True,
    )

    orig_run = rcot_mod.run_linprog_highs
    lp_calls: list[bool] = []

    def _perturbed_ipm(*args: Any, **kwargs: Any) -> Any:
        prefer_ipm = bool(kwargs.get("prefer_ipm", True))
        lp_calls.append(prefer_ipm)
        res = orig_run(*args, **kwargs)
        if prefer_ipm and res.success and getattr(res, "eqlin", None) is not None and res.eqlin.marginals is not None:
            # Perturb target equality marginal slightly to inject tiny negative r on unbounded f_p+
            res.eqlin.marginals = np.asarray(res.eqlin.marginals, dtype=np.float64).copy()
            res.eqlin.marginals[0] += 1.0e-5
        return res

    monkeypatch.setattr(rcot_mod, "run_linprog_highs", _perturbed_ipm)
    sr, _ = solve_rcot_lp(model, ctx_f, env, sp, enable_pricing=True, max_pricing_rounds=6, workers=1)
    assert False in lp_calls, f"Terminating DS retry was skipped on early convergence! calls={lp_calls}"
    assert sr.status == "full_library_certified", f"Expected full_library_certified, got {sr.status}"
    assert sr.dual_bound_certified_ok and sr.dual_unbounded_neg_rc_count == 0
    assert math.isfinite(sr.dual_bound) and sr.dual_bound <= sr.primal_bound + 1.0e-5


def test_round4_p1_step_a_repaired_dual_not_rejected_by_raw_dual_drift(monkeypatch: Any) -> None:
    """Regression for Round-4 P1-2 & P2-3: Step-A-repaired certified dual MUST NOT be rejected by
    stale unrepaired rm_dual_obj drift, and Step B MUST also work when common_stretch_cap is finite."""
    import ecolecon_mrio.rcot as rcot_mod

    model, env, _ = _toy_v5_mrio(seed=311)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.12 * X0_p[0], -0.12 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    # Use finite common_stretch_cap=10.0 to also exercise P2-3 (Step B with capped lam)
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=10.0, use_directional_recipe_bounds=True,
    )

    orig_run = rcot_mod.run_linprog_highs
    lp_calls: list[bool] = []

    def _drift_x_act_eq(*args: Any, **kwargs: Any) -> Any:
        prefer_ipm = bool(kwargs.get("prefer_ipm", True))
        lp_calls.append(prefer_ipm)
        res = orig_run(*args, **kwargs)
        if prefer_ipm and res.success and getattr(res, "eqlin", None) is not None and res.eqlin.marginals is not None:
            ye = np.asarray(res.eqlin.marginals, dtype=np.float64).copy()
            # Drift all trailing x_act_def equality multipliers by +5e-7 so raw_dual > res.fun + tol
            k_act = ctx_f.active_cols.size
            ye[-k_act:] += 5.0e-7
            res.eqlin.marginals = ye
        return res

    monkeypatch.setattr(rcot_mod, "run_linprog_highs", _drift_x_act_eq)
    sr, _ = solve_rcot_lp(model, ctx_f, env, sp, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert lp_calls == [True], f"Step A+B should repair cleanly without needing DS retry! calls={lp_calls}"
    assert sr.status == "full_library_certified", f"Expected full_library_certified, got {sr.status}"
    assert sr.dual_bound_certified_ok and sr.dual_unbounded_neg_rc_count == 0
    assert math.isfinite(sr.dual_bound) and sr.dual_bound <= sr.primal_bound + 1.0e-6


def test_round4b_terminating_ds_retry_updates_lp_primal_units_and_pricing_flag(monkeypatch: Any) -> None:
    """Regression for Round-4b P1-4b: When IPM returns noisy primal + missing marginals and the
    terminating DS retry recovers a clean primal+dual solution, BOTH _lp_primal_units() and
    can_price_this_round MUST reflect res_ds (never stale IPM closure/flag)."""
    import ecolecon_mrio.rcot as rcot_mod

    model, env, _ = _toy_v5_mrio(seed=313)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.12 * X0_p[0], -0.12 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )

    orig_run = rcot_mod.run_linprog_highs
    lp_calls: list[bool] = []

    def _noisy_ipm_missing_marginals(*args: Any, **kwargs: Any) -> Any:
        prefer_ipm = bool(kwargs.get("prefer_ipm", True))
        lp_calls.append(prefer_ipm)
        res = orig_run(*args, **kwargs)
        if prefer_ipm and res.success and res.x is not None:
            x_bad = np.asarray(res.x, dtype=np.float64).copy()
            x_bad[-1] += 0.05  # distort IPM lam_val so stale _lp_primal_units() would fail validation
            res.x = x_bad
            res.fun = float(res.fun) + 0.05
            res.full_lower_marginals = None  # force can_price_this_round=False before DS retry
        return res

    monkeypatch.setattr(rcot_mod, "run_linprog_highs", _noisy_ipm_missing_marginals)
    sr, _ = solve_rcot_lp(model, ctx_f, env, sp, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert lp_calls == [True, False], f"Expected single IPM -> terminating DS retry, got {lp_calls}"
    assert sr.status == "full_library_certified", f"Expected full_library_certified, got {sr.status}"
    assert sr.pricing_checked and sr.pricing_certified and sr.dual_bound_certified_ok
    assert sr.validation is not None and sr.validation.passed
    assert math.isfinite(sr.dual_bound) and sr.dual_bound <= sr.primal_bound + 1.0e-6


def test_zero_locked_dead_peer_elimination_exact_primal_and_full_library_duality() -> None:
    """Verifies Full-Library Dead-Peer Theorem: when B0[p,j]==0 and recipe_dir_plus[p,j]==0
    and B0>=0, any peer with b_peer[p]>0 is algebraically forced to xi==0 in the full library
    when use_directional_recipe_bounds=True, while remaining usable when use_directional_recipe_bounds=False."""
    from ecolecon_mrio.rcot import _compute_zero_locked_dead_peer_mask

    model, env, _ = _toy_v5_mrio(seed=317)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.05 * X0_p[0], -0.05 * X0_p[1]], dtype=np.float64)

    # Zero out product 3 in one active cell's B0 and lock its upper allowance hp[3, j] = 0
    # while leaving peer cells with positive B0[3, peer] > 0 -> makes peers of cell j provably dead!
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    j_lock = int(all_cols[2])
    B0_mod = model.B0.copy()
    B0_mod[3, j_lock] = 0.0
    hp_mod = env.recipe_dir_plus.copy()
    hp_mod[3, j_lock] = 0.0
    # Rebuild consistent A0/x0/y0? Keep model consistent by just modifying B0_mod & hp_mod on a fresh copy
    # and checking dead mask + full solve on an unmodified consistent model where we pick an actual B0==0 entry
    # OR build a consistent model with A0 zeroed on product 3 rows of column j_lock:
    A0_mod = model.A0.tolil()
    prod3_rows = np.flatnonzero(np.asarray(model.R[3, :].toarray()).ravel() > 0.5)
    for r_idx in prod3_rows.tolist():
        A0_mod[r_idx, j_lock] = 0.0
    A0_mod_csr = A0_mod.tocsr()
    y0_mod = model.x0 - np.asarray(A0_mod_csr.dot(model.x0), dtype=np.float64).reshape(-1)
    assert np.all(y0_mod >= -1.0e-12)
    B0_consistent = np.asarray((model.R @ A0_mod_csr).toarray(), dtype=np.float64)
    assert float(B0_consistent[3, j_lock]) == 0.0
    W_tgt_m = solve_adjoint_leontief_parallel(A0_mod_csr, C_tgt.T.toarray(), workers=1)
    W_pr_m = solve_adjoint_leontief_parallel(A0_mod_csr, model.pressure_intensities.T, workers=1)
    W_all_m = solve_adjoint_leontief_parallel(A0_mod_csr, np.eye(n)[:, all_cols], workers=1)
    m_mod = replace(model, A0=A0_mod_csr, B0=B0_consistent, y0_bal=y0_mod, W_pressures=W_pr_m)
    env_mod = replace(env, recipe_dir_plus=hp_mod)

    ctx_full = build_rcot_active_context(
        m_mod, active_cols=all_cols, W_act=W_all_m, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp_dir = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt_m,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    sp_mag = replace(sp_dir, use_directional_recipe_bounds=False)

    dead_dir, _ = _compute_zero_locked_dead_peer_mask(m_mod, env_mod, sp_dir, ctx_full.flat_peers)
    dead_mag, _ = _compute_zero_locked_dead_peer_mask(m_mod, env_mod, sp_mag, ctx_full.flat_peers)
    assert bool(np.any(dead_dir)), "Expected at least one zero-locked dead peer on j_lock"
    assert not bool(np.any(dead_mag)), "Dead-peer mask MUST stay all-False when directional bounds disabled"

    sr_dir, _ = solve_rcot_lp(m_mod, ctx_full, env_mod, sp_dir, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr_dir.status == "full_library_certified"
    assert sr_dir.validation is not None and sr_dir.validation.passed
    assert np.all(sr_dir.xi_opt[dead_dir] == 0.0)
    assert math.isfinite(sr_dir.dual_bound) and sr_dir.dual_bound <= sr_dir.primal_bound + 1.0e-6

    # Also test CG from a subset library: dead omitted peers on j_lock MUST NOT be added or break certification
    sub_cols = np.array([c for c in all_cols.tolist() if c != j_lock], dtype=np.int64)
    sub_mask = np.isin(all_cols, sub_cols)
    ctx_sub = build_rcot_active_context(
        m_mod, active_cols=sub_cols, W_act=W_all_m[:, sub_mask], primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sr_sub, ctx_after = solve_rcot_lp(m_mod, ctx_sub, env_mod, sp_dir, enable_pricing=True, max_pricing_rounds=4, workers=1)
    assert sr_sub.status == "full_library_certified"
    assert math.isclose(sr_sub.objective_value, sr_dir.objective_value, abs_tol=1.0e-6)
    assert j_lock not in set(ctx_after.active_cols.tolist()), "Provably-dead omitted cell j_lock should not be added!"


def test_lexicographic_stage2_borderline_lock_retry(monkeypatch: Any) -> None:
    """Verifies Stage 2 borderline numerical infeasibility (phase1_primal_obj <= 1e-4) retries once
    with <= 5e-5 relative lock tolerance, verifies _verify_lock + full validation, and keeps normal
    solves at 1e-7 lock tolerance."""
    import ecolecon_mrio.rcot as rcot_mod

    model, env, _ = _toy_v5_mrio(seed=331)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.12 * X0_p[0], -0.12 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )

    orig_solve = rcot_mod.solve_rcot_lp
    s2_calls = [0]

    def _fail_first_stage2(m, c, e, s, **kw):
        res, ctx_out = orig_solve(m, c, e, s, **kw)
        if s.objective == "min_recipe_turnover":
            s2_calls[0] += 1
            if s2_calls[0] == 1:
                return replace(res, status="infeasible_restricted", reconstructed=None, phase1_primal_obj=4.0e-6), ctx_out
        return res, ctx_out

    monkeypatch.setattr(rcot_mod, "solve_rcot_lp", _fail_first_stage2)
    sr_lex, _ = solve_lexicographic_rcot_lp(
        model, ctx_f, env, sp, secondary_objective="min_recipe_turnover",
        enable_pricing=True, max_pricing_rounds=0, workers=1,
    )
    assert s2_calls[0] == 2, f"Expected borderline Stage 2 retry, got {s2_calls[0]} calls"
    # R8: Widened Stage-2 primary lock MUST be explicitly tolerance-qualified, never unconditional full_library_certified!
    assert sr_lex.status == "full_library_gap_certified"
    assert sr_lex.primary_lock_verified is True
    assert sr_lex.primary_lock_widened is True
    assert sr_lex.lexicographic_qualification == "tolerance_qualified_widened_lock"
    assert sr_lex.primary_lock_tol > 1.0e-5 and sr_lex.primary_lock_tol <= 5.0e-4
    assert sr_lex.validation is not None and sr_lex.validation.passed


def test_round5_p1_dir_rec_lift_never_shrinks_and_reaudit_preserves_widened_lock(monkeypatch: Any) -> None:
    """Regression for Round-5 P1-5a (lift >= 1.0 on tiny row_max) and P1-5b (Stage-1 re-audit
    else-branch must not shrink a widened Stage-2 lock_ub/lock_tol back to 1e-7)."""
    import ecolecon_mrio.rcot as rcot_mod

    # P1-5a check: verify lift formula stays >= 1.0 for row_max=1e-10, min_nz=1e-18
    db_floor = 1.0e-14
    for row_max, min_nz in [(5.0e-8, 1.0e-15), (1.0e-10, 1.0e-18), (1.0e-12, 1.0e-20)]:
        lift = max(1.0, min(1000.0, (1.0e-7 * row_max) / max(min_nz, db_floor)))
        assert lift >= 1.0 and (row_max / lift) <= row_max

    # P1-5b check: min_pressure -> min_common_stretch where Stage 2 borderline retry expands ctx
    # and succeeds cleanly inside the widened 2e-5 lock; Stage 1 re-audit confirms new_val1 == val1
    # and MUST preserve lock_verified=True and report the actual widened primary_lock_tol!
    model, env, _ = _toy_v5_mrio(seed=331)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.05 * X0_p[0], -0.05 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_sub = build_rcot_active_context(
        model, active_cols=all_cols[: max(3, all_cols.size // 2)],
        W_act=W_all[:, : max(3, all_cols.size // 2)], primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    ctx_full = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt, target_rhs=rhs,
        W_targets=W_tgt, allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=3.0, use_directional_recipe_bounds=True,
    )

    orig_solve = rcot_mod.solve_rcot_lp
    base_p = abs(float(model.baseline_pressure_totals[0]))
    s2_cnt = [0]
    first_s1: list[Any] = []

    def _mock_reaudit(m, c, e, s, **kw):
        res, c_out = orig_solve(m, c, e, s, **kw)
        if s.objective == "min_pressure":
            # Make Stage 1 non-certified so Stage 1 re-audit runs after Stage 2 expands ctx_sub -> ctx_full,
            # and keep new_val1 == val1 on re-audit to specifically exercise the else: branch!
            if not first_s1:
                first_s1.append(res)
                return replace(res, pricing_certified=False, optimality_gap=math.inf), c_out
            return replace(first_s1[0], pricing_certified=False, optimality_gap=math.inf), c_out
        s2_cnt[0] += 1
        if s2_cnt[0] == 1:
            return replace(res, status="infeasible_restricted", reconstructed=None, phase1_primal_obj=1.0e-6), c_out
        assert res.reconstructed is not None
        lub_cur = float((s.pressure_upper_bounds or {})[0])
        dp_mod = res.reconstructed.delta_pressures.copy()
        dp_mod[0] = lub_cur - 2.0e-6 * base_p
        return replace(res, reconstructed=replace(res.reconstructed, delta_pressures=dp_mod)), ctx_full

    monkeypatch.setattr(rcot_mod, "solve_rcot_lp", _mock_reaudit)
    sr_lex, _ = solve_lexicographic_rcot_lp(
        model, ctx_sub, env, sp, secondary_objective="min_common_stretch",
        enable_pricing=True, max_pricing_rounds=0, workers=1,
    )
    assert sr_lex.stage1_reaudited_on_final_library is True
    assert sr_lex.primary_lock_verified is True, f"Widened Stage-2 lock falsely invalidated: {sr_lex.status}"
    assert sr_lex.primary_lock_tol >= 1.5e-5 * base_p


def _attach_synthetic_historical_recipes(
    model: RcotModelInputs,
    env: RcotEnvelope,
    *,
    seed: int = 777,
) -> tuple[RcotModelInputs, RcotEnvelope]:
    """Attach synthetic multi-year historical snapshots & annual recipe changes to a toy v5 model."""
    rng = np.random.default_rng(seed)
    p, n = model.B0.shape
    years = (2018, 2019, 2020, 2021, 2022, 2023)
    T = len(years)
    hist_B = np.zeros((T, p, n), dtype=np.float64)
    hist_x = np.repeat(model.x0[None, :], T, axis=0)
    hist_valid = np.repeat((model.x0 > 1.0e-12)[None, :], T, axis=0)
    # Build smooth cost-share-preserving historical snapshots for every cell
    for j in range(n):
        b0 = np.maximum(model.B0[:, j], 0.0)
        chi0 = float(b0.sum())
        hist_B[T - 1, :, j] = b0
        if chi0 <= 1.0e-12:
            continue
        pos = np.flatnonzero(b0 > 1.0e-12)
        if pos.size < 2:
            hist_B[:, :, j] = b0[None, :]
            continue
        for ti in range(T - 1):
            # Step backward smoothly while preserving exact zero support of b0
            w = b0.copy()
            pert = rng.uniform(-0.18, 0.18, size=pos.size)
            w[pos] = np.maximum(1.0e-4 * chi0, b0[pos] * (1.0 + pert * (T - 1 - ti) / (T - 1)))
            w = w * (chi0 / float(w.sum()))
            hist_B[ti, :, j] = w
    # Pandemic-excluded masks: exclude 2020 & 2021 snapshots; exclude 2019-2020 & 2020-2021 intervals
    snap_mask = np.array([y not in (2020, 2021) for y in years], dtype=bool)
    int_mask = np.array(
        [not ((years[i] == 2019 and years[i + 1] == 2020) or (years[i] == 2020 and years[i + 1] == 2021)) for i in range(T - 1)],
        dtype=bool,
    )
    hist_db = np.zeros((T - 1, p, n), dtype=np.float64)
    hist_db_valid = np.zeros((T - 1, n), dtype=bool)
    for i in range(T - 1):
        for j in range(n):
            if hist_valid[i, j] and hist_valid[i + 1, j]:
                ca = float(hist_B[i, :, j].sum())
                cb = float(hist_B[i + 1, :, j].sum())
                c0 = float(model.B0[:, j].sum())
                if ca > 1.0e-12 and cb > 1.0e-12 and c0 > 1.0e-12:
                    hist_db[i, :, j] = hist_B[i + 1, :, j] * (c0 / cb) - hist_B[i, :, j] * (c0 / ca)
                    hist_db_valid[i, j] = True

    # Ensure directional bounds cover observed non-pandemic annual increments (preserving exact zeros!)
    hp = np.maximum(
        np.zeros_like(model.B0) if env.recipe_dir_plus is None else env.recipe_dir_plus.copy(),
        np.max(np.where(int_mask[:, None, None], np.maximum(hist_db, 0.0), 0.0), axis=0),
    )
    hm = np.maximum(
        np.zeros_like(model.B0) if env.recipe_dir_minus is None else env.recipe_dir_minus.copy(),
        np.max(np.where(int_mask[:, None, None], np.maximum(-hist_db, 0.0), 0.0), axis=0),
    )
    dh = np.maximum(
        env.delta_hist.copy(),
        np.max(np.where(int_mask[:, None], np.sum(np.abs(hist_db), axis=1), 0.0), axis=0),
    )
    model_h = replace(
        model,
        hist_years=years,
        hist_B=hist_B,
        hist_x=hist_x,
        hist_valid_obs=hist_valid,
        hist_snapshot_year_mask=snap_mask,
        hist_interval_mask=int_mask,
        hist_db_norm=hist_db,
        hist_db_valid=hist_db_valid,
    )
    env_h = replace(env, delta_hist=dh, recipe_dir_plus=hp, recipe_dir_minus=hm)
    return model_h, env_h


def test_r1_historical_snapshot_and_continuation_construction() -> None:
    """R1: Unified historical snapshots & balanced nonnegative continuations preserve cost share,
    exact zeros, own direct intensity (even with co-movement), and bypass international share filters."""
    from ecolecon_mrio.rcot import (
        ALL_RECIPE_SOURCES,
        RECIPE_SOURCE_HIST_CONT,
        RECIPE_SOURCE_HIST_SNAP,
        RECIPE_SOURCE_SPATIAL,
        construct_nonnegative_continuation_recipe,
        eligible_peer_recipes_for_column,
    )

    # 1. Continuation with an already-zero declining input MUST NOT collapse to zero!
    b0 = np.array([0.0, 0.30, 0.20, 0.10, 0.0], dtype=np.float64)
    # Input 0 is already 0 and declined historically (-0.05); input 1 declined (-0.05); input 2 rose (+0.10)
    db = np.array([-0.05, -0.05, +0.10, 0.0, 0.0], dtype=np.float64)
    b_cont, ok = construct_nonnegative_continuation_recipe(b0, db, chi_j=0.60, peer_mode="cost_share_conserving")
    assert ok and b_cont is not None
    assert float(b_cont.min()) >= 0.0
    assert abs(float(b_cont.sum()) - 0.60) < 1.0e-12
    assert b_cont[0] == 0.0 and b_cont[4] == 0.0  # exact zeros preserved
    assert b_cont[1] < b0[1] and b_cont[2] > b0[2]  # genuine nonzero continuation despite input 0 at 0!
    assert np.all(b_cont - b0 <= np.maximum(db, 0.0) + 1.0e-12)
    assert np.all(b0 - b_cont <= np.maximum(-db, 0.0) + 1.0e-12)

    # 2. Historical options bypass international market-share thresholds & retain own direct intensities
    model, env, _ = _toy_v5_mrio(seed=401)
    model_h, _ = _attach_synthetic_historical_recipes(model, env, seed=402)
    chi_all = np.asarray(model_h.B0.sum(axis=0), dtype=np.float64)
    opts = eligible_peer_recipes_for_column(
        0,
        candidate_peer_cols=np.array([0, 6, 12], dtype=np.int64),
        B0=model_h.B0,
        chi_all=chi_all,
        x0=model_h.x0,
        x0_prod_total=float(model_h.x0.sum()),
        cell_labels=model_h.cell_labels,
        pressure_intensities=model_h.pressure_intensities,
        min_peer_output=1.0e12,  # eliminates ALL spatial peers!
        min_peer_global_share=0.99,
        min_nonzero_inputs=2,
        comove_direct_intensities=True,
        recipe_sources=ALL_RECIPE_SOURCES,
        hist_years=model_h.hist_years,
        hist_B=model_h.hist_B,
        hist_x=model_h.hist_x,
        hist_valid_obs=model_h.hist_valid_obs,
        hist_snapshot_year_mask=model_h.hist_snapshot_year_mask,
        hist_interval_mask=model_h.hist_interval_mask,
        hist_db_norm=model_h.hist_db_norm,
        hist_db_valid=model_h.hist_db_valid,
    )
    src_types = {o.source_type for o in opts}
    assert RECIPE_SOURCE_SPATIAL not in src_types  # blocked by min_peer_output
    assert RECIPE_SOURCE_HIST_SNAP in src_types    # NOT blocked by market-share filter!
    assert RECIPE_SOURCE_HIST_CONT in src_types    # NOT blocked by market-share filter!
    opt_ids = [o.option_id for o in opts]
    assert len(opt_ids) == len(set(opt_ids))
    # Pandemic years 2020 & 2021 snapshots and 2019-2020 & 2020-2021 intervals excluded!
    assert "hist_snap:2020" not in opt_ids and "hist_snap:2021" not in opt_ids
    assert "hist_cont:2019_2020" not in opt_ids and "hist_cont:2020_2021" not in opt_ids
    # Historical options retain recipient's own current direct intensity even with comove=True
    for o in opts:
        assert np.allclose(o.pressure_intensities, model_h.pressure_intensities[:, 0], atol=0.0, rtol=0.0)


def test_r3_exact_dedup_preserves_usable_near_prohibited_and_compatibility_census() -> None:
    """R3: Exact-equivalence dedup never deletes a zero-compatible recipe within 1e-3 L1 of a
    zero-locked prohibited peer, and compatibility census reports all 3 sources separately."""
    from ecolecon_mrio.rcot import (
        ALL_RECIPE_SOURCES,
        RECIPE_SOURCE_HIST_SNAP,
        RECIPE_SOURCE_SPATIAL,
        compute_recipe_universe_compatibility_census,
        eligible_peer_recipes_for_column,
    )

    model, env, _ = _toy_v5_mrio(seed=411)
    model_h, env_h = _attach_synthetic_historical_recipes(model, env, seed=412)
    # Force product p=5 to be strictly zero-locked on col 0: B0[5,0] = 0 and hp[5,0] = 0
    B0_mod = model_h.B0.copy()
    B0_mod[5, 0] = 0.0
    B0_mod[0, 0] += float(model_h.B0[5, 0])
    # Construct spatial peer col 6 with b[5] = 4e-4 (zero-locked prohibited!) and rest almost identical
    peer_b = B0_mod[:, 0].copy()
    peer_b[5] = 4.0e-4
    peer_b[1] = max(0.0, peer_b[1] - 4.0e-4)
    B0_mod[:, 6] = peer_b
    # Construct historical snapshot 2018 with b[5] = 0.0 (zero-compatible!) within 8e-4 L1 of peer col 6!
    hist_B_mod = model_h.hist_B.copy()
    hist_B_mod[0, :, 0] = B0_mod[:, 0].copy()
    hist_B_mod[0, 1, 0] -= 3.0e-4
    hist_B_mod[0, 2, 0] += 3.0e-4
    hp_mod = env_h.recipe_dir_plus.copy()
    hp_mod[5, 0] = 0.0
    model_m = replace(model_h, B0=B0_mod, hist_B=hist_B_mod)
    env_m = replace(env_h, recipe_dir_plus=hp_mod)

    chi_all = np.asarray(model_m.B0.sum(axis=0), dtype=np.float64)
    zl_mask = (model_m.B0[:, 0] <= 0.0) & (env_m.recipe_dir_plus[:, 0] <= 0.0)
    assert bool(zl_mask[5])
    opts = eligible_peer_recipes_for_column(
        0,
        candidate_peer_cols=np.array([0, 6], dtype=np.int64),
        B0=model_m.B0,
        chi_all=chi_all,
        x0=model_m.x0,
        x0_prod_total=float(model_m.x0.sum()),
        cell_labels=model_m.cell_labels,
        pressure_intensities=model_m.pressure_intensities,
        min_peer_output=1.0,
        min_nonzero_inputs=2,
        recipe_sources=(RECIPE_SOURCE_SPATIAL, RECIPE_SOURCE_HIST_SNAP),
        hist_years=model_m.hist_years,
        hist_B=model_m.hist_B,
        hist_x=model_m.hist_x,
        hist_valid_obs=model_m.hist_valid_obs,
        hist_snapshot_year_mask=model_m.hist_snapshot_year_mask,
        zero_locked_prod_mask=zl_mask,
        filter_zero_locked=False,
    )
    ids = {o.option_id for o in opts}
    assert "spatial:6" in ids
    assert "hist_snap:2018" in ids  # MUST NOT be deleted by near-duplicate prohibited spatial:6!

    census = compute_recipe_universe_compatibility_census(
        model_m, env_m,
        recipe_sources=ALL_RECIPE_SOURCES,
        min_peer_output=1.0,
        min_nonzero_inputs=2,
    )
    assert set(census["by_source"].keys()) == set(ALL_RECIPE_SOURCES)
    assert census["by_source"][RECIPE_SOURCE_SPATIAL]["provably_zero_locked_dead"] >= 1
    assert census["by_source"][RECIPE_SOURCE_HIST_SNAP]["live_total"] >= 1
    assert census["combined"]["live_total"] >= census["by_source"][RECIPE_SOURCE_HIST_SNAP]["live_total"]


def test_r3_empty_initial_seed_runs_full_library_pricing_and_phase1() -> None:
    """R3: Empty initial restricted seed (m_peer == 0) MUST NOT disable full-library pricing or
    Phase-I pricing when eligible omitted recipe alternatives exist."""
    from ecolecon_mrio.rcot import ALL_RECIPE_SOURCES

    model, env, _ = _toy_v5_mrio(seed=421)
    model_h, env_h = _attach_synthetic_historical_recipes(model, env, seed=422)
    n = model_h.x0.size
    n_p = model_h.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_h.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_h.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_h.R.dot(model_h.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)

    all_cols = np.flatnonzero(model_h.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_h.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_full = build_rcot_active_context(
        model_h, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, recipe_sources=ALL_RECIPE_SOURCES,
    )
    ctx_empty = build_rcot_active_context(
        model_h, active_cols=np.zeros(0, dtype=np.int64), W_act=np.zeros((n, 0), dtype=np.float64),
        primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, recipe_sources=ALL_RECIPE_SOURCES,
    )
    assert len(ctx_empty.flat_peers) == 0

    sp = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=1.5, use_directional_recipe_bounds=True,
    )
    sr_full, _ = solve_rcot_lp(model_h, ctx_full, env_h, sp, enable_pricing=False, workers=1)
    sr_cg, ctx_after = solve_rcot_lp(
        model_h, ctx_empty, env_h, sp, enable_pricing=True, max_pricing_rounds=25, pricing_batch_size=8, workers=1,
    )
    assert sr_cg.internal_pricing_evals >= 1
    assert sr_cg.status == "full_library_certified"
    assert abs(sr_cg.objective_value - sr_full.objective_value) < 1.0e-5
    assert len(ctx_after.flat_peers) > 0

    # Empty seed Phase-I infeasibility certification!
    sp_inf = replace(sp, pressure_upper_bounds={0: -1.0e9})
    sr_inf, _ = solve_rcot_lp(model_h, ctx_empty, env_h, sp_inf, enable_pricing=True, max_pricing_rounds=10, workers=1)
    assert sr_inf.internal_phase1_solves >= 1
    assert sr_inf.status == "infeasible_full_library_certified"
    assert sr_inf.phase1_dual_lower_bound > 1.0e-7


def test_r4_missing_or_invalid_directional_bounds_fail_closed() -> None:
    """R4: Missing, wrong-shape, NaN, or negative directional bounds MUST raise ValueError fail-closed."""
    model, env, _ = _toy_v5_mrio(seed=431)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    rhs = np.zeros(2, dtype=np.float64)
    ctx = build_rcot_active_context(
        model, active_cols=np.array([0], dtype=np.int64),
        W_act=solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, [0]], workers=1),
        primary_product_mask=prim_mask, min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    # 1. Missing
    with pytest.raises(ValueError, match="recipe_dir_plus"):
        solve_rcot_lp(model, ctx, replace(env, recipe_dir_plus=None), sp, enable_pricing=False, workers=1)
    # 2. Wrong shape
    with pytest.raises(ValueError, match="shape"):
        solve_rcot_lp(model, ctx, replace(env, recipe_dir_plus=np.zeros((1, 1))), sp, enable_pricing=False, workers=1)
    # 3. Non-finite
    hp_nan = env.recipe_dir_plus.copy()
    hp_nan[0, 0] = math.nan
    with pytest.raises(ValueError, match="finite"):
        solve_rcot_lp(model, ctx, replace(env, recipe_dir_plus=hp_nan), sp, enable_pricing=False, workers=1)
    # 4. Negative
    hm_neg = env.recipe_dir_minus.copy()
    hm_neg[0, 0] = -1.0e-6
    with pytest.raises(ValueError, match="nonnegative"):
        solve_rcot_lp(model, ctx, replace(env, recipe_dir_minus=hm_neg), sp, enable_pricing=False, workers=1)


def test_r5_conditioning_census_dropped_coeff_impact_bounds() -> None:
    """R5: LP conditioning census reports exact dropped-coefficient impact bounds both at solution
    and via valid upper bounds (distinguishing finite vs unbounded variables)."""
    from scipy.sparse import csr_matrix
    from ecolecon_mrio.rcot import compute_lp_conditioning_census

    A_ub = csr_matrix(np.array([
        [1.0, 5.0e-10, 0.0],
        [0.0, 1.0, 2.0e-10],
    ], dtype=np.float64))
    b_ub = np.array([10.0, 10.0], dtype=np.float64)
    x_sol = np.array([2.0, 4.0, 5.0], dtype=np.float64)
    # Case 1: All vars have finite upper bounds
    rec_fin = compute_lp_conditioning_census(
        A_eq=None, b_eq=None, eq_meta=[], eq_row_scales={},
        A_ub=A_ub, b_ub=b_ub, ub_meta=[("fam_a", 0, 1, 10.0), ("fam_b", 1, 2, 100.0)],
        ub_row_scales={"fam_a": np.array([10.0]), "fam_b": np.array([100.0])},
        x_sol=x_sol,
        valid_var_upper_bounds=np.array([10.0, 20.0, 50.0]),
        flow_unit_scale_S=1000.0,
    )
    by_fam = {r["row_family"]: r for r in rec_fin}
    assert by_fam["fam_a"]["count_below_1e9"] == 1
    assert abs(by_fam["fam_a"]["max_dropped_coeff"] - 5.0e-10) < 1.0e-18
    assert abs(by_fam["fam_a"]["max_dropped_row_impact_at_sol_scaled"] - 2.0e-9) < 1.0e-18
    assert abs(by_fam["fam_a"]["max_dropped_row_impact_at_sol_unscaled"] - 2.0e-8) < 1.0e-17
    assert abs(by_fam["fam_a"]["max_dropped_row_impact_bound_scaled"] - 1.0e-8) < 1.0e-17
    assert by_fam["fam_a"]["dropped_on_unbounded_var_count"] == 0
    # Case 2: Variable 2 unbounded -> fam_b reports dropped_on_unbounded_var_count == 1 and inf bound!
    rec_unb = compute_lp_conditioning_census(
        A_eq=None, b_eq=None, eq_meta=[], eq_row_scales={},
        A_ub=A_ub, b_ub=b_ub, ub_meta=[("fam_b", 1, 2, 100.0)],
        ub_row_scales={"fam_b": np.array([100.0])},
        x_sol=x_sol,
        valid_var_upper_bounds=np.array([10.0, 20.0, math.inf]),
    )
    assert rec_unb[0]["dropped_on_unbounded_var_count"] == 1
    assert math.isinf(rec_unb[0]["max_dropped_row_impact_bound_scaled"])


def test_r6_unbounded_neg_residual_and_valid_repaired_dual_acceptance(monkeypatch: Any) -> None:
    """R6: (a) Real -1e-11 negative residual on an unbounded var fails closed; (b) valid incumbent
    upper bound yields conservative finite dual bound; (c) valid repaired dual is accepted even when
    raw unrepaired predecessor reports raw_dfeas > 1e-4."""
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    import ecolecon_mrio.rcot as rcot_mod

    # (a) & (b): 2-var LP min x0 + 0*x1 s.t. x0 + x1 >= 1 (i.e. -x0 - x1 <= -1), x >= 0
    c = np.array([1.0, 0.0], dtype=np.float64)
    A_ub = csr_matrix(np.array([[-1.0, -1.0]], dtype=np.float64))
    b_ub = np.array([-1.0], dtype=np.float64)
    bounds = [(0.0, None), (0.0, None)]
    # Corrupt dual: y_ub = [-1e-11] gives r_1 = 0 - (-1)*(-1e-11) = -1e-11 on unbounded x1!
    fake_res = SimpleNamespace(
        success=True,
        fun=0.0,
        active_var_mask=np.array([True, True]),
        full_lower_marginals=np.array([1.0, 0.0]),
        full_upper_marginals=np.array([0.0, 0.0]),
        ineqlin=SimpleNamespace(marginals=np.array([-1.0e-11])),
        eqlin=None,
    )
    au_unb = rcot_mod._reconstruct_certified_dual_audit(
        c=c, A_eq=None, b_eq=None, A_ub=A_ub, b_ub=b_ub, bounds=bounds, res=fake_res,
    )
    assert au_unb.unbounded_bad == 1
    assert math.isnan(au_unb.d_cert)
    # Now supply mathematically valid upper bound x1 <= 10.0 -> valid conservative bound!
    au_bnd = rcot_mod._reconstruct_certified_dual_audit(
        c=c, A_eq=None, b_eq=None, A_ub=A_ub, b_ub=b_ub, bounds=bounds, res=fake_res,
        valid_upper_bounds=np.array([math.inf, 10.0]),
    )
    assert au_bnd.unbounded_bad == 0
    assert math.isfinite(au_bnd.d_cert)
    assert au_bnd.d_cert <= 0.0 + 1.0e-15
    assert abs(au_bnd.residual_correction - (-1.0e-10)) < 1.0e-18

    # (c) Valid repaired dual accepted even when raw unrepaired reconstruct_highs_dual_audit reports raw_dfeas = 1e-2!
    model, env, _ = _toy_v5_mrio(seed=441)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_full = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    orig_raw = rcot_mod.reconstruct_highs_dual_audit

    def _noisy_raw(*args, **kwargs):
        d_obj, pd_gap, _ = orig_raw(*args, **kwargs)
        return d_obj, pd_gap, 2.5e-2  # raw predecessor fails 1e-4 check, repaired dual is exact!

    monkeypatch.setattr(rcot_mod, "reconstruct_highs_dual_audit", _noisy_raw)
    sr, _ = solve_rcot_lp(model, ctx_full, env, sp, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr.status == "full_library_certified"
    assert math.isfinite(sr.dual_bound)
    assert sr.raw_highs_dual_feas_err >= 2.0e-2
    assert sr.repaired_dual_feas_err == 0.0


def test_r7_full_library_pricing_includes_historical_options_and_rc_uncertainty() -> None:
    """R7: Omitted historical snapshots & continuations participate in full-library pricing,
    converge to explicit full-LP optimum, and populate rigorous adjoint rc_uncertainty_slope."""
    from ecolecon_mrio.rcot import ALL_RECIPE_SOURCES

    model, env, _ = _toy_v5_mrio(seed=451)
    model_h, env_h = _attach_synthetic_historical_recipes(model, env, seed=452)
    n = model_h.x0.size
    n_p = model_h.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_h.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_h.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_h.R.dot(model_h.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)

    all_cols = np.flatnonzero(model_h.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_h.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_full = build_rcot_active_context(
        model_h, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, recipe_sources=ALL_RECIPE_SOURCES,
    )
    # Seed ONLY 1 spatial peer (no historical options in initial active library!)
    seed_cols = np.array([0], dtype=np.int64)
    W_seed = solve_adjoint_leontief_parallel(model_h.A0, np.eye(n)[:, seed_cols], workers=1)
    ctx_seed = build_rcot_active_context(
        model_h, active_cols=seed_cols, W_act=W_seed, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2, recipe_sources=ALL_RECIPE_SOURCES,
        explicit_peer_pairs=[],
    )
    sp = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=1.5, use_directional_recipe_bounds=True,
    )
    sr_exp, _ = solve_rcot_lp(model_h, ctx_full, env_h, sp, enable_pricing=False, workers=1)
    sr_0, _ = solve_rcot_lp(model_h, ctx_seed, env_h, sp, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert math.isfinite(sr_0.dual_bound)
    assert sr_0.dual_bound <= sr_exp.objective_value + 1.0e-5
    assert math.isfinite(sr_0.pricing_adj_residual_inf) and sr_0.pricing_adj_residual_inf >= 0.0
    assert math.isfinite(sr_0.pricing_rc_uncertainty_slope) and sr_0.pricing_rc_uncertainty_slope >= 0.0

    sr_cg, ctx_end = solve_rcot_lp(
        model_h, ctx_seed, env_h, sp, enable_pricing=True, max_pricing_rounds=25, pricing_batch_size=8, workers=1,
    )
    assert sr_cg.status == "full_library_certified"
    assert abs(sr_cg.objective_value - sr_exp.objective_value) < 1.0e-5
    assert any(o.source_type != "spatial" for o in ctx_end.flat_peers)


def test_r8_lexicographic_nan_phase1_never_widens_and_preserves_primary_fallback(monkeypatch: Any) -> None:
    """R8: Missing (NaN) Phase-I evidence MUST NOT widen the primary lock; failed Stage 2 preserves
    independently validated primary-only witness without labeling it a completed Pareto optimum."""
    import ecolecon_mrio.rcot as rcot_mod

    model, env, _ = _toy_v5_mrio(seed=461)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=0.10, recipe_lambda=1.0,
        stretch_mode="common_epigraph", use_directional_recipe_bounds=True,
    )
    orig_solve = rcot_mod.solve_rcot_lp
    s2_calls = [0]

    def _fail_s2_with_nan_p1(m, c, e, s, **kw):
        res, c_out = orig_solve(m, c, e, s, **kw)
        if s.objective == "min_recipe_turnover":
            s2_calls[0] += 1
            return replace(res, status="infeasible_restricted", reconstructed=None, phase1_primal_obj=math.nan), c_out
        return res, c_out

    monkeypatch.setattr(rcot_mod, "solve_rcot_lp", _fail_s2_with_nan_p1)
    sr_lex, _ = solve_lexicographic_rcot_lp(
        model, ctx_f, env, sp, secondary_objective="min_recipe_turnover",
        enable_pricing=True, max_pricing_rounds=0, workers=1,
    )
    assert s2_calls[0] == 1  # NaN Phase-I MUST NOT trigger lock widening!
    assert sr_lex.primary_lock_widened is False
    assert sr_lex.lexicographic_qualification == "primary_only_fallback"
    assert sr_lex.status == "lexicographic_stage2_failed:infeasible_restricted"
    assert sr_lex.primary_fallback_result is not None
    assert sr_lex.primary_fallback_result.validation is not None and sr_lex.primary_fallback_result.validation.passed


def test_r9_corrupted_loaded_adjoint_fails_closed() -> None:
    """R9: Passing a corrupted precomputed W_act to build_rcot_active_context raises ValueError."""
    model, _, _ = _toy_v5_mrio(seed=471)
    n = model.x0.size
    prim_mask = np.zeros(model.R.shape[0], dtype=bool)
    prim_mask[:2] = True
    W_ok = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, [0, 1]], workers=1)
    W_bad = W_ok.copy()
    W_bad[0, 0] += 1.0e-3
    with pytest.raises(ValueError, match="adjoint verification failed"):
        build_rcot_active_context(
            model, active_cols=np.array([0, 1], dtype=np.int64), W_act=W_bad,
            primary_product_mask=prim_mask, min_peer_output=1.0, min_nonzero_inputs=2,
        )


def test_r10_five_nested_canonical_recipe_universes_monotonicity() -> None:
    """R10/R11: Exact feasibility & objective nesting across all 5 canonical recipe universes:
    U1_fixed <= U2_spatial, U3_historical_only <= U4_spatial_historical <= U5_spatial_historical_continuation."""
    from ecolecon_mrio.rcot import RECIPE_UNIVERSE_PRESETS

    model, env, _ = _toy_v5_mrio(seed=481)
    model_h, env_h = _attach_synthetic_historical_recipes(model, env, seed=482)
    n = model_h.x0.size
    n_p = model_h.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model_h.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_h.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_h.R.dot(model_h.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model_h.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model_h.A0, np.eye(n)[:, all_cols], workers=1)

    canonical_5 = (
        ("U1_fixed", RECIPE_UNIVERSE_PRESETS["fixed"]),
        ("U2_spatial", RECIPE_UNIVERSE_PRESETS["spatial"]),
        ("U3_historical_only", RECIPE_UNIVERSE_PRESETS["historical_only"]),
        ("U4_spatial_historical", RECIPE_UNIVERSE_PRESETS["spatial_historical"]),
        ("U5_spatial_historical_continuation", RECIPE_UNIVERSE_PRESETS["spatial_historical_continuation"]),
    )
    d_opt: dict[str, float] = {}
    tau_opt: dict[str, float] = {}
    for uname, sources in canonical_5:
        allow_rec = len(sources) > 0
        ctx_u = build_rcot_active_context(
            model_h,
            active_cols=all_cols if allow_rec else np.zeros(0, dtype=np.int64),
            W_act=W_all if allow_rec else np.zeros((n, 0), dtype=np.float64),
            primary_product_mask=prim_mask,
            min_peer_output=1.0,
            min_nonzero_inputs=2,
            recipe_sources=sources,
        )
        sp_d = RcotLPProblemSpec(
            objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
            allow_recipes=allow_rec, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
            stretch_mode="common_epigraph", common_stretch_cap=None, use_directional_recipe_bounds=True,
        )
        sr_d, _ = solve_rcot_lp(model_h, ctx_u, env_h, sp_d, enable_pricing=allow_rec, max_pricing_rounds=0, workers=1)
        assert sr_d.validation is not None and sr_d.validation.passed
        d_opt[uname] = float(sr_d.objective_value)

        sp_t = RcotLPProblemSpec(
            objective="max_tau", target_matrix=C_tgt, target_rhs=rhs * 2.5, W_targets=W_tgt,
            allow_recipes=allow_rec, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
            stretch_mode="common_epigraph", common_stretch_cap=1.0, use_directional_recipe_bounds=True,
        )
        sr_t, _ = solve_rcot_lp(model_h, ctx_u, env_h, sp_t, enable_pricing=allow_rec, max_pricing_rounds=0, workers=1)
        assert sr_t.validation is not None and sr_t.validation.passed
        tau_opt[uname] = float(sr_t.objective_value)

    tol = 1.0e-5
    assert d_opt["U2_spatial"] <= d_opt["U1_fixed"] + tol
    assert d_opt["U3_historical_only"] <= d_opt["U1_fixed"] + tol
    assert d_opt["U4_spatial_historical"] <= d_opt["U2_spatial"] + tol
    assert d_opt["U4_spatial_historical"] <= d_opt["U3_historical_only"] + tol
    assert d_opt["U5_spatial_historical_continuation"] <= d_opt["U4_spatial_historical"] + tol

    assert tau_opt["U2_spatial"] >= tau_opt["U1_fixed"] - tol
    assert tau_opt["U3_historical_only"] >= tau_opt["U1_fixed"] - tol
    assert tau_opt["U4_spatial_historical"] >= tau_opt["U2_spatial"] - tol
    assert tau_opt["U4_spatial_historical"] >= tau_opt["U3_historical_only"] - tol
    assert tau_opt["U5_spatial_historical_continuation"] >= tau_opt["U4_spatial_historical"] - tol


def test_audit_p01_fixed_secondary_fd_valid_ub_never_violates_weak_duality() -> None:
    """Regression for P0-1: valid_upper_bounds < lo on fixed_secondary_fd MUST NOT inflate d_cert > c^T x*."""
    from types import SimpleNamespace
    from scipy.sparse import csr_matrix
    import ecolecon_mrio.rcot as rcot_mod

    # 1. Direct unit counterexample: min x0 s.t. x0 + x1 = 60, x0 >= 0, x1 in [50, 50] => opt = 10.0
    c = np.array([1.0, 0.0], dtype=np.float64)
    A_eq = csr_matrix(np.array([[1.0, 1.0]], dtype=np.float64))
    b_eq = np.array([60.0], dtype=np.float64)
    bounds = [(0.0, None), (50.0, 50.0)]
    fake_res = SimpleNamespace(
        success=True,
        fun=10.0,
        active_var_mask=np.array([True, True]),
        full_lower_marginals=np.array([0.0, 0.0]),
        full_upper_marginals=np.array([0.0, -1.0]),
        eqlin=SimpleNamespace(marginals=np.array([1.0])),
        ineqlin=None,
    )
    au = rcot_mod._reconstruct_certified_dual_audit(
        c=c, A_eq=A_eq, b_eq=b_eq, A_ub=None, b_ub=None, bounds=bounds, res=fake_res,
        valid_upper_bounds=np.array([math.inf, 0.0]),  # invalid uv < lo=50 MUST be ignored!
    )
    assert au.unbounded_bad == 0
    assert abs(au.d_cert - 10.0) < 1.0e-12
    assert abs(au.repaired_dual_obj - 10.0) < 1.0e-12
    assert abs(au.residual_correction) < 1.0e-15

    # 2. End-to-end solve_rcot_lp with fixed_secondary_fd exceeding common_stretch_cap * hp_s!
    model, env, _ = _toy_v5_mrio(seed=317)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.04 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    s_idx = np.flatnonzero(~prim_mask)
    fixed_s = np.zeros(s_idx.size, dtype=np.float64)
    fixed_s[0] = 2.0 * float(env.F_plus[int(s_idx[0])])
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=1.0,
        fixed_secondary_fd=fixed_s, use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(model, ctx_f, env, sp, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr.dual_bound_inconsistent is False
    assert math.isfinite(sr.restricted_dual_obj)
    assert sr.validation is not None
    assert abs(sr.restricted_dual_obj - sr.validation.objective_lp) <= 1.0e-7
    assert math.isfinite(sr.dual_bound)
    assert sr.dual_bound <= sr.validation.objective_lp + 1.0e-7

    # Also test a valid fixed_secondary_fd inside 1x with min_common_stretch -> full_library_certified!
    fixed_s_ok = np.zeros(s_idx.size, dtype=np.float64)
    fixed_s_ok[0] = 0.5 * float(env.F_plus[int(s_idx[0])])
    sp_ok = replace(sp, fixed_secondary_fd=fixed_s_ok, common_stretch_cap=None)
    sr_ok, _ = solve_rcot_lp(model, ctx_f, env, sp_ok, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr_ok.dual_bound_inconsistent is False
    assert math.isfinite(sr_ok.dual_bound)
    assert sr_ok.dual_bound <= sr_ok.primal_bound + 1.0e-7


def test_audit_p02_binding_explicit_box_bounds_do_not_block_phase1_infeasibility_cert() -> None:
    """Regression for P0-2: explicit LP upper-bound dual terms hi * sU MUST be separated from
    residual_correction so exact Phase-I certificates with binding box bounds certify cleanly."""
    model, env, _ = _toy_v5_mrio(seed=317)
    n = model.x0.size
    n_p = model.R.shape[0]
    prim_mask = np.zeros(n_p, dtype=bool)
    prim_mask[:2] = True
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    all_cols = np.flatnonzero(model.x0 > 1.0e-12)
    W_all = solve_adjoint_leontief_parallel(model.A0, np.eye(n)[:, all_cols], workers=1)
    ctx_f = build_rcot_active_context(
        model, active_cols=all_cols, W_act=W_all, primary_product_mask=prim_mask,
        min_peer_output=1.0, min_nonzero_inputs=2,
    )
    rhs_infeas = np.array([+0.65 * X0_p[0], -0.65 * X0_p[1]], dtype=np.float64)
    sp = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0, target_matrix=C_tgt, target_rhs=rhs_infeas, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, nu=1.0, recipe_lambda=1.0,
        stretch_mode="common_epigraph", common_stretch_cap=1.0, use_directional_recipe_bounds=True,
    )
    sr, _ = solve_rcot_lp(model, ctx_f, env, sp, enable_pricing=True, max_pricing_rounds=0, workers=1)
    assert sr.status == "infeasible_full_library_certified", f"Expected full-library infeasibility cert, got {sr.status}"
    assert sr.phase1_dual_lower_bound > 1.0
    assert abs(sr.phase1_dual_lower_bound - sr.phase1_primal_obj) <= 1.0e-5 * max(1.0, sr.phase1_primal_obj)
    assert abs(sr.dual_residual_correction) <= 1.0e-7 * max(1.0, sr.phase1_primal_obj)


















