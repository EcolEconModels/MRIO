"""Unit and adversarial tests for ``ecolecon_mrio.rcot`` and symmetric multi-pressure SDA."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.sparse import csr_matrix

import ecolecon_mrio.rcot as rcot_mod
from ecolecon_mrio import (
    DEFAULT_RCOT_TOLERANCES,
    RcotEnvelope,
    RcotLPProblemSpec,
    RcotModelInputs,
    build_rcot_active_context,
    build_uniform_final_use_operator,
    certify_productivity_collatz_wielandt,
    exact_symmetric_multi_pressure_sda,
    expand_rcot_active_context,
    is_valid_primal_optimum,
    reconstruct_rcot_state,
    run_linprog_highs,
    solve_adjoint_leontief_parallel,
    solve_leontief_sparse,
    solve_lexicographic_rcot_lp,
    solve_rcot_lp,
    validate_rcot_solution,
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




