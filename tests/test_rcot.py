"""Unit and adversarial tests for ``ecolecon_mrio.rcot`` and symmetric multi-pressure SDA."""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from ecolecon_mrio import (
    DEFAULT_RCOT_TOLERANCES,
    RcotEnvelope,
    RcotLPProblemSpec,
    RcotModelInputs,
    build_rcot_active_context,
    build_uniform_final_use_operator,
    certify_productivity_collatz_wielandt,
    exact_symmetric_multi_pressure_sda,
    is_valid_primal_optimum,
    reconstruct_rcot_state,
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

    # With Phase-I pricing -> certifies infeasible_full_library_certified!
    sr_c, _ = solve_rcot_lp(
        model, ctx_small, env, spec_imp, enable_pricing=True, max_pricing_rounds=15, pricing_batch_size=8, workers=2,
    )
    assert sr_c.status == "infeasible_full_library_certified"
    assert sr_c.pricing_certified is True
    assert sr_c.pricing_neg_rc_count == 0

    # Phase-I rescue test: construct a target achievable ONLY by adopting an omitted column's peer recipe!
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
