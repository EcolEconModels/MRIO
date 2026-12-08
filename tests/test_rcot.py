"""Focused scientific-invariant tests for ``ecolecon_mrio.rcot`` and multi-pressure SDA."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import OptimizeResult
from scipy.sparse import csr_matrix

import ecolecon_mrio.rcot as rcot_mod
from ecolecon_mrio.mrio_extension_sda import exact_symmetric_multi_pressure_sda
from ecolecon_mrio.rcot import (
    ALL_RECIPE_SOURCES,
    HIGHS_SMALL_MATRIX_VALUE,
    RECIPE_SOURCE_HIST_CONT,
    RECIPE_SOURCE_HIST_SNAP,
    RECIPE_SOURCE_SPATIAL,
    RcotEnvelope,
    RcotLPProblemSpec,
    RcotModelInputs,
    bound_recipe_to_historical_envelope,
    build_purchaser_final_use_operator,
    build_rcot_active_context,
    certify_productivity_collatz_wielandt,
    construct_nonnegative_continuation_recipe,
    eligible_peer_recipes_for_column,
    is_valid_primal_optimum,
    product_aggregation_matrix,
    refresh_rcot_context_pressures,
    replace_csc_columns_fast,
    solve_adjoint_leontief_parallel,
    solve_leontief_sparse,
    solve_lexicographic_rcot_lp,
    solve_rcot_lp,
    verify_adjoint_matrix_residuals,
    verify_linear_fd_inequalities,
    verify_regional_consumption_floors,
    verify_source_specific_recipe_options,
)


def _toy_mrio(seed: int = 17, *, n_reg: int = 3, n_prod: int = 6) -> tuple[RcotModelInputs, RcotEnvelope, np.ndarray]:
    """Build a small exact 3-region x 6-product MRIO with own historical snapshots and envelopes."""
    rng = np.random.default_rng(seed)
    n = n_reg * n_prod
    products = [f"P{p}" for p in range(n_prod)]
    regions = [f"R{r}" for r in range(n_reg)]
    row_prods = [products[p] for _ in range(n_reg) for p in range(n_prod)]
    labels = tuple(f"{regions[r]}::{products[p]}" for r in range(n_reg) for p in range(n_prod))
    R = product_aggregation_matrix(row_prods, products)

    # Productive technical coefficient matrix A0 with distinct regional recipes
    A_dense = rng.uniform(0.02, 0.08, size=(n, n))
    for r in range(n_reg):
        A_dense[r * n_prod : (r + 1) * n_prod, r * n_prod : (r + 1) * n_prod] *= 1.5
    col_sums = A_dense.sum(axis=0)
    target_chi = rng.uniform(0.40, 0.65, size=n)
    A_dense *= (target_chi / col_sums)[None, :]
    # Leave last cell baseline-inactive (x0 == 0) to verify inactive-cell handling
    A_dense[:, -1] = 0.0
    A_dense[-1, :] = 0.0
    A0 = csr_matrix(A_dense)
    B0 = np.asarray(R @ A0.toarray(), dtype=np.float64)

    y0 = rng.uniform(200.0, 600.0, size=n)
    y0[-1] = 0.0
    x0, ok_x, _ = solve_leontief_sparse(A0, y0, tol=1.0e-12)
    assert ok_x and float(x0[:-1].min()) > 100.0
    x0[-1] = 0.0
    y0_bal = x0 - np.asarray(A0.dot(x0), dtype=np.float64).reshape(-1)
    D_fin, F0_pos, y0_adj, _ = build_purchaser_final_use_operator(np.maximum(y0_bal, 0.0), R, x0)

    # Pressures: GHG + total DEU + 2 material families
    pr_int = rng.uniform(0.5, 4.0, size=(4, n))
    pr_int[:, -1] = 0.0
    pr_int[1, :] = pr_int[2, :] + pr_int[3, :]  # total DEU = sum of families
    base_pr = pr_int @ x0
    W_pr = solve_adjoint_leontief_parallel(A0, pr_int.T, workers=1, tol=1.0e-12)

    # Own historical recipe trajectory (4 years -> 3 intervals)
    years = (2020, 2021, 2022, 2023)
    T = len(years)
    hist_B = np.zeros((T, n_prod, n), dtype=np.float64)
    hist_x = np.zeros((T, n), dtype=np.float64)
    hist_valid = np.ones((T, n), dtype=bool)
    hist_valid[:, -1] = False
    hist_B[-1] = B0
    hist_x[-1] = x0
    for t in range(T - 2, -1, -1):
        # Alternate sign across historical intervals so both increases and decreases occur in history
        base_dir = np.where((np.arange(n_prod)[:, None] + t) % 2 == 0, 1.0, -1.0)
        step = base_dir * rng.uniform(0.005, 0.020, size=(n_prod, n))
        step[:, -1] = 0.0
        step -= step.mean(axis=0, keepdims=True)
        b_prev = np.maximum(0.005, hist_B[t + 1] - step)
        b_prev[:, -1] = 0.0
        chi_b = B0.sum(axis=0)
        chi_p = b_prev.sum(axis=0)
        pos_c = chi_p > 1.0e-12
        b_prev[:, pos_c] *= (chi_b[pos_c] / chi_p[pos_c])[None, :]
        hist_B[t] = b_prev
        hist_x[t] = x0 * rng.uniform(0.92, 1.05, size=n)
        hist_x[t, -1] = 0.0

    hist_db = np.diff(hist_B, axis=0)  # (T-1, P, N)
    hist_db_valid = hist_valid[:-1] & hist_valid[1:]

    hp = np.max(np.maximum(hist_db, 0.0), axis=0)
    hm = np.max(np.maximum(-hist_db, 0.0), axis=0)
    dh = np.max(np.sum(np.abs(hist_db), axis=1), axis=0)
    dh[-1] = 0.0
    hp[:, -1] = 0.0
    hm[:, -1] = 0.0

    prim_mask = np.zeros(n_prod, dtype=bool)
    prim_mask[:2] = True
    F_plus = 0.15 * F0_pos + 10.0
    F_minus = 0.15 * F0_pos + 10.0
    H_F_p = float(np.sum(F_plus[prim_mask])) * 0.8
    H_F_s = float(np.sum(F_plus[~prim_mask])) * 0.8
    H_F_all = float(np.sum(F_plus)) * 0.75
    H_rec = float(np.sum(dh * x0)) * 0.6

    model = RcotModelInputs(
        A0=A0,
        B0=B0,
        R=R,
        x0=x0,
        y0_bal=y0_bal,
        F0_pos=F0_pos,
        D_fin=D_fin,
        pressure_intensities=pr_int,
        baseline_pressure_totals=base_pr,
        W_pressures=W_pr,
        frozen_zero_mask=np.zeros(n, dtype=bool),
        endowment_prod_mask=np.zeros(n_prod, dtype=bool),
        cell_labels=labels,
        product_names=tuple(products),
        pressure_names=("ghg", "deu_total", "deu_bio", "deu_min"),
        y0_adj_pos=y0_adj,
        hist_years=years,
        hist_B=hist_B,
        hist_x=hist_x,
        hist_valid_obs=hist_valid,
        hist_db_norm=hist_db,
        hist_db_valid=hist_db_valid,
    )
    env = RcotEnvelope(
        F_plus=F_plus,
        F_minus=F_minus,
        H_F_primary=H_F_p,
        H_F_secondary=H_F_s,
        delta_hist=dh,
        H_rec_all=H_rec,
        H_F_all=H_F_all,
        recipe_dir_plus=hp,
        recipe_dir_minus=hm,
        hist_snapshot_year_mask=np.ones(T, dtype=bool),
        hist_interval_mask=np.ones(T - 1, dtype=bool),
    )
    return model, env, prim_mask


def test_linear_algebra_productivity_and_adjoint_verification() -> None:
    model, _, _ = _toy_mrio(seed=3)
    prod_ok, rho = certify_productivity_collatz_wielandt(model.A0)
    assert prod_ok and 0.0 < rho < 1.0

    # Fast CSC column replacement matches dense reference
    col_upd = {0: model.A0.toarray()[:, 0] * 0.9}
    _, A1 = replace_csc_columns_fast(model.A0.tocsc(), col_upd)
    expected = model.A0.toarray()
    expected[:, 0] *= 0.9
    assert np.allclose(A1.toarray(), expected, atol=1.0e-14)

    # Adjoint residual verification passes on true W and fails closed on corrupted W
    err = verify_adjoint_matrix_residuals(model.A0, model.W_pressures, rhs_matrix=model.pressure_intensities.T)
    assert err <= 1.0e-10
    bad_W = model.W_pressures.copy()
    bad_W[0, 0] += 1.0e-3
    with pytest.raises(ValueError, match="Adjoint verification failed"):
        verify_adjoint_matrix_residuals(model.A0, bad_W, rhs_matrix=model.pressure_intensities.T)


def test_purchaser_final_use_and_regional_floors() -> None:
    model, _, _ = _toy_mrio(seed=5)
    col_sums = np.asarray(model.D_fin.sum(axis=0)).reshape(-1)
    assert np.allclose(col_sums[model.F0_pos > 1.0e-12], 1.0, atol=1.0e-12)

    # Regional floor audit detects negative protected consumption cleanly
    F_cr = np.full((6, 3), 100.0, dtype=np.float64)
    prot = np.array([True, False, True, False, False, False])
    dF_ok = np.array([5.0, -20.0, 0.0, -10.0, 0.0, 0.0])
    rep_ok = verify_regional_consumption_floors(F_cr, np.full(6, 300.0), dF_ok, prot)
    assert rep_ok["passed"] is True
    dF_bad = np.array([-30.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    rep_bad = verify_regional_consumption_floors(F_cr, np.full(6, 300.0), dF_bad, prot)
    assert rep_bad["passed"] is False and rep_bad["worst_violation"] > 5.0


def test_bound_recipe_to_historical_envelope_invariants() -> None:
    b0 = np.array([0.20, 0.15, 0.10, 0.05, 0.00], dtype=np.float64)
    # Cost-share-preserving donor with sum == 0.50
    b_tilde = np.array([0.10, 0.25, 0.05, 0.10, 0.00], dtype=np.float64)
    hp = np.array([0.05, 0.02, 0.05, 0.05, 0.00], dtype=np.float64)
    hm = np.array([0.04, 0.05, 0.05, 0.05, 0.00], dtype=np.float64)
    h_l1 = 0.05

    # Exact s = min(1, 0.02/0.10=0.2, 0.04/0.10=0.4, 0.05/0.30=0.16667) = 1/6
    b_H, d_H, s, l1_H = bound_recipe_to_historical_envelope(b0, b_tilde, h_plus_j=hp, h_minus_j=hm, h_l1_j=h_l1)
    assert abs(s - (0.05 / 0.30)) <= 1.0e-11
    assert float(b_H.min()) >= 0.0
    assert abs(float(b_H.sum()) - float(b0.sum())) <= 1.0e-14
    assert np.all(d_H <= hp + 1.0e-14)
    assert np.all(-d_H <= hm + 1.0e-14)
    assert l1_H <= h_l1 + 1.0e-14

    # Exact observed zero bound: donor introduces positive flow where h_plus == 0 -> s == 0
    b_zero_viol = np.array([0.15, 0.15, 0.10, 0.05, 0.05], dtype=np.float64)
    _, _, s0, l1_0 = bound_recipe_to_historical_envelope(b0, b_zero_viol, h_plus_j=hp, h_minus_j=hm, h_l1_j=h_l1)
    assert s0 == 0.0 and l1_0 == 0.0

    # Magnitude-only mode ignores individual zero/directional bounds and clips only by h_l1 / ||delta||_1
    b_mag, d_mag, s_mag, l1_mag = bound_recipe_to_historical_envelope(
        b0, b_zero_viol, h_plus_j=hp, h_minus_j=hm, h_l1_j=h_l1, enforce_directional=False,
    )
    assert abs(s_mag - 0.5) <= 1.0e-11 and abs(l1_mag - 0.05) <= 1.0e-12
    assert abs(float(b_mag.sum()) - float(b0.sum())) <= 1.0e-14

    # Unchanged candidate discarded safely before dividing
    _, _, s_eq, l1_eq = bound_recipe_to_historical_envelope(b0, b0.copy(), h_plus_j=hp, h_minus_j=hm, h_l1_j=h_l1)
    assert s_eq == 0.0 and l1_eq == 0.0


def test_continuation_and_unified_3source_enumeration() -> None:
    model, env, prim_mask = _toy_mrio(seed=11)
    b0_0 = model.B0[:, 0]
    b_cont, ok_c = construct_nonnegative_continuation_recipe(
        b0_0, model.hist_db_norm[0, :, 0], chi_j=float(b0_0.sum()),
    )
    assert ok_c and b_cont is not None
    assert float(b_cont.min()) >= 0.0
    assert abs(float(b_cont.sum()) - float(b0_0.sum())) <= 1.0e-12

    # Own historical options are NOT blocked by spatial international market-share threshold!
    opts = eligible_peer_recipes_for_column(
        0,
        candidate_peer_cols=np.array([0, 6, 12], dtype=np.int64),
        B0=model.B0,
        chi_all=model.B0.sum(axis=0),
        x0=model.x0,
        x0_prod_total=1.0e9,  # huge global total blocks spatial peers via min_peer_global_share
        cell_labels=model.cell_labels,
        pressure_intensities=model.pressure_intensities,
        h_l1_j=float(env.delta_hist[0]),
        h_plus_j=env.recipe_dir_plus[:, 0],
        h_minus_j=env.recipe_dir_minus[:, 0],
        min_peer_global_share=0.50,
        min_nonzero_inputs=2,
        recipe_sources=ALL_RECIPE_SOURCES,
        hist_years=model.hist_years,
        hist_B=model.hist_B,
        hist_x=model.hist_x,
        hist_valid_obs=model.hist_valid_obs,
        hist_snapshot_year_mask=env.hist_snapshot_year_mask,
        hist_interval_mask=env.hist_interval_mask,
        hist_db_norm=model.hist_db_norm,
        hist_db_valid=model.hist_db_valid,
    )
    srcs = {o.source_type for o in opts}
    assert RECIPE_SOURCE_HIST_SNAP in srcs
    assert RECIPE_SOURCE_HIST_CONT in srcs
    assert RECIPE_SOURCE_SPATIAL not in srcs  # blocked by 0.50 global share
    assert all(o.option_id.startswith(("hist_snap:", "hist_cont:")) for o in opts)
    # Every bounded alternative obeys all bounds individually!
    for o in opts:
        assert abs(float(o.b_col.sum()) - float(b0_0.sum())) <= 1.0e-11
        assert np.all(o.db_col <= env.recipe_dir_plus[:, 0] + 1.0e-12)
        assert np.all(-o.db_col <= env.recipe_dir_minus[:, 0] + 1.0e-12)
        assert o.recipe_l1_dist <= float(env.delta_hist[0]) + 1.0e-12


def test_convex_mixture_guarantee_regime_nesting_and_full_validation() -> None:
    model, env, prim_mask = _toy_mrio(seed=23)
    ctx = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, enforce_directional_bounds=True,
        min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    assert ctx.library_census["selection_rule"] == "complete_eligible_bounded_library"
    assert len(ctx.flat_peers) > 0

    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.04 * X0_p[0], -0.04 * X0_p[1]], dtype=np.float64)
    G_sign = csr_matrix(np.vstack([C_tgt[0].toarray(), -C_tgt[1].toarray()]))
    W_sign = solve_adjoint_leontief_parallel(model.A0, G_sign.T.toarray(), workers=1)

    base_spec = RcotLPProblemSpec(
        objective="min_common_stretch",
        target_matrix=C_tgt,
        target_rhs=rhs,
        W_targets=W_tgt,
        sign_guard_matrix=G_sign,
        W_sign_guards=W_sign,
        protected_floor_mask=np.array([False, False, True, False, False, False]),
    )
    res_A = solve_rcot_lp(model, ctx, env, replace(base_spec, allow_recipes=False, allow_secondary_fd=False), workers=1)
    res_B0 = solve_rcot_lp(model, ctx, env, replace(base_spec, allow_recipes=True, recipe_lambda=0.0, allow_secondary_fd=False), workers=1)
    res_B = solve_rcot_lp(model, ctx, env, replace(base_spec, allow_recipes=True, recipe_lambda=1.0, allow_secondary_fd=False), workers=1)
    res_C = solve_rcot_lp(model, ctx, env, replace(base_spec, allow_recipes=False, allow_secondary_fd=True), workers=1)
    res_D0 = solve_rcot_lp(model, ctx, env, replace(base_spec, allow_recipes=True, recipe_lambda=0.0, allow_secondary_fd=True), workers=1)
    res_D = solve_rcot_lp(model, ctx, env, replace(base_spec, allow_recipes=True, recipe_lambda=1.0, allow_secondary_fd=True), workers=1)

    for label, res in [("A", res_A), ("B0", res_B0), ("B", res_B), ("C", res_C), ("D0", res_D0), ("D", res_D)]:
        assert res.status == "optimal", f"{label} failed: {res.message}"
        assert res.validation is not None and res.validation.passed, f"{label} validation: {res.validation.failed_checks}"
        assert res.reconstructed is not None
        assert res.reconstructed.productivity_certified is True
        assert res.reconstructed.max_dir_coeff_violation <= 1.0e-10
        assert res.reconstructed.max_local_l1_violation <= 1.0e-7
        assert res.reconstructed.max_cost_share_drift <= 1.0e-10
        assert abs(res.reconstructed.x1[-1]) <= 1.0e-6  # inactive cell stays zero

    # Exact nesting and zero-recipe identities: B(0) == A, D(0) == C, D <= B <= A, D <= C <= A
    assert abs(res_B0.objective_value - res_A.objective_value) <= 1.0e-6
    assert abs(res_D0.objective_value - res_C.objective_value) <= 1.0e-6
    assert res_B.objective_value <= res_A.objective_value + 1.0e-6
    assert res_C.objective_value <= res_A.objective_value + 1.0e-6
    assert res_D.objective_value <= min(res_B.objective_value, res_C.objective_value) + 1.0e-6

    # Matched ecological + VA non-contraction constraint: D_NC >= D_free
    spec_eco = replace(base_spec, allow_recipes=True, allow_secondary_fd=True, pressure_upper_bounds={0: -0.005 * model.baseline_pressure_totals[0], 2: 0.0, 3: 0.0})
    r_free = solve_rcot_lp(model, ctx, env, spec_eco, workers=1)
    r_nc = solve_rcot_lp(model, ctx, env, replace(spec_eco, va_noncontracting=True), workers=1)
    assert r_free.status == "optimal" and r_nc.status == "optimal"
    assert r_nc.objective_value >= r_free.objective_value - 1.0e-6
    assert r_nc.reconstructed is not None and r_nc.reconstructed.va_change_frac >= -1.0e-5


def test_partial_delivery_frozen_dx_lexicographic_fallback_and_timeout_status(monkeypatch: pytest.MonkeyPatch) -> None:
    model, env, prim_mask = _toy_mrio(seed=31)
    # Mark cell 2 as frozen_delta_x (unreliable intensity cell)
    frdx = np.zeros(model.x0.size, dtype=bool)
    frdx[2] = True
    model = replace(model, frozen_delta_x_mask=frdx)
    ctx = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.05 * X0_p[0], -0.05 * X0_p[1]], dtype=np.float64)

    # 1. Partial-delivery max_tau at tight stretch cap + frozen_dx check
    sp_tau = RcotLPProblemSpec(
        objective="max_tau", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        allow_recipes=True, allow_secondary_fd=True, common_stretch_cap=0.25,
    )
    r_tau = solve_rcot_lp(model, ctx, env, sp_tau, workers=1)
    assert r_tau.status == "optimal" and r_tau.validation is not None and r_tau.validation.passed
    assert 0.0 < r_tau.tau_opt <= 1.0 + 1.0e-6
    assert r_tau.reconstructed is not None
    assert abs(r_tau.reconstructed.dx[2]) <= 1.0e-4
    assert r_tau.reconstructed.frozen_dx_max_pressure_rel_err <= 1.0e-5

    # 2. Lexicographic Stage-2 failure MUST preserve verified Stage-1 primal solution
    sp_d = RcotLPProblemSpec(objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt)
    call_n = {"n": 0}
    orig_highs = rcot_mod.run_linprog_highs

    def _fail_second(*args, **kwargs):
        call_n["n"] += 1
        if call_n["n"] >= 2:
            return OptimizeResult(success=False, status=1, message="Time limit reached (HiGHS Status 13)", x=None, fun=None)
        return orig_highs(*args, **kwargs)

    monkeypatch.setattr(rcot_mod, "run_linprog_highs", _fail_second)
    r_lex = solve_lexicographic_rcot_lp(model, ctx, env, sp_d, secondary_objective="min_recipe_turnover", workers=1)
    assert r_lex.status == "primary_only_secondary_failed"
    assert is_valid_primal_optimum(r_lex.status)
    assert r_lex.secondary_status == "time_limit"
    assert r_lex.validation is not None and r_lex.validation.passed

    # 3. Direct timeout is classified as 'time_limit', NEVER 'infeasible'
    r_to = solve_rcot_lp(model, ctx, env, sp_d, workers=1)
    assert r_to.status == "time_limit"
    assert not is_valid_primal_optimum(r_to.status)


def test_exact_symmetric_multi_pressure_sda_zero_residual() -> None:
    model, env, prim_mask = _toy_mrio(seed=41)
    ctx = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)
    sp = RcotLPProblemSpec(objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt)
    r = solve_rcot_lp(model, ctx, env, sp, workers=1)
    assert r.status == "optimal" and r.reconstructed is not None and r.reconstructed.A1 is not None
    dA = (r.reconstructed.A1 - model.A0).tocsr()
    sda = exact_symmetric_multi_pressure_sda(
        A0=model.A0,
        A1=r.reconstructed.A1,
        x0=model.x0,
        x1=r.reconstructed.x1,
        y0=model.y0_bal,
        y1=r.reconstructed.y1,
        dA_inp=dA,
        dA_src=csr_matrix(dA.shape, dtype=np.float64),
        intensities_0={"ghg": model.pressure_intensities[0], "deu": model.pressure_intensities[1]},
    )
    assert sda["sda_x_max_residual"] <= 1.0e-7
    for pname in ("ghg", "deu"):
        obs = abs(float(sda["pressures"][pname]["obs"]))
        assert abs(float(sda["pressures"][pname]["residual"])) <= 1.0e-7 * max(1.0, obs)
    assert HIGHS_SMALL_MATRIX_VALUE <= 1.0e-9


def test_w_act_precomputed_slicing_and_per_source_nesting() -> None:
    """Blocker regressions: unsliced/unsorted W_act_precomputed and per-source cap nesting."""
    model, env, prim_mask = _toy_mrio(seed=53)
    ctx_all = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, max_peers_per_col=6,
        min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    # Reverse active_cols + W_act and restrict to spatial-only where some columns drop out (high min_peer_output)
    rev_cols = ctx_all.active_cols[::-1].copy()
    rev_W = ctx_all.W_act[:, ::-1].copy()
    ctx_sp_drop = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=(RECIPE_SOURCE_SPATIAL,), max_peers_per_col=6,
        active_cols_override=rev_cols, W_act_precomputed=rev_W,
        min_peer_output=float(np.median(model.x0)), min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    assert ctx_sp_drop.active_cols.size <= ctx_all.active_cols.size
    assert ctx_sp_drop.W_act.shape == (model.x0.size, ctx_sp_drop.active_cols.size)
    assert ctx_sp_drop.max_adjoint_residual <= 1.0e-9

    # Exact per-source nesting under max_peers_per_col=6: every option in hist_only or spatial_only
    # must match an option in ALL (same col_j and b_col within dedup tol)
    ctx_hist = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=(RECIPE_SOURCE_HIST_SNAP, RECIPE_SOURCE_HIST_CONT), max_peers_per_col=6,
        active_cols_override=ctx_all.active_cols, W_act_precomputed=ctx_all.W_act,
        min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    ctx_spat = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=(RECIPE_SOURCE_SPATIAL,), max_peers_per_col=6,
        active_cols_override=ctx_all.active_cols, W_act_precomputed=ctx_all.W_act,
        min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    all_by_col: dict[int, list[np.ndarray]] = {}
    for o in ctx_all.flat_peers:
        all_by_col.setdefault(int(o.col_j), []).append(o.b_col)
    for sub_ctx in (ctx_hist, ctx_spat):
        for o in sub_ctx.flat_peers:
            cands = all_by_col.get(int(o.col_j), [])
            assert any(float(np.max(np.abs(o.b_col - b))) <= 1.0e-10 for b in cands), (
                f"Option {o.option_id} on col {o.col_j} was crowded out of ALL library!"
            )


def test_raw_bound_rejection_deadline_and_thread_safety() -> None:
    """Verify raw LP bound failure (no silent clipping), cumulative deadline, and thread-safe ctx sharing."""
    from concurrent.futures import ThreadPoolExecutor
    from scipy.optimize import OptimizeResult
    import ecolecon_mrio.rcot as rcot_mod

    model, env, prim_mask = _toy_mrio(seed=61)
    ctx = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.03 * X0_p[0], -0.03 * X0_p[1]], dtype=np.float64)

    # 1. Thread-safe concurrent solves sharing immutable ctx & cached sparse projections
    specs = [
        RcotLPProblemSpec(objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt, recipe_lambda=b)
        for b in (0.1, 0.35, 0.75, 1.0)
    ]
    with ThreadPoolExecutor(max_workers=4) as ex:
        results = list(ex.map(lambda sp: solve_rcot_lp(model, ctx, env, sp, workers=1), specs))
    assert all(r.status == "optimal" and r.validation is not None and r.validation.passed for r in results)
    assert ctx._A_xi_sparse is not None and len(ctx._mix_csr_cache) >= 1 and len(ctx._proj_cache) >= 1
    # Monotone non-increasing D(b)
    ds = [r.objective_value for r in results]
    assert ds[0] >= ds[1] - 1.0e-6 >= ds[2] - 2.0e-6 >= ds[3] - 3.0e-6

    # 2. Cumulative deadline immediately flags time_limit when budget <= 0
    r_tl = solve_rcot_lp(model, ctx, env, specs[-1], time_limit=0.5, workers=1)
    assert r_tl.status == "time_limit"

    # 3. Materially negative raw LP variable is NOT silently clipped; fails raw_lp_bounds_ok
    orig_run = rcot_mod.run_linprog_highs
    def fake_neg_run(c, A_ub, b_ub, A_eq, b_eq, bounds, **kw):
        x_bad = np.zeros(len(c), dtype=np.float64)
        x_bad[0] = -0.05  # material negative violation (> 1e-3)
        return OptimizeResult(success=True, status=0, message="fake negative", x=x_bad, fun=0.0)
    rcot_mod.run_linprog_highs = fake_neg_run
    try:
        r_bad = solve_rcot_lp(model, ctx, env, specs[-1], workers=1)
        assert r_bad.status == "solver_failed"
        assert r_bad.validation is not None and not r_bad.validation.checks["raw_lp_bounds_ok"]
    finally:
        rcot_mod.run_linprog_highs = orig_run


def test_linear_fd_inequalities_full_vector_and_lexicographic() -> None:
    """Generic H f >= h spans primary+secondary products and survives lexicographic stages."""
    model, env, prim_mask = _toy_mrio(seed=73)
    ctx = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)

    # Basket combining primary products (P0, P1) and secondary product (P2) plus a zero-baseline row
    H = csr_matrix(np.array([
        [0.4, 0.6, 0.0, 0.0, 0.0, 0.0],  # primary-only regional basket: 0.4 f0 + 0.6 f1 >= 0
        [0.3, 0.5, 0.2, 0.0, 0.0, 0.0],  # mixed primary+secondary basket >= 0
        [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # zero-baseline region row (vacuously satisfied at rhs=0)
    ], dtype=np.float64))
    h = np.zeros(3, dtype=np.float64)

    sp_unc = RcotLPProblemSpec(
        objective="min_pressure", objective_pressure_idx=0,
        target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
        common_stretch_cap=2.0,
    )
    sp_con = replace(sp_unc, fd_ineq_matrix=H, fd_ineq_rhs=h)

    r_unc = solve_rcot_lp(model, ctx, env, sp_unc, workers=1)
    r_con = solve_lexicographic_rcot_lp(
        model, ctx, env, sp_con, secondary_objective="min_common_stretch", workers=1,
    )
    assert r_unc.status == "optimal" and r_con.status == "optimal"
    assert r_con.reconstructed is not None and r_con.validation is not None and r_con.validation.passed
    assert r_con.validation.checks["fd_ineq_ok"] is True
    # Feasible-set nesting: constrained min_pressure >= unconstrained min_pressure
    assert r_con.primary_objective_value >= r_unc.objective_value - 1.0e-3
    rep = verify_linear_fd_inequalities(H, h, r_con.reconstructed.dF_all, row_labels=("R0", "R1", "R2_zero"))
    assert rep["passed"] is True and rep["zero_row_count"] == 1 and rep["active_row_count"] == 2

    # Infeasible positive RHS on a zero row is rejected
    r_bad = solve_rcot_lp(model, ctx, env, replace(sp_con, fd_ineq_rhs=np.array([0.0, 0.0, 5.0])), workers=1)
    assert r_bad.status == "infeasible"

    # Independent verifier catches a violated basket cleanly
    f_viol = np.array([1.0, -10.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float64)
    rep_v = verify_linear_fd_inequalities(H, h, f_viol)
    assert rep_v["passed"] is False and rep_v["violated_rows_count"] == 2


def test_fixed_fd_all_constrains_primary_and_secondary_exact_zero() -> None:
    """fixed_fd_all=0 must force ALL primary and secondary final-demand changes to exact zero."""
    model, env, prim_mask = _toy_mrio(seed=79)
    ctx = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    C_tgt = model.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
    zeros_f = np.zeros(len(model.product_names), dtype=np.float64)

    # Zero target with fixed_fd_all=0 is trivially feasible with zero turnover and exact zero dF
    sp_zero = RcotLPProblemSpec(
        objective="min_recipe_turnover",
        target_matrix=C_tgt, target_rhs=np.zeros(2, dtype=np.float64), W_targets=W_tgt,
        fixed_fd_all=zeros_f,
    )
    r0 = solve_rcot_lp(model, ctx, env, sp_zero, workers=1)
    assert r0.status == "optimal" and r0.reconstructed is not None
    assert float(np.max(np.abs(r0.reconstructed.dF_all))) == 0.0
    assert r0.reconstructed.lambda_rec_realized <= 1.0e-12

    # Unachievably huge target with fixed_fd_all=0 must be infeasible (cannot leak into primary FD!)
    X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
    sp_huge = RcotLPProblemSpec(
        objective="min_recipe_turnover",
        target_matrix=C_tgt, target_rhs=np.array([0.8 * X0_p[0], -0.8 * X0_p[1]]), W_targets=W_tgt,
        fixed_fd_all=zeros_f,
    )
    r_inf = solve_rcot_lp(model, ctx, env, sp_huge, workers=1)
    assert r_inf.status == "infeasible"

    # Mutually exclusive with fixed_secondary_fd and incompatible with min_common_stretch
    with pytest.raises(ValueError, match="Cannot specify both fixed_fd_all and fixed_secondary_fd"):
        solve_rcot_lp(
            model, ctx, env,
            replace(sp_zero, fixed_secondary_fd=np.zeros(int(np.sum(~prim_mask)))),
            workers=1,
        )
    with pytest.raises(ValueError, match="min_common_stretch"):
        solve_rcot_lp(model, ctx, env, replace(sp_zero, objective="min_common_stretch"), workers=1)


def test_source_specific_recipe_eligibility_under_option_a() -> None:
    """Under Option A (L1-only), continuations still obey signed historical bounds while peers obey L1."""
    model, env, prim_mask = _toy_mrio(seed=83)
    ctx_opt_a = build_rcot_active_context(
        model, env, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, enforce_directional_bounds=False,
        min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    rep = verify_source_specific_recipe_options(model, ctx_opt_a, env)
    assert rep["passed"] is True
    assert rep["continuation_directional_passed"] is True
    assert rep["checked_by_source"][RECIPE_SOURCE_HIST_CONT] > 0

    # Corrupting a continuation option's db_col beyond h_plus must fail source-specific audit!
    cont_idx = next(i for i, o in enumerate(ctx_opt_a.flat_peers) if o.source_type == RECIPE_SOURCE_HIST_CONT)
    orig_opt = ctx_opt_a.flat_peers[cont_idx]
    bad_db = orig_opt.db_col.copy()
    bad_db[0] += float(env.recipe_dir_plus[0, orig_opt.col_j]) + 0.05
    bad_opt = replace(orig_opt, db_col=bad_db, b_col=model.B0[:, orig_opt.col_j] + bad_db)
    bad_peers = list(ctx_opt_a.flat_peers)
    bad_peers[cont_idx] = bad_opt
    ctx_bad = replace(ctx_opt_a, flat_peers=bad_peers)
    rep_bad = verify_source_specific_recipe_options(model, ctx_bad, env, option_indices=[cont_idx])
    assert rep_bad["passed"] is False and rep_bad["continuation_directional_passed"] is False


def test_epigraph_small_envelope_and_frozen_dx_scaling() -> None:
    """Tiny product envelope and extreme-intensity frozen_dx cell must pass strict default tolerances."""
    model, env, prim_mask = _toy_mrio(seed=91)
    # Give product 3 a very small historical envelope (1e-4 of flow scale) to test epigraph scaling
    F_plus_small = env.F_plus.copy()
    F_minus_small = env.F_minus.copy()
    F_plus_small[3] = 0.05
    F_minus_small[3] = 0.05
    env_s = replace(env, F_plus=F_plus_small, F_minus=F_minus_small)

    # Mark cell 2 as frozen_dx with huge artificial intensity amplification (1e4x normal)
    fr_mask = np.zeros(model.x0.size, dtype=bool)
    fr_mask[2] = True
    pr_int = model.pressure_intensities.copy()
    pr_int[0, 2] = 1.0e5
    base_pr = pr_int @ model.x0
    W_pr = solve_adjoint_leontief_parallel(model.A0, pr_int.T, workers=1, tol=1.0e-12)
    E_fr = np.zeros((model.x0.size, 1), dtype=np.float64)
    E_fr[2, 0] = 1.0
    W_fr = solve_adjoint_leontief_parallel(model.A0, E_fr, workers=1, tol=1.0e-12)
    model_s = replace(
        model,
        pressure_intensities=pr_int,
        baseline_pressure_totals=base_pr,
        W_pressures=W_pr,
        frozen_delta_x_mask=fr_mask,
        W_frozen_dx=W_fr,
    )
    ctx_s = build_rcot_active_context(
        model_s, env_s, primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES, enforce_directional_bounds=False,
        min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
    )
    C_tgt = model_s.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_s.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_s.R.dot(model_s.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    sp = RcotLPProblemSpec(
        objective="min_common_stretch", target_matrix=C_tgt, target_rhs=rhs, W_targets=W_tgt,
    )
    res = solve_lexicographic_rcot_lp(model_s, ctx_s, env_s, sp, secondary_objective="min_recipe_turnover", workers=1)
    assert res.status == "optimal"
    assert res.validation is not None and res.validation.passed
    assert res.validation.checks["objective_agreement_ok"] is True
    assert res.validation.checks["frozen_dx_ok"] is True
    assert res.reconstructed is not None and res.reconstructed.frozen_dx_max_pressure_rel_err <= 1.0e-4


def test_pressure_fd_coeffs_exact_linear_accounting_and_fail_closed_guards() -> None:
    """Verify linear direct final-use pressure term omega^T f, refresh helper, and fail-closed checks."""
    model, env, prim_mask = _toy_mrio(seed=97)
    n_prod = len(model.product_names)
    # Add row 4 = combined GHG (same production intensity as row 0, plus direct final-use omega)
    omega = np.array([1.8, 0.0, 2.5, 0.0, 3.2, 0.0], dtype=np.float64)
    pr_int_5 = np.vstack([model.pressure_intensities, model.pressure_intensities[0:1, :]])
    W_pr_5 = np.column_stack([model.W_pressures, model.W_pressures[:, 0]])
    base_pr_5 = np.concatenate([
        model.baseline_pressure_totals,
        np.array([float(model.baseline_pressure_totals[0] + np.dot(omega, model.F0_pos))], dtype=np.float64),
    ])
    fd_coeffs = np.zeros((5, n_prod), dtype=np.float64)
    fd_coeffs[4, :] = omega

    model_comb = replace(
        model,
        pressure_intensities=pr_int_5,
        baseline_pressure_totals=base_pr_5,
        W_pressures=W_pr_5,
        pressure_names=model.pressure_names + ("ghg_combined",),
        pressure_fd_coeffs=fd_coeffs,
    )

    for comove in (False, True):
        ctx_old = build_rcot_active_context(
            model, env, primary_product_mask=prim_mask,
            recipe_sources=ALL_RECIPE_SOURCES, comove_direct_intensities=comove,
            min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
        )
        ctx_fresh = build_rcot_active_context(
            model_comb, env, primary_product_mask=prim_mask,
            recipe_sources=ALL_RECIPE_SOURCES, comove_direct_intensities=comove,
            min_peer_output=1.0, min_peer_global_share=0.0, min_nonzero_inputs=2, workers=1,
        )
        ctx_ref = refresh_rcot_context_pressures(model_comb, ctx_old)
        assert ctx_ref.pressure_fd_coeffs_digest == ctx_fresh.pressure_fd_coeffs_digest != ""
        assert np.allclose(ctx_ref.M_press_xi, ctx_fresh.M_press_xi, atol=1.0e-11)
        assert np.allclose(ctx_ref.M_press_p, ctx_fresh.M_press_p, atol=1.0e-11)
        assert np.allclose(ctx_ref.M_press_s, ctx_fresh.M_press_s, atol=1.0e-11)

        # Stale context (4 pressure rows or wrong digest) MUST fail closed
        with pytest.raises(ValueError, match="pressure rows"):
            solve_rcot_lp(
                model_comb, ctx_old, env,
                RcotLPProblemSpec(
                    objective="min_pressure", objective_pressure_idx=4,
                    target_matrix=model.R[:2, :].tocsr(),
                    target_rhs=np.zeros(2, dtype=np.float64),
                    W_targets=solve_adjoint_leontief_parallel(model.A0, model.R[:2, :].T.toarray(), workers=1),
                ),
                workers=1,
            )
        ctx_wrong_dig = replace(ctx_fresh, pressure_fd_coeffs_digest="deadbeef00000000")
        with pytest.raises(ValueError, match="pressure_fd_coeffs_digest"):
            solve_rcot_lp(
                model_comb, ctx_wrong_dig, env,
                RcotLPProblemSpec(
                    objective="min_pressure", objective_pressure_idx=4,
                    target_matrix=model.R[:2, :].tocsr(),
                    target_rhs=np.zeros(2, dtype=np.float64),
                    W_targets=solve_adjoint_leontief_parallel(model.A0, model.R[:2, :].T.toarray(), workers=1),
                ),
                workers=1,
            )

        # Minimize combined pressure (row 4) while enforcing BOTH production guard (row 0 <= 0) and combined guard
        C_tgt = model.R[:2, :].tocsr()
        W_tgt = solve_adjoint_leontief_parallel(model.A0, C_tgt.T.toarray(), workers=1)
        X0_p = np.asarray(model.R.dot(model.x0)).reshape(-1)
        rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
        sp_comb = RcotLPProblemSpec(
            objective="min_pressure",
            objective_pressure_idx=4,
            target_matrix=C_tgt,
            target_rhs=rhs,
            W_targets=W_tgt,
            common_stretch_cap=2.0,
            pressure_upper_bounds={0: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
        )
        res = solve_lexicographic_rcot_lp(
            model_comb, ctx_ref, env, sp_comb, secondary_objective="min_recipe_turnover", workers=1,
        )
        assert res.status == "optimal" and res.validation is not None and res.validation.passed
        assert res.reconstructed is not None
        dp_prod = float(res.reconstructed.delta_pressures[0])
        dp_comb = float(res.reconstructed.delta_pressures[4])
        dp_fy = float(np.dot(omega, res.reconstructed.dF_all))
        assert abs(dp_comb - (dp_prod + dp_fy)) <= 1.0e-9 * max(1.0, abs(dp_comb))
        assert dp_prod <= 1.0e-5 and dp_comb <= 1.0e-5

        # Exact f == 0 -> Delta E_Y == 0 -> Delta E_comb == Delta E_prod identically
        sp_fixed_zero = RcotLPProblemSpec(
            objective="min_pressure",
            objective_pressure_idx=4,
            target_matrix=C_tgt,
            target_rhs=np.zeros(2, dtype=np.float64),
            W_targets=W_tgt,
            fixed_fd_all=np.zeros(n_prod, dtype=np.float64),
        )
        res0 = solve_rcot_lp(model_comb, ctx_ref, env, sp_fixed_zero, workers=1)
        assert res0.status == "optimal" and res0.validation is not None and res0.validation.passed
        assert res0.reconstructed is not None
        assert float(np.max(np.abs(res0.reconstructed.dF_all))) == 0.0
        assert abs(float(res0.reconstructed.delta_pressures[4]) - float(res0.reconstructed.delta_pressures[0])) <= 1.0e-11

    # Fail-closed on nonzero omega for an unsupported product (D_fin column == 0)
    D_zero_col = model_comb.D_fin.tolil()
    D_zero_col[:, 4] = 0.0
    model_bad_unsup = replace(model_comb, D_fin=D_zero_col.tocsr())
    with pytest.raises(ValueError, match="unsupported final-demand products"):
        build_rcot_active_context(
            model_bad_unsup, env, primary_product_mask=prim_mask,
            recipe_sources=ALL_RECIPE_SOURCES, min_peer_output=1.0, min_peer_global_share=0.0,
            min_nonzero_inputs=2, workers=1,
        )

    # Fail-closed on wrong shape or non-finite omega
    with pytest.raises(ValueError, match="incompatible with"):
        build_rcot_active_context(
            replace(model_comb, pressure_fd_coeffs=np.zeros((4, n_prod))),
            env, primary_product_mask=prim_mask, workers=1,
        )
    bad_nan = fd_coeffs.copy()
    bad_nan[4, 0] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        build_rcot_active_context(
            replace(model_comb, pressure_fd_coeffs=bad_nan),
            env, primary_product_mask=prim_mask, workers=1,
        )


def test_run_linprog_highs_median_scaling_with_outlier_cost():
    """Median objective scaling must not mask O(1) columns behind a single 1e8 outlier."""
    from ecolecon_mrio.rcot import run_linprog_highs

    # Variable 0 has an extreme outlier cost (1e8); variables 1..10 have small O(1) negative costs.
    c = np.array([1.0e8] + [-1.0] * 10, dtype=np.float64)
    bounds = [(0.0, 1.0)] * 11
    res = run_linprog_highs(c, None, None, None, None, bounds, time_limit=10.0, prefer_simplex=True)
    assert res.success
    assert np.allclose(res.x, np.array([0.0] + [1.0] * 10), atol=1.0e-7)
    assert abs(float(res.fun) - (-10.0)) <= 1.0e-6

    # Sub-unit objectives must also scale up so median nonzero magnitude is O(1).
    c_small = np.array([1.0] + [-1.0e-8] * 10, dtype=np.float64)
    res_small = run_linprog_highs(c_small, None, None, None, None, bounds, time_limit=10.0, prefer_simplex=True)
    assert res_small.success
    assert np.allclose(res_small.x, np.array([0.0] + [1.0] * 10), atol=1.0e-7)
    assert abs(float(res_small.fun) - (-1.0e-7)) <= 1.0e-12


def test_solve_rcot_lp_min_pressure_median_scaling_with_outlier(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise solve_rcot_lp(objective='min_pressure') with a 1e8 outlier intensity."""
    model, env, prim_mask = _toy_mrio(seed=29)
    n = model.x0.size
    # Inject a 1e8 outlier direct intensity on one non-primary cell while keeping other cells O(1).
    pr_int = model.pressure_intensities.copy()
    pr_int[1, 3] = 1.0e8
    pr_int[2, 3] = 1.0e8 - pr_int[3, 3]
    base_pr = pr_int @ model.x0
    W_pr = solve_adjoint_leontief_parallel(model.A0, pr_int.T, workers=1, tol=1.0e-12)
    model_out = replace(model, pressure_intensities=pr_int, baseline_pressure_totals=base_pr, W_pressures=W_pr)

    ctx = build_rcot_active_context(
        model_out,
        env,
        primary_product_mask=prim_mask,
        recipe_sources=ALL_RECIPE_SOURCES,
        min_peer_output=1.0,
        min_peer_global_share=0.0,
        min_nonzero_inputs=2,
        workers=1,
    )
    C_tgt = model_out.R[:2, :].tocsr()
    W_tgt = solve_adjoint_leontief_parallel(model_out.A0, C_tgt.T.toarray(), workers=1)
    X0_p = np.asarray(model_out.R.dot(model_out.x0)).reshape(-1)
    rhs = np.array([+0.02 * X0_p[0], -0.02 * X0_p[1]], dtype=np.float64)
    spec = RcotLPProblemSpec(
        objective="min_pressure",
        objective_pressure_idx=1,
        target_matrix=C_tgt,
        target_rhs=rhs,
        W_targets=W_tgt,
        common_stretch_cap=1.5,
        pressure_upper_bounds={0: 0.0, 2: 0.0, 3: 0.0},
    )

    seen_medians: list[float] = []
    orig_highs = rcot_mod.run_linprog_highs

    def _spy_highs(c, *args, **kwargs):
        c_nz = np.abs(np.asarray(c, dtype=np.float64))
        c_nz = c_nz[c_nz > 0.0]
        if c_nz.size > 0:
            seen_medians.append(float(np.median(c_nz)))
        return orig_highs(c, *args, **kwargs)

    monkeypatch.setattr(rcot_mod, "run_linprog_highs", _spy_highs)
    res_std = solve_rcot_lp(model_out, ctx, env, spec, workers=1)
    assert res_std.status == "optimal" and res_std.validation is not None and res_std.validation.passed
    # Median nonzero objective coefficient passed from solve_rcot_lp must be ~1.0 (never crushed by max-norm).
    assert seen_medians and all(abs(m - 1.0) <= 1.0e-12 for m in seen_medians)

    # Cross-check against independent tight_polish highs-ipm optimum.
    def _tight_highs(c, *args, **kwargs):
        kwargs["tight_polish"] = True
        return orig_highs(c, *args, **kwargs)

    monkeypatch.setattr(rcot_mod, "run_linprog_highs", _tight_highs)
    res_tight = solve_rcot_lp(model_out, ctx, env, spec, workers=1)
    assert res_tight.status == "optimal" and res_tight.validation is not None and res_tight.validation.passed
    scale = max(1.0, abs(res_std.objective_value), abs(res_tight.objective_value))
    assert abs(res_std.objective_value - res_tight.objective_value) <= 1.0e-6 * scale


