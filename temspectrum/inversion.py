# -*- coding: utf-8 -*-
"""Gauss-Newton inversion in the log-spectrum / log-response domain.

The solver is a cleaned-up port of ``gauss_newton_gx_adjoint3`` from the
original ``time2FreqTEM`` project.  It solves

    phi(x) = 1/2 sum_j alpha_j || w_j (f_j(x) - y_j) ||^2
             + 1/2 lam_x || Dx (x - x_ref) ||^2
             + 1/2 lam_gx || Dg (g(x) - g_ref) ||^2

where

    x       = log(p),  p = -Re(B) or -Im(B)  (positive by construction)
    f_j(x)  = log( (A_j p)^2 )               (log-squared data)
    g(x)    = log( (D p)^2 )                 (log-squared impulse response)

and the two data sources (e.g. low moment and high moment) are fused with
either fixed weights or the MGDA / Fliege multi-objective rule.

The linear systems use the Sherman-Morrison-Woodbury identity, so the
model-space Hessian is never formed or factorised.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.linalg import LinAlgError, lu_factor, lu_solve

__all__ = ["GNResult", "difference_matrix", "solve_smw", "gauss_newton_multi"]

_TINY = 1e-300


@dataclass
class GNResult:
    """Result of one Gauss-Newton run."""

    x: np.ndarray
    covariance: np.ndarray
    rms: float
    rms_history: list[float]
    phi_data: list[float]
    phi_model: list[float]
    phi_gx: list[float]
    phi: list[float]
    residuals: list[np.ndarray]
    alphas: np.ndarray
    iterations: int
    converged: bool


def difference_matrix(n: int, order: int = 1) -> np.ndarray:
    """Finite-difference matrix on a uniform (e.g. log) grid."""
    if int(n) < 1:
        raise ValueError("n must be positive")
    if order == 0:
        return np.eye(int(n))
    if order == 1:
        return (-np.eye(n) + np.eye(n, k=1))[:-1, :]
    if order < 0:
        raise ValueError("order must be >= 0")
    return difference_matrix(n - 1, order - 1) @ difference_matrix(n, 1)


def _factor(a: np.ndarray):
    """LU factorisation with a tiny relative ridge to avoid exact singularity."""
    diag = np.diag(a).copy()
    scale = np.max(np.abs(diag)) if diag.size else 0.0
    if scale == 0.0:
        scale = max(np.max(np.abs(a)), 1.0)
    jitter = 1e-12 * scale
    try:
        return lu_factor(a + jitter * np.eye(a.shape[0]), check_finite=False)
    except LinAlgError:
        return lu_factor(a + 1e-8 * scale * np.eye(a.shape[0]), check_finite=False)


def solve_smw(J: np.ndarray, A: np.ndarray, b: np.ndarray, ridge: float = 1e-10) -> np.ndarray:
    """Solve ``(A + J.T @ J) x = b`` with the Sherman-Morrison-Woodbury identity.

    ``A`` is a small dense symmetric matrix (regularisation), ``J`` is the
    ``(n_data, n_model)`` weighted Jacobian.  Only an ``n_model x n_model``
    factorisation of ``A`` and an ``n_data x n_data`` system are needed.
    """
    A = np.asarray(A, dtype=float)
    J = np.asarray(J, dtype=float)
    b = np.asarray(b, dtype=float)
    diag = np.diag(A).copy()
    if np.all(diag == 0.0):
        A_aug = A + ridge * np.eye(A.shape[0])
    else:
        A_aug = A + ridge * np.diag(diag)
    lu = _factor(A_aug)
    x1 = lu_solve(lu, b, check_finite=False)
    x2 = lu_solve(lu, J.T, check_finite=False)
    if J.shape[0] == 0:
        return x1
    system = np.eye(J.shape[0]) + J @ x2
    try:
        correction = np.linalg.solve(system, J @ x1)
    except np.linalg.LinAlgError:  # pragma: no cover - very ill-conditioned case
        correction = np.linalg.lstsq(system, J @ x1, rcond=None)[0]
    return x1 - x2 @ correction


def _mgda_2d(u0: np.ndarray, u1: np.ndarray):
    """Minimum-norm point of the segment ``[u0, u1]`` (MGDA for two objectives)."""
    diff = u0 - u1
    denom = float(np.dot(diff, diff))
    if denom < 1e-24:
        return 0.5 * u0 + 0.5 * u1, 0.5, False
    alpha = float(np.clip(np.dot(-u1, diff) / denom, 0.0, 1.0))
    omega = alpha * u0 + (1.0 - alpha) * u1
    norm_min = min(np.linalg.norm(u0), np.linalg.norm(u1))
    stationary = np.linalg.norm(omega) < 1e-3 * max(norm_min, _TINY)
    return omega, alpha, stationary


def _strong_wolfe(merit, grad, x0, f0, direction, c1=1e-6, c2=0.9, max_iter=30):
    """Strong-Wolfe line search (same contraction strategy as the original code)."""
    x0 = np.asarray(x0, dtype=float)
    direction = np.asarray(direction, dtype=float)
    grad0 = grad(x0)
    dg0 = float(np.dot(grad0, direction))
    if not np.isfinite(dg0) or dg0 >= 0.0:
        return 1.0, False

    step = 1.0
    step_lo, f_lo, dg_lo = 0.0, f0, dg0
    step_hi, f_hi = np.inf, np.inf
    expanded = 0
    for _ in range(max_iter):
        expanded += 1
        x = x0 + step * direction
        fval = merit(x)
        if (not np.isfinite(fval)) or fval > f0 + c1 * step * dg0 or fval >= f0:
            step_hi, f_hi = step, fval
            break
        g = grad(x)
        dg = float(np.dot(g, direction))
        if abs(dg) <= -c2 * dg0:
            return step, True
        step_hi, f_hi = step_lo, f_lo
        step_lo, f_lo, dg_lo = step, fval, dg
        step *= 2.0
        if dg >= 0.0:
            break
    else:
        return step_lo, False

    for _ in range(expanded, max_iter):
        # quadratic interpolation between (step_lo, f_lo, dg_lo) and (step_hi, f_hi)
        mid = 0.5 * (step_lo + step_hi)
        diff = step_hi - step_lo
        fdiff = f_hi - f_lo
        denom = fdiff - diff * dg_lo
        if denom != 0.0:
            candidate = (fdiff * step_lo - diff * mid * dg_lo) / denom
        else:
            candidate = np.nan
        if (
            not np.isfinite(candidate)
            or candidate <= min(step_lo, step_hi)
            or candidate >= max(step_lo, step_hi)
        ):
            candidate = mid
        step = candidate
        x = x0 + step * direction
        fval = merit(x)
        if (not np.isfinite(fval)) or fval > f0 + c1 * step * dg0 or fval >= f_lo:
            step_hi, f_hi = step, fval
        else:
            g = grad(x)
            dg = float(np.dot(g, direction))
            if abs(dg) <= -c2 * dg0:
                return step, True
            if dg * (step - step_lo) >= 0.0:
                step_hi, f_hi = step_lo, f_lo
            step_lo, f_lo, dg_lo = step, fval, dg
    return step_lo, False


def _fixed_alphas(weights, n_obj: int) -> np.ndarray:
    if np.ndim(weights) == 0:
        a = np.zeros(n_obj, dtype=float)
        idx = int(weights)
        if idx < 0 or idx >= n_obj:
            raise ValueError(f"data source index {idx} out of range")
        a[idx] = 1.0
        return a
    w = np.asarray(weights, dtype=float).ravel()
    if w.size != n_obj:
        raise ValueError(f"obj_weights has length {w.size}, expected {n_obj}")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("obj_weights must be non-negative and sum to a positive value")
    return w / w.sum()


def gauss_newton_multi(
    y_list,
    weights,
    fwd_list,
    jac_list,
    g_ref,
    g_diff,
    g_fwd,
    g_jac,
    x_init,
    x_ref,
    dx_diff,
    *,
    lambda_factor: float = 1e3,
    max_iter: int = 1000,
    rms_tol: float = 1.0,
    obj_weights=None,
    rms_stop: str = "objective",
    mgda_norm: str = "raw",
    mgda_weight_mode: str = "alpha",
    mo_solver: str = "mgda",
    fliege_beta: float = 0.5,
    verbose: bool = True,
) -> GNResult:
    """Gauss-Newton solver for several data sources sharing one model.

    Parameters
    ----------
    y_list : list[ndarray]
        Observed data in log-squared form, ``log(y_obs**2)``.
    weights : list[ndarray]
        1-D weights applied to the log residuals (``1 / (2 * relative_error)``).
    fwd_list, jac_list : list[callable]
        For each data source: ``f(x) -> log((A x_p)^2)`` and its Jacobian.
    g_ref : ndarray
        Reference log-squared impulse response, ``log((D p_ref)**2)``.
    g_diff : ndarray
        Difference matrix of the impulse-response constraint.
    g_fwd, g_jac : callable
        Forward and Jacobian of the impulse-response constraint.
    x_init, x_ref : ndarray
        Initial and reference models (``log(p)``).
    dx_diff : ndarray
        Difference matrix of the spectrum smoothness constraint.
    """
    y_list = [np.asarray(y, dtype=float) for y in y_list]
    weights = [np.asarray(w, dtype=float) for w in weights]
    x_init = np.asarray(x_init, dtype=float).copy()
    x_ref = np.asarray(x_ref, dtype=float)
    n_obj = len(y_list)
    if len(weights) != n_obj or len(fwd_list) != n_obj or len(jac_list) != n_obj:
        raise ValueError("y_list, weights, fwd_list and jac_list must have equal length")
    y_len = [y.size for y in y_list]
    y_len_all = int(np.sum(y_len))

    rms_sources = (
        list(range(n_obj))
        if obj_weights is None
        else ([int(obj_weights)] if np.ndim(obj_weights) == 0 else
              [j for j, w in enumerate(np.ravel(obj_weights)) if w > 0])
    )
    if not rms_sources:
        rms_sources = list(range(n_obj))
    rms_len = sum(y_len[j] for j in rms_sources)

    x = x_init
    alphas = np.ones(n_obj, dtype=float)
    lam_x = lam_gx = 1.0
    history = {k: [] for k in ("rms", "phi_data", "phi_model", "phi_gx", "phi", "res")}
    rms_stop_history: list[float] = []
    mgda_ref = None
    mgda_frozen = None
    fliege_lam_prev = None
    converged = False

    jac0 = [jac_list[j](x_init) for j in range(n_obj)]

    if obj_weights is None:
        alphas = np.ones(n_obj, dtype=float)
        data_norm = np.linalg.norm(
            np.vstack([weights[j][:, None] * jac0[j] for j in range(n_obj)]), 2
        )
    else:
        alphas = _fixed_alphas(obj_weights, n_obj)
        data_norm = np.linalg.norm(
            np.vstack(
                [
                    np.sqrt(alphas[j]) * weights[j][:, None] * jac0[j]
                    for j in range(n_obj)
                ]
            ),
            2,
        )
    lambda_base_x = 0.5 * data_norm / max(np.linalg.norm(dx_diff), _TINY)
    lambda_base_gx = 0.5 * data_norm / max(
        np.linalg.norm(g_diff @ g_jac(x_init)), _TINY
    )

    def phi_func(xx):
        phi_data = 0.0
        for j in range(n_obj):
            res = fwd_list[j](xx) - y_list[j]
            phi_data += 0.5 * alphas[j] * np.dot(weights[j] * res, weights[j] * res)
        phi_model = 0.5 * np.dot(dx_diff @ (xx - x_ref), dx_diff @ (xx - x_ref))
        g_res = g_fwd(xx) - g_ref
        phi_gx = 0.5 * np.dot(g_diff @ g_res, g_diff @ g_res)
        return phi_data + lam_x * phi_model + lam_gx * phi_gx

    def grad_func(xx):
        grad = np.zeros_like(xx)
        for j in range(n_obj):
            res = fwd_list[j](xx) - y_list[j]
            J = jac_list[j](xx)
            grad += alphas[j] * (J.T @ (weights[j] ** 2 * res))
        g_res = g_fwd(xx) - g_ref
        Jg = g_jac(xx)
        grad += lam_x * (dx_diff.T @ (dx_diff @ (xx - x_ref)))
        grad += lam_gx * (Jg.T @ (g_diff.T @ (g_diff @ g_res)))
        return grad

    iteration = 0
    step = 1.0
    for iteration in range(max_iter):
        y_pred = [fwd_list[j](x) for j in range(n_obj)]
        res_list = [y_pred[j] - y_list[j] for j in range(n_obj)]
        sq = np.array(
            [np.dot(weights[j] * res_list[j], weights[j] * res_list[j]) for j in range(n_obj)]
        )
        phi_data = 0.5 * float(np.dot(alphas, sq))
        g_res = g_fwd(x) - g_ref
        phi_gx = 0.5 * float(np.dot(g_diff @ g_res, g_diff @ g_res))
        phi_model = 0.5 * float(
            np.dot(dx_diff @ (x - x_ref), dx_diff @ (x - x_ref))
        )

        if iteration == 0:
            lam_x = lambda_factor * lambda_base_x
            lam_gx = lambda_factor * lambda_base_gx
        else:
            prev = history["phi_data"][-1]
            improvement = (prev - phi_data) / prev if prev > 0 else 0.0
            if improvement > 0.1:
                lam_x *= 0.2
                lam_gx *= 0.3
            else:
                lam_x *= 0.95
                lam_gx *= 0.95

        phi = phi_data + lam_x * phi_model + lam_gx * phi_gx
        active_len = sum(y_len[j] for j in range(n_obj) if alphas[j] > 0) or y_len_all
        rms_obj = np.sqrt(2.0 * phi_data / active_len)
        rms_report = np.sqrt(float(np.sum(sq[rms_sources])) / rms_len)
        rms_stop = rms_report if rms_stop == "reported" else rms_obj
        if mgda_weight_mode == "alpha_over_norm" and obj_weights is None:
            rms_stop = rms_report

        history["rms"].append(float(rms_report))
        history["phi_data"].append(float(phi_data))
        history["phi_model"].append(float(phi_model))
        history["phi_gx"].append(float(phi_gx))
        history["phi"].append(float(phi))
        history["res"].append(np.concatenate([res_list[j] for j in rms_sources]))
        rms_stop_history.append(float(rms_stop))

        log = (
            f"i:{iteration:3d}, fD:{phi_data:.3e}, fM:{phi_model:.3e}, "
            f"fG:{phi_gx:.3e}, f:{phi:.3e}, RMS:{rms_report:.3f}"
        )
        if iteration > 0:
            log += f", a:{step:.2e}"

        if rms_stop < rms_tol:
            if verbose:
                print(log + ", RMS<tol")
            converged = True
            break
        if iteration > 2 and np.isclose(
            rms_stop, rms_stop_history[iteration - 3], atol=1e-8, rtol=1e-3
        ):
            if verbose:
                print(log + ", RMS stalled")
            converged = True
            break
        if iteration > 1 and np.isclose(
            rms_stop, rms_stop_history[iteration - 2], atol=1e-8, rtol=1e-3
        ):
            lam_x *= 5.0
            lam_gx *= 5.0

        J = [jac_list[j](x) for j in range(n_obj)]
        grad_d = [J[j].T @ (weights[j] ** 2 * res_list[j]) for j in range(n_obj)]
        ls_merit = ls_grad = ls_fx0 = None
        is_stationary = False

        if obj_weights is None and mo_solver == "fliege" and n_obj == 2:
            Jg = g_jac(x)
            reg_mat = lam_x * (dx_diff.T @ dx_diff) + lam_gx * (
                Jg.T @ (g_diff.T @ g_diff @ Jg)
            )
            reg_grad = lam_x * (dx_diff.T @ (dx_diff @ (x - x_ref))) + lam_gx * (
                Jg.T @ (g_diff.T @ (g_diff @ g_res))
            )
            g_obj = [grad_d[i] + reg_grad for i in range(2)]

            def hess_vec(dvec, i):
                return J[i].T @ (weights[i] ** 2 * (J[i] @ dvec)) + reg_mat @ dvec

            def eval_step(lam):
                w = (lam, 1.0 - lam)
                blocks = [
                    np.sqrt(w[i]) * weights[i][:, None] * J[i] for i in range(2)
                ]
                WJ = np.vstack(blocks)
                dvec = solve_smw(WJ, reg_mat, -(w[0] * g_obj[0] + w[1] * g_obj[1]))
                q = [
                    g_obj[i] @ dvec + 0.5 * dvec @ hess_vec(dvec, i) for i in range(2)
                ]
                return dvec, q

            eps = 1e-6
            _, q_lo = eval_step(eps)
            _, q_hi = eval_step(1.0 - eps)
            f_lo = q_lo[0] - q_lo[1]
            f_hi = q_hi[0] - q_hi[1]
            if f_lo * f_hi > 0.0:
                lam = eps if max(q_lo) <= max(q_hi) else 1.0 - eps
            else:
                a, b, fa = eps, 1.0 - eps, f_lo
                for _ in range(40):
                    mid = 0.5 * (a + b)
                    _, q_mid = eval_step(mid)
                    fm = q_mid[0] - q_mid[1]
                    if fa * fm <= 0.0:
                        b = mid
                    else:
                        a, fa = mid, fm
                lam = 0.5 * (a + b)
            if fliege_beta > 0.0 and fliege_lam_prev is not None:
                lam = (1.0 - fliege_beta) * lam + fliege_beta * fliege_lam_prev
            fliege_lam_prev = lam
            _, _, is_stationary = _mgda_2d(g_obj[0], g_obj[1])
            alphas = np.array([lam, 1.0 - lam])

            def fi(xx, i):
                ri = fwd_list[i](xx) - y_list[i]
                reg = 0.5 * lam_x * np.dot(
                    dx_diff @ (xx - x_ref), dx_diff @ (xx - x_ref)
                ) + 0.5 * lam_gx * np.dot(
                    g_diff @ (g_fwd(xx) - g_ref), g_diff @ (g_fwd(xx) - g_ref)
                )
                return 0.5 * np.dot(weights[i] * ri, weights[i] * ri) + reg

            f_cur = [fi(x, i) for i in range(2)]
            active = int(np.argmax(f_cur))

            def merit(xx):
                return fi(xx, active)

            def merit_grad(xx):
                Ji = jac_list[active](xx)
                ri = fwd_list[active](xx) - y_list[active]
                Jgx = g_jac(xx)
                return (
                    Ji.T @ (weights[active] ** 2 * ri)
                    + lam_x * (dx_diff.T @ (dx_diff @ (xx - x_ref)))
                    + lam_gx
                    * (Jgx.T @ (g_diff.T @ (g_diff @ (g_fwd(xx) - g_ref))))
                )

            ls_merit, ls_grad, ls_fx0 = merit, merit_grad, f_cur[active]
            alpha0 = lam
            w_step = alphas.copy()
            is_stationary = False
        elif obj_weights is None:
            if n_obj == 2:
                g0, g1 = grad_d
                n0 = max(np.linalg.norm(g0), 1e-30)
                n1 = max(np.linalg.norm(g1), 1e-30)
                if mgda_norm == "raw":
                    scale = (1.0, 1.0)
                elif mgda_norm == "init":
                    if mgda_ref is None:
                        mgda_ref = (n0, n1)
                    scale = mgda_ref
                elif mgda_norm == "count":
                    scale = (float(max(y_len[0], 1)), float(max(y_len[1], 1)))
                else:  # unit and unknown
                    scale = (n0, n1)
                u0, u1 = g0 / scale[0], g1 / scale[1]
                if mgda_norm == "a0" and mgda_frozen is not None:
                    alpha0, is_stationary = mgda_frozen, False
                else:
                    _, alpha0, is_stationary = _mgda_2d(u0, u1)
                    if mgda_norm == "a0":
                        mgda_frozen = alpha0
                alphas = np.array([alpha0, 1.0 - alpha0])
                if mgda_weight_mode in ("alpha_over_norm", "direction_only"):
                    w_step = np.array([alphas[0] / scale[0], alphas[1] / scale[1]])
                else:
                    w_step = alphas.copy()
            else:
                alphas = np.ones(n_obj, dtype=float) / n_obj
                w_step = alphas.copy()
                alpha0 = alphas[0]
                is_stationary = False
        else:
            alphas = _fixed_alphas(obj_weights, n_obj)
            w_step = alphas.copy()
            alpha0 = alphas[0]
            is_stationary = False

        grad_w = (
            w_step
            if mgda_weight_mode in ("alpha_over_norm", "direction_only")
            else alphas
        )
        hess_w = alphas.copy() if mgda_weight_mode == "direction_only" else w_step
        if mgda_weight_mode == "alpha_over_norm" and obj_weights is None:
            alphas = w_step.copy()

        gradient = sum(grad_w[j] * grad_d[j] for j in range(n_obj))
        log += f",a0:{alpha0:.2f}"
        if is_stationary:
            if verbose:
                print(log + ", Pareto stationary")
            converged = True
            break
        if verbose:
            print(log)

        Jg = g_jac(x)
        gradient += lam_x * (dx_diff.T @ (dx_diff @ (x - x_ref)))
        gradient += lam_gx * (Jg.T @ (g_diff.T @ (g_diff @ g_res)))

        hess_blocks = [
            np.sqrt(hess_w[j]) * weights[j][:, None] * J[j] for j in range(n_obj)
        ]
        WJ = np.vstack(hess_blocks)
        reg_mat = lam_x * (dx_diff.T @ dx_diff) + lam_gx * (
            Jg.T @ (g_diff.T @ g_diff @ Jg)
        )
        direction = solve_smw(WJ, reg_mat, -gradient)

        if ls_merit is not None:
            step, ok = _strong_wolfe(
                ls_merit, ls_grad, x, ls_fx0, direction
            )
        else:
            step, ok = _strong_wolfe(phi_func, grad_func, x, phi, direction)
        if ok:
            x = x + step * direction
        else:
            lam_x *= 10.0
            lam_gx *= 10.0

    # final covariance (inverse of the Gauss-Newton Hessian)
    J = [jac_list[j](x) for j in range(n_obj)]
    Jg = g_jac(x)
    blocks = [
        np.sqrt(alphas[j]) * weights[j][:, None] * J[j] for j in range(n_obj)
    ]
    WJ = np.vstack(blocks)
    reg_mat = lam_x * (dx_diff.T @ dx_diff) + lam_gx * (
        Jg.T @ (g_diff.T @ g_diff @ Jg)
    )
    covariance = solve_smw(WJ, reg_mat, np.eye(x.size))

    return GNResult(
        x=x,
        covariance=covariance,
        rms=history["rms"][-1],
        rms_history=history["rms"],
        phi_data=history["phi_data"],
        phi_model=history["phi_model"],
        phi_gx=history["phi_gx"],
        phi=history["phi"],
        residuals=history["res"],
        alphas=alphas,
        iterations=iteration + 1,
        converged=converged,
    )
