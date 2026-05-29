# solver.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import time
import numpy as onp
import jax
import jax.numpy as jnp

# Optional imports; only used if methods are chosen
try:
    from jaxopt import LBFGS as JAXOPT_LBFGS
except Exception:
    JAXOPT_LBFGS = None

try:
    from scipy.optimize import minimize as scipy_minimize
except Exception:
    scipy_minimize = None

# For CG on implicit Hessian-vector products
try:
    from jax.scipy.sparse.linalg import cg as jax_cg
except Exception:
    jax_cg = None


@dataclass
class SolverConfig:
    method: str = "jaxopt_lbfgs"            # "jaxopt_lbfgs" | "scipy_lbfgsb" | "newton_jvp"
    maxiter: int = 100000
    tol: float = 1e-5                        # stop when ||grad|| < tol
    history_size: int = 20
    verbose: bool = False
    implicit_diff: bool = False
    linesearch: str = "backtracking"

    # SciPy
    scipy_gtol: float = 1e-10

    # Newton-JVP params
    newton_damping: float = 1e-4            # a bit larger default helps CG conditioning
    newton_cg_tol: float = 1e-4             # base tol, scaled by sqrt(||g||)
    newton_cg_maxiter: int = 200
    newton_ls_c1: float = 1e-4              # Armijo
    newton_ls_beta: float = 0.5
    newton_max_backtracks: int = 15
    newton_use_linesearch: bool = True      # set False to try unit steps (trust LM damping)
    newton_cg_warmstart: bool = True        # reuse last p as x0 for CG

def _compute_free_idx(fixed_dof_mask: jnp.ndarray) -> onp.ndarray:
    return onp.where(onp.array(fixed_dof_mask).ravel() == 1)[0]


def _make_packers(init_points: jnp.ndarray, free_idx_np: onp.ndarray):
    full0 = jnp.asarray(init_points).reshape(-1)
    free_idx = jnp.asarray(free_idx_np)

    @jax.jit
    def inflate(z_flat: jnp.ndarray) -> jnp.ndarray:
        full = full0.at[free_idx].set(z_flat)
        return full.reshape(init_points.shape)

    def deflate(full_points: jnp.ndarray) -> jnp.ndarray:
        return jnp.asarray(full_points).reshape(-1)[free_idx]

    z0 = onp.asarray(full0)[free_idx_np]
    return inflate, deflate, z0


def _make_loss_over_z(
    energy_fn: Callable[[jnp.ndarray], jnp.ndarray],
    fixed_dof_mask: jnp.ndarray,
    inflate: Callable[[jnp.ndarray], jnp.ndarray],
):
    fixed_dof_mask = jnp.asarray(fixed_dof_mask)

    @jax.jit
    def loss_over_z(z_flat: jnp.ndarray):
        pts = inflate(z_flat)
        val, grad_pts = jax.value_and_grad(energy_fn)(pts)
        grad_pts = grad_pts * fixed_dof_mask
        grad_z = grad_pts.reshape(-1)[onp.where(onp.array(fixed_dof_mask).ravel() == 1)[0]]
        return val, grad_z

    return loss_over_z


# def _newton_jvp_solve(
#     energy_fn: Callable[[jnp.ndarray], jnp.ndarray],
#     inflate: Callable[[jnp.ndarray], jnp.ndarray],
#     z0: jnp.ndarray,
#     cfg: SolverConfig,
# ) -> Tuple[jnp.ndarray, Dict]:
#     if jax_cg is None:
#         raise ImportError("jax.scipy.sparse.linalg.cg is required for 'newton_jvp'.")
#
#     # Reduced objective over free DOFs
#     @jax.jit
#     def f(z):
#         return energy_fn(inflate(z))
#
#     val_and_grad_f = jax.jit(jax.value_and_grad(f))
#     grad_f = jax.jit(jax.grad(f))
#
#     def backtracking(z, p, fz, gTp):
#         # Python-side line search calling jitted f(); cheap after first compile.
#         step = 1.0
#         for _ in range(cfg.newton_max_backtracks):
#             z_new = z + step * p
#             f_new = float(f(z_new))
#             if f_new <= fz + cfg.newton_ls_c1 * step * gTp:
#                 return z_new, f_new, step
#             step *= cfg.newton_ls_beta
#         # Fall back to very small step
#         z_new = z + step * p
#         return z_new, float(f(z_new)), step
#
#     z = jnp.asarray(z0)
#     t0 = time.time()
#     status = 1
#     message = "Reached maxiter"
#     total_cg_iters = 0
#     prev_p = None
#
#     for it in range(cfg.maxiter):
#         fz, g = val_and_grad_f(z)
#         gnorm = float(jnp.linalg.norm(g))
#         if cfg.verbose and (it % 10 == 0 or it < 3):
#             print(f"[newton] it={it} f={float(fz):.6e} ||g||={gnorm:.6e}")
#
#         if gnorm < cfg.tol:
#             status = 0
#             message = "Converged (gradient norm)"
#             break
#
#         # Linearize grad once at current z → fast HVPs inside CG
#         _, jvp_lin = jax.linearize(grad_f, z)
#
#         lam = cfg.newton_damping
#
#         def matvec(v):
#             return jvp_lin(v) + lam * v
#
#         # Inexact Newton: looser CG tol when far; tighter near solution
#         cg_tol_k = min(0.5, (gnorm ** 0.5)) * cfg.newton_cg_tol
#
#         # Warm-start CG if enabled and shape matches
#         x0 = prev_p if (cfg.newton_cg_warmstart and prev_p is not None and prev_p.shape == g.shape) else None
#
#         p, cg_info = jax_cg(matvec, -g, tol=cg_tol_k, maxiter=cfg.newton_cg_maxiter, x0=x0)
#         # jax_cg returns info=0 on convergence; iterations aren’t returned, so we approximate accounting:
#         total_cg_iters += cfg.newton_cg_maxiter if cg_info != 0 else 0
#
#         # Ensure descent (if matvec not PD, p might not be a descent direction). If not, bump damping.
#         gTp = float(jnp.dot(g, p))
#         if gTp > 0.0:
#             # Increase damping and recompute p once (cheap vs many backtracks)
#             lam = max(lam * 10.0, 1e-12)
#             def matvec_damped(v):
#                 return jvp_lin(v) + lam * v
#             p, cg_info = jax_cg(matvec_damped, -g, tol=cg_tol_k, maxiter=cfg.newton_cg_maxiter, x0=None)
#             gTp = float(jnp.dot(g, p))
#
#         if cfg.newton_use_linesearch:
#             z_next, fz_new, step = backtracking(z, p, float(fz), gTp)
#         else:
#             # Trust the LM step; optionally clamp step if overshooting
#             z_next = z + p
#             fz_new = float(f(z_next))
#             if fz_new > float(fz):  # simple safeguard
#                 z_next, fz_new, _ = backtracking(z, p, float(fz), gTp)
#
#         # Simple damping schedule: if we take a large step with decrease → reduce damping
#         if fz_new < float(fz) and abs(gTp) > 0 and cfg.newton_damping > 1e-12:
#             cfg.newton_damping = max(cfg.newton_damping * 0.3, 1e-12)
#         else:
#             cfg.newton_damping = min(cfg.newton_damping * 3.0, 1e2)  # keep bounded
#
#         prev_p = p
#         z = z_next
#
#     t1 = time.time()
#     info = {
#         "method": "newton_jvp",
#         "n_iter": it + 1 if 'it' in locals() else 0,
#         "status": status,
#         "message": message,
#         "opt_val": float(f(z)),
#         "runtime": t1 - t0,
#         "total_cg_iters": total_cg_iters,
#         "damping_final": cfg.newton_damping,
#     }
#     return z, info
def _newton_jvp_solve(
    energy_fn: Callable[[jnp.ndarray], jnp.ndarray],
    inflate: Callable[[jnp.ndarray], jnp.ndarray],
    z0: jnp.ndarray,
    cfg: SolverConfig,
) -> Tuple[jnp.ndarray, Dict]:
    if jax_cg is None:
        raise ImportError("jax.scipy.sparse.linalg.cg is required for 'newton_jvp'.")

    import time
    t_overall0 = time.perf_counter()

    # Reduced objective over free DOFs (jitted once)
    @jax.jit
    def f(z):
        return energy_fn(inflate(z))

    val_and_grad_f = jax.jit(jax.value_and_grad(f))
    grad_f = jax.jit(jax.grad(f))

    # metrics
    f_calls = 0
    total_t_valgrad = 0.0
    total_t_linearize = 0.0
    total_t_cg = 0.0
    total_t_linesearch = 0.0
    total_t_misc = 0.0
    total_backtracks = 0
    total_cg_iters = 0          # we still approximate (cg doesn't expose iters)
    cg_fail_count = 0

    def backtracking(z, p, fz, gTp):
        nonlocal f_calls, total_backtracks
        step = 1.0
        for _ in range(cfg.newton_max_backtracks):
            z_new = z + step * p
            t0 = time.perf_counter()
            f_new = float(f(z_new)); f_calls += 1
            t1 = time.perf_counter()
            # accumulate in caller (we’ll return the durations)
            if f_new <= fz + cfg.newton_ls_c1 * step * gTp:
                total_backtracks += 1  # count the accepted one as a backtrack too
                return z_new, f_new, step, (t1 - t0)
            step *= cfg.newton_ls_beta
            total_backtracks += 1
        z_new = z + step * p
        t0 = time.perf_counter()
        f_new = float(f(z_new)); f_calls += 1
        t1 = time.perf_counter()
        return z_new, f_new, step, (t1 - t0)

    # Warm the jitted funcs once to separate compile time from iteration timing
    _ = f(z0); f_calls += 1
    _ = grad_f(z0)

    z = jnp.asarray(z0)
    status = 1
    message = "Reached maxiter"
    prev_p = None

    for it in range(cfg.maxiter):
        # f & grad
        t0 = time.perf_counter()
        fz, g = val_and_grad_f(z); f_calls += 1
        t1 = time.perf_counter()
        total_t_valgrad += (t1 - t0)

        gnorm = float(jnp.linalg.norm(g))
        if cfg.verbose and (it % 10 == 0 or it < 3):
            print(f"[newton] it={it} f={float(fz):.6e} ||g||={gnorm:.6e}")

        if gnorm < cfg.tol:
            status = 0
            message = "Converged (gradient norm)"
            break

        # linearize grad once → compiled HVP for this z
        t0 = time.perf_counter()
        _, jvp_lin = jax.linearize(grad_f, z)
        t1 = time.perf_counter()
        total_t_linearize += (t1 - t0)

        lam = cfg.newton_damping
        def matvec(v):  # HVP + damping
            return jvp_lin(v) + lam * v

        cg_tol_k = min(0.5, (gnorm ** 0.5)) * cfg.newton_cg_tol
        x0 = prev_p if (cfg.newton_cg_warmstart and prev_p is not None and prev_p.shape == g.shape) else None

        # CG solve
        t0 = time.perf_counter()
        p, cg_info = jax_cg(matvec, -g, tol=cg_tol_k, maxiter=cfg.newton_cg_maxiter, x0=x0)
        t1 = time.perf_counter()
        total_t_cg += (t1 - t0)
        if cg_info != 0:
            cg_fail_count += 1
            total_cg_iters += cfg.newton_cg_maxiter
        # descent check; if not, bump damping once and redo CG quickly
        gTp = float(jnp.dot(g, p))
        if gTp > 0.0:
            lam = max(lam * 10.0, 1e-12)
            def matvec_damped(v):
                return jvp_lin(v) + lam * v
            t0 = time.perf_counter()
            p, cg_info = jax_cg(matvec_damped, -g, tol=cg_tol_k, maxiter=cfg.newton_cg_maxiter, x0=None)
            t1 = time.perf_counter()
            total_t_cg += (t1 - t0)
            if cg_info != 0:
                cg_fail_count += 1
                total_cg_iters += cfg.newton_cg_maxiter
            gTp = float(jnp.dot(g, p))

        # line search / step accept
        if cfg.newton_use_linesearch:
            t0 = time.perf_counter()
            z_next, fz_new, step, t_eval = backtracking(z, p, float(fz), gTp)
            t1 = time.perf_counter()
            total_t_linesearch += (t1 - t0) + t_eval
        else:
            t0 = time.perf_counter()
            z_next = z + p
            fz_new = float(f(z_next)); f_calls += 1
            t1 = time.perf_counter()
            total_t_linesearch += (t1 - t0)
            if fz_new > float(fz):
                t0 = time.perf_counter()
                z_next, fz_new, step, t_eval = backtracking(z, p, float(fz), gTp)
                t1 = time.perf_counter()
                total_t_linesearch += (t1 - t0) + t_eval

        # damping schedule
        t0 = time.perf_counter()
        if fz_new < float(fz) and abs(gTp) > 0 and cfg.newton_damping > 1e-12:
            cfg.newton_damping = max(cfg.newton_damping * 0.3, 1e-12)
        else:
            cfg.newton_damping = min(cfg.newton_damping * 3.0, 1e2)
        prev_p = p
        z = z_next
        t1 = time.perf_counter()
        total_t_misc += (t1 - t0)

    t_overall1 = time.perf_counter()
    info = {
        "method": "newton_jvp",
        "n_iter": it + 1 if 'it' in locals() else 0,
        "status": status,
        "message": message,
        "opt_val": float(f(z)),
        "runtime": t_overall1 - t_overall0,
        "total_cg_iters": total_cg_iters,
        "damping_final": cfg.newton_damping,
        "cg_fail_count": cg_fail_count,
        "f_calls": f_calls,
        "backtracks": total_backtracks,
        "timing": {
            "valgrad_total_s": total_t_valgrad,
            "linearize_total_s": total_t_linearize,
            "cg_total_s": total_t_cg,
            "linesearch_total_s": total_t_linesearch,
            "misc_total_s": total_t_misc,
            "per_iter_avg_s": {
                "valgrad": total_t_valgrad / max(1, it + 1),
                "linearize": total_t_linearize / max(1, it + 1),
                "cg": total_t_cg / max(1, it + 1),
                "linesearch": total_t_linesearch / max(1, it + 1),
                "misc": total_t_misc / max(1, it + 1),
            },
        },
    }
    return z, info


def solve(
    energy_fn: Callable[[jnp.ndarray], jnp.ndarray],
    fixed_dof_mask: jnp.ndarray,
    init_points: jnp.ndarray,
    config: SolverConfig = SolverConfig(),
) -> Tuple[jnp.ndarray, Dict]:
    """
    Runs the chosen solver on the FREE DOFs only (fixed remain at their initial positions).
    Returns (opt_points, info)
    """
    fixed_dof_mask = jnp.asarray(fixed_dof_mask)
    init_points = jnp.asarray(init_points)

    free_idx_np = _compute_free_idx(fixed_dof_mask)
    inflate, deflate, z0_np = _make_packers(init_points, free_idx_np)
    z0 = jnp.asarray(z0_np)

    # ---- JAXopt L-BFGS ----
    if config.method.lower() == "jaxopt_lbfgs":
        if JAXOPT_LBFGS is None:
            raise ImportError("jaxopt is not available but method='jaxopt_lbfgs' was requested.")
        loss_over_z = _make_loss_over_z(energy_fn, fixed_dof_mask, inflate)
        solver = JAXOPT_LBFGS(
            fun=loss_over_z,
            value_and_grad=True,
            has_aux=False,
            maxiter=config.maxiter,
            tol=config.tol,
            history_size=config.history_size,
            verbose=config.verbose,
            implicit_diff=config.implicit_diff,
            linesearch=config.linesearch,
        )
        t0 = time.time()
        z_opt, state = solver.run(z0)
        t1 = time.time()
        opt_pts = inflate(z_opt)
        info = {
            "method": "jaxopt_lbfgs",
            "n_iter": int(state.iter_num),
            "status": int(getattr(state, "status", 0)),
            "message": getattr(state, "error", None),
            "opt_val": float(energy_fn(opt_pts)),
            "runtime": t1 - t0,
        }
        return opt_pts, info

    # ---- SciPy L-BFGS-B (free DOFs only) ----
    elif config.method.lower() == "scipy_lbfgsb":
        if scipy_minimize is None:
            raise ImportError("SciPy is not available but method='scipy_lbfgsb' was requested.")

        def fun_scipy(z_flat_np: onp.ndarray) -> float:
            z_flat = jnp.asarray(z_flat_np)
            pts = inflate(z_flat)
            return float(energy_fn(pts))

        def jac_scipy(z_flat_np: onp.ndarray) -> onp.ndarray:
            z_flat = jnp.asarray(z_flat_np)
            pts = inflate(z_flat)
            val, grad_pts = jax.value_and_grad(energy_fn)(pts)
            grad_pts = grad_pts * fixed_dof_mask
            grad_z = onp.asarray(grad_pts.reshape(-1)[free_idx_np])
            return grad_z

        t0 = time.time()
        res = scipy_minimize(
            fun=fun_scipy,
            x0=onp.asarray(z0),
            jac=jac_scipy,
            method="L-BFGS-B",
            options={
                "maxiter": config.maxiter,
                "gtol": config.scipy_gtol,
                "disp": config.verbose,
            },
        )
        t1 = time.time()

        z_opt = jnp.asarray(res.x)
        opt_pts = inflate(z_opt)
        info = {
            "method": "scipy_lbfgsb",
            "n_iter": int(getattr(res, "nit", -1)),
            "status": int(getattr(res, "status", -1)),
            "message": getattr(res, "message", None),
            "opt_val": float(energy_fn(opt_pts)),
            "runtime": t1 - t0,
        }
        return opt_pts, info

    # ---- Newton (JVP) ----
    elif config.method.lower() == "newton_jvp":
        z_opt, info = _newton_jvp_solve(energy_fn, inflate, z0, config)
        opt_pts = inflate(z_opt)
        return opt_pts, info

    else:
        raise ValueError(f"Unknown method '{config.method}'. Use 'jaxopt_lbfgs', 'scipy_lbfgsb', or 'newton_jvp'.")
