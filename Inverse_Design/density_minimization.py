import os, jax
print("devices:", jax.devices())
print("OMP_NUM_THREADS=", os.getenv("OMP_NUM_THREADS"))
import jax
import jax.numpy as jnp
import numpy as onp
from mesh import generate_equilateral_mesh
from utils import build_edge_to_triangle_map, classify_edge_angles
from geometry import compute_edge_lengths, compute_hinge_curvatures_ad
from contraction import make_preferred_length_curvature, get_equilibrium_length, get_curvature, timoshenko_curvature, get_EI
from energy import total_energy_with_M
# from visualize import visualize_mesh_3views
from solver import solve, SolverConfig
from density import make_point_energy_grad, solve_points_given_M, grad_p_of_energy, adjoint_grad_M
jax.config.update("jax_enable_x64", True)
# from scipy.optimize import minimize
from jax.scipy.sparse.linalg import cg
import jax.scipy.linalg as jsl
from jax.scipy.sparse.linalg import gmres
import jaxopt

n = 50
contraction_ratio = -0.20
points, edges, triangles = generate_equilateral_mesh(
    n)  # Points (n_point, 3), Edges (n_edges, 2), Triangle (n_triangle, 3)
N = points.shape[0]
fixed_dof_mask = jnp.ones((N, 3))
fixed_dof_mask = fixed_dof_mask.at[n * n // 2 + n // 2, :].set(0)
fixed_dof_mask = fixed_dof_mask.at[n * n // 2 + n // 2 + 1, 1:].set(0)
fixed_dof_mask = fixed_dof_mask.at[n * n // 2 + n // 2 + n, 2].set(0)

edge_to_tri_map = build_edge_to_triangle_map(edges, triangles)  # Dictionary: maps the edge to two triangles
edge_classes = classify_edge_angles(points, edges,
                                    edge_to_tri_map)  # Dictionary: classifies the edges to 3 classes, 0, 60, 120

E = edges.shape[0]
tri_map = onp.full((E, 2), -1, dtype=onp.int32)
for e_idx, tri_list in edge_to_tri_map.items():
    for j, t in enumerate(tri_list):
        tri_map[e_idx, j] = t
tri_map = jnp.array(tri_map)
interior_mask = jnp.array(
    [1.0 if len(edge_to_tri_map[i]) == 2 else 0.0
     for i in range(edges.shape[0])],
    dtype=jnp.float32
)

E1 = 10
E2 = 1
a1 = 0.1
a2 = 0.1
physical_prop = (E1, E2, a1, a2)
deq = 1

Cs = E1 * a1 + E2 * a2  # rho*E1*a1+E2*a2
Cb = get_EI(physical_prop)  #
noise_scale = 1e-4
key = jax.random.PRNGKey(1111)
noise = noise_scale * jax.random.normal(key, points.shape)
init_points = points + noise * fixed_dof_mask

M_pref = jnp.ones((n*n,), dtype=jnp.float64)*0.01
M_pref = M_pref.at[(n//2)*n:].set(1.0)
cfg = SolverConfig(
    method="jaxopt_lbfgs",   # "jaxopt_lbfgs" or "scipy_lbfgsb"
    maxiter=100000,
    tol=1e-7,
    history_size=20,
    verbose=False,
    implicit_diff=False,
    linesearch="backtracking",
    scipy_gtol=1e-10,
)

opt_pts, info = solve_points_given_M(init_points=init_points, n=n, points = points, fixed_dof_mask = fixed_dof_mask, edges = edges, triangles = triangles, tri_map = tri_map, edge_to_tri_map=edge_to_tri_map,edge_classes=edge_classes, physical_prop= physical_prop, Cs= Cs, Cb =Cb, contraction_ratio=contraction_ratio, M_pref = M_pref, config = cfg)
onp.save("target_pts_50.npy", onp.array(opt_pts))


def _flatten_pts(P):  return P.reshape(-1)
def _unflatten_pts(x, ref=points): return x.reshape(ref.shape)

def point_energy(P, M_nodes):
    return total_energy_with_M(
        n, P, edges, triangles, tri_map, edge_to_tri_map, edge_classes,
        physical_prop, Cs, Cb, deq, contraction_ratio, M_nodes=M_nodes
    )
def energy_fn_for_grad(P, M_nodes):
    return total_energy_with_M(
        n, P, edges, triangles, tri_map, edge_to_tri_map, edge_classes,
        physical_prop, Cs, Cb, deq, contraction_ratio, M_nodes=M_nodes
    )

# Jitted value+grad wrt P, with M_nodes as a *normal* dynamic arg
point_energy_vg = jax.jit(
    jax.value_and_grad(point_energy, argnums=0)
)

def value_and_grad_masked(P, M_nodes):
    """Non-jitted wrapper that just applies the fixed_dof_mask to grad."""
    val, g_full = point_energy_vg(P, M_nodes)
    g_mask = g_full * fixed_dof_mask
    return val, g_mask


def masked_value_and_grad_fn(P, M_nodes):
    val, g_full = point_energy_vg(P, M_nodes)
    g_masked = g_full * fixed_dof_mask  # Apply the mask (Globals: fixed_dof_mask)
    return val, g_masked

mask_flat = (fixed_dof_mask.reshape(-1))  # 1 for free dof, 0 for fixed

@jax.jit
def hessian_vector_product(P, M_nodes, v_flat, mask_flat):
    # Unflatten v
    v = v_flat.reshape(P.shape)

    # 1. Apply mask to v (force fixed DOFs to 0 movement)
    v = v * fixed_dof_mask  # using the global fixed_dof_mask

    primals = (P, M_nodes)
    tangents = (v, jnp.zeros_like(M_nodes))  # We only perturb P

    def grad_fun(p, m):
        return jax.grad(energy_fn_for_grad, argnums=0)(p, m)

    # jvp of the gradient is the HVP
    _, hv = jax.jvp(grad_fun, primals, tangents)

    # 4. Mask the result again
    hv = hv * fixed_dof_mask
    return hv.reshape(-1)


@jax.jit
def get_safe_hessian_diagonal(P, M_nodes, mask_flat):
    N_dofs = P.size
    basis_vectors = jnp.eye(N_dofs)

    def grad_fun(p):
        return jax.grad(energy_fn_for_grad, argnums=0)(p, M_nodes)

    def compute_diag_element(v):
        v_shaped = v.reshape(P.shape)
        _, Hv = jax.jvp(grad_fun, (P,), (v_shaped,))
        return jnp.dot(Hv.flatten(), v)

    raw_diag = jax.vmap(compute_diag_element)(basis_vectors)
    # Use abs() to handle negative curvature on diagonal
    safe_diag = jnp.abs(raw_diag) + 1e-4
    final_diag = jnp.where(mask_flat > 0.5, safe_diag, 1.0)
    return final_diag

# -----------------------------------------------------------------------------
# GMRES Solver (Robust to Indefinite/Buckling matrices)
# -----------------------------------------------------------------------------
@jax.jit
def solve_adjoint_step_gmres(p_star, M_nodes, target_pts, mask_flat, lam_init=None):
    # 1. RHS
    rhs_flat = (p_star.reshape(-1) - target_pts.reshape(-1)) * mask_flat

    # 2. Preconditioner
    diag_vals = get_safe_hessian_diagonal(p_star, M_nodes, mask_flat)
    inv_diag = 1.0 / diag_vals

    def precond_matvec(v):
        return v * inv_diag

    # 3. Linear Operator
    # We increase the regularization slightly (1e-6) to help GMRES with singular modes
    def matvec(v):
        return hessian_vector_product(p_star, M_nodes, v, mask_flat) + 1e-6 * v * mask_flat

    # 4. Solver: Switch to GMRES
    if lam_init is None:
        lam_init = jnp.zeros_like(rhs_flat)

    # GMRES arguments:
    # restart: dimensionality of Krylov subspace (20-100 is typical)
    # maxiter: number of restarts allowed
    lam_flat, info = gmres(
        matvec,
        rhs_flat,
        x0=lam_init,
        M=precond_matvec,
        tol=1e-6,
        restart=50,
        maxiter=100
    )

    # 5. Residual Check
    final_lhs = matvec(lam_flat)
    final_resid = final_lhs - rhs_flat
    resid_norm = jnp.linalg.norm(final_resid)

    # 6. VJP (Standard)
    def grad_P_only(p, m):
        return jax.grad(energy_fn_for_grad, argnums=0)(p, m)

    lam_reshaped = lam_flat.reshape(p_star.shape)
    _, pullback = jax.vjp(lambda m: grad_P_only(p_star, m), M_nodes)
    (Jtlam_M,) = pullback(lam_reshaped)

    grad_M = -Jtlam_M
    cost = 0.5 * jnp.dot(rhs_flat, rhs_flat)

    info_dict = {
        "cg_iters": info, # In GMRES, info is exit code (0=converged)
        "cg_resid": resid_norm
    }

    return cost, grad_M, lam_flat, info_dict


@jax.jit
def solve_adjoint_step_dense(p_star, M_nodes, target_pts, mask_flat):
    # 1. RHS on free DOFs
    rhs_flat = (p_star.reshape(-1) - target_pts.reshape(-1)) * mask_flat

    # 2. Compute full Hessian explicitly
    def grad_fun(p, m):
        return jax.grad(energy_fn_for_grad, argnums=0)(p, m)

    H_full = jax.jacfwd(grad_fun, argnums=0)(p_star, M_nodes)

    dim = p_star.shape[0] * 3
    H_flat = H_full.reshape(dim, dim)
    # print(H_flat.shape)
    # print(jnp.linalg.cond(H_flat))

    # 3. Apply Masking
    I = jnp.eye(dim)
    mask_diag = jnp.diag(mask_flat)

    # Zero out rows/cols of fixed DOFs, Keep free DOFs
    # Increased regularization slightly to 1e-6 for stability
    H_active = mask_diag @ H_flat @ mask_diag + 1e-6 * I

    # Set fixed DOF diagonals to 1.0
    H_final = H_active + (I - mask_diag)
    #
    # print(f"Condition number AFTER masking: {jnp.linalg.cond(H_final)}")
    # print("Computing eigenvalues...")
    # evals = jnp.linalg.eigvalsh(H_final)
    #
    # # 2. Print Smallest 10
    # print("\n--- Smallest 10 Eigenvalues ---")
    # # If these are close to 1e-6, your Regularization is the floor.
    # # If these are negative, you have buckling/indefinite regions.
    # print(evals[:10])
    #
    # # 3. Print Largest 10
    # print("\n--- Largest 10 Eigenvalues ---")
    # print(evals[-10:])
    #
    # # 4. Check where "1.0" sits
    # num_ones = jnp.sum(jnp.isclose(evals, 1.0, atol=1e-4))
    # print(f"\nNumber of eigenvalues approx 1.0 (Fixed DOFs): {num_ones}")

    # 4. Dense Solve with LU (assume_a='gen')
    # CHANGED: 'pos' -> 'gen'. This allows non-SPD matrices.
    lam_flat = jsl.solve(H_final, rhs_flat, assume_a='gen')

    # 5. VJP for dJ/dM
    lam_reshaped = lam_flat.reshape(p_star.shape)

    def grad_P_only(p, m):
        return jax.grad(energy_fn_for_grad, argnums=0)(p, m)

    _, pullback = jax.vjp(lambda m: grad_P_only(p_star, m), M_nodes)
    (Jtlam_M,) = pullback(lam_reshaped)

    grad_M = -Jtlam_M
    cost = 0.5 * jnp.dot(rhs_flat, rhs_flat)

    return cost, grad_M, lam_flat, {"cg_iters": 1.0, "cg_resid": 0.0}


@jax.jit
def solve_adjoint_step_jit(p_star, M_nodes, target_pts, mask_flat):
    # 1. RHS on free DOFs
    rhs_flat = (p_star.reshape(-1) - target_pts.reshape(-1)) * mask_flat

    # 2. Define Linear Operator for CG
    def matvec(v):
        return hessian_vector_product(p_star, M_nodes, v, mask_flat) + 1e-8 * v * mask_flat

    # 3. Conjugate Gradient
    # cg_info_int is just a convergence flag (0=converged), NOT the iteration count.
    lam_flat, cg_info_int = cg(matvec, rhs_flat, tol=1e-8, maxiter=500000)

    # --- MANUAL RESIDUAL CALCULATION ---
    # Since JAX CG doesn't return the residual, we calculate it once at the end.
    final_lhs = matvec(lam_flat)
    final_resid = final_lhs - rhs_flat
    resid_norm = jnp.linalg.norm(final_resid)
    # -----------------------------------

    # 4. VJP for dJ/dM
    def grad_P_only(p, m):
        return jax.grad(energy_fn_for_grad, argnums=0)(p, m)

    lam_reshaped = lam_flat.reshape(p_star.shape)

    _, pullback = jax.vjp(lambda m: grad_P_only(p_star, m), M_nodes)
    (Jtlam_M,) = pullback(lam_reshaped)

    grad_M = -Jtlam_M

    cost = 0.5 * jnp.dot(rhs_flat, rhs_flat)

    # Pack metrics into a dictionary so .get() works in the loop
    info_dict = {
        "cg_iters": cg_info_int, # Note: this is a status code (0=ok), not a count
        "cg_resid": resid_norm
    }

    return cost, grad_M, lam_flat, info_dict
# def adjoint_grad_M(M_nodes, target_pts, p_star=None, init_pts=None):
#     if p_star is None:
#         # Call the EXTERNAL solver (from density module)
#         # Using the same signature pattern as line 67 in your script
#         p_star, _ = solve_points_given_M(
#             init_points=(init_pts if init_pts is not None else points),
#             n=n,
#             points=points,
#             fixed_dof_mask=fixed_dof_mask,
#             edges=edges,
#             triangles=triangles,
#             tri_map=tri_map,
#             edge_to_tri_map=edge_to_tri_map,
#             edge_classes=edge_classes,
#             physical_prop=physical_prop,
#             Cs=Cs,
#             Cb=Cb,
#             contraction_ratio=contraction_ratio,
#             M_pref=M_nodes,  # Pass the current optimization variable M
#             config=cfg       # Uses the global 'cfg' defined earlier
#         )
#
#     # Pass the dictionary out
#     cost, grad_M, lam_flat, info_dict = solve_adjoint_step_dense(
#         p_star, M_nodes, target_pts, mask_flat
#     )
#
#     return cost, grad_M, p_star, info_dict


# def adjoint_grad_M(M_nodes, target_pts, p_star=None, init_pts=None):
#     if p_star is None:
#         p_star = solve_points_given_M(M_nodes, init_pts=(init_pts if init_pts is not None else points))
#
#     # Pass the dictionary out
#     cost, grad_M, lam_flat, info_dict = solve_adjoint_step_dense(
#         p_star, M_nodes, target_pts, mask_flat
#     )
#
#     return cost, grad_M, p_star, info_dict
@jax.jit
def solve_equilibrium_jax(M_nodes, init_pts=None):
    """
    Finds equilibrium points P* for a given M using JAX-LBFGS.
    Replaces the NumPy-based 'solver.solve'.
    """
    # Handle initialization for JIT (cannot be None at runtime)
    start_pts = jax.lax.cond(
        init_pts is None,
        lambda _: points,  # Fallback to reference configuration
        lambda x: x,  # Use warm-start
        init_pts if init_pts is not None else points
    )

    # Use the global 'masked_value_and_grad_fn' defined earlier in your script
    solver = jaxopt.LBFGS(
        fun=masked_value_and_grad_fn,
        value_and_grad=True,
        maxiter=10000,
        tol=1e-6,
        history_size=10,
        implicit_diff=False  # We calculate gradients manually via adjoint
    )

    # Run the solver
    res = solver.run(start_pts, M_nodes)
    return res.params


# 2. Updated Adjoint Gradient Function
# This links the new forward solver to your adjoint logic
def adjoint_grad_M(M_nodes, target_pts, p_star=None, init_pts=None):
    # --- Step A: Forward Solve (Pure JAX) ---
    if p_star is None:
        p_star = solve_equilibrium_jax(M_nodes, init_pts)

    # --- Step B: Adjoint Solve (Dense or GMRES) ---
    # We use the 'solve_adjoint_step_dense' defined earlier in your script
    # because it is robust and JIT-compatible.
    cost, grad_M, lam_flat, info_dict = solve_adjoint_step_dense(
        p_star, M_nodes, target_pts, mask_flat
    )

    return cost, grad_M, p_star, info_dict


@jax.jit
def train_step(M, pstar_warm, target_pts):
    """
    Single JIT-compiled optimization step.
    Entire pipeline stays on the GPU.
    """
    # 1. Compute Gradients
    cost, grad_M, p_star_new, info_dict = adjoint_grad_M(
        M, target_pts, p_star=None, init_pts=pstar_warm
    )

    # 2. Update Parameters (Projected Gradient Descent)
    lr = 2e-4 #2e-4
    M_new = jnp.clip(M - lr * grad_M, 0.0, 1.0)

    return M_new, p_star_new, cost, grad_M, info_dict

from typing import NamedTuple

class FIREState(NamedTuple):
    v: jnp.ndarray        # Velocity (same shape as M)
    dt: float             # Current time step
    alpha: float          # Mixing parameter
    n_pos: int            # Number of consecutive steps with positive power


# @jax.jit
# def fire_update(M, grad, state: FIREState):
#     # FIRE parameters (standard defaults)
#     dt_max = 0.1 #0.1 0.5
#     dt_min = 1e-5
#     alpha_start = 0.1
#     f_inc = 1.1 #1.1 1.5
#     f_dec = 0.5 #0.5 0.4
#     f_alpha = 0.99
#     N_min = 5
#
#     # 1. Update velocity (standard Euler/Verlet-like)
#     # Note: In FIRE, we usually treat 'grad' as a Force (F = -grad)
#     f = -grad
#     v_new = state.v + f * state.dt
#
#     # 2. Calculate "Power" (P = F ⋅ V)
#     # This tells us if we are moving in the direction of the force
#     power = jnp.dot(f.flatten(), v_new.flatten())
#
#     # 3. Adjust velocity based on power
#     # V = (1-alpha)*V + alpha*|V|*unit(F)
#     f_norm = jnp.linalg.norm(f) + 1e-12
#     v_norm = jnp.linalg.norm(v_new)
#     v_mixed = (1.0 - state.alpha) * v_new + state.alpha * f * (v_norm / f_norm)
#
#     # 4. Handle the "Branching" logic (Increase/Decrease dt)
#     # We use jax.lax.cond to keep it JIT-friendly
#     def pos_power_update(s):
#         # Moving in the right direction
#         new_dt = jnp.minimum(s.dt * f_inc, dt_max)
#         new_alpha = s.alpha * f_alpha
#         return s._replace(dt=new_dt, alpha=new_alpha, n_pos=s.n_pos + 1)
#
#     def neg_power_update(s):
#         # Moving against the force: Freeze and Reset
#         return s._replace(dt=jnp.maximum(s.dt * f_dec, dt_min),
#                           alpha=alpha_start,
#                           n_pos=0)
#
#     # If power > 0 and we've had N_min positive steps, increase speed
#     should_speed_up = jnp.logical_and(power > 0, state.n_pos > N_min)
#     state = jax.lax.cond(should_speed_up, pos_power_update, lambda s: s, state)
#
#     # If power <= 0, reset velocity and decrease dt
#     v_final = jax.lax.cond(power <= 0,
#                            lambda _: jnp.zeros_like(v_new),
#                            lambda _: v_mixed,
#                            None)
#
#     state = jax.lax.cond(power <= 0, neg_power_update, lambda s: s, state)
#
#     # 5. Apply the step
#     M_new = jnp.clip(M + v_final * state.dt, 0.0, 1.0)
#
#     return M_new, state._replace(v=v_final)

# @jax.jit
# def fire_update(M, grad, state: FIREState):
#     # Reduced dt_max to prevent jumping the [0, 1] domain
#     dt_max = 0.05
#     dt_min = 1e-5
#     alpha_start = 0.1
#     f_inc = 1.1
#     f_dec = 0.5
#     f_alpha = 0.99
#     N_min = 5
#
#     # 1. Normalize the force (Crucial for large gradients on a [0,1] domain)
#     # This ensures the gradient dictates direction, but dt dictates step size magnitude
#     grad_norm_val = jnp.linalg.norm(grad) + 1e-12
#     f = -grad / grad_norm_val
#
#     v_new = state.v + f * state.dt
#
#     # 2. BOUNDARY AWARENESS: Zero out velocity if pushing against the [0, 1] bounds
#     # If M is at 0 and v is negative, or M is at 1 and v is positive, kill the velocity.
#     hit_lower_bound = jnp.logical_and(M <= 0.0, v_new < 0.0)
#     hit_upper_bound = jnp.logical_and(M >= 1.0, v_new > 0.0)
#     bound_mask = jnp.logical_not(jnp.logical_or(hit_lower_bound, hit_upper_bound))
#
#     v_new = v_new * bound_mask
#
#     # 3. Calculate "Power" (P = F ⋅ V)
#     power = jnp.dot(f.flatten(), v_new.flatten())
#
#     # 4. Adjust velocity based on power
#     f_norm = jnp.linalg.norm(f) + 1e-12
#     v_norm = jnp.linalg.norm(v_new)
#     v_mixed = (1.0 - state.alpha) * v_new + state.alpha * f * (v_norm / f_norm)
#
#     # 5. Branching logic (Increase/Decrease dt)
#     def pos_power_update(s):
#         new_dt = jnp.minimum(s.dt * f_inc, dt_max)
#         new_alpha = s.alpha * f_alpha
#         return s._replace(dt=new_dt, alpha=new_alpha, n_pos=s.n_pos + 1)
#
#     def neg_power_update(s):
#         return s._replace(dt=jnp.maximum(s.dt * f_dec, dt_min),
#                           alpha=alpha_start,
#                           n_pos=0)
#
#     should_speed_up = jnp.logical_and(power > 0, state.n_pos > N_min)
#     state = jax.lax.cond(should_speed_up, pos_power_update, lambda s: s, state)
#
#     v_final = jax.lax.cond(power <= 0,
#                            lambda _: jnp.zeros_like(v_new),
#                            lambda _: v_mixed,
#                            None)
#
#     state = jax.lax.cond(power <= 0, neg_power_update, lambda s: s, state)
#
#     # Apply the step and clip the position
#     M_new = jnp.clip(M + v_final * state.dt, 0.0, 1.0)
#
#     return M_new, state._replace(v=v_final)

@jax.jit
def fire_update(M, grad, state: FIREState):
    # Tuned parameters for high-gradient, small-domain problems
    dt_max = 1e-3  # Drastically reduced from 0.1
    dt_min = 1e-7
    alpha_start = 0.1
    f_inc = 1.1
    f_dec = 0.5
    f_alpha = 0.99
    N_min = 5
    v_max = 0.05  # MAXIMUM VELOCITY: Never move more than 5% of domain per step

    # 1. True physical force (No normalization!)
    f = -grad

    # Update velocity
    v_new = state.v + f * state.dt

    # 2. VELOCITY CLAMPING (Protects the [0, 1] domain)
    v_norm = jnp.linalg.norm(v_new) + 1e-12
    # If velocity exceeds v_max, scale it back down to v_max
    v_new = jax.lax.cond(v_norm > v_max,
                         lambda v: v * (v_max / v_norm),
                         lambda v: v,
                         v_new)

    # 3. BOUNDARY AWARENESS (Inelastic collision with the walls)
    # If pushing against the bounds, kill the velocity in that dimension
    hit_lower_bound = jnp.logical_and(M <= 0.0, v_new < 0.0)
    hit_upper_bound = jnp.logical_and(M >= 1.0, v_new > 0.0)
    bound_mask = jnp.logical_not(jnp.logical_or(hit_lower_bound, hit_upper_bound))
    v_new = v_new * bound_mask

    # 4. Calculate "Power"
    power = jnp.dot(f.flatten(), v_new.flatten())

    # 5. FIRE mixing (v = (1-a)*v + a*|v|*f_hat)
    f_norm = jnp.linalg.norm(f) + 1e-12
    v_norm_mixed = jnp.linalg.norm(v_new)
    v_mixed = (1.0 - state.alpha) * v_new + state.alpha * f * (v_norm_mixed / f_norm)

    # 6. Branching logic (Increase/Decrease dt)
    def pos_power_update(s):
        new_dt = jnp.minimum(s.dt * f_inc, dt_max)
        new_alpha = s.alpha * f_alpha
        return s._replace(dt=new_dt, alpha=new_alpha, n_pos=s.n_pos + 1)

    def neg_power_update(s):
        return s._replace(dt=jnp.maximum(s.dt * f_dec, dt_min),
                          alpha=alpha_start,
                          n_pos=0)

    should_speed_up = jnp.logical_and(power > 0, state.n_pos > N_min)
    state = jax.lax.cond(should_speed_up, pos_power_update, lambda s: s, state)

    v_final = jax.lax.cond(power <= 0,
                           lambda _: jnp.zeros_like(v_new),
                           lambda _: v_mixed,
                           None)

    state = jax.lax.cond(power <= 0, neg_power_update, lambda s: s, state)

    # Apply the step and clip the position (just in case of float errors)
    M_new = jnp.clip(M + v_final * state.dt, 0.0, 1.0)

    return M_new, state._replace(v=v_final)

@jax.jit
def train_step_fire(M, pstar_warm, target_pts, fire_state):
    # 1. Compute Adjoint Gradients
    cost, grad_M, p_star_new, info_dict = adjoint_grad_M(
        M, target_pts, p_star=None, init_pts=pstar_warm
    )

    # 2. Update via FIRE
    M_new, fire_state_new = fire_update(M, grad_M, fire_state)

    return M_new, p_star_new, cost, grad_M, fire_state_new, info_dict


# 1. Define the Adam State
class AdamState(NamedTuple):
    m: jnp.ndarray  # First moment (momentum)
    v: jnp.ndarray  # Second moment (variance)
    t: int  # Step counter


# 2. Define the Projected Adam Update
# @jax.jit
# def adam_update(M, grad, state: AdamState, lr=0.01):
#     beta1 = 0.9
#     beta2 = 0.999
#     eps = 1e-8
#
#     t = state.t + 1
#
#     # Update biased first moment estimate
#     m_new = beta1 * state.m + (1.0 - beta1) * grad
#     # Update biased second raw moment estimate
#     v_new = beta2 * state.v + (1.0 - beta2) * jnp.square(grad)
#
#     # Compute bias-corrected first moment estimate
#     m_hat = m_new / (1.0 - beta1 ** t)
#     # Compute bias-corrected second raw moment estimate
#     v_hat = v_new / (1.0 - beta2 ** t)
#
#     # Compute the Adam step
#     step = lr * m_hat / (jnp.sqrt(v_hat) + eps)
#
#     # Update and strictly project back to [0.0, 1.0]
#     M_unclipped = M - step
#     M_new = jnp.clip(M_unclipped, 0.0, 1.0)
#
#     return M_new, AdamState(m=m_new, v=v_new, t=t)@jax.jit


@jax.jit
def adam_update(M, grad, state: AdamState, lr=0.01):
    beta1 = 0.9
    beta2 = 0.999
    eps = 1e-8

    t = state.t + 1

    # 1. BOUNDARY AWARENESS (Prevent "Sticky Walls")
    # In standard optimization, we step in the direction of -grad.
    # So grad > 0 means the optimizer wants to decrease M (push down).
    # grad < 0 means the optimizer wants to increase M (push up).
    pushing_into_floor = jnp.logical_and(M <= 0.0, grad > 0.0)
    pushing_into_ceil = jnp.logical_and(M >= 1.0, grad < 0.0)

    # Create the mask (0 if pushing into a wall, 1 if moving freely or away)
    bound_mask = jnp.logical_not(jnp.logical_or(pushing_into_floor, pushing_into_ceil))

    # 2. WIPE THE MEMORY
    # Zero out the incoming gradient AND the accumulated momentum for trapped variables
    grad_active = grad * bound_mask
    m_active = state.m * bound_mask

    # Note: We do NOT wipe the variance (state.v). Keeping the variance helps Adam
    # remember the overall scale of the gradients in this region, ensuring safe step sizes.

    # 3. Update biased moment estimates
    m_new = beta1 * m_active + (1.0 - beta1) * grad_active
    v_new = beta2 * state.v + (1.0 - beta2) * jnp.square(grad_active)

    # 4. Compute bias-corrected moment estimates
    m_hat = m_new / (1.0 - beta1 ** t)
    v_hat = v_new / (1.0 - beta2 ** t)

    # 5. Compute the Adam step
    step = lr * m_hat / (jnp.sqrt(v_hat) + eps)

    # 6. Apply and strictly project back to [0, 1] (just in case of float math errors)
    M_new = jnp.clip(M - step, 0.0, 1.0)

    return M_new, AdamState(m=m_new, v=v_new, t=t)



# 3. Define the Train Step
@jax.jit
def train_step_adam(M, pstar_warm, target_pts, adam_state, lr=0.01):
    # Compute Adjoint Gradients
    cost, grad_M, p_star_new, info_dict = adjoint_grad_M(
        M, target_pts, p_star=None, init_pts=pstar_warm
    )

    # Update via Projected Adam
    M_new, adam_state_new = adam_update(M, grad_M, adam_state, lr=lr)

    return M_new, p_star_new, cost, grad_M, adam_state_new, info_dict

print("Compiling JIT step... (this may take a moment)")
target_pts = opt_pts  # your target shape (minimizer at M = ones)
key = jax.random.PRNGKey(0)
# M = jnp.clip(jax.random.uniform(key, (points.shape[0],)), 0.0, 1.0)
M = jnp.full((points.shape[0],), 0.5)

pstar_warm = None
# pstar_warm = onp.load("final_pts_50_FIRE_10000.npy")  # warm-start for inner point solve
# M = onp.load("final_M_50_FIRE_10000.npy")

import time
start_time = time.time()
# fire_state = FIREState(
#     v=jnp.zeros_like(M),
#     dt=0.01,         # Initial time step
#     alpha=0.1,       # Initial mixing
#     n_pos=0
# )
learning_rate = 0.01
adam_state = AdamState(
    m=jnp.zeros_like(M),
    v=jnp.zeros_like(M),
    t=0
)
print(f"{'Iter':<6} | {'Objective (J)':<15} | {'|Grad|':<10} | {'LR':<9} | {'Elapsed (s)':<10}")
print("-" * 65)

start_time = time.time()

for it in range(3000):
    M, pstar_warm, Jval, dJdM, adam_state, info = train_step_adam(
        M, pstar_warm, target_pts, adam_state, lr=learning_rate
    )

    # Check every 50 iterations (adjust this if you want more/less frequent updates)
    if it % 100 == 0:
        # Block until Jval is computed for accurate timing
        Jval.block_until_ready()

        # Calculate the L2 norm of the gradient
        grad_norm = jnp.linalg.norm(dJdM)

        elapsed = time.time() - start_time

        # Print the formatted output
        print(f"{it:04d}   | {float(Jval):.6e}    | {float(grad_norm):.3e}  | {learning_rate:.3e} | {elapsed:6.1f}s")
# for it in range(10000):
#     M, pstar_warm, Jval, dJdM, fire_state, info = train_step_fire(
#         M, pstar_warm, target_pts, fire_state
#     )
#     if it % 1000 == 0:# Block until Jval is computed for accurate timing
#         Jval.block_until_ready()
#
#         # Calculate the L2 norm of the gradient
#         grad_norm = jnp.linalg.norm(dJdM)
#
#         # Extract the current time step from the FIRE state
#         current_dt = fire_state.dt
#
#         elapsed = time.time() - start_time
#
#         print(f"{it:04d}   | {float(Jval):.6e} | {float(grad_norm):.3e} | {float(current_dt):.3e} | {elapsed:6.1f}s")


# for it in range(50000):
#     # This single call runs entirely on GPU
#     M, pstar_warm, Jval, dJdM, info = train_step(M, pstar_warm, target_pts)
#
#     # Only pull data to CPU for printing occasionally to avoid blocking
#     if it % 300 == 0:
#         # We use .block_until_ready() for accurate timing profiling
#         Jval.block_until_ready()
#
#         grad_norm = jnp.linalg.norm(dJdM)
#         iters = info.get("cg_iters", -1)
#         # Note: In dense solve, cg_iters is dummy 1.0
#
#         print(
#             f"Iter {it:04d} | J = {float(Jval):.6e} | |g| = {float(grad_norm):.3e} | T = {time.time() - start_time:.2f}s")

# for it in range(5000):
#     Jval, dJdM, pstar_warm, info = adjoint_grad_M(M, target_pts, p_star=None,
#                                                   init_pts=pstar_warm)
#     # projected gradient step
#     M = jnp.clip(M - lr * dJdM, 0.0, 1.0)
#
#     # if it%500 == 0:
#     iters = info.get("cg_iters", None)
#     resid = info.get("cg_resid", None)
#     iters_str = "n/a" if (iters is None) else str(int(iters))
#     resid_str = f"{float(resid):.3e}" if resid is not None else "n/a"
#     print(f"iter {it:02d}  J={float(Jval):.6e}  "
#           f"||grad||={float(jnp.linalg.norm(dJdM)):.3e}  "
#           f"cg_iters={iters_str}  cg_resid={resid_str}")

onp.save("final_pts_50_FIRE_3000_test.npy", onp.array(pstar_warm))
onp.save("final_M_50_FIRE_3000_test.npy", onp.array(M))


