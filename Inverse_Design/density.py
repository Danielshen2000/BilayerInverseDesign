import jax
import jax.numpy as jnp
from energy import total_energy_with_M
from solver import solve, SolverConfig
from jax.scipy.sparse.linalg import cg

def make_point_energy_grad(n, M_nodes, edges, triangles, tri_map,edge_to_tri_map, edge_classes, physical_prop, Cs, Cb, deq, contraction_ratio, fixed_dof_mask):
    """Return (E(p), ∇_p E(p)) with mask on DOFs, JIT-compiled."""
    def energy_only(P):
        return total_energy_with_M(n, P, edges, triangles,tri_map, edge_to_tri_map, edge_classes,
                                   physical_prop, Cs, Cb, deq, contraction_ratio, M_nodes=M_nodes)
    grad_p = jax.grad(energy_only)

    def value_and_grad(P):
        val = energy_only(P)
        g_full = grad_p(P)
        # apply your fixed-dof mask *to the gradient only*
        g_mask = g_full * fixed_dof_mask
        return val, g_mask

    return jax.jit(value_and_grad)

def solve_points_given_M(
    init_points,
    n: int,
    points: jnp.ndarray,
    fixed_dof_mask: jnp.ndarray,
    edges: jnp.ndarray,
    triangles: jnp.ndarray,
    tri_map,
    edge_to_tri_map,
    edge_classes,
    physical_prop,
    Cs: float,
    Cb: float,
    contraction_ratio: float,
    M_pref: jnp.ndarray,
    config: SolverConfig,
):
    """
    High-level wrapper:
      - builds energy_fn that closes over M_pref and contraction_ratio
      - constructs a jitted masked value-and-grad for debugging if you want it
      - adds a small random perturbation to the initial points (respecting fixed_dof_mask)
      - calls the generic solve(...) and returns optimized points + info + grad_fn

    Returns
    -------
    opt_pts : jnp.ndarray
        Optimized node positions.
    info : dict
        Solver diagnostics from `solve`.
    masked_value_and_grad_jit : callable
        Jitted (value, grad) function that already applies fixed_dof_mask.
    """

    # ----- energy function that closes over M_pref & contraction_ratio -----
    def energy_fn(pts: jnp.ndarray) -> jnp.ndarray:
        return total_energy_with_M(
            n,
            pts,
            edges,
            triangles,
            tri_map,
            edge_to_tri_map,
            edge_classes,
            physical_prop,
            Cs,
            Cb,
            deq=1,
            contraction=contraction_ratio,
            M_nodes=M_pref,
        )


    # ----- call your generic solver -----
    opt_pts, info = solve(
        energy_fn=energy_fn,
        fixed_dof_mask=fixed_dof_mask,
        init_points=init_points,
        config=config,
    )

    return opt_pts, info

def grad_p_of_energy(P, M_nodes, n, edges, triangles, tri_map, edge_to_tri_map, edge_classes, physical_prop, Cs, Cb, deq, contraction_ratio):
    E_fun = lambda Q: total_energy_with_M(n, Q, edges, triangles,tri_map, edge_to_tri_map, edge_classes,
                                   physical_prop, Cs, Cb, deq, contraction_ratio, M_nodes=M_nodes)
    g = jax.grad(E_fun)(P)
    return g.reshape(-1)

def make_H_times(
    n,
    edges,
    triangles,
    tri_map,
    edge_to_tri_map,
    edge_classes,
    physical_prop,
    Cs,
    Cb,
    deq,
    contraction_ratio,
    fixed_dof_mask,
):
    """Return a closure H_times(P, M_nodes, v_flat, damping) compatible with grad_p_of_energy."""
    mask_flat = fixed_dof_mask.reshape(-1)

    def H_times(P, M_nodes, v_flat, damping=1e-8):
        # apply on free DOFs only
        v_flat_local = v_flat * mask_flat

        def g_fun(X_flat):
            X = X_flat.reshape(P.shape)
            g_flat = grad_p_of_energy(
                X,
                M_nodes,
                n,
                edges,
                triangles,
                tri_map,
                edge_to_tri_map,
                edge_classes,
                physical_prop,
                Cs,
                Cb,
                deq,
                contraction_ratio,
            )
            return g_flat  # already flattened

        # jvp of ∇E at P in direction v_flat_local
        _, Hv = jax.jvp(g_fun, (P.reshape(-1),), (v_flat_local,))
        Hv = Hv * mask_flat
        if damping != 0.0:
            Hv = Hv + damping * v_flat_local
        return Hv

    return H_times

def adjoint_grad_M(
    M_nodes,
    target_pts,
    n,
    points,
    fixed_dof_mask,
    edges,
    triangles,
    tri_map,
    edge_to_tri_map,
    edge_classes,
    physical_prop,
    Cs,
    Cb,
    contraction_ratio,
    config: SolverConfig,
    p_star=None,
    tol: float = 1e-10,
    maxiter: int = 1000,
    init_pts=None,
):
    """
    Compute:
      cost(M) = 0.5 * || p*(M) - target_pts ||^2
      grad_M = d cost / dM  via adjoint method.

    Uses:
      - solve_points_given_M(...) to get p*(M)
      - CG on H_times to solve for lambda
      - VJP wrt M on grad_p_of_energy.
    """

    # flatten mask for vector operations
    mask_flat = fixed_dof_mask.reshape(-1)

    # 1) state solve p*(M)
    if p_star is None:
        init = init_pts if init_pts is not None else points
        p_star, solve_info = solve_points_given_M(
            init_points=init,
            n=n,
            points=points,
            fixed_dof_mask=fixed_dof_mask,
            edges=edges,
            triangles=triangles,
            tri_map=tri_map,
            edge_to_tri_map=edge_to_tri_map,
            edge_classes=edge_classes,
            physical_prop=physical_prop,
            Cs=Cs,
            Cb=Cb,
            contraction_ratio=contraction_ratio,
            M_pref=M_nodes,
            config=config,
        )
    else:
        solve_info = None

    # 2) RHS on free DOFs: (p* - target) restricted to free DOFs
    rhs_flat = (p_star.reshape(-1) - target_pts.reshape(-1)) * mask_flat

    # 3) linear operator A v = H(p*, M) v  (damped)
    H_times = make_H_times(
        n=n,
        edges=edges,
        triangles=triangles,
        tri_map=tri_map,
        edge_to_tri_map=edge_to_tri_map,
        edge_classes=edge_classes,
        physical_prop=physical_prop,
        Cs=Cs,
        Cb=Cb,
        deq=1.0,
        contraction_ratio=contraction_ratio,
        fixed_dof_mask=fixed_dof_mask,
    )
    A = lambda v: H_times(p_star, M_nodes, v, damping=1e-8)

    # 4) Conjugate gradient: solve A λ = rhs_flat
    lam_flat, cg_info = cg(A, rhs_flat, tol=tol, maxiter=maxiter)

    # Pull optional metadata; else compute residual manually
    iters = getattr(cg_info, "iterations", None)
    resid = getattr(cg_info, "residual_norm", None)
    if resid is None:
        resid = jnp.linalg.norm(A(lam_flat) - rhs_flat)

    # 5) VJP wrt M: dJ/dM = - (∂g/∂M)^T λ
    def g_flat(P, M):
        return grad_p_of_energy(
            P,
            M,
            n,
            edges,
            triangles,
            tri_map,
            edge_to_tri_map,
            edge_classes,
            physical_prop,
            Cs,
            Cb,
            deq=1.0,
            contraction_ratio=contraction_ratio,
        )

    (_, pullback) = jax.vjp(lambda PP, MM: g_flat(PP, MM), p_star, M_nodes)
    _, Jtlam_M = pullback(lam_flat)
    grad_M = -Jtlam_M

    # cost = 0.5 * ||p* - target||^2 on free DOFs
    cost = 0.5 * jnp.dot(rhs_flat, rhs_flat)

    info = {
        "cg_iters": iters,
        "cg_resid": resid,
        "solve_info": solve_info,
    }
    return cost, grad_M, p_star, info


