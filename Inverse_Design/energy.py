import jax.numpy as jnp
import jax
import numpy as onp
from geometry import compute_edge_lengths, compute_hinge_curvatures_ad
from contraction import make_preferred_length_curvature, get_equilibrium_length, get_curvature, timoshenko_curvature, get_EI

def edge_average_from_nodes(M_nodes, edges):
    return 0.5 * (M_nodes[edges[:, 0]] + M_nodes[edges[:, 1]])

# ----- Energies (with M_e in both stretching weight and bending weight+target) -----
# def stretching_energy_masked(lengths, preferred_lengths, Cs, M_edge):
#     diffL = lengths - preferred_lengths
#     return 0.5 * Cs * jnp.sum(M_edge * diffL**2)

@jax.jit
def interpolate_lengths(l_min, l_max, ratio, clip=True):
    """
    ratio = 0 -> l_max
    ratio = 1 -> l_min
    linear interpolation, fully jittable, no lax.lerp dependency.
    """
    ratio = jnp.asarray(ratio)
    l_min = jnp.asarray(l_min, dtype=ratio.dtype)
    l_max = jnp.asarray(l_max, dtype=ratio.dtype)

    if clip:
        ratio = jnp.clip(ratio, 0.0, 1.0)

    # Broadcast shapes if needed
    l_min, l_max, ratio = jnp.broadcast_arrays(l_min, l_max, ratio)

    # Manual lerp: l_max + ratio * (l_min - l_max)
    return l_max + ratio * (l_min - l_max)

def stretching_energy_masked(lengths, preferred_lengths, Cs, M_edge):
    diffL = lengths - interpolate_lengths(preferred_lengths, 1, M_edge)
    return 0.5 * Cs * jnp.sum(diffL**2)

# def bending_energy_masked_interp(curvatures, preferred_curvatures, interior_mask, Cb, M_edge):
#     # E_b = 0.5 * Cb * sum_e M_e * (theta - M_e * theta*)^2 * mask
#     dth = curvatures - M_edge * preferred_curvatures
#     return 0.5 * Cb * jnp.sum(interior_mask * M_edge * dth**2)
def bending_energy_masked_interp(curvatures, preferred_curvatures, interior_mask, Cb, M_edge):
    # E_b = 0.5 * Cb * sum_e M_e * (theta - M_e * theta*)^2 * mask
    dth = curvatures - interpolate_lengths(preferred_curvatures,0, M_edge)
    return 0.5 * Cb * jnp.sum(interior_mask * dth**2)

def total_energy_with_M(n, points, edges, triangles, tri_map, edge_to_tri_map, edge_classes,
                        physical_prop, Cs, Cb, deq=1, contraction=-0.1, M_nodes=None):
    # --- geometry (independent of M) ---
    L = compute_edge_lengths(points, edges)                            # (E,)
    TH = compute_hinge_curvatures_ad(points, edges, triangles, tri_map)# (E,)

    # --- preferred edge length & dihedral from your notebook helpers ---
    l1, l2, l3 = get_equilibrium_length(contraction, contraction, physical_prop, deq)
    L_star = make_preferred_length_curvature(edges, edge_classes, l_horizontal=l1, l_60=l2, l_120=l3)

    kappa_timo = timoshenko_curvature(contraction, physical_prop) / n   # use your existing n
    curv_tuple = get_curvature(kappa_timo, kappa_timo)
    TH_star = make_preferred_length_curvature(edges, edge_classes, *curv_tuple)

    # --- interior/boundary mask ---
    interior_mask = jnp.array(
        [1.0 if len(edge_to_tri_map[i]) == 2 else 0.0 for i in range(edges.shape[0])],
        dtype=jnp.float64
    )

    # --- M per edge ---
    if M_nodes is None:
        M_edge = jnp.ones_like(L)
    else:
        M_edge = edge_average_from_nodes(M_nodes, edges)

    # --- energies ---
    Es = stretching_energy_masked(L, L_star, Cs, M_edge)
    Eb = bending_energy_masked_interp(TH, TH_star, interior_mask, Cb, M_edge)
    return Es + Eb

