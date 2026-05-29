import jax.numpy as jnp
import jax
@jax.jit
def compute_edge_lengths(points, edges):
    """
    Computes the Euclidean length of each edge.

    Args:
        points (jnp.ndarray): (num_points, 3) array of point coordinates.
        edges (jnp.ndarray): (num_edges, 2) array of point index pairs.

    Returns:
        jnp.ndarray: (num_edges,) array of edge lengths.
    """
    p1 = points[edges[:, 0]]  # (num_edges, 3)
    p2 = points[edges[:, 1]]  # (num_edges, 3)
    lengths = jnp.linalg.norm(p2 - p1, axis=1)
    return lengths

@jax.jit
def safe_norm(v, eps=1e-12):
    """Euclidean norm with a small epsilon to avoid zero in sqrt."""
    return jnp.sqrt(jnp.sum(v * v) + eps)


def compute_triangle_normals(points, triangles):
    """
    Compute unit normal vectors for each triangle.
    Args:
        points (jnp.ndarray): (N, 3)
        triangles (jnp.ndarray): (T, 3)
    Returns:
        jnp.ndarray: (T, 3) unit triangle normals
    """
    p0 = points[triangles[:, 0]]
    p1 = points[triangles[:, 1]]
    p2 = points[triangles[:, 2]]

    # raw 3D cross–product
    n = jnp.cross(p1 - p0, p2 - p0)

    # normalize each row to unit length
    n = n / jnp.linalg.norm(n, axis=1, keepdims=True)
    return n


def signed_dihedral_angle(n1, n2, e):
    """
    Return a signed dihedral angle in (-pi, pi).

    n1, n2: oriented normals for the two triangles, not necessarily unit.
    e: the "hinge edge" vector in a consistent orientation.

    1) We unit-normalize n1,n2 => n1', n2'.
    2) cos(theta) = n1'·n2'
    3) sin(theta) ~ (n1' x n2') · e / |e|
    4) theta_signed = atan2( sin(theta), cos(theta) )
    """
    # normalize the normals
    n1_u = n1 / safe_norm(n1)
    n2_u = n2 / safe_norm(n2)

    dot_ = jnp.dot(n1_u, n2_u)  # cos(theta) in [-1,1]
    dot_clamped = jnp.clip(dot_, -1.0, 1.0)  # avoid tiny float domain errors

    cross_ = jnp.cross(n1_u, n2_u)  # direction ~ sin(theta) * axis
    sin_ = jnp.dot(cross_, e) / (safe_norm(e) + 1e-12)

    return jnp.arctan2(sin_, dot_clamped)

@jax.jit
def compute_hinge_curvatures_ad(points: jnp.ndarray,
                             edges: jnp.ndarray,         # (E,2)
                             triangles: jnp.ndarray,     # (T,3)
                             tri_map: jnp.ndarray        # (E,2) with -1 for boundary
                             ) -> jnp.ndarray:           # returns (E,)
    # 1) Precompute face normals once
    triangle_normals = compute_triangle_normals(points, triangles)

    # 2) Single‐edge hinge‐curvature, vectorized by vmap
    @jax.vmap
    def _hinge(edge: jnp.ndarray, tri_idxs: jnp.ndarray):
        t0, t1 = tri_idxs          # two triangle IDs, or -1
        is_int = (t1 >= 0)         # interior if second triangle exists

        # pick normals
        n0 = triangle_normals[t0]
        n1 = jnp.where(is_int, triangle_normals[t1], n0)

        # endpoints
        a, b = edge

        # orient edge in CCW of tri0
        tri0 = triangles[t0]                       # shape (3,)
        pos_a = jnp.argmax(tri0 == a)              # 0,1 or 2
        pos_b = jnp.argmax(tri0 == b)
        is_ccw = ((pos_b - pos_a) % 3) == 1         # True → a→b is CCW

        # build vector (flip if needed)
        evec = jnp.where(is_ccw[..., None],
                         points[a] - points[b],
                         points[b] - points[a])

        # signed dihedral angle
        theta = signed_dihedral_angle(n0, n1, evec)

        # boundary edges get zero
        return jnp.where(is_int, theta, 0.0)

    # 3) run in one shot over all edges
    return _hinge(edges, tri_map)



def _theta_pl_section2d(xi, xj, xk, xl):
    """
    Liu–Paulino §2(d) dihedral, full range with sign indicator:
      m = r_ij × r_kj,  n = r_kj × r_kℓ
      θ = η * arccos( (m·n)/(|m||n|) ) mod 2π,   η = sign(m · r_kℓ) (η=+1 if zero)
    Returned here as wrapped to (-π, π) for convenience (curvature mapping then uses |θ|).
    """
    rij = xi - xj
    rkj = xk - xj
    rkl = xk - xl

    m = jnp.cross(rij, rkj)
    n = jnp.cross(rkj, rkl)

    mN = safe_norm(m)
    nN = safe_norm(n)
    cosv = jnp.clip(jnp.dot(m, n) / (mN * nN), -1.0, 1.0)
    base = jnp.arccos(cosv)  # ∈ [0, π]

    eta_raw = jnp.sign(jnp.dot(m, rkl))
    eta = jnp.where(eta_raw == 0.0, 1.0, eta_raw)

    theta_full = eta * base                  # signed, but could be outside (-π,π)
    # Map to (-π, π) so |θ| measures fold magnitude (flat=π, folded=0 after κ map)
    two_pi = 2.0 * jnp.pi
    theta = (theta_full + jnp.pi) % two_pi - jnp.pi
    return theta  # ∈ (-π, π)

# ---------- Main API (same signature/output as your original) ----------
@jax.jit
def compute_hinge_curvatures_pl(points: jnp.ndarray,
                             edges: jnp.ndarray,         # (E,2)
                             triangles: jnp.ndarray,     # (T,3)
                             tri_map: jnp.ndarray        # (E,2) with -1 for boundary
                             ) -> jnp.ndarray:           # (E,) curvature κ
    """
    Returns κ = π - |θ| per edge, with θ the Liu–Paulino §2(d) dihedral (wrapped to (-π, π)).
    Thus: flat → κ=π, fully folded → κ=0 (matches Liu–Paulino convention: flat at θ=π).
    Boundary edges (t1 < 0) return 0.0 (same as your previous behavior).
    """

    @jax.vmap
    def _hinge(edge: jnp.ndarray, tri_idxs: jnp.ndarray):
        t0, t1 = tri_idxs
        is_int = (t1 >= 0)

        a, b = edge

        # --- keep your original orientation: make a->b CCW in tri0 ---
        tri0 = triangles[t0]                     # (3,)
        pos_a = jnp.argmax(tri0 == a)
        pos_b = jnp.argmax(tri0 == b)
        is_ccw = ((pos_b - pos_a) % 3) == 1

        a_ccw = jnp.where(is_ccw, a, b)
        b_ccw = jnp.where(is_ccw, b, a)

        # pick tri1; use tri0 as dummy for boundary (shapes identical)
        tri1 = jnp.where(is_int, triangles[t1], tri0)

        # ---- JAX-safe way to get ℓ (no boolean indexing in jit) ----
        mask = (tri1 != a_ccw) & (tri1 != b_ccw)             # (3,) bool
        idxs = jnp.array([0, 1, 2], dtype=jnp.int32)
        l_idx = jnp.sum(idxs * mask.astype(jnp.int32))       # unique index of True
        l_v = tri1[l_idx]
        # ------------------------------------------------------------

        # Map to paper's (i,j,k,ℓ) on tri0 (CCW): (j,k)=(a_ccw,b_ccw); i is remaining
        j_idx = jnp.argmax(tri0 == a_ccw)
        k_idx = jnp.argmax(tri0 == b_ccw)
        i_idx = 3 - (j_idx + k_idx)

        i_v = tri0[i_idx]; j_v = tri0[j_idx]; k_v = tri0[k_idx]

        xi = points[i_v]; xj = points[j_v]; xk = points[k_v]; xl = points[l_v]

        # Dihedral θ ∈ (-π, π)
        theta = _theta_pl_section2d(xi, xj, xk, xl)

        # Curvature-like measure consistent with paper’s convention: flat→π, folded→0
        kappa = (-theta-jnp.pi) %(2*jnp.pi)

        # boundary edges → 0
        return jnp.where(is_int, kappa, 0.0)

    return _hinge(edges, tri_map)

@jax.jit
def compute_hinge_angles(points: jnp.ndarray,
                         edges: jnp.ndarray,
                         triangles: jnp.ndarray,
                         tri_map: jnp.ndarray) -> jnp.ndarray:
    """
    Returns θ ∈ (-π, π) per edge (Liu–Paulino §2(d) wrapped angle).
    """
    @jax.vmap
    def _hinge(edge: jnp.ndarray, tri_idxs: jnp.ndarray):
        t0, t1 = tri_idxs
        is_int = (t1 >= 0)
        a, b = edge

        tri0 = triangles[t0]
        pos_a = jnp.argmax(tri0 == a)
        pos_b = jnp.argmax(tri0 == b)
        is_ccw = ((pos_b - pos_a) % 3) == 1
        a_ccw = jnp.where(is_ccw, a, b); b_ccw = jnp.where(is_ccw, b, a)

        tri1 = jnp.where(is_int, triangles[t1], tri0)
        mask = (tri1 != a_ccw) & (tri1 != b_ccw)
        idxs = jnp.array([0,1,2], dtype=jnp.int32)
        l_idx = jnp.sum(idxs * mask.astype(jnp.int32))
        l_v = tri1[l_idx]

        j_idx = jnp.argmax(tri0 == a_ccw)
        k_idx = jnp.argmax(tri0 == b_ccw)
        i_idx = 3 - (j_idx + k_idx)
        i_v = tri0[i_idx]; j_v = tri0[j_idx]; k_v = tri0[k_idx]

        xi = points[i_v]; xj = points[j_v]; xk = points[k_v]; xl = points[l_v]
        theta = _theta_pl_section2d(xi, xj, xk, xl)
        return jnp.where(is_int, theta, 0.0)

    return _hinge(edges, tri_map)

def _make_test_mesh(config: str):
    """
    Build two triangles sharing edge (j,k) = (1,2)
      tri0: (i,j,k) = (0,1,2)
      tri1: (k,j,l) = (2,1,3)
    Edge list: [[1,2]]
    tri_map: [[0,1]]  (interior)
    """
    # Edge j(=1) -> k(=2) along +x from (0,0,0) to (1,0,0)
    xj = jnp.array([0.0, 0.0, 0.0])
    xk = jnp.array([1.0, 0.0, 0.0])
    xi = jnp.array([0.0, 1.0, 0.0])  # tri0 third vertex
    if config == "flat":
        xl = jnp.array([1.0, 1.0, 0.0])   # coplanar, same side -> θ≈π, κ≈π
    elif config == "folded":
        xl = jnp.array([1.0, -1.0, 0.0])  # reflected -> θ≈0 (or ≈-π→wrapped), κ≈0
    elif config == "valley_90":
        xl = jnp.array([1.0, 0.0, 1.0])   # 90° -> |θ|=π/2, κ=π/2
    elif config == "mountain_90":
        xl = jnp.array([1.0, 0.0, -1.0])  # -90° -> |θ|=π/2, κ=π/2
    else:
        raise ValueError("unknown config")

    points = jnp.stack([xi, xj, xk, xl], axis=0)  # 0,1,2,3
    triangles = jnp.array([[0,1,2], [2,1,3]], dtype=jnp.int32)  # tri0, tri1
    edges = jnp.array([[1,2]], dtype=jnp.int32)                 # (E=1, 2)
    tri_map = jnp.array([[0,1]], dtype=jnp.int32)               # (E=1, 2)
    return points, edges, triangles, tri_map

def self_test_pl_section2d(tol=1e-4):
    cfgs = {
        "flat":       {"theta_abs": jnp.pi,      "kappa": jnp.pi},
        "folded":     {"theta_abs": 0.0,         "kappa": 0.0},
        "valley_90":  {"theta_abs": jnp.pi/2.0,  "kappa": jnp.pi/2.0},
        "mountain_90":{"theta_abs": jnp.pi/2.0,  "kappa": jnp.pi/2.0},
    }
    for name, exp in cfgs.items():
        pts, ed, tris, tmap = _make_test_mesh(name)
        theta = compute_hinge_angles(pts, ed, tris, tmap)[0]
        kappa = compute_hinge_curvatures_ad(pts, ed, tris, tmap)[0]
        ok_theta = jnp.isclose(jnp.abs(theta), exp["theta_abs"], atol=tol)
        ok_kappa = jnp.isclose(kappa, exp["kappa"], atol=tol)
        print(f"{name:12s} | theta={float(theta): .6f} | |theta|≈{float(jnp.abs(theta)): .6f} "
              f"| κ={float(kappa): .6f} | okθ={bool(ok_theta)} okκ={bool(ok_kappa)}")


@jax.jit
def _theta_core(xi, xj, xk, xl):
    rij = xi - xj
    rkj = xk - xj
    rkl = xk - xl
    m = jnp.cross(rij, rkj)
    n = jnp.cross(rkj, rkl)
    mN = safe_norm(m); nN = safe_norm(n); rkjN = safe_norm(rkj)
    cos_phi = jnp.clip(jnp.dot(m, n) / (mN * nN), -1.0, 1.0)
    # IMPORTANT: identical denominator, with the epsilon
    sin_phi_signed = jnp.dot(jnp.cross(m, n), rkj) / (mN * nN * rkjN + 1e-20)
    return jnp.arctan2(sin_phi_signed, cos_phi)  # (-π, π]
@jax.jit
def _theta_signed_pl(xi, xj, xk, xl):
    """
    Liu–Paulino §2(d) geometry with robust SIGN using atan2 about hinge axis r_kj.
    Returns θ ∈ (-π, π): valley > 0, mountain < 0 (assuming your a→b is CCW in tri0).
    """
    # rij = xi - xj          # r_ij
    # rkj = xk - xj          # r_kj (hinge axis)
    # rkl = xk - xl          # r_kℓ
    #
    # m = jnp.cross(rij, rkj)        # m = r_ij × r_kj
    # n = jnp.cross(rkj, rkl)        # n = r_kj × r_kℓ
    #
    # mN = safe_norm(m); nN = safe_norm(n); rkjN = safe_norm(rkj)
    #
    # # cosφ as in §2(d)
    # cos_phi = jnp.clip(jnp.dot(m, n) / (mN * nN), -1.0, 1.0)
    # # sinφ signed by right-hand rule around r_kj
    # sin_phi_signed = jnp.dot(jnp.cross(m, n), rkj) / (mN * nN * rkjN)
    #
    # theta = jnp.arctan2(sin_phi_signed, cos_phi) %(2*jnp.pi)  # (-π, π)
    # return theta
    return _theta_core(xi, xj, xk, xl) % (2.0 * jnp.pi)
@jax.jit
def dihedral_grad_enhanced(xi, xj, xk, xl):
    """
    Analytic ∂θ/∂x from Liu–Paulino §2(d), Eqs. (2.33)-(2.36).
    Returns dict {'i','j','k','l'} -> (3,)
    """
    rij = xi - xj
    rkj = xk - xj
    rkl = xk - xl

    m = jnp.cross(rij, rkj)
    n = jnp.cross(rkj, rkl)

    rkjn = safe_norm(rkj)
    m2 = jnp.maximum(jnp.dot(m, m), 1e-20)
    n2 = jnp.maximum(jnp.dot(n, n), 1e-20)

    # (2.33), (2.34)
    dθ_dxi = (rkjn / m2) * m
    dθ_dxl = -(rkjn / n2) * n

    rkj2 = jnp.maximum(jnp.dot(rkj, rkj), 1e-20)
    a = (jnp.dot(rij, rkj) / rkj2) - 1.0
    b = (jnp.dot(rkl, rkj) / rkj2)

    # (2.35)
    dθ_dxj = a * dθ_dxi - b * dθ_dxl

    # (2.36)
    c = (jnp.dot(rkl, rkj) / rkj2) - 1.0
    d = (jnp.dot(rij, rkj) / rkj2)
    dθ_dxk = c * dθ_dxl - d * dθ_dxi

    return {"i": dθ_dxi, "j": dθ_dxj, "k": dθ_dxk, "l": dθ_dxl}

@jax.custom_vjp
def dihedral_theta_pl(xi, xj, xk, xl):
    """Returns θ ∈ (-π, π) with analytic VJP."""
    return _theta_signed_pl(xi, xj, xk, xl)

def _dihedral_theta_pl_fwd(xi, xj, xk, xl):
    theta = _theta_signed_pl(xi, xj, xk, xl)
    # Save inputs (or precomputed terms) for bwd; recomputing is fine too.
    return theta, (xi, xj, xk, xl)

def _dihedral_theta_pl_bwd(res, g_theta):
    """
    g_theta: cotangent ∂L/∂θ (scalar). Return tuple of cotangents for xi,xj,xk,xl.
    Uses analytic ∂θ/∂x from §2(d).
    """
    xi, xj, xk, xl = res
    grads = dihedral_grad_enhanced(xi, xj, xk, xl)  # dict of (3,)
    return (g_theta * grads["i"],
            g_theta * grads["j"],
            g_theta * grads["k"],
            g_theta * grads["l"])

dihedral_theta_pl.defvjp(_dihedral_theta_pl_fwd, _dihedral_theta_pl_bwd)

@jax.jit
def compute_hinge_angles(points: jnp.ndarray,
                         edges: jnp.ndarray,
                         triangles: jnp.ndarray,
                         tri_map: jnp.ndarray) -> jnp.ndarray:

    @jax.vmap
    def _hinge(edge: jnp.ndarray, tri_idxs: jnp.ndarray):
        t0, t1 = tri_idxs
        is_int = (t1 >= 0)
        a, b = edge

        tri0 = triangles[t0]
        # ensure a->b is CCW in tri0
        pos_a = jnp.argmax(tri0 == a)
        pos_b = jnp.argmax(tri0 == b)
        is_ccw = ((pos_b - pos_a) % 3) == 1
        a_ccw = jnp.where(is_ccw, a, b)
        b_ccw = jnp.where(is_ccw, b, a)

        tri1 = jnp.where(is_int, triangles[t1], tri0)

        # ℓ index w/o boolean indexing
        mask = (tri1 != a_ccw) & (tri1 != b_ccw)
        idxs = jnp.array([0,1,2], dtype=jnp.int32)
        l_idx = jnp.sum(idxs * mask.astype(jnp.int32))
        l_v = tri1[l_idx]

        # map to (i,j,k,ℓ) on tri0 (CCW)
        j_idx = jnp.argmax(tri0 == a_ccw)
        k_idx = jnp.argmax(tri0 == b_ccw)
        i_idx = 3 - (j_idx + k_idx)
        i_v = tri0[i_idx]; j_v = tri0[j_idx]; k_v = tri0[k_idx]

        xi = points[i_v]; xj = points[j_v]; xk = points[k_v]; xl = points[l_v]

        theta = dihedral_theta_pl(xi, xj, xk, xl)  # <- analytic VJP here
        return jnp.where(is_int, theta, 0.0)

    return _hinge(edges, tri_map)

@jax.jit
def stretching_energy_and_grad(points, edges, preferred_lengths, c_s):
    """
    E_s = 0.5 * c_s * sum_e (L_e - L0_e)^2
    dE/dx_a = -c_s (L - L0) * (x_b - x_a)/L ; dE/dx_b = -dE/dx_a
    """
    p_a = points[edges[:,0]]   # (E,3)
    p_b = points[edges[:,1]]   # (E,3)
    diff = p_b - p_a           # (E,3)
    L = jnp.sqrt(jnp.sum(diff*diff, axis=1) + 1e-20)  # (E,)
    dL = L - preferred_lengths                          # (E,)

    E_s = 0.5 * c_s * jnp.sum(dL * dL)

    # gradient per edge, then scatter-add
    scale = c_s * dL / L           # (E,)
    g = (scale[:, None]) * diff    # (E,3)
    # For each edge, grad wrt a is -g, wrt b is +g
    grad = jnp.zeros_like(points)
    grad = grad.at[edges[:,0]].add(-g)
    grad = grad.at[edges[:,1]].add(+g)
    return E_s, grad


@jax.jit
def wrap_to_pi(a):
    """Map any angle to (-π, π]."""
    two_pi = 2.0 * jnp.pi
    return (a + jnp.pi) % two_pi - jnp.pi


# Signed θ via atan2 about the hinge axis (valley > 0, mountain < 0)
@jax.jit
def theta_signed_pl(xi, xj, xk, xl):
    # rij = xi - xj
    # rkj = xk - xj       # hinge axis
    # rkl = xk - xl
    #
    # m = jnp.cross(rij, rkj)   # r_ij × r_kj
    # n = jnp.cross(rkj, rkl)   # r_kj × r_kℓ
    #
    # mN = safe_norm(m); nN = safe_norm(n); rkjN = safe_norm(rkj)
    # cos_phi = jnp.clip(jnp.dot(m, n) / (mN * nN), -1.0, 1.0)
    # # signed by right-hand rule about r_kj:
    # sin_phi_signed = jnp.dot(jnp.cross(m, n), rkj) / (mN * nN * rkjN + 1e-20)
    # return jnp.arctan2(sin_phi_signed, cos_phi) % (2*jnp.pi) # (-π, π)
    return _theta_core(xi, xj, xk, xl) % (2.0 * jnp.pi)


# Your JAX-safe edge→(i,j,k,ℓ) map (unchanged)
@jax.jit
def map_edge_to_ijkl(points, triangles, a, b, t0, t1):
    tri0 = triangles[t0]
    pos_a = jnp.argmax(tri0 == a)
    pos_b = jnp.argmax(tri0 == b)
    is_ccw = ((pos_b - pos_a) % 3) == 1
    a_ccw = jnp.where(is_ccw, a, b)
    b_ccw = jnp.where(is_ccw, b, a)

    j_idx = jnp.argmax(tri0 == a_ccw)
    k_idx = jnp.argmax(tri0 == b_ccw)
    i_idx = 3 - (j_idx + k_idx)
    i_v = tri0[i_idx]; j_v = tri0[j_idx]; k_v = tri0[k_idx]

    tri1 = triangles[t1]
    mask = (tri1 != a_ccw) & (tri1 != b_ccw)
    idxs = jnp.array([0,1,2], dtype=jnp.int32)
    l_idx = jnp.sum(idxs * mask.astype(jnp.int32))
    l_v = tri1[l_idx]

    xi = points[i_v]; xj = points[j_v]; xk = points[k_v]; xl = points[l_v]
    return (xi, xj, xk, xl, i_v, j_v, k_v, l_v)

# ---- bending energy in θ with principal Δθ, analytic gradient ----
@jax.jit
def bending_energy_and_grad_theta(points,
                                  edges,
                                  triangles,
                                  tri_map,                 # (E,2) t0,t1
                                  preferred_angle,     # κ0_e
                                  c_b):
    E_total = 0.0
    grad = jnp.zeros_like(points)

    interior = (tri_map[:,1] >= 0)
    theta0_e = preferred_angle # map κ0 → θ0

    def edge_body(carry, e_idx):
        grad, E_total = carry
        is_int = interior[e_idx]

        def do_interior(e_idx):
            a  = edges[e_idx, 0]
            b  = edges[e_idx, 1]
            t0 = tri_map[e_idx, 0]
            t1 = tri_map[e_idx, 1]

            xi,xj,xk,xl,i_v,j_v,k_v,l_v = map_edge_to_ijkl(points, triangles, a, b, t0, t1)

            # signed θ (-π, π), then principal Δθ = wrap_to_pi(θ - θ0)
            theta = theta_signed_pl(xi, xj, xk, xl)
            dθ    = dihedral_grad_enhanced(xi, xj, xk, xl)

            dtheta = wrap_to_pi(theta - theta0_e[e_idx])   # <-- critical fix
            E_e = 0.5 * c_b * dtheta * dtheta
            w  = c_b * dtheta                               # dE = w * dθ

            grad_upd = (grad
                        .at[i_v].add(w * dθ["i"])
                        .at[j_v].add(w * dθ["j"])
                        .at[k_v].add(w * dθ["k"])
                        .at[l_v].add(w * dθ["l"]))
            return grad_upd, E_total + E_e

        def do_boundary(_):
            return grad, E_total

        return jax.lax.cond(is_int, do_interior, do_boundary, e_idx), None

    (grad, E_total), _ = jax.lax.scan(
        edge_body, (grad, E_total),
        jnp.arange(edges.shape[0], dtype=jnp.int32)
    )
    return E_total, grad


if __name__ == "__main__":
    from mesh import generate_equilateral_mesh
    from utils import build_edge_to_triangle_map
    import numpy as onp
    onp.random.seed(1)
    n = 2
    points, edges, triangles = generate_equilateral_mesh(
        n)  # Points (n_point, 3), Edges (n_edges, 2), Triangle (n_triangle, 3)
    edge_to_tri_map = build_edge_to_triangle_map(edges, triangles)  # Dictionary: maps the edge to two triangles
    E = edges.shape[0]
    tri_map = onp.full((E, 2), -1, dtype=onp.int32)
    for e_idx, tri_list in edge_to_tri_map.items():
        for j, t in enumerate(tri_list):
            tri_map[e_idx, j] = t

    # to JAX
    tri_map = jnp.array(tri_map)
    points = points.at[0,2].set(0.1)
    print(points)
    opt_pts = points
    hinge_curvs = compute_hinge_curvatures_ad(opt_pts, edges, triangles, tri_map)
    print(hinge_curvs)
    hinge_curvs_pl = compute_hinge_curvatures_pl(opt_pts, edges, triangles, tri_map)
    print(hinge_curvs_pl)
    hinge_angle = compute_hinge_angles(opt_pts, edges, triangles, tri_map)
    print(hinge_angle)
    # print(hinge_curvs+hinge_curvs_pl)
    self_test_pl_section2d()


    def hinge_energy_theta(points, edges, triangles, tri_map, k_edge, theta0):
        # per-edge: 0.5 * k * (θ - θ0)^2
        theta = compute_hinge_angles(points, edges, triangles, tri_map)
        dt = theta - theta0
        return 0.5 * jnp.sum(k_edge * dt * dt)

    k_edge = 1
    theta0 = onp.ones_like(hinge_angle)*jnp.pi
    # Gradient w.r.t. points will now use the analytic ∂θ/∂x:
    grad_E = jax.grad(hinge_energy_theta, argnums=0)(points, edges, triangles, tri_map, k_edge, theta0)
    print(grad_E)

