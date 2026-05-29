import jax.numpy as jnp
def build_edge_to_triangle_map(edges, triangles):
    """
    Builds a dictionary mapping edge index to a list of triangle indices that share that edge.

    Args:
        edges (jnp.ndarray): (num_edges, 2) edge point indices.
        triangles (jnp.ndarray): (num_triangles, 3) triangle point indices.

    Returns:
        dict[int, list[int]]: edge_idx -> [tri_idx1] or [tri_idx1, tri_idx2]
    """
    edge_lookup = {tuple(sorted(e)): idx for idx, e in enumerate(edges.tolist())}
    edge_to_triangles = {idx: [] for idx in range(edges.shape[0])}

    for tri_idx, (a, b, c) in enumerate(triangles.tolist()):
        tri_edges = [tuple(sorted((a, b))),
                     tuple(sorted((b, c))),
                     tuple(sorted((c, a)))]
        for edge in tri_edges:
            edge_idx = edge_lookup[edge]
            edge_to_triangles[edge_idx].append(tri_idx)

    return edge_to_triangles

def classify_edge_angles(points, edges, edge_to_tri_map, tol=1e-3):
    """
    Classify *every* edge by its 0°, 60°, or 120° orientation,
    regardless of whether it's interior or boundary.
    """
    E = edges.shape[0]
    # compute 2D edge vectors
    vecs = points[edges[:,1]] - points[edges[:,0]]
    vecs2 = vecs[:, :2]  # drop z
    norms = jnp.linalg.norm(vecs2, axis=1, keepdims=True)
    unit = vecs2 / (norms + 1e-12)

    # angle ∈ [0, π)
    ang = jnp.mod(jnp.arctan2(unit[:,1], unit[:,0]), jnp.pi)
    # map to {0,1,2} for {0°,60°,120°}
    cls = jnp.round(3 * ang / jnp.pi).astype(int)

    horizontal = [i for i, c in enumerate(cls) if c == 0]
    sixty      = [i for i, c in enumerate(cls) if c == 1]
    one_twenty = [i for i, c in enumerate(cls) if c == 2]

    return {'horizontal': horizontal,
            '60': sixty,
            '120': one_twenty}
