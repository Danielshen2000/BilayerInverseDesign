import math
import jax.numpy as jnp

def generate_equilateral_mesh(n, spacing=1.0):
    """
    Generates an n x n equilateral triangle mesh in 3D (z=0), JAX-compatible.

    Args:
        n (int): Grid resolution.
        spacing (float): Distance between horizontally adjacent points.

    Returns:
        points (jnp.ndarray): Shape (n^2, 3), coordinates as (x, y, 0.0).
        edges (jnp.ndarray): Shape (num_edges, 2), edge point indices.
        triangles (jnp.ndarray): Shape (num_triangles, 3), triangle point indices.
    """
    height = math.sqrt(3) / 2 * spacing
    point_list = []

    for row in range(n):
        y = row * height
        for col in range(n):
            x = col * spacing + (spacing / 2 if row % 2 else 0)
            point_list.append((x, y, 0.0))  # 3D point with z = 0.0

    points = jnp.array(point_list)

    def point_index(row, col):
        return row * n + col

    tri_list = []
    edge_set = set()

    for row in range(n - 1):
        for col in range(n - 1):
            p0 = point_index(row, col)
            p1 = point_index(row, col + 1)
            p2 = point_index(row + 1, col)
            p3 = point_index(row + 1, col + 1)

            if row % 2 == 0:
                tri_list.append((p0, p1, p2))  # ccw
                tri_list.append((p1, p3, p2))  # ccw
            else:
                tri_list.append((p0, p1, p3))  # ccw
                tri_list.append((p0, p3, p2))  # ccw

    triangles = jnp.array(tri_list, dtype=int)

    # Extract unique edges
    for i, j, k in tri_list:
        for a, b in [(i, j), (j, k), (k, i)]:
            edge_set.add(tuple(sorted((a, b))))

    edges = jnp.array(sorted(edge_set), dtype=int)

    return points, edges, triangles