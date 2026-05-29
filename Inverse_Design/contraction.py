import jax.numpy as jnp
import numpy as onp

def make_preferred_length_curvature(
    edges,
    edge_classes,
    l_horizontal,
    l_60,
    l_120
):
    """
    Constructs a preferred edge length vector, class-wise.

    Args:
        points (jnp.ndarray): (N, 3)
        edges (jnp.ndarray): (E, 2)
        edge_to_tri_map (dict[int, list[int]]): edge index -> triangle indices
        l_horizontal (float): preferred length for horizontal edges
        l_60 (float): preferred length for 60° edges
        l_120 (float): preferred length for 120° edges

    Returns:
        jnp.ndarray: (E,) preferred lengths for each edge
    """
    E = edges.shape[0]
    preferred = jnp.zeros(E)

    # Convert lists to arrays
    h_idx = jnp.array(edge_classes['horizontal'])
    s60_idx = jnp.array(edge_classes['60'])
    s120_idx = jnp.array(edge_classes['120'])

    # Assign values vectorially
    preferred = preferred.at[h_idx].set(l_horizontal)
    preferred = preferred.at[s60_idx].set(l_60)
    preferred = preferred.at[s120_idx].set(l_120)

    return preferred

def get_contraction(contraction_e1, contraction_e2, dir_1 = 0, dir_2 = 2/3*jnp.pi, dir_3 = 4/3*jnp.pi):
    contraction1 = -1*jnp.sqrt((contraction_e1*jnp.cos(dir_1))**2+(contraction_e2*jnp.sin(dir_1))**2)
    contraction2 = -1*jnp.sqrt((contraction_e1*jnp.cos(dir_2))**2+(contraction_e2*jnp.sin(dir_2))**2)
    contraction3 = -1*jnp.sqrt((contraction_e1*jnp.cos(dir_3))**2+(contraction_e2*jnp.sin(dir_3))**2)
    return contraction1, contraction2, contraction3

def get_equilibrium_length(contraction1, contraction2, physical_prop, deq):
    contraction = get_contraction(contraction1, contraction2)
    E1, E2, a1, a2 = physical_prop
    c1, c2, c3 = contraction
    l1 = deq*(1+E1*a1*c1/(E1*a1+E2*a2))
    l2 = deq*(1+E1*a1*c2/(E1*a1+E2*a2))
    l3 = deq*(1+E1*a1*c3/(E1*a1+E2*a2))
    return l1, l2, l3

def get_curvature(curvature_p1, curvature_p2, dir_1 = 0, dir_2 = 2/3*onp.pi, dir_3 = 4/3*onp.pi):
    curvature_1 = curvature_p1*(onp.cos(dir_1))**2+curvature_p2*(onp.sin(dir_1))**2
    curvature_2 = curvature_p1*(onp.cos(dir_2))**2+curvature_p2*(onp.sin(dir_2))**2
    curvature_3 = curvature_p1*(onp.cos(dir_3))**2+curvature_p2*(onp.sin(dir_3))**2
    return curvature_1, curvature_2, curvature_3

def timoshenko_curvature(contraction, physical_prop):
    E1, E2, a1, a2 = physical_prop
    m = a1/a2
    n = E1/E2
    h = a1+a2
    curvature = (6*(-1)*contraction*(1+m)**2)/((h)*(3*(1+m)**2+(1+m*n)*(m**2+1/(m*n))))
    return curvature

def get_neutural_axis(physical_prop):
    E1, E2, a1, a2 = physical_prop
    z1 = a2+a1/2
    z2 = a2/2
    z_bar = (E1*a1*z1+E2*a2*z2)/(E1*a1+E2*a2)
    return z_bar

def get_EI(physical_prop):
    E1, E2, a1, a2 = physical_prop
    z1 = a2 + a1 / 2
    z2 = a2 / 2
    z_bar = get_neutural_axis(physical_prop)
    I1 = 1/12*a1**3
    I2 = 1/12*a2**3
    EI_comp = E1*I1+E1*a1*(z1-z_bar)**2+E2*I2+E2*a2*(z2-z_bar)**2
    return EI_comp