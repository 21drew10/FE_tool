"""Turning surface loads into nodal forces (linear triangles, constant traction per triangle)."""
import numpy as np


def triangle_areas_and_normals(nodes, tris):
    """Area (T,) and outward unit normal (T, 3) of each surface triangle."""
    a, b, c = (nodes[tris[:, i]] for i in range(3))
    cross = np.cross(b - a, c - a)
    twice_area = np.linalg.norm(cross, axis=1)
    return 0.5 * twice_area, cross / twice_area[:, None]


def traction_to_nodal(n_nodes, nodes, tris, traction):
    """Force per area `traction` ((3,) or (T,3), N/mm^2) -> global nodal force vector (3N,).
    Each triangle spreads traction*area equally over its 3 nodes (exact for constant traction)."""
    area, _ = triangle_areas_and_normals(nodes, tris)
    traction = np.broadcast_to(np.asarray(traction, float), (len(tris), 3))
    per_node = traction * (area / 3.0)[:, None]                  # (T, 3)
    f = np.zeros((n_nodes, 3))
    for k in range(3):
        np.add.at(f, tris[:, k], per_node)
    return f.ravel()


def total_force_to_nodal(n_nodes, nodes, tris, force):
    """Total force (3,) spread over the triangles in proportion to their area."""
    area, _ = triangle_areas_and_normals(nodes, tris)
    return traction_to_nodal(n_nodes, nodes, tris, np.asarray(force, float) / area.sum())


def pressure_to_nodal(n_nodes, nodes, tris, p):
    """Pressure p (MPa). Positive p pushes INTO the part (force = -p * outward normal * area)."""
    _, normal = triangle_areas_and_normals(nodes, tris)
    return traction_to_nodal(n_nodes, nodes, tris, -p * normal)
