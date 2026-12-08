"""Structured tetrahedral box mesh, for tests and demos (no Gmsh needed)."""
import numpy as np
from .mesh import Mesh

# 6 tetrahedra per hexahedron, all around the diagonal 0-6 (conforming between neighbouring cells)
_TETS = [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]


def make_box_mesh(size=(10.0, 10.0, 10.0), divisions=(1, 1, 1), origin=(0.0, 0.0, 0.0)) -> Mesh:
    nx, ny, nz = divisions
    xs, ys, zs = (np.linspace(0, s, n + 1) for s, n in zip(size, divisions))
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    nodes = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()]) + np.asarray(origin, dtype=float)

    def idx(i, j, k):
        return (i * (ny + 1) + j) * (nz + 1) + k

    elements = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                c = [idx(i, j, k), idx(i + 1, j, k), idx(i + 1, j + 1, k), idx(i, j + 1, k),
                     idx(i, j, k + 1), idx(i + 1, j, k + 1), idx(i + 1, j + 1, k + 1), idx(i, j + 1, k + 1)]
                for t in _TETS:
                    tet = [c[n] for n in t]
                    p = nodes[tet]
                    if np.linalg.det(p[1:] - p[0]) < 0:      # keep every tet positively oriented
                        tet[1], tet[2] = tet[2], tet[1]
                    elements.append(tet)
    return Mesh(nodes, np.array(elements))
