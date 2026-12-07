"""Minimal mesh container: nodes + tetrahedra, plus the outward-facing surface triangles."""
from dataclasses import dataclass
from functools import cached_property
import numpy as np


@dataclass
class Mesh:
    nodes: np.ndarray      # (N, 3) float: x, y, z of each node
    elements: np.ndarray   # (M, 4) int:   node ids of each tetrahedron

    def __post_init__(self):
        self.nodes = np.asarray(self.nodes, dtype=float)
        self.elements = np.asarray(self.elements, dtype=int)
        if self.nodes.ndim != 2 or self.nodes.shape[1] != 3:
            raise ValueError(f"nodes must have shape (N, 3), got {self.nodes.shape}")
        if self.elements.ndim != 2 or self.elements.shape[1] != 4:
            raise ValueError(f"elements must have shape (M, 4), got {self.elements.shape}")
        if self.elements.size and (self.elements.min() < 0 or self.elements.max() >= len(self.nodes)):
            raise ValueError("elements refer to a node id that does not exist")

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @cached_property
    def boundary_triangles(self) -> np.ndarray:
        """(K, 3) int array of surface triangles, each ordered so its normal points OUT of the part."""
        el = self.elements
        # each tet face as (three face nodes, the tet node opposite to it)
        combos = [(1, 2, 3, 0), (0, 2, 3, 1), (0, 1, 3, 2), (0, 1, 2, 3)]
        tris = np.concatenate([el[:, [i, j, k]] for i, j, k, _ in combos])
        opp = np.concatenate([el[:, l] for *_, l in combos])

        key = np.sort(tris, axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        inverse = inverse.reshape(-1)
        if counts.max() > 2:
            raise ValueError("Mesh is not valid: a triangle is shared by more than 2 tetrahedra")
        on_surface = counts[inverse] == 1       # interior faces appear twice, surface faces once
        tris, opp = tris[on_surface].copy(), opp[on_surface]

        a, b, c = (self.nodes[tris[:, i]] for i in range(3))
        normal = np.cross(b - a, c - a)
        points_inward = np.einsum("ij,ij->i", normal, self.nodes[opp] - a) > 0
        tris[points_inward] = tris[points_inward][:, [0, 2, 1]]   # flip so normal points outward
        return tris
