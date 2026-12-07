"""Rule-based selection of nodes ("faces" and "points").

A Selection is just a set of node ids. For loads on a face, the surface triangles whose
three nodes are all in the selection are used (see Selection.triangles).
"""
from dataclasses import dataclass
import numpy as np
from .mesh import Mesh

_AXES = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


@dataclass
class Selection:
    node_ids: np.ndarray
    label: str = ""

    def __post_init__(self):
        self.node_ids = np.unique(np.asarray(self.node_ids, dtype=int))

    def __len__(self):
        return len(self.node_ids)

    def union(self, other: "Selection") -> "Selection":
        return Selection(np.union1d(self.node_ids, other.node_ids), f"{self.label} + {other.label}")

    def triangles(self, mesh: Mesh) -> np.ndarray:
        """Outward surface triangles of `mesh` whose 3 nodes are all selected, shape (T, 3)."""
        tris = mesh.boundary_triangles
        return tris[np.isin(tris, self.node_ids).all(axis=1)]


def _tol(mesh: Mesh, tol):
    if tol is not None:
        return float(tol)
    span = np.linalg.norm(mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0))
    return 1e-6 * span


def _finish(mesh: Mesh, mask: np.ndarray, label: str) -> Selection:
    ids = np.flatnonzero(mask)
    if len(ids) == 0:
        lo, hi = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
        raise ValueError(f"{label}: no nodes found. The mesh spans x[{lo[0]:g}, {hi[0]:g}] "
                         f"y[{lo[1]:g}, {hi[1]:g}] z[{lo[2]:g}, {hi[2]:g}]")
    return Selection(ids, label)


def select_plane(mesh: Mesh, normal, offset: float = 0.0, tol=None) -> Selection:
    """Nodes on the plane  normal . x = offset.  normal may be 'x', 'y', 'z' or a 3-vector."""
    n = np.array(_AXES[normal] if isinstance(normal, str) else normal, dtype=float)
    n = n / np.linalg.norm(n)
    dist = mesh.nodes @ n - offset
    label = f"plane {normal}={offset:g}" if isinstance(normal, str) else f"plane n={tuple(float(v) for v in np.round(n, 3))} d={offset:g}"
    return _finish(mesh, np.abs(dist) <= _tol(mesh, tol), label)


def select_box(mesh: Mesh, lo, hi, tol=None) -> Selection:
    """Nodes inside the axis-aligned box lo..hi (inclusive)."""
    t = _tol(mesh, tol)
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    mask = ((mesh.nodes >= lo - t) & (mesh.nodes <= hi + t)).all(axis=1)
    return _finish(mesh, mask, f"box {tuple(lo)}..{tuple(hi)}")


def select_sphere(mesh: Mesh, center, radius: float) -> Selection:
    """Nodes within `radius` of `center`."""
    d = np.linalg.norm(mesh.nodes - np.asarray(center, float), axis=1)
    return _finish(mesh, d <= radius, f"sphere c={tuple(center)} r={radius:g}")


def select_nearest(mesh: Mesh, point) -> Selection:
    """The single node closest to `point`."""
    d = np.linalg.norm(mesh.nodes - np.asarray(point, float), axis=1)
    i = int(np.argmin(d))
    return Selection([i], f"node {i} (nearest to {tuple(point)})")


def select_nodes(mesh: Mesh, ids, label: str = "") -> Selection:
    """Nodes by explicit id."""
    ids = np.asarray(ids, dtype=int)
    if ids.size == 0 or ids.min() < 0 or ids.max() >= mesh.n_nodes:
        raise ValueError("select_nodes: empty list or node id out of range")
    return Selection(ids, label or f"nodes {ids.tolist()[:6]}")
