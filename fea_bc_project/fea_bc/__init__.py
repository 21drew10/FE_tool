"""Boundary-condition module for the FEA project.

Units: mm, N, MPa.  DOF index of node n, direction d (x=0, y=1, z=2) is 3*n + d.
"""
from .mesh import Mesh
from .selection import (Selection, select_plane, select_box, select_sphere,
                        select_nearest, select_nodes)
from .model import BoundaryConditions, BuiltBCs, BCItem
from .testmesh import make_box_mesh

__all__ = ["Mesh", "Selection", "select_plane", "select_box", "select_sphere",
           "select_nearest", "select_nodes", "BoundaryConditions", "BuiltBCs",
           "BCItem", "make_box_mesh"]
