# fea_bc: boundary conditions for the FEA project

Units: **mm, N, MPa**. Global DOF index of node `n`, direction `d` (x=0, y=1, z=2) is `3*n + d`.

## Quick start
```python
from fea_bc import BoundaryConditions, make_box_mesh, select_plane, select_nearest
from fea_bc.viz import plot_selection, plot_setup

mesh = make_box_mesh(size=(60, 10, 10), divisions=(6, 2, 2))   # or Mesh(nodes, elements) from Gmsh

bcs = BoundaryConditions(mesh)
bcs.fix(select_plane(mesh, "x", 0.0))                                # fixed support
bcs.constrain(select_plane(mesh, "y", 0.0), y=0.2)                   # prescribed displacement (mm)
bcs.face_force(select_plane(mesh, "x", 60.0), (0, 0, -300))          # TOTAL force over a face
bcs.traction(select_plane(mesh, "z", 10.0), (0, 0, -2.0))            # force per area (MPa)
bcs.pressure(select_plane(mesh, "z", 10.0), 0.5)                     # positive = pushes into the part
bcs.point_force(select_nearest(mesh, (30, 5, 0)), (100, 0, 0))       # force on one node

print(bcs.summary())                       # includes warnings, e.g. "Under-constrained"
fixed_dofs, fixed_values, f = bcs.build()  # <- what goes to the solver
plot_setup(bcs)                            # 3D view
```

## What the solver receives
| name | shape | meaning |
|---|---|---|
| `fixed_dofs` | `(K,)` int | global dof indices that are constrained |
| `fixed_values` | `(K,)` float | imposed displacement (mm) at each of those dofs |
| `f` | `(3N,)` float | nodal forces (N); `f.reshape(-1, 3)` gives one row per node |

## Selecting "faces" and "points" (by rule, previewed in 3D)
`select_plane(mesh, "x" | "y" | "z" | (nx, ny, nz), offset)`, `select_box(mesh, lo, hi)`,
`select_sphere(mesh, center, radius)`, `select_nearest(mesh, point)`, `select_nodes(mesh, ids)`.
Preview with `plot_selection(mesh, selection)` before adding it.
Surface loads (face_force, traction, pressure) use the outside triangles whose 3 nodes are all selected;
selecting a plane through the inside of the part gives a clear error for these.

## Modelling choices (mention in the report)
- Loads on faces are spread **by triangle area**, 1/3 of each triangle to each of its nodes, so the sum always equals the requested total.
- Pressure acts along the outward surface normal; positive pressure pushes into the part.
- Conflicting constraints on the same node and direction raise an error in `build()`.
- `check()` rigid-body test: warns if the supports still let the part move or spin.

## For the GUI person (later)
`bcs.items` lists every condition (id, kind, selection, values) so it can be shown, edited and deleted (`bcs.remove(id)`).
`viz.setup_geometry(bcs)` returns the drawable pieces without rendering, so a GUI can draw them in its own PyVista plotter and add click-picking on top.

## Run
```
pip install -r requirements.txt
python -m pytest tests -q
python examples/cube_demo.py            # opens the 3D windows
python examples/cube_demo.py --no-view  # print only
```
