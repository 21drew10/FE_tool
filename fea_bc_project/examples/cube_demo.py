"""Demo: support one end of a 60 x 10 x 10 mm bar, load the other end, check, and draw it.
Run from the project folder:  python examples/cube_demo.py
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from fea_bc import BoundaryConditions, make_box_mesh, select_plane, select_nearest
from fea_bc.viz import plot_setup, plot_selection

mesh = make_box_mesh(size=(60, 10, 10), divisions=(6, 2, 2))

bcs = BoundaryConditions(mesh)
bcs.fix(select_plane(mesh, "x", 0.0))                                   # fixed wall
bcs.face_force(select_plane(mesh, "x", 60.0), (0, 0, -300.0))           # 300 N down on the free end
bcs.pressure(select_plane(mesh, "z", 10.0), 0.5)                        # 0.5 MPa pressing on the top
bcs.point_force(select_nearest(mesh, (30, 5, 0)), (100.0, 0, 0))        # a point force on the underside

print(bcs.summary())
fixed_dofs, fixed_values, f = bcs.build()
print("fixed_dofs", fixed_dofs.shape, " fixed_values", fixed_values.shape, " f", f.shape)

if "--no-view" not in sys.argv:
    plot_selection(mesh, select_plane(mesh, "x", 60.0))                  # preview a selection
    plot_setup(bcs)                                                      # the whole setup
