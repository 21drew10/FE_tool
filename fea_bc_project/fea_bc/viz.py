"""3D view of the mesh and its boundary conditions (PyVista).

    plot_selection(mesh, selection)   -> preview what a rule selects, before adding it
    plot_setup(bcs)                   -> the whole setup: supports (blue), forces (arrows)

The geometry-building functions (setup_geometry) contain no rendering, so a GUI can reuse
them with its own plotter and add picking on top later.
"""
import numpy as np
from .mesh import Mesh
from .selection import Selection
from .model import BoundaryConditions

COLORS = {"constraint": "royalblue", "point_force": "crimson", "face_force": "orangered",
          "traction": "darkorange", "pressure": "seagreen"}


def _pv():
    try:
        import pyvista as pv
        return pv
    except ImportError as e:
        raise ImportError("The 3D view needs PyVista:  pip install pyvista") from e


def surface_polydata(mesh: Mesh, tris=None):
    pv = _pv()
    tris = mesh.boundary_triangles if tris is None else tris
    faces = np.hstack([np.full((len(tris), 1), 3), tris]).ravel()
    return pv.PolyData(mesh.nodes, faces)


def setup_geometry(bcs: BoundaryConditions, arrow_fraction: float = 0.15) -> list:
    """Drawable pieces for every boundary condition: a list of dicts with
    id, kind, color, label, points (nodes), faces (PolyData or None), arrows (origins, vectors)."""
    pv = _pv()
    mesh = bcs.mesh
    span = np.linalg.norm(mesh.nodes.max(axis=0) - mesh.nodes.min(axis=0))
    pieces = []
    forces = {it.id: bcs.item_force(it).reshape(-1, 3) for it in bcs.items if it.kind != "constraint"}
    biggest = max([np.linalg.norm(v, axis=1).max() for v in forces.values()] + [0.0])
    for it in bcs.items:
        piece = {"id": it.id, "kind": it.kind, "color": COLORS[it.kind], "label": it.label,
                 "points": mesh.nodes[it.selection.node_ids], "faces": None, "arrows": None}
        if it.kind in ("face_force", "traction", "pressure"):
            piece["faces"] = surface_polydata(mesh, it.selection.triangles(mesh))
        if it.kind != "constraint" and biggest > 0:
            fv = forces[it.id]
            nz = np.flatnonzero(np.linalg.norm(fv, axis=1) > 0)
            vectors = fv[nz] / biggest * span * arrow_fraction     # longest arrow = 15% of part size
            piece["arrows"] = (mesh.nodes[nz], vectors)
        pieces.append(piece)
    return pieces


def _new_plotter(plotter, off_screen):
    pv = _pv()
    return plotter if plotter is not None else pv.Plotter(off_screen=off_screen)


def plot_selection(mesh: Mesh, selection: Selection, plotter=None, off_screen=False,
                   screenshot=None, show=True):
    """Preview a selection: part in grey, selected nodes (and surface faces) highlighted."""
    pv = _pv()
    pl = _new_plotter(plotter, off_screen)
    pl.add_mesh(surface_polydata(mesh), color="lightgrey", opacity=0.35, show_edges=True)
    tris = selection.triangles(mesh)
    if len(tris):
        pl.add_mesh(surface_polydata(mesh, tris), color="gold", opacity=0.8, show_edges=True)
    pts = pv.PolyData(mesh.nodes[selection.node_ids])
    pl.add_mesh(pts, color="black", point_size=10, render_points_as_spheres=True)
    pl.add_text(f"{selection.label}: {len(selection)} nodes, {len(tris)} surface triangles", font_size=10)
    pl.add_axes()
    return _finish(pl, screenshot, show, off_screen)


def plot_setup(bcs: BoundaryConditions, plotter=None, off_screen=False, screenshot=None, show=True):
    """Show the part with every support (blue points) and load (arrows, highlighted faces)."""
    pv = _pv()
    pl = _new_plotter(plotter, off_screen)
    pl.add_mesh(surface_polydata(bcs.mesh), color="lightgrey", opacity=0.35, show_edges=True)
    legend = []
    for piece in setup_geometry(bcs):
        if piece["faces"] is not None:
            pl.add_mesh(piece["faces"], color=piece["color"], opacity=0.35)
        pl.add_mesh(pv.PolyData(piece["points"]), color=piece["color"], point_size=11,
                    render_points_as_spheres=True)
        if piece["arrows"] is not None:
            origins, vectors = piece["arrows"]
            cloud = pv.PolyData(origins)
            cloud["vectors"] = vectors
            cloud.set_active_vectors("vectors")
            # arrow length = |vector| (already in mm, scaled so the largest load is 15% of the part)
            pl.add_mesh(cloud.glyph(orient="vectors", scale="vectors", factor=1.0), color=piece["color"])
        legend.append([f"[{piece['id']}] {piece['label']}", piece["color"]])
    if legend:
        pl.add_legend(legend, bcolor=None, size=(0.45, 0.04 * len(legend) + 0.04), loc="upper left")
    pl.add_axes()
    return _finish(pl, screenshot, show, off_screen)


def _finish(pl, screenshot, show, off_screen):
    if screenshot:
        pl.show(screenshot=screenshot, auto_close=False) if off_screen else pl.screenshot(screenshot)
    if show and not off_screen:
        pl.show()
    return pl
