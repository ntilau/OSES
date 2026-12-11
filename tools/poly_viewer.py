#!/usr/bin/env python3
"""poly_viewer.py — interactive 3D viewer for ElectroSoft ``.poly`` PLC files.

Parses a TetGen-style ``.poly`` file (nodes + boundary facets with markers,
plus the custom ``#Boundaries`` table) and renders the boundary surface in 3D
with PyVista: orbit/zoom/pan camera, per-boundary colours, a scalar legend,
facet picking (click to inspect), and optional PNG screenshot.

Usage::

    python tools/poly_viewer.py data/stacked_transformer.poly
    python tools/poly_viewer.py data/stacked_transformer.poly --show-nodes --screenshot out.png --no-interactive

Requires: pyvista, numpy (matplotlib optional, only for the offscreen fallback).
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import numpy as np

try:
    import pyvista as pv

    _HAS_PYVISTA = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_PYVISTA = False

try:
    import matplotlib  # noqa: F401
    import matplotlib.pyplot as plt  # noqa: F401

    _HAS_MATPLOTLIB = True
except Exception:  # pragma: no cover - environment dependent
    _HAS_MATPLOTLIB = False


# --------------------------------------------------------------------------- #
# data model
# --------------------------------------------------------------------------- #
@dataclass
class Boundary:
    name: str
    labels: List[int] = field(default_factory=list)
    label: int = 0
    type: str = ""
    num_modes: int = 1
    impedance: float = 50.0
    n_faces: int = 0

    @property
    def marker(self) -> int:
        return self.labels[0] if self.labels else self.label


@dataclass
class PolyModel:
    name: str
    path: str
    dimension: int = 0
    formula: Optional[str] = None
    nodes: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    #: list of (marker, [vertex ids, 0-based])
    facets: List[Tuple[int, List[int]]] = field(default_factory=list)
    boundaries: List[Boundary] = field(default_factory=list)
    bbox: Optional[Tuple[np.ndarray, np.ndarray]] = None


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #
_FORMULA_RE = re.compile(r"^#\s*Formula\s+(\S+)", re.IGNORECASE)
_BOUNDARIES_RE = re.compile(r"^#\s*Boundaries\s+(\d+)\s*$", re.IGNORECASE)
_BC_TYPES = {
    "perfect_e": "PerfectE",
    "perfecte": "PerfectE",
    "perfect_h": "PerfectH",
    "perfecth": "PerfectH",
    "radiation": "Radiation",
    "wave_port": "WavePort",
    "waveport": "WavePort",
    "lumped_port": "LumpedPort",
    "lumpedport": "LumpedPort",
    "const_e": "ConstE",
    "conste": "ConstE",
    "const_h": "ConstH",
    "consth": "ConstH",
}


def _canonical_bc_type(tag: str) -> str:
    return _BC_TYPES.get(tag.strip().lower(), tag.strip())


def _data_lines(text: str) -> List[str]:
    """Return non-blank, non-comment lines of the file (positional sections)."""
    out: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        out.append(stripped)
    return out


def parse_poly(path: str | Path) -> PolyModel:
    """Parse a TetGen ``.poly`` file into a :class:`PolyModel`."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    lines = text.splitlines()

    model = PolyModel(name=path.stem, path=str(path))

    # Custom tables can appear anywhere; scan the raw lines.
    for line in lines:
        m = _FORMULA_RE.match(line.strip())
        if m and model.formula is None:
            model.formula = m.group(1).upper()

    for line in lines:
        m = _BOUNDARIES_RE.match(line.strip())
        if not m:
            continue
        count = int(m.group(1))
        idx = lines.index(line)
        for off in range(1, count + 1):
            if idx + off >= len(lines):
                break
            parts = lines[idx + off].split()
            if not parts:
                continue
            boundary = Boundary(name=parts[0])
            if len(parts) > 1:
                label_parts = parts[1].split(",")
                try:
                    label_vals = [int(p) for p in label_parts]
                except ValueError:
                    label_vals = [0]
                boundary.label = label_vals[0]
                boundary.labels = label_vals
            if len(parts) > 2:
                boundary.type = _canonical_bc_type(parts[2])
            if len(parts) > 3:
                try:
                    boundary.num_modes = int(parts[3])
                except ValueError:
                    pass
            if boundary.type == "LumpedPort" and len(parts) >= 5:
                try:
                    boundary.impedance = float(parts[4])
                except ValueError:
                    pass
            model.boundaries.append(boundary)
        break

    # Positional sections: strip comments/blanks, then walk through.
    data = _data_lines(text)
    cursor = 0

    # Node header: n_nodes dimension [attributes] [boundary_markers]
    if cursor < len(data):
        parts = data[cursor].split()
        try:
            n_nodes = int(parts[0])
            dimension = int(parts[1])
        except (ValueError, IndexError):
            n_nodes, dimension = 0, 0
        cursor += 1
        model.dimension = dimension
        coords = []
        for _ in range(n_nodes):
            if cursor >= len(data):
                break
            p = data[cursor].split()
            cursor += 1
            if len(p) < 1 + dimension:
                continue
            try:
                coords.append([float(v) for v in p[1 : 1 + dimension]])
            except ValueError:
                continue
        if coords:
            model.nodes = np.array(coords, dtype=float)
            if model.nodes.shape[1] == 2:
                model.nodes = np.column_stack([model.nodes, np.zeros(len(coords))])

    # Facet header: n_facets [markers_per_facet]
    if cursor < len(data):
        parts = data[cursor].split()
        try:
            n_facets = int(parts[0])
        except (ValueError, IndexError):
            n_facets = 0
        cursor += 1
        for _ in range(n_facets):
            if cursor >= len(data):
                break
            header = data[cursor].split()
            cursor += 1
            if len(header) < 3:
                # malformed facet record; skip
                continue
            try:
                npoly = int(header[0])
                nholes = int(header[1])
                marker = int(header[2])
            except ValueError:
                continue
            # Each polygon of the facet becomes one renderable face.
            for _ in range(npoly):
                if cursor >= len(data):
                    break
                vparts = data[cursor].split()
                cursor += 1
                if len(vparts) < 2:
                    continue
                try:
                    nverts = int(vparts[0])
                    ids = [int(v) - 1 for v in vparts[1 : 1 + nverts]]  # 1->0 based
                    if len(ids) >= 3:
                        model.facets.append((marker, ids))
                except ValueError:
                    continue
            # Hole lines carry coordinates only (no geometry); skip them.
            for _ in range(nholes):
                if cursor < len(data):
                    cursor += 1

    # Bounding box.
    if model.nodes.size:
        model.bbox = (model.nodes.min(axis=0), model.nodes.max(axis=0))

    # Count faces per boundary (a face matches if its marker is in labels).
    for boundary in model.boundaries:
        wanted = set(boundary.labels) if boundary.labels else {boundary.label}
        boundary.n_faces = sum(1 for m, _ in model.facets if m in wanted)

    return model


# --------------------------------------------------------------------------- #
# pyvista mesh building
# --------------------------------------------------------------------------- #
def _discrete_colors(n: int) -> List[Tuple[float, float, float]]:
    """Return *n* visually distinct RGB colours (0..1), colourblind-safe lead."""
    # Colourblind-safe qualitative palette (tol/Okabe-Ito lead) cycled if needed.
    base = [
        (0.000, 0.447, 0.741),  # blue
        (0.850, 0.325, 0.098),  # vermillion/orange
        (0.929, 0.694, 0.125),  # ochre
        (0.494, 0.184, 0.556),  # purple
        (0.466, 0.674, 0.188),  # green
        (0.301, 0.745, 0.933),  # sky blue
        (0.635, 0.078, 0.184),  # red
        (1.000, 0.733, 0.471),  # light orange
    ]
    return [base[i % len(base)] for i in range(n)]


def build_pv_mesh(model: PolyModel) -> pv.PolyData:
    """Build a PyVista PolyData from the model's boundary facets."""
    if not model.facets:
        raise ValueError("no facets to render")

    points = model.nodes
    # PyVista faces array: [npts, id, id, ..., npts, id, id, ...] (0-based).
    faces = []
    cell_marker = []
    for marker, verts in model.facets:
        faces.append(len(verts))
        faces.extend(verts)
        cell_marker.append(marker)

    faces_arr = np.array(faces, dtype=np.int64)
    mesh = pv.PolyData(points, faces_arr)
    mesh.cell_data["marker"] = np.array(cell_marker, dtype=np.int64)

    # Boundary index (position in boundaries list) for categorical colouring.
    bidx = []
    for marker, _ in model.facets:
        found = -1
        for i, b in enumerate(model.boundaries):
            wanted = set(b.labels) if b.labels else {b.label}
            if marker in wanted:
                found = i
                break
        bidx.append(found)
    mesh.cell_data["boundary_index"] = np.array(bidx, dtype=np.int64)
    return mesh


# --------------------------------------------------------------------------- #
# plotting
# --------------------------------------------------------------------------- #
def plot_model(
    model: PolyModel,
    *,
    show_nodes: bool = False,
    interactive: bool = True,
    screenshot: Optional[str] = None,
    cmap_name: str = "tab10",
    window_size: Tuple[int, int] = (1200, 900),
    camera_position: Optional[str] = None,
    opacity: float = 1.0,
) -> None:
    """Render *model* in 3D.

    If *interactive* is False (or PyVista is unavailable), falls back to a
    static matplotlib projection (XY plane) or simply reports statistics.

    Parameters
    ----------
    opacity : float
        Surface opacity in [0, 1] (1 = opaque, 0 = fully transparent).
    """
    if not _HAS_PYVISTA:
        _fallback_report(model, show_nodes=show_nodes, screenshot=screenshot)
        return

    mesh = build_pv_mesh(model)

    pl = pv.Plotter(title=f".poly viewer — {model.name}", window_size=window_size)
    pl.set_background("white")  # light theme; text/axes stay legible

    # One actor per boundary -> a real colour legend via add_legend.
    n_b = len(model.boundaries)
    colours = _discrete_colors(max(n_b, 1))
    any_added = False
    for i, boundary in enumerate(model.boundaries):
        wanted = set(boundary.labels) if boundary.labels else {boundary.label}
        sel_cells = [
            j for j, (m, _) in enumerate(model.facets) if m in wanted
        ]
        if not sel_cells:
            continue
        sub = mesh.extract_cells(sel_cells)
        color = colours[i % len(colours)]
        pl.add_mesh(
            sub,
            color=color,
            opacity=opacity,
            show_edges=True,
            line_width=0.5,
            edge_color=(0.35, 0.35, 0.35),
            label=f"{boundary.name}  (marker {boundary.marker}, {boundary.type}, "
            f"{boundary.n_faces} faces)",
        )
        any_added = True

    if not any_added:
        # No boundaries parsed: render all facets in a neutral colour.
        pl.add_mesh(mesh, color=(0.7, 0.7, 0.7), opacity=opacity,
                    show_edges=True,
                    line_width=0.5, edge_color=(0.4, 0.4, 0.4),
                    label="facets")

    if show_nodes and model.nodes.size:
        pl.add_points(model.nodes, color="black", point_size=4,
                      label="nodes", render_points_as_spheres=True)

    pl.add_legend(border=True, size=[0.18, 0.09])
    pl.add_axes()
    pl.add_bounding_box()

    # Camera: fit to data, slight isometric view.
    pl.camera_position = "iso"
    pl.reset_camera()
    if camera_position is not None:
        pl.camera_position = camera_position

    # ---- facet picking callback --------------------------------------- #
    def on_pick(picked_mesh, face_id):  # face_id = cell index in picked mesh
        try:
            cell_id = int(face_id)
        except (TypeError, ValueError):
            return
        # Map the picked cell back to the original mesh cell index.
        if hasattr(picked_mesh, "original_cell_id"):
            orig_cell = int(picked_mesh.original_cell_id[cell_id])
        else:
            orig_cell = cell_id
        if orig_cell < 0 or orig_cell >= len(model.facets):
            return
        marker, verts = model.facets[orig_cell]
        boundary = None
        for b in model.boundaries:
            wanted = set(b.labels) if b.labels else {b.label}
            if marker in wanted:
                boundary = b
                break
        coords = model.nodes[np.array(verts, dtype=np.int64)]
        cen = coords.mean(axis=0)
        lines = [
            f"facet cell {orig_cell}",
            f"  boundary : {boundary.name if boundary else '(none)'}",
            f"  marker   : {marker}",
            f"  type     : {boundary.type if boundary else ''}",
            f"  vertices : {[int(v) + 1 for v in verts]}",
            f"  centroid : ({cen[0]:.3f}, {cen[1]:.3f}, {cen[2]:.3f})",
        ]
        print("\n".join(lines))

    pl.enable_cell_picking(callback=on_pick, show_message=True,
                           color=(1.0, 0.8, 0.0), line_width=2.0)

    if screenshot:
        pl.show(auto_close=False, interactive=False)  # render a frame
        pl.screenshot(screenshot)
        print(f"wrote screenshot {screenshot}")
        if interactive:
            pl.show()  # keep the window open until the user closes it
    elif interactive:
        pl.show()  # blocks until the user closes the window
    else:
        pl.show(auto_close=False, interactive=False)


def _fallback_report(
    model: PolyModel,
    *,
    show_nodes: bool = False,
    screenshot: Optional[str] = None,
) -> None:
    """Non-PyVista fallback: matplotlib XY projection or plain stats."""
    print("pyvista not available — falling back to text/matplotlib report")
    print(f"model : {model.name}")
    print(f"formula: {model.formula}")
    print(f"nodes : {len(model.nodes)}")
    print(f"facets: {len(model.facets)}")
    print("boundaries:")
    for b in model.boundaries:
        print(f"  {b.name:14s} marker={b.marker} labels={b.labels} "
              f"type={b.type:10s} impedance={b.impedance} faces={b.n_faces}")

    if _HAS_MATPLOTLIB and model.nodes.size:
        fig, ax = plt.subplots(figsize=(7, 7))
        colours = _discrete_colors(len(model.boundaries))
        for i, boundary in enumerate(model.boundaries):
            wanted = set(boundary.labels) if boundary.labels else {boundary.label}
            pts = []
            for j, (m, verts) in enumerate(model.facets):
                if m in wanted:
                    pts.append(model.nodes[np.array(verts, dtype=np.int64)][:, :2])
            if pts:
                poly = np.vstack(pts)
                ax.scatter(poly[:, 0], poly[:, 1], s=8,
                           color=colours[i % len(colours)],
                           label=f"{boundary.name} ({boundary.marker})")
        if show_nodes:
            ax.scatter(model.nodes[:, 0], model.nodes[:, 1], s=4,
                       color="black", label="nodes")
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"{model.name} — XY projection of boundary facets")
        ax.legend(fontsize="small", loc="best")
        fig.tight_layout()
        if screenshot:
            fig.savefig(screenshot, dpi=150)
            print(f"wrote screenshot {screenshot}")
        else:
            plt.show()


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="View an ElectroSoft .poly PLC file in interactive 3D.")
    ap.add_argument("poly", help="path to the .poly file")
    ap.add_argument("--show-nodes", action="store_true",
                    help="also render the node points")
    ap.add_argument("--screenshot", metavar="PNG",
                    help="save a PNG screenshot instead of opening an interactive window")
    ap.add_argument("--no-interactive", action="store_true",
                    help="non-interactive mode (report stats / write screenshot only)")
    ap.add_argument("--cmap", default="tab10", help="colour map name (unused by discrete palette)")
    ap.add_argument("--opacity", type=float, default=1.0, metavar="0..1",
                    help="surface opacity/transparency (1 = opaque, 0 = fully transparent)")
    args = ap.parse_args(argv)

    poly_path = Path(args.poly)
    if not poly_path.exists():
        print(f"error: file not found: {poly_path}", file=sys.stderr)
        return 2

    model = parse_poly(poly_path)
    print(f"loaded {poly_path.name}: {len(model.nodes)} nodes, "
          f"{len(model.facets)} facets, {len(model.boundaries)} boundaries")
    for b in model.boundaries:
        print(f"  {b.name:14s} marker={b.marker} labels={b.labels} "
              f"type={b.type:10s} impedance={b.impedance} Ω faces={b.n_faces}")

    plot_model(
        model,
        show_nodes=args.show_nodes,
        interactive=not args.no_interactive,
        screenshot=args.screenshot,
        cmap_name=args.cmap,
        opacity=max(0.0, min(1.0, args.opacity)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
