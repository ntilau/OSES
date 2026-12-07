"""Legacy-VTK export for the mixed H(div) x H(grad) Poisson solver.

The mixed solution stores the flux ``u`` as H(div) DOF coefficients and the
pressure ``p`` as one value per cell (RT0 x P0) or per node (RT1 x P1).  This
writer evaluates the flux at every element centroid and emits the usual
unstructured-grid file:

* ``POINT_DATA`` with the nodal pressure for RT1 x P1,
* ``CELL_DATA`` with the pressure (cell average for RT1) and the flux vector
  plus its magnitude.

The field is a steady-state quantity; the frequency only appears in the file
name chosen by the driver.
"""

from __future__ import annotations

from pathlib import Path
from typing import List

import numpy as np

from ..core.dof import hdiv_dof_map, scalar_dof_map
from ..core.shape_hdiv import shape_hdiv_2d, shape_hdiv_3d

__all__ = ["write_mixed_poisson_vtk"]


def _dimension(mesh) -> int:
    return 3 if getattr(mesh, "dim", 2) == 3 else 2


def _cell_flux(system, cell: int) -> np.ndarray:
    """Evaluate the H(div) flux at the centroid of *cell*."""
    mesh = system.mesh
    dim = _dimension(mesh)
    nodes = np.asarray(mesh.nodes, dtype=float)
    if dim == 2:
        geo = nodes[np.asarray(mesh.faces[cell])][:, :2]
        reference = np.array([[1.0 / 3.0, 1.0 / 3.0]])
        basis = shape_hdiv_2d(system.order, reference, geo)
    else:
        geo = nodes[np.asarray(mesh.tetras[cell])]
        reference = np.array([[0.25, 0.25, 0.25]])
        basis = shape_hdiv_3d(system.order, reference, geo)

    dof = hdiv_dof_map(mesh, system.order, cell)
    coefficients = np.asarray(system.u[np.asarray(dof.ids)], dtype=float)
    if system.order == 1:
        local = coefficients * np.asarray(dof.signs, dtype=float)
    else:
        local = np.asarray(dof.transform, dtype=float) @ coefficients
    return basis.N[0].T @ local


def _cell_pressure(system, cell: int) -> float:
    if system.order == 1:
        return float(system.p[cell])
    nodes = scalar_dof_map(system.mesh, 1, cell)
    return float(np.mean(system.p[np.asarray(nodes)]))


def write_mixed_poisson_vtk(system, filename: str | Path) -> Path:
    """Write *system* as a legacy VTK unstructured grid.

    Returns the path written (``filename`` with ``.vtk`` appended when the
    caller omitted the suffix).
    """
    if system.u is None or system.p is None:
        raise ValueError("the mixed Poisson system has no solution to write")

    mesh = system.mesh
    dim = _dimension(mesh)
    cells = (
        np.asarray(mesh.tetras, dtype=np.int64)
        if dim == 3
        else np.asarray(mesh.faces, dtype=np.int64)
    )
    n_cells = int(cells.shape[0])

    target = Path(f"{filename}.vtk")
    out: List[str] = []
    add = out.append

    add("# vtk DataFile Version 2.0\n")
    add("mixed poisson data\n")
    add("ASCII\n")
    add("DATASET UNSTRUCTURED_GRID\n")
    add(f"POINTS {mesh.n_nodes} double \n")
    for x, y, z in mesh.nodes:
        add(f"{x:.16g} {y:.16g} {z:.16g}\n")

    width = 4 if dim == 3 else 3
    add(f"CELLS {n_cells} {n_cells * (width + 1)}\n")
    for cell in cells:
        indices = " ".join(str(int(value)) for value in cell)
        add(f"{width} {indices}\n")
    add(f"CELL_TYPES {n_cells}\n")
    out.extend(("10\n" if dim == 3 else "5\n") for _ in range(n_cells))

    if system.order == 2:
        add(f"POINT_DATA {mesh.n_nodes}\n")
        add("SCALARS pressure float 1\n")
        add("LOOKUP_TABLE default\n")
        for value in system.p:
            add(f"{float(value):.16g}\n")

    fluxes = np.array([_cell_flux(system, cell) for cell in range(n_cells)])
    pressures = np.array([_cell_pressure(system, cell) for cell in range(n_cells)])

    add(f"CELL_DATA {n_cells}\n")
    add("SCALARS pressure float 1\n")
    add("LOOKUP_TABLE default\n")
    for value in pressures:
        add(f"{value:.16g}\n")
    add("SCALARS flux_magnitude float 1\n")
    add("LOOKUP_TABLE default\n")
    for vector in fluxes:
        add(f"{float(np.linalg.norm(vector)):.16g}\n")
    add("VECTORS flux float\n")
    for vector in fluxes:
        padded = np.zeros(3)
        padded[:dim] = vector
        add(f"{padded[0]:.16g} {padded[1]:.16g} {padded[2]:.16g}\n")

    target.write_text("".join(out))
    return target
