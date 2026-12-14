"""Numerical drivers registered in :data:`fe.api.DRIVERS`.

Importing this module is cheap (no meshing, no assembly), but it does pull in
NumPy and SciPy.  The command-line front end therefore imports it lazily, only
for commands that actually solve.

The drivers mirror the ``main.cpp`` flow of the original C++ version:

1. read the ``.poly`` model and mesh it (Triangle),
2. assemble and solve the formulation,
3. hand the system to the post-processor, which appends one line per
   frequency to ``<project>.s<N>p`` (merging with frequencies already in the
   file, exactly like ``post_processor::save_data``).

``em_ez_fw`` (Phase 2), ``em_e_fw`` (Phase 6), ``em_etz_fw_eig`` (Phase 7) and
``em_v_qs`` (Phase 11) have drivers; :func:`install` registers them and
:data:`fe.api.DRIVERS` remains the single source of truth.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
from scipy.io import mmwrite

from . import api
from .constants import C0, PI
from .core.options import UsageError
from .core.assemblers import (
    EMASystem,
    EMAVSystem,
    EMAVEigSystem,
    EMATVEigSystem,
    EMTESystem,
    EMESystem,
    EMEEigSystem,
    EMDVSystem,
    EMETZEigSystem,
    EMTMSystem,
    assemble_em_a_qs,
    assemble_em_a_qs_3d,
    assemble_em_av_fw,
    assemble_em_av_fw_eig,
    assemble_em_atv_fw_eig,
    assemble_em_e_fw,
    assemble_em_e_fw_eig,
    assemble_em_v_qs,
    assemble_em_v_qs_3d,
    assemble_em_etz_fw_eig,
    assemble_em_et_fw,
    assemble_em_ez_fw,
    assemble_mixed_poisson,
    compute_waveguide_modes,
    uniform_flux_dofs,
)
from .core.assemblers.em_et_fw import extract_solution_full as extract_et_solution_full
from .core.assemblers.em_ez_fw import extract_solution_full as extract_tmz_solution_full
from .core.multigrid import SolverOptions
from .mesh.mesh2d import mesh_from_poly
from .mesh.mesh3d import mesh3d_from_poly
from .post.field import freq_tag, write_field_vtk
from .post.mixed import write_mixed_poisson_vtk
from .post.radiation import write_radiation_vtk
from .post.vtk import write_mesh_vtk

__all__ = [
    "SolverResult",
    "TouchstoneEntry",
    "install",
    "merge_touchstone",
    "read_touchstone",
    "run_em_a_qs",
    "run_em_av_fw",
    "run_em_av_fw_eig",
    "run_em_e_fw",
    "run_em_e_fw_eig",
    "run_em_atv_fw_eig",
    "run_em_v_qs",
    "run_em_etz_fw_eig",
    "run_em_et_fw",
    "run_em_ez_fw",
    "run_em_dv_qs",
    "write_touchstone",
]


# ── Touchstone I/O (post_processor::save_data) ──────────────────────────────


@dataclass
class TouchstoneEntry:
    """One frequency row of a ``.sNp`` file."""

    freq_ghz: float
    values: List[complex]


def _read_entry(line: str) -> Optional[TouchstoneEntry]:
    tokens = line.split()
    if not tokens:
        return None
    try:
        freq_ghz = float(tokens[0])
        numbers = [float(token) for token in tokens[1:]]
    except ValueError:
        return None
    if not numbers or len(numbers) % 2:
        return None
    values = [
        complex(mag * np.cos(np.radians(ang)), mag * np.sin(np.radians(ang)))
        for mag, ang in zip(numbers[0::2], numbers[1::2])
    ]
    return TouchstoneEntry(freq_ghz=freq_ghz, values=values)


def read_touchstone(path: str | Path) -> Dict[float, List[complex]]:
    """Return ``{frequency_GHz: [S values, column-major]}`` from *path*.

    Unknown or malformed lines are skipped, matching the reference C++'s
    ``std::istringstream``-per-line merge loop.
    """
    data: Dict[float, List[complex]] = {}
    try:
        text = Path(path).read_text()
    except OSError:
        return data
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line[0] in "!#":
            continue
        entry = _read_entry(line)
        if entry is not None:
            data[entry.freq_ghz] = entry.values
    return data


def _format_row(freq_ghz: float, values: Sequence[complex]) -> str:
    # ``std::setw(10) << std::scientific << std::left << std::setprecision(8)``
    parts = [f"{freq_ghz:<10.8e}"]
    for value in values:
        mag = abs(value)
        ang = np.degrees(np.angle(value))
        parts.append(f" {mag:<14.8e} {ang:<14.8e}")
    return "".join(parts)


def write_touchstone(
    path: str | Path, name: str, entries: Dict[float, Sequence[complex]]
) -> Path:
    """Write *entries* sorted by frequency in the reference format."""
    target = Path(path)
    lines = ["! FES S-parameters", f"! {name}", "# GHz S MA R 50"]
    for freq_ghz in sorted(entries):
        lines.append(_format_row(freq_ghz, entries[freq_ghz]))
    target.write_text("\n".join(lines) + "\n")
    return target


def merge_touchstone(
    path: str | Path,
    name: str,
    freq_ghz: float,
    values: Sequence[complex],
) -> Path:
    """Insert one row into *path*, replacing any existing row at *freq_ghz*."""
    entries = read_touchstone(path)
    entries[float(freq_ghz)] = list(values)
    return write_touchstone(path, name, entries)


# ── results ─────────────────────────────────────────────────────────────────


@dataclass
class SolverResult:
    """What a driver returns; ``str()`` is the one-screen summary."""

    project: str
    assembly: str
    frequencies: List[float] = field(default_factory=list)
    systems: List[
        "EMTMSystem | EMTESystem | EMESystem | EMEEigSystem | EMETZEigSystem | EMATVEigSystem | EMAVEigSystem | EMDVSystem"
    ] = field(default_factory=list)
    sparam_files: List[Path] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)

    @property
    def n_modes(self) -> int:
        """S-parameter count: ``n_modes`` in 2D, ``wave_ports_num`` in 3D."""
        if not self.systems:
            return 0
        system = self.systems[0]
        if isinstance(system, EMESystem):
            return int(system.wave_ports_num)
        if isinstance(system, EMAVSystem):
            return int(system.wave_ports_num)
        if isinstance(system, EMATVEigSystem):
            return int(system.n_modes)
        if isinstance(system, EMAVEigSystem):
            return int(system.n_modes)
        if isinstance(system, EMTESystem):
            return int(system.n_modes)
        if isinstance(system, EMDVSystem):
            return 0
        return int(system.n_modes)

    @property
    def dof(self) -> int:
        if not self.systems:
            return 0
        system = self.systems[0]
        if isinstance(system, EMESystem):
            return int(system.dofnum)
        if isinstance(system, EMAVSystem):
            return int(system.dofnum)
        if isinstance(system, EMATVEigSystem):
            return int(system.dofnum)
        if isinstance(system, EMAVEigSystem):
            return int(system.dofnum)
        if isinstance(system, EMTESystem):
            return int(system.dof)
        if isinstance(system, EMEEigSystem):
            return int(system.dofnum)
        if isinstance(system, EMDVSystem):
            return int(system.n_hdiv + system.n_pressure)
        return int(system.dof)

    @property
    def eigen_systems(self) -> List[EMETZEigSystem | EMEEigSystem | EMATVEigSystem | EMAVEigSystem]:
        return [s for s in self.systems if isinstance(s, (EMETZEigSystem, EMEEigSystem, EMATVEigSystem, EMAVEigSystem))]

    def summary(self) -> str:
        lines = [
            f"{self.project}: {self.assembly} "
            f"{len(self.frequencies)} frequency(ies), {self.n_modes} mode(s), "
            f"{self.dof} DOF (p={self.systems[0].order})"
            if self.systems
            else f"{self.project}: {self.assembly} "
            f"{len(self.frequencies)} frequency(ies) (port eigenmodes only)",
        ]
        for system in self.systems:
            if isinstance(system, EMDVSystem):
                pair = "RT0 x P0" if system.order == 1 else "RT1 x P1"
                lines.append(f"  mixed Poisson ({pair})")
                lines.append(
                    f"  {system.n_hdiv} H(div) DOF, "
                    f"{system.n_pressure} pressure DOF, "
                    f"{system.boundary.size} prescribed flux DOF"
                )
                if system.p is not None and system.p.size:
                    lines.append(
                        f"  pressure range [{system.p.min():.6g}, "
                        f"{system.p.max():.6g}]"
                    )
                if system.u is not None and system.u.size:
                    lines.append(
                        f"  flux DOF range [{system.u.min():.6g}, "
                        f"{system.u.max():.6g}]"
                    )
                continue
            if isinstance(system, EMETZEigSystem):
                lines.append(f"  f = {system.freq:.8g} Hz")
                lines.append(
                    f"  {system.n_modes} mode(s) from "
                    f"{system.n_edge_dofs} edge DOFs "
                    f"({system.free_edges.size} free), "
                    f"{system.n_node_dofs} node DOFs"
                )
                for index, (beta, alpha, kc, prop) in enumerate(
                    zip(system.beta, system.alpha, system.kc, system.propagating),
                    start=1,
                ):
                    flag = " p" if prop else ""
                    lines.append(
                        f"    {index}: beta={beta:.6g} alpha={alpha:.6g} "
                        f"kc={kc:.6g}{flag}"
                    )
                continue
            if isinstance(system, EMEEigSystem):
                lines.append(f"  f = {system.freq:.8g} Hz")
                lines.append(
                    f"  {system.n_modes} mode(s) from {system.free.size} free "
                    f"edge DOFs ({system.dirichlet.size} Dirichlet)"
                )
                for index, (lam, kc, fres) in enumerate(
                    zip(
                        system.eigenvalues,
                        system.cutoff_wavenumbers,
                        system.resonant_frequencies,
                    ),
                    start=1,
                ):
                    lines.append(
                        f"    {index}: lambda={lam:.6g} kc={kc:.6g} "
                        f"f_res={fres / 1e9:.6g}GHz"
                    )
                continue
            if isinstance(system, EMAVEigSystem):
                lines.append(f"  f = {system.freq:.8g} Hz")
                lines.append(
                    f"  {system.n_modes} mode(s) from {len(system.free_v)} free "
                    f"A DoFs ({len(system.dirichlet_v)} Dirichlet)"
                )
                for index, (lam, kc, fres) in enumerate(
                    zip(
                        system.eigenvalues,
                        system.cutoff_wavenumbers,
                        system.resonant_frequencies,
                    ),
                    start=1,
                ):
                    lines.append(
                        f"    {index}: lambda={lam:.6g} kc={kc:.6g} "
                        f"f_res={fres / 1e9:.6g}GHz"
                    )
                continue
            if isinstance(system, EMATVEigSystem):
                lines.append(f"  f = {system.freq:.8g} Hz")
                lines.append(
                    f"  {system.n_modes} mode(s) from {len(system.free_v)} free "
                    f"A DoFs ({len(system.dirichlet_v)} Dirichlet)"
                )
                for index, (lam, kc, fres) in enumerate(
                    zip(
                        system.eigenvalues,
                        system.cutoff_wavenumbers,
                        system.resonant_frequencies,
                    ),
                    start=1,
                ):
                    lines.append(
                        f"    {index}: lambda={lam:.6g} kc={kc:.6g} "
                        f"f_res={fres / 1e9:.6g}GHz"
                    )
                continue
            if system.S is None:
                continue
            lines.append(f"  f = {system.freq:.8g} Hz")
            lines.append(f"  |S| =\n{20 * np.log10(np.abs(system.S))}")
        for path in self.sparam_files:
            lines.append(f"  wrote {path}")
        lines.extend(f"  note: {note}" for note in self.notes)
        return "\n".join(lines)

    def __str__(self) -> str:  # pragma: no cover - display only
        return self.summary()


# ── drivers ─────────────────────────────────────────────────────────────────


def _mesh_switches(plan: api.RunPlan) -> Optional[str]:
    return plan.options.poly_cmd or None


def _mesh_for_plan(plan: api.RunPlan):
    """Build the mesh for *plan*.

    CST ``.tet`` models are read directly with :func:`mesh3d_from_cst` (no
    TetGen needed; an optional ``bc<model>.tet`` beside the mesh supplies the
    boundary conditions).  HFSS projects (``.hfss`` project with
    ``current.pnt/.fac/.hyd`` beside it) are read directly with
    :func:`mesh3d_from_hfss`.  Everything else is meshed from its ``.poly`` file.
    """
    if Path(plan.model.path).suffix == ".tet":
        from .mesh.io_cst import mesh3d_from_cst

        return mesh3d_from_cst(plan.model.path, name=plan.model.name)
    if Path(plan.model.path).suffix == ".hfss":
        from .mesh.io_hfss import mesh3d_from_hfss

        return mesh3d_from_hfss(plan.model.path, name=plan.model.name)
    return mesh3d_from_poly(plan.model.path, _mesh_switches(plan))


def _solve_system(
    mesh,
    freq: float,
    plan: api.RunPlan,
    solve: bool = True,
) -> EMTMSystem:
    return assemble_em_ez_fw(
        mesh,
        freq,
        plan.options.p_ord,
        power=plan.options.power,
        solve=solve,
        solver=SolverOptions.from_options(plan.options, spd=False),
    )


def _solve_system_et(
    mesh,
    freq: float,
    plan: api.RunPlan,
    solve: bool = True,
) -> EMTESystem:
    return assemble_em_et_fw(
        mesh,
        freq,
        plan.options.p_ord,
        power=plan.options.power,
        solve=solve,
        solver=SolverOptions.from_options(plan.options, spd=False),
    )


def _new_result(plan: api.RunPlan) -> SolverResult:
    """Create the per-run result with its resolved frequency list."""
    return SolverResult(
        project=plan.project,
        assembly=plan.assembly,
        frequencies=list(plan.frequencies or [plan.options.freq]),
    )


def _log_mesh(log, mesh, elapsed: float) -> None:
    """Emit the reference's ``% Loading files:`` block for *mesh*."""
    if log is None:
        return
    log.mesh_loaded(
        int(mesh.n_nodes),
        int(mesh.n_edges),
        int(mesh.n_faces),
        int(getattr(mesh, "n_tetras", 0)),
        elapsed,
    )


def _dump_matrices(plan: api.RunPlan, system, output_dir: Path) -> List[Path]:
    """Write the assembled system matrices in Matrix Market format.

    Mirrors the reference C++ ``+matlab`` mode (``EqSys::SaveSystem``: the
    system matrix and right-hand side are written as ``A.mm`` and ``B.mm`` so
    they can be reloaded in MATLAB/Octave and compared against the frozen C++
    binaries' output).  SciPy's ``mmwrite`` appends ``.mtx`` regardless, so
    each matrix is written to a scratch name and renamed to the exact
    ``*.mm`` name the reference uses.  Returns the files written.
    """
    directory = Path(plan.options.matlab_dir or plan.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    for name, matrix in (("A", system.A), ("B", system.B)):
        if matrix is None:
            continue
        target = directory / f"{name}.mm"
        scratch = directory / f".{name}.mm.scratch"
        mmwrite(scratch, matrix)
        produced = Path(str(scratch) + ".mtx")
        os.replace(produced, target)
        written.append(target)
    return written


def _prepare_output(plan: api.RunPlan, mesh) -> Path:
    """Create the output directory and write the mesh VTK before assembly."""
    output_dir = Path(plan.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    # The reference C++ writes the mesh before assembly, so 2D files carry the PLC
    # edges only (``Savefield`` predates the connectivity build).
    write_mesh_vtk(mesh, output_dir / plan.project)
    return output_dir


def _write_sparams(
    result: SolverResult,
    plan: api.RunPlan,
    output_dir: Path,
    freq: float,
    system,
    n_ports: int,
) -> None:
    """Append one row per frequency to ``<project>.s<N>p``."""
    if system.S is None or not plan.options.sparam or n_ports == 0:
        return
    path = output_dir / f"{plan.project}.s{n_ports}p"
    # Column-major, exactly like the reference C++.
    values = [system.S[j, i] for i in range(n_ports) for j in range(n_ports)]
    result.sparam_files.append(
        merge_touchstone(path, plan.project, freq / 1e9, values)
    )


def run_em_ez_fw(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for the 2D TMz scalar Helmholtz formulation."""
    options = plan.options
    result = _new_result(plan)

    t_mesh = time.perf_counter()
    mesh = mesh_from_poly(
        plan.model.path, _mesh_switches(plan), h_ord=options.h_ord
    )
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)

    if options.matlab:
        output_dir = Path(plan.options.matlab_dir or plan.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = _prepare_output(plan, mesh)
    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        system = _solve_system(mesh, freq, plan, solve=not options.matlab)
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
        if options.matlab:
            # ``+matlab`` dumps the system and skips solve/post-processing,
            # mirroring the reference C++ ``Option::MATLAB`` mode.
            result.notes.extend(
                f"wrote {path}" for path in _dump_matrices(plan, system, output_dir)
            )
            if log is not None:
                log.frequency_total(time.perf_counter() - t_freq)
            continue
        t_save = time.perf_counter()
        if log is not None:
            log.saving_begin()
        t_fields = time.perf_counter()
        if options.field:
            write_field_vtk(
                mesh,
                extract_tmz_solution_full(system),
                freq,
                output_dir / plan.project,
                assembly=plan.assembly,
                order=options.p_ord,
            )
        if options.rad:
            # ``rad`` is a 3D post-processor, but the reference C++ runs it for every
            # formulation; a 2D mesh simply has no radiation faces.
            write_radiation_vtk(
                mesh,
                extract_tmz_solution_full(system),
                freq,
                output_dir / plan.project,
                order=options.p_ord,
                n_theta=options.n_theta,
                n_phi=options.n_phi,
            )
        t_fields = time.perf_counter() - t_fields
        t_sparams = time.perf_counter()
        _write_sparams(result, plan, output_dir, freq, system, system.n_modes)
        t_sparams = time.perf_counter() - t_sparams
        if log is not None:
            log.save_sparams(t_sparams)
            log.save_fields(t_fields)
            log.saving_total(time.perf_counter() - t_save)
            log.frequency_total(time.perf_counter() - t_freq)

    return result


def run_em_et_fw(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for the 2D transverse-E (in-plane) H(curl) formulation."""
    options = plan.options
    result = _new_result(plan)

    t_mesh = time.perf_counter()
    mesh = mesh_from_poly(
        plan.model.path, _mesh_switches(plan), h_ord=options.h_ord
    )
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)

    if options.matlab:
        output_dir = Path(plan.options.matlab_dir or plan.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = _prepare_output(plan, mesh)
    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        system = _solve_system_et(mesh, freq, plan, solve=not options.matlab)
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
        if options.matlab:
            result.notes.extend(
                f"wrote {path}" for path in _dump_matrices(plan, system, output_dir)
            )
            if log is not None:
                log.frequency_total(time.perf_counter() - t_freq)
            continue
        t_save = time.perf_counter()
        if log is not None:
            log.saving_begin()
        t_fields = time.perf_counter()
        if options.field:
            write_field_vtk(
                mesh,
                extract_et_solution_full(system),
                freq,
                output_dir / plan.project,
                assembly=plan.assembly,
                order=options.p_ord,
            )
        if options.rad:
            write_radiation_vtk(
                mesh,
                extract_et_solution_full(system),
                freq,
                output_dir / plan.project,
                order=options.p_ord,
                n_theta=options.n_theta,
                n_phi=options.n_phi,
            )
        t_fields = time.perf_counter() - t_fields
        t_sparams = time.perf_counter()
        _write_sparams(result, plan, output_dir, freq, system, system.n_modes)
        t_sparams = time.perf_counter() - t_sparams
        if log is not None:
            log.save_sparams(t_sparams)
            log.save_fields(t_fields)
            log.saving_total(time.perf_counter() - t_save)
            log.frequency_total(time.perf_counter() - t_freq)

    return result


def run_em_av_fw(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for the 3D H(curl) x H(grad) A-V formulation.

    Like :func:`run_em_e_fw` but assembles the mixed vector-potential /
    scalar-potential system with the gauge-fixing projector.  The reference
    C++ re-meshes the PLC with TetGen on every run and never caches the
    result, so the mesh is generated here and reused for the whole frequency
    list.
    """
    options = plan.options
    result = _new_result(plan)
    solver_opts = SolverOptions.from_options(options, spd=False)

    t_mesh = time.perf_counter()
    mesh = _mesh_for_plan(plan)
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)

    if options.matlab:
        output_dir = Path(plan.options.matlab_dir or plan.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = _prepare_output(plan, mesh)
    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        system = assemble_em_av_fw(
            mesh,
            freq,
            options.p_ord,
            power=options.power,
            e_inc=options.E if options.einc else None,
            k_inc=options.k if options.einc else None,
            solve=not options.matlab,
            eig_tol=options.eig_tol,
            shift=options.shift or None,
            n_modes=options.n_modes or None,
            solver=solver_opts,
        )
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
        if options.matlab:
            result.notes.extend(
                f"wrote {path}" for path in _dump_matrices(plan, system, output_dir)
            )
            if log is not None:
                log.frequency_total(time.perf_counter() - t_freq)
            continue
        t_save = time.perf_counter()
        if log is not None:
            log.saving_begin()
        t_fields = time.perf_counter()
        if options.field:
            write_field_vtk(
                mesh,
                system.Sol,
                freq,
                output_dir / plan.project,
                assembly=plan.assembly,
                order=options.p_ord,
                dofnum_s=system.dofnum_s,
            )
        if options.rad:
            write_radiation_vtk(
                mesh,
                system.Sol,
                freq,
                output_dir / plan.project,
                order=options.p_ord,
                n_theta=options.n_theta,
                n_phi=options.n_phi,
                e_inc=options.E if options.einc else None,
            )
        t_fields = time.perf_counter() - t_fields
        t_sparams = time.perf_counter()
        n_ports = int(system.wave_ports_num)
        _write_sparams(result, plan, output_dir, freq, system, n_ports)
        t_sparams = time.perf_counter() - t_sparams
        if log is not None:
            log.save_sparams(t_sparams)
            log.save_fields(t_fields)
            log.saving_total(time.perf_counter() - t_save)
            log.frequency_total(time.perf_counter() - t_freq)

    return result


def run_em_e_fw(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for the 3D H(curl) curl-curl formulation.

    The reference C++ re-meshes the PLC with TetGen on every run and never caches the
    result, so unlike the 2D driver the mesh is generated here and reused for
    the whole frequency list.  The port bookkeeping (propagation constants and
    the shift) is printed only to stdout.

    *log*, when supplied, receives the exhaustive stage-by-stage timing trace
    (``% Loading files:``, ``--- Frequency = ... ---``, ``% Assembly
    Symmetric:``, ``% Double precision Complex Solver``, ``% Saving data:``).
    """
    options = plan.options
    result = _new_result(plan)
    solver_opts = SolverOptions.from_options(options, spd=False)

    t_mesh = time.perf_counter()
    mesh = _mesh_for_plan(plan)
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)

    if options.matlab:
        output_dir = Path(plan.options.matlab_dir or plan.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = _prepare_output(plan, mesh)
    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        system = assemble_em_e_fw(
            mesh,
            freq,
            options.p_ord,
            power=options.power,
            e_inc=options.E if options.einc else None,
            k_inc=options.k if options.einc else None,
            n_dd=options.n_dd or 1,
            preconditioner=options.dd_preconditioner or "dd_gs",
            mxd=options.mxd,
            robin_order=options.dd_robin_order,
            robin_beta_scale=options.dd_robin_beta_scale,
            n_harm=options.n_harm,
            nl_mtrl_name=options.nl_mtrl_name,
            kerr=options.kerr,
            relax=options.relax,
            solve=not options.matlab,
            eig_tol=options.eig_tol,
            eig_solver=options.eig_solver,
            solver=solver_opts,
            log=log,
        )
        result.systems.append(system)
        if options.matlab:
            result.notes.extend(
                f"wrote {path}" for path in _dump_matrices(plan, system, output_dir)
            )
            if log is not None:
                log.frequency_total(time.perf_counter() - t_freq)
            continue
        t_save = time.perf_counter()
        if log is not None:
            log.saving_begin()
        t_fields = time.perf_counter()
        if options.field:
            write_field_vtk(
                mesh,
                system.Sol,
                freq,
                output_dir / plan.project,
                assembly=plan.assembly,
                order=options.p_ord,
            )
        if options.rad:
            write_radiation_vtk(
                mesh,
                system.Sol,
                freq,
                output_dir / plan.project,
                order=options.p_ord,
                n_theta=options.n_theta,
                n_phi=options.n_phi,
                e_inc=options.E if options.einc else None,
            )
        t_fields = time.perf_counter() - t_fields
        t_sparams = time.perf_counter()
        n_ports = int(system.wave_ports_num)
        _write_sparams(result, plan, output_dir, freq, system, n_ports)
        t_sparams = time.perf_counter() - t_sparams
        if log is not None:
            log.save_sparams(t_sparams)
            log.save_fields(t_fields)
            log.saving_total(time.perf_counter() - t_save)
            log.frequency_total(time.perf_counter() - t_freq)

    return result


def _run_em_e_fw_eigen(
    plan: api.RunPlan, mesh, options, result: SolverResult, log=None
) -> SolverResult:
    """Waveguide port eigenmode analysis for a 3D wave-port model.

    Computes the port propagation constants, cutoff wavenumbers and cutoff
    frequencies for every ``WavePort`` boundary using
    :func:`compute_waveguide_modes` (ARPACK shift-invert by default).  No
    driven system is assembled and no Touchstone file is written; the mode
    table is reported through the result's notes and summary.
    """
    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        modes = compute_waveguide_modes(
            mesh,
            freq,
            options.p_ord,
            n_modes=options.n_modes or None,
            shift=options.shift or None,
            eig_tol=options.eig_tol,
        )
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
        for port in modes:
            tag = f"{port['name']} (label={port['label']})"
            for m in range(port["num_modes"]):
                beta = port["mode_beta"][m]
                kc = port["kc"][m]
                cutoff = port["cutoff"][m]
                flag = " p" if bool(port["propagating"][m]) else ""
                result.notes.append(
                    f"{tag}: m{m} beta={beta.imag:.6g} alpha={beta.real:.6g} "
                    f"kc={kc:.6g} fc={cutoff / 1e9:.6g}GHz{flag}"
                )
        if log is not None:
            log.frequency_total(time.perf_counter() - t_freq)
    return result


def run_em_etz_fw_eig(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for the 2D transmission-line cross-section eigenproblem.

    The reference C++ meshes once (the project constructor) and runs the cross-section
    analysis once per frequency; ``equation_system`` skips solver and
    post-processing for this formulation, so the only file written next to the
    model is the mesh ``.vtk`` from the project constructor.

    A 3D wave-port model is handled as a waveguide port eigenmode analysis
    (``em_e_fw`` port machinery via ARPACK shift-invert): the driven system is
    not assembled and no Touchstone file is written.
    """
    options = plan.options
    result = _new_result(plan)

    if plan.model.dimension == 3:
        t_mesh = time.perf_counter()
        mesh = _mesh_for_plan(plan)
        _log_mesh(log, mesh, time.perf_counter() - t_mesh)
        result.assembly = "em_e_fw"
        return _run_em_e_fw_eigen(plan, mesh, options, result, log=log)

    t_mesh = time.perf_counter()
    mesh = mesh_from_poly(
        plan.model.path, _mesh_switches(plan), h_ord=options.h_ord
    )
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)
    _prepare_output(plan, mesh)
    prev_beta: Optional[np.ndarray] = None
    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        system = assemble_em_etz_fw_eig(
            mesh,
            freq,
            options.p_ord,
            n_modes=options.n_modes or None,
            shift=options.shift or None,
            ortho=options.ortho,
            eig_tol=options.eig_tol,
            solver=options.eig_solver,
            prev_beta=prev_beta,
        )
        prev_beta = system.mode_beta
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
            if system.n_modes:
                log.port_modes(
                    "Cross-section",
                    [complex(beta.imag, beta.real) for beta in system.mode_beta],
                )
            log.frequency_total(time.perf_counter() - t_freq)
    return result


def run_em_e_fw_eig(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for 3D domain eigenmodes (EM_EigenModeSolver).

    Solves the generalized eigenproblem S x = lambda T x on a tetrahedral
    cavity with PerfectE (n x E = 0) boundary conditions, where S is the
    curl-curl stiffness and T the epsr-weighted mass matrix.  The eigenvalues
    give the cavity cutoff wavenumbers kc = sqrt(lambda) and the resonant
    frequencies f_res = c0 * kc / (2*pi).  No Touchstone file is written; the
    mode table is reported through the result's notes and summary.
    """
    options = plan.options
    result = _new_result(plan)

    t_mesh = time.perf_counter()
    mesh = _mesh_for_plan(plan)
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)
    _prepare_output(plan, mesh)

    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        system = assemble_em_e_fw_eig(
            mesh,
            freq,
            options.p_ord,
            n_modes=options.n_modes or None,
            shift=options.shift or None,
            solver=options.eig_solver,
            eig_tol=options.eig_tol,
        )
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
            log.frequency_total(time.perf_counter() - t_freq)
    return result


def run_em_av_fw_eig(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for 3D domain eigenmodes using the A-V formulation.

    Solves the generalized eigenproblem ``S_AA a = lambda M_schur a`` on a
    tetrahedral cavity with PerfectE (n x E = 0) boundary conditions, where
    ``S_AA`` is the curl-curl stiffness on the vector (A) DoFs and
    ``M_schur = TT_AA - TT_AV @ inv(TT_VV) @ TT_VA`` is the Schur complement
    of the projector-weighted mass matrix on the combined [V, A] DoFs.  The
    eigenvalues give the cavity cutoff wavenumbers kc = sqrt(lambda) and the
    resonant frequencies ``f_res = c0 * kc / (2*pi)``.  No Touchstone file is
    written; the mode table is reported through the result's notes and summary.

    3D only: raises ``UsageError`` for non-3D models.
    """
    options = plan.options
    result = _new_result(plan)

    t_mesh = time.perf_counter()
    mesh = _mesh_for_plan(plan)
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)
    _prepare_output(plan, mesh)

    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        system = assemble_em_av_fw_eig(
            mesh,
            freq,
            options.p_ord,
            n_modes=options.n_modes or None,
            shift=options.shift or None,
            solver=options.eig_solver,
            eig_tol=options.eig_tol,
        )
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
            log.frequency_total(time.perf_counter() - t_freq)
    return result


def run_em_atv_fw_eig(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for A-V eigenmodes with 2D/3D dimensional dispatch.

    Mirrors :func:`run_em_etz_fw_eig` by branching on the model's dimension:

    * **3D model** — domain eigenproblem ``S_AA a = lambda M_schur a`` (the
      original ``em_atv_fw_eig`` behavior).  When WavePort/LumpedPort
      boundaries are present, port eigenmode analysis is reported through
      ``result.notes`` using the em_av_fw port machinery
      (``_port_modes_av``, shift-invert ARPACK on the full coupled [A, V] port
      pencil); no driven domain system is assembled and no Touchstone file is
      written.
    * **2D model** — triangular mesh via Triangle, domain eigenmodes only
      (no waveport analysis in 2D).  Solves the 2D A-V Schur-complement
      eigenproblem on edge (H(curl)) and nodal (H(grad)) DoFs.
    """
    options = plan.options
    result = _new_result(plan)

    if plan.model.dimension == 2:
        # ── 2D: triangular mesh via Triangle, domain eigenmodes only ──
        t_mesh = time.perf_counter()
        mesh = mesh_from_poly(
            plan.model.path, _mesh_switches(plan), h_ord=options.h_ord
        )
        _log_mesh(log, mesh, time.perf_counter() - t_mesh)
        _prepare_output(plan, mesh)
        mesh.build_2d_edge_connectivity()

        for freq in result.frequencies:
            if log is not None:
                log.frequency(freq)
                t_freq = time.perf_counter()
            t_assemble = time.perf_counter()
            system = assemble_em_atv_fw_eig(
                mesh,
                freq,
                options.p_ord,
                n_modes=options.n_modes or None,
                shift=options.shift or None,
                solver=options.eig_solver,
                eig_tol=options.eig_tol,
            )
            result.systems.append(system)
            if log is not None:
                log.assembly_and_solve(time.perf_counter() - t_assemble)
                log.frequency_total(time.perf_counter() - t_freq)
        return result

    # ── 3D: waveguide port cross-section analysis only ──
    # (3D domain cavity eigenmodes now live in run_em_av_fw_eig / em_av_fw_eig.)
    t_mesh = time.perf_counter()
    mesh = _mesh_for_plan(plan)
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)
    _prepare_output(plan, mesh)

    has_waveports = any(
        bc.type in ("WavePort", "LumpedPort") for bc in mesh.boundaries
    )
    if not has_waveports:
        raise UsageError(
            "em_atv_fw_eig on a 3D model requires WavePort/LumpedPort "
            "boundaries (cross-section port analysis); use "
            "+formula em_av_fw_eig for 3D domain cavity eigenmodes"
        )

    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()

        # Waveguide port eigenmode analysis: compute port modes via the
        # em_av_fw A-V port machinery and report them; no domain solve.
        system = assemble_em_atv_fw_eig(
            mesh,
            freq,
            options.p_ord,
            n_modes=options.n_modes or None,
            shift=options.shift or None,
            solver=options.eig_solver,
            eig_tol=options.eig_tol,
            solve=False,
        )
        system.solver = "port"
        result.systems.append(system)
        kk = (2.0 * PI * freq / C0) ** 2
        for port in system.ports:
            tag = f"{port.name} (label={port.label})"
            for m in range(port.n_modes):
                b = port.mode_beta[m]
                # AVPort.mode_beta = gamma = sqrt(kc^2 - k0^2):
                #   |imag| > |real|  => propagating (k0 > kc, beta_phys = |imag|)
                #   |real| > |imag|  => evanescent  (k0 < kc, alpha = |real|)
                if abs(b.imag) > abs(b.real):
                    beta_phys = abs(b.imag)
                    alpha = abs(b.real)
                    propagating = True
                else:
                    beta_phys = abs(b.real)
                    alpha = abs(b.imag)
                    propagating = False
                kc2 = kk + b * b
                kc = float(np.sqrt(np.real(kc2))) if np.real(kc2) >= 0 else 0.0
                fc = C0 * kc / (2.0 * PI)
                flag = " p" if propagating else ""
                result.notes.append(
                    f"{tag}: m{m} beta={beta_phys:.6g} alpha={alpha:.6g} "
                    f"kc={kc:.6g} fc={fc / 1e9:.6f}GHz{flag}"
                )
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
            log.frequency_total(time.perf_counter() - t_freq)
    return result


def run_em_a_qs(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for magnetostatics (nodal P1, ``+cur`` boundary currents).

    Solves the vector-potential Poisson equation ``∇ · ∇A = J`` with current
    ``I`` entering through conductor boundaries (``+cur <bnd> <I>``) and
    prescribed ``A`` values from ``+volt <bnd> <V>``.

    2D models use triangular P1 elements (one DOF per node, out-of-plane Az);
    3D models use tetrahedral P1 elements (three DOFs per node, Ax/Ay/Az).
    The reference C++ assembles once per frequency, solves the symmetric
    positive-definite system, and writes no Touchstone file
    (``wave_ports_num = 0``).
    """
    options = plan.options
    result = _new_result(plan)
    solver_opts = SolverOptions.from_options(options, spd=True)

    t_mesh = time.perf_counter()
    if plan.model.dimension == 3:
        mesh = _mesh_for_plan(plan)
    else:
        mesh = mesh_from_poly(
            plan.model.path, _mesh_switches(plan), h_ord=options.h_ord
        )
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)
    if options.matlab:
        output_dir = Path(plan.options.matlab_dir or plan.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = _prepare_output(plan, mesh)
    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        if plan.model.dimension == 3:
            system = assemble_em_a_qs_3d(
                mesh,
                options.p_ord,
                options.Vbnd,
                freq=freq,
                solve=not options.matlab,
                solver=solver_opts,
                currents=options.cur_bnd,
            )
        else:
            system = assemble_em_a_qs(
                mesh,
                options.p_ord,
                options.Vbnd,
                freq=freq,
                solve=not options.matlab,
                solver=solver_opts,
                currents=options.cur_bnd,
            )
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
        if options.matlab:
            result.notes.extend(
                f"wrote {path}" for path in _dump_matrices(plan, system, output_dir)
            )
            if log is not None:
                log.frequency_total(time.perf_counter() - t_freq)
            continue
        t_save = time.perf_counter()
        if log is not None:
            log.saving_begin()
        t_fields = time.perf_counter()
        if options.field:
            phi = (
                system.phi[:, None]
                if system.phi is not None
                else np.zeros((system.dof, 1))
            )
            write_field_vtk(
                mesh,
                phi,
                freq,
                output_dir / plan.project,
                assembly=plan.assembly,
                order=options.p_ord,
            )
        t_fields = time.perf_counter() - t_fields
        t_sparams = time.perf_counter()
        _write_sparams(result, plan, output_dir, freq, system, system.n_modes)
        t_sparams = time.perf_counter() - t_sparams
        if log is not None:
            log.save_sparams(t_sparams)
            log.save_fields(t_fields)
            log.saving_total(time.perf_counter() - t_save)
            log.frequency_total(time.perf_counter() - t_freq)
    return result


def run_em_v_qs(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for electrostatics (nodal P1, ``+volt`` Dirichlet values).

    2D models use triangular P1 elements; 3D models use tetrahedral P1 elements.
    The reference C++ assembles once per frequency, solves the non-symmetric
    system, and writes no Touchstone file (``wave_ports_num = 0``).  The field
    export is enabled by ``#Formula em_v_qs`` itself: ``detectFormula`` sets
    ``opt->field`` when the tag comes from the model file, which
    :func:`fe.api.plan_run` mirrors.
    """
    options = plan.options
    result = _new_result(plan)
    solver_opts = SolverOptions.from_options(options, spd=True)

    t_mesh = time.perf_counter()
    if plan.model.dimension == 3:
        mesh = _mesh_for_plan(plan)
    else:
        mesh = mesh_from_poly(
            plan.model.path, _mesh_switches(plan), h_ord=options.h_ord
        )
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)
    if options.matlab:
        output_dir = Path(plan.options.matlab_dir or plan.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = _prepare_output(plan, mesh)
    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        if plan.model.dimension == 3:
            system = assemble_em_v_qs_3d(
                mesh,
                options.p_ord,
                options.Vbnd,
                freq=freq,
                solve=not options.matlab,
                solver=solver_opts,
            )
        else:
            system = assemble_em_v_qs(
                mesh,
                options.p_ord,
                options.Vbnd,
                freq=freq,
                solve=not options.matlab,
                solver=solver_opts,
            )
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
        if options.matlab:
            result.notes.extend(
                f"wrote {path}" for path in _dump_matrices(plan, system, output_dir)
            )
            if log is not None:
                log.frequency_total(time.perf_counter() - t_freq)
            continue
        t_save = time.perf_counter()
        if log is not None:
            log.saving_begin()
        t_fields = time.perf_counter()
        if options.field:
            phi = (
                system.phi[:, None]
                if system.phi is not None
                else np.zeros((system.dof, 1))
            )
            write_field_vtk(
                mesh,
                phi,
                freq,
                output_dir / plan.project,
                assembly=plan.assembly,
                order=options.p_ord,
            )
        t_fields = time.perf_counter() - t_fields
        t_sparams = time.perf_counter()
        _write_sparams(result, plan, output_dir, freq, system, system.n_modes)
        t_sparams = time.perf_counter() - t_sparams
        if log is not None:
            log.save_sparams(t_sparams)
            log.save_fields(t_fields)
            log.saving_total(time.perf_counter() - t_save)
            log.frequency_total(time.perf_counter() - t_freq)
    return result


def _hdiv_flux_by_label(plan: api.RunPlan, mesh) -> np.ndarray:
    """Resolve ``+flux BND UX UY [UZ]`` names to boundary H(div) DOF values.

    RT0 (``+p 1``) stores one integral normal flux per boundary entity; RT1
    (``+p 2``) additionally stores the linear normal-flux moments of every
    boundary edge/face.  The element order comes from the plan's ``+p``.
    """
    options = plan.options
    if not options.flux_bnd:
        return np.zeros(0, dtype=float)
    names = {boundary.name: int(boundary.label) for boundary in mesh.boundaries}
    by_label: Dict[int, List[float]] = {}
    for name, vector in options.flux_bnd.items():
        if name not in names:
            available = ", ".join(sorted(names)) or "(none)"
            raise ValueError(
                f"unknown boundary {name!r} in +flux; model boundaries: {available}"
            )
        label = names[name]
        if label in by_label and not np.allclose(by_label[label], vector):
            raise ValueError(
                f"boundaries sharing label {label} received conflicting fluxes"
            )
        by_label[label] = list(vector)
    return uniform_flux_dofs(mesh, by_label, order=int(options.p_ord))


def _dump_mixed(plan: api.RunPlan, system, output_dir: Path) -> List[Path]:
    """Write the mixed saddle-point matrix and right-hand side as ``A.mm``/``B.mm``."""
    directory = Path(plan.options.matlab_dir or plan.output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    written: List[Path] = []
    payload = (
        ("A", system.matrix),
        ("B", None if system.rhs is None else np.asarray(system.rhs)[:, None]),
    )
    for name, data in payload:
        if data is None:
            continue
        target = directory / f"{name}.mm"
        scratch = directory / f".{name}.mm.scratch"
        mmwrite(scratch, data)
        produced = Path(str(scratch) + ".mtx")
        os.replace(produced, target)
        written.append(target)
    return written


def run_em_dv_qs(plan: api.RunPlan, log=None) -> SolverResult:
    """Driver for the mixed H(div) x H(grad) Poisson problem.

    ``+p 1`` selects RT0 x P0 and ``+p 2`` selects RT1 x P1.  The source is the
    constant ``+source F``; boundary flux is prescribed from the ``.poly``
    labels with ``+flux BND UX UY [UZ]``, which supplies a uniform flux
    *vector* on every boundary entity carrying that label.  Boundaries
    without an entry have zero normal flux.  RT0 stores one integral normal
    flux per boundary entity; RT1 additionally stores the linear normal-flux
    moments of every boundary edge/face, so a uniform density ``u0`` gives the
    zeroth moment ``u0 . n * measure`` and one third of that per linear
    moment (the linear edge moment vanishes in 2D).

    This formulation has no ports and no Touchstone output.  With ``+field``
    it writes ``<project>_<freq>_hdiv.vtk`` (flux at element centroids and the
    pressure); ``+matlab`` dumps the saddle-point matrix and right-hand side.
    """
    options = plan.options
    result = _new_result(plan)

    order = int(options.p_ord)
    if order not in (1, 2):
        raise ValueError(
            "em_dv_qs supports +p 1 (RT0 x P0) or +p 2 (RT1 x P1); "
            f"got +p {order}"
        )

    t_mesh = time.perf_counter()
    if plan.model.dimension == 3:
        mesh = _mesh_for_plan(plan)
    else:
        mesh = mesh_from_poly(
            plan.model.path, _mesh_switches(plan), h_ord=options.h_ord
        )
    _log_mesh(log, mesh, time.perf_counter() - t_mesh)

    if options.matlab:
        output_dir = Path(options.matlab_dir or plan.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    else:
        output_dir = _prepare_output(plan, mesh)

    flux = _hdiv_flux_by_label(plan, mesh)
    solver_opts = SolverOptions.from_options(options, spd=False)

    for freq in result.frequencies:
        if log is not None:
            log.frequency(freq)
            t_freq = time.perf_counter()
        t_assemble = time.perf_counter()
        system = assemble_mixed_poisson(
            mesh,
            source=options.source,
            flux=None if not flux.size else flux,
            order=order,
            solve=not options.matlab,
            solver=solver_opts,
        )
        result.systems.append(system)
        if log is not None:
            log.assembly_and_solve(time.perf_counter() - t_assemble)
        if options.matlab:
            result.notes.extend(
                f"wrote {path}" for path in _dump_mixed(plan, system, output_dir)
            )
            if log is not None:
                log.frequency_total(time.perf_counter() - t_freq)
            continue
        t_save = time.perf_counter()
        if log is not None:
            log.saving_begin()
        t_fields = time.perf_counter()
        if options.field:
            path = write_mixed_poisson_vtk(
                system, output_dir / f"{plan.project}_{freq_tag(freq)}_hdiv"
            )
            result.notes.append(f"wrote {path}")
        t_fields = time.perf_counter() - t_fields
        if log is not None:
            log.save_fields(t_fields)
            log.saving_total(time.perf_counter() - t_save)
            log.frequency_total(time.perf_counter() - t_freq)
    return result


def install() -> None:
    """Register the available drivers in :data:`fe.api.DRIVERS`."""
    api.DRIVERS.setdefault("em_a_qs", run_em_a_qs)
    api.DRIVERS.setdefault("em_av_fw", run_em_av_fw)
    api.DRIVERS.setdefault("em_av_fw_eig", run_em_av_fw_eig)
    api.DRIVERS.setdefault("em_ez_fw", run_em_ez_fw)
    api.DRIVERS.setdefault("em_e_fw", run_em_e_fw)
    api.DRIVERS.setdefault("em_e_fw_eig", run_em_e_fw_eig)
    api.DRIVERS.setdefault("em_atv_fw_eig", run_em_atv_fw_eig)
    api.DRIVERS.setdefault("em_etz_fw_eig", run_em_etz_fw_eig)
    api.DRIVERS.setdefault("em_et_fw", run_em_et_fw)
    api.DRIVERS.setdefault("em_v_qs", run_em_v_qs)
    api.DRIVERS.setdefault("em_dv_qs", run_em_dv_qs)


install()
