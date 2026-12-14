"""Formulation-specific assemblers ported from ``cpp/src/assemble_*.cpp``.

Each module exposes one ``assemble_*`` function with the same pipeline as the
reference C++: build the edge connectivity, number the DOFs, assemble the element
matrices, apply the boundary conditions, build the transfinite-element port
system, and solve.  The results are ordinary NumPy/SciPy objects so they can be
inspected and compared against the golden corpus.

The v0.1 C++ sources are frozen; the modules here are the replacement for them.
"""

from __future__ import annotations

from .em_atv_fw_eig import EMATVEigSystem, assemble_em_atv_fw_eig
from .em_av_fw import EMAVSystem, assemble_em_av_fw
from .em_av_fw_eig import EMAVEigSystem, assemble_em_av_fw_eig
from .em_e_fw import (
    FDPort,
    EMESystem,
    assemble_em_e_fw,
    compute_waveguide_modes,
)
from .em_e_fw_dd import assemble_em_e_fw_dd
from .em_e_fw_eig import EMEEigSystem, assemble_em_e_fw_eig
from .em_e_fw_nl import assemble_em_e_fw_nl
from .em_v_qs import EMVSystem, assemble_em_v_qs, assemble_em_v_qs_3d
from .em_a_qs import EMASystem, assemble_em_a_qs, assemble_em_a_qs_3d
from .em_etz_fw_eig import EMETZEigSystem, assemble_em_etz_fw_eig
from .em_et_fw import EMTESystem, WavePort, assemble_em_et_fw
from .em_ez_fw import EMTMSystem, WavePort, assemble_em_ez_fw
from .errors import NullRightHandSideError
from .em_dv_qs import (
    EMDVSystem,
    assemble_mixed_poisson,
    hdiv_boundary_dofs,
    uniform_flux_dofs,
)

__all__ = [
    "EMASystem",
    "EMAVSystem",
    "EMAVEigSystem",
    "EMATVEigSystem",
    "FDPort",
    "EMESystem",
    "EMEEigSystem",
    "EMDVSystem",
    "NullRightHandSideError",
    "compute_waveguide_modes",
    "EMVSystem",
    "EMETZEigSystem",
    "EMTMSystem",
    "EMTESystem",
    "WavePort",
    "assemble_em_a_qs",
    "assemble_em_a_qs_3d",
    "assemble_em_av_fw",
    "assemble_em_av_fw_eig",
    "assemble_em_atv_fw_eig",
    "assemble_em_e_fw",
    "assemble_em_e_fw_dd",
    "assemble_em_e_fw_eig",
    "assemble_em_e_fw_nl",
    "assemble_em_v_qs",
    "assemble_em_etz_fw_eig",
    "assemble_em_et_fw",
    "assemble_em_ez_fw",
    "assemble_mixed_poisson",
    "hdiv_boundary_dofs",
    "uniform_flux_dofs",
]
