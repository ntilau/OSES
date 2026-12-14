"""Command-line option handling.

This module preserves the C++ solver's ``+flag value`` grammar.  The parser also implements the flags that the
C++ usage text documents but whose generic one-token parser never actually
applied (``+gmres``, ``+nl``, ``+rad``, ``+dd``, ``+einc``, ``+fs``), plus the
output controls ``+tfe``/``+sparam``.

``parse_argv(argv)``
    Documented behaviour: multi-value flags, ``-flag`` negation for the output
    controls, and a positional frequency.

Accepts argv *without* the program name and returns an :class:`Options`.
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass, field as _dc_field
from typing import Dict, List, Optional, Sequence

ASSEMBLY_TYPES = (
    "em_av_fw",
    "em_av_fw_eig",
    "em_atv_fw_eig",
    "em_e_fw",
    "em_e_fw_eig",
    "em_v_qs",
    "em_et_fw",
    "em_a_qs",
    "em_dv_qs",
    "em_ez_fw",
    "em_etz_fw_eig",
)

SOLVER_TYPES = ("direct", "gmres")

#: Alternate spellings accepted by ``+formula``.  C++ falls back to em_e_fw for
#: anything unknown, so unknown names are accepted rather than rejected.
#: Kept empty: DD/NL are capabilities of em_e_fw, not separate formulations,
#: so em_e_fw_dd/em_e_fw_nl/em_e_fw_schur/em_e_fw_dd_schur all fall through
#: to the default em_e_fw in normalize_assembly.
_FORMULA_ALIASES: Dict[str, str] = {}


class UsageError(ValueError):
    """Raised when a flag is missing a required value."""

def normalize_assembly(name: str) -> str:
    """Map a formula/assembly name to its canonical lowercase spelling."""
    value = str(name).strip().lower()
    value = _FORMULA_ALIASES.get(value, value)
    return value if value in ASSEMBLY_TYPES else "em_e_fw"

def normalize_solver(name: str) -> str:
    """Map a solver name; anything other than ``gmres`` is ``direct``."""
    return "gmres" if str(name).strip().lower() == "gmres" else "direct"

# ── C++ numeric conversion semantics ────────────────────────────────────────
#
# std::stod / std::stoull accept a leading numeric prefix and ignore trailing
# junk; the callers catch conversion failures and use 0.  Python's float() is
# stricter, so emulate the prefix behaviour for parity.

_CPP_DOUBLE = re.compile(
    r"^[ \t\n\r\f\v]*[+-]?(?:"
    r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    r"|inf(?:inity)?"
    r"|nan(?:\([^)]*\))?"
    r")",
    re.IGNORECASE,
)
_CPP_INTEGER = re.compile(r"^[ \t\n\r\f\v]*[+-]?\d+")

def cpp_stod(text: str) -> float:
    """Emulate ``std::stod``; return 0.0 when no numeric prefix exists."""
    match = _CPP_DOUBLE.match(str(text))
    if not match:
        return 0.0
    token = match.group(0).strip().lower()
    sign = -1.0 if token.startswith("-") else 1.0
    unsigned = token.lstrip("+-")
    if unsigned.startswith("inf"):
        return sign * math.inf
    if unsigned.startswith("nan"):
        return math.nan
    try:
        return float(token)
    except ValueError:  # pragma: no cover - regex should guarantee validity
        return 0.0

def cpp_stoull(text: str) -> int:
    """Emulate ``std::stoull`` including its unsigned wraparound."""
    match = _CPP_INTEGER.match(str(text))
    if not match:
        return 0
    token = match.group(0).strip()
    try:
        value = int(token, 10)
    except ValueError:  # pragma: no cover
        return 0
    return value % (1 << 64)

def _as_bool(value: str) -> bool:
    """C++ ``getB``: only the exact string ``"1"`` is true."""
    return value == "1"


# ── Nested configuration objects ────────────────────────────────────────────
#
# The flat :class:`Options` god-object is organized into nested config
# dataclasses.  Each nested object owns a cluster of formerly-top-level fields;
# the flat names survive as properties on :class:`Options` so existing readers
# (drivers, CLI, tests) keep working unchanged.

@dataclass
class MultigridOptions:
    """p-multigrid-preconditioned iterative solve controls (``+mg``).

    Mirrors the flat ``mg``, ``mg_damping``, ``mg_sweeps``, ``mg_smoother``,
    ``mg_min_dof`` fields of :class:`Options`.
    """

    enabled: bool = False
    """Whether p-multigrid preconditioning is active (``+mg``)."""
    damping: float = 0.4
    """Damped-Jacobi factor (capped by ``1/rho``)."""
    sweeps: int = 2
    """Pre/post sweeps per multigrid level."""
    smoother: str = "jacobi"
    """``'jacobi'``, ``'chebyshev'``, or ``'sgs'`` smoothing."""
    min_dof: int = 5000
    """Systems smaller than this stay on the direct solver."""


@dataclass
class DDOptions:
    """Domain decomposition controls (``+dd``).

    Mirrors the flat ``dd``, ``n_dd``, ``dd_preconditioner``,
    ``dd_robin_order``, ``dd_robin_beta_scale`` fields of :class:`Options`.
    """

    enabled: bool = False
    """Whether domain decomposition is active (``+dd <n>``)."""
    n_dd: int = 0
    """Number of geometric subdomains (0/1 = no partitioning)."""
    preconditioner: str = "dd_gs"
    """``'dd_gs'``/``'dd_jacobi'`` (Robin GMRES), ``'gs'``/``'jacobi'``
    (direct Schur interface relaxation)."""
    robin_order: int = 1
    """Robin transmission-condition order (1 = first-order, 2 = second-order)."""
    robin_beta_scale: float = 1.0
    """Scale of the second-order Robin coefficient (only for order >= 2)."""


@dataclass
class SweepOptions:
    """Frequency sweep controls (``+fs`` / ``+l_freq`` / ``+h_freq`` / ``+n_freqs``)."""

    l_freq: float = 0.0
    """Sweep low frequency [Hz]."""
    h_freq: float = 0.0
    """Sweep high frequency [Hz]."""
    n_freqs: int = 1
    """Number of sweep points."""
    freq_explicit: bool = False
    """True when ``+f``/``+fs``/positional frequency was given on the CLI."""


@dataclass
class Options:
    """Solver options shared by the CLI, API, and oracle harness.

    Field names and defaults mirror ``cpp/include/option.h``; the trailing
    group holds Python-only controls.  The ``mg``/``dd``/``sweep`` clusters
    are stored in nested config objects (see :class:`MultigridOptions`,
    :class:`DDOptions`, :class:`SweepOptions`) and remain reachable under
    their historical flat names via properties.
    """

    # C++ option members (flat fields not part of a nested config)
    solver: str = "direct"
    assembly: str = "em_e_fw"
    name: str = ""
    dbg: bool = False
    dbl: bool = True
    niter: int = 0
    toll: float = 0.0
    h_ord: int = 0
    p_ord: int = 1
    freq: float = 5e9
    n_jor_gs: bool = True
    #: Whether block-Gauss-Seidel (``True``) or block-Jacobi (``False``) is
    #: used as the DD Krylov relaxation.
    E: List[float] = _dc_field(default_factory=lambda: [0.0, 0.0, 0.0])
    k: List[float] = _dc_field(default_factory=lambda: [0.0, 0.0, 0.0])
    einc: bool = False
    field: bool = False
    rad: bool = False
    n_theta: float = 0.0
    n_phi: float = 0.0
    poly: bool = True
    poly_cmd: str = ""
    href_cmd: str = ""
    n_harm: int = 0
    relax: float = 0.0
    power: float = 1.0
    Vbnd: Dict[str, float] = _dc_field(default_factory=dict)
    cli_override: Dict[str, str] = _dc_field(default_factory=dict)

    # Python-only controls (flat fields not part of a nested config)
    tfe: bool = True
    sparam: bool = True
    sgl: bool = False
    quiet: bool = False
    gmres_restart: int = 0
    n_modes: int = 0
    nl: bool = False
    """Kerr nonlinear harmonic balance active (``+nl``)."""
    nl_mtrl_name: str = ""
    kerr: float = 0.0
    #: Mixed-precision direct solver (``+mxd``): factor the monolithic direct
    #: system or DD subdomain blocks in single precision with SuperLU and
    #: recover double precision by iterative refinement.
    mxd: bool = False
    #: ``em_dv_qs``: constant source density ``f`` in ``div u = f``.
    source: float = 0.0
    #: ``em_dv_qs``: boundary name -> uniform flux vector ``(ux, uy[, uz])``.
    #: Every boundary without an entry gets zero normal flux.
    flux_bnd: Dict[str, List[float]] = _dc_field(default_factory=dict)
    #: ``em_a_qs``: boundary name -> entering current ``I`` (normal entering
    #: current on a conductor boundary) via ``+cur <bnd> <I>``.
    cur_bnd: Dict[str, float] = _dc_field(default_factory=dict)
    #: User-specified shift for the eigenmode solver (0.0 = use default).
    shift: float = 0.0
    #: Accepted for compatibility; the Schur-complement eigen solver needs no
    #: orthogonalisation projection, so this has no effect.
    ortho: bool = True
    #: ARPACK tolerance for the sparse eigenmode solver path (0.0 = default).
    eig_tol: float = 0.0
    #: Eigen solver path: ``"auto"``, ``"dense"`` or ``"arpack"``
    #: (``"arnoldi"`` is a deprecated alias for ``"arpack"``).
    eig_solver: str = "auto"
    #: Dump the assembled system matrices (``A.mm``, ``B.mm``) in Matrix
    #: Market format instead of solving (``+matlab``; mirrors the C++
    #: ``Option::MATLAB`` mode that writes the system for comparison in
    #: MATLAB/Octave).
    matlab: bool = False
    #: Directory for the dumped matrices (default: the run output directory).
    #: A leading ``@`` on the CLI value is stripped, so ``+matlab @../FESOld/``
    #: writes into ``../FESOld/`` next to the old C++ binaries.
    matlab_dir: Optional[str] = None
    positional_freqs: List[float] = _dc_field(default_factory=list)
    extra_positionals: List[str] = _dc_field(default_factory=list)
    extra: Dict[str, str] = _dc_field(default_factory=dict)
    formula_explicit: bool = False
    #: True when the formulation was selected explicitly (CLI flag) rather than
    #: taken from the model's ``#Formula`` tag.

    # Nested configuration objects (grouped flat fields).  ``repr=False`` keeps
    # the options summary readable; the flat property names expose the values.
    _multigrid: MultigridOptions = _dc_field(
        default_factory=MultigridOptions, repr=False
    )
    _dd: DDOptions = _dc_field(default_factory=DDOptions, repr=False)
    _sweep: SweepOptions = _dc_field(default_factory=SweepOptions, repr=False)

    # ── derived values ──────────────────────────────────────────────────────
    def freqs(self) -> List[float]:
        """Return the frequency sweep encoded by the options.

        Mirrors ``eq_sys`` in ``cpp/src/equation_system.cpp``: below two
        frequencies the single ``freq`` is repeated (the C++ fills the whole
        vector with it), otherwise the range is ``arma::linspace(l_freq,
        h_freq, n_freqs)``.  There is no ``h_freq > l_freq`` guard — the
        oracle runs a non-increasing sweep as written.
        """
        if self.n_freqs < 2:
            return [self.freq]
        count = int(self.n_freqs)
        step = (self.h_freq - self.l_freq) / (count - 1)
        return [self.l_freq + i * step for i in range(count)]

    @property
    def electrostatic(self) -> bool:
        return self.freq == 0.0

    def as_dict(self) -> dict:
        """JSON-friendly dump (used by the oracle harness and tests).

        Emits every public option under its historical flat name, whether it
        is stored directly or backed by a nested config property, so the
        serialized shape is unchanged by the nesting refactor.
        """
        out: dict = {}
        for key, value in self.__dict__.items():
            if key.startswith("_"):
                # Nested config object; its values are emitted below under
                # their flat property names.
                continue
            if isinstance(value, (list, tuple)):
                out[key] = list(value)
            elif isinstance(value, dict):
                out[key] = dict(value)
            else:
                out[key] = value
        # Flatten the nested config objects under their flat names.
        for key in (
            "mg",
            "mg_damping",
            "mg_sweeps",
            "mg_smoother",
            "mg_min_dof",
            "dd",
            "n_dd",
            "dd_preconditioner",
            "dd_robin_order",
            "dd_robin_beta_scale",
            "l_freq",
            "h_freq",
            "n_freqs",
            "freq_explicit",
        ):
            out[key] = getattr(self, key)
        return out

    # ── multigrid (``+mg``) ─────────────────────────────────────────────
    @property
    def mg(self) -> bool:
        return self._multigrid.enabled

    @mg.setter
    def mg(self, value: bool) -> None:
        self._multigrid.enabled = bool(value)

    @property
    def mg_damping(self) -> float:
        return self._multigrid.damping

    @mg_damping.setter
    def mg_damping(self, value: float) -> None:
        self._multigrid.damping = float(value)

    @property
    def mg_sweeps(self) -> int:
        return self._multigrid.sweeps

    @mg_sweeps.setter
    def mg_sweeps(self, value: int) -> None:
        self._multigrid.sweeps = int(value)

    @property
    def mg_smoother(self) -> str:
        return self._multigrid.smoother

    @mg_smoother.setter
    def mg_smoother(self, value: str) -> None:
        self._multigrid.smoother = str(value)

    @property
    def mg_min_dof(self) -> int:
        return self._multigrid.min_dof

    @mg_min_dof.setter
    def mg_min_dof(self, value: int) -> None:
        self._multigrid.min_dof = int(value)

    # ── domain decomposition (``+dd``) ──────────────────────────────────
    @property
    def dd(self) -> bool:
        return self._dd.enabled

    @dd.setter
    def dd(self, value: bool) -> None:
        self._dd.enabled = bool(value)

    @property
    def n_dd(self) -> int:
        return self._dd.n_dd

    @n_dd.setter
    def n_dd(self, value: int) -> None:
        self._dd.n_dd = int(value)

    @property
    def dd_preconditioner(self) -> str:
        return self._dd.preconditioner

    @dd_preconditioner.setter
    def dd_preconditioner(self, value: str) -> None:
        self._dd.preconditioner = str(value)

    @property
    def dd_robin_order(self) -> int:
        return self._dd.robin_order

    @dd_robin_order.setter
    def dd_robin_order(self, value: int) -> None:
        self._dd.robin_order = int(value)

    @property
    def dd_robin_beta_scale(self) -> float:
        return self._dd.robin_beta_scale

    @dd_robin_beta_scale.setter
    def dd_robin_beta_scale(self, value: float) -> None:
        self._dd.robin_beta_scale = float(value)

    # ── frequency sweep (``+fs``) ───────────────────────────────────────
    @property
    def l_freq(self) -> float:
        return self._sweep.l_freq

    @l_freq.setter
    def l_freq(self, value: float) -> None:
        self._sweep.l_freq = float(value)

    @property
    def h_freq(self) -> float:
        return self._sweep.h_freq

    @h_freq.setter
    def h_freq(self, value: float) -> None:
        self._sweep.h_freq = float(value)

    @property
    def n_freqs(self) -> int:
        return self._sweep.n_freqs

    @n_freqs.setter
    def n_freqs(self, value: int) -> None:
        self._sweep.n_freqs = int(value)

    @property
    def freq_explicit(self) -> bool:
        return self._sweep.freq_explicit

    @freq_explicit.setter
    def freq_explicit(self, value: bool) -> None:
        self._sweep.freq_explicit = bool(value)

    # ── CLI parsing / override application ──────────────────────────────

    def apply_overrides(self) -> None:
        """Port of ``option::apply_cli``. Applies ``cli_override`` mappings.

        Mirrors the module-level ``_apply_legacy`` (kept as a thin wrapper
        for backward compatibility).
        """
        ov = lambda key: key in self.cli_override
        get_s = lambda key: self.cli_override[key]
        get_b = lambda key: _as_bool(self.cli_override[key])
        get_d = lambda key: cpp_stod(self.cli_override[key])
        get_i = lambda key: cpp_stoull(self.cli_override[key])

        if ov("solver"):
            self.solver = normalize_solver(get_s("solver"))
        if ov("mg"):
            self.mg = get_b("mg")
        if ov("mg_damping"):
            self.mg_damping = get_d("mg_damping")
        if ov("mg_smoother"):
            self.mg_smoother = get_s("mg_smoother")
        if ov("mg_sweeps"):
            self.mg_sweeps = get_i("mg_sweeps")
        if ov("mg_min_dof"):
            self.mg_min_dof = get_i("mg_min_dof")
        if ov("formula"):
            self.assembly = normalize_assembly(get_s("formula"))
            self.formula_explicit = True
        if ov("assembly"):
            self.assembly = normalize_assembly(get_s("assembly"))
            self.formula_explicit = True

        # shorthand flags: +em_e_fw, +em_ez_fw, ...
        for name in ASSEMBLY_TYPES:
            if ov(name):
                self.assembly = name
                self.formula_explicit = True

        if ov("dbg"):
            self.dbg = get_b("dbg")
        if ov("dbl"):
            self.dbl = get_b("dbl")
        if ov("einc"):
            self.einc = get_b("einc")
        if ov("field"):
            self.field = get_b("field")
        if ov("rad"):
            self.rad = get_b("rad")
        if ov("dd"):
            self.dd = get_b("dd")
        if ov("matlab"):
            self.matlab = get_b("matlab")
            if self.matlab:
                self.sparam = False
        if ov("matlab_dir"):
            directory = get_s("matlab_dir")
            if directory.startswith("@"):
                directory = directory[1:]
            self.matlab_dir = directory
        if ov("nl"):
            self.nl = get_b("nl")
        if ov("n_jor_gs"):
            self.n_jor_gs = get_b("n_jor_gs")

        if ov("n_dd"):
            self.n_dd = get_i("n_dd")
        if ov("niter"):
            self.niter = get_i("niter")
        if ov("h_ord"):
            self.h_ord = get_i("h_ord")
        if ov("p_ord"):
            self.p_ord = get_i("p_ord")
        if ov("n_freqs"):
            self.n_freqs = get_i("n_freqs")
        if ov("n_harm"):
            self.n_harm = get_i("n_harm")

        if ov("freq"):
            self.freq = get_d("freq")
        if ov("toll"):
            self.toll = get_d("toll")
        if ov("l_freq"):
            self.l_freq = get_d("l_freq")
        if ov("h_freq"):
            self.h_freq = get_d("h_freq")
        if ov("relax"):
            self.relax = get_d("relax")
        if ov("n_theta"):
            self.n_theta = get_d("n_theta")
        if ov("n_phi"):
            self.n_phi = get_d("n_phi")
        if ov("power"):
            self.power = get_d("power")

        if ov("poly_cmd"):
            self.poly_cmd = get_s("poly_cmd")
        if ov("href_cmd"):
            self.href_cmd = get_s("href_cmd")

        for index, axis in enumerate(("Ex", "Ey", "Ez")):
            if ov(axis):
                self.einc = True
                self.E[index] = get_d(axis)
        for index, axis in enumerate(("kx", "ky", "kz")):
            if ov(axis):
                self.einc = True
                self.k[index] = get_d(axis)

        for key, value in self.cli_override.items():
            if key.startswith("volt:"):
                self.Vbnd[key[5:]] = cpp_stod(value)
            if key.startswith("cur:"):
                self.cur_bnd[key[4:]] = cpp_stod(value)

    @classmethod
    def parse(cls, argv: Sequence[str]) -> "Options":
        """Parse command-line options using the documented semantics.

        Accepts argv *without* the program name and returns an :class:`Options`.
        This is the classmethod form of :func:`parse_argv`.
        """
        opt = cls()
        tokens = list(argv)
        index = 0
        freq_explicit = False

        while index < len(tokens):
            token = tokens[index]
            if token == "":
                raise UsageError("Empty command-line argument")
            if token in ("--help", "-h"):
                opt.extra["help"] = "1"
                index += 1
                continue
            if token in ("--dry-run", "--json", "--all"):
                opt.extra[token[2:]] = "1"
                index += 1
                continue

            # ── multi-value and renamed flags ───────────────────────────────
            if token == "+fs":
                values = _need(tokens, index + 1, 3, "+fs")
                opt.l_freq = cpp_stod(values[0])
                opt.h_freq = cpp_stod(values[1])
                opt.n_freqs = cpp_stoull(values[2])
                opt.freq = opt.l_freq
                opt.freq_explicit = True
                index += 4
                continue
            if token == "+gmres":
                values = _need(tokens, index + 1, 1, "+gmres")
                opt.solver = "gmres"
                opt.toll = cpp_stod(values[0])
                index += 2
                if index < len(tokens) and _is_value(tokens[index]):
                    opt.gmres_restart = cpp_stoull(tokens[index])
                    index += 1
                continue
            if token == "+nl":
                values = _need(tokens, index + 1, 4, "+nl")
                opt.nl = True
                opt.n_harm = cpp_stoull(values[0])
                opt.nl_mtrl_name = values[1]
                opt.kerr = cpp_stod(values[2])
                opt.relax = cpp_stod(values[3])
                index += 5
                continue
            if token == "+rad":
                values = _need(tokens, index + 1, 2, "+rad")
                opt.rad = True
                opt.n_theta = cpp_stod(values[0])
                opt.n_phi = cpp_stod(values[1])
                index += 3
                continue
            if token == "+dd":
                values = _need(tokens, index + 1, 1, "+dd")
                opt.n_dd = cpp_stoull(values[0])
                opt.dd = True
                index += 2
                continue
            if token == "+einc":
                if index + 1 < len(tokens) and "," in tokens[index + 1]:
                    values = [part for part in tokens[index + 1].split(",") if part != ""]
                    if len(values) != 6:
                        raise UsageError("+einc needs six values: Ex,Ey,Ez,kx,ky,kz")
                    index += 2
                else:
                    values = _need(tokens, index + 1, 6, "+einc")
                    index += 7
                opt.einc = True
                opt.E = [cpp_stod(v) for v in values[:3]]
                opt.k = [cpp_stod(v) for v in values[3:]]
                continue
            if token == "+volt":
                values = _need(tokens, index + 1, 2, "+volt")
                opt.cli_override["volt:" + values[0]] = values[1]
                opt.Vbnd[values[0]] = cpp_stod(values[1])
                index += 3
                continue
            if token == "+source":
                values = _need(tokens, index + 1, 1, "+source")
                opt.source = cpp_stod(values[0])
                index += 2
                continue
            if token == "+flux":
                values = _need(tokens, index + 1, 3, "+flux")
                components = values[1:]
                index += 4
                if index < len(tokens) and _looks_numeric(tokens[index]):
                    components.append(tokens[index])
                    index += 1
                opt.flux_bnd[values[0]] = [cpp_stod(value) for value in components]
                continue
            if token == "+cur":
                values = _need(tokens, index + 1, 2, "+cur")
                opt.cli_override["cur:" + values[0]] = values[1]
                opt.cur_bnd[values[0]] = cpp_stod(values[1])
                index += 3
                continue
            if token == "+poly":
                opt.poly = True
                index += 1
                if (
                    opt.name
                    and index < len(tokens)
                    and _is_value(tokens[index])
                    and not _looks_numeric(tokens[index])
                ):
                    opt.poly_cmd = tokens[index]
                    index += 1
                continue
            if token in ("+pow", "+power"):
                values = _need(tokens, index + 1, 1, token)
                opt.power = cpp_stod(values[0])
                index += 2
                continue
            if token in ("+sgl", "+single"):
                opt.sgl = True
                opt.dbl = False
                index += 1
                continue
            if token in ("+dbl", "+double"):
                opt.sgl = False
                opt.dbl = True
                index += 1
                continue
            if token == "+direct":
                opt.solver = "direct"
                index += 1
                continue
            if token in ("+mg", "-mg"):
                opt.mg = token == "+mg"
                opt.cli_override["mg"] = "1" if opt.mg else "0"
                index += 1
                continue
            if token in ("+gs", "+jc"):
                opt.dd_preconditioner = "gs" if token == "+gs" else "jacobi"
                opt.n_jor_gs = token == "+gs"
                index += 1
                continue
            if token in ("+ddjc", "+ddgs"):
                # DD preconditioner: block-Jacobi / block-Gauss-Seidel on
                # Robin-regularised subdomain blocks, solved with GMRES.
                opt.dd_preconditioner = "dd_jacobi" if token == "+ddjc" else "dd_gs"
                index += 1
                continue
            if token == "+ddrobin":
                values = _need(tokens, index + 1, 1, "+ddrobin")
                opt.dd_robin_order = cpp_stoull(values[0])
                index += 2
                continue
            if token == "+ddrobinbeta":
                values = _need(tokens, index + 1, 1, "+ddrobinbeta")
                opt.dd_robin_beta_scale = cpp_stod(values[0])
                index += 2
                continue
            if token in ("+mxd", "-mxd"):
                opt.mxd = token == "+mxd"
                index += 1
                continue
            if token in ("+tfe", "-tfe", "+sparam", "-sparam", "+ortho", "-ortho"):
                key = token[1:]
                opt.cli_override[key] = "1" if token[0] == "+" else "0"
                index += 1
                continue
            if token in ("+verbose", "-verbose"):
                opt.quiet = token == "-verbose"
                index += 1
                continue
            if token == "+field":
                opt.field = True
                index += 1
                continue
            if token == "-field":
                opt.field = False
                index += 1
                continue
            if token == "+matlab":
                opt.matlab = True
                opt.sparam = False
                index += 1
                if index < len(tokens) and _is_value(tokens[index]):
                    directory = tokens[index]
                    if directory.startswith("@"):
                        directory = directory[1:]
                    opt.matlab_dir = directory
                    index += 1
                continue
            if token == "+dbg":
                opt.dbg = True
                index += 1
                continue
            if token == "-dbg":
                opt.dbg = False
                index += 1
                continue
            if token == "++":
                opt.extra["priority"] = "high"
                index += 1
                continue

            # ── single-value flags that C++ handled generically ─────────────
            if token in ("+formula", "+assembly", "+solver", "+f", "+p", "+h",
                         "+poly_cmd", "+href", "+href_cmd", "+n_modes", "+shift",
                         "+tol", "+eigsolver"):
                values = _need(tokens, index + 1, 1, token)
                value = values[0]
                if token in ("+formula", "+assembly"):
                    opt.assembly = normalize_assembly(value)
                    opt.formula_explicit = True
                elif token == "+solver":
                    opt.solver = normalize_solver(value)
                elif token == "+f":
                    opt.freq = cpp_stod(value)
                    opt.freq_explicit = True
                elif token == "+p":
                    opt.p_ord = cpp_stoull(value)
                elif token == "+h":
                    opt.h_ord = cpp_stoull(value)
                elif token in ("+href", "+href_cmd"):
                    opt.href_cmd = value
                elif token == "+poly_cmd":
                    opt.poly_cmd = value
                elif token == "+n_modes":
                    opt.n_modes = cpp_stoull(value)
                elif token == "+shift":
                    opt.shift = cpp_stod(value)
                elif token == "+tol":
                    opt.eig_tol = cpp_stod(value)
                elif token == "+eigsolver":
                    opt.eig_solver = value
                index += 2
                continue

            # ── project name / positional arguments ─────────────────────────
            if token[0] not in "+-":
                if not opt.name:
                    opt.name = token
                elif _looks_numeric(token):
                    opt.positional_freqs.append(float(token))
                    if not opt.freq_explicit:
                        opt.freq = float(token)
                        opt.freq_explicit = True
                        warnings.warn(
                            f"positional frequency {token} is deprecated; use +f {token}",
                            DeprecationWarning,
                            stacklevel=2,
                        )
                    else:
                        warnings.warn(
                            f"ignoring extra positional value {token!r}",
                            UserWarning,
                            stacklevel=2,
                        )
                else:
                    opt.extra_positionals.append(token)
                index += 1
                continue

            # ── unknown flag: keep it, and a following value if present ──────
            key = token[1:]
            if key == "p":
                key = "p_ord"
            elif key == "h":
                key = "h_ord"
            if index + 1 < len(tokens) and _is_value(tokens[index + 1]):
                opt.cli_override[key] = tokens[index + 1]
                opt.extra[key] = tokens[index + 1]
                index += 2
            else:
                opt.cli_override[key] = "1" if token[0] == "+" else "0"
                opt.extra[key] = opt.cli_override[key]
                index += 1

        opt.apply_overrides()

        if "sparam" in opt.cli_override:
            opt.sparam = _as_bool(opt.cli_override["sparam"])
        if "tfe" in opt.cli_override:
            opt.tfe = _as_bool(opt.cli_override["tfe"])
        if "dbl" in opt.cli_override:
            opt.dbl = _as_bool(opt.cli_override["dbl"])
            opt.sgl = not opt.dbl
        if "nl" in opt.cli_override:
            opt.nl = _as_bool(opt.cli_override["nl"])
        if "dd" in opt.cli_override:
            opt.dd = _as_bool(opt.cli_override["dd"])
        if "href" in opt.cli_override:
            opt.href_cmd = opt.cli_override["href"]
        if "ortho" in opt.cli_override:
            opt.ortho = _as_bool(opt.cli_override["ortho"])
        return opt


def _empty_name_error() -> UsageError:
    return UsageError("Project name is required")

def _apply_legacy(opt: Options) -> None:
    """Port of ``option::apply_cli`` (thin wrapper; logic lives on ``Options.apply_overrides``)."""
    opt.apply_overrides()

# ── Documented parser ───────────────────────────────────────────────────────

def _looks_numeric(token: str) -> bool:
    try:
        float(token)
    except (TypeError, ValueError):
        return False
    return True

def _is_value(token: str) -> bool:
    """A value token is anything that does not start a flag, or a number."""
    if token == "":
        return False
    if token[0] not in "+-":
        return True
    return _looks_numeric(token)

def _need(tokens: List[str], index: int, count: int, flag: str) -> List[str]:
    """Return *count* value tokens starting at *index*, or raise UsageError."""
    values = []
    cursor = index
    while len(values) < count:
        if cursor >= len(tokens) or not _is_value(tokens[cursor]):
            raise UsageError(
                f"{flag} requires {count} value"
                f"{'s' if count != 1 else ''}; got {len(values)}"
            )
        values.append(tokens[cursor])
        cursor += 1
    return values

def parse_argv(argv: Sequence[str]) -> Options:
    """Parse command-line options using the documented semantics.

    Accepts argv *without* the program name and returns an :class:`Options`.
    Delegates to :meth:`Options.parse`; kept as a module-level wrapper for
    backward compatibility.
    """
    return Options.parse(argv)

__all__ = [
    "ASSEMBLY_TYPES",
    "SOLVER_TYPES",
    "Options",
    "MultigridOptions",
    "DDOptions",
    "SweepOptions",
    "UsageError",
    "cpp_stod",
    "cpp_stoull",
    "normalize_assembly",
    "normalize_solver",
    "parse_argv",
]
