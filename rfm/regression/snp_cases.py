"""Fixture definitions and shared pipeline for the ``.sNp`` regression tests."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

PASSIVITY_ATOL = 1e-8

import numpy as np

from snp_circuits import (
    active_gain_two_port,
    max_singular_value,
    rl_one_port,
    series_shunt_two_port,
    star_network,
)

FREQ_HZ = np.geomspace(1e6, 1e10, 41)
DATA_DIR = Path(__file__).resolve().parent / "data"
GOLDEN_DIR = Path(__file__).resolve().parent / "golden"

_UNIT_TO_HZ = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9}


@dataclass(frozen=True)
class SnpCase:
    """One static TouchStone fixture and its expected macromodel fit."""

    name: str
    filename: str
    nports: int
    r0: float
    order: int
    passive: bool
    kind: str
    fmt: str = "RI"
    unit: str = "Hz"
    parameters: Dict[str, float] = field(default_factory=dict)


CASES: Tuple[SnpCase, ...] = (
    SnpCase(
        name="rl_50ohm",
        filename="s1p/rl_50ohm.s1p",
        nports=1,
        r0=50.0,
        order=4,
        passive=True,
        kind="rl",
        parameters={"R": 10.0, "L": 2e-9},
    ),
    SnpCase(
        name="series_shunt_ri_hz",
        filename="s2p/series_shunt_ri_hz.s2p",
        nports=2,
        r0=50.0,
        order=6,
        passive=True,
        kind="series_shunt",
        parameters={"R": 5.0, "L": 1e-9, "C": 1e-12},
    ),
    SnpCase(
        name="series_shunt_ma_ghz",
        filename="s2p/series_shunt_ma_ghz.s2p",
        nports=2,
        r0=50.0,
        order=6,
        passive=True,
        kind="series_shunt",
        fmt="MA",
        unit="GHz",
        parameters={"R": 5.0, "L": 1e-9, "C": 1e-12},
    ),
    SnpCase(
        name="series_shunt_db_ghz",
        filename="s2p/series_shunt_db_ghz.s2p",
        nports=2,
        r0=50.0,
        order=6,
        passive=True,
        kind="series_shunt",
        fmt="DB",
        unit="GHz",
        parameters={"R": 5.0, "L": 1e-9, "C": 1e-12},
    ),
    SnpCase(
        name="series_shunt_75ohm",
        filename="s2p/series_shunt_75ohm.s2p",
        nports=2,
        r0=75.0,
        order=6,
        passive=True,
        kind="series_shunt",
        parameters={"R": 5.0, "L": 1e-9, "C": 1e-12},
    ),
    SnpCase(
        name="star_3port",
        filename="s3p/star_3port.s3p",
        nports=3,
        r0=50.0,
        order=6,
        passive=True,
        kind="star",
        unit="GHz",
        parameters={"R": 5.0, "L": 1e-9, "C": 1e-12},
    ),
    SnpCase(
        name="star_4port",
        filename="s4p/star_4port.s4p",
        nports=4,
        r0=50.0,
        order=6,
        passive=True,
        kind="star",
        parameters={"R": 5.0, "L": 1e-9, "C": 1e-12},
    ),
    SnpCase(
        name="active_gain",
        filename="s2p/active_gain.s2p",
        nports=2,
        r0=50.0,
        order=2,
        passive=False,
        kind="active",
        parameters={"gain": 2.0},
    ),
)


def expected_scattering(case: SnpCase) -> np.ndarray:
    """Return the analytic S-matrix oracle for *case* at ``FREQ_HZ``."""
    if case.kind == "rl":
        return rl_one_port(FREQ_HZ, case.r0, **case.parameters)
    if case.kind == "series_shunt":
        return series_shunt_two_port(FREQ_HZ, case.r0, **case.parameters)
    if case.kind == "star":
        return star_network(FREQ_HZ, case.nports, case.r0, **case.parameters)
    if case.kind == "active":
        return active_gain_two_port(FREQ_HZ, **case.parameters)
    raise ValueError(f"unknown fixture kind {case.kind!r}")


def _format_value(value: complex, fmt: str) -> Tuple[float, float]:
    value = complex(value)
    if fmt == "RI":
        return value.real, value.imag
    magnitude = abs(value)
    angle = float(np.degrees(np.angle(value)))
    if fmt == "MA":
        return magnitude, angle
    if fmt == "DB":
        decibels = -float("inf") if magnitude == 0.0 else 20.0 * np.log10(magnitude)
        return decibels, angle
    raise ValueError(f"unknown TouchStone format {fmt!r}")


def _format_number(value: float) -> str:
    return f"{float(value):.17g}"


def touchstone_text(case: SnpCase) -> str:
    """Render *case* as TouchStone text without using the package's writer."""
    scattering = expected_scattering(case)
    scale = _UNIT_TO_HZ[case.unit]
    frequencies = FREQ_HZ / scale
    records = []
    for index, frequency in enumerate(frequencies):
        fields = [_format_number(frequency)]
        # TouchStone stores S column by column: S11, S21, ..., S12, S22, ...
        for input_port in range(case.nports):
            for output in range(case.nports):
                first, second = _format_value(
                    scattering[index, output, input_port], case.fmt)
                fields.extend([_format_number(first),
                               _format_number(second)])
        records.append(" ".join(fields))
    header = [
        f"! rfm regression fixture: {case.name}",
        "! generated from the closed-form network in snp_circuits.py",
        f"# {case.unit} S {case.fmt} R {_format_number(case.r0)}",
    ]
    return "\n".join(header + records) + "\n"


def write_fixture(case: SnpCase, data_dir: Path = DATA_DIR) -> Path:
    """Write *case* to its fixed path and return that path."""
    path = Path(data_dir) / case.filename
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(touchstone_text(case), encoding="utf-8")
    return path


def write_all_fixtures(data_dir: Path = DATA_DIR) -> Tuple[Path, ...]:
    """Regenerate every static ``.sNp`` fixture."""
    return tuple(write_fixture(case, data_dir) for case in CASES)


def fixture_path(case: SnpCase, data_dir: Path = DATA_DIR) -> Path:
    return Path(data_dir) / case.filename


def load_dum(case: SnpCase, data_dir: Path = DATA_DIR):
    """Import *case* through the public ``rfm.read_touchstone`` API."""
    from rfm import read_touchstone

    return read_touchstone(fixture_path(case, data_dir))


@dataclass
class FittedModel:
    """Multiport pole-residue model built from per-parameter fits.

    ``rfm.vector_fit`` fits one scalar response at a time, so a multiport
    model is represented by one fit per S-parameter.
    """

    Nports: int
    poles_by_port: Dict[Tuple[int, int], np.ndarray]
    residues_by_port: Dict[Tuple[int, int], np.ndarray]
    dc_by_port: Dict[Tuple[int, int], complex]

    def _all_poles(self) -> np.ndarray:
        if not self.poles_by_port:
            return np.array([], dtype=complex)
        return np.concatenate([
            np.asarray(poles, dtype=complex).ravel()
            for poles in self.poles_by_port.values()
        ])

    @property
    def Order(self) -> int:
        return max((len(p) for p in self.poles_by_port.values()), default=0)

    @property
    def isResPoles(self) -> bool:
        return True

    @property
    def RealPoles(self) -> np.ndarray:
        poles = self._all_poles()
        return poles[np.abs(poles.imag) <= 1e-12].real

    @property
    def ComplexPoles(self) -> np.ndarray:
        poles = self._all_poles()
        return poles[np.abs(poles.imag) > 1e-12]

    @property
    def D(self) -> np.ndarray:
        return np.asarray(list(self.dc_by_port.values()), dtype=complex)


def scattering_sigma_max(scattering: np.ndarray) -> np.ndarray:
    """Largest singular value per frequency for an ``(N, N, Nfreq)`` array."""
    values = np.asarray(scattering, dtype=complex)
    return max_singular_value(np.transpose(values, (2, 0, 1)))


def contract_scattering(scattering: np.ndarray) -> np.ndarray:
    """Scale each frequency slice so its largest singular value is <= 1.

    This is the scattering-domain passivity compensation used by the
    regression oracle; a uniform real scale preserves reciprocity and phase.
    """
    values = np.asarray(scattering, dtype=complex)
    sigma = scattering_sigma_max(values)
    scale = np.maximum(1.0, sigma)
    return values / scale[None, None, :]


def model_dum(result: dict):
    """Build a DUM from the fitted model response in *result*."""
    from rfm import DUM

    source = result["dum"]
    dum = DUM()
    dum.Nports = int(source.Nports)
    dum.isfreq = 1
    dum.istime = 0
    dum.f = np.asarray(source.f, dtype=float).copy()
    dum.S = np.asarray(result["model_response"], dtype=complex).copy()
    dum.R0 = float(getattr(source, "R0", 50.0))
    dum.pindex = np.ones((dum.Nports, dum.Nports), dtype=int)
    dum.Fmax = float(dum.f[-1]) if dum.f.size else 0.0
    dum.units = "Hz"
    dum.name = "rfm_model"
    return dum


def fit_case(case: SnpCase, data_dir: Path = DATA_DIR) -> dict:
    """Run the full ``.sNp -> DUM -> RFM`` conversion for *case*.

    Each S-parameter is fitted with ``rfm.vector_fit``; the result stores the
    reconstructed response, fit error, passivity verdict and (for active
    data) a scattering-contracted response.
    """
    from rfm import rfm_response, vector_fit

    dum = load_dum(case, data_dir)
    freq = np.asarray(dum.f, dtype=float)
    scattering = np.asarray(dum.S, dtype=complex)
    nports = int(dum.Nports)

    fitted = np.empty_like(scattering)
    poles_by_port: Dict[Tuple[int, int], np.ndarray] = {}
    residues_by_port: Dict[Tuple[int, int], np.ndarray] = {}
    dc_by_port: Dict[Tuple[int, int], complex] = {}
    errors = []

    for out_port in range(nports):
        for in_port in range(nports):
            response = scattering[out_port, in_port, :]
            poles, residues, dc_gain = vector_fit(
                freq, response, max_poles=case.order)
            reconstruction = rfm_response(freq, poles, residues, dc_gain)
            fitted[out_port, in_port, :] = reconstruction
            poles_by_port[(out_port, in_port)] = np.asarray(poles)
            residues_by_port[(out_port, in_port)] = np.asarray(residues)
            dc_by_port[(out_port, in_port)] = complex(
                np.asarray(dc_gain).ravel()[0])
            scale = max(float(np.max(np.abs(response))), 1.0)
            errors.append(
                float(np.max(np.abs(reconstruction - response))) / scale)

    model = FittedModel(nports, poles_by_port, residues_by_port, dc_by_port)
    is_passive = bool(
        np.all(scattering_sigma_max(fitted) <= 1.0 + PASSIVITY_ATOL))
    compensated_response = None if is_passive else contract_scattering(fitted)

    if compensated_response is None:
        compensated_check = 1
    else:
        compensated_check = int(np.all(
            scattering_sigma_max(compensated_response)
            <= 1.0 + PASSIVITY_ATOL))

    return {
        "dum": dum,
        "model": model,
        "fitted": fitted,
        "error": max(errors) if errors else 0.0,
        "is_passive": is_passive,
        "compensated": compensated_response,
        "model_response": fitted,
        "compensated_response": compensated_response,
        "model_check": int(is_passive),
        "compensated_check": compensated_check,
    }
