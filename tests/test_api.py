"""Run-plan resolution and formulation selection."""

from __future__ import annotations

from pathlib import Path

import pytest

from fe.api import (
    DRIVERS,
    FORMULATION_PHASE,
    FormulationUnavailableError,
    effective_assembly,
    load_drivers,
    load_model,
    mesh,
    plan_run,
    run,
    sweep,
)
from fe.core.options import UsageError, normalize_assembly, parse_argv


def test_plan_uses_cli_frequency_and_order():
    plan = plan_run("WR90", argv=["+f", "1e10", "+p", "2"])
    assert plan.project == "WR90"
    assert plan.assembly == "em_e_fw"
    assert plan.frequency == 1e10
    assert plan.options.p_ord == 2
    assert plan.frequencies == [1e10]


def test_file_formula_selects_2d_solver():
    plan = plan_run("BilatFilter", argv=["+f", "150e9", "+p", "2"])
    assert plan.assembly == "em_ez_fw"
    assert plan.dimension == 2


def test_explicit_formula_overrides_file():
    plan = plan_run("BilatFilter", argv=["+formula", "em_e_fw"])
    assert plan.assembly == "em_e_fw"
    options = parse_argv(["BilatFilter", "+formula", "em_e_fw"])
    assert effective_assembly(options, load_model("BilatFilter")) == "em_e_fw"


def test_electrostatic_requires_zero_frequency():
    plan = plan_run("CapSense", argv=["+f", "0"])
    assert plan.assembly == "em_v_qs"
    with pytest.raises(UsageError):
        plan_run("CapSense", argv=["+f", "1e9"])


def test_formula_tag_forces_field_export_for_electrostatics():
    """``detectFormula`` sets ``opt->field`` for a ``#Formula em_v_qs`` tag.

    An explicit ``+formula`` skips ``detectFormula`` in the oracle, so the
    side effect must not fire there.
    """
    tagged = plan_run("CapSense", argv=["+f", "0"])
    assert tagged.assembly == "em_v_qs"
    assert tagged.options.field is True

    explicit = plan_run("CapSense", argv=["+f", "0", "+formula", "em_v_qs"])
    assert explicit.assembly == "em_v_qs"
    assert explicit.options.field is False


def test_2d_scalar_rejects_3d_model():
    with pytest.raises(UsageError):
        plan_run("WR90", argv=["+formula", "em_ez_fw"])


def test_invalid_polynomial_order():
    with pytest.raises(UsageError):
        plan_run("WR90", argv=["+p", "5"])
    with pytest.raises(UsageError):
        plan_run("WR90", argv=["+p", "0"])


def test_missing_project():
    with pytest.raises(UsageError):
        plan_run(argv=["+f", "1e10"])


def test_dry_run_returns_plan():
    plan = run("WR90", argv=["+f", "1e10"], dry_run=True)
    assert plan.command == "run"


def test_em_e_fw_nl_is_ported():
    # em_e_fw now carries the +nl Kerr capability; +formula em_e_fw_nl falls
    # through to em_e_fw and +nl selects the nonlinear fixed-point solve.
    result = run("WR90", argv=["+f", "1e10", "+formula", "em_e_fw",
                               "+nl", "1", "air", "1e-10", "0.5", "+p", "2"])
    assert result.systems[0].S is not None


def test_em_a_qs_is_ported():
    """``em_a_qs`` (Phase 14) has a driver and solves a magnetostatic model."""
    result = run("CapSense", argv=["+f", "0", "+formula", "em_a_qs",
                                   "+volt", "Elec", "1", "+cur", "Elec", "1.0"])
    assert result.systems[0].phi is not None


def test_ported_formulations_have_a_driver():
    """The registry carries exactly the formulations that have a driver.

    Phases 2, 6, 7, 9, 10, 11, 12, 13 and 14 landed drivers.
    """
    ported = {"em_av_fw", "em_av_fw_eig", "em_atv_fw_eig", "em_ez_fw", "em_et_fw",
              "em_e_fw", "em_e_fw_eig", "em_etz_fw_eig", "em_v_qs", "em_dv_qs", "em_a_qs"}
    load_drivers()
    for name in FORMULATION_PHASE:
        if name in ported:
            assert name in DRIVERS, name
        else:
            assert name not in DRIVERS, name


def test_em_av_fw_is_ported():
    """em_av_fw (Phase 12) now has a driver and solves WR90 at order 1:
    WR90's two WavePort boundaries carry five modes each, so the TFE
    reduction yields a 10 x 10 S-parameter matrix instead of an error."""
    result = run("WR90", argv=["+f", "1e10", "+formula", "em_av_fw", "+p", "1"])
    system = result.systems[0]
    assert system.S is not None
    assert system.S.shape == (10, 10)


def test_sweep_plan():
    plan = sweep("WR90", argv=["+fs", "8e9", "12e9", "5"], dry_run=True)
    assert plan.command == "sweep"
    assert len(plan.frequencies) == 5
    assert plan.frequencies[0] == 8e9
    assert plan.frequencies[-1] == 12e9


def test_sweep_requires_multiple_points():
    with pytest.raises(UsageError):
        sweep("WR90", argv=["+f", "1e10"], dry_run=True)


def test_mesh_plan_skips_frequency_validation():
    plan = plan_run("CapSense", argv=[], command="mesh")
    assert plan.command == "mesh"
    assert plan.assembly == "em_v_qs"


def test_mesh_rejects_h_refinement():
    """The cache is the unrefined h1 array set; refinement happens at run time."""
    plan = plan_run("CapSense", argv=["+h", "1"], command="mesh")
    assert plan.options.h_ord == 1  # --dry-run still resolves the plan
    with pytest.raises(UsageError, match="h1 cache"):
        mesh("CapSense", argv=["+h", "1"])


@pytest.mark.tetgen
def test_api_mesh_writes_3d_cache(tmp_path: Path) -> None:
    """``fe mesh`` writes a loadable ``.npz`` cache for a 3-D TetGen model."""
    result = mesh("WR90", out_dir=tmp_path)
    assert result["dimension"] == 3
    cache = result["cache"]
    assert cache is not None
    assert Path(cache).is_file()
    assert Path(cache).name == "WR90.npz"

    # Re-reading the cache yields the same mesh as a fresh TetGen run.
    from fe.mesh.mesh3d import mesh3d_from_poly, read_mesh3d_cache

    fresh = mesh3d_from_poly("data/WR90.poly")
    loaded = read_mesh3d_cache(cache)
    assert loaded.n_nodes == fresh.n_nodes
    assert loaded.n_tetras == fresh.n_tetras
    assert loaded.n_faces == fresh.n_faces
    assert loaded.n_edges == fresh.n_edges
    assert loaded.name == fresh.name



def test_plan_as_dict_is_json_ready():
    payload = plan_run("WR90", argv=["+f", "1e10"]).as_dict()
    assert payload["project"] == "WR90"
    assert payload["assembly"] == "em_e_fw"
    assert payload["options"]["freq"] == 1e10
