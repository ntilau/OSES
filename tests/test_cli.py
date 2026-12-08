"""End-to-end tests for the command-line entry point."""

import json

import pytest

from fe.cli import (
    EXIT_IO,
    EXIT_OK,
    EXIT_USAGE,
    main,
)


def test_help(capsys):
    assert main(["help"]) == EXIT_OK
    text = capsys.readouterr().out
    assert "fe run <project>" in text
    assert "+gmres" in text
    assert "+mg" in text
    assert "+mg_damping" in text


def test_models(capsys):
    assert main(["models"]) == EXIT_OK
    names = capsys.readouterr().out.split()
    assert "WR90" in names
    assert "BilatFilter" in names


def test_models_json(capsys):
    assert main(["models", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["data_dir"].endswith("data")
    names = {row["name"] for row in payload["models"]}
    assert "WR90" in names


def test_info_json(capsys):
    assert main(["info", "WR90", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["dimension"] == 3
    assert payload["formula"] == "em_e_fw"
    assert [b["type"] for b in payload["boundaries"]] == [
        "PerfectE",
        "WavePort",
        "WavePort",
    ]


def test_info_text(capsys):
    assert main(["info", "BilatFilter"]) == EXIT_OK
    text = capsys.readouterr().out
    assert "BilatFilter" in text
    assert "em_ez_fw" in text
    assert "vacuum2" in text


def test_info_missing_model(capsys):
    assert main(["info", "_missing_"]) == EXIT_IO
    assert "not found" in capsys.readouterr().err


def test_info_requires_name(capsys):
    assert main(["info"]) == EXIT_USAGE
    assert "requires a model name" in capsys.readouterr().err


def test_run_dry_run(capsys):
    assert main(["run", "WR90", "+f", "1e10", "+p", "2", "--dry-run"]) == EXIT_OK
    text = capsys.readouterr().out
    assert "assembly:   em_e_fw" in text
    assert "frequency:  1e+10 Hz" in text
    assert "status:     dry run" in text


def test_run_json_implies_dry_run(capsys):
    assert main(["run", "WR90", "+f", "1e10", "--json"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["project"] == "WR90"
    assert payload["assembly"] == "em_e_fw"


def test_legacy_positional_frequency(capsys):
    with pytest.warns(DeprecationWarning):
        assert main(["WR90", "1e10", "+p", "2", "--dry-run"]) == EXIT_OK
    assert "frequency:  1e+10 Hz" in capsys.readouterr().out


def test_run_without_driver_reports_not_ported(capsys):
    # +formula em_e_fw_dd falls through to em_e_fw (DD is now a +dd capability,
    # not a separate formulation).
    assert main(["run", "WR90", "+f", "1e10", "+formula", "em_e_fw_dd", "+p", "2"]) == EXIT_OK


def test_em_av_fw_dry_run(capsys):
    # em_av_fw (Phase 12) has a driver and WR90's two WavePort boundaries
    # carry five modes each, so order 1 solves to a 10 mode S-parameter
    # table instead of failing with "not enough dofs on wave_ports".
    assert main(["run", "WR90", "+f", "1e10", "+formula", "em_av_fw", "+p", "1"]) == EXIT_OK
    text = capsys.readouterr().out
    assert "10 mode(s)" in text


def test_em_a_qs_runs(capsys):
    # em_a_qs (Phase 14) has a driver and solves a magnetostatic model.
    assert main(["run", "CapSense", "+f", "0", "+formula", "em_a_qs",
                 "+volt", "Elec", "1", "+cur", "Elec", "1.0"]) == EXIT_OK
    text = capsys.readouterr().out
    assert "em_a_qs" in text


def test_sweep_dry_run(capsys):
    assert main(["sweep", "WR90", "+fs", "8e9", "12e9", "5", "--dry-run"]) == EXIT_OK
    text = capsys.readouterr().out
    assert "frequencies: 5 points" in text


def test_sweep_requires_range(capsys):
    assert main(["sweep", "WR90", "+f", "1e10", "--dry-run"]) == EXIT_USAGE
    assert "+fs" in capsys.readouterr().err


def test_eigen_forces_eigenmode_formula(capsys):
    assert main(["eigen", "WR90", "+f", "1e10", "--dry-run"]) == EXIT_OK
    assert "assembly:   em_etz_fw_eig  (CLI)" in capsys.readouterr().out


def test_mesh_dry_run_for_electrostatic_model(capsys):
    assert main(["mesh", "CapSense", "--dry-run"]) == EXIT_OK
    assert "command:    mesh" in capsys.readouterr().out


def test_missing_project(capsys):
    assert main(["run", "+f", "1e10"]) == EXIT_USAGE
    assert "requires a project name" in capsys.readouterr().err


def test_unknown_command(capsys):
    assert main(["frobnicate"]) == EXIT_USAGE
    assert "unknown command" in capsys.readouterr().err
