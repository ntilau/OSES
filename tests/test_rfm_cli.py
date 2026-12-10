"""Tests for the ``rfm convert`` CLI command (Touchstone -> RFM macromodel)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

import rfm
from rfm.cli import main

SAMPLE = Path(rfm.__file__).with_name("data") / "example_model.s2p"


def _run(args):
    try:
        return main(args)
    except SystemExit as exc:
        return int(exc.code)


def test_convert_writes_json_and_reloads(tmp_path):
    out = tmp_path / "model_rfm.json"
    code = _run(["convert", str(SAMPLE), "--out", str(out), "--max-poles", "8"])
    assert code == 0
    assert out.exists()

    model = rfm.import_rfm_model(out)
    assert model.Nports == 2
    assert len(model.poles) <= 8
    assert np.all(np.isfinite(model.poles))

    freq = np.linspace(1e8, 4e10, 11)
    response = rfm.rfm_response(freq, model.poles, model.residues, model.dc_gain)
    assert response.shape == (11,)


def test_convert_default_out_next_to_input(tmp_path):
    # Copy the sample into tmp_path so the default output lands beside it.
    copied = tmp_path / "example_model.s2p"
    copied.write_bytes(SAMPLE.read_bytes())

    code = _run(["convert", str(copied), "--max-poles", "4"])
    assert code == 0

    expected = tmp_path / "example_model_rfm.json"
    assert expected.exists()
    model = rfm.import_rfm_model(expected)
    assert model.Nports == 2


def test_convert_touchstone_out_round_trip(tmp_path):
    out = tmp_path / "model_rfm.json"
    tout = tmp_path / "fitted.s2p"
    code = _run(
        ["convert", str(SAMPLE), "--out", str(out), "--touchstone-out", str(tout),
         "--max-poles", "8"]
    )
    assert code == 0
    assert tout.exists()

    fitted = rfm.read_touchstone(tout)
    model = rfm.import_rfm_model(out)
    freq = np.linspace(1e8, 4e10, len(fitted.f))
    expected = rfm.rfm_response(freq, model.poles, model.residues, model.dc_gain)
    # The exported TouchStone is sampled at the fit frequencies.
    np.testing.assert_allclose(
        fitted.S[1, 0, :], expected, rtol=1e-6, atol=1e-6
    )


def test_convert_no_passivity(tmp_path):
    out = tmp_path / "model_rfm.json"
    code = _run(["convert", str(SAMPLE), "--out", str(out), "--no-passivity"])
    assert code == 0
    assert out.exists()


def test_convert_out_of_range_port_exits_2(tmp_path, capsys):
    out = tmp_path / "model_rfm.json"
    code = _run(["convert", str(SAMPLE), "--out", str(out), "--port-out", "9"])
    assert code == 2
    assert "out of range" in capsys.readouterr().err
    assert not out.exists()


def test_convert_missing_file_exits_2(tmp_path, capsys):
    code = _run(["convert", str(tmp_path / "absent.s2p")])
    assert code == 2
    assert "Touchstone file not found" in capsys.readouterr().err


def test_convert_json_metadata(tmp_path):
    out = tmp_path / "model_rfm.json"
    code = _run(["convert", str(SAMPLE), "--out", str(out)])
    assert code == 0

    meta = json.loads(out.read_text())["metadata"]
    assert meta["source"] == str(SAMPLE)
    assert meta["s_parameter"] == "S21"
    assert meta["max_poles"] == 20
    assert "relative_rms_error" in meta
    assert meta["passive"] is True
