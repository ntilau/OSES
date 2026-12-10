"""Tests for the ``.npz`` mesh caches (:mod:`fe.mesh.io_mat`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from fe.mesh.io_mat import (
    MESH_KEYS,
    cache_paths,
    load_cache,
    read_cache,
    write_cache,
)
from fe.mesh.io_poly import read_poly
from fe.mesh.mesh3d import Mesh3D, read_mesh3d_cache, write_mesh3d_cache
from fe.mesh.poly_header import Boundary, Solid

DATA = Path(__file__).resolve().parents[1] / "data"


def _arrays(n_nodes: int = 4, one_based: bool = False) -> dict:
    offset = 1 if one_based else 0
    return {
        "node": np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]),
        "ele": np.array([[0, 1, 2], [1, 3, 2]]) + offset,
        "spig": np.array([[1, 2, 3], [-1, -2, 3]]),
        "spig2": np.array([[0, 1], [1, 3], [2, 3], [0, 2]]) + offset,
        "nlab": np.array([1, 0, 0, 2]),
        "elab": np.array([1, 1]),
        "slab": np.array([1, 0, 2, 2]),
    }


def test_npz_round_trip(tmp_path: Path) -> None:
    path = write_cache(tmp_path / "m.npz", **_arrays())
    loaded = load_cache(path)
    for key in MESH_KEYS:
        np.testing.assert_array_equal(loaded[key], _arrays()[key])
    assert loaded["ele"].dtype == np.int64


def test_scale_applies_to_nodes_only(tmp_path: Path) -> None:
    write_cache(tmp_path / "m.npz", **_arrays())
    scaled = read_cache(tmp_path, "m", scale=2.5)
    np.testing.assert_allclose(scaled["node"], _arrays()["node"] * 2.5)
    np.testing.assert_array_equal(scaled["ele"], _arrays()["ele"])


def test_cache_paths_points_at_npz(tmp_path: Path) -> None:
    path = cache_paths(tmp_path, "m", 1)
    assert path == tmp_path / "m.npz"
    assert path.name == "m.npz"


def test_npz_is_the_only_cache_format(tmp_path: Path) -> None:
    arrays = _arrays()
    arrays["node"] = arrays["node"] + 10.0
    write_cache(tmp_path / "m.npz", **arrays)
    np.testing.assert_allclose(read_cache(tmp_path, "m")["node"], arrays["node"])


def test_missing_cache_mentions_the_npz_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError) as caught:
        read_cache(tmp_path, "absent")
    assert "absent.npz" in str(caught.value)


def test_unparsable_cache_is_a_file_error(tmp_path: Path) -> None:
    (tmp_path / "m.npz").write_bytes(b"not a zip")
    with pytest.raises(FileNotFoundError):
        read_cache(tmp_path, "m")


def test_write_rejects_unknown_and_missing_keys(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        write_cache(tmp_path / "x.npz", **_arrays(), extra=np.zeros(1))
    partial = _arrays()
    partial.pop("slab")
    with pytest.raises(KeyError):
        write_cache(tmp_path / "x.npz", **partial)


def test_real_cache_loads(tmp_path: Path) -> None:
    arrays = _arrays()
    write_cache(tmp_path / "BilatFilter_py.npz", **arrays)
    loaded = read_cache(tmp_path, "BilatFilter_py", 1)
    n_nodes = loaded["node"].shape[0]
    assert n_nodes > 0
    assert loaded["ele"].max() < n_nodes
    assert loaded["spig2"].max() < n_nodes
    assert loaded["nlab"].shape == (n_nodes,)


def test_read_poly_uses_the_cache(tmp_path: Path) -> None:
    write_cache(tmp_path / "m.npz", **_arrays())
    mesh = read_poly("m", data_dir=str(tmp_path), scale=2.0)
    assert mesh["NNODE"] == 4
    assert mesh["NELE"] == 2
    assert mesh["NSPIG"] == 4
    np.testing.assert_allclose(mesh["node"][1], [2.0, 0.0])
    np.testing.assert_array_equal(mesh["ele"], [[0, 1, 2], [1, 3, 2]])


@pytest.mark.tetgen
def test_mesh3d_cache_round_trip_preserves_mesh(tmp_path: Path) -> None:
    """A Mesh3D written to ``.npz`` reloads with identical arrays and topology."""
    mesh = Mesh3D(
        nodes=np.array(
            [
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
                [1.0, 0.0, 1.0],
                [1.0, 1.0, 1.0],
                [0.0, 1.0, 1.0],
            ],
            dtype=float,
        ),
        tetras=np.array(
            [
                [0, 1, 2, 6],
                [0, 2, 3, 6],
                [0, 4, 5, 6],
                [0, 4, 5, 7],
                [0, 3, 7, 6],
                [0, 1, 5, 6],
            ],
            dtype=np.int64,
        ),
        tet_labels=np.ones(6, dtype=np.int64),
        edges=np.array(
            [[0, 1], [1, 2], [2, 3], [3, 0], [4, 5], [5, 6], [6, 7], [7, 4],
             [0, 4], [1, 5], [2, 6], [3, 7]],
            dtype=np.int64,
        ),
        edge_labels=np.zeros(12, dtype=np.int64),
        faces=np.array(
            [[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [0, 1, 5], [1, 2, 6],
             [2, 3, 6], [3, 0, 7], [0, 4, 7], [1, 5, 6], [2, 6, 7], [0, 3, 7]],
            dtype=np.int64,
        ),
        face_labels=np.array(
            [0, 0, 1, 1, 2, 2, 2, 2, 0, 0, 0, 0], dtype=np.int64
        ),
        name="box",
    )
    mesh.materials = {1: Solid(name="air", epsr=1.0, mur=1.0, label=1)}
    mesh.boundaries = [
        Boundary(name="PEC", label=2, type="PerfectE"),
        Boundary(name="ABC", label=1, type="Radiation"),
    ]
    mesh.build_topology()

    path = tmp_path / "box.npz"
    write_mesh3d_cache(path, mesh)
    assert path.is_file()

    loaded = read_mesh3d_cache(path)
    assert loaded.name == "box"
    assert loaded.n_nodes == 8
    assert loaded.n_tetras == 6
    assert loaded.n_faces == 12
    assert loaded.n_edges == 12
    for key in (
        "nodes", "tetras", "tet_labels", "edges", "edge_labels",
        "faces", "face_labels",
    ):
        np.testing.assert_array_equal(getattr(loaded, key), getattr(mesh, key))
    assert dict(loaded.materials) == dict(mesh.materials)
    assert [(b.name, b.label, b.type) for b in loaded.boundaries] == [
        (b.name, b.label, b.type) for b in mesh.boundaries
    ]
    # Derived topology tables are regenerated on reload.
    assert loaded.face_edges is not None
    assert loaded.tet_edges is not None
    assert loaded.tet_faces is not None
    assert loaded.face_adj_tet is not None


@pytest.mark.tetgen
def test_mesh3d_cache_missing_is_file_error(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        read_mesh3d_cache(tmp_path / "absent.npz")
