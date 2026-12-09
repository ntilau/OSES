#!/usr/bin/env python3
"""Archive each CST project's Model*/ModelCache*/DS* reference data into a per-project .npz.

Usage (from repo root):
    python tools/archive_cst_reference.py

For each of the five projects that have Model* data directories
(circular_resonator, dielectric_resonator_filter, diplexer, patch_antenna_fd,
vivaldi), this script:

  1. Reads every file under data/<project>/Model/ (and ModelCache/ where present).
  2. Writes a compressed npz at data/<project>/cst_reference.npz whose keys are the
     file paths relative to data/<project>/ (e.g. "Model/3D/Model.dsn").
  3. Prints a manifest of archived entries.

It does NOT delete the original directories — review the manifest first, then run
tools/remove_cst_reference_dirs.py to remove them.
"""
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data"

PROJECTS = [
    "circular_resonator",
    "dielectric_resonator_filter",
    "diplexer",
    "patch_antenna_fd",
    "vivaldi",
]

SUBDIRS = ("Model", "ModelCache", "DS")


def collect_files(project: str) -> list[Path]:
    proj = DATA / project
    files: list[Path] = []
    for sub in SUBDIRS:
        base = proj / sub
        if not base.is_dir():
            continue
        for p in sorted(base.rglob("*")):
            if p.is_file():
                files.append(p)
    return files


def main() -> None:
    total = 0
    for project in PROJECTS:
        files = collect_files(project)
        if not files:
            print(f"{project}: no Model* files found, skipping")
            continue

        records = {}
        for p in files:
            rel = p.relative_to(DATA / project).as_posix()
            records[rel] = p.read_bytes()

        out = DATA / project / "cst_reference.npz"
        np.savez_compressed(out, **records)
        total += len(records)
        print(f"{project}: {len(files)} file(s) -> {out.relative_to(REPO)}")
        for k in sorted(records):
            print(f"    {k}: {len(records[k])} bytes")

    print(f"\nArchived {total} entries across {len(PROJECTS)} project(s).")
    print("Review the output, then run tools/remove_cst_reference_dirs.py to delete the source directories.")


if __name__ == "__main__":
    main()
