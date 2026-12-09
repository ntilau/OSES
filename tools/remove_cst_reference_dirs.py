#!/usr/bin/env python3
"""Remove the original Model*/ModelCache*/DS* directories from the 5 CST projects
whose reference data has been archived into per-project cst_reference.npz files.

Usage (from repo root):
    python tools/remove_cst_reference_dirs.py

This only removes directories that have a corresponding cst_reference.npz file,
as a safety guard.
"""
from pathlib import Path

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


def main() -> None:
    removed = []
    for project in PROJECTS:
        proj = DATA / project
        npz = proj / "cst_reference.npz"
        if not npz.is_file():
            print(f"SKIP {project}: no cst_reference.npz found")
            continue
        for sub in SUBDIRS:
            base = proj / sub
            if not base.exists():
                continue
            import shutil
            shutil.rmtree(base)
            removed.append(str(base.relative_to(REPO)))
            print(f"REMOVED {base.relative_to(REPO)}")

    print(f"\nRemoved {len(removed)} directory(ies).")
    print("Verification: run `git status --short` to confirm only the npz additions and directory deletions remain.")


if __name__ == "__main__":
    main()
