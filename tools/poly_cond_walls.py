#!/usr/bin/env python3
"""Make the y-extreme faces of stacked_transformer.poly touch conductors:

* -y face (y=-152)  -> Primary conductor  (marker 11, PerfectE)
* +y face (y=+152)  -> Secondary conductor (marker 13, PerfectE)

The x/z extremes stay Radiation (marker 31); interior faces stay PEC (marker 1).

Usage:
    python tools/poly_cond_walls.py data/stacked_transformer.poly [--dry-run]
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path


def _is_data(line: str) -> bool:
    s = line.strip()
    return bool(s) and not s.startswith("#")


def _next_data(lines: list[str], cursor: int) -> int:
    while cursor < len(lines) and not _is_data(lines[cursor]):
        cursor += 1
    return cursor


def convert(poly_path: str | Path, *, dry_run: bool = False) -> None:
    path = Path(poly_path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()

    Y_NEG, Y_POS = -152.0, 152.0
    PRIMARY, SECONDARY, RAD_EXT, PEC = 11, 13, 31, 1

    # ---- node block ----
    cursor = _next_data(lines, 0)
    n_nodes = int(lines[cursor].split()[0])
    cursor += 1

    nodes: list[tuple[float, float, float]] = []
    for i in range(n_nodes):
        p = lines[cursor + i].split()
        nodes.append((float(p[1]), float(p[2]), float(p[3])))
    cursor += n_nodes

    # ---- facet block ----
    cursor = _next_data(lines, cursor)
    n_facets = int(lines[cursor].split()[0])
    cursor += 1

    changes: dict[int, int] = {}  # facet_index -> new marker
    for fi in range(n_facets):
        hdr = lines[cursor].split()
        npoly = int(hdr[0])
        nholes = int(hdr[1])
        cursor += 1
        verts: list[int] = []
        for _ in range(npoly):
            vp = lines[cursor].split()
            cursor += 1
            nverts = int(vp[0])
            verts.extend(int(v) - 1 for v in vp[1 : 1 + nverts])
        cursor += nholes  # skip hole-coordinate lines

        c_y = sum(nodes[v][1] for v in verts) / len(verts)
        if abs(c_y - Y_NEG) < 1e-6:
            changes[fi] = PRIMARY
        elif abs(c_y - Y_POS) < 1e-6:
            changes[fi] = SECONDARY

    # ---- rewrite facet header markers (re-walk in same order) ----
    cursor = _next_data(lines, 0)
    cursor += 1 + n_nodes  # past node header + nodes
    cursor = _next_data(lines, cursor)  # facet header
    cursor += 1
    for fi in range(n_facets):
        hdr = lines[cursor].split()
        npoly = int(hdr[0])
        nholes = int(hdr[1])
        if fi in changes:
            hdr[2] = str(changes[fi])
            lines[cursor] = " ".join(hdr)
        cursor += 1
        for _ in range(npoly):
            cursor += 1
        cursor += nholes

    # ---- rewrite #Boundaries table ----
    new_boundaries = [
        "#Boundaries 4",
        f"Primary {PRIMARY} PerfectE",
        f"Secondary {SECONDARY} PerfectE",
        "PEC 1 PerfectE",
        "RAD 31 Radiation",
    ]
    for i, line in enumerate(lines):
        if re.match(r"^#\s*Boundaries\s+\d+\s*$", line.strip(), re.IGNORECASE):
            count = int(line.strip().split()[1])
            del lines[i : i + 1 + count]
            for offset, nl in enumerate(new_boundaries):
                lines.insert(i + offset, nl)
            break

    text = "\n".join(lines) + "\n"
    if dry_run:
        print("=== DRY RUN (no file written) ===")
        n_pri = sum(1 for v in changes.values() if v == PRIMARY)
        n_sec = sum(1 for v in changes.values() if v == SECONDARY)
        print(f"would mark {n_pri} -y facets Primary (marker {PRIMARY}, conductor)")
        print(f"would mark {n_sec} +y facets Secondary (marker {SECONDARY}, conductor)")
        print("new #Boundaries table:")
        for nl in new_boundaries:
            print("  ", nl)
        return

    path.write_text(text, encoding="utf-8")
    n_pri = sum(1 for v in changes.values() if v == PRIMARY)
    n_sec = sum(1 for v in changes.values() if v == SECONDARY)
    print(f"wrote {path}")
    print(f"marked {n_pri} -y facets Primary (marker {PRIMARY}, conductor)")
    print(f"marked {n_sec} +y facets Secondary (marker {SECONDARY}, conductor)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="Make -y face Primary conductor and +y face Secondary conductor.")
    ap.add_argument("poly", help="path to the .poly file")
    ap.add_argument("--dry-run", action="store_true", help="print result without writing")
    args = ap.parse_args(argv)
    convert(args.poly, dry_run=args.dry_run)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
