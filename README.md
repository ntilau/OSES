# Open-Source ElectroSoft

ElectroSoft is a Python prototyping framework for computational
electromagnetics: a 2D/3D finite element solver based on the E-field
formulation with H(curl) conforming edge elements. It assembles and solves
finite-element problems from a `.poly` model, then exports Touchstone
S-parameters, VTK field data, or radiation patterns.

Solver formulations cover the full CEM workflow:

* **3D frequency-domain EM** (`em_e_fw`): curl-curl E-field solve with
  hierarchical H(curl) edge elements (orders 1–4) and transfinite-element
  waveports — the default and verified path. Capabilities: domain decomposition
  (`+dd <n>`), Kerr nonlinear harmonic balance (`+nl <harm> <mtrl> <kerr> <relax>`). PEC cavity
  resonances (`em_e_fw_eig`) is a separate eigenmode formulation.
* **3D A–V formulation** (`em_av_fw`): H(curl) × H(grad) gauge-projected
  magnetic-vector / electric-scalar potential solve.
* **2D transverse-M** (`em_ez_fw`): scalar Helmholtz on Triangle triangulations.
* **2D transverse-E** (`em_et_fw`): in-plane H(curl) edge elements with TFE ports.
* **2D/3D cross-section eigenmodes** (`em_etz_fw_eig`): TE/TM modes via dense,
  ARPACK shift-invert, or multilevel Rayleigh–Ritz eigensolvers.
* **Electrostatics** (`em_v_qs`): nodal P1 quasistatic solve with per-region
  permittivity tensors (`+volt <bnd> <V>`).
* **Magnetostatics** (`em_a_qs`): vector-potential Poisson `∇·∇A = J` with
  entering currents on conductors (`+cur <bnd> <I>`).
* **Mixed Poisson** (`em_dv_qs`): RT0×P0 / RT1×P1 H(div) × H(grad) solve.

Additional capabilities:

* **Incident plane wave excitation** — drive portless solves with `+Ex/+Ey/+Ez/+kx/+ky/+kz`.
* **Far-field radiation patterns & RCS** — `+rad` exports far fields with sample counts.
* **Touchstone S-parameters** — `.sNp` export via `+sparam`, plus MATLAB-mode matrix dumps (`+matlab`).
* **Domain decomposition** — split 3D problems into N subdomains (`+dd <n>`).
* **Nonlinear Kerr harmonic balance** — fixed-point iteration (`+nl <harm> <mtrl> <kerr> <relax>`).

Three standalone AGPL-3.0 modules ship alongside `fe/` and bypass the FEM pipeline:

* **`mm`** — modal matching for rectangular waveguide GSMs (BifurcationE/H, Riblet, Hildebrand benchmarks).
* **`po`** — near-field → far-field Huygens/Kottler transformation, scalar and vector.
* **`rfm`** — Touchstone I/O, Vector Fitting, pole-residue macromodels, passivity checking/enforcement.

It is the Python port of the computational electromagnetics (CEM) codes from the
ElectroSoft start-up.

## Capabilities

ElectroSoft assembles and solves finite-element electromagnetic problems from a
`.poly` model, then exports Touchstone S-parameters, VTK field data, or radiation
patterns. The numerical pipeline is:

```
import → mesh → assemble → solve → export
```

### Solver formulations

- **3D frequency-domain EM** (`em_e_fw`): curl-curl E-field solve with hierarchical
  H(curl) edge elements (orders 1–4) and transfinite-element waveports — the default
  and verified path. Capabilities: domain decomposition (`+dd <n>`), Kerr nonlinear
  harmonic balance (`+nl <harm> <mtrl> <kerr> <relax>`). PEC cavity resonances (`em_e_fw_eig`)
  is a separate eigenmode formulation.
- **3D A–V formulation** (`em_av_fw`): H(curl) × H(grad) gauge-projected magnetic
  vector-potential / electric-scalar-potential solve.
- **2D transverse-M** (`em_ez_fw`): scalar Helmholtz on Triangle triangulations.
- **2D transverse-E** (`em_et_fw`): in-plane H(curl) edge elements with TFE ports.
- **2D/3D cross-section eigenmodes** (`em_etz_fw_eig`): TE/TM modes via dense, ARPACK
  shift-invert, or multilevel Rayleigh–Ritz eigensolvers.
- **Electrostatics** (`em_v_qs`): nodal P1 quasistatic solve with per-region
  permittivity tensors (`+volt <bnd> <V>`).
- **Magnetostatics** (`em_a_qs`): vector-potential Poisson `∇·∇A = J` with entering
  currents on conductors (`+cur <bnd> <I>`) and prescribed `A` (`+volt`).
- **Mixed Poisson** (`em_dv_qs`): RT0×P0 / RT1×P1 H(div) × H(grad) solve with source
  density (`+source F`) and normal flux (`+flux <bnd> <ux uy [uz]>`).

### Bundled solver modules

Three AGPL-3.0 packages ship alongside `fe/` and bypass the FEM pipeline:

- **`mm`** — modal matching for rectangular waveguide GSMs (BifurcationE/H, Riblet,
  Hildebrand benchmarks).
- **`po`** — near-field → far-field Huygens/Kottler transformation, scalar and vector.
- **`rfm`** — rational function models: Touchstone I/O, Vector Fitting, pole-residue
  macromodels, passivity checking/enforcement.

See [Formulations](#formulations) for the full formulation list,
[CLI Options](#cli-options) for the flag reference, and
[Bundled solver modules](#bundled-solver-modules) for the `mm`, `po`, and `rfm` API
tours.

## Installation

ElectroSoft requires Python 3.9 or newer.

```bash
make setup                     # create .venv and install the package (editable)
./configure                    # same as make setup
```

After setup, activate the virtual environment so you can run `python`,
`pytest`, and `ruff` directly instead of prefixing every command with
`.venv/bin/python -m`:

```bash
source .venv/bin/activate
```

There is no `fe` console script; once activated, invoke the package as
`python -m fe` (or use `.venv/bin/python -m fe` without activating).

Meshing from a `.poly` file needs the optional native libraries, which are not
vendored as binaries:

```bash
python tools/build_triangle.py
python tools/build_tetgen.py
```

Without them, models cannot be meshed from `.poly`, and tests marked
`triangle`/`tetgen` are skipped. Mesh caches are not shipped: run
`fe mesh` (or any solve) on a machine with the native libraries to write a
local `<name>.npz` cache, which is gitignored.

## Quick Reference

| Task | Command |
|------|---------|
| **Install** | `make setup` |
| **Activate venv** | `source .venv/bin/activate` |
| **Run tests** | `make test` (or `pytest tests/ -q` after activating) |
| **Full suite (quiet)** | `pytest -q` |
| **Lint** | `ruff check fe tools tests mm po rfm setup.py` |
| **Build native meshers** | `python tools/build_triangle.py && python tools/build_tetgen.py` |
| **Run the CLI** | `python -m fe run WR90 +f 1e10 +poly +p 2` |
| **Legacy CLI spelling** | `python -m fe WR90 1e10 +poly +p 2` |
| **Inspect the resolved plan** | `python -m fe run WR90 +f 1e10 --dry-run` |
| **Mesh only (2D cache)** | `python -m fe mesh BilatFilter --out build/meshes` |
| **Frequency sweep** | `python -m fe sweep BilatFilter +fs 140e9 160e9 3 +poly +p 1` |
| **S-parameters** | `python -m fe sparam BilatFilter +f 150e9 +poly +p 1` |
| **Eigenmodes** | `python -m fe eigen WR90_TL +f 1e10 +poly` |
| **List / inspect models** | `python -m fe models` / `... info WR90 [--json]` |
| **Modal-matching benchmark** | `python -m mm Riblet --no-plot` |
| **Near-field → far-field** | `from po import sf_nf2ff_solver` (see below) |
| **Vector near-field → far-field** | `from po import vf_nf_solver, vf_nf2ff_solver, vf_n2f_op_fields` (see below) |
| **RFM / vector fitting** | `from rfm import read_touchstone, vector_fit` (see below) |

## Quick Start

```bash
make setup                     # creates .venv and installs the package
source .venv/bin/activate      # activate so `python`/`pytest` work directly
make test                      # runs the pytest suite
```

```bash
# 3D waveguide — mesh with TetGen (default switches), then solve
python -m fe run WR90 +f 1e10 +poly +p 2

# 2D transverse-M filter — mesh with Triangle, then solve
python -m fe run BilatFilter +f 150e9 +poly +p 2

# 2D cross-section eigenmodes (WR90_TL is the 2D cross-section of WR90)
python -m fe eigen WR90_TL +f 1e10 +poly

# Electrostatics (requires voltage assignment)
python -m fe run CapSense +f 0 +poly +volt Elec 1
```

## Subcommands

`python -m fe --help` prints the complete flag set. Exit codes are `0`
success, `1` usage error, `2` formulation not ported, `3` I/O error.

| Subcommand | Purpose |
|------------|---------|
| `run <model> +f FREQ` | Solve one frequency |
| `sweep <model> +fs LF HF N` | Solve a discrete frequency sweep |
| `mesh <model>` | Import and mesh only; write a mesh cache (`.npz` next to the `.poly`, or into `--out`) |
| `sparam <model> +f FREQ` | Extract S-parameters |
| `eigen <model> [+n_modes N]` | Cross-section eigenmode analysis (`em_etz_fw_eig`) |
| `info <model> [--json]` | Print model metadata (dimension, formula, solids, boundaries) |
| `models [--json]` | List models in the data directory |

## Formulations

Formulations are auto-detected from the `#Formula` tag in each `.poly` file;
CLI flags (`+formula NAME`, `+em_e_fw`, ...) override the file tag.

| Formula | Description |
|---------|-------------|
| `em_e_fw` | 3D frequency-domain EM (curl-curl, default) |
| `em_av_fw` | 3D A–V (H(curl) × H(grad)) gauge-projected formulation |
| `em_ez_fw` | 2D transverse-M (scalar Helmholtz on a Triangle mesh) |
| `em_et_fw` | 2D transverse-E (in-plane H(curl)) wave solver with TFE ports |
| `em_etz_fw_eig` | 2D cross-section / 3D waveport eigenmodes |
| `em_v_qs` | Electrostatic quasistatic, 2D/3D nodal P1 (`f = 0`, use `+volt <bnd> <V>`) |
| `em_dv_qs` | Mixed H(div) × H(grad) Poisson (`+source F`, `+flux <bnd> <ux uy [uz]>`) |

`em_dv_qs` is a Python-only extension: it assembles the mixed Poisson problem
`div u = f` with RT0×P0 (`+p 1`) or RT1×P1 (`+p 2`) elements and prescribes the
normal flux through boundary labels. `+flux` gives a uniform flux *vector* on
every boundary entity carrying that label; boundaries without a `+flux` entry
get zero normal flux. RT0 stores one integral normal flux per boundary entity;
RT1 additionally stores the linear normal-flux moments of every boundary
edge/face -- a uniform density ``u0`` gives the zeroth moment ``u0 . n *
measure`` and one third of that per linear moment (the linear edge moment
vanishes in 2D). `em_a_qs` solves the magnetostatic vector-potential Poisson
equation `∇·∇A = J` with entering currents on conductors via `+cur <bnd> <I>`
and prescribed `A` values via `+volt <bnd> <V>`.

`em_e_fw_eig` (PEC cavity resonances from `S x = λ T x`) is registered for
programmatic and test use but is absent from `ASSEMBLY_TYPES`, so
`+formula em_e_fw_eig` falls back to `em_e_fw`.

## CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| | **Model I/O** | |
| `+poly [CMD]` | — | Import `.poly` (auto-detects 2D/3D) and mesh; optional CMD means `+poly_cmd CMD` |
| `+poly_cmd CMD` | `q34` / `q` | Mesher switches (Triangle / TetGen); see the note below |
| `--dry-run` | — | Resolve and print the run plan without solving |
| `--json` | — | Emit plan/result as JSON (implied by `--dry-run` on run/sparam/eigen) |
| `--out DIR` | — | `fe mesh`: directory for the 2D `.npz` cache |
| `--no-write` | — | `fe mesh`: report counts without writing a cache |
| `--remesh` | — | `fe mesh`: accepted; meshing always restarts from `.poly` |
| | **Formulation** | |
| `+formula NAME` | — | Select formulation by snake_case name |
| `+em_e_fw` | — | 3D frequency-domain EM (curl-curl) |
| `+em_av_fw` | — | 3D A–V (H(curl) × H(grad)) formulation |
| `+em_etz_fw_eig` | — | Waveport eigenmodes / 2D cross-section eigenmode |
| `+em_ez_fw` | — | 2D transverse-M (scalar Helmholtz) |
| `+em_et_fw` | — | 2D transverse-E (in-plane H(curl)) wave solver |
| `+em_v_qs` | — | Electrostatic quasistatic (2D/3D) |
| `+em_a_qs` | — | Magnetostatic quasistatic (2D/3D), `+cur`/`+volt` data below |
| `+em_dv_qs` | — | Mixed H(div) × H(grad) Poisson (source/flux data below) |
| | **Frequency** | |
| `+f FREQ` | — | Main frequency [Hz] (required; 0 = electrostatic) |
| `+fs LF HF N` | — | Discrete frequency sweep over N points |
| | **Mesh & discretization** | |
| `+p N` | 1 | Polynomial order (1–4) |
| `+h N` | 0 | Homogeneous mesh refinement level (2D) |
| | **Output** | |
| `+field` | — | Export VTK field data |
| `+rad NT NP` | — | Export a far-field radiation pattern (`NT`/`NP` samples) |
| `+sparam` | on | Write S-parameters (`-sparam` to disable) |
| `+matlab [DIR]` | — | Dump assembled `A.mm`/`B.mm` in Matrix Market format instead of solving |
| | **Ports & excitation** | |
| `+tfe` | on | Transfinite element formulation on waveports (`-tfe` to disable) |
| `+volt <bnd> <V>` | — | Apply voltage V to a PEC boundary (electrostatic) |
| `+source F` | 0 | Constant source density `div u = F` (`em_dv_qs`) |
| `+flux <bnd> <ux uy [uz]>` | — | Uniform flux vector on a boundary label (repeatable, `em_dv_qs`) |
| `+cur BND I` | — | Entering current I on a conductor boundary (repeatable, `em_a_qs`) |
| `+pow P` | 1 | Port power scaling [W] |
| `+Ex/+Ey/+Ez/+kx/+ky/+kz` | — | Incident plane wave (enables `+einc`) |
| `+einc Ex,Ey,Ez,kx,ky,kz` | — | Incident plane wave, single-token spelling |
| | **Solver** | |
| `+direct` | default | Sparse direct solver |
| `+gmres tol [restart]` | — | GMRES iterative solve (Jacobi-preconditioned) |
| `+mg` | off | p-multigrid-preconditioned iterative solve |
| `+mg_damping D`, `+mg_sweeps N` | 0.4, 2 | Jacobi factor (capped by `1/rho`) and sweeps |
| `+mg_smoother NAME` | jacobi | `jacobi`, `chebyshev`, or `sgs` smoothing |
| `+mg_min_dof N` | 5000 | Smaller systems stay on the direct solver |
| `+mxd` | off | Mixed-precision direct: single-precision factor, double-precision refinement |
| | **Eigen** | |
| `+n_modes N` | — | Number of eigenmodes to compute |
| `+shift F` | — | User shift for the eigenmode solver |
| `+tol T` | — | ARPACK tolerance for the sparse eigen path |
| `+eigsolver NAME` | auto | `auto`, `dense`, or `arpack` (`arnoldi` is an alias) |
| `+ortho` / `-ortho` | — | Accepted for compatibility; no effect |
| | **Nonlinear / DD** | |
| `+dd <n>` | — | Domain decomposition into N subdomains |
| `+ddjc` / `+ddgs` | — | DD Krylov path: block-Jacobi / block-Gauss-Seidel relaxation |
| `+gs` / `+jc` | — | DD direct Schur path: interface relaxation (gs = block-GS, jc = block-Jacobi) |
| `+ddrobin N` | 1 | Robin transmission-condition order (1 = first-order, 2 = second-order) |
| `+ddrobinbeta S` | 1.0 | Scale of the second-order Robin coefficient |
| `+nl <harm> <mtrl> <kerr> <relax>` | — | Kerr nonlinear harmonic balance |

`+poly_cmd` supplies only the variable middle of the mesher switch string: the
driver prefixes `p` and appends `AfeQ` (2D) or `AfeeQ` (3D), so `+poly_cmd q`
yields TetGen's `pqAfeeQ` and `+poly_cmd q34` yields Triangle's `pq34AfeQ`.
These defaults reproduce the ElectroSoft C++ software's meshes; changing them changes the
mesh and breaks numerical agreement.

## Architecture

### Pipeline

```
import → mesh → assemble → solve → export
```

### Source layout

```
fe/
├── cli.py            # `python -m fe` front end
├── api.py            # RunPlan, formulation dispatch, DRIVERS registry
├── drivers.py        # per-formulation drivers and Touchstone I/O
├── paths.py          # model/mesh discovery (FE_DATA, caches)
├── core/
│   ├── assemblers/   # em_e_fw (EMESystem, ReducedSystemSolver),
│   │                 #   em_e_fw_dd (DomainDecomposition), em_av_fw,
│   │                 #   em_ez_fw, em_et_fw, em_etz_fw_eig, em_v_qs,
│   │                 #   em_dv_qs (mixed H(div)), em_e_fw_eig, em_e_fw_nl
│   ├── shape.py, shape3d.py, shape_hdiv.py, quadrature.py,
│   │                 # quadrature_tables3d.py, element_matrix.py, dof.py
│   │                 # reference kernels
│   ├── multigrid.py  # LinearSolver, SolverOptions, PMultigridPreconditioner
│   ├── mor.py, svd.py  # model-order reduction and SVD utilities
│   ├── options.py    # Options (parse/apply_overrides), nested MultigridOptions,
│   │                 #   DDOptions, SweepOptions; flat names survive as properties
├── mesh/             # .poly / CST (.tet) / HFSS I/O, Triangle/TetGen backends,
│                     #   topology, caches
├── post/             # mesh, field and radiation VTK writers
mm/                   # modal-matching solver (AGPL-3.0)
po/                  # near-field → far-field transforms (AGPL-3.0)
rfm/                  # rational function models, vector fitting (AGPL-3.0)
tools/                # reference capture scripts, mesher builds
tests/                # unit and integration gates
setup.py              # pip-installable package
configure             # virtual environment setup
data/                 # shared .poly models (mesh caches are generated locally)
```

### OOP design

Recent work converted passive data holders and standalone functions into
behavior-bearing classes, kept additive and backward compatible: the module-level
functions and flat ``Options`` field names remain as thin wrappers so existing
callers and tests are unchanged.

- **`fe.core.options.Options`** — `Options.parse(argv)` classmethod and
  `Options.apply_overrides()` own CLI parsing and override application (module-
  level `parse_argv`/`_apply_legacy` are thin wrappers). The flat `mg`/`dd`/sweep
  field clusters are stored in nested config dataclasses
  (`MultigridOptions`, `DDOptions`, `SweepOptions`) and remain reachable under
  their historical flat names via properties; `as_dict()` still emits every
  option under its flat name.
- **`fe.core.multigrid.LinearSolver`** — owns `matrix`, `opts`, `levels`,
  `is_spd`, `preconditioner`, `last_stats`; exposes `solve()`,
  `solve_with_stats()`, `direct()`, `with_options()`. Assembler call sites now
  use `LinearSolver(matrix, opts=..., levels=..., is_spd=...).solve_with_stats(rhs)`
  instead of the standalone `solve_linear_system(...)`.
- **`fe.core.assemblers.em_e_fw_dd.DomainDecomposition`** — owns `mesh`,
  `order`, `n_dd`, `dofnum`, `k0`, `kk`; exposes `partition()`, `classify()`,
  `build_subdomains()`, `schur_solve()` (direct Schur substructuring),
  `krylov_solve()` (Robin-TC preconditioned GMRES).
- **`fe.core.assemblers.em_e_fw.ReducedSystemSolver`** — encapsulates the
  repeated solve policy (direct for order < 2, nested p-level construction,
  `LinearSolver` dispatch, and the `Sp`/`Sol`/`S` finish), shared by
  `em_e_fw.py` and `em_e_fw_dd.py`.
- **`fe.api.RunPlan`** — `resolve_assembly()` and `validate()` methods; the
  module-level `plan_run`/`_validate` remain as thin wrappers.

The native mesher sources are not vendored: `tools/build_triangle.py` and
`tools/build_tetgen.py` expect them under `dep/` (gitignored).

### Key features

- **H(curl) conforming elements** — hierarchical vector basis functions
  (orders 1–4) for the curl-curl E-field formulation.
- **A–V formulation** — 3D H(curl) × H(grad) magnetic-vector /
  electric-scalar potential solve with a gauge-fixing projector.
- **2D transverse-E solver** — in-plane H(curl) edge elements on triangles
  with transfinite-element ports.
- **Transfinite elements (TFE)** — exact waveport mode expansion for accurate
  S-parameters.
- **Incident plane wave and radiation pattern** — `+Ex/+Ey/+Ez/+kx/+ky/+kz`
  drive the portless solve; `+rad` writes the far field and RCS.
- **2D transverse-M solver** — scalar Helmholtz on Triangle triangulations.
- **2D/3D electrostatic** — nodal P1 triangles or tetrahedra for quasistatic
  analysis, with optional per-region permittivity tensors and two-pass
  material updates through the Python API.
- **2D cross-section eigenmode** — TE/TM mode computation on 2D meshes with
  dense, ARPACK shift-invert, or multilevel Rayleigh–Ritz eigensolvers.
- **Auto-formulation** — the `#Formula` tag selects the assembly type.
- **Deterministic output** — waveport modes sorted by propagation constant;
  VTK and Touchstone writers match the reference formatting.

### Bundled solver modules

Three standalone top-level packages ship alongside `fe/` and bypass the FEM
pipeline:

- **`mm`** — modal-matching solver for rectangular waveguide GSMs
  (`BifurcationE/H`, `Riblet`, Hildebrand benchmarks) with a CLI:
  `python -m mm Riblet --no-plot`.
- **`po`** — near-field to far-field transformation (scalar and vector
  Huygens/Kottler solvers, SVD model-order reduction).
- **`rfm`** — rational function models: Touchstone I/O, Vector Fitting,
  pole-residue macromodels, and passivity checks/enforcement.

All three are AGPL-3.0-licensed (Copyright (c) 2008-2026 Laurent
Ntibarikure) and bundled for convenience; the single repository-root
[`LICENSE`](LICENSE) covers ElectroSoft and the bundled packages alike,
and there are no per-package license copies. Detailed per-package API
tours and examples follow below.

#### `mm` — modal-matching waveguide solver

`mm` computes generalised scattering matrices (GSMs) for rectangular
waveguide structures by mode matching. It is a Python port of a MATLAB
toolbox, bundled with ElectroSoft under the AGPL-3.0 license (see the
repository-root [`LICENSE`](LICENSE)).

The package is independent of the ElectroSoft finite-element pipeline: it has no
`.poly`/mesh dependency and uses only NumPy (Matplotlib is imported lazily by
the plotting helpers).

##### Installation

`mm` is part of the ElectroSoft repository and is installed with it:

```bash
./setup                # or: pip install -e .
source .venv/bin/activate   # activate so `python`/`pytest` work directly
```

##### Quick start

```python
from mm import core, scripts

# Run the Riblet broadwall-coupler benchmark (4 ports, 7-15 GHz).
S, sinfo, err = scripts.Riblet(plot=False)
print(len(S), "frequency points; fatal:", err.get("fatal"))
print("first S-matrix:", S[0].shape)
```

`S` is a list with one complex GSM per frequency, `sinfo` describes the modes
retained at each port, and `err` is `{}` on success (or carries a `fatal`
message).

Direct use of the numerical core:

```python
import numpy as np
from mm import core

seg = {"a": 0.02286, "b": 0.01016, "Nmodes": 4, "l": 0.01,
       "xo": 0.01143, "yo": 0.00508}
seg, _ = core.OrderModes(seg, {"x": 0, "y": 0, "H": 0, "E": 0})
core.EigenModes(seg)
core.NormCoeff(seg)
k0 = 2 * np.pi / 0.03
core.WaveNumbers(seg, k0)
core.DelayMatrix(seg, k0)
```

##### Command line

```bash
python -m mm Riblet --no-plot
python -m mm bifurcatione            # aliases are case-insensitive
python -m mm hildebrandfull
```

| Script | Device | Ports | Band |
|--------|--------|:-----:|------|
| `BifurcationE` | E-plane T-junction | 3 | 10–25 GHz |
| `BifurcationH` | H-plane T-junction | 3 | 10–25 GHz |
| `Riblet` | Riblet broadwall coupler | 4 | 7–15 GHz |
| `HildebrandHalf` | Hildebrand coupler exploiting symmetry | 2 | 13–15 GHz |
| `HildebrandSemiAuto` | Hildebrand coupler, explicit assembly | 2 | 13–15 GHz |
| `HildebrandFull` | Hildebrand coupler, full 4-port | 4 | 13–15 GHz |

Aliases: `bifurcatione`, `bifurcationh`, `riblet`, `hildebrandhalf`,
`hildebrandsemiauto`, `hildebrandfull` (plus the `hilderbrand*` misspellings).

##### Layout

```
mm/
├── core.py       # numerical routines: modes, coupling integrals, cascades, GSM condensation
├── lib/          # one thin wrapper module per MATLAB lib/*.m function
├── scripts.py    # benchmark definitions and HFSS reference overlays
├── run.py        # argparse CLI
├── __main__.py   # `python -m mm`
└── HFSSe.csv, HFSSh.csv   # bundled HFSS reference data
```

The numerical workflow is:

```
OrderModes → EigenModes → NormCoeff → WaveNumbers → DelayMatrix
          → SingleStep / Nto1Junction → Cascade
          → Renormalize / CondenseGSM → MultiPortDeviceSolve
          → ExtractPortS / ExtractSingleS
```

Port indices are 1-based, following the MATLAB original.

##### Tests

```bash
source .venv/bin/activate   # activate once, then:
pytest tests/test_mm.py -q
```

The suite covers the modal primitives, mode ordering and symmetry, wave
numbers/delay matrices, coupling integrals, port-block bookkeeping,
frequency/junction validation, and the `BifurcationE`, `BifurcationH`, and
`Riblet` benchmarks.

#### `po` — near-field to far-field transformation

`po` transforms near fields sampled on a closed surface into far-field
radiation patterns using Huygens' principle in its scalar form and the
Kottler surface-current formulation in its vector form. It is bundled under
the AGPL-3.0 license (see the repository-root [`LICENSE`](LICENSE)); the
original package name was `pyn2f`.

The package is independent of the ElectroSoft finite-element pipeline and uses only
NumPy; Matplotlib is optional and used only by `po.plotting`.

##### Installation

`po` is part of the ElectroSoft repository and is installed with it:

```bash
./setup                # or: pip install -e .
source .venv/bin/activate   # activate so `python`/`pytest` work directly
```

##### Quick start — scalar field

```python
import numpy as np
import po

wl = 1.0
array_pos = po.build_array(wl, 3, 0.5, 3, 0.5)

# Closed sampling box around the array.
dims = po.get_box_dim(wl, array_pos, 0.5, 0.25, 0.5)
box_pos, box_n, dS, _ = po.build_box([1] * 6, *dims, 1, 0, 0)

# Scalar near field on the box and its normal derivative.
r_mag, n_dot_r = po.get_box_vectors(array_pos, box_pos, box_n)
excitation = po.sf_excitations(wl, array_pos, 0, 0)
psi, del_psi = po.sf_nf_solver(wl, excitation, r_mag, n_dot_r)

# Far field (phi, theta) and power gain.
theta = po.deg2rad(np.linspace(0, 90, 181))
phi = po.deg2rad([0, 90])
far = po.sf_nf2ff_solver(wl, theta, phi, box_pos, box_n, dS, psi, del_psi)
gain = po.sf_compute_gain(far)
```

A direct point-source reference for validation is available as
`sf_direct_ff_solver`; on the box above the two agree to better than 5%.

##### Quick start — vector field

```python
from po.utils import get_free_space_electrical_params

z0, k0, _ = get_free_space_electrical_params(1e9)
J, M = po.vf_excitations(k0, array_pos, 1.0, 0, 0, 0.0, 0, 0, 0, 0)

theta = po.deg2rad(np.linspace(0, 90, 19))
phi = po.deg2rad([0, 45, 90])
theta_ff, phi_ff = np.meshgrid(theta, phi)

et_ff, ep_ff = po.vf_direct_ff_solver(
    k0, z0, array_pos, J, M, theta_ff, phi_ff
)
gain_t, gain_p = po.vf_compute_gain(z0, et_ff, ep_ff, P=1.0)
```

See [Known limitations](#known-limitations) before using the vector
near-field or operator paths.

##### Layout

```
po/
├── geometry/     # arrays, boxes, spheres, triangulated spheres
├── transforms/   # Cartesian ↔ spherical components, Rodrigues rotation
├── scalar/       # scalar excitations, near-field and N2F solvers
├── vector/       # vector excitations, Kottler solvers, N2F operators
├── utils/        # angle helpers, sampling, error metrics, electrical params
└── plotting/     # 2-D/3-D geometry, near-field and far-field plots
```

Main exports (all available directly from `po`):

- **Geometry** — `build_array`, `build_box`, `build_sphere`,
  `build_tri_sphere`, `get_box_dim`, `get_sph_radius`, `get_box_vectors`,
  `get_sph_vectors`, `get_tri_sph_mesh`,
  `get_spiraling_helicoidal_trajectory`
- **Transforms** — `cartesian2spherical`, `spherical2cartesian`,
  `cross_operator`, `get_rotation_matrix`
- **Scalar** — `sf_excitations`, `sf_compute_gain`, `sf_nf_solver`,
  `sf_nf2ff_solver`, `sf_direct_ff_solver`, `sf_nf2ff_operator`
- **Vector** — `vf_excitations`, `vf_compute_gain`, `vf_nf_solver`,
  `vf_nf2ff_solver`, `vf_direct_ff_solver`, `vf_n2f_op_fields`,
  `vf_n2f_op_fields_fft`
- **Utilities** — `deg2rad`, `rad2deg`, `vector2matrix`, `get_l1_error`,
  `get_l2_error`, `get_max_error`

##### Conventions

- Angles are passed in **radians** to the numerical solvers; the excitation
  helpers take steering angles in **degrees**.
- `theta_ff`/`phi_ff` grids for the vector solvers have shape
  `(N_phi, N_theta)`, as produced by `numpy.meshgrid(theta, phi)`.
- Far-field arrays returned by the scalar solver have shape
  `(N_phi, N_theta)`.
- Surface patches must be closed and their normals outwardly directed for the
  Huygens/Kottler integral to be correct.

##### Known limitations

- `sf_nf2ff_solver` (and `sf_direct_ff_solver`) store the complex integral in a
  real array, silently discarding a small imaginary part. The scalar
  `sf_nf2ff_operator` path is unaffected: applying the operator reproduces the
  real part of `sf_nf2ff_solver` to machine precision.

The previously recorded vector defects (`vf_nf_solver` accumulating complex
fields into real arrays, and `vf_n2f_op_fields` building operators of the
wrong width) are fixed and covered by
`tests/test_po.py::test_vf_near_field_solver` and
`tests/test_po.py::test_vf_n2f_operator`.

##### Tests

```bash
source .venv/bin/activate   # activate once, then:
pytest tests/test_po.py -q
```

The suite covers the geometry builders, transforms and rotation matrices,
utility metrics, the scalar box transformation against the direct
point-source pattern, operator/solver consistency, the vector direct solver,
and plotting smoke tests.

#### `rfm` — rational function models

`rfm` is a Python re-implementation of **RFM**, the MATLAB toolbox for
linear multiport macromodeling and model-order reduction written
at Politecnico di Torino (2003–2006).

The pipeline is the same as the original:

```
import measured/simulated data
        -> Vector-Fit macromodeling
        -> passivity check and compensation
        -> model-order reduction / skimming
        -> export to circuit solvers
```

The original source tree lives in `../matlab/`.  Most of its `.m` files are
thin signatures whose implementation is locked inside MATLAB R2006 `.p`
p-code, so this port is an independent re-implementation of the documented
algorithms in NumPy/SciPy rather than a line-by-line translation.  Function
names, data-structure field names and calling conventions follow the original
wherever they are documented.

The numerical core is covered by a self-contained pytest suite.  The
`.sNp` → `DUM` → Vector Fit → `MOD` path additionally has an independent
regression suite built from closed-form circuits and committed golden data.

##### Requirements

* Python >= 3.9
* NumPy, SciPy, Matplotlib (installed automatically as dependencies)
* Tkinter for the graphical interface (part of the standard CPython
  distribution, but packaged separately on some Linux systems)

##### Installation

From this directory:

```bash
python3 -m pip install -e .
# with the test dependency
python3 -m pip install -e ".[test]"
```

The package can also be used directly from a checkout without installing,
because everything lives under `python/`:

```bash
cd python
python3 -c "import rfm"
```

##### Quick start

```python
import numpy as np
import rfm

# 1. Generate a passive two-port dataset and the exact model that made it.
dum, exact = rfm.RandomPassiveDUM(
    type="frequency", Nports=2, Order=6, Bandwidth=1e9, seed=1)

# 2. Vector-Fit a reduced model.  Bandwidth is an angular frequency (rad/s).
model, fitted, error = rfm.FDVF(
    dum, Order=12, Bandwidth=2 * np.pi * 1e9)
print(f"fit error: {error:.3e}")

# 3. Check and, if necessary, compensate passivity.
is_passive, passive_model = rfm.CheckHamiltonian(model)
print(f"passive: {is_passive}")

# 4. Compare model and data, then export.
comparison = rfm.MOD2DUM(passive_model, dum)
rfm.DUM2TouchStone("results", "example.s2p", dum)
rfm.MOD2Astap(passive_model, "results", "example")
rfm.MOD2Cir(passive_model, "results", "example")
rfm.MOD2Ascii(passive_model, "results", "example.txt")
```

Function signatures accept the original MATLAB parameter names, including
`Options` dictionaries and `RootFigHandle` compatibility arguments.

##### Typical `.sNp` → RFM workflow

Starting from a TouchStone measurement or simulation result:

```python
from pathlib import Path
import numpy as np
import rfm

dum = rfm.TouchStone2DUM("measurements", "device.s2p")

# Bandwidth is angular frequency (rad/s); Order is the requested model order.
model, fitted, error = rfm.FDVF(
    dum, Order=12, Bandwidth=2 * np.pi * dum.Fmax)
print(f"fit error: {error:.3e}")

# The returned model is passive.  If compensation was required, it is
# already applied and the stale poles/residues fields are cleared.
is_passive, model = rfm.CheckHamiltonian(model)
print(f"input model was passive: {is_passive}")

# Re-evaluate the macromodel on the imported frequency grid and export it.
model_dum = rfm.MOD2DUM(model, dum)
output = Path("results")
output.mkdir(exist_ok=True)
rfm.DUM2TouchStone(output, "device_model.s2p", model_dum)
rfm.MOD2Astap(model, output, "device_model")
rfm.MOD2Cir(model, output, "device_model")
rfm.MOD2Ascii(model, output, "device_model.txt")
```

`fitted` and `error` describe the Vector-Fit result on the input samples;
`model_dum` is the same rational model evaluated on the dataset's frequency
grid.  `MOD2Astap`, `MOD2Cir` and `MOD2Ascii` export the model itself, not the
re-sampled dataset.

##### Pipeline and module map

| Stage | Module | Main entry points |
| --- | --- | --- |
| Data model | `rfm.data_model` | `DUM`, `MOD`, `scan_for_valid_dum`, `scan_for_valid_mod`, `ScanForValidDUM`, `ScanForValidMOD` |
| Options | `rfm.options` | `*DefaultOptions`, `Get*DefaultOptions`, `Merge*Options`, `merge_options` |
| Vector Fitting | `rfm.vectorfit` | `VectorFit`, `MultiVectorFit`, `VectorFitTime`, `MultiVectorFitTime`, `MultiVectorFitPD`, `RelativeWeightsComputation`, `Compute_VF_Error` |
| Frequency-domain macromodeling | `rfm.fdvf` | `FDVF`, `FDVF_Split`, `FDVF_AS`, `relative_error`, `evaluate_freq_responses` |
| Time-domain macromodeling | `rfm.tdvf` | `TDVF`, `TDVF_Split`, `TDVF_ColumnWise` |
| Model-order reduction | `rfm.skimming` | `AddingSkimming`, `En_Skimming`, `Final_Skimming`, `Multi_Adding` |
| Passivity | `rfm.passivity` | `CheckHamiltonian`, `CheckHamiltonianSparse`, `CheckHamiltonianAllSparse`, `CheckHamiltonianAllSparseAdaptive`, `CheckMODPassivity`, `CheckDataPassivity`, `FixAsymptoticPassivity`, `FlippingPoles` |
| Hamiltonian eigensolvers | `rfm.eigensolver` | `SparseHamEig_All`, `SparseHamEig_Few`, `SparseHamEig_SingleShift`, `GetAdaptiveFrequencySamples` |
| Lyapunov equations | `rfm.lyapunov` | `FullLyap`, `SparseLyap`, `AllSparseLyap` |
| State space ↔ poles/residues | `rfm.residues` | `SS2ResPoles`, `ResPoles2ABC`, `ResPoles2BlockABC` |
| Model conversion / scaling | `rfm.mod_convert` | `MODFill`, `MOD2DUM`, `ConvertDUMUnits`, `ConvertMODUnits`, `NormalizeMOD`, `DeNormalizeMOD` |
| Dataset operations | `rfm.dum_ops` | `ExtractSubDUM`, `ExtendDUM`, `SparsifyDUM`, `SparsifyConnector`, `SplitPorts`, `Split2MOD`, `ExtractDUMEnergy`, `ExtractLargestResponses`, `ReplicateDUMInput`, `AddFrequencyData`, `CheckPuzzle` |
| TouchStone I/O | `rfm.touchstone` | `TouchStone2DUM`, `DUM2TouchStone` |
| SPICE/CSV/CSDF import | `rfm.csdf`, `rfm.spice` | `ImportCSDF`, `ImportCSV`, `raw2dat`, `fraw2dat`, `Fspice_xt2subckt`, `Fastap_xt2subckt`, `SpiceMOD2DUM`, `AstapMOD2DUM` |
| CST / FDTD import | `rfm.cst`, `rfm.fdtd` | `CST2DUM`, `CSTRead`, `FDTD2DUM` |
| Circuit export | `rfm.astap`, `rfm.cir`, `rfm.ascii_export` | `MOD2Astap`, `MOD2Cir`, `MOD2Ascii` |
| Display | `rfm.display` | `DUMInfo`, `MODInfo`, `PlotDUM`, `ShowDUM`, `ShowDUMvsDUM`, `ShowDUMvsMOD` |
| Synthetic data | `rfm.random_data` | `RandomPassiveDUM`, `RandomSS_S`, `RandomSS_Y` |
| Utilities | `rfm.utils` | `CheckRFM`, numerical and filename helpers |

The MATLAB-named API is re-exported from the top-level package, so both
styles work:

```python
import rfm
rfm.FDVF(...)

from rfm import DUM, MOD, FDVF
```

A few Python-only helpers, such as `relative_error` and
`evaluate_freq_responses`, remain available from their submodules.

##### Data model

`DUM` is the raw dataset:

```text
Nports, pindex, istime, isfreq, R0, isreciprocal,
t, a, b, Ts,          # time-domain responses
f, S, Fmax,           # frequency-domain responses
name, units
```

* `S` has shape `(Nfreq, Nports, Nports)`; `S[k, i, j]` is the response from
  input port `j` to output port `i`.
* `a`/`b` are Python lists with one waveform per valid `(i, j)` pair, in
  column-major order.
* Unavailable responses have `pindex[i, j] == 0` and are stored as `NaN`.

`MOD` is the macromodel:

```text
isABCD, isResPoles, issparse, R0, D,
A, B, C,                                  # state-space form
RealPoles, ComplexPoles,
RealResidues, ComplexResidues,            # poles/residues form
Cap, name, units
```

`MOD.Order` and `MOD.Nports` are derived properties.  Complex poles are
stored with positive imaginary part only; the conjugate pair is implied.

##### Import and export formats

* **TouchStone** `.sNp` input and output.  Input accepts S data in RI, MA or
  DB form, frequencies in Hz/kHz/MHz/GHz, and an arbitrary port count inferred
  from the `.s<N>p` extension; Y data is converted to S.  Z, H and G data are
  rejected, and noise parameters are ignored.  Output is always S data in
  RI form with frequencies in Hz.  Missing (`NaN`) responses are written as
  `nan` so that they survive a round trip.
* **CST Microwave Studio** v3/v4/v5 import (`CST2DUM`).
* **FDTD** output import (`FDTD2DUM`).
* **CSDF / CSV** SPICE results (`ImportCSDF`, `ImportCSV`), including
  PowerSPICE raw-to-DAT conversion (`raw2dat`, `fraw2dat`).
* **SPICE subcircuits** for Fspice/Fastap (`Fspice_xt2subckt`,
  `Fastap_xt2subckt`) and conversion back to `DUM`.
* **ASTAP** and **SPICE** netlists (`MOD2Astap`, `MOD2Cir`), plus a plain
  ASCII state-space dump (`MOD2Ascii`).

##### Passivity conventions

The port uses the same two representations as RFM:

* **Scattering** (`R0 > 0`): passive when the largest singular value of `S`
  is at most `sqrt(Lev)` (normally `Lev = 1`).
* **Admittance** (`R0 == 0`): passive when the Hermitian part of `Y` is
  positive semidefinite at all frequencies.

`CheckHamiltonian` returns `(IsPassive, MODpassive)`.  When a model violates
passivity, the returned model has a modified `C` matrix that restores it;
the poles/residues fields are cleared because their residues would no longer
match the compensated state space.

##### Testing and validation

The suite is self-contained: it uses synthetic datasets and never invokes
MATLAB or an external SPICE/ASTAP solver.  Install the test dependency with:

```bash
python3 -m pip install -e ".[test]"
```

### Complete suite

Run all tests from this directory:

```bash
python3 -m pytest tests -q
```

Run one module or one test:

```bash
python3 -m pytest tests/test_fdvf.py -q
python3 -m pytest tests/test_fdvf.py::test_fdvf_model_reproduces_data -q
```

The modules mirror the package areas: data model and options, TouchStone and
other importers, exporters, frequency- and time-domain Vector Fitting,
passivity, model conversion, dataset operations, and display.

### `.sNp` → RFM regression suite

`tests/regression/` validates the end-to-end path

```text
.sNp → DUM → Vector Fit → MOD → passivity check/compensation
                                  → MOD2DUM → .sNp
```

It is deliberately independent of the implementation under test:

* the `.sNp` fixtures are generated from closed-form R-L, series/shunt,
  N-port star, and active-gain networks in `snp_circuits.py`;
* the tests compare imported S-parameters with those analytic expressions, not
  with another run of the importer;
* RI/MA/DB formats, Hz/GHz units, 50 Ω/75 Ω references, 1–4 ports, and a
  non-passive model are represented;
* Vector-Fit accuracy, pole stability, passivity, compensation, and TouchStone
  export/re-import round trips are checked for every fixture;
* a committed golden baseline catches numerical drift in Vector Fitting and
  Hamiltonian compensation.

Run it directly or by marker:

```bash
python3 -m pytest tests/regression -q
python3 -m pytest -m regression -q
```

The fixtures are deterministic and can be regenerated with
`python3 tests/regression/generate_fixtures.py`.  The golden baseline should be
regenerated with `python3 tests/regression/regen_golden.py` only after an
intentional, reviewed algorithm change.  See `tests/regression/README.md` for
the fixture table, tolerances, update policy, and failure diagnostics.

The four original `TestMOD*.m` scripts are represented by the `TestMODCir_*` /
`TestMODAstap_*` wrappers in `rfm.spice`; their solver-backed end-to-end
checks require an external circuit simulator, while the numeric and
file-format checks run without one.

##### Random S-parameter tests

`tests/test_rfm_random_passive.py` exercises random S-parameters through
fit → passify → RFM export.  The model order is increased iteratively until
the RMS error between the initial SNP and the passified RFM model is at most
0.5%; only the RMS error and the exported RFM file are validated, and no
comparison image is written.

`tests/test_rfm_random_nonpassive.py` covers the same pipeline starting from
random *non-passive* (active) S-parameters: the fit reproduces the active data,
the fitted model is non-passive, and `CheckHamiltonian` compensation restores
passivity.  The re-evaluated model is checked to be passive and exported to an
RFM file; no RMS-against-active-data target is asserted because compensation
legitimately clamps the response (for example, a gain of 2 toward 1).

##### Limitations

* The MATLAB `.p` p-code is unreadable and version-locked; no algorithm body
  was translated literally.  The port follows the documented interfaces and
  established vector-fitting / passivity / model-reduction methods.
* The original `RFM_setup.m` and `RFM_start.m` MATLAB path scripts are not
  ported; Python installation replaces them.
* The external ASTAP and CIR solvers are not bundled.  Export tests validate
  netlist structure and coefficients, not simulation results.
* MATLAB returns `''` when no valid dataset is found; the Python
  `scan_for_valid_*` helpers return `None`, while the MATLAB-named
  `ScanForValidDUM`/`ScanForValidMOD` wrappers return `''`.
* Port indices in the Python API are zero-based, unlike MATLAB's one-based
  indices.

##### License

GNU Affero General Public License v3.0 — see the repository-root
[`LICENSE`](LICENSE).

## Python API

The `fe` package exposes a programmatic API in `fe.api`:

```python
from fe import api, run, sweep, plan_run, dispatch, load_model, info, mesh
```

| Function | Purpose |
|----------|---------|
| `run(project, options=None, argv=None, dry_run=False, data=None)` | Plan and execute one solver run; returns the `RunPlan` on `dry_run=True` |
| `sweep(project, options=None, argv=None, dry_run=False, data=None)` | Plan a frequency sweep (`+fs LF HF N`) |
| `plan_run(project, options=None, argv=None, command="run", data=None)` | Resolve a model and options into a `RunPlan` without solving |
| `dispatch(plan, log=None)` | Execute a `RunPlan` with its registered driver |
| `load_model(name, data=None)` | Resolve and read a model's metadata (`.poly`, `.tet`, `.hfss`) |
| `info(name, data=None)` | Return metadata for one model |
| `mesh(project, options=None, argv=None, data=None, out_dir=None, write=True, dry_run=False)` | Mesh a model from its `.poly` file |

The `Options` dataclass lives in `fe.core.options` and is built from `argv` via
`parse_argv`. Unknown formulation names silently fall back to `em_e_fw`,
matching the C++ behavior. A formulation with no registered driver raises
`NotPortedError`.

## `.poly` File Format

Standard TetGen PLC sections (nodes, segments, faces, holes, regions) plus
custom trailing sections. `#Formula` may be the first line or appear after the
geometry; the parser is case-insensitive and order-independent.

```
#Formula EM_EZ_FW
# NODES: num_nodes  dim  num_attributes  num_markers
<idx> <x> <y> [<z>] <marker>
# SEGMENTS: num_segments  num_markers
# FACES: num_faces  num_markers
# HOLES: num_holes
# REGIONS: num_regions

#Regions <N>                      ← alias: #Solids
<name> <epsr> <mur> <sigma> <tand> <matname>
#Boundaries <M>
<name> <label> <type> [numModes]
```

`#Regions` lines carry no label column: materials are matched to the mesh's
region attributes by their line order. The `#Boundaries` line *does* carry the
boundary label used by the mesh markers. Boundary types: `PerfectE` (PEC),
`PerfectH` (PMC), `Radiation`, `WavePort`, `LumpedPort`.

`#Formula` values: `EM_E_FW` (3D), `EM_AV_FW` (3D A–V), `EM_EZ_FW` (2D transverse-M),
`EM_ET_FW` (2D transverse-E), `EM_ETZ_FW_EIG` / `EM_E_EIG_TL` (eigenmode),
`EM_V_QS` (electrostatic). A CLI formulation flag overrides the file.
`em_dv_qs` is selected with `+formula em_dv_qs`; it has no `#Formula`
tag because its source and flux are CLI data.

## Model Resolution and Mesh Caches

`fe/paths.py` resolves a bare model name to `data/<name>.poly` (also
`<cwd>/data`, or `$FE_DATA`). `fe models` lists available models.

A 2D model's mesh is loaded from `<name>.npz`; if absent it is meshed from the
`.poly` and written back as `.npz`. `fe mesh --out DIR` writes the cache
elsewhere. 3-D `.poly` models are meshed with TetGen on every solve run (the
drivers never cache), but ``fe mesh`` writes a ``.npz`` cache for them too, next
to the ``.poly`` or into ``--out``.

Native library discovery can be overridden with `FE_TRIANGLE` (Triangle) and
`FE_TETGEN_LIB` (TetGen shim).

## Testing

```bash
make test                                           # pytest tests/ -v
source .venv/bin/activate                           # activate once, then:
pytest -q                                           # quiet full suite
```

Markers:

- `triangle`, `tetgen` — mesh-generation tests; skipped unless the native
  library is available.
- `slow` — long-running numerical regression tests.
- `regression` — end-to-end `.sNp` to rational-function macromodel tests.

Lint with `ruff` (configured in `ruff.toml`; it is not a package dependency):

```bash
ruff check fe tools tests mm po rfm setup.py
```

## Dependencies

Python dependencies are declared in `setup.py`:

- Core: NumPy, SciPy, Matplotlib
- Optional visualization: pyvista (`fe[viz]`)
- Optional ML: torch, gpytorch, scikit-learn (`fe[ml]`)
- Development: pytest plus the `ml` and `viz` extras (`fe[dev]`)

The bundled `mm`, `po` and `rfm` modules use only the core dependencies.

## License

Copyright (c) 2008-2026 Laurent Ntibarikure.

GNU Affero General Public License v3.0 — see [LICENSE](LICENSE). The same
single license file covers the repository and the bundled `mm`, `po` and
`rfm` packages.
