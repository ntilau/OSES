# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

ElectroSoft is a Python prototyping framework for computational electromagnetics:
a 2D/3D finite element solver built on the E-field formulation with H(curl)
conforming elements. It provides S-parameter extraction, eigenmode analysis,
electrostatics, magnetostatics, incident plane waves, and far-field radiation
patterns. It is the Python port of the computational electromagnetics (CEM)
codes from the ElectroSoft start-up.

## Essential commands

The repo ships a venv at `.venv` (created by `./configure` / `make setup`).
Activate it once so `python`, `pytest`, and `ruff` work directly:

```bash
source .venv/bin/activate
```

Without activating, prefix every command with `.venv/bin/python -m`. This
sandbox has no `python` on PATH, so outside the venv use `python3` or
`.venv/bin/python`. The package imports as `fe` (not `fes`).

| Task | Command |
|------|---------|
| Setup (venv + editable install) | `make setup`  (same as `./configure`) |
| Run full test suite | `make test` (`pytest tests/ -v`) or `pytest -q` (quiet) |
| Run a single test | `pytest tests/test_drivers.py::test_matlab_mode_dumps_system_matrices -v` |
| Run one test file | `pytest tests/test_em_et_fw.py -q` |
| Lint | `ruff check fe tools tests mm po rfm setup.py` |
| Run CLI (one frequency) | `python -m fe run WR90 +f 1e10 +poly +p 2` |
| Legacy CLI spelling | `python -m fe WR90 1e10 +poly +p 2` |
| Dry-run (plan only, no solve) | `python -m fe run WR90 +f 1e10 --dry-run` |
| List / inspect models | `python -m fe models` / `python -m fe info WR90 [--json]` |
| Mesh only (writes `.npz` cache) | `python -m fe mesh BilatFilter --out build/meshes` |
| Frequency sweep | `python -m fe sweep BilatFilter +fs 140e9 160e9 3 +poly +p 1` |
| S-parameters | `python -m fe sparam BilatFilter +f 150e9 +poly +p 1` |
| Eigenmodes | `python -m fe eigen WR90_TL +f 1e10 +poly` |
| Build native meshers (Triangle / TetGen) | `python tools/build_triangle.py && python tools/build_tetgen.py` |

`make setup` installs `ruff` into the shipped `.venv`. `ruff.toml` currently
selects only correctness rules (`E9`, `F63`, `F7`, `F82`), so stylistic
modernization is not gated.

CLI subcommands: `run`, `sweep`, `mesh`, `sparam`, `eigen`, `info`, `models`
(legacy positional form is kept). Exit codes: `0` success, `1` usage error,
`2` formulation not ported, `3` I/O error. The default parser also
implements flags the C++ documentation lists but never applied (`+gmres`,
`+nl`, `+rad`, `+einc`, `+fs`) and the `+tfe`/`+sparam` output controls.
There is no `fe` console script — always invoke via `python -m fe`.

## High-level architecture

**Call path (the only numerical path — read `README.md` "Architecture" before
touching it):**

- **`fe/cli.py`** (`main()`) dispatches subcommands and parses `+flags` via
  `fe/core/options.py` (`parse_argv`, `Options`, `ASSEMBLY_TYPES`,
  `normalize_assembly`). Unknown formulation names silently fall back to
  `em_e_fw`, matching the C++ behavior.
- **`fe/api.py`** builds a `RunPlan` (`plan_run`), resolves the formulation
  (`effective_assembly`: explicit CLI flag wins, else the `.poly` `#Formula`
  tag), validates (`_validate`: order 1–4; `em_ez_fw`/`em_et_fw` are 2D only;
  `em_v_qs` requires `+f 0`), then `dispatch()` looks up `fe.api.DRIVERS`,
  populated lazily by `fe.drivers.install()`.
- **Drivers** (`fe/drivers.py`) mesh, assemble, solve, then hand results to
  `fe/post/` writers (VTK, Touchstone `.sNp`). Each `run_em_*` function mirrors
  the reference C++ `main.cpp` flow: read `.poly`, mesh, assemble, solve, post.
- **Assemblers** (`fe/core/assemblers/`) each expose `assemble_*(mesh, freq,
  p_ord, ..., solve=True)` returning a system object. The system classes are:
  `EMESystem` (`em_e_fw`), `EMAVSystem` (`em_av_fw`),
  `EMTMSystem` (`em_ez_fw`), `EMTESystem` (`em_et_fw`), `EMETZEigSystem`
  (`em_etz_fw_eig`), `EMEEigSystem` (`em_e_fw_eig`), `EMVSystem` (`em_v_qs`),
  `EMASystem` (`em_a_qs`), `EMDVSystem` (`em_dv_qs`). Reference kernels
  live in `shape`, `shape3d`, `shape_hdiv`, `quadrature`,
  `quadrature_tables3d`, `element_matrix`, `dof`.

**OOP refactoring (additive, backward compatible).** Recent work converted
passive data holders and standalone functions into behavior-bearing classes;
existing module-level functions are kept as thin wrappers so callers and
tests are not broken:

- `fe/core/multigrid.py` — `LinearSolver` owns `matrix`, `opts`, `levels`,
  `is_spd`, `preconditioner`, `last_stats`; methods `solve()`,
  `solve_with_stats()`, `direct()`, `with_options()`. All assembler call sites
  now use `LinearSolver(matrix, opts=..., levels=..., is_spd=...).solve_with_stats(rhs)`
  instead of the standalone `solve_linear_system(...)`.
- `fe/core/assemblers/em_e_fw_dd.py` — `DomainDecomposition` owns `mesh`,
  `order`, `n_dd`, `dofnum`, `k0`, `kk` and exposes `partition()`,
  `classify()`, `build_subdomains()`, `schur_solve()`, `krylov_solve()`,
  delegating to the module-level helpers.
- `fe/core/assemblers/em_e_fw.py` — `ReducedSystemSolver` encapsulates the
  repeated solve policy (direct for order < 2, nested p-level construction,
  `LinearSolver` dispatch, and the `Sp`/`Sol`/`S` finish), shared by
  `em_e_fw.py` and `em_e_fw_dd.py`.
- `fe/core/options.py` — `Options.parse(argv)` classmethod and
  `Options.apply_overrides()`; `parse_argv`/`_apply_legacy` are thin wrappers.
  The flat `mg`/`dd`/sweep field clusters are stored in nested config
  dataclasses (`MultigridOptions`, `DDOptions`, `SweepOptions`) and remain
  reachable under their historical flat names via properties, so existing
  readers (drivers, CLI, tests) are unchanged.
- `fe/api.py` — `RunPlan.resolve_assembly()` and `RunPlan.validate()` methods;
  `plan_run`/`_validate` remain as wrappers.

The `eigen` subcommand selects `em_etz_fw_eig` when no formulation flag is given.
For a 3D model it delegates to the waveport eigenmode path; for a 2D model it
solves the cross-section eigenproblem.

**Formulation map** (`fe/api.py` `FORMULATION_PHASE`):
`em_ez_fw`=2, `em_e_fw`=6, `em_etz_fw_eig`=7, `em_e_fw_eig`=7,
`em_et_fw`=8, `em_v_qs`=11,
`em_av_fw`=12, `em_dv_qs`=13, `em_a_qs`=14.

Registered drivers: `em_av_fw`, `em_ez_fw`, `em_e_fw`, `em_e_fw_eig`,
`em_etz_fw_eig`, `em_et_fw`, `em_v_qs`, `em_dv_qs`, `em_a_qs`.
Note `em_e_fw_eig` is registered but absent from `ASSEMBLY_TYPES`, so it is
reachable programmatically (and by tests), not through `+formula`.

**2D formulations.** `em_ez_fw` is scalar transverse-M Helmholtz; `em_et_fw` is the
transverse-E H(curl) solver using in-plane vector edge elements and TFE ports;
`em_etz_fw_eig` computes cross-section modes. `em_v_qs` uses nodal P1 triangles
(polynomial order is ignored, matching the C++). `em_a_qs` solves the
magnetostatic vector-potential Poisson equation `∇·∇A = J` with currents on
conductors via `+cur <bnd> <I>`.

**3D formulations.** `em_e_fw` is the verified E-field curl-curl path, with
domain decomposition (`+dd <n>`) and Kerr nonlinear harmonic balance (`+nl <harm> <mtrl> <kerr> <relax>`) as capabilities. `em_av_fw` is the A–V (H(curl) × H(grad))
gauge-projected formulation. `em_e_fw_eig` computes PEC cavity resonances from
`S x = λ T x`. `em_dv_qs` is a Python-only mixed Poisson extension (RT0×P0 /
RT1×P1).

**Solvers** (`fe/core/multigrid.py`): direct SuperLU is the default;
`+gmres` selects Jacobi-preconditioned GMRES and `+mg` selects a p-multigrid
V-cycle on the nested p-levels, with direct fallback. Coarse operators are
leading principal submatrices (injection transfer); no mesh hierarchy is built.
`SolverOptions.from_options(options)` maps `+direct`/`+gmres`/`+mg`/`+mg_*`
and `+mxd` onto the solver object. `+mg_min_dof` (default 5000) keeps small
systems direct. `+mxd` on a direct path factors in single precision and
recovers double precision by iterative refinement (see below).

**Domain decomposition** (`+dd <n>`): `em_e_fw` supports non-overlapping
domain decomposition for the 3D curl-curl problem, with two solve modes and
an optional mixed-precision modifier (`fe/core/assemblers/em_e_fw_dd.py`):

- **Direct Schur substructuring** (`+gs` / `+jc`): `+dd <n>` partitions the
  tetrahedral mesh into *N* geometric slabs, splits the nonwave DOFs into
  per-subdomain interiors and shared interfaces, eliminates each subdomain's
  interior block with a SuperLU LU, forms the coupled port+interface Schur
  complement, solves it directly (or iteratively with `+gs`/`+jc` and direct
  fallback), and back-substitutes interiors.
  `solver_stats["method"] == "dd_schur"`.
- **Robin-preconditioned GMRES** (default; `+ddjc` / `+ddgs`): solves the
  *same* reduced operator with GMRES, preconditioned by block-Gauss-Seidel
  (default) or block-Jacobi sweeps (`M_JA = diag(A_port, A_1..A_N)`) over
  disjoint blocks. Each subdomain block is its exact diagonal block augmented
  with the first-order Robin transmission-condition term
  `-T_ii = +j*k0 <pi_t, pi_t>` on the interface (`alpha = -j*k0`). The
  stopping criterion is `epsilon = 1e-3` with a bounded iteration budget,
  unless an explicit iterative `solver` supplies its own tolerance and limits.
  `solver_stats` reports `method: "dd_krylov"`, `preconditioner`,
  `iterations`, `residual`, `converged`, `tol`, `n_dd`, `n_interface`,
  `n_interior`.
- **Mixed-precision direct** (`+mxd`): factor in single precision with
  SuperLU and recover double precision by iterative refinement.  Applies to
  the monolithic reduced-system direct solve (when `+dd` is absent) and to
  both DD paths — the Krylov block factorisations and the direct Schur
  interior blocks.  The SuperLU factors are `complex64`; refinement uses the
  double-precision residual (relative tolerance `1e-10`).  On MagicT
  (10 GHz) the monolithic direct solve went from 114.7 s to 63.9 s at order 2
  (accurate to `6e-14`) and 1.7 s to 1.2 s at order 1 (`7e-11`); DD direct
  Schur at order 1 was ~18% slower.  Peak memory is not necessarily lower
  because refinement keeps the double-precision matrix — measure.

With `n_dd == 1` (the default) both modes reduce to the same direct reduced
solve as plain `em_e_fw`. Port modal DOFs are never partitioned; PerfectE
Dirichlet DOFs are excluded from the partition. `+gs`/`+jc` select the direct
Schur path's interface relaxation (`dd_preconditioner`); `+ddjc`/`+ddgs`
select the Krylov path. Both modes match `em_e_fw` to solver tolerance, and
block-GS needs no more iterations than block-Jacobi on WR90. Block-Jacobi
(`+ddjc`) can stagnate on some order-2 port excitations; the default Krylov
budget is 30 restart cycles per right-hand side, after which the solve falls
back to the direct path.

**Mesh and model resolution** (`fe/paths.py`): `FE_ROOT` overrides the repo
root and `FE_DATA` the model directory. `model_path` accepts `.poly`, `.tet`
(CST), `.hfss` (an HFSS project directory), or a project directory; inside a
directory it searches recursively and takes the shallowest mesh, so CST exports
with the mesh under `Result/` still resolve. `list_models` includes such nested
project directories. `FE_TRIANGLE` / `FE_TETGEN_LIB` override native library
discovery.

**Mesh pipeline:** models live in `data/`; `#Formula` selects the formulation.
Triangle meshes 2D and writes an `.npz` cache next to the `.poly`; TetGen
meshes 3D on every solve run and is never cached by the drivers (matching the
ElectroSoft C++ software), but ``fe mesh`` writes a 3-D ``.npz`` cache for
TetGen-meshed models just as it does for 2D Triangle models.
Native mesher sources are git submodules under `dep/triangle` and
`dep/tetgen`. Running `./configure` / `make setup` auto-initializes them
and builds the shared libraries (`build/libtriangle.dylib`,
`build/libtetgen.dylib`); `triangle`/`tetgen`-marked tests skip without
them. `+poly_cmd` supplies only the variable middle of the mesher switch string:
the driver prefixes `p` and appends `AfeQ` (2D) or `AfeeQ` (3D), so
`+poly_cmd q34` yields Triangle's `pq34AfeQ`. With no switches given, TetGen's
default is `pqAeafeeQ`.

**Bundled modules** (independent of the FEM pipeline, AGPL-3.0 licensed, core
deps only): `mm` (modal matching), `po` (near-field → far-field Huygens/Kottler
transforms), `rfm` (Touchstone I/O, Vector Fitting, pole-residue macromodels,
passivity). Each has its own README and suite under `tests/`.

**`+matlab` mode:** `+matlab [DIR]` dumps the assembled system matrices
`A.mm` and `B.mm` in Matrix Market format instead of solving. Useful for
comparing against the frozen C++ binaries' output. Drivers skip solve and
post-processing when `options.matlab` is set.

## Repository conventions

- Angles in radians for numerical solvers; degrees for excitation helpers
  (relevant to `po`).
- Surface patches must be closed with outwardly directed normals for
  Huygens/Kottler integrals (`po`).
- `.poly` format: TetGen PLC sections plus custom trailing sections; `#Regions`
  (alias `#Solids`) materials match mesh region attributes by line order;
  `#Boundaries` carries the boundary label.
- Do not add per-package license copies — ElectroSoft and the bundled `mm`,
  `po`, `rfm` packages are licensed under AGPL-3.0 (root `LICENSE`).
- `docs/projects.md` still describes a `fe.projects` package that no longer
  exists in the tree; treat those references as stale.

## Testing

`pytest.ini` sets `testpaths = tests`, `pythonpath = .`, and markers `slow`,
`triangle`, `tetgen`, `regression`. Tests marked `triangle`/`tetgen` are
skipped unless the matching shared library is available (see
`tests/conftest.py`). Mesh caches (`*.npz`) and generated output are
gitignored. The suite currently collects ~730 tests.

## Python API

The `fe` package exposes a programmatic API in `fe.api` — import from there,
not from top-level `fe` (which only re-exports `constants`, `core`, `mesh`,
`post`):

```python
from fe.api import run, sweep, plan_run, dispatch, load_model, info, mesh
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