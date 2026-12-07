# todo.md — Domain decomposition (`+dd`)

## Goal

Implement two solve modes for `+dd N` on `em_e_fw`:

1. **Robin-preconditioned GMRES (default)** — GMRES on the exact reduced
   operator, preconditioned by block-Jacobi or block-Gauss-Seidel sweeps over
   subdomain blocks regularised with first-order Robin transmission conditions
   (`alpha = -j*k0`), stopping at `epsilon = 1e-3` unless overridden.
2. **Direct Schur substructuring** — eliminate subdomain interiors through
   local Schur complements, solve the coupled port+interface system directly,
   and back-substitute; exact to solver tolerance. Selected via `+gs`/`+jc`.

## Design notes

| Element | Choice |
|---|---|
| Splitting | Non-overlapping geometric slabs of the tetrahedral mesh; conforming interfaces. |
| Interface condition | First-order Robin transmission condition with `alpha = -j*k0`; no auxiliary interface fields. |
| Subdomain block | Exact diagonal block of the conforming operator plus `-T_ii = +j*k0 <pi_t, pi_t>` on interface faces. |
| Preconditioners | Block-Jacobi `M_JA = diag(A_port, A_1..A_N)`; block-Gauss-Seidel forward sweep. |
| Krylov | Right-preconditioned GMRES via `solve_linear_system`, default `tol = 1e-3`, direct fallback. |
| Correctness | Robin terms live only in the preconditioner; the operator is the exact conforming system. |

## Status

- [x] Robin interface term (`_assemble_robin_term`).
- [x] Block-Jacobi / block-GS preconditioner (`LinearOperator`) and
      `_solve_dd_krylov`.
- [x] CLI flags `+ddjc` (block-Jacobi) / `+ddgs` (block-GS); `+gs`/`+jc` keep
      their Schur-relaxation meaning.
- [x] Robin preconditioned GMRES is the default; direct Schur remains
      selectable.
- [x] `solver_stats` reports `method` (`dd_krylov` / `dd_schur`),
      `preconditioner`, `iterations`, `residual`, `converged`, `tol`, `n_dd`,
      `n_interface`, `n_interior`.
- [x] WR90 order-1 tests: Krylov matches `em_e_fw` at tol 1e-8; block-GS needs
      no more iterations than block-Jacobi; default tolerance is 1e-3.
- [x] `n_dd == 1` and the incident-wave branch unchanged.

## Remaining work / open issues

- Order-2 Krylov is impractically slow with dense SuperLU factorization of the
  large subdomain blocks; only order-1 Krylov is covered by tests. Order-2
  coverage is via the direct Schur path.
- Update the Schur-specific tests to pass `preconditioner="direct"` / `"gs"`
  now that Robin is the default.
- Run the full test suite and `ruff check fe tools tests mm po rfm setup.py`.

## Files

- `fe/core/assemblers/em_e_fw_dd.py` — DD core (Robin blocks, preconditioner,
  Krylov driver, Schur path).
- `tests/test_em_e_fw_dd.py` — DD tests.
- `fe/core/options.py` — CLI flags.
- `fe/drivers.py` — `run_em_e_fw` passes `n_dd`/`preconditioner`.
- `CLAUDE.md` — documentation.
