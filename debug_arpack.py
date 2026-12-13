"""Debug ARPACK shift-invert for microstrip p=1."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg

from fe.api import plan_run
from fe.core.options import parse_argv
from fe.drivers import install
from fe.mesh.mesh2d import mesh_from_poly
from fe.core.assemblers.em_etz_fw_eig import (
    _assemble_blocks,
    _dirichlet_dofs,
    _dirichlet_node_dofs,
    _bc_type_map,
)
from fe.core.dof import vector_dof_count, scalar_dof_count
from fe.constants import PI, C0
from scipy.sparse.linalg import splu

install()

freq = 5e9
k0 = 2.0 * PI * freq / C0
kk = k0 * k0
order = 1
shift = -kk * 4.4  # default shift

print(f"freq={freq:.2e} Hz, k0={k0:.4f}, kk={kk:.4e}", flush=True)
print(f"shift={shift:.2f}", flush=True)

options = parse_argv(["microstrip", "+f", str(freq), "+poly", "+p", str(order)])
plan = plan_run("microstrip", options=options, command="eigen")
mesh = mesh_from_poly(plan.model.path, options.poly_cmd or "", h_ord=options.h_ord)

n_edges = vector_dof_count(mesh, order)
n_nodes = scalar_dof_count(mesh, order)
mesh.build_2d_edge_connectivity()
St, Tt, Tt2, Sz, Tz, G, maxepsr, maxmur = _assemble_blocks(mesh, order)

bc_types = _bc_type_map(mesh.boundaries)
dirichlet = _dirichlet_dofs(mesh, order, bc_types)
dirichlet_set = {int(d) for d in dirichlet}
free_v = np.array([i for i in range(n_edges) if i not in dirichlet_set], dtype=np.int64)
dirichlet_nodes = _dirichlet_node_dofs(mesh, order, bc_types)
dirichlet_node_set = {int(d) for d in dirichlet_nodes}
free_s = np.array([i for i in range(n_nodes) if i not in dirichlet_node_set], dtype=np.int64)

St_fv = St[free_v][:, free_v].tocsc()
Tt_fv = Tt[free_v][:, free_v].tocsc()
Tt2_fv = Tt2[free_v][:, free_v].tocsc()
A_tt = St_fv - kk * Tt_fv

Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk * Tz_ss
splu_D = splu(D.tocsc())
Gf = G[free_v][:, free_s].tocsc()

Gf_dense = Gf.toarray()
D_dense = D.toarray()
B_schur = Tt2_fv.toarray() - Gf_dense @ splu_D.solve(Gf_dense.conj().T)

n = A_tt.shape[0]
k_arpack = min(max(5 * 6, 16), n - 1)
print(f"n={n}, k_arpack={k_arpack}", flush=True)

# Method 1: scipy built-in shift-invert eigs
print("\n=== Method 1: scipy.sparse.linalg.eigs with M=B, sigma=shift ===", flush=True)
try:
    theta = scipy.sparse.linalg.eigs(
        A_tt, k=k_arpack, M=B_schur, sigma=shift, which="LM", tol=1e-8,
        return_eigenvectors=False,
    )
    lam = np.asarray(theta, dtype=complex)
    kc2 = kk + lam
    physical = np.real(kc2) < kk
    print(f"Physical (kc^2 < kk): {np.count_nonzero(physical)} / {len(lam)}")
    order_idx = np.argsort(np.abs(np.real(kc2)))
    for i in order_idx[:8]:
        kc2_i = np.real(kc2[i])
        lam_i = np.real(lam[i])
        beta2 = kk - kc2_i
        beta = np.sqrt(beta2) if beta2 > 0 else 0.0
        eps_eff = beta2 / kk if beta2 > 0 else 0.0
        print(f"  lambda={lam_i:12.1f} kc^2={kc2_i:12.1f} beta={beta:10.1f} eps_eff={eps_eff:.3f} prop={'YES' if beta2 > 0 else 'no'}")
except Exception as e:
    print(f"ERROR: {e}", flush=True)

# Method 2: custom shift-invert operator (as in _port_eigenpairs_arpack)
print("\n=== Method 2: custom shift-invert operator ===", flush=True)
try:
    A_tt_csc = A_tt.tocsc()
    B_schur_csc = sp.csc_matrix(B_schur)
    A_s = (A_tt_csc / shift - B_schur_csc).tocsc()
    lu = splu(A_s)

    def matvec(x):
        x = np.asarray(x, dtype=complex).reshape(n)
        y = np.asarray(B_schur_csc @ x, dtype=complex).reshape(n) / shift
        return lu.solve(y)

    operator = scipy.sparse.linalg.LinearOperator(
        (n, n), matvec=matvec, dtype=complex
    )
    rng = np.random.default_rng(0)
    v0 = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    v0 = v0 / np.linalg.norm(v0)
    k = min(max(5 * 6, 16), n - 1)
    ncv = min(2 * k + 1, n - 1)
    theta, vectors = scipy.sparse.linalg.eigs(
        operator, k=k, which="LM", ncv=ncv, tol=1e-8, v0=v0,
        return_eigenvectors=True,
    )
    lam = shift + 1.0 / theta
    kc2 = kk + lam
    physical = np.real(kc2) < kk
    print(f"Physical (kc^2 < kk): {np.count_nonzero(physical)} / {len(lam)}")
    order_idx = np.argsort(np.abs(np.real(kc2)))
    for i in order_idx[:8]:
        kc2_i = np.real(kc2[i])
        lam_i = np.real(lam[i])
        beta2 = kk - kc2_i
        beta = np.sqrt(beta2) if beta2 > 0 else 0.0
        eps_eff = beta2 / kk if beta2 > 0 else 0.0
        print(f"  lambda={lam_i:12.1f} kc^2={kc2_i:12.1f} beta={beta:10.1f} eps_eff={eps_eff:.3f} prop={'YES' if beta2 > 0 else 'no'}")
except Exception as e:
    print(f"ERROR: {e}", flush=True)
    import traceback
    traceback.print_exc()
