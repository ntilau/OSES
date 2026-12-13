"""Try different ARPACK which parameters and verify TEM eigenvalue existence."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg

from fe.api import plan_run
from fe.core.options import parse_argv
from fe.drivers import install
from fe.mesh.mesh2d import mesh_from_poly
from fe.core.assemblers.em_etz_fw_eig import (
    _assemble_blocks, _dirichlet_dofs, _dirichlet_node_dofs, _bc_type_map
)
from fe.core.dof import vector_dof_count, scalar_dof_count
from fe.constants import PI, C0
from scipy.sparse.linalg import splu

install()

freq = 5e9
k0 = 2*np.pi*freq/C0
kk = k0*k0
order = 1

options = parse_argv(['microstrip', '+f', str(freq), '+poly', '+p', str(order)])
plan = plan_run('microstrip', options=options, command='eigen')
mesh = mesh_from_poly(plan.model.path, options.poly_cmd or '', h_ord=options.h_ord)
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

numt = len(free_v)
numz = len(free_s)

St_fv = St[free_v][:, free_v].tocsc()
Tt_fv = Tt[free_v][:, free_v].tocsc()
Tt2_fv = Tt2[free_v][:, free_v].tocsc()
A_tt = St_fv - kk*Tt_fv

Sz_ss = Sz[free_s][:, free_s].tocsc()
Tz_ss = Tz[free_s][:, free_s].tocsc()
D = Sz_ss - kk*Tz_ss
Gf = G[free_v][:, free_s].tocsc()
splu_D = splu(D.tocsc())

def b_schur_apply(x):
    return Tt2_fv @ x - Gf @ splu_D.solve(Gf.conj().T @ x)

# Build B_schur dense for SVD check
B_schur_dense = Tt2_fv.toarray() - Gf.toarray() @ splu_D.solve(Gf.toarray().conj().T)
A_tt_dense = A_tt.toarray()

print(f"numt={numt}, numz={numz}", flush=True)

# 1. Check if TEM lambda = -kk*eps_eff is an eigenvalue via SVD
print("\n=== SVD of (A_tt - lambda*B_schur) for candidate lambda values ===", flush=True)
for eps_eff in [1.5, 2.0, 2.5, 3.0, 3.5]:
    lam_cand = -kk * eps_eff
    M = A_tt_dense - lam_cand * B_schur_dense
    s = np.linalg.svd(M, compute_uv=False)
    print(f"  eps_eff={eps_eff}: lambda={lam_cand:.1f}, min_singular={s[-1]:.6e}")

# 2. Block-sparse ARPACK with which="SR"
print("\n=== Block-sparse ARPACK, which='SR', shift=-2*kk ===", flush=True)
shift = -2 * kk

A_block = A_tt - shift * Tt2_fv
top_right = -shift * Gf
bottom_left = Gf.conj().T

rows, cols, data = [], [], []
def _add_block(block, r_offset, c_offset):
    if block is None or block.nnz == 0:
        return
    b = block.tocoo()
    rows.append(b.row + r_offset); cols.append(b.col + c_offset); data.append(b.data)

_add_block(A_block, 0, 0)
_add_block(top_right, 0, numt)
_add_block(bottom_left, numt, 0)
_add_block(D, numt, numt)

M = sp.coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                  shape=(numt + numz, numt + numz), dtype=complex).tocsc()
lu = splu(M)

n = numt
k = min(max(6*6, 16), n - 1)
ncv = min(2*k + 1, n - 1)
rng = np.random.default_rng(0)
v0 = rng.standard_normal(n) + 1j*rng.standard_normal(n)
v0 = v0 / np.linalg.norm(v0)

def matvec(x):
    x = np.asarray(x, dtype=complex).reshape(n)
    b = np.zeros(numt + numz, dtype=complex)
    b[:n] = b_schur_apply(x)
    sol = lu.solve(b)
    return sol[:n].reshape(n)

operator = scipy.sparse.linalg.LinearOperator((n, n), matvec=matvec, dtype=complex)

for which in ["SR", "LR", "LI", "SI"]:
    try:
        theta, vectors = scipy.sparse.linalg.eigs(
            operator, k=min(10, n-1), which=which, ncv=ncv, tol=1e-8, v0=v0,
            return_eigenvectors=True)
        theta = np.asarray(theta, dtype=complex)
        lam = shift + 1.0 / theta
        kc2 = kk + lam
        n_prop = int(np.count_nonzero(np.real(kc2) < kk))
        n_tem = int(np.count_nonzero((np.real(kc2) > kk*(1-4.4)) & (np.real(kc2) < 0)))
        order_idx = np.argsort(np.real(kc2))
        print(f"\n  which='{which}': n_prop={n_prop}, n_tem={n_tem}")
        for i in order_idx[:6]:
            idx = order_idx[i]
            lam_i = np.real(lam[idx])
            kc2_i = np.real(kc2[idx])
            eps_eff = (kk - kc2_i) / kk
            print(f"    lambda={lam_i:14.1f} kc^2={kc2_i:14.1f} eps_eff={eps_eff:10.3f}")
    except Exception as e:
        print(f"  which='{which}': ERROR {e}")
