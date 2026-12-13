"""Find TEM mode of microstrip using ARPACK shift-invert at various shifts."""
from __future__ import annotations

import numpy as np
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

print(f"freq={freq:.2e} Hz, k0={k0:.4f}, kk={kk:.4e}", flush=True)
print(f"Expected TEM: lambda ≈ -kk·eps_eff ≈ {-kk*1.5:.0f} to {-kk*4.4:.0f}", flush=True)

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

# Build dense B_schur for ARPACK M matrix
Gf_dense = Gf.toarray()
D_dense = D.toarray()
B_schur = Tt2_fv.toarray() - Gf_dense @ splu_D.solve(Gf_dense.conj().T)

# Try different shifts
shifts = [
    ("default -kk*maxepsr*maxmur", -kk * maxepsr * maxmur),
    ("near -kk (TEM target)", -kk * 1.0),
    ("-kk*2", -kk * 2.0),
    ("-kk*3", -kk * 3.0),
    ("-kk*4.4", -kk * 4.4),
]

for shift_name, shift in shifts:
    print(f"\n{'='*70}", flush=True)
    print(f"Shift: {shift_name} = {shift:.2f}", flush=True)
    try:
        k_arpack = min(40, free_v.size - 1)
        theta = scipy.sparse.linalg.eigs(
            A_tt, k=k_arpack, M=B_schur, sigma=shift, which="LM", tol=1e-8,
            return_eigenvectors=False,
        )
        lam = np.asarray(theta, dtype=complex)
        kc2 = kk + lam

        # Sort by |kc²| ascending (TEM = kc² ≈ 0)
        order_idx = np.argsort(np.abs(np.real(kc2)))

        print(f"{'#':>3} {'lambda':>14} {'kc^2':>14} {'kc':>12} {'beta':>14} {'eps_eff':>10} {'prop?':>6}", flush=True)
        n_prop = 0
        for i in order_idx[:12]:
            lam_i = np.real(lam[i])
            kc2_i = np.real(kc2[i])
            beta2 = kk - kc2_i
            beta = np.sqrt(beta2) if beta2 > 0 else 0.0
            eps_eff = beta2 / kk if beta2 > 0 else 0.0
            prop = "YES" if beta2 > 0 else "no"
            if beta2 > 0:
                n_prop += 1
            print(f"{i:>3d} {lam_i:>14.1f} {kc2_i:>14.1f} "
                  f"{np.sqrt(max(kc2_i,0)):>12.1f} {beta:>14.1f} {eps_eff:>10.3f} {prop:>6}", flush=True)
        print(f"Propagating modes found: {n_prop}", flush=True)
    except Exception as e:
        print(f"ERROR: {e}", flush=True)
