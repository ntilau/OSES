"""Diagnostic: scipy eigs with sigma=shift-invert targeted at physical mode lam≈2.46e6."""
from __future__ import annotations

import time

import numpy as np
import scipy.sparse.linalg

from fe.api import plan_run
from fe.core.options import parse_argv
from fe.drivers import install
from fe.mesh.mesh2d import mesh_from_poly
from fe.core.assemblers.em_etz_fw_eig import (
    _assemble_blocks,
    _surface_impedance_matrix,
    _dirichlet_dofs,
    _dirichlet_node_dofs,
    _bc_type_map,
)
from fe.core.dof import vector_dof_count, scalar_dof_count
from fe.core.assemblers.port_pencil import _KC2_MIN_RATIO
from fe.constants import PI, C0
from scipy.sparse.linalg import splu

install()

freq = 5e9
k0 = 2.0 * PI * freq / C0
kk = k0 * k0
print(f"k0={k0:.6f}, kk={kk:.6f}, threshold={_KC2_MIN_RATIO*kk:.6f}", flush=True)

# Target: alpha ≈ 1567 → lam = kc2 - kk ≈ alpha^2 ≈ 2.46e6
TARGET_LAM = 2.46e6

for order in (2, 3, 4):
    print(f"\n{'='*60}", flush=True)
    print(f"ORDER p={order}", flush=True)
    print(f"{'='*60}", flush=True)

    options = parse_argv(
        ["microstrip", "+f", str(freq), "+poly", "+p", str(order)]
    )
    plan = plan_run("microstrip", options=options, command="eigen")
    mesh = mesh_from_poly(
        plan.model.path, options.poly_cmd or "", h_ord=options.h_ord
    )

    n_edges = vector_dof_count(mesh, order)
    n_nodes = scalar_dof_count(mesh, order)
    print(f"DOFs: edge={n_edges}, node={n_nodes}, total={n_edges + n_nodes}", flush=True)

    t0 = time.time()
    mesh.build_2d_edge_connectivity()
    St, Tt, Tt2, Sz, Tz, G, maxepsr, maxmur = _assemble_blocks(mesh, order)
    t1 = time.time()
    print(f"  assembly: {t1 - t0:.1f}s", flush=True)

    bc_types = _bc_type_map(mesh.boundaries)
    St = St + _surface_impedance_matrix(mesh, order, k0, bc_types)
    dirichlet = _dirichlet_dofs(mesh, order, bc_types)
    dirichlet_set = {int(d) for d in dirichlet}
    free_v = np.array(
        [i for i in range(n_edges) if i not in dirichlet_set], dtype=np.int64
    )
    dirichlet_nodes = _dirichlet_node_dofs(mesh, order, bc_types)
    dirichlet_node_set = {int(d) for d in dirichlet_nodes}
    free_s = np.array(
        [i for i in range(n_nodes) if i not in dirichlet_node_set], dtype=np.int64
    )
    numt = int(free_v.size)
    numz = int(free_s.size)

    St_fv = St[free_v][:, free_v].tocsr()
    Tt_fv = Tt[free_v][:, free_v].tocsr()
    Tt2_fv = Tt2[free_v][:, free_v].tocsr()
    A_tt = St_fv - kk * Tt_fv

    Sz_ss = Sz[free_s][:, free_s].tocsr()
    Tz_ss = Tz[free_s][:, free_s].tocsr()
    D = Sz_ss - kk * Tz_ss
    splu_D = splu(D.tocsc())
    Gf = G[free_v][:, free_s].tocsr()

    # --- scipy eigs with sigma=shift-invert ---
    for sigma in (TARGET_LAM, 0.0, 1.0e6):
        if abs(sigma) < 1e-10:
            continue
        t0 = time.time()
        try:
            n_modes = 10
            k = min(max(n_modes * 3, 20), numt - 1)
            theta, vectors = scipy.sparse.linalg.eigs(
                A_tt, k=k, M=Tt2_fv, sigma=sigma, which="LM", tol=1e-6,
                return_eigenvectors=True,
            )
            t1 = time.time()
            lam = np.asarray(theta, dtype=complex)
            kc2 = kk + lam
            n_phys = int(np.count_nonzero(np.real(kc2) > _KC2_MIN_RATIO * kk))
            print(f"  eigs(sigma={sigma:.3e}): {len(lam)} eigenvalues, {n_phys} physical, {t1-t0:.1f}s", flush=True)
            idx = np.argsort(np.abs(kc2 - TARGET_LAM))[:8]
            for i in idx:
                alpha = np.sqrt(np.real(kc2[i]) - kk) if np.real(kc2[i]) > kk else 0.0
                print(f"    lam={lam[i]:.6e}, kc2={kc2[i]:.6e}, alpha≈{alpha:.1f}, |kc2-target|={abs(kc2[i]-TARGET_LAM):.3e}", flush=True)
        except Exception as e:
            print(f"  eigs(sigma={sigma:.3e}) error: {e}", flush=True)

print("\nDone.", flush=True)
