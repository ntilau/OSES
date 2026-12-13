"""Diagnostic: run microstrip PEC eigenanalysis at p=1,2 with ARPACK and dense."""
from __future__ import annotations

import time

import numpy as np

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
from fe.core.assemblers.port_pencil import (
    _port_eigenpairs_arpack,
    _port_eigenpairs_dense,
    postprocess_modes,
    _KC2_MIN_RATIO,
)
from fe.constants import PI, C0
from scipy.sparse.linalg import splu

install()

freq = 5e9
k0 = 2.0 * PI * freq / C0
kk = k0 * k0

for order in (1, 2):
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

    shift = -kk * maxepsr * maxmur
    print(f"  shift={shift:.6e}, numt={numt}, numz={numz}", flush=True)

    # --- ARPACK path ---
    t0 = time.time()
    try:
        result = _port_eigenpairs_arpack(A_tt, Tt2_fv, shift, 5, 0.0)
        t1 = time.time()
        if result is None:
            print(f"  ARPACK: None (no convergence) in {t1-t0:.1f}s", flush=True)
        else:
            lam_arp, vec_arp = result
            kc2_arp = kk + lam_arp
            n_phys = int(np.count_nonzero(np.real(kc2_arp) > _KC2_MIN_RATIO * kk))
            print(
                f"  ARPACK: {len(lam_arp)} eigenvalues, {n_phys} physical, {t1-t0:.1f}s",
                flush=True,
            )
            idx = np.argsort(np.real(kc2_arp))[:10]
            for i in idx:
                print(
                    f"    lam={lam_arp[i]:.6e}, kc2={kc2_arp[i]:.6e}, "
                    f"kc2/kk={kc2_arp[i]/kk:.6e}",
                    flush=True,
                )
    except Exception as e:
        print(f"  ARPACK error: {e}", flush=True)

    # --- Dense path ---
    t0 = time.time()
    try:
        lam_den, vec_den = _port_eigenpairs_dense(
            A_tt.toarray(), Tt2_fv.toarray()
        )
        t1 = time.time()
        kc2_den = kk + lam_den
        n_phys = int(np.count_nonzero(np.real(kc2_den) > _KC2_MIN_RATIO * kk))
        print(
            f"  Dense: {len(lam_den)} eigenvalues, {n_phys} physical, {t1-t0:.1f}s",
            flush=True,
        )
        idx = np.argsort(np.real(kc2_den))[:5]
        for i in idx:
            print(
                f"    lam={lam_den[i]:.6e}, kc2={kc2_den[i]:.6e}, "
                f"kc2/kk={kc2_den[i]/kk:.6e}",
                flush=True,
            )
    except Exception as e:
        print(f"  Dense error: {e}", flush=True)

print("\nDone.", flush=True)
