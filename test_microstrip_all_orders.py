"""Run em_etz_fw_eig on microstrip at p=1,2,3,4 and report modes properly."""
from __future__ import annotations

import numpy as np

from fe.api import plan_run, dispatch
from fe.core.options import parse_argv
from fe.drivers import install

install()

for order in [1, 2, 3, 4]:
    print(f"\n{'='*60}")
    print(f"microstrip p={order} at 5 GHz")
    print(f"{'='*60}", flush=True)

    options = parse_argv(['microstrip', '+f', '5e9', '+poly', '+p', str(order)])
    plan = plan_run('microstrip', options=options, command='eigen')

    try:
        result = dispatch(plan)
        for system in result.systems:
            print(f"Solver: {system.solver}", flush=True)
            print(f"n_modes: {system.n_modes}", flush=True)
            print(f"mode_beta: {system.mode_beta}", flush=True)
            print(f"beta: {system.beta}", flush=True)
            print(f"alpha: {system.alpha}", flush=True)
            print(f"kc: {system.kc}", flush=True)
            print(f"propagating: {system.propagating}", flush=True)
            if system.solver_stats:
                print(f"solver_stats keys: {list(system.solver_stats.keys())}", flush=True)
                for k, v in system.solver_stats.items():
                    if k != "per_level":
                        print(f"  {k}: {v}", flush=True)
    except Exception as e:
        print(f"ERROR: {type(e).__name__}: {e}", flush=True)
        import traceback
        traceback.print_exc()
