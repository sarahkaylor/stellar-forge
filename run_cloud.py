#!/usr/bin/env python
"""Run a star-formation simulation of a turbulent molecular cloud.

Examples
--------
    python run_cloud.py --n 500000 --tend 3.0            # production
    python run_cloud.py --n 200000 --tend 0.4 --name smoke
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time

import numpy as np
import cupy as cp

from sfx.sim import Simulation, Config
from sfx import units as U


def _auto_levels(n: int) -> int:
    if n < 400_000:
        return 11
    if n < 1_500_000:
        return 12
    if n < 6_000_000:
        return 14
    return 15


def build_config(a) -> Config:
    levels = a.levels if a.levels is not None else _auto_levels(a.n)
    return Config(
        name=a.name, mass=a.mass, radius=a.radius, temperature=a.temperature,
        n_particles=a.n, mach=a.mach, zeta=a.zeta, drive=not a.no_drive,
        kmin=1.0, kmax=3.0, seed=a.seed, theta=0.5, levels=levels,
        ntgt=a.ntgt, cfl=a.cfl, cgrav=0.25, rho_sink=a.rho_sink,
        racc_factor=a.racc, h_min=2e-4, jeans_resolve=a.jeans,
        sink_bound=not a.no_sink_bound, sink_min_mass=a.sink_min_mass,
        rad_feedback=not a.no_rad_feedback, rad_pressure=not a.no_rad_feedback,
        outflows=not a.no_outflows, outflow_fkep=a.outflow_fkep,
        hii_feedback=not a.no_hii, winds=not a.no_winds,
        mhd=not a.no_mhd, mu_phi=a.mu_phi, b0_uG=a.b0_ug,
        nimhd=not a.no_nimhd, hall=not a.no_hall,
        ambient=not a.no_ambient, ambient_rho_ratio=a.ambient_ratio,
        block_ts=not a.no_block_ts, max_ts_bins=a.max_bins,
        t_end=a.tend, dt_max=a.dtmax, n_snap=a.nsnap,
        outdir=os.path.join(a.outdir, a.name), log_every=a.log_every,
        taper=a.taper, eos=a.eos,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="cloud")
    ap.add_argument("--mass", type=float, default=1000.0)
    ap.add_argument("--radius", type=float, default=1.8)
    ap.add_argument("--temperature", type=float, default=10.0)
    ap.add_argument("--n", type=int, default=500_000)
    ap.add_argument("--mach", type=float, default=6.4)
    ap.add_argument("--zeta", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--tend", type=float, default=3.0)
    ap.add_argument("--dtmax", type=float, default=1.0e-2)
    ap.add_argument("--levels", type=int, default=None,
                    help="octree depth (1..18; auto-selected from --n if omitted)")
    ap.add_argument("--ntgt", type=float, default=64.0)
    ap.add_argument("--cfl", type=float, default=0.25)
    ap.add_argument("--rho-sink", dest="rho_sink", type=float, default=1.0e5)
    ap.add_argument("--racc", type=float, default=3.0)
    ap.add_argument("--jeans", type=float, default=4.0)
    ap.add_argument("--sink-min-mass", dest="sink_min_mass", type=float, default=0.01)
    ap.add_argument("--no-sink-bound", action="store_true",
                    help="disable Federrath+ (2010) bound-state & converging-flow sink check")
    ap.add_argument("--no-rad-feedback", action="store_true",
                    help="disable protostellar radiative heating and dust radiation pressure")
    ap.add_argument("--no-outflows", action="store_true",
                    help="disable bipolar protostellar jets/outflows")
    ap.add_argument("--outflow-fkep", dest="outflow_fkep", type=float, default=0.08,
                    help="outflow momentum coupling f_w*(v_w/v_Kep) (default 0.08)")
    ap.add_argument("--no-mhd", action="store_true",
                    help="disable 3-D ideal/non-ideal SPMHD (run pure hydro)")
    ap.add_argument("--mu-phi", dest="mu_phi", type=float, default=2.0,
                    help="initial mass-to-flux ratio in critical units (default 2.0)")
    ap.add_argument("--b0-ug", dest="b0_ug", type=float, default=None,
                    help="explicit uniform B0 in microgauss (overrides --mu-phi)")
    ap.add_argument("--no-nimhd", action="store_true",
                    help="disable ambipolar diffusion + Ohmic + Hall (ideal MHD only)")
    ap.add_argument("--no-hall", action="store_true",
                    help="disable Hall effect (keep ambipolar diffusion + Ohmic)")
    ap.add_argument("--no-hii", action="store_true",
                    help="disable 48-ray EUV photoionization (H II regions)")
    ap.add_argument("--no-winds", action="store_true",
                    help="disable line-driven OB stellar winds")
    ap.add_argument("--no-ambient", action="store_true",
                    help="disable pressure-matched warm WNM ambient envelope (open vacuum)")
    ap.add_argument("--ambient-ratio", dest="ambient_ratio", type=float, default=30.0,
                    help="cloud-to-ambient density/temperature ratio (default 30)")
    ap.add_argument("--no-block-ts", action="store_true",
                    help="disable hierarchical GPU block timesteps (use global step)")
    ap.add_argument("--max-bins", dest="max_bins", type=int, default=6,
                    help="max power-of-two block timestep levels (default 6 -> 32x)")
    ap.add_argument("--taper", type=float, default=0.92)
    ap.add_argument("--nsnap", type=int, default=400)
    ap.add_argument("--log-every", dest="log_every", type=int, default=25)
    ap.add_argument("--outdir", default="runs")
    ap.add_argument("--eos", default="thermo",
                    choices=["isothermal", "barotropic", "adiabatic", "thermo"])
    ap.add_argument("--no-drive", action="store_true")
    ap.add_argument("--resume", default=None)
    a = ap.parse_args()

    cfg = build_config(a)
    os.makedirs(cfg.outdir, exist_ok=True)
    with open(os.path.join(cfg.outdir, "config.json"), "w") as f:
        json.dump(cfg.to_dict(), f, indent=2)

    sim = Simulation(cfg, verbose=True)
    if a.resume:
        sim.initialise(pos=np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], dtype=np.float32))
        sim.load_checkpoint(a.resume)
        print(f"[resume] t={sim.t:.4f} Myr step={sim.step_count} N={int((sim.ptype==0).sum()):,} ns={len(sim.sinks)}")
    else:
        sim.initialise()

    # Defer SIGINT/SIGTERM to step boundaries so checkpoints & snapshots are
    # never written mid-step (halfway through sink spawning/compaction).
    stop_flag = {"stop": False}
    def _handle_stop(signum, frame):
        if not stop_flag["stop"]:
            print("\ninterrupt requested -> finishing current step before checkpointing")
            stop_flag["stop"] = True
        else:
            raise KeyboardInterrupt
    signal.signal(signal.SIGINT, _handle_stop)
    signal.signal(signal.SIGTERM, _handle_stop)

    snap_times = np.linspace(0.0, cfg.t_end, cfg.n_snap + 1)[1:]
    next_snap = int(np.searchsorted(snap_times, sim.t + 1e-6))
    ckpt_every = 50 if cfg.block_ts else (250 if sim.pos.shape[0] >= 2_000_000 else 500)
    t_start = time.time()
    try:
        while sim.t < cfg.t_end and not stop_flag["stop"]:
            sim.step()
            if next_snap < len(snap_times) and sim.t >= snap_times[next_snap]:
                sim.snapshot()
                next_snap += 1
            if sim.step_count % ckpt_every == 0:
                sim.save_checkpoint(os.path.join(cfg.outdir, "checkpoint.npy"))
                with open(os.path.join(cfg.outdir, "history.json"), "w") as f:
                    json.dump(sim.history, f, default=float)
                print(f"  [ckpt] t={sim.t:.4f}  wall={sim.wall:.0f}s")
    except KeyboardInterrupt:
        print("interrupted -> checkpointing")
    sim.save_checkpoint(os.path.join(cfg.outdir, "checkpoint.npy"))
    sim.snapshot(tag=99999)
    with open(os.path.join(cfg.outdir, "history.json"), "w") as f:
        json.dump(sim.history, f, default=float)
    print(f"[done] t={sim.t:.3f} Myr  steps={sim.step_count}  "
          f"wall={time.time()-t_start:.0f}s  sinks={len(sim.sinks)}  "
          f"M_sink={float(sim.sinks.mass.sum()) if len(sim.sinks) else 0:.1f} Msun")


if __name__ == "__main__":
    main()
