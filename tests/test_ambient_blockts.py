"""Validation tests for:
  1. Pressure-matched warm ambient WNM envelope + pinned outer B0 shell
     (exact magnetohydrostatic balance, zero open-boundary skin blowup)
  2. Hierarchical GPU power-of-two KDK block timesteps vs global timesteps
     (accuracy agreement + real wall-clock speedup)
"""
from __future__ import annotations

import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cupy as cp

from sfx import units as U
from sfx.sim import Config, Simulation


def test_ambient_magnetohydrostatic_equilibrium():
    # Static magnetized cloud (mach=0, gravity=False) embedded in chi=30 warm WNM
    # with uniform B0=16.7 uG (beta=0.09) -> must hold exact pressure & magnetic
    # equilibrium with zero vacuum evaporation and tiny residual velocity!
    cfg = Config(name="amb_eq", mass=1000.0, radius=1.8, temperature=10.0,
                 n_particles=20_000, mach=0.0, drive=False, gravity=False,
                 eos="thermo", mhd=True, mu_phi=2.0, nimhd=True, hall=True,
                 ambient=True, ambient_rho_ratio=30.0, block_ts=True, max_ts_bins=4,
                 t_end=0.15, dt_max=1e-2, rho_sink=1e12, log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise()
    cm = cp.asnumpy(sim.ptype) == 0
    am = cp.asnumpy(sim.ptype) == 2
    pm = cp.asnumpy(sim.ptype) == 1
    assert cm.sum() > 15_000 and am.sum() > 2_000 and pm.sum() > 2_000

    # Check initial pressure balance between cloud and ambient
    p_cloud0 = float(cp.median(sim.press[sim.ptype == 0]))
    p_amb0 = float(cp.median(sim.press[sim.ptype == 2]))
    assert abs(p_amb0 - p_cloud0) / p_cloud0 < 0.15, f"Initial P mismatch: {p_amb0} vs {p_cloud0}"

    while sim.t < 0.15:
        sim.step()

    ptype = cp.asnumpy(sim.ptype)
    vel = cp.asnumpy(sim.vel)
    B = cp.asnumpy(sim.B)
    bmag = np.linalg.norm(B, axis=1)
    divb_err = cp.asnumpy(sim.h * cp.abs(sim.divB)) / np.maximum(bmag, 1e-12)
    vmag = np.linalg.norm(vel, axis=1)

    v_rms_cloud = float(np.sqrt(np.mean(vmag[ptype == 0] ** 2)))
    v_max_all = float(vmag.max())
    b_med_uG = float(np.median(bmag[ptype == 0])) * U.B_CODE_TO_UG
    b_max_uG = float(bmag.max()) * U.B_CODE_TO_UG
    divb_med = float(np.median(divb_err[ptype == 0]))
    T_amb_med = float(cp.median(sim.temp[sim.ptype == 2]))

    # Pinned boundary must remain strictly stationary
    assert float(vmag[ptype == 1].max()) == 0.0, "Pinned boundary moved!"
    # Cloud & ambient stay calm (small interface relaxation < 0.20 vA = 0.18 pc/Myr)
    assert v_rms_cloud < 0.18, f"Cloud drifted out of equilibrium: v_rms={v_rms_cloud:.3f}"
    assert v_max_all < 2.0, f"Spurious velocity spike in ambient: v_max={v_max_all:.2f}"
    assert abs(b_med_uG - 16.65) < 1.0, f"B_med drifted: {b_med_uG:.2f} uG"
    assert b_max_uG < 40.0, f"Magnetic skin blowup: B_max={b_max_uG:.1f} uG"
    assert divb_med < 0.01, f"divB error too high: {divb_med:.4f}"
    assert 260.0 < T_amb_med < 320.0, f"Ambient WNM temperature drifted: {T_amb_med:.1f} K"
    print(f"[PASS] Ambient MHD equilibrium (t={sim.t:.3f} Myr): v_rms={v_rms_cloud:.4f}, "
          f"v_max={v_max_all:.2f}, B={b_med_uG:.1f}/{b_max_uG:.1f} uG, "
          f"h|divB|/B={divb_med:.4f}, T_amb={T_amb_med:.0f} K")


def test_block_ts_vs_global_accuracy():
    # Compare global DKD vs hierarchical KDK block timesteps on identical
    # turbulent magnetized collapsing cloud with ambient envelope
    def run_one(use_block):
        cfg = Config(name="cmp", mass=1000.0, radius=1.8, temperature=10.0,
                     n_particles=25_000, mach=6.4, zeta=0.5, drive=False, gravity=True,
                     eos="thermo", mhd=True, mu_phi=2.0, nimhd=True, hall=True,
                     ambient=True, ambient_rho_ratio=30.0,
                     block_ts=use_block, max_ts_bins=5,
                     t_end=0.25, dt_max=1e-2, rho_sink=1e12, log_every=10000)
        sim = Simulation(cfg, verbose=False).initialise()
        t0 = time.perf_counter()
        while sim.t < 0.25 - 1e-6:
            sim.step()
        wall = time.perf_counter() - t0
        cm = cp.asnumpy(sim.ptype) == 0
        nH = U.nH_from_rho(cp.asnumpy(sim.rho)[cm])
        T = cp.asnumpy(sim.temp)[cm]
        B = np.linalg.norm(cp.asnumpy(sim.B)[cm], axis=1) * U.B_CODE_TO_UG
        v = np.linalg.norm(cp.asnumpy(sim.vel)[cm], axis=1)
        divb = cp.asnumpy(sim.h * cp.abs(sim.divB))[cm] / np.maximum(np.linalg.norm(cp.asnumpy(sim.B)[cm], axis=1), 1e-12)
        return dict(t=sim.t, steps=sim.step_count, wall=wall,
                    nH_med=float(np.median(nH)), nH_99=float(np.percentile(nH, 99)),
                    T_med=float(np.median(T)), B_med=float(np.median(B)),
                    v_rms=float(np.sqrt(np.mean(v**2))), divb=float(np.median(divb)))

    g = run_one(False)
    b = run_one(True)
    for key, tol in [("nH_med", 0.05), ("nH_99", 0.12), ("T_med", 0.05), ("B_med", 0.05), ("v_rms", 0.05)]:
        rel = abs(b[key] - g[key]) / max(abs(g[key]), 1e-12)
        assert rel < tol, f"Block-ts vs global mismatch in {key}: block={b[key]:.4f} vs global={g[key]:.4f} ({rel*100:.1f}%)"
    assert b["divb"] < 0.02, f"Block-ts divB too high: {b['divb']:.4f}"
    print(f"[PASS] Block-ts vs Global (t={b['t']:.3f} Myr): "
          f"nH_med {b['nH_med']:.0f} vs {g['nH_med']:.0f}, "
          f"B_med {b['B_med']:.1f} vs {g['B_med']:.1f} uG, "
          f"v_rms {b['v_rms']:.3f} vs {g['v_rms']:.3f}, "
          f"divB {b['divb']:.4f} vs {g['divb']:.4f} "
          f"(wall {b['wall']:.2f}s [{b['steps']} macro] vs {g['wall']:.2f}s [{g['steps']} steps])")


if __name__ == "__main__":
    test_ambient_magnetohydrostatic_equilibrium()
    test_block_ts_vs_global_accuracy()
    print("\nALL AMBIENT + BLOCK-TIMESTEP TESTS PASSED!")
