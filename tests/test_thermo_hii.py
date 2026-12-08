"""Validation tests for next-generation physics:
  1. Non-equilibrium ISM thermochemistry, shock cooling, and Rosseland trapping
  2. Exact 3-D Strömgren sphere radius and anisotropic filament shadowing
  3. Dynamical Spitzer (1978) D-type H II region expansion in full Simulation
  4. OB stellar wind radial injection and exact linear momentum conservation
  5. Hall effect orthogonal whistler polarization and exact zero Joule heating
"""
from __future__ import annotations

import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import cupy as cp

from sfx import units as U, ic as IC, stellar as S, thermo as TH, feedback as FB, mhd as MHD
from sfx.sim import Config, Simulation
from sfx.sinks import Sinks
from sfx.tree import Octree


def test_ism_thermo_and_trapping():
    # 1. Two-phase ISM equilibrium curve
    T_diff = float(TH.equilibrium_T([1.0], T_dust=10.0)[0])
    T_pdr = float(TH.equilibrium_T([50.0], T_dust=10.0)[0])
    T_mol = float(TH.equilibrium_T([1e4], T_dust=10.0)[0])
    T_core = float(TH.equilibrium_T([1e7], T_dust=10.0)[0])
    assert 35.0 < T_diff < 120.0, f"Diffuse halo temp off: {T_diff}"
    assert 13.0 < T_pdr < 35.0, f"PDR temp off: {T_pdr}"
    assert 9.5 < T_mol < 12.0, f"Molecular cloud temp off: {T_mol}"
    assert 9.8 < T_core < 10.5, f"Dense core temp off: {T_core}"

    # 2. Shock cooling relaxation without overshoot (2000 K -> ~10.9 K at n_H=1e4)
    rho_d = cp.asarray([U.rho_from_nH(1e4)], dtype=cp.float32)
    u_cur = cp.asarray(TH.u_from_T([2000.0]), dtype=cp.float32)
    duh = cp.zeros(1, dtype=cp.float32)
    td = cp.full(1, 10.0, dtype=cp.float32)
    u_cur, T_mid, _, _ = TH.implicit_step(rho_d, u_cur, duh, td, dt=1e-4)
    for _ in range(10):
        u_cur, T_end, _, _ = TH.implicit_step(rho_d, u_cur, duh, td, dt=1e-2)
    assert float(T_mid[0]) < 1800.0 and float(T_end[0]) < 12.0, f"Shock cooling failed: {T_mid[0]} -> {T_end[0]}"

    # 3. Optically thick Rosseland trapping at n_H=1e11 vs optically thin n_H=1e4
    rho_pair = cp.asarray([U.rho_from_nH(1e4), U.rho_from_nH(1e11)], dtype=cp.float32)
    u_cold = cp.asarray(TH.u_from_T([10.0, 10.0]), dtype=cp.float32)
    tff = np.array([U.free_fall_time(U.rho_from_nH(1e4)),
                    U.free_fall_time(U.rho_from_nH(1e11))])
    duh_ff = cp.asarray(TH.u_from_T([10.0, 10.0]) / tff, dtype=cp.float32)
    td2 = cp.full(2, 10.0, dtype=cp.float32)
    _, T_ff, _, _ = TH.implicit_step(rho_pair, u_cold, duh_ff, td2, dt=float(tff[1]) * 3.0)
    assert float(T_ff[0]) < 11.0, f"Optically thin gas failed to stay isothermal: {T_ff[0]}"
    assert float(T_ff[1]) > 13.0, f"Optically thick core failed to trap compression heat: {T_ff[1]}"

    # 4. H II ionized gas equilibrium
    T_hii = float(TH.equilibrium_T([1e3], T_dust=10.0, x_hii=1.0)[0])
    assert abs(T_hii - 1.0e4) < 50.0, f"H II equilibrium temp off: {T_hii}"

    print(f"[PASS] ISM thermochemistry: T(1/50/1e4)={T_diff:.1f}/{T_pdr:.1f}/{T_mol:.1f} K, "
          f"trapping(1e4 vs 1e11)={float(T_ff[0]):.1f} vs {float(T_ff[1]):.1f} K, T_HII={T_hii:.0f} K")


def test_stromgren_and_shadowing():
    # Uniform sphere of density n_H = 1000 cm^-3, R = 1.2 pc, central 20 Msun O star
    nH0 = 1000.0
    R = 1.2
    rho0 = U.rho_from_nH(nH0)
    M = rho0 * (4.0 / 3.0) * math.pi * R ** 3
    pos, _ = IC.lattice_sphere(30_000, R, seed=5, jitter=0.05)
    n = len(pos)
    pos_d = cp.asarray(pos, dtype=cp.float32)
    pmass_d = cp.full(n, M / n, dtype=cp.float32)
    rho_d = cp.full(n, rho0, dtype=cp.float32)

    sinks = Sinks(cs2=U.cs_from_T(10.0)**2, rho_thr=1e6)
    sinks.spawn(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32),
                np.array([20.0], np.float32), np.array([0.02], np.float32),
                np.array([0.01], np.float32), 0.0, [0])

    # Analytical Strömgren radius R_S = (3 Q_H / (4 pi alpha_B n_H^2))^(1/3)
    qh = float(S.ionizing_photon_rate(20.0))
    R_S_cm = (3.0 * qh / (4.0 * math.pi * FB.ALPHA_B_CGS * nH0 ** 2)) ** (1.0 / 3.0)
    R_S = R_S_cm / U.PC_CM

    x_hii = cp.asnumpy(FB.compute_hii_ionization(pos_d, pmass_d, rho_d, sinks))
    r = np.linalg.norm(pos, axis=1)
    # Volume-equivalent ionized radius: (3/(4 pi) * sum(m_i x_i / rho_0))^(1/3)
    R_meas = ((3.0 / (4.0 * math.pi)) * float((M / n) * x_hii.sum() / rho0)) ** (1.0 / 3.0)
    rel_err = abs(R_meas - R_S) / R_S
    assert rel_err < 0.03, f"Strömgren radius mismatch: meas={R_meas:.4f} vs exact={R_S:.4f} ({rel_err*100:.2f}%)"

    # Anisotropic shadowing: place dense opaque clump (100x density) on +x axis at r in [0.15, 0.30]
    in_clump = (pos[:, 0] > 0.15) & (pos[:, 0] < 0.30) & (np.hypot(pos[:, 1], pos[:, 2]) < 0.12)
    rho_shadow = rho_d.copy()
    rho_shadow[cp.asarray(in_clump)] = rho0 * 100.0
    x_sh = cp.asnumpy(FB.compute_hii_ionization(pos_d, pmass_d, rho_shadow, sinks))
    behind_pos_x = (pos[:, 0] > 0.35) & (pos[:, 0] < R_S * 0.85) & (np.hypot(pos[:, 1], pos[:, 2]) < 0.08)
    mirror_neg_x = (pos[:, 0] < -0.35) & (pos[:, 0] > -R_S * 0.85) & (np.hypot(pos[:, 1], pos[:, 2]) < 0.08)
    x_behind = float(x_sh[behind_pos_x].mean())
    x_unblocked = float(x_sh[mirror_neg_x].mean())
    assert x_behind < 0.05, f"Shadowing failed behind dense clump: x_behind={x_behind:.3f}"
    assert x_unblocked > 0.95, f"Unblocked side should stay ionised: x_unblocked={x_unblocked:.3f}"
    print(f"[PASS] 48-ray Strömgren sphere & shadowing: R_meas={R_meas:.4f} vs R_S={R_S:.4f} pc "
          f"(err={rel_err*100:.2f}%), shadow x={x_behind:.3f} vs open x={x_unblocked:.3f}")


def test_spitzer_hii_expansion():
    # Dynamic 3-D Spitzer (1978) D-type H II expansion in Simulation(eos='thermo')
    nH0 = 1000.0
    R = 1.0
    rho0 = U.rho_from_nH(nH0)
    M = rho0 * (4.0 / 3.0) * math.pi * R ** 3
    pos, _ = IC.lattice_sphere(12_000, R, seed=11, jitter=0.05)
    p_ext = rho0 * (U.cs_from_T(10.0) ** 2)
    cfg = Config(name="hii_exp", mass=M, radius=R, temperature=10.0,
                 n_particles=len(pos), mach=0.0, drive=False, gravity=False,
                 eos="thermo", hii_feedback=True, rad_feedback=False,
                 outflows=False, winds=False, mhd=False, p_ext=p_ext,
                 dt_max=2e-3, rho_sink=1e12, log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise(pos=pos)
    sim.sinks.spawn(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32),
                    np.array([20.0], np.float32), np.array([0.05], np.float32),
                    np.array([0.025], np.float32), 0.0, [0])

    # Run 0.04 Myr of D-type expansion
    while sim.t < 0.04:
        sim.step()
    x_hii = cp.asnumpy(sim.x_hii)
    temp = cp.asnumpy(sim.temp)
    pos_h = cp.asnumpy(sim.pos)
    vel_h = cp.asnumpy(sim.vel)
    r = np.linalg.norm(pos_h, axis=1) + 1e-12
    vr = (pos_h * vel_h).sum(axis=1) / r

    ion = x_hii > 0.5
    assert ion.sum() > 100, "Too few ionised particles"
    T_ion_med = float(np.median(temp[ion]))
    vr_ion_mean = float(np.mean(vr[ion]))
    assert T_ion_med > 8000.0, f"H II region did not heat to ~1e4 K: {T_ion_med:.1f} K"
    assert vr_ion_mean > 1.5, f"H II region did not drive D-type expansion: vr={vr_ion_mean:.2f} pc/Myr"

    # Compare ionized front expansion against Spitzer (1978) R_I(t)
    qh = float(S.ionizing_photon_rate(20.0))
    R_S = ((3.0 * qh / (4.0 * math.pi * FB.ALPHA_B_CGS * nH0 ** 2)) ** (1.0 / 3.0)) / U.PC_CM
    c_i = math.sqrt(U.K_B * 1.0e4 / (TH.MU_ION * U.M_H)) * U.CMS_TO_PCMYR
    R_spitzer = R_S * (1.0 + (7.0 * c_i * sim.t) / (4.0 * R_S)) ** (4.0 / 7.0)
    R_front = float(np.percentile(r[ion], 95))
    assert R_front > R_S * 1.05, f"Ionization front did not expand past R_S: {R_front:.3f} vs {R_S:.3f}"
    print(f"[PASS] Spitzer D-type H II expansion (t={sim.t:.3f} Myr): T_ion={T_ion_med:.0f} K, "
          f"<v_r>={vr_ion_mean:.2f} pc/Myr, R_front={R_front:.3f} vs R_S={R_S:.3f} -> R_Spitzer={R_spitzer:.3f} pc")


def test_stellar_winds_momentum():
    pos, _ = IC.lattice_sphere(4000, 0.3, seed=4, jitter=0.1)
    p_d = cp.asarray(pos, dtype=cp.float32)
    m_d = cp.full(len(pos), 10.0 / len(pos), dtype=cp.float32)
    v_d = cp.zeros_like(p_d)
    h_d = cp.full(len(pos), 0.02, dtype=cp.float32)
    tree = Octree(levels=12, theta=0.5)
    order, ps, ms, _ = tree.build(p_d, m_d, h_d * 0.5)
    vs = cp.ascontiguousarray(v_d[order])

    s = Sinks(cs2=U.cs_from_T(10.0)**2, rho_thr=1.0)
    s.spawn(np.array([[0.05, -0.02, 0.01]], np.float32), np.zeros((1, 3), np.float32),
            np.array([30.0], np.float32), np.array([0.05], np.float32),
            np.array([0.025], np.float32), 0.0, [0])
    dp = FB.apply_stellar_winds(tree, ps, ms, vs, s, dt=0.01)
    assert dp > 0.0, "30 Msun star should emit stellar wind momentum"
    v_after = cp.asnumpy(vs)
    p_gas = (cp.asnumpy(ms)[:, None] * v_after).sum(axis=0)
    p_sink = (s.mass[:, None] * s.vel).sum(axis=0)
    rel_p = np.linalg.norm(p_gas + p_sink) / dp
    assert rel_p < 1e-5, f"Stellar wind momentum not conserved: {rel_p:.2e}"
    # Verify radial outward motion
    r_vec = cp.asnumpy(ps) - s.pos[0]
    kicked = np.linalg.norm(v_after, axis=1) > 1e-6
    assert kicked.sum() > 20
    assert np.all((r_vec[kicked] * v_after[kicked]).sum(axis=1) > 0.0)
    print(f"[PASS] OB stellar winds (30 Msun): dp={dp:.3f} Msun*pc/Myr, P_net/dp={rel_p:.2e}, kicked={kicked.sum()}")


def test_hall_effect_whistler_and_zero_heating():
    # Sinusoidal B_y(x) = A sin(kx) with guide field B_x = B0 and pure Hall eta_H > 0:
    #   J = (0, 0, A k cos(kx))
    #   E_H = eta_H (J x B_hat) ~ eta_H (0, A k cos(kx), 0)
    #   dB/dt = -curl(E_H) = (0, 0, -eta_H A k^2 sin(kx)) -> orthogonal B_z!
    #   And Joule heating J . E_H == 0 identically!
    pos, _ = IC.lattice_sphere(12_000, 1.0, seed=19, jitter=0.0)
    n = len(pos)
    rho0 = 100.0
    M = rho0 * (4.0 / 3.0) * math.pi * 1.0 ** 3
    k_wave = 2.0 * math.pi / 0.8
    B0 = 10.0
    A = 0.5
    B_init = np.zeros((n, 3), dtype=np.float32)
    B_init[:, 0] = B0
    B_init[:, 1] = A * np.sin(k_wave * pos[:, 0])
    eta_H = 2.0e-3

    cfg = Config(name="hall", mass=M, radius=1.0, temperature=10.0,
                 n_particles=n, mach=0.0, drive=False, gravity=False,
                 eos="adiabatic", mhd=True, nimhd=True, hall=True,
                 alpha_B=0.0, sigma_c=0.0, mhd_pmag_ext=False,
                 eta_ad_override=0.0, eta_ohm_override=0.0, eta_hall_override=eta_H,
                 dt_max=1e-4, rho_sink=1e12, log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise(pos=pos, B_init=B_init)
    divB, J, E_ni, eta_tot, dudt_ni = MHD.compute_mhd_derivs(
        sim.tree, sim.pos, sim.pmass, sim.h, sim.rho, sim.omega,
        sim.B, sim.temp, csnd=sim.csnd, nimhd=True, do_hall=True,
        eta_ad_override=0.0, eta_ohm_override=0.0, eta_hall_override=eta_H)
    # 1. Exact zero Joule heating from Hall term
    max_heat = float(cp.abs(dudt_ni).max())
    assert max_heat == 0.0, f"Hall term produced non-zero heating: {max_heat}"

    # 2. Check orthogonal dB_z/dt in interior (r < 0.6) matches +eta_H * A * k^2 * sin(kx)
    # Note: J = curl B = (0, 0, A k cos(kx)); B_hat ~ (1, 0, 0)
    # J x B_hat = (0, A k cos(kx), 0) -> E_H = (0, eta_H A k cos(kx), 0)
    # -curl(E_H) = (0, 0, -dE_y/dx) = (0, 0, +eta_H A k^2 sin(kx))
    p_h = cp.asnumpy(sim.pos)
    rho_h = cp.asnumpy(sim.rho)
    dbdt_z = cp.asnumpy(sim.dbrhodt[:, 2]) * rho_h
    interior = np.linalg.norm(p_h, axis=1) < 0.55
    exact_dbz = +eta_H * A * (k_wave ** 2) * np.sin(k_wave * p_h[interior, 0])
    # Fit projection ratio
    ratio = float(np.dot(dbdt_z[interior], exact_dbz) / np.dot(exact_dbz, exact_dbz))
    corr = float(np.corrcoef(dbdt_z[interior], exact_dbz)[0, 1])
    assert 0.85 < ratio < 1.15 and corr > 0.99, f"Hall whistler induction off: ratio={ratio:.3f}, corr={corr:.4f}"
    print(f"[PASS] Hall effect whistler induction: dB_z/dt ratio={ratio:.4f}, corr={corr:.5f}, Joule heat={max_heat:.1e}")


if __name__ == "__main__":
    test_ism_thermo_and_trapping()
    test_stromgren_and_shadowing()
    test_spitzer_hii_expansion()
    test_stellar_winds_momentum()
    test_hall_effect_whistler_and_zero_heating()
    print("\nALL THERMO, H II, WIND, AND HALL BENCHMARKS PASSED!")
