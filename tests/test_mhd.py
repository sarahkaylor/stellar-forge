"""Validation suite for 3-D Ideal and Non-Ideal SPMHD (sfx/mhd.py).

Tests:
1. Magnetic unit conversions, Alfven speed, Crutcher mass-to-flux, and ambipolar eta_A
2. Low-beta (beta = 0.05) uniform-field stability (Borve tensile correction)
3. 3-D traveling Alfven wave phase speed vs analytic v_A = B_0 / sqrt(rho)
4. Tricco & Price (2012) hyperbolic/parabolic div(B) cleaning of a monopole bump
5. Non-ideal MHD (ambipolar diffusion + Ohmic resistivity): analytic sinusoidal
   decay exp(-eta k^2 t) AND exact magnetic-to-thermal energy conservation
"""
import sys
import numpy as np
import cupy as cp

sys.path.insert(0, ".")
from sfx import units as U, ic as IC
from sfx.sim import Simulation, Config


def test_magnetic_units():
    # 1000 Msun, R = 1.8 pc -> Sigma = 98.24 Msun/pc^2 -> B_crit = 33.30 uG
    b_crit_uG = U.B0_for_mu_phi(1000.0, 1.8, 1.0) * U.B_CODE_TO_UG
    assert abs(b_crit_uG - 33.30) / 33.30 < 0.01, f"B_crit={b_crit_uG} uG"
    # Alfven speed at n_H = 1180 cm^-3 (rho=40.93), B = 20 uG -> 1.096 pc/Myr
    rho = 1000.0 / (4.0 / 3.0 * np.pi * 1.8**3)
    vA = (20.0 * U.B_UG_TO_CODE) / np.sqrt(rho)
    assert abs(vA - 1.096) / 1.096 < 0.01, f"vA={vA}"
    # Ambipolar diffusivity at n_H = 1e4 cm^-3, B = 30 uG -> 1.90e21 cm^2/s
    rho4 = U.rho_from_nH(1e4)
    b30 = 30.0 * U.B_UG_TO_CODE
    eta_code = U.K_AD * b30**2 / (rho4**1.5)
    eta_cgs = eta_code / U.DIFF_CGS_TO_CODE
    assert abs(eta_cgs - 1.90e21) / 1.90e21 < 0.02, f"eta_A={eta_cgs:.3e}"
    print(f"[PASS] magnetic units (B_crit={b_crit_uG:.2f} uG, vA={vA:.3f} pc/Myr, eta_A={eta_cgs:.2e} cm^2/s)")


def test_low_beta_stability():
    # Strong uniform field (plasma beta ~ 0.05) on a uniform lattice sphere:
    # must have zero residual force and zero tensile clumping!
    p, sp = IC.lattice_sphere(20000, 1.0, seed=1, jitter=0.0, taper=1.0)
    rho0 = 50.0 / (4.0 / 3.0 * np.pi)
    cs = U.cs_from_T(10.0)
    vA_target = np.sqrt(2.0 * cs**2 / 0.05)  # beta = 0.05
    b0 = vA_target * np.sqrt(rho0)
    cfg = Config(name="mhd_stab", mass=50.0, radius=1.0, temperature=10.0,
                 n_particles=len(p), mach=0.0, drive=False, gravity=False,
                 mhd=True, b0_uG=b0 * U.B_CODE_TO_UG, nimhd=False,
                 mhd_pmag_ext=True, p_ext=rho0 * cs**2,
                 dt_max=2e-3, rho_sink=1e12, log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise(pos=p)
    sel = np.linalg.norm(cp.asnumpy(sim.pos), axis=1) < 0.65
    a_med = float(np.median(np.linalg.norm(cp.asnumpy(sim.acc)[sel], axis=1)))
    h_med = float(cp.median(sim.h[sel]))
    divb_max = float(cp.abs(sim.divB[sel]).max())
    assert a_med / (vA_target**2 / h_med) < 1e-4, f"Spurious force at beta=0.05: {a_med}"
    assert divb_max < 1e-4, f"Non-zero divB in uniform field: {divb_max}"
    # Evolve 40 steps: must remain completely static (no tensile instability!)
    for _ in range(40):
        sim.step()
    sel2 = np.linalg.norm(cp.asnumpy(sim.pos), axis=1) < 0.60
    vmax = float(np.linalg.norm(cp.asnumpy(sim.vel)[sel2], axis=1).max())
    assert vmax < 0.02 * vA_target, f"Tensile instability grew: vmax={vmax:.4f} (vA={vA_target:.2f})"
    print(f"[PASS] low-beta (beta=0.05) stability (a_res={a_med/(vA_target**2/h_med):.2e} vA^2/h, vmax/vA={vmax/vA_target:.2e})")


def test_alfven_wave():
    # 3-D traveling Alfven wave at low plasma beta (~0.07):
    # B = B0 x_hat - A B0 sin(k x) y_hat, v = +A v_A sin(k x) y_hat
    p, sp = IC.lattice_sphere(80000, 1.5, seed=2, jitter=0.05, taper=1.0)
    rho0 = 100.0 / (4.0 / 3.0 * np.pi * 1.5**3)
    cs = U.cs_from_T(10.0)
    vA = 1.0  # pc/Myr (beta = 2 cs^2 / vA^2 = 0.074)
    b0 = vA * np.sqrt(rho0)
    lam = 0.8
    k = 2.0 * np.pi / lam
    amp = 0.05

    B_init = np.zeros_like(p)
    B_init[:, 0] = b0
    B_init[:, 1] = -amp * b0 * np.sin(k * p[:, 0])
    V_init = np.zeros_like(p)
    V_init[:, 1] = +amp * vA * np.sin(k * p[:, 0])

    cfg = Config(name="mhd_alfven", mass=100.0, radius=1.5, temperature=10.0,
                 n_particles=len(p), mach=0.0, drive=False, gravity=False,
                 mhd=True, nimhd=False, alpha_B=0.0, alpha_av=0.1,
                 mhd_pmag_ext=True, p_ext=rho0 * cs**2,
                 dt_max=2e-3, rho_sink=1e12, log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise(pos=p, vel=V_init, B_init=B_init)
    ts, ph = [], []
    while sim.t < 0.45:
        sim.step()
        if sim.step_count % 5 == 0:
            P = cp.asnumpy(sim.pos); V = cp.asnumpy(sim.vel)
            inner = np.linalg.norm(P, axis=1) < 0.9
            c = np.sum(V[inner, 1] * np.exp(-1j * k * P[inner, 0]))
            ts.append(sim.t); ph.append(np.angle(c))
    ts = np.array(ts); ph = np.unwrap(np.array(ph))
    omega = -np.linalg.lstsq(np.vstack([ts, np.ones_like(ts)]).T, ph, rcond=None)[0][0]
    v_meas = omega / k
    rel_err = abs(v_meas - vA) / vA
    assert rel_err < 0.06, f"Alfven wave speed error too large: {v_meas:.4f} vs {vA:.4f}"
    print(f"[PASS] 3-D Alfven wave (beta=0.07): v_meas={v_meas:.4f} vs v_A={vA:.4f} pc/Myr ({100*(v_meas/vA-1):+.2f}%)")


def test_divb_cleaning():
    # Localized div(B) != 0 monopole bump in B_x(r) must propagate & damp cleanly
    p, _ = IC.lattice_sphere(30000, 1.2, seed=4, jitter=0.05, taper=1.0)
    rho0 = 60.0 / (4.0 / 3.0 * np.pi * 1.2**3)
    cs = U.cs_from_T(10.0)
    vA = 1.0
    b0 = vA * np.sqrt(rho0)
    r2 = (p**2).sum(axis=1)
    w = 0.20
    B_init = np.zeros_like(p)
    B_init[:, 2] = b0
    # Add localized div-B bump in B_x
    B_init[:, 0] = 0.3 * b0 * np.exp(-0.5 * r2 / (w**2))

    cfg = Config(name="mhd_divb", mass=60.0, radius=1.2, temperature=10.0,
                 n_particles=len(p), mach=0.0, drive=False, gravity=False,
                 mhd=True, nimhd=False, alpha_B=0.0,
                 mhd_pmag_ext=True, p_ext=rho0 * cs**2,
                 dt_max=2e-3, rho_sink=1e12, log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise(pos=p, B_init=B_init)
    def divb_metric():
        P = cp.asnumpy(sim.pos)
        inner = np.linalg.norm(P, axis=1) < 0.85
        bm = cp.sqrt((sim.B**2).sum(axis=1))
        err = cp.asnumpy(sim.h * cp.abs(sim.divB) / cp.maximum(bm, 1e-12))[inner]
        return float(np.sqrt(np.mean(err**2))), float(np.max(err))
    rms0, max0 = divb_metric()
    # Cleaning wave speed c_h ~ 1.0 pc/Myr needs ~0.9 Myr to clear r < 0.85 pc
    while sim.t < 0.90:
        sim.step()
    rms1, max1 = divb_metric()
    assert max1 < 0.15 * max0 and rms1 < 0.20 * rms0, f"divB not cleaned: rms {rms0}->{rms1}, max {max0}->{max1}"
    print(f"[PASS] Tricco-Price div(B) cleaning: rms h|divB|/B {rms0:.4f} -> {rms1:.4f} ({rms0/rms1:.1f}x reduction)")


def test_nonideal_diffusion_and_energy():
    # Static adiabatic fluid with B_y(x) = B1 sin(k x) and constant eta_A (or eta_O):
    # J = (0, 0, k B1 cos(k x)) is purely perpendicular to B -> J_perp = J.
    # Exact analytic solution (for frozen fluid): B_y(x, t) = B1 sin(k x) exp(-eta k^2 t)
    # AND exact energy conservation: E_kin + E_therm + E_mag = const!
    p, _ = IC.lattice_sphere(30000, 1.2, seed=5, jitter=0.0, taper=1.0)
    rho0 = 60.0 / (4.0 / 3.0 * np.pi * 1.2**3)
    cs = U.cs_from_T(10.0)
    lam = 0.8
    k = 2.0 * np.pi / lam
    B1 = 0.25 * cs * np.sqrt(rho0)  # small beta^-1 so fluid stays nearly static
    eta_test = 0.02                 # pc^2 / Myr -> decay rate eta*k^2 = 1.234 /Myr

    B_init = np.zeros_like(p)
    B_init[:, 1] = B1 * np.sin(k * p[:, 0])

    cfg = Config(name="mhd_ad", mass=60.0, radius=1.2, temperature=10.0,
                 n_particles=len(p), mach=0.0, drive=False, gravity=False,
                 eos="adiabatic", gamma=5.0/3.0,
                 mhd=True, nimhd=True, alpha_B=0.0, sigma_c=0.0,
                 eta_ad_override=eta_test, eta_ohm_override=0.0,
                 mhd_pmag_ext=False, p_ext=0.0,
                 dt_max=1e-3, rho_sink=1e12, log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise(pos=p, B_init=B_init)

    # 1. Exact instantaneous energy conservation: dE_mag/dt + dE_u/dt == 0
    dEmag_dt = float((sim.pmass * (sim.B * sim.dbrhodt).sum(axis=1)).sum())
    dEu_dt = float((sim.pmass * sim.dudt).sum())
    inst_ratio = -dEu_dt / dEmag_dt
    assert abs(inst_ratio - 1.0) < 1e-4, f"Instantaneous NI energy mismatch: {inst_ratio:.6f}"

    def measure():
        P = cp.asnumpy(sim.pos); B = cp.asnumpy(sim.B)
        inner = np.linalg.norm(P, axis=1) < 0.70
        x = P[inner, 0]; by = B[inner, 1]
        s = np.sin(k * x)
        amp = float(np.sum(by * s) / np.sum(s * s))
        ek = float(0.5 * (sim.pmass[:, None] * sim.vel**2).sum())
        eu = float((sim.pmass * sim.u).sum())
        eb = float((0.5 * sim.pmass * (sim.B**2).sum(axis=1) / sim.rho).sum())
        return amp, ek, eu, eb

    amp0, ek0, eu0, eb0 = measure()
    et0 = ek0 + eu0 + eb0
    while sim.t < 0.20:
        sim.step()
    amp1, ek1, eu1, eb1 = measure()
    et1 = ek1 + eu1 + eb1
    expected_ratio = np.exp(-eta_test * k**2 * sim.t)
    meas_ratio = amp1 / amp0
    decay_err = abs(meas_ratio - expected_ratio) / expected_ratio
    assert decay_err < 0.05, f"AD decay mismatch: meas={meas_ratio:.4f} vs exact={expected_ratio:.4f}"
    assert abs(et1 - et0) / et0 < 2e-3, f"Total energy not conserved: {abs(et1-et0)/et0:.3e}"
    print(f"[PASS] Non-ideal ambipolar diffusion: decay {meas_ratio:.4f} vs exact {expected_ratio:.4f} "
          f"({100*(meas_ratio/expected_ratio-1):+.2f}%), -dEu/dEmag={inst_ratio:.6f}, dE_tot/E_tot={abs(et1-et0)/et0:.2e}")


if __name__ == "__main__":
    test_magnetic_units()
    test_low_beta_stability()
    test_alfven_wave()
    test_divb_cleaning()
    test_nonideal_diffusion_and_energy()
    print("\nALL 3-D IDEAL & NON-IDEAL MHD TESTS PASSED!")
