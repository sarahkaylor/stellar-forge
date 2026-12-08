"""Focused physics & conservation tests for all core solvers.

Verifies:
1. SPH momentum conservation (F_net = 0 to float32 precision with variable h)
2. SPH artificial viscosity dimensional scaling (density-independent dv/dt in
   a homologous compression across 1000x change in rho)
3. Adiabatic EOS total energy conservation (E_kin + E_therm = const) and T(u)
4. Sink N-body dynamics: Newton's 3rd law (gas-sink momentum conservation),
   Keplerian two-sink binary orbit conservation (energy & angular momentum)
5. Turbulent driving OU process: time decorrelation exp(-t/T) (not frozen!)
6. Units, barotropic EOS transitions, and stellar tracker luminosity/ignition
"""
import sys
import numpy as np
import cupy as cp

sys.path.insert(0, ".")
from sfx import units as U, eos as EOS, stellar as S, ic as IC, feedback as FB
from sfx.forcing import TurbulentDriving
from sfx.sim import Simulation, Config
from sfx.sph import compute_density, sph_forces
from sfx.tree import Octree


def test_units_and_eos():
    # MU_H = 1.40 for n_He/n_H = 0.1
    assert abs(U.MU_H - 1.40) < 1e-6
    assert abs(U.MU_MOL - 2.34) < 1e-6
    rho_1e13 = 1e-13 * U.PC_CM**3 / U.MSUN_G
    n1_expected = U.nH_from_rho(rho_1e13)
    assert abs(EOS.N1 / n1_expected - 1.0) < 1e-3
    # At n_H = 1e5 cm^-3, gas must still be optically thin 10 K
    assert abs(float(EOS.T_of_nH(1e5)) - 10.0) < 1e-6
    # At n_H = N2, T = 2000 K (H2 dissociation onset) and gamma drops to 1.1
    assert abs(float(EOS.T_of_nH(EOS.N2)) - 2000.0) < 1.0
    assert abs(float(EOS.gamma_eff(U.rho_from_nH(EOS.N2 * 10.0))) - 1.1) < 1e-6
    print("[PASS] units & barotropic EOS")


def test_stellar_model():
    # Accretion luminosity for 1 Msun, 2 Rsun, 1e-5 Msun/yr:
    # L_acc = G M Mdot / R ~ 3.14e7 * 1 * 1e-5 / 2 ~ 157 Lsun
    L = float(S.luminosity(1.0, 2.0, 1e-5))
    L_acc_exact = (U.G_CGS * U.MSUN_G * (1e-5 * U.MSUN_G / U.YR_S)
                   / (2.0 * S.R_SUN)) / S.L_SUN
    assert abs(L - (L_acc_exact + 1.0)) / L_acc_exact < 0.05, f"L={L}, expected~{L_acc_exact}"
    # ZAMS 5 Msun star with zero accretion should have L ~ 5^3.5 = 280 Lsun
    L5 = float(S.luminosity(5.0, S.zams_radius(5.0), 0.0))
    assert abs(L5 - 5.0**3.5) / (5.0**3.5) < 0.02, f"L5={L5}"
    # Rapidly accreting 0.1 -> 1.8 Msun protostar over 0.1 Myr must NOT ignite H
    tr = S.ProtostarTracker(1)
    tr.seed(0, 0.1)
    for _ in range(100):
        m = 0.1 + 1.7 * (_ + 1) / 100.0
        tr.evolve(0.001, np.array([m]))
    q = tr.quantities(np.array([1.8]))
    assert q["stage"][0] == "protostar (accreting)", f"got stage={q['stage'][0]}, R={q['radius'][0]}"
    assert q["radius"][0] > 2.5, f"R={q['radius'][0]} too small for young accreting 1.8 Msun"
    # Accretion rate classification uses Msun/yr (1e-8 Msun/yr -> PMS, 1e-6 -> accreting)
    assert S.classify(1.0, 1e-8, 5e6) == "PMS (contracting)"
    assert S.classify(1.0, 1e-6, 5e6) == "protostar (accreting)"
    print(f"[PASS] stellar model (L_acc(1Msun,1e-5)={L:.1f} Lsun, L_5Msun={L5:.1f} Lsun, R_1.8={q['radius'][0]:.2f} Rsun)")


def test_ou_decorrelation():
    drv = TurbulentDriving(box=4.0, ng=16, zeta=0.5, kmin=1.0, kmax=3.0, seed=42)
    f0 = cp.asnumpy(drv.freal).copy()
    T = 1.0
    corrs = []
    for step in range(40):
        drv.advance(dt=0.05, T=T)
        if step in (9, 19, 39):  # t = 0.5, 1.0, 2.0 T
            f = cp.asnumpy(drv.freal)
            c = float(np.mean(f0 * f) / (np.std(f0) * np.std(f)))
            corrs.append(c)
    # Must decorrelate over time (not converge to static field with corr -> 1)
    assert corrs[-1] < 0.6 and corrs[0] > corrs[-1], f"OU did not decorrelate: {corrs}"
    # Check successive kicks differ (seed is updated)
    s_before = cp.asnumpy(drv.seed_gpu).copy()
    drv.advance(dt=0.05, T=T)
    s_after = cp.asnumpy(drv.seed_gpu)
    assert not np.array_equal(s_before, s_after), "seed_gpu did not change!"
    print(f"[PASS] OU turbulent driving decorrelates (corr at 0.5/1/2 T: {[round(c,3) for c in corrs]})")


def test_sph_momentum_and_av_scaling():
    # Non-uniform density sphere (strongly varying h!) with convergent velocity
    rng = np.random.default_rng(7)
    be = IC.bonnor_ebert(4000, T=10.0, rho_c=U.rho_from_nH(1e5), xi_max=6.0, seed=7)
    pos = be["pos"]
    vel = (-0.5 * pos / be["R"]).astype(np.float32)  # radial inflow -> AV active
    m1 = np.full(len(pos), be["m_p"], dtype=np.float32)

    def eval_acc(mass_scale):
        pm = cp.asarray(m1 * mass_scale, dtype=cp.float32)
        p_d = cp.asarray(pos, dtype=cp.float32)
        v_d = cp.asarray(vel, dtype=cp.float32)
        h_init = cp.full(len(pos), 0.03 * be["R"], dtype=cp.float32)
        tree = Octree(levels=10, theta=0.5)
        order, ps, ms, _ = tree.build(p_d, pm, h_init * 0.5)
        vs = cp.ascontiguousarray(v_d[order])
        hs = cp.ascontiguousarray(h_init[order])
        rho, h, omega, divv, curl2, nc = compute_density(
            tree, ps, ms, vs, hs, ntgt=64.0, cs=be["cs"], hmin=1e-5, hmax=be["R"])
        tree.update_h_and_soft(h, ms, h * 0.5)
        press = rho * (be["cs"] ** 2)
        csnd = cp.full_like(rho, be["cs"])
        acc = cp.zeros_like(ps)
        sph_forces(tree, ps, vs, ms, h, rho, omega, press, csnd, divv, curl2,
                   acc, alpha=1.0, beta=2.0, cfl=0.25)
        # Un-permute back to original ordering
        acc_orig = cp.empty_like(acc)
        acc_orig[order] = acc
        net_F = cp.asnumpy((ms[:, None] * acc).sum(axis=0))
        sum_abs_F = float(cp.asnumpy(cp.linalg.norm(ms[:, None] * acc, axis=1).sum()))
        return cp.asnumpy(acc_orig), np.linalg.norm(net_F) / sum_abs_F

    a1, mom_err = eval_acc(1.0)
    a1000, _ = eval_acc(1000.0)
    # 1. Exact momentum conservation even with huge h variation & AV active
    assert mom_err < 1e-5, f"SPH momentum not conserved: |sum F|/sum|F| = {mom_err:.2e}"
    # 2. Isothermal SPH acceleration (pressure + AV) must be invariant under
    #    uniform mass/density scaling (rho -> 1000 rho => same a_i!).
    rel_diff = np.median(np.linalg.norm(a1000 - a1, axis=1) / (np.linalg.norm(a1, axis=1) + 1e-12))
    assert rel_diff < 1e-4, f"AV depends on rho scale! rel_diff={rel_diff:.2e}"
    print(f"[PASS] SPH momentum conservation (err={mom_err:.2e}) & AV density-invariance (diff={rel_diff:.2e})")


def test_adiabatic_energy_and_temp():
    p, sp = IC.lattice_sphere(4000, 1.0, seed=1, jitter=0.1, taper=0.95)
    # Give an inward compression velocity to test PdV + shock heating
    v = (-0.4 * p).astype(np.float32)
    cfg = Config(name="adiab", mass=100.0, radius=1.0, temperature=10.0,
                 n_particles=len(p), mach=0.0, drive=False, gravity=False,
                 eos="adiabatic", gamma=5.0/3.0, dt_max=2e-3, rho_sink=1e12,
                 log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise(pos=p, vel=v)
    T0 = float(cp.median(sim.temp))
    assert abs(T0 - 10.0) < 0.5, f"Adiabatic T0={T0}, expected 10 K"
    def total_E():
        ek = float(0.5 * (sim.pmass[:, None] * sim.vel**2).sum())
        eu = float((sim.pmass * sim.u).sum())
        return ek, eu, ek + eu
    ek0, eu0, et0 = total_E()
    for _ in range(30):
        sim.step()
    ek1, eu1, et1 = total_E()
    T1 = float(cp.median(sim.temp))
    rel_E = abs(et1 - et0) / et0
    assert eu1 > eu0 * 1.05, f"Adiabatic compression did not heat gas: eu {eu0}->{eu1}"
    assert T1 > T0 * 1.05, f"Adiabatic temp did not rise: T {T0}->{T1}"
    assert rel_E < 2e-2, f"Adiabatic total energy drift too large: {rel_E:.3e}"
    print(f"[PASS] Adiabatic EOS: T {T0:.1f}->{T1:.1f} K, E_tot drift={rel_E*100:.2f}%")


def test_sink_nbody_and_newton3():
    # 1. Newton's 3rd law between gas and sinks
    p, _ = IC.lattice_sphere(4000, 1.0, seed=2, jitter=0.1)
    cfg = Config(name="n3", mass=50.0, radius=1.0, temperature=10.0,
                 n_particles=len(p), mach=0.0, drive=False, gravity=True,
                 dt_max=1e-3, rho_sink=1e12, log_every=10000)
    sim = Simulation(cfg, verbose=False).initialise(pos=p)
    # Place 3 sinks asymmetrically inside the cloud
    spos = np.array([[0.2, 0.1, -0.15], [-0.3, 0.25, 0.1], [0.05, -0.35, 0.2]], dtype=np.float32)
    svel = np.array([[0.0, 0.2, 0.0], [0.1, -0.1, 0.0], [-0.1, 0.0, 0.1]], dtype=np.float32)
    smass = np.array([5.0, 3.0, 2.0], dtype=np.float32)
    sracc = np.array([0.05, 0.05, 0.05], dtype=np.float32)
    sim.sinks.spawn(spos, svel, smass, sracc, sracc / 2, 0.0, [0, 1, 2])
    soft = sim.h * cfg.softening
    acc_gas_from_sinks = cp.zeros_like(sim.pos)
    sim.sinks.gravity_on_gas(sim.pos, soft, acc_gas_from_sinks)
    sacc = sim.sinks.compute_gravity(sim.pos, sim.pmass, soft)
    F_gas = cp.asnumpy((sim.pmass[:, None] * acc_gas_from_sinks).sum(axis=0))
    F_sink = (sim.sinks.mass[:, None] * sacc).sum(axis=0)
    # F_gas + F_sink must cancel to float32 precision!
    rel_n3 = np.linalg.norm(F_gas + F_sink) / (np.linalg.norm(F_gas) + 1e-30)
    assert rel_n3 < 1e-5, f"Gas-sink Newton's 3rd law violated: rel={rel_n3:.2e}"

    # 2. Pure 2-sink circular Keplerian orbit (with negligible gas)
    cfg2 = Config(name="bin", mass=1e-6, radius=1.0, temperature=10.0,
                  n_particles=100, mach=0.0, drive=False, gravity=True,
                  dt_max=2e-3, rho_sink=1e12, log_every=10000)
    sim2 = Simulation(cfg2, verbose=False).initialise(pos=np.random.default_rng(0).uniform(-5, 5, (32, 3)).astype(np.float32))
    sim2.pmass[:] = 0.0  # massless test gas
    M1 = M2 = 1.0
    sep = 0.4  # pc (well outside 2*soft = 0.04 pc -> exact Newtonian!)
    v_circ = np.sqrt(U.G * (M1 + M2) / sep)
    period = 2.0 * np.pi * sep / v_circ
    sim2.sinks.spawn(
        np.array([[-sep/2, 0.0, 0.0], [sep/2, 0.0, 0.0]], dtype=np.float32),
        np.array([[0.0, -v_circ/2, 0.0], [0.0, v_circ/2, 0.0]], dtype=np.float32),
        np.array([M1, M2], dtype=np.float32),
        np.array([0.02, 0.02], dtype=np.float32),
        np.array([0.01, 0.01], dtype=np.float32),
        0.0, [0, 1]
    )
    sim2.sinks.soft[:] = 0.01
    def orb_energy():
        r = np.linalg.norm(sim2.sinks.pos[1] - sim2.sinks.pos[0])
        v2 = (sim2.sinks.vel**2).sum(axis=1)
        E = 0.5 * (M1 * v2[0] + M2 * v2[1]) - U.G * M1 * M2 / r
        L = np.cross(sim2.sinks.pos[0], M1 * sim2.sinks.vel[0]) + np.cross(sim2.sinks.pos[1], M2 * sim2.sinks.vel[1])
        return r, E, L[2]
    r0, E0, L0 = orb_energy()
    while sim2.t < period:
        sim2.step()
    r1, E1, L1 = orb_energy()
    pos_err = np.linalg.norm(sim2.sinks.pos[1] - sim2.sinks.pos[0])
    assert abs(E1 - E0) / abs(E0) < 1e-3, f"Binary energy drift: {abs(E1-E0)/abs(E0)}"
    assert abs(L1 - L0) / abs(L0) < 1e-4, f"Binary L drift: {abs(L1-L0)/abs(L0)}"
    assert abs(r1 - r0) / r0 < 1e-2, f"Binary radius drift: {r0} -> {r1}"
    print(f"[PASS] Sink N-body: Newton-3 err={rel_n3:.2e}, 1-orbit dE/E={abs(E1-E0)/abs(E0):.2e}, dL/L={abs(L1-L0)/abs(L0):.2e}, dr/r={abs(r1-r0)/r0:.2e}")


def test_feedback_and_bound_check():
    # 1. Radiative heating & dust Eddington ratio
    # Place a 25 Msun ZAMS star (L ~ 25^3.5 = 78125 Lsun) at origin; check
    # T_gas and a_rad / a_grav (Eddington ratio) at r = 0.05 pc in dense gas.
    r_test = 0.05  # pc
    pos = cp.asarray([[r_test, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=cp.float32)
    rho = cp.asarray([U.rho_from_nH(1e6), U.rho_from_nH(100.0)], dtype=cp.float32)
    soft = cp.asarray([1e-4, 1e-4], dtype=cp.float32)
    t_baro = cp.asarray([10.0, 10.0], dtype=cp.float32)
    from sfx.sinks import Sinks
    sinks = Sinks(cs2=U.cs_from_T(10.0)**2, rho_thr=1.0)
    sinks.spawn(np.zeros((1, 3), np.float32), np.zeros((1, 3), np.float32),
                np.array([25.0], np.float32), np.array([0.002], np.float32),
                np.array([0.001], np.float32), 0.0, [0])
    sinks.tracker.radius[0] = float(S.zams_radius(25.0))
    acc_rad = cp.zeros((2, 3), dtype=cp.float32)
    t_out = cp.asnumpy(FB.apply_radiative_feedback(pos, rho, soft, t_baro, sinks, acc=acc_rad, do_pressure=True))
    # Dense gas at 0.05 pc around 78,125 Lsun star should be hot (~55 K),
    # diffuse gas at 1.0 pc (n_H=100 << n_crit=1e4) should stay near 10 K.
    assert 40.0 < t_out[0] < 80.0, f"Unexpected heated temp: {t_out[0]}"
    assert 10.0 <= t_out[1] < 11.0, f"Diffuse gas overheated: {t_out[1]}"
    # Check Eddington ratio: a_rad / a_grav = kappa L / (4 pi G M c) ~ 1.20 for 25 Msun
    a_rad_x = float(acc_rad[0, 0])
    a_grav_x = U.G * 25.0 / (r_test**2)
    gamma_edd = a_rad_x / a_grav_x
    assert 1.1 < gamma_edd < 1.3, f"Eddington ratio off: {gamma_edd}"

    # 2. Bipolar outflows: exact linear momentum conservation + collimated kick
    p, _ = IC.lattice_sphere(4000, 0.2, seed=3, jitter=0.1)
    p_d = cp.asarray(p, dtype=cp.float32)
    m_d = cp.full(len(p), 5.0 / len(p), dtype=cp.float32)
    v_d = cp.zeros_like(p_d)
    h_d = cp.full(len(p), 0.02, dtype=cp.float32)
    tree = Octree(levels=10, theta=0.5)
    order, ps, ms, _ = tree.build(p_d, m_d, h_d * 0.5)
    vs = cp.ascontiguousarray(v_d[order])
    s2 = Sinks(cs2=U.cs_from_T(10.0)**2, rho_thr=1.0)
    s2.spawn(np.array([[0.0, 0.0, 0.0]], np.float32), np.zeros((1, 3), np.float32),
             np.array([1.0], np.float32), np.array([0.04], np.float32),
             np.array([0.02], np.float32), 0.0, [0])
    s2.spin[0] = np.array([0.0, 0.0, 1.0], np.float32)  # jet along +/- z
    dp_req = FB.apply_outflows(tree, ps, ms, vs, s2, dm_accreted=np.array([0.05]))
    v_after = cp.asnumpy(vs)
    p_gas_tot = (cp.asnumpy(ms)[:, None] * v_after).sum(0)
    p_sink_tot = (s2.mass[:, None] * s2.vel).sum(0)
    # Total momentum conserved to float32 precision
    p_net = np.linalg.norm(p_gas_tot + p_sink_tot)
    assert p_net / dp_req < 1e-5, f"Outflow momentum not conserved: {p_net/dp_req:.2e}"
    # Kicked gas moves strictly along +/- z (x,y velocities remain 0)
    assert np.max(np.abs(v_after[:, :2])) < 1e-6
    assert np.max(np.abs(v_after[:, 2])) > 0.1
    # Verify +z lobe moves +z and -z lobe moves -z
    p_h = cp.asnumpy(ps)
    kicked = np.abs(v_after[:, 2]) > 1e-6
    assert np.all(np.sign(p_h[kicked, 2]) == np.sign(v_after[kicked, 2]))

    # 3. Federrath bound-state + converging-flow check distinguishes collapsing
    #    Jeans core from expanding / unbound shock
    be = IC.bonnor_ebert(4000, T=10.0, rho_c=U.rho_from_nH(1e5), xi_max=6.5, seed=9)
    p_be = cp.asarray(be["pos"], dtype=cp.float32)
    m_be = cp.full(len(be["pos"]), be["m_p"] * 1.5, dtype=cp.float32)  # supercritical 1.5x mass
    h_be = cp.full(len(be["pos"]), 0.008, dtype=cp.float32)
    cs_be = cp.full(len(be["pos"]), be["cs"], dtype=cp.float32)
    rho_be = cp.full(len(be["pos"]), be["rho_c"] * 1.5, dtype=cp.float32)
    tr_be = Octree(levels=10, theta=0.5)
    ord_be, p_s, m_s, _ = tr_be.build(p_be, m_be, h_be * 0.5)
    # Find particle closest to center
    icenter = int(cp.argmin((p_s**2).sum(axis=1)))
    cand = cp.asarray([icenter], dtype=cp.int32)
    s3 = Sinks(cs2=be["cs"]**2, rho_thr=be["rho_c"], acc_radius_factor=3.0)
    # Case A: collapsing (inward velocity) -> MUST PASS
    v_in = -0.3 * p_s / float(be["R"])
    ok_in, _ = s3.bound_test(tr_be, p_s, v_in, m_s, h_be, rho_be, cs_be, cand)
    assert bool(ok_in[0]), "Supercritical collapsing core failed bound_test!"
    # Case B: expanding (outward velocity) -> MUST FAIL
    v_out = +0.3 * p_s / float(be["R"])
    ok_out, _ = s3.bound_test(tr_be, p_s, v_out, m_s, h_be, rho_be, cs_be, cand)
    assert not bool(ok_out[0]), "Expanding core wrongly passed bound_test!"
    # Case C: high-dispersion unbound shock -> MUST FAIL
    rng = np.random.default_rng(1)
    v_turb = cp.asarray(rng.normal(0.0, 2.0, size=p_s.shape).astype(np.float32))
    ok_turb, _ = s3.bound_test(tr_be, p_s, v_turb, m_s, h_be, rho_be, cs_be, cand)
    assert not bool(ok_turb[0]), "Unbound turbulent clump wrongly passed bound_test!"
    print(f"[PASS] Feedback & Federrath bound test (T_rad={t_out[0]:.1f} K, Gamma_Edd={gamma_edd:.2f}, outflow P err={p_net/dp_req:.2e})")


if __name__ == "__main__":
    test_units_and_eos()
    test_stellar_model()
    test_ou_decorrelation()
    test_sph_momentum_and_av_scaling()
    test_adiabatic_energy_and_temp()
    test_sink_nbody_and_newton3()
    test_feedback_and_bound_check()
    print("\nALL PHYSICS CHECKS PASSED!")
