"""Validation 1: Bonnor-Ebert sphere stability (Ebert 1955; Bonnor 1956).

xi_max = 6.451 is the critical value: below it the sphere is in stable
hydrostatic equilibrium, above it the configuration is unstable to collapse.
"""
import sys, numpy as np, cupy as cp
sys.path.insert(0, '.')

def run(xi_max, n=50000, t_end=0.50, perturb=1.10, tag=""):
    from sfx import ic as IC, units as U
    from sfx.sim import Simulation, Config
    T, rho_c = 10.0, U.rho_from_nH(1.0e5)
    be = IC.bonnor_ebert(n, T, rho_c, xi_max=xi_max, seed=3)
    r = np.linalg.norm(be['pos'], axis=1)
    rho_r = be['rho_c'] * np.exp(-np.interp(r, be['a'] * be['xi'], be['psi']))
    # External confining pressure P_ext = rho(R) c_s^2 required for BE equilibrium
    p_ext = float(be['rho_c'] * np.exp(-be['psi'][-1]) * be['cs']**2)
    # Small 10% mass/density enhancement breaks exact unstable equilibrium:
    # subcritical spheres oscillate stably, supercritical ones collapse.
    cfg = Config(name=f"be_{tag}", mass=be['M'] * perturb, radius=be['R'], temperature=T,
                 n_particles=len(be['pos']), mach=0.0, drive=False,
                 t_end=t_end, dt_max=1e-3, outdir=f"runs/be_{tag}",
                 rho_sink=1e9, cfl=0.2, p_ext=p_ext, log_every=1000)
    sim = Simulation(cfg, verbose=False).initialise(pos=be['pos'], rho_init=rho_r * perturb)
    r0 = np.linalg.norm(cp.asnumpy(sim.pos), axis=1)
    r95_0 = np.percentile(r0, 95)
    m_in_0 = be['M'] * 0.5
    while sim.t < t_end and sim.step_count < 1500 and float(sim.rho.max()) < 100.0 * rho_c:
        sim.step()
    r1 = np.linalg.norm(cp.asnumpy(sim.pos), axis=1)
    r95_1 = np.percentile(r1, 95)
    rcore = np.percentile(r1, 20) / max(np.percentile(r0, 20), 1e-9)
    rho_ratio = float(sim.rho.max()) / rho_c
    print(f"  xi={xi_max:<5} contrast={np.exp(be['psi'][-1]):5.2f}  "
          f"t={sim.t:.3f} Myr  rho_max/rho_c={rho_ratio:6.2f}  "
          f"r95 {r95_0:.4f}->{r95_1:.4f} pc ({100*(r95_1/r95_0-1):+6.1f} %)  "
          f"core r20 ratio {rcore:5.2f}  vmax {float(cp.abs(sim.vel).max()):5.2f}  "
          f"steps {sim.step_count}")
    return r95_1 / r95_0, rcore

if __name__ == "__main__":
    print("subcritical (should stay in equilibrium):")
    run(4.0, tag="stable")
    print("supercritical (should collapse):")
    run(9.0, tag="unstable")
