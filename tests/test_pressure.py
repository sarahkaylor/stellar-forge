"""Validation 2: linear pressure response (momentum equation).

Displace a uniform medium by xi(x) = A sin(kx).  Mass conservation gives a
density perturbation drho/rho = -A k cos(kx), so the pressure force must be

    a_x = -(c_s^2/rho) d rho/dx = -c_s^2 A k^2 sin(kx)

Measuring the amplitude of the sin(kx) component of the SPH acceleration tests
the momentum equation quantitatively, with no time integration involved.
"""
import sys, numpy as np, cupy as cp
sys.path.insert(0, '.')
from sfx import ic as IC, units as U
from sfx.sim import Simulation, Config
from sfx.sph import sph_forces

T = 10.0; cs = U.cs_from_T(T)
p, sp = IC.lattice_sphere(250000, 1.0, seed=5, jitter=0.1, taper=0.95)
cfg = Config(name="pres", mass=50.0, radius=1.0, temperature=T, n_particles=len(p),
             mach=0.0, drive=False, gravity=False, dt_max=1e-4, outdir="runs/pres",
             rho_sink=1e12, log_every=100000)
sim = Simulation(cfg, verbose=False).initialise(pos=p)
X = cp.asnumpy(sim.pos)
lam = 0.34                                   # perturbation wavelength [pc]
k = 2 * np.pi / lam
print(f"k = {k:.3f} /pc, lambda = {lam} pc, {lam/sp:.1f} lattice spacings")
print("   A       d rho/rho   measured/predicted   cos component")
for A in (0.008, 0.004, 0.002, 0.001):
    d = np.zeros_like(X); d[:, 0] = A * np.sin(k * X[:, 0])
    sim.pos = cp.asarray((X + d).astype(np.float32))
    sim.compute_forces(0.0)
    press = sim.rho * cs**2; csnd = cp.full_like(sim.rho, cs)
    acc = cp.zeros((sim.pos.shape[0], 3), dtype=cp.float32)
    sph_forces(sim.tree, sim.pos, sim.vel, sim.pmass, sim.h, sim.rho,
               sim.omega, press, csnd, sim.divv, sim.curl2, acc)
    P = cp.asnumpy(sim.pos); AX = cp.asnumpy(acc)[:, 0]
    r = np.linalg.norm(P, axis=1); sel = r < 0.75
    x = P[sel, 0]; a = AX[sel]
    S = np.sin(k * x); C = np.cos(k * x)
    M = np.vstack([S, C, np.ones_like(x)]).T
    coef = np.linalg.lstsq(M, a, rcond=None)[0]
    pred = -cs**2 * A * k**2
    print(f"  {A:.4f}   {100*A*k:6.2f} %      {coef[0]/pred:+8.4f}          {abs(coef[1]/pred):.2e}")
