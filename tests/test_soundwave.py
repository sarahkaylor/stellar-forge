"""Validation 2: linear sound wave.

A 1 % density perturbation in a uniform isothermal medium oscillates at
omega = c_s k exactly.  Measuring the phase speed across the box gives a
direct, quantitative test of the pressure force.
"""
import sys, numpy as np, cupy as cp
sys.path.insert(0, '.')
from sfx import ic as IC, units as U
from sfx.sim import Simulation, Config

T = 10.0
cs = U.cs_from_T(T)
p, sp = IC.lattice_sphere(300000, 2.5, seed=5, jitter=0.15, taper=0.9)
R = 2.5
k = 2 * np.pi / (1.0)            # wavelength = 1.0 pc (well inside the sphere)
amp = 0.02
# Right-going traveling acoustic wave:
#   xi(x,t) = (amp/k) cos(kx - wt) -> drho/rho = amp sin(kx - wt), v_x = amp*cs sin(kx - wt)
p_wave = p.copy()
p_wave[:, 0] += (amp / k) * np.cos(k * p[:, 0])
cfg = Config(name="sw", mass=500.0, radius=R, temperature=T,
             n_particles=len(p), mach=0.0, drive=False, gravity=False,
             dt_max=5e-3, outdir="runs/sw", rho_sink=1e12, log_every=10000)
sim = Simulation(cfg, verbose=False).initialise(pos=p_wave)
x = cp.asnumpy(sim.pos)[:, 0]
v = (amp * cs * np.sin(k * x)).astype(np.float32)
sim.vel = cp.asarray(np.stack([v, np.zeros_like(v), np.zeros_like(v)], 1))
print(f"cs = {cs:.4f} pc/Myr, wavelength {2*np.pi/k:.2f} pc, period {2*np.pi/(k*cs):.3f} Myr")
# measure the phase of the v_x Fourier component at k
ts, ph = [], []
while sim.t < 2.0:
    sim.step()
    if sim.step_count % 5 == 0:
        xx = cp.asnumpy(sim.pos)[:, 0]; vv = cp.asnumpy(sim.vel)[:, 0]
        inner = np.linalg.norm(cp.asnumpy(sim.pos), axis=1) < 1.5
        c = np.sum(vv[inner] * np.exp(-1j * k * xx[inner]))
        ts.append(sim.t); ph.append(np.angle(c))
ts = np.array(ts); ph = np.unwrap(np.array(ph))
A = np.vstack([ts, np.ones_like(ts)]).T
omega = -np.linalg.lstsq(A, ph, rcond=None)[0][0]
print(f"measured omega = {omega:.4f} /Myr -> phase speed {omega/k:.4f} pc/Myr")
print(f"relative error vs c_s: {100*(omega/k/cs - 1):+.2f} %")
