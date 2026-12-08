"""Validation 3: driven isothermal turbulence statistics.

Compares against:

1. sigma_s^2 = ln(1 + b^2 M^2)   (Padoan & Nordlund 2002; Federrath et al.
   2008/2010), with b = 1/3 for solenoidal and b = 1 for compressive forcing.

2. E(k) ~ k^-2 in the supersonic inertial range (Burgers; Federrath et al.
   2010 measure -1.9 .. -2.0).
"""
import sys, numpy as np, cupy as cp
sys.path.insert(0, '.')
from sfx import ic as IC, units as U
from sfx.sim import Simulation, Config


def pdf_stats(sim, rmax):
    P = cp.asnumpy(sim.pos); R = cp.asnumpy(sim.rho)
    r = np.linalg.norm(P - P.mean(0), axis=1)
    rho = R[r < rmax]
    s = np.log(rho / rho.mean())
    return float(s.std()), float(s.mean())


def cic_grid(pos, vals, lo, dx, ng):
    """Cloud-in-cell deposit of a vector field onto an ng^3 grid."""
    g = (pos - lo) / dx
    i0 = np.floor(g).astype(int)
    f = g - i0
    i0 %= ng
    i1 = (i0 + 1) % ng
    out = np.zeros((3, ng, ng, ng))
    wsum = np.zeros((ng, ng, ng))
    for dxa in (0, 1):
        wx = f[:, 0] if dxa else 1 - f[:, 0]
        ix = i1[:, 0] if dxa else i0[:, 0]
        for dya in (0, 1):
            wy = f[:, 1] if dya else 1 - f[:, 1]
            iy = i1[:, 1] if dya else i0[:, 1]
            for dza in (0, 1):
                wz = f[:, 2] if dza else 1 - f[:, 2]
                iz = i1[:, 2] if dza else i0[:, 2]
                w = wx * wy * wz
                flat = (ix * ng + iy) * ng + iz
                wsum += np.bincount(flat, weights=w, minlength=ng**3).reshape(ng, ng, ng)
                for c in range(3):
                    out[c] += np.bincount(flat, weights=w * vals[:, c],
                                          minlength=ng**3).reshape(ng, ng, ng)
    m = wsum > 1e-8
    for c in range(3):
        out[c][m] /= wsum[m]
        out[c][~m] = 0.0
    return out, m


def velocity_spectrum(sim, rmax, ng=64):
    P = cp.asnumpy(sim.pos); V = cp.asnumpy(sim.vel)
    c = P.mean(0)
    r = np.linalg.norm(P - c, axis=1)
    ok = r < rmax
    P = P[ok]; V = V[ok]
    L = 2.0 * rmax
    lo = c - rmax
    dx = L / ng
    grid, m = cic_grid(P, V, lo, dx, ng)
    # cosine taper so the periodic transform does not ring on the open edges
    win = np.ones(ng)
    nw = 6
    for i in range(nw):
        t = 0.5 * (1 - np.cos(np.pi * (i + 1) / (nw + 1)))
        win[i] = win[ng - 1 - i] = t
    W = win[:, None, None] * win[None, :, None] * win[None, None, :]
    for cc in range(3):
        grid[cc] = (grid[cc] - grid[cc][m].mean()) * W
    fk = np.fft.fftn(grid, axes=(1, 2, 3))
    k1 = np.fft.fftfreq(ng, d=1.0 / ng)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
    power = (np.abs(fk) ** 2).sum(0) / ng**6
    bins = np.arange(1, ng // 2)
    E = np.zeros(len(bins))
    for i, kb in enumerate(bins):
        sel = (kmag >= kb - 0.5) & (kmag < kb + 0.5)
        if sel.sum():
            E[i] = power[sel].mean() * 4 * np.pi * kb**2
    return bins, E, L


def run(mach=5.5, zeta=1.0, n_per_dim=58, box=4.0, t_end=2.2, tag="sol"):
    p, sp = IC.lattice_box(n_per_dim, box, seed=11, jitter=0.35)
    T = 10.0
    cfg = Config(name=f"turb_{tag}", mass=1.0 * box**3, radius=box / 2, temperature=T,
                 n_particles=len(p), mach=mach, zeta=zeta, drive=True,
                 gravity=False, dt_max=0.01, outdir=f"runs/turb_{tag}",
                 rho_sink=1e12, log_every=5000, cfl=0.25)
    sim = Simulation(cfg, verbose=False).initialise(pos=p - box / 2)
    cs = sim.cs
    print(f"  box {box} pc, N {len(p)}, cs {cs:.4f}, target Mach {mach}, "
          f"T_corr {sim.Tcorr:.2f} Myr, cs*T_corr {cs*sim.Tcorr:.2f} pc")
    hist = []
    while sim.t < t_end:
        sim.step()
        if sim.step_count % 25 == 0:
            sig, mu = pdf_stats(sim, 0.42 * box)
            vr = float(cp.sqrt((sim.pmass[:, None] * sim.vel ** 2).sum() / sim.pmass.sum()))
            hist.append((sim.t, sig, vr / cs))
    hist = np.array(hist)
    print("   t/Myr   sigma_s   Mach")
    for row in hist[::max(1, len(hist) // 8)]:
        print(f"   {row[0]:6.2f}   {row[1]:6.3f}   {row[2]:5.2f}")
    # measure during the developed phase: after ~1 turbulent turnover the
    # statistics are stationary, before the (unbound, open-box) cloud has
    # dispersed appreciably
    tail = hist[(hist[:, 0] > 0.55) & (hist[:, 0] < 1.8)]
    sig = float(np.median(tail[:, 1])); mach_r = float(np.median(tail[:, 2]))
    b_eff = np.sqrt(max(np.exp(sig**2) - 1, 1e-6)) / mach_r
    print(f"  sigma_s = {sig:.3f} at Mach {mach_r:.2f}  -> b_eff = {b_eff:.3f} "
          f"(literature: 0.33 solenoidal, 1.0 compressive)")
    kb, E, L = velocity_spectrum(sim, 0.40 * box, ng=64)
    good = (kb >= 2) & (kb <= 8) & (E > 0)
    sl = np.polyfit(np.log(kb[good]), np.log(E[good]), 1)[0]
    print(f"  E(k) slope 2<=k<=8: {sl:+.2f} (literature -2.0)")
    return dict(sig=sig, mach=mach_r, b=b_eff, slope=sl, hist=hist)


if __name__ == "__main__":
    print("solenoidal forcing (zeta=1):")
    r1 = run(zeta=1.0, tag="sol")
    print("compressive forcing (zeta=0):")
    r0 = run(zeta=0.0, tag="comp")
    print(f"\n  ratio sigma_rho(comp)/sigma_rho(sol) = "
          f"{np.sqrt(np.exp(r0['sig']**2)-1)/np.sqrt(np.exp(r1['sig']**2)-1):.2f}"
          f"   (Federrath et al. 2010: ~3)")
