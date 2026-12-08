"""Initial conditions: particle lattices, Bonnor-Ebert spheres, turbulence."""
from __future__ import annotations

import numpy as np

from . import units as U


# --------------------------------------------------------------------------
# Particle placement
# --------------------------------------------------------------------------
def lattice_sphere(n_target: int, radius: float, seed: int = 0,
                   jitter: float = 0.25, taper: float = 1.0):
    """A near-uniform sphere of particles on a jittered cubic lattice.

    A lattice (rather than random sampling) matters: Poisson noise would seed
    spurious acoustic modes and bias the initial SPH density estimate.  The
    count is trimmed to exactly ``n_target``; the caller sets the particle mass
    from the true count.
    """
    rng = np.random.default_rng(seed)
    nd = int(np.ceil((6.0 * n_target / np.pi) ** (1.0 / 3.0)))
    sp = 2.0 * radius / nd
    xs = (np.arange(nd) + 0.5) * sp - radius
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    r = np.linalg.norm(pts, axis=1)
    pts = pts[r < radius]
    if taper < 1.0:
        # smooth density cutoff over the outer shell: a hard edge makes the
        # outermost layer (which has neighbours on one side only) blow off at
        # many times the sound speed and destroys the global time step.
        rr = np.linalg.norm(pts, axis=1) / radius
        p_acc = 1.0 / (1.0 + (rr / taper) ** 12)
        keep = rng.random(len(pts)) < p_acc
        pts = pts[keep]
    pts = pts + rng.uniform(-jitter, jitter, pts.shape) * sp
    return pts.astype(np.float32), sp


def cloud_in_ambient(n_cloud: int, radius: float, rho_ratio: float = 30.0,
                     r_env_factor: float = 2.2, r_bound_factor: float = 1.80,
                     seed: int = 0, jitter: float = 0.05):
    """Equal-mass dense sphere embedded in a pressure-matched warm ambient shell.

    Follows Price & Bate (2007) / Wurster et al. (2016) Phantom isolated-cloud
    setups so magnetic field lines never terminate in vacuum:
      - ptype == 0: dense cloud gas (r < R), density rho_0, T = T_0
      - ptype == 2: free warm ambient WNM (R <= r < R_bound), rho_0 / rho_ratio,
                    T = rho_ratio * T_0 (exact thermal pressure match P_amb = P_0)
      - ptype == 1: pinned outer boundary shell (R_bound <= r < R_env), fixed
                    pos/vel/B0/T_amb providing continuous B_0 and exact P_ext

    Returns ``(pos, ptype, n_cloud_actual, sp_cloud)``.
    """
    rng = np.random.default_rng(seed)
    # 1. Dense cloud sphere (uniform lattice, no density taper needed)
    nd_c = int(np.ceil((6.0 * n_cloud / np.pi) ** (1.0 / 3.0)))
    sp_c = 2.0 * radius / nd_c
    xs = (np.arange(nd_c) + 0.5) * sp_c - radius
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    p_c = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    p_c = p_c[np.linalg.norm(p_c, axis=1) < radius]
    p_c = p_c + rng.uniform(-jitter, jitter, p_c.shape) * sp_c
    # Keep cloud particles strictly inside R after jitter
    rc = np.linalg.norm(p_c, axis=1)
    p_c = p_c[rc < radius]
    nc = len(p_c)

    # 2. Equal-mass ambient lattice with spacing sp_a = sp_c * rho_ratio^(1/3)
    r_env = float(r_env_factor * radius)
    r_bound = float(r_bound_factor * radius)
    sp_a = sp_c * (float(rho_ratio) ** (1.0 / 3.0))
    nd_a = int(np.ceil(2.0 * r_env / sp_a))
    xa = (np.arange(nd_a) + 0.5) * sp_a - 0.5 * nd_a * sp_a
    Xa, Ya, Za = np.meshgrid(xa, xa, xa, indexing="ij")
    p_a = np.stack([Xa.ravel(), Ya.ravel(), Za.ravel()], axis=1)
    ra = np.linalg.norm(p_a, axis=1)
    sel_a = (ra >= radius) & (ra < r_env)
    p_a = p_a[sel_a]
    p_a = p_a + rng.uniform(-0.05, 0.05, p_a.shape) * sp_a
    ra = np.linalg.norm(p_a, axis=1)
    keep_a = (ra >= radius * 1.001) & (ra < r_env)
    p_a = p_a[keep_a]
    ra = ra[keep_a]

    pt_c = np.zeros(nc, dtype=np.int8)
    pt_a = np.where(ra >= r_bound, np.int8(1), np.int8(2)).astype(np.int8)

    pos = np.concatenate([p_c, p_a], axis=0).astype(np.float32)
    ptype = np.concatenate([pt_c, pt_a], axis=0)
    return pos, ptype, nc, float(sp_c)


def lattice_box(n_per_dim: int, box: float, seed: int = 0, jitter: float = 0.1):
    """Uniform cube of particles (used for 1-D hydro tests)."""
    rng = np.random.default_rng(seed)
    sp = box / n_per_dim
    xs = (np.arange(n_per_dim) + 0.5) * sp
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=1)
    pts = pts + rng.uniform(-jitter, jitter, pts.shape) * sp
    return pts.astype(np.float32), sp


# --------------------------------------------------------------------------
# Bonnor-Ebert sphere (Ebert 1955; Bonnor 1956)
# --------------------------------------------------------------------------
def be_profile(xi_max: float = 6.4510, nsteps: int = 40000):
    """Integrate the isothermal Lane-Emden equation

        d^2 psi / d xi^2 + (2/xi) d psi / d xi = exp(-psi),  psi(0)=psi'(0)=0

    Returns (xi, psi, dpsi/dxi).  Density is rho = rho_c exp(-psi) and the
    enclosed mass is m(xi) = xi^2 dpsi/dxi (in units 4 pi rho_c a^3).
    """
    xi = np.zeros(nsteps)
    psi = np.zeros(nsteps)
    u = np.zeros(nsteps)
    x0 = 1e-6
    h = (xi_max - x0) / (nsteps - 1)

    def f(x, p, q):
        return q, np.exp(-p) - 2.0 * q / x

    x, p, q = x0, x0**2 / 6.0, x0 / 3.0
    for i in range(nsteps):
        xi[i], psi[i], u[i] = x, p, q
        k1p, k1q = f(x, p, q)
        k2p, k2q = f(x + 0.5 * h, p + 0.5 * h * k1p, q + 0.5 * h * k1q)
        k3p, k3q = f(x + 0.5 * h, p + 0.5 * h * k2p, q + 0.5 * h * k2q)
        k4p, k4q = f(x + h, p + h * k3p, q + h * k3q)
        p += h / 6.0 * (k1p + 2 * k2p + 2 * k3p + k4p)
        q += h / 6.0 * (k1q + 2 * k2q + 2 * k3q + k4q)
        x += h
    return xi, psi, u


BE_XI_CRIT = 6.4510   # critical dimensionless radius (M_BE = 1.18 c_s^4 / sqrt(G^3 P_ext))


def bonnor_ebert(n_target: int, T: float, rho_c: float,
                 xi_max: float = BE_XI_CRIT, seed: int = 0):
    """Sample particles from a Bonnor-Ebert sphere.

    A *uniform lattice* is mapped radially onto the BE profile by matching
    enclosed mass fractions (a lattice at radius u encloses u^3 of the mass).
    Rejection sampling would instead leave Poisson noise (~1/sqrt(N_ngb) ~ 10 %)
    in the density field, which seeds spurious acoustic modes and makes an
    equilibrium test meaningless.

    Parameters
    ----------
    T     : gas temperature [K]
    rho_c : central density [Msun/pc^3]
    """
    cs = U.cs_from_T(T)
    xi, psi, u = be_profile(xi_max)
    mdim = xi[-1] ** 2 * u[-1]
    a = cs / np.sqrt(4.0 * np.pi * U.G * rho_c)      # scale length
    R = a * xi[-1]
    M = mdim * 4.0 * np.pi * rho_c * a**3

    frac = xi**2 * u
    frac = frac / frac[-1]
    pts, sp = lattice_sphere(n_target, 1.0, seed=seed, jitter=0.0)
    rad = np.linalg.norm(pts, axis=1)
    r_new = np.interp(rad**3, frac, a * xi)
    pos = pts * (r_new / np.maximum(rad, 1e-12))[:, None]
    m_p = M / len(pos)
    return dict(pos=pos.astype(np.float32), m_p=float(m_p), M=float(M),
                R=float(R), rho_c=float(rho_c), cs=float(cs),
                a=float(a), xi=xi, psi=psi)


def be_radial_profile(xi_max: float = BE_XI_CRIT):
    """(r/R, rho/rho_c, M(<r)/M) for validation."""
    xi, psi, u = be_profile(xi_max)
    menc = xi**2 * u
    return xi / xi[-1], np.exp(-psi), menc / menc[-1]


# --------------------------------------------------------------------------
# Turbulence
# --------------------------------------------------------------------------
def turbulent_velocity(pos, box, sigma, zeta=0.5, seed=0, ngrid=128,
                       kmin=1.0, kmax=3.0, slope=2.0):
    """Random solenoidal/compressive velocity field with E(k) ~ k^-slope.

    Built by filtering three independent white-noise fields in Fourier space
    and applying the projection operator (Federrath, Klessen & Schmidt 2008)

        P_ij(k) = zeta delta_ij + (1 - 2 zeta) k_i k_j / |k|^2

    zeta = 1 -> purely solenoidal, 0 -> purely compressive, 0.5 -> natural mix.
    Mode amplitudes follow a paraboloid envelope over kmin <= |k| <= kmax, so
    energy is injected on the largest scales (k = 1-3, peaking at k = 2).
    """
    rng = np.random.default_rng(seed)
    ng = ngrid
    k1 = np.fft.fftfreq(ng, d=1.0 / ng)
    KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
    kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
    kmag_safe = np.where(kmag > 0, kmag, 1.0)

    amp = np.zeros_like(kmag)
    sel = (kmag >= kmin) & (kmag <= kmax)
    # 3-D shell-integrated energy spectrum is E(k) = 4 pi k^2 |v_k|^2 ~ k^-slope
    # -> |v_k| ~ k^(-(slope + 2)/2)
    amp[sel] = kmag_safe[sel] ** (-0.5 * (slope + 2.0))
    if kmax > kmin:
        kc = 0.5 * (kmin + kmax)
        amp[sel] *= np.clip(1.0 - ((kmag[sel] - kc) / (0.5 * (kmax - kmin))) ** 2, 0, 1)

    khat = np.stack([KX, KY, KZ], axis=-1) / kmag_safe[..., None]
    kikj = khat[..., :, None] * khat[..., None, :]
    P = zeta * np.eye(3)[None, None, None] + (1.0 - 2.0 * zeta) * kikj
    P = np.moveaxis(P, (-2, -1), (0, 1))        # -> (3,3,nx,ny,nz)

    vk = np.zeros((3, ng, ng, ng), dtype=np.complex128)
    for c in range(3):
        wn = rng.normal(size=(ng, ng, ng))
        vk[c] = np.fft.fftn(wn) * amp      # white noise -> power-law spectrum
    vk = np.einsum("ij...,j...->i...", P, vk)   # apply projection once
    v = np.real(np.fft.ifftn(vk, axes=(1, 2, 3)))

    # trilinear sample at particle positions
    dx = box / ng
    idx = np.floor(pos / dx).astype(int) % ng
    fx = pos / dx - np.floor(pos / dx)
    x0, y0, z0 = idx[:, 0], idx[:, 1], idx[:, 2]
    x1, y1, z1 = (x0 + 1) % ng, (y0 + 1) % ng, (z0 + 1) % ng
    wx, wy, wz = fx[:, 0], fx[:, 1], fx[:, 2]
    out = np.zeros((pos.shape[0], 3))
    for c in range(3):
        f = v[c]
        c00 = f[x0, y0, z0] * (1 - wx) + f[x1, y0, z0] * wx
        c01 = f[x0, y1, z0] * (1 - wx) + f[x1, y1, z0] * wx
        c10 = f[x0, y0, z1] * (1 - wx) + f[x1, y0, z1] * wx
        c11 = f[x0, y1, z1] * (1 - wx) + f[x1, y1, z1] * wx
        c0 = c00 * (1 - wy) + c01 * wy
        c1 = c10 * (1 - wy) + c11 * wy
        out[:, c] = c0 * (1 - wz) + c1 * wz
    out -= out.mean(axis=0)
    rms = np.sqrt((out**2).sum(axis=1).mean())
    out *= sigma / max(rms, 1e-12)
    return out.astype(np.float32)
