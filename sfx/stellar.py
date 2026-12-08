"""Sub-grid protostellar evolution: temperature, contraction, fusion ignition.

The simulation resolves the gas down to ~0.01 pc; a sink particle stands in for
everything below that, which includes the protostar itself.  This module evolves
one number per sink -- its radius -- so the code can report a central
temperature and say whether and when hydrogen fusion starts.

Model
-----
1. Central temperature from the virial theorem for a polytrope,

       T_c = 1.1 * G M mu_c m_H / (k_B R)          mu_c = 0.62

   calibrated so that (M, R) = (1, 1) Msun/Rsun gives T_c = 1.577e7 K, the
   solar value.  T_c is reported as a diagnostic; fusion ignition itself is
   defined as reaching the zero-age main sequence with M above the empirical
   hydrogen-burning limit of 0.08 Msun (Chabrier & Baraffe 2000), because the
   T_c = 1e7 K rule of thumb only holds for solar-type stars -- very low-mass
   stars burn hydrogen at T_c ~ 5e6 K.

2. Contraction at constant mass on the Kelvin-Helmholtz time,

       t_KH = G M^2 / (R L),      dR/dt = -R / t_KH

   with L = L_acc + L_phot, L_acc = G M Mdot / R (accretion shock luminosity)
   and L_phot = 4 pi R^2 sigma T_eff^4 with T_eff = 4000 K, the typical cool
   photosphere of an accreting protostar.  Contraction stops at the
   zero-age-main-sequence radius, R_ZAMS(M) = M^0.8 (M < 1.5) normalised to
   M^0.6 above, from the Demircan & Kahraman (1991) fits.

3. Hydrogen ignites when T_c reaches 1e7 K.  For a 1 Msun object that happens
   at R = 1.57 Rsun, i.e. near the end of contraction.

Caveats, stated plainly: this is not a stellar evolution code.  It has no
deuterium burning, no mass loss, no rotation, no PMS tracks, and the accretion
luminosity assumes a spherical shock.  It is accurate to a factor of a few in
t_KH and will get the *ordering* of events right -- which is what the report
uses it for.
"""
from __future__ import annotations

import numpy as np

from . import units as U

R_SUN = 6.957e10        # cm
L_SUN = 3.828e33        # erg/s
T_SUN_C = 1.577e7       # K, solar central temperature
T_IGN = 1.0e7           # K, hydrogen ignition (solar-type rule of thumb)
T_IGN_EFF = 8.0e6       # K, core temperature that sustains pp burning
                        # at the low-mass end (T_c ~ 5-9e6 K there)
MU_C = 0.62             # mean molecular weight, fully ionised
T_EFF = 4000.0          # K, protostellar photosphere
SIGMA_SB = 5.670374419e-5

M_MIN_IGNITE = 0.085    # Msun, hydrogen-burning limit (emergent, see module doc)


def zams_radius(m):
    """Zero-age main sequence radius [Rsun] for mass m [Msun]."""
    m = np.maximum(np.asarray(m, dtype=np.float64), 1e-3)
    r_lo = m ** 0.8
    r_hi = (1.5 ** 0.8) * (m / 1.5) ** 0.6
    return np.where(m < 1.5, r_lo, r_hi)


def central_temperature(m, r):
    """Central temperature [K] for mass m [Msun] and radius r [Rsun]."""
    m_cgs = np.asarray(m) * U.MSUN_G
    r_cgs = np.asarray(r) * R_SUN
    return 1.1 * U.G_CGS * m_cgs * MU_C * U.M_H / (U.K_B * r_cgs)


def radius_for_ignition(m):
    """Radius [Rsun] at which a mass m [Msun] reaches T_c = 1e7 K."""
    m_cgs = np.asarray(m) * U.MSUN_G
    r_cgs = 1.1 * U.G_CGS * m_cgs * MU_C * U.M_H / (U.K_B * T_IGN)
    return r_cgs / R_SUN


def luminosity(m, r, mdot_yr):
    """Total luminosity [Lsun] = accretion shock + internal/photospheric.

    Parameters
    ----------
    m       : mass [Msun]
    r       : radius [Rsun]
    mdot_yr : accretion rate [Msun / yr]
    """
    m_cgs = np.asarray(m, dtype=np.float64) * U.MSUN_G
    r_cgs = np.maximum(np.asarray(r, dtype=np.float64), 1e-3) * R_SUN
    mdot_cgs = np.maximum(np.asarray(mdot_yr, dtype=np.float64), 0.0) * U.MSUN_G / U.YR_S
    l_acc = (U.G_CGS * m_cgs * mdot_cgs / r_cgs) / L_SUN
    # Cool Hayashi photosphere for bloated protostars, transitioning smoothly
    # to the main-sequence luminosity L(M) for hotter/more-massive stars.
    l_ph = (4.0 * np.pi * r_cgs ** 2 * SIGMA_SB * T_EFF ** 4) / L_SUN
    l_int = np.maximum(l_ph, internal_luminosity(m))
    return l_acc + l_int


def internal_luminosity(m):
    """Luminosity [Lsun] available to radiate the binding energy away.

    Uses the main-sequence L(M) relation (L ~ M^3.5 above 1 Msun, M^2.5 below)
    rather than a fixed 4000 K photosphere: a massive protostar has a hot
    photosphere, and a fixed cool T_eff underestimates its luminosity by orders
    of magnitude, stretching its contraction to tens of Myr.
    """
    m = np.maximum(np.asarray(m, dtype=np.float64), 1e-3)
    return np.where(m >= 1.0, m ** 3.5, m ** 2.5)


# ZAMS Lyman-continuum ionizing photon rate Q_H [s^-1] vs mass [Msun]
# (Vacca et al. 1996; Martins et al. 2005; Dale et al. 2012)
_QH_MASS = np.array([5.0, 8.0, 12.0, 15.0, 20.0, 30.0, 50.0, 100.0], dtype=np.float64)
_QH_LOG10 = np.array([42.5, 45.0, 47.0, 48.2, 48.7, 49.1, 49.6, 50.0], dtype=np.float64)


def ionizing_photon_rate(m):
    """Lyman-continuum ionizing photon rate Q_H [photons / s] for mass m [Msun].

    Zero below 5 Msun; smoothly interpolates Martins et al. (2005) / Vacca et al.
    (1996) OB ZAMS calibrations above 5 Msun.
    """
    m_arr = np.asarray(m, dtype=np.float64)
    log_q = np.interp(np.log10(np.maximum(m_arr, 1e-3)),
                      np.log10(_QH_MASS), _QH_LOG10)
    q = np.where(m_arr >= 5.0, 10.0 ** log_q, 0.0)
    return q


def wind_momentum_rate(m):
    """Line-driven OB stellar wind momentum rate dp_w/dt [Msun pc / Myr^2].

    Follows Vink, de Koter & Lamers (2001) / Grudic et al. (2021) radiation-
    driven scaling dp_w/dt = eta_w * L_MS / c for M >= 8 Msun.
    """
    m_arr = np.asarray(m, dtype=np.float64)
    l_ms = internal_luminosity(m_arr)
    eta_w = np.clip(0.05 * (np.maximum(l_ms, 1.0) / 1.0e4) ** 0.25, 0.0, 1.0)
    # L / c in CGS [g cm s^-2] -> code [Msun pc Myr^-2]
    c_cgs = 2.99792458e10
    pdot_cgs = eta_w * l_ms * L_SUN / c_cgs
    cgs_to_code = (U.MYR_S ** 2) / (U.MSUN_G * U.PC_CM)
    return np.where(m_arr >= 8.0, pdot_cgs * cgs_to_code, 0.0)


def kelvin_helmholtz_time(m, r, mdot=0.0):
    """Contraction timescale [Myr].

    Accretion luminosity is excluded: it is radiated in the accretion shock and
    in reality keeps a protostar swollen.  Using total luminosity made a
    0.4 Msun sink reach the ZAMS in 1.6 Myr instead of ~100 Myr.
    """
    m_cgs = np.asarray(m) * U.MSUN_G
    r_cgs = np.asarray(r) * R_SUN
    L = internal_luminosity(m) * L_SUN
    return (U.G_CGS * m_cgs ** 2 / (r_cgs * L)) / U.MYR_S


def initial_radius(m):
    """Bloated radius [Rsun] a sink starts with when it first forms."""
    return np.clip(3.0 * np.asarray(m) ** 0.5, 0.5, 60.0)


def classify(m, mdot_yr, tc, r=None):
    """Formation stage for a single object.

    Parameters
    ----------
    m       : mass [Msun]
    mdot_yr : accretion rate [Msun / yr]
    tc      : central temperature [K]

    Ignition = contracted onto the ZAMS with enough mass to sustain hydrogen
    burning (or massive protostar reaching CNO ignition T_c >= 1.8e7 K).
    """
    if m < M_MIN_IGNITE:
        return "substellar"
    # Ignition is defined relative to the ZAMS: an object is a star once its
    # core is within ~10 % of the ZAMS central temperature for its mass
    # (massive protostars get there while still accreting, low-mass ones only
    # at the end of contraction).
    if tc >= 0.9 * float(central_temperature(m, zams_radius(m))):
        return "H-burning"
    # massive protostars light the CNO cycle (~1.8e7 K) while still accreting
    # and bloated, long before they contract onto the ZAMS
    if m >= 8.0 and tc >= 1.8e7:
        return "H-burning"
    if mdot_yr > 1e-7:
        return "protostar (accreting)"
    return "PMS (contracting)"


STAGE_COLOURS = {
    "substellar": (150, 150, 170),
    "protostar (accreting)": (255, 190, 90),
    "PMS (contracting)": (120, 220, 255),
    "H-burning": (255, 120, 120),
}


class ProtostarTracker:
    """Per-sink radius evolution and the derived stellar quantities."""

    def __init__(self, n=0):
        self.radius = np.zeros(n, dtype=np.float64)
        self.mdot = np.zeros(n, dtype=np.float64)
        self._last_mass = np.zeros(n, dtype=np.float64)

    def grow(self):
        self.radius = np.append(self.radius, 0.0)
        self.mdot = np.append(self.mdot, 0.0)
        self._last_mass = np.append(self._last_mass, 0.0)

    def seed(self, idx, mass):
        self.radius[idx] = float(initial_radius(mass))
        self._last_mass[idx] = float(mass)

    def drop(self, keep):
        self.radius = self.radius[keep]
        self.mdot = self.mdot[keep]
        self._last_mass = self._last_mass[keep]

    def merge(self, keep_idx, drop_idx, m_new):
        """Update radius and mass bookkeeping when sink drop_idx merges into keep_idx."""
        r_merged = max(float(self.radius[keep_idx]),
                       float(self.radius[drop_idx]),
                       float(initial_radius(m_new)))
        self.radius[keep_idx] = r_merged
        self._last_mass[keep_idx] = float(m_new)

    def evolve(self, dt, mass):
        """Advance every radius by one step of accretion inflation + KH contraction."""
        m = np.asarray(mass, dtype=np.float64)
        m_old = np.maximum(self._last_mass, 1e-6)
        dm = np.maximum(m - self._last_mass, 0.0)
        md = dm / max(dt, 1e-12)   # Msun / Myr
        # Time-based EMA smoothing (tau = 0.02 Myr) so mdot is independent of dt
        w = 1.0 - np.exp(-max(dt, 0.0) / 0.02)
        self.mdot = (1.0 - w) * self.mdot + w * md
        self._last_mass = m.copy()

        r = np.maximum(self.radius, 1e-3)
        # Accreting protostars grow along the birthline rather than staying at
        # their tiny birth radius and prematurely hitting R_ZAMS(M_new).
        r_birth = initial_radius(m)
        grown = dm > 0.0
        r_acc = np.where(
            grown & (r < r_birth),
            np.minimum(r * np.sqrt(np.maximum(m, 1e-6) / m_old), r_birth),
            r,
        )
        tkh = np.maximum(kelvin_helmholtz_time(m, r_acc, self.mdot * 1e-6), 1e-6)
        r_new = r_acc * np.exp(-max(dt, 0.0) / tkh)
        # never contract inside the ZAMS radius
        r_new = np.maximum(r_new, zams_radius(m))
        self.radius = np.where(m > 0, r_new, 0.0)

    def quantities(self, mass):
        m = np.asarray(mass, dtype=np.float64)
        r = np.maximum(self.radius, 1e-3)
        tc = central_temperature(m, r)
        mdot_yr = self.mdot * 1e-6
        return dict(radius=r, tc=tc,
                    luminosity=luminosity(m, r, mdot_yr),
                    tkh=kelvin_helmholtz_time(m, r, mdot_yr),
                    mdot=self.mdot,
                    mdot_yr=mdot_yr,
                    ms_frac=tc / np.maximum(central_temperature(m, zams_radius(m)), 1.0),
                    stage=[classify(mm, dd, tt, rr)
                           for mm, dd, tt, rr in zip(m, mdot_yr, tc, r)],
                    r_ign=radius_for_ignition(m),
                    tc_zams=central_temperature(m, zams_radius(m)))


def census(mass, tbirth, t, tracker=None):
    """Summarise a sink population: counts per stage, extremes, ignition."""
    mass = np.asarray(mass, dtype=np.float64)
    if mass.size == 0:
        return dict(n=0, total=0.0, stages={}, n_ign=0, m_max=0.0,
                    m_med=0.0, closest=None, m_ign_total=0.0)
    q = tracker.quantities(mass) if tracker is not None else None
    stages = {}
    if q is not None:
        for s in q["stage"]:
            stages[s] = stages.get(s, 0) + 1
        n_ign = int(sum(1 for s in q["stage"] if s == "H-burning"))
    else:
        n_ign = 0
    out = dict(n=int(mass.size), total=float(mass.sum()),
               stages=stages, n_ign=n_ign,
               m_max=float(mass.max()), m_med=float(np.median(mass)),
               t=t)
    if q is not None:
        tc = q["tc"]
        i = int(np.argmax(tc))
        out["closest"] = dict(mass=float(mass[i]), tc=float(tc[i]),
                              stage=q["stage"][i], radius=float(q["radius"][i]),
                              tbirth=float(tbirth[i]) if tbirth is not None else 0.0,
                              mdot=float(q["mdot"][i]))
        out["m_ign_total"] = float(mass[mass >= M_MIN_IGNITE].sum())
    return out


def report_lines(mass, tbirth, t, tracker=None, top=8):
    """Human-readable report for a sink population."""
    mass = np.asarray(mass, dtype=np.float64)
    if mass.size == 0:
        return ["  no sink particles have formed yet"]
    c = census(mass, tbirth, t, tracker)
    L = []
    L.append(f"  {c['n']} objects, {c['total']:.1f} Msun total "
             f"(median {c['m_med']:.2f}, max {c['m_max']:.2f} Msun)")
    if c["stages"]:
        bits = ", ".join(f"{k}: {v}" for k, v in sorted(c["stages"].items()))
        L.append(f"  stages — {bits}")
    L.append(f"  hydrogen burning: {c['n_ign']} object(s) "
             f"(need M >= {M_MIN_IGNITE} Msun and contraction onto the ZAMS)")
    if tracker is not None:
        q = tracker.quantities(mass)
        order = np.argsort(-mass)[:top]
        L.append("      M[M☉]   Ṁ[M☉/yr]   R[R☉]    T_c[K]    stage")
        for i in order:
            L.append(f"      {mass[i]:6.2f}  {q['mdot_yr'][i]:9.1e}  "
                     f"{q['radius'][i]:6.2f}  {q['tc'][i]:9.2e}  {q['stage'][i]}")
    return L
