"""Equation of state: gas temperature as a function of density.

The barotropic approximation for star-forming gas follows the standard
opacity-limited piecewise polytrope (Larson 1969; Bate 1998; Masunaga &
Inutsuka 2000; Machida et al. 2006): the gas is isothermal while optically
thin to dust thermal radiation, stiffens adiabatically once dust becomes
optically thick (rho_1 ~ 1e-13 g/cm^3, n_H ~ 4.3e10 cm^-3 -> first core),
softens during H2 dissociation near T ~ 2000 K (rho_2 ~ 5.7e-8 g/cm^3,
n_H ~ 2.4e16 cm^-3 -> second collapse), and re-stiffens once H2 is fully
dissociated into atomic/ionised gas (rho_3 ~ 1e-3 g/cm^3, n_H ~ 4.3e20 cm^-3).

    T = T0                         n <= N1
    T = T0 (n/N1)^(gamma1-1)       N1 < n <= N2      gamma1 = 1.40  (first core)
    T = T2 (n/N2)^(gamma2-1)       N2 < n <= N3      gamma2 = 1.10  (H2 dissoc.)
    T = T3 (n/N3)^(gamma3-1)       n > N3            gamma3 = 5/3   (atomic/ion)

This is a barotropic EOS, not a non-equilibrium cooling function: it has no
explicit heating/cooling rates and cannot capture transient shock heating,
but it reproduces the physical opacity limit for fragmentation.
"""
from __future__ import annotations

import numpy as np

from . import units as U

T0 = 10.0                # K, optically thin molecular-cloud floor
# rho_1 = 1e-13 g/cm^3 -> n_H = rho_1 / (MU_H * M_H) ~ 4.27e10 cm^-3
N1 = 1.0e-13 / (U.MU_H * U.M_H)        # ~4.27e10 cm^-3, dust optically thick
G1 = 1.40                              # diatomic H2 first hydrostatic core
# T reaches 2000 K (H2 dissociation onset) at N2 = N1 * (2000/10)^(1/0.4)
N2 = N1 * (2000.0 / T0) ** (1.0 / (G1 - 1.0))   # ~2.42e16 cm^-3
G2 = 1.10                              # H2 dissociation (second collapse)
# rho_3 = 1e-3 g/cm^3 -> H2 dissociation complete
N3 = 1.0e-3 / (U.MU_H * U.M_H)         # ~4.27e20 cm^-3
G3 = 5.0 / 3.0                         # monatomic / ionised second core

T1 = T0
T2 = T1 * (N2 / N1) ** (G1 - 1.0)      # 2000 K
T3 = T2 * (N3 / N2) ** (G2 - 1.0)      # ~5310 K


def T_of_nH(nH, T0_val: float = T0):
    """Temperature [K] for hydrogen number density nH [cm^-3] (array-safe)."""
    nH = np.maximum(np.asarray(nH, dtype=np.float64), 1e-30)
    t1 = float(T0_val)
    t2 = t1 * (N2 / N1) ** (G1 - 1.0)
    t3 = t2 * (N3 / N2) ** (G2 - 1.0)
    T = np.full_like(nH, t1)
    m2 = (nH > N1) & (nH <= N2)
    T[m2] = t1 * (nH[m2] / N1) ** (G1 - 1.0)
    m3 = (nH > N2) & (nH <= N3)
    T[m3] = t2 * (nH[m3] / N2) ** (G2 - 1.0)
    m4 = nH > N3
    T[m4] = t3 * (nH[m4] / N3) ** (G3 - 1.0)
    return T


def T_of_rho(rho, T0_val: float = T0):
    """Temperature [K] for mass density rho [Msun/pc^3]."""
    return T_of_nH(U.nH_from_rho(np.asarray(rho)), T0_val=T0_val)


def cs2_of_T(T):
    """Isothermal sound speed squared k_B T / (mu m_H) in (pc/Myr)^2."""
    return (U.K_B * np.asarray(T) / (U.MU_MOL * U.M_H)) * (U.CMS_TO_PCMYR ** 2)


def cs2_of_rho(rho, T0_val: float = T0):
    """Isothermal sound speed squared P/rho in (pc/Myr)^2."""
    return cs2_of_T(T_of_rho(rho, T0_val=T0_val))


def gamma_eff(rho):
    """Effective polytropic index d ln P / d ln rho for the barotropic law."""
    n = U.nH_from_rho(np.asarray(rho))
    g = np.ones_like(n, dtype=np.float64)
    g[(n > N1) & (n <= N2)] = G1
    g[(n > N2) & (n <= N3)] = G2
    g[n > N3] = G3
    return g


def summary():
    """Text table of the EOS segments, for the report."""
    return [
        ("optically thin", f"n_H < {N1:.1e}", T1, 1.0),
        ("first core (thick)", f"{N1:.1e} < n_H < {N2:.1e}", T2, G1),
        ("H2 dissociation", f"{N2:.1e} < n_H < {N3:.1e}", T3, G2),
        ("atomic / ionised", f"n_H > {N3:.1e}", None, round(G3, 2)),
    ]


# ---------------------------------------------------------------------------
# Array-module-agnostic versions (numpy or cupy) for the GPU force kernel.
# ---------------------------------------------------------------------------
N_PER_RHO = U.MSUN_G / (U.MU_H * U.M_H * U.PC_CM ** 3)   # nH = rho * N_PER_RHO


def _T_of_rho_xp(rho, xp, T0_val: float = T0):
    nH = xp.maximum(rho.astype(xp.float64) * N_PER_RHO, 1e-30)
    t1 = float(T0_val)
    t2 = t1 * (N2 / N1) ** (G1 - 1.0)
    t3 = t2 * (N3 / N2) ** (G2 - 1.0)
    T = xp.full_like(nH, t1)
    T = xp.where((nH > N1) & (nH <= N2), t1 * (nH / N1) ** (G1 - 1.0), T)
    T = xp.where((nH > N2) & (nH <= N3), t2 * (nH / N2) ** (G2 - 1.0), T)
    T = xp.where(nH > N3, t3 * (nH / N3) ** (G3 - 1.0), T)
    return T.astype(rho.dtype)


def _cs2_of_T_xp(T, xp):
    return (U.K_B * T / (U.MU_MOL * U.M_H)) * (U.CMS_TO_PCMYR ** 2)


def _gamma_eff_xp(rho, xp):
    nH = rho.astype(xp.float64) * N_PER_RHO
    g = xp.ones_like(nH)
    g = xp.where((nH > N1) & (nH <= N2), G1, g)
    g = xp.where((nH > N2) & (nH <= N3), G2, g)
    g = xp.where(nH > N3, G3, g)
    return g.astype(rho.dtype)


def T_of_rho_cupy(rho, T0_val: float = T0):
    import cupy as cp
    return _T_of_rho_xp(rho, cp, T0_val=T0_val)


def cs2_of_T_cupy(T):
    import cupy as cp
    return _cs2_of_T_xp(T, cp).astype(cp.float32)


def cs2_of_rho_cupy(rho, T0_val: float = T0):
    import cupy as cp
    return _cs2_of_T_xp(_T_of_rho_xp(rho, cp, T0_val=T0_val), cp).astype(cp.float32)


def gamma_eff_cupy(rho):
    import cupy as cp
    return _gamma_eff_xp(rho, cp)
