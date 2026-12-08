"""Physical units and constants for the star-formation simulation.

Internal unit system (the standard choice for star-formation codes):

    length   [pc]
    mass     [Msun]
    time     [Myr]
    velocity [pc/Myr]   (1 km/s = 1.02271 pc/Myr)

Everything else is derived.  Keeping the numbers O(1) is important because the
whole solver runs in single precision on the GPU.
"""
from __future__ import annotations

import math

# --- CGS definitions -------------------------------------------------------
PC_CM = 3.0856775814913673e18
MSUN_G = 1.98840987e33
MYR_S = 3.15576e13
K_B = 1.380649e-16          # erg / K
M_H = 1.67262192369e-24     # g
G_CGS = 6.67430e-8          # cm^3 / g / s^2
SIGMA_SB = 5.670374419e-5   # erg / cm^2 / s / K^4

# --- Code units ------------------------------------------------------------
G = G_CGS * MSUN_G * MYR_S**2 / PC_CM**3      # pc^3 / (Msun Myr^2)  = 4.499e-3
YR_S = MYR_S / 1.0e6                          # Julian year in seconds = 3.15576e7
PCMYR_TO_CMS = PC_CM / MYR_S                  # 1 pc/Myr in cm/s
CMS_TO_PCMYR = MYR_S / PC_CM                  # 1 cm/s in pc/Myr
KMS_TO_PCMYR = 1.0e5 * MYR_S / PC_CM          # 1.02271
PCMYR_TO_KMS = 1.0 / KMS_TO_PCMYR

# mean molecular weight per free particle for molecular gas (H2 + He, n_He/n_H = 0.1):
#   mu = (1 + 4*0.1) / (0.5 + 0.1) = 1.4 / 0.6 = 2.333 -> 2.34 with metals
MU_MOL = 2.34
# mean mass per H nucleus including helium (n_He/n_H = 0.1 -> 1 + 4*0.1 = 1.40;
# used to convert mass density rho <-> hydrogen nuclei number density n_H)
MU_H = 1.40
# mean molecular weight per particle for neutral atomic gas
MU_ATOMIC = 1.27


def cs_from_T(T: float, mu: float = MU_MOL) -> float:
    """Sound speed in pc/Myr for isothermal gas at temperature T [K]."""
    return math.sqrt(K_B * T / (mu * M_H)) / 1.0e5 * KMS_TO_PCMYR


def T_from_cs(cs: float, mu: float = MU_MOL) -> float:
    """Inverse of :func:`cs_from_T`."""
    v = cs / KMS_TO_PCMYR * 1.0e5
    return v * v * mu * M_H / K_B


_RHO_PER_NH = MU_H * M_H * PC_CM**3 / MSUN_G
_NH_PER_RHO = 1.0 / _RHO_PER_NH


def rho_from_nH(nH: float) -> float:
    """Mass density [Msun/pc^3] from hydrogen number density [cm^-3]."""
    return nH * _RHO_PER_NH


def nH_from_rho(rho: float) -> float:
    """Hydrogen number density [cm^-3] from mass density [Msun/pc^3]."""
    return rho * _NH_PER_RHO


def free_fall_time(rho: float) -> float:
    """Free-fall time [Myr] for density rho [Msun/pc^3]."""
    return math.sqrt(3.0 * math.pi / (32.0 * G * rho))


def jeans_length(cs: float, rho: float) -> float:
    """Jeans length [pc] (Jeans 1902): lambda_J = c_s sqrt(pi/(G rho))."""
    return cs * math.sqrt(math.pi / (G * rho))


def jeans_mass(cs: float, rho: float) -> float:
    """Jeans mass [Msun] using M_J = (4pi/3) rho (lambda_J/2)^3."""
    lam = jeans_length(cs, rho)
    return (4.0 * math.pi / 3.0) * rho * (0.5 * lam) ** 3


def jeans_mass_standard(cs: float, rho: float) -> float:
    """Jeans mass with the 'standard' prefactor pi^(5/2)/(6 G^1.5 rho^0.5)."""
    return math.pi**2.5 * cs**3 / (6.0 * G**1.5 * math.sqrt(rho))


# --- Magnetic units (Heaviside-Lorentz code units with mu_0 = 1) -----------
# Magnetic pressure is 0.5 * B_code^2 [Msun / (pc Myr^2)] = B_G^2 / (8 pi) [erg/cm^3]
# Alfven speed is v_A = |B_code| / sqrt(rho_code) [pc / Myr]
B_G_TO_CODE = math.sqrt(PC_CM * (MYR_S ** 2) / (4.0 * math.pi * MSUN_G))  # 3.50688e5 code / G
B_UG_TO_CODE = B_G_TO_CODE * 1.0e-6                                        # 0.350688 code / uG
B_CODE_TO_UG = 1.0 / B_UG_TO_CODE

# Non-ideal MHD physical constants for cold molecular gas (Shu 1983; Mouschovias 1991;
# Duffin & Pudritz 2008; Wurster, Price & Ayliffe 2014):
#   Ambipolar diffusion: eta_A = B^2 / (4 pi gamma_AD rho_n rho_i)
#   with gamma_AD = 3.5e13 cm^3 g^-1 s^-1 and rho_i = C_ion sqrt(rho_n)
#   (C_ion = 3e-16 g^1/2 cm^-3/2), floored by UV ionisation x_e,UV in diffuse gas.
GAMMA_AD_CGS = 3.5e13        # cm^3 / (g s)
C_ION_CGS = 3.0e-16          # g^(1/2) / cm^(3/2)
# Code-unit ambipolar coefficient: eta_A [pc^2/Myr] = K_AD * B_code^2 / rho_code^(3/2)
K_AD = (PC_CM ** 1.5) / (GAMMA_AD_CGS * C_ION_CGS * math.sqrt(MSUN_G) * MYR_S)
# Conversion from CGS diffusivity [cm^2/s] to code units [pc^2/Myr]
DIFF_CGS_TO_CODE = MYR_S / (PC_CM ** 2)


def B0_for_mu_phi(mass: float, radius: float, mu_phi: float) -> float:
    """Uniform magnetic field [code units] giving mass-to-flux ratio mu_phi.

    Uses the Nakano & Nakamura (1978) / Crutcher (2012) critical ratio
    (M/Phi)_crit = 1 / (2 pi sqrt(G)) in CGS, i.e. 1 / sqrt(pi G) in
    Heaviside-Lorentz code units:
        B_crit = sqrt(pi G) * M / (pi R^2)
    """
    sigma = mass / (math.pi * radius ** 2)
    b_crit = math.sqrt(math.pi * G) * sigma
    return b_crit / max(mu_phi, 1e-6)


def virial_parameter(sigma3d: float, R: float, M: float) -> float:
    """alpha_vir = 5 sigma^2 R / (3 G M) with sigma the 3-D velocity dispersion."""
    return 5.0 * sigma3d**2 * R / (3.0 * G * M)
