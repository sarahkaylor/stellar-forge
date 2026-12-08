"""Non-equilibrium ISM thermochemistry and optically-thick radiative cooling.

Replaces the static barotropic EOS with real internal energy evolution:

    du/dt = (du/dt)_{PdV + AV + AR + NI-MHD}
          + (Gamma_CR + Gamma_PE - Lambda_line - Lambda_gd,eff) / rho
          + x_HII * (u_HII - u) / t_rec

Processes included (Goldsmith 2001; Koyama & Inutsuka 2002; Stamatellos et al.
2007; Glover & Clark 2012; Bate & Keto 2015):
  1. Cosmic-ray ionization heating (Gamma_CR = 1e-27 n_H erg cm^-3 s^-1).
  2. Photoelectric FUV heating on PAHs/grains with local A_V shielding,
     producing a warm diffuse halo (40-90 K) around cold shielded molecular gas
     (~10 K).
  3. C II 158 um, O I 63 um, high-T H2/Ly-alpha shock cooling, and Goldsmith
     (2001) density-dependent CO/molecular line cooling down to the 2.73 K CMB.
  4. Gas-dust collisional heat transfer coupled to T_dust (background 10 K +
     protostellar radiative heating) with Rosseland optical-depth trapping
     tau_R = kappa_R(T) rho lambda_J / 2 so dense cores (n_H > 4e10 cm^-3)
     naturally trap heat and form adiabatic first hydrostatic cores.
  5. Photoionized H II region heating to T_HII = 1e4 K (mu = 0.62) when
     x_HII > 0.
  6. Variable adiabatic index gamma(T, x_HII) (5/3 cold H2 -> 7/5 warm H2,
     5/3 ionized H II) and mean molecular weight mu(x_HII).

Integrated per step via an unconditionally stable bracketed implicit
backward-Euler root-finder in log(T) on the GPU (zero cooling-timestep
stiffness; exact adiabatic limit when t_cool >> dt; exact thermal-balance
limit when t_cool << dt).
"""
from __future__ import annotations

import math
import numpy as np
import cupy as cp

from . import units as U

MU_ION = 0.62
T_HII = 1.0e4
T_MIN = 3.0
T_MAX = 5.0e4

# Conversion factors between code units and CGS
_NH_PER_RHO = U.MSUN_G / (U.MU_H * U.M_H * (U.PC_CM ** 3))
_RHO_CGS_PER_CODE = U.MSUN_G / (U.PC_CM ** 3)
# Specific internal energy u [pc^2/Myr^2] = U_CGS_TO_CODE * u_cgs [erg/g]
_U_CGS_TO_CODE = U.CMS_TO_PCMYR ** 2
# Volumetric rate [erg cm^-3 s^-1] / rho_cgs [g cm^-3] -> du/dt [pc^2 / Myr^3]
_RATE_TO_DUDT_CODE = _U_CGS_TO_CODE * U.MYR_S
# k_B / m_H in code energy units [(pc/Myr)^2 / K]
_KB_OVER_MH_CODE = (U.K_B / U.M_H) * _U_CGS_TO_CODE

_THERMO_SRC = r"""
__device__ __forceinline__ float mu_of_x(float x_hii)
{
    float x = fminf(fmaxf(x_hii, 0.0f), 1.0f);
    // Harmonic mean molecular weight: 1/mu = (1-x)/2.34 + x/0.62
    return 1.0f / ((1.0f - x) * (1.0f / 2.34f) + x * (1.0f / 0.62f));
}

__device__ __forceinline__ float gamma_of_Tx(float T, float x_hii)
{
    float x = fminf(fmaxf(x_hii, 0.0f), 1.0f);
    // Boley+ (2007) / Bate & Keto (2015) smooth H2 rotational transition:
    // 5/3 (cold H2, T << 120 K) -> 7/5 (warm H2, T >> 120 K)
    float r = T * (1.0f / 120.0f);
    float r2 = r * r;
    float g_neut = 1.6666667f - 0.2666667f * (r2 / (1.0f + r2));
    return (1.0f - x) * g_neut + x * 1.6666667f;
}

__device__ __forceinline__ float u_from_Tx(float T, float x_hii, float kb_mh_code)
{
    float mu = mu_of_x(x_hii);
    float g  = gamma_of_Tx(T, x_hii);
    return (kb_mh_code * T) / ((g - 1.0f) * mu);
}

__device__ __forceinline__ float T_from_ux(float u, float x_hii, float kb_mh_code)
{
    // Invert u(T, x) monotonically with 4 Newton/fixed-point steps
    float mu = mu_of_x(x_hii);
    float u_safe = fmaxf(u, 1e-12f);
    float T = (0.6666667f * mu / kb_mh_code) * u_safe;
    T = fminf(fmaxf(T, 3.0f), 5.0e4f);
    for (int it = 0; it < 4; it++) {
        float g = gamma_of_Tx(T, x_hii);
        T = ((g - 1.0f) * mu / kb_mh_code) * u_safe;
        T = fminf(fmaxf(T, 3.0f), 5.0e4f);
    }
    return T;
}

__device__ __forceinline__ double dudt_rad_code(
    double T, double nH, double rho_cgs, double T_dust, double x_hii,
    double rate_to_code, double kb_mh_code, double g_cgs, double m_h)
{
    double x = fmin(fmax(x_hii, 0.0), 1.0);
    double n_safe = fmax(nH, 1e-6);
    double rho_safe = fmax(rho_cgs, 1e-30);

    // Local visual extinction proxy A_V(n_H) calibrated to Glover+ (2010) GMC PDRs
    double av = pow(n_safe / 150.0, 0.7);
    double f_fuv = exp(-1.8 * fmin(av, 30.0));
    double f_mol = 1.0 - exp(-1.5 * fmin(av, 30.0));

    // ---- Neutral / molecular heating [erg cm^-3 s^-1] -------------------
    double gam_cr = 1.0e-27 * n_safe;
    double gam_pe = 2.0e-26 * n_safe * f_fuv;
    double gamma_tot = (1.0 - x) * (gam_cr + gam_pe);

    // ---- Neutral / molecular optically-thin cooling [erg cm^-3 s^-1] ----
    // 1. C II 158 um fine-structure (PDR / diffuse halo)
    double lam_cii = 2.8e-26 * n_safe * n_safe
                   * exp(-92.0 / T)
                   / (1.0 + n_safe / 3000.0)
                   * exp(-1.2 * fmin(av, 30.0));

    // 2. O I 63 um + H2 rovibrational + Ly-alpha shock cooling
    double lam_hi = n_safe * n_safe * (
        1.0e-24 * exp(-228.0 / T) / (1.0 + n_safe * 1.0e-5)
      + 1.0e-22 * exp(-5000.0 / T)
      + 2.0e-19 * exp(-1.184e5 / T)
    );

    // 3. CO / molecular line cooling (Goldsmith 2001) down to CMB 2.73 K
    double t10 = T * 0.1;
    double t_fac = pow(t10, 2.5) - 0.0391;   // (2.73/10)^2.5 = 0.0391
    double lam_mol = f_mol * (1.0e-27 * n_safe / (1.0 + pow(n_safe * 2.0e-5, 0.7)))
                   * fmax(t_fac, 0.0);

    // ---- Rosseland dust optical depth across a Jeans half-length --------
    // kappa_R(T) ~ 0.02 (T/10)^2 cm^2/g, capped at 5 cm^2/g (sublimation >1500 K)
    double kap_r = fmin(0.02 * t10 * t10, 5.0);
    if (T > 1500.0) kap_r *= exp(-(T - 1500.0) * 0.005);
    double mu = (double)mu_of_x((float)x);
    double lam_j_half = 0.5 * sqrt(3.141592653589793 * 1.380649e-16 * T
                                   / (g_cgs * mu * m_h * rho_safe));
    double tau_r = kap_r * rho_safe * lam_j_half;
    double trap = 1.0 / (1.0 + tau_r * tau_r);

    // 4. Gas-dust collisional coupling in series with dust IR radiative escape
    //    (Goldsmith 2001 + Stamatellos et al. 2007):
    //      - low/mod density: collisional bottleneck Lambda_gd
    //      - optically thick core (tau_R > 1): radiative diffusion bottleneck Lambda_rad
    double lam_gd = 3.2e-33 * n_safe * n_safe * sqrt(T) * (T - T_dust);
    double lam_gd_eff;
    if (lam_gd > 0.0) {
        double T4_diff = T*T*T*T - T_dust*T_dust*T_dust*T_dust;
        double lam_rad = (4.0 * rho_safe * kap_r * 5.670374419e-5 * fmax(T4_diff, 0.0))
                       / (1.0 + tau_r * tau_r);
        lam_gd_eff = (lam_gd * lam_rad) / (lam_gd + lam_rad + 1e-60);
    } else {
        // Protostellar dust heating (T < T_dust) warms gas collisionally
        lam_gd_eff = lam_gd;
    }

    // Suppress optically-thin molecular/line cooling once dust is optically thick
    double lam_line = (lam_cii + lam_hi + lam_mol) * trap;

    double dudt_neut = ((gamma_tot - (1.0 - x) * (lam_line + lam_gd_eff)) / rho_safe) * rate_to_code;

    // ---- Photoionized H II region relaxation toward T_HII = 1e4 K -------
    double dudt_hii = 0.0;
    if (x > 1.0e-5) {
        // alpha_B = 2.59e-13 cm^3/s -> alpha_B * MYR_S = 8.1735 cm^3/Myr
        double inv_trec = 8.1735 * n_safe;   // Myr^-1
        double u_now = (double)u_from_Tx((float)T, (float)x, (float)kb_mh_code);
        double u_hii = (double)u_from_Tx(1.0e4f, (float)x, (float)kb_mh_code);
        dudt_hii = x * (u_hii - u_now) * inv_trec;
    }

    return dudt_neut + dudt_hii;
}

extern "C" __global__ void thermo_step_kernel(
    const float* __restrict__ rho,
    const float* __restrict__ u_old,
    const float* __restrict__ dudt_hydro,
    const float* __restrict__ t_dust,
    const float* __restrict__ x_hii,
    const signed char* __restrict__ ptype,
    const int* __restrict__ active_idx,
    float* __restrict__ u_new,
    float* __restrict__ temp_out,
    float* __restrict__ press_out,
    float* __restrict__ csnd_out,
    float dt, float t_amb, float rho_amb, float nh_per_rho, float rho_cgs_per_code,
    float rate_to_code, float kb_mh_code, float g_cgs, float m_h, int n_act)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_act) return;
    int i = (active_idx != nullptr) ? active_idx[tid] : tid;

    int pt = (ptype != nullptr) ? (int)ptype[i] : 0;
    float rhoi = rho[i];
    if (!(rhoi > 0.0f)) {
        u_new[i] = u_old[i];
        temp_out[i] = (pt == 0) ? 10.0f : t_amb;
        press_out[i] = 0.0f;
        csnd_out[i] = 0.19f;
        return;
    }

    // Pinned outer boundary shell (ptype == 1): fixed at T_amb
    if (pt == 1) {
        float T = t_amb;
        float mu = mu_of_x(0.0f);
        float g  = gamma_of_Tx(T, 0.0f);
        float un = (kb_mh_code * T) / ((g - 1.0f) * mu);
        float cs2_iso = (kb_mh_code * T) / mu;
        u_new[i] = un;
        temp_out[i] = T;
        press_out[i] = rhoi * cs2_iso;
        csnd_out[i] = sqrtf(fmaxf(g * cs2_iso, 1e-12f));
        return;
    }

    double nH = (double)rhoi * (double)nh_per_rho;
    double rho_cgs = (double)rhoi * (double)rho_cgs_per_code;
    double td = fmin(fmax((double)t_dust[i], 3.0), 2000.0);
    double x  = (x_hii != nullptr) ? fmin(fmax((double)x_hii[i], 0.0), 1.0) : 0.0;
    double u0 = fmax((double)u_old[i], 1e-12);
    double duh = (double)dudt_hydro[i];
    double Tmin_i = 3.0;
    if (pt == 2) {
        // Pressure-matched WNM floor: keeps quiescent ambient gas at P = P_0
        // without creating an SPH contact-discontinuity pressure blip at r = R.
        double T_pm = (double)t_amb * ((double)rho_amb / fmax((double)rhoi, 1e-30));
        Tmin_i = fmin((double)t_amb, fmax(10.0, T_pm));
    }

    float T;
    if (dt <= 0.0f) {
        T = fmaxf(T_from_ux((float)u0, (float)x, kb_mh_code), (float)Tmin_i);
    } else {
        // Solve F(T) = (u(T) - u0)/dt - duh - dudt_rad(T) = 0 on [Tmin_i, T_MAX]
        double inv_dt = 1.0 / (double)dt;
        double lo = log(Tmin_i);
        double hi = log(5.0e4);

        double Tlo = Tmin_i;
        double Flo = ((double)u_from_Tx((float)Tlo, (float)x, kb_mh_code) - u0) * inv_dt - duh
                   - dudt_rad_code(Tlo, nH, rho_cgs, td, x, (double)rate_to_code,
                                   (double)kb_mh_code, (double)g_cgs, (double)m_h);
        if (Flo >= 0.0) {
            T = (float)Tlo;
        } else {
            double Thi = 5.0e4;
            double Fhi = ((double)u_from_Tx((float)Thi, (float)x, kb_mh_code) - u0) * inv_dt - duh
                       - dudt_rad_code(Thi, nH, rho_cgs, td, x, (double)rate_to_code,
                                       (double)kb_mh_code, (double)g_cgs, (double)m_h);
            if (Fhi <= 0.0) {
                T = (float)Thi;
            } else {
                // 24 bisection steps in log(T): precision ~ 1e-6
                for (int it = 0; it < 24; it++) {
                    double mid = 0.5 * (lo + hi);
                    double Tm = exp(mid);
                    double Fm = ((double)u_from_Tx((float)Tm, (float)x, kb_mh_code) - u0) * inv_dt - duh
                              - dudt_rad_code(Tm, nH, rho_cgs, td, x, (double)rate_to_code,
                                              (double)kb_mh_code, (double)g_cgs, (double)m_h);
                    if (Fm < 0.0) lo = mid;
                    else          hi = mid;
                }
                T = (float)exp(0.5 * (lo + hi));
            }
        }
    }

    float mu = mu_of_x(x);
    float g  = gamma_of_Tx(T, x);
    float un = (kb_mh_code * T) / ((g - 1.0f) * mu);
    float cs2_iso = (kb_mh_code * T) / mu;

    u_new[i] = un;
    temp_out[i] = T;
    press_out[i] = rhoi * cs2_iso;
    csnd_out[i] = sqrtf(fmaxf(g * cs2_iso, 1e-12f));
}

extern "C" __global__ void thermo_state_kernel(
    const float* __restrict__ rho,
    const float* __restrict__ u,
    const float* __restrict__ x_hii,
    float* __restrict__ temp_out,
    float* __restrict__ press_out,
    float* __restrict__ csnd_out,
    float kb_mh_code, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float rhoi = rho[i];
    if (!(rhoi > 0.0f)) {
        temp_out[i] = 10.0f; press_out[i] = 0.0f; csnd_out[i] = 0.19f;
        return;
    }
    float x = (x_hii != nullptr) ? fminf(fmaxf(x_hii[i], 0.0f), 1.0f) : 0.0f;
    float T = T_from_ux(u[i], x, kb_mh_code);
    float mu = mu_of_x(x);
    float g  = gamma_of_Tx(T, x);
    float cs2_iso = (kb_mh_code * T) / mu;
    temp_out[i] = T;
    press_out[i] = rhoi * cs2_iso;
    csnd_out[i] = sqrtf(fmaxf(g * cs2_iso, 1e-12f));
}
"""

_thermo_step_k = cp.RawKernel(_THERMO_SRC, "thermo_step_kernel", options=("-std=c++17",))
_thermo_state_k = cp.RawKernel(_THERMO_SRC, "thermo_state_kernel", options=("-std=c++17",))


def u_from_T(T, x_hii=0.0):
    """Specific internal energy [pc^2/Myr^2] for temperature T [K] and ionization x_hii."""
    T = np.asarray(T, dtype=np.float64)
    x = np.clip(np.asarray(x_hii, dtype=np.float64), 0.0, 1.0)
    mu = 1.0 / ((1.0 - x) / U.MU_MOL + x / MU_ION)
    r2 = (T / 120.0) ** 2
    g = (1.0 - x) * (5.0 / 3.0 - (4.0 / 15.0) * (r2 / (1.0 + r2))) + x * (5.0 / 3.0)
    return _KB_OVER_MH_CODE * T / ((g - 1.0) * mu)


def state_from_u(rho, u, x_hii=None):
    """Compute (temp, press, csnd) on GPU directly from (rho, u, x_hii)."""
    n = int(rho.shape[0])
    temp = cp.empty(n, dtype=cp.float32)
    press = cp.empty(n, dtype=cp.float32)
    csnd = cp.empty(n, dtype=cp.float32)
    if n == 0:
        return temp, press, csnd
    x_ptr = x_hii if x_hii is not None else cp.uint64(0)
    blk = 256
    _thermo_state_k((int((n + blk - 1) // blk),), (blk,), (
        rho, u, x_ptr, temp, press, csnd, np.float32(_KB_OVER_MH_CODE), np.int32(n)))
    return temp, press, csnd


def implicit_step(rho, u_old, dudt_hydro, t_dust, dt: float, x_hii=None,
                  ptype=None, t_amb: float = 300.0, rho_amb: float = 1.0,
                  active_idx=None, out=None):
    """Advance internal energy implicitly over dt with ISM heating/cooling.

    If ``active_idx`` and ``out=(u_new, temp, press, csnd)`` are provided,
    updates only those active particles in-place.
    """
    n = int(rho.shape[0])
    if out is None:
        u_new = u_old.copy() if active_idx is not None else cp.empty(n, dtype=cp.float32)
        temp = cp.empty(n, dtype=cp.float32)
        press = cp.empty(n, dtype=cp.float32)
        csnd = cp.empty(n, dtype=cp.float32)
    else:
        u_new, temp, press, csnd = out
    n_act = int(active_idx.shape[0]) if active_idx is not None else n
    if n_act == 0:
        return u_new, temp, press, csnd
    x_ptr = x_hii if x_hii is not None else cp.uint64(0)
    pt_ptr = ptype if ptype is not None else cp.uint64(0)
    act_ptr = active_idx if active_idx is not None else cp.uint64(0)
    blk = 256
    _thermo_step_k((int((n_act + blk - 1) // blk),), (blk,), (
        rho, u_old, dudt_hydro, t_dust, x_ptr, pt_ptr, act_ptr,
        u_new, temp, press, csnd,
        np.float32(dt), np.float32(t_amb), np.float32(rho_amb),
        np.float32(_NH_PER_RHO), np.float32(_RHO_CGS_PER_CODE),
        np.float32(_RATE_TO_DUDT_CODE), np.float32(_KB_OVER_MH_CODE),
        np.float32(U.G_CGS), np.float32(U.M_H), np.int32(n_act)))
    return u_new, temp, press, csnd


def equilibrium_T(nH, T_dust=10.0, x_hii=0.0):
    """Evaluate thermal equilibrium temperature T_eq(nH) for diagnostics/tests."""
    nH_arr = np.atleast_1d(np.asarray(nH, dtype=np.float64))
    rho_d = cp.asarray(U.rho_from_nH(nH_arr), dtype=cp.float32)
    u0 = cp.asarray(u_from_T(np.full_like(nH_arr, 50.0), x_hii=x_hii), dtype=cp.float32)
    duh = cp.zeros_like(rho_d)
    td = cp.full_like(rho_d, float(T_dust))
    xh = cp.full_like(rho_d, float(x_hii))
    # Huge dt -> exact thermal equilibrium dudt_rad(T) = 0
    _, T_out, _, _ = implicit_step(rho_d, u0, duh, td, dt=1.0e6, x_hii=xh)
    return cp.asnumpy(T_out)
