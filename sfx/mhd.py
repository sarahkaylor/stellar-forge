"""3-D Ideal and Non-Ideal Smoothed-Particle Magnetohydrodynamics (SPMHD).

Follows the Phantom formulation (Price & Monaghan 2005; Tricco & Price 2012;
Tricco, Price & Bate 2016; Wurster, Price & Ayliffe 2014; Price et al. 2018,
PASA 35, e031) in Heaviside-Lorentz code units (mu_0 = 1):

- State variables: b_i = B_i / rho_i (exact Lagrangian flux-freezing variable)
  and divergence-cleaning scalar psi_i.
- Momentum equation: isotropic total pressure P + 0.5 B^2, magnetic tension
  with the Borve, Omang & Trulsen (2001) tensile-instability correction
  (hat{beta} = 1, unconditionally stable even at plasma beta << 1), and
  Monaghan + Balsara artificial viscosity using fast magnetosonic speed v_fast.
- Induction equation: ideal induction, Tricco & Price (2012/2016) hyperbolic/
  parabolic divergence cleaning (d psi/dt = -c_h^2 div B - psi/tau - 0.5 psi div v),
  Tricco & Price (2013) shear/shock artificial resistivity, and physical
  non-ideal MHD (ambipolar diffusion + Ohmic resistivity via two-first-derivative
  curl +E_NI x grad W and exact positive-definite Ohmic/AD heating J.E_NI/rho).
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from . import units as U
from .sph import _WKERN_DEV

_MHD_DERIV_SRC = _WKERN_DEV + r"""
extern "C" __global__ void mhd_derivs_tree(
    const float* __restrict__ pos,
    const float* __restrict__ pmass,
    const float* __restrict__ h,
    const float* __restrict__ rho,
    const float* __restrict__ omega,
    const float* __restrict__ B,
    const float* __restrict__ com,
    const float* __restrict__ nsize,
    const int*   __restrict__ child,
    const int*   __restrict__ nchild,
    const int*   __restrict__ pstart,
    const int*   __restrict__ pend,
    const int*   __restrict__ ncount,
    const int*   __restrict__ active_idx,
    float* __restrict__ divB_out,
    float* __restrict__ J_out,
    float rho_floor, int n_act)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_act) return;
    int i = (active_idx != nullptr) ? active_idx[tid] : tid;

    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float hi = h[i], rhoi = rho[i], omegai = omega[i];
    if (!(rhoi > rho_floor) || !(hi > 0.f) || ncount[i] < 12) {
        divB_out[i] = 0.f;
        J_out[3*i+0] = 0.f; J_out[3*i+1] = 0.f; J_out[3*i+2] = 0.f;
        return;
    }
    float Bix = B[3*i+0], Biy = B[3*i+1], Biz = B[3*i+2];
    float R = 2.0f * hi;
    float R2 = R * R;
    float inv3 = 1.7320508f;

    float divb = 0.f;
    float jx = 0.f, jy = 0.f, jz = 0.f;

    int stack[MAXSTACK];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int node = stack[--sp];
        float dxn = com[3*node+0] - px, dyn = com[3*node+1] - py, dzn = com[3*node+2] - pz;
        float dn = sqrtf(dxn*dxn + dyn*dyn + dzn*dzn);
        if (dn > R + inv3 * nsize[node]) continue;
        int nc = nchild[node];
        if (nc > 0) {
            int c0 = child[node];
            #pragma unroll 1
            for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
        } else {
            int a0 = pstart[node], a1 = pend[node];
            for (int k = a0; k < a1; k++) {
                if (k == i) continue;
                float dx = px - pos[3*k+0], dy = py - pos[3*k+1], dz = pz - pos[3*k+2];
                float r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= R2) continue;
                float r = sqrtf(r2) + 1e-12f;
                float dw;
                wkern(r, hi, &dw);
                float inv_r = 1.0f / r;
                float gx = dw * inv_r * dx;
                float gy = dw * inv_r * dy;
                float gz = dw * inv_r * dz;
                float mk = pmass[k];
                float dBx = Bix - B[3*k+0];
                float dBy = Biy - B[3*k+1];
                float dBz = Biz - B[3*k+2];
                // div B = -1/(Omega rho) sum m_k (B_i - B_k) . grad_i W_i
                divb -= mk * (dBx * gx + dBy * gy + dBz * gz);
                // J = curl B = +1/(Omega rho) sum m_k (B_i - B_k) x grad_i W_i
                jx += mk * (dBy * gz - dBz * gy);
                jy += mk * (dBz * gx - dBx * gz);
                jz += mk * (dBx * gy - dBy * gx);
            }
        }
    }
    float inv_or = 1.0f / (omegai * rhoi);
    divB_out[i] = divb * inv_or;
    J_out[3*i+0] = jx * inv_or;
    J_out[3*i+1] = jy * inv_or;
    J_out[3*i+2] = jz * inv_or;
}
"""

_MHD_FORCE_SRC = _WKERN_DEV + r"""
extern "C" __global__ void mhd_force_tree(
    const float* __restrict__ pos,
    const float* __restrict__ vel,
    const float* __restrict__ pmass,
    const float* __restrict__ h,
    const float* __restrict__ rho,
    const float* __restrict__ omega,
    const float* __restrict__ press,
    const float* __restrict__ csnd,
    const float* __restrict__ divv,
    const float* __restrict__ curl2,
    const float* __restrict__ B,
    const float* __restrict__ psi,
    const float* __restrict__ divB,
    const float* __restrict__ E_ni,
    const float* __restrict__ eta_tot,
    const float* __restrict__ dudt_ni,
    const float* __restrict__ com,
    const float* __restrict__ nsize,
    const float* __restrict__ nhmax,
    const int*   __restrict__ child,
    const int*   __restrict__ nchild,
    const int*   __restrict__ pstart,
    const int*   __restrict__ pend,
    const int*   __restrict__ ncount,
    const int*   __restrict__ active_idx,
    float* __restrict__ acc,
    float* __restrict__ dudt,
    float* __restrict__ dbrhodt,
    float* __restrict__ dpsidt,
    float* __restrict__ psi_tau,
    float* __restrict__ dt_out,
    float alpha, float beta, float alpha_B,
    float sigma_c, float sigma_damp, float cfl, float pmag_ext,
    float rho_floor, int do_nimhd, int n_act)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_act) return;
    int i = (active_idx != nullptr) ? active_idx[tid] : tid;

    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float vx = vel[3*i+0], vy = vel[3*i+1], vz = vel[3*i+2];
    float hi = h[i], rhoi = rho[i], omegai = omega[i], pi = press[i], csi = csnd[i];
    // Isolated evaporated vacuum-halo particles (ncount < 12 or rho <= rho_floor)
    // lack valid continuum MHD derivatives and would create a v_A = B/sqrt(rho) -> inf
    // vacuum singularity in open-boundary MHD; evolve them ballistically.
    if (!(rhoi > rho_floor) || !(hi > 0.f) || ncount[i] < 12) {
        dudt[i] = 0.f;
        dbrhodt[3*i+0] = 0.f; dbrhodt[3*i+1] = 0.f; dbrhodt[3*i+2] = 0.f;
        dpsidt[i] = 0.f; psi_tau[i] = 1e30f; dt_out[i] = 1e30f;
        return;
    }

    float Bix = B[3*i+0], Biy = B[3*i+1], Biz = B[3*i+2];
    float Bi2 = Bix*Bix + Biy*Biy + Biz*Biz;
    float psii = psi[i];
    float vfast_i = sqrtf(csi*csi + Bi2 / rhoi);

    float ch_i = sigma_c * vfast_i;
    float inv_or2_i = 1.0f / (omegai * rhoi * rhoi);
    float fi_therm = pi * inv_or2_i;
    // Clamp isotropic net pressure >= 0 so subtracting ambient 0.5*B0^2 never
    // creates catastrophic negative tensile pressure in tenuous edge gas.
    float fi_ptot  = fmaxf(pi + 0.5f * Bi2 - pmag_ext, 0.0f) * inv_or2_i;
    // Tricco, Price & Bate (2016) energy-conserving psi_tilde = psi / c_h:
    // gradient uses c_h * psi_tilde
    float fi_psi   = (ch_i * psii) * inv_or2_i;
    float eix_t = 0.f, eiy_t = 0.f, eiz_t = 0.f;
    if (do_nimhd) {
        eix_t = E_ni[3*i+0] * inv_or2_i;
        eiy_t = E_ni[3*i+1] * inv_or2_i;
        eiz_t = E_ni[3*i+2] * inv_or2_i;
    }

    float adivi = fabsf(divv[i]);
    float fi_b = adivi / (adivi + sqrtf(curl2[i]));
    float inv3 = 1.7320508f;

    float ax = 0.f, ay = 0.f, az = 0.f;
    float du = do_nimhd ? dudt_ni[i] : 0.f;
    float dbx = 0.f, dby = 0.f, dbz = 0.f;
    float vsig = 2.0f * vfast_i;

    int stack[MAXSTACK];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int j = stack[--sp];
        float dxn = com[3*j+0] - px, dyn = com[3*j+1] - py, dzn = com[3*j+2] - pz;
        float dn = sqrtf(dxn*dxn + dyn*dyn + dzn*dzn);
        float R_node = 2.0f * fmaxf(hi, nhmax[j]);
        if (dn > R_node + inv3 * nsize[j]) continue;

        int nc = nchild[j];
        if (nc > 0) {
            int c0 = child[j];
            #pragma unroll 1
            for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
        } else {
            int a0 = pstart[j], a1 = pend[j];
            for (int k = a0; k < a1; k++) {
                if (k == i || ncount[k] < 12 || !(rho[k] > rho_floor)) continue;
                float hk = h[k];
                float rmax = 2.0f * fmaxf(hi, hk);
                float dx = px - pos[3*k+0], dy = py - pos[3*k+1], dz = pz - pos[3*k+2];
                float r2 = dx*dx + dy*dy + dz*dz;
                if (r2 >= rmax * rmax) continue;

                float r = sqrtf(r2) + 1e-12f;
                float inv_r = 1.0f / r;
                float dwi, dwk;
                wkern(r, hi, &dwi);
                wkern(r, hk, &dwk);
                float gwi = dwi * inv_r;
                float gwk = dwk * inv_r;

                float mk = pmass[k];
                float rhok = rho[k];
                float inv_or2_k = 1.0f / (omega[k] * rhok * rhok);
                float Bkx = B[3*k+0], Bky = B[3*k+1], Bkz = B[3*k+2];
                float Bk2 = Bkx*Bkx + Bky*Bky + Bkz*Bkz;
                float csk = csnd[k];
                float vfast_k = sqrtf(csk*csk + Bk2 / rhok);

                // ---- 1. Isotropic total pressure (thermal + magnetic - ambient B0^2/2, >= 0)
                float fk_ptot = fmaxf(press[k] + 0.5f * Bk2 - pmag_ext, 0.0f) * inv_or2_k;
                float p_sc = mk * (fi_ptot * gwi + fk_ptot * gwk);
                ax -= p_sc * dx;
                ay -= p_sc * dy;
                az -= p_sc * dz;

                // ---- 2. Magnetic tension + Borve (2001) tensile correction
                float Bdotg_k = (Bkx * dx + Bky * dy + Bkz * dz) * gwk;
                float t_sc = mk * Bdotg_k * inv_or2_k;
                ax += t_sc * (Bkx - Bix);
                ay += t_sc * (Bky - Biy);
                az += t_sc * (Bkz - Biz);

                // ---- 3. Relative velocity & thermal PdV work ------------
                float vrx = vx - vel[3*k+0], vry = vy - vel[3*k+1], vrz = vz - vel[3*k+2];
                float vdotr = vrx * dx + vry * dy + vrz * dz;
                du += mk * fi_therm * vdotr * gwi;

                // ---- 4. Ideal induction: -(1/(Omega rho^2)) sum m v_ik (B_i.gradW_i)
                float Bdotg_i = (Bix * dx + Biy * dy + Biz * dz) * gwi;
                float ind_sc = -mk * Bdotg_i * inv_or2_i;
                dbx += ind_sc * vrx;
                dby += ind_sc * vry;
                dbz += ind_sc * vrz;

                // ---- 5. Tricco, Price & Bate (2016) psi/c_h div-B cleaning
                float ch_k = sigma_c * vfast_k;
                float fk_psi = (ch_k * psi[k]) * inv_or2_k;
                float psi_sc = mk * (fi_psi * gwi + fk_psi * gwk);
                dbx -= psi_sc * dx;
                dby -= psi_sc * dy;
                dbz -= psi_sc * dz;

                // ---- 6. Non-ideal MHD curl: +E_NI x grad_i W ------------
                if (do_nimhd) {
                    float ekx_t = E_ni[3*k+0] * inv_or2_k;
                    float eky_t = E_ni[3*k+1] * inv_or2_k;
                    float ekz_t = E_ni[3*k+2] * inv_or2_k;
                    float gxi = gwi * dx, gyi = gwi * dy, gzi = gwi * dz;
                    float gxk = gwk * dx, gyk = gwk * dy, gzk = gwk * dz;
                    dbx += mk * ((eiy_t * gzi - eiz_t * gyi) + (eky_t * gzk - ekz_t * gyk));
                    dby += mk * ((eiz_t * gxi - eix_t * gzi) + (ekz_t * gxk - ekx_t * gzk));
                    dbz += mk * ((eix_t * gyi - eiy_t * gxi) + (ekx_t * gyk - eky_t * gxk));
                }

                // ---- 7. Artificial viscosity & artificial resistivity ---
                float rhobar = 0.5f * (rhoi + rhok);
                float dwbar = 0.5f * (dwi + dwk);
                float wij = vdotr * inv_r;
                if (vdotr < 0.0f) {
                    float hij = 0.5f * (hi + hk);
                    float mu = hij * vdotr / (r2 + 0.01f * hij * hij);
                    float vfbar = 0.5f * (vfast_i + vfast_k);
                    float adivk = fabsf(divv[k]);
                    float fk_b = adivk / (adivk + sqrtf(curl2[k]));
                    float balsara = 0.5f * (fi_b + fk_b);
                    float Pi_ij = balsara * (-alpha * vfbar * mu + beta * mu * mu)
                                  / fmaxf(rhobar, 1e-30f);
                    float av_sc = mk * Pi_ij * dwbar * inv_r;
                    ax -= av_sc * dx;
                    ay -= av_sc * dy;
                    az -= av_sc * dz;
                    du += 0.5f * av_sc * vdotr;
                    float vm = vfast_i + vfast_k - 3.0f * wij;
                    if (vm > vsig) vsig = vm;
                } else {
                    float vm = vfast_i + vfast_k;
                    if (vm > vsig) vsig = vm;
                }

                // Tricco & Price (2013) artificial resistivity:
                // v_sig^B = alpha_B * |v_ik x r_hat| (+ small shock term for v.r < 0)
                if (alpha_B > 0.f) {
                    float v2 = vrx*vrx + vry*vry + vrz*vrz;
                    float vperp = sqrtf(fmaxf(v2 - wij*wij, 0.f));
                    float vsig_B = alpha_B * vperp;
                    if (vdotr < 0.0f) {
                        vsig_B += 0.1f * alpha_B * 0.5f * (vfast_i + vfast_k);
                    }
                    if (vsig_B > 0.f) {
                        float res_sc = mk * vsig_B * dwbar / (rhoi * fmaxf(rhobar, 1e-30f));
                        float dBx = Bix - Bkx, dBy = Biy - Bky, dBz = Biz - Bkz;
                        dbx += res_sc * dBx;
                        dby += res_sc * dBy;
                        dbz += res_sc * dBz;
                        // Positive-definite resistive heating (-res_sc >= 0 since dwbar <= 0)
                        du += -0.5f * res_sc * (dBx*dBx + dBy*dBy + dBz*dBz);
                    }
                }
            }
        }
    }

    acc[3*i+0] += ax;
    acc[3*i+1] += ay;
    acc[3*i+2] += az;
    dudt[i] = du;
    dbrhodt[3*i+0] = dbx;
    dbrhodt[3*i+1] = dby;
    dbrhodt[3*i+2] = dbz;

    // Tricco, Price & Bate (2016): d(psi/c_h)/dt = -c_h div(B) - 0.5 (psi/c_h) div(v) - (psi/c_h)/tau
    dpsidt[i] = -ch_i * divB[i] - 0.5f * psii * divv[i];
    psi_tau[i] = hi / fmaxf(sigma_damp * ch_i, 1e-6f);

    float dt_mhd = cfl * 2.0f * hi / (vsig + 1e-6f);
    float dt_ni = 1e30f;
    if (do_nimhd) {
        float et = eta_tot[i];
        if (et > 1e-12f) dt_ni = 0.20f * hi * hi / et;
    }
    dt_out[i] = fminf(dt_mhd, dt_ni);
}
"""

_mhd_deriv_k = cp.RawKernel(_MHD_DERIV_SRC, "mhd_derivs_tree", options=("-std=c++17",))
_mhd_force_k = cp.RawKernel(_MHD_FORCE_SRC, "mhd_force_tree", options=("-std=c++17",))

# CGS density per code density [g/cm^3 per (Msun/pc^3)]
_RHO_CODE_TO_CGS = U.MSUN_G / (U.PC_CM ** 3)
_NH_PER_RHO = U.MSUN_G / (U.MU_H * U.M_H * (U.PC_CM ** 3))


def compute_mhd_derivs(tree, pos, mass, h, rho, omega, B, temp, ncount=None,
                       csnd=None, x_hii=None, nimhd=True, do_hall=True,
                       eta_ad_override=None, eta_ohm_override=None,
                       eta_hall_override=None, rho_floor=0.0,
                       active_idx=None, out=None, block=128):
    """Compute div(B), J = curl(B), and 3-term non-ideal electric field E_NI.

    Includes Ohmic resistivity (eta_O), Hall effect (eta_H), and ambipolar
    diffusion (eta_A):

        E_NI = eta_O J + eta_H (J x B_hat) + eta_A J_perp
    """
    n = int(pos.shape[0])
    if out is None:
        divB = cp.empty(n, dtype=cp.float32)
        J = cp.empty((n, 3), dtype=cp.float32)
        E_ni = cp.zeros((n, 3), dtype=cp.float32)
        eta_tot = cp.zeros(n, dtype=cp.float32)
        dudt_ni = cp.zeros(n, dtype=cp.float32)
    else:
        divB, J, E_ni, eta_tot, dudt_ni = out
    n_act = int(active_idx.shape[0]) if active_idx is not None else n
    if n_act == 0:
        return divB, J, E_ni, eta_tot, dudt_ni
    nc_arr = ncount if ncount is not None else cp.full(n, 64, dtype=cp.int32)
    act_ptr = active_idx if active_idx is not None else cp.uint64(0)
    grid = (int((n_act + block - 1) // block),)
    _mhd_deriv_k(grid, (block,), (
        pos, mass, h, rho, omega, B,
        tree.com, tree.size, tree.child, tree.nchild, tree.pstart, tree.pend,
        nc_arr, act_ptr, divB, J, np.float32(rho_floor), np.int32(n_act)))

    if not nimhd:
        if out is not None and active_idx is not None:
            E_ni[active_idx] = 0.0
            eta_tot[active_idx] = 0.0
            dudt_ni[active_idx] = 0.0
        return divB, J, E_ni, eta_tot, dudt_ni

    # Evaluate non-ideal fields only on active subset when active_idx is set
    if active_idx is not None:
        B_a = B[active_idx]
        J_a = J[active_idx]
        rho_a = rho[active_idx]
        h_a = h[active_idx]
        temp_a = temp[active_idx]
        cs_a = csnd[active_idx] if csnd is not None else None
        xh_a = x_hii[active_idx] if x_hii is not None else None
        m_a = n_act
    else:
        B_a, J_a, rho_a, h_a, temp_a, cs_a, xh_a, m_a = B, J, rho, h, temp, csnd, x_hii, n

    B2 = (B_a ** 2).sum(axis=1)
    Bmag = cp.sqrt(cp.maximum(B2, cp.float32(1e-30)))
    rho_safe = cp.maximum(rho_a.astype(cp.float64), 1e-30)
    nH = rho_safe * _NH_PER_RHO
    f_neut = (1.0 - cp.clip(xh_a.astype(cp.float64), 0.0, 1.0)) if xh_a is not None else 1.0
    f_shield = ((nH * nH) / (nH * nH + 300.0 * 300.0)) * f_neut

    if eta_ad_override is not None:
        eta_A = cp.full(m_a, float(eta_ad_override), dtype=cp.float64)
    else:
        rho_cgs = rho_safe * _RHO_CODE_TO_CGS
        rho_ion = U.C_ION_CGS * cp.sqrt(rho_cgs)
        nu_ni_code = U.GAMMA_AD_CGS * rho_ion * U.MYR_S   # Myr^-1
        vA2 = B2.astype(cp.float64) / rho_safe
        eta_A = f_shield * (vA2 / cp.maximum(nu_ni_code, 1e-30))

    if eta_ohm_override is not None:
        eta_O = cp.full(m_a, float(eta_ohm_override), dtype=cp.float64)
    else:
        T_safe = cp.maximum(temp_a.astype(cp.float64), 3.0)
        eta_O_cgs = 7.4e18 * cp.sqrt(cp.maximum(nH / 1.0e12, 0.0) * (T_safe / 10.0))
        eta_O = f_neut * eta_O_cgs * U.DIFF_CGS_TO_CODE

    if eta_hall_override is not None:
        eta_H = cp.full(m_a, float(eta_hall_override), dtype=cp.float64)
    elif do_hall:
        B_G = Bmag.astype(cp.float64) / U.B_G_TO_CODE
        eta_H_cgs = -1.0e19 * (B_G / 1.0e-3) * (
            cp.sqrt(cp.maximum(nH / 1.0e8, 0.0)) / (1.0 + (nH / 1.0e11) ** 1.5))
        eta_H = f_shield * eta_H_cgs * U.DIFF_CGS_TO_CODE
    else:
        eta_H = cp.zeros(m_a, dtype=cp.float64)

    if cs_a is not None and eta_ad_override is None and eta_ohm_override is None and eta_hall_override is None:
        vfast = cp.sqrt(cs_a.astype(cp.float64)**2 + B2.astype(cp.float64) / rho_safe)
        eta_cap = 0.5 * vfast * h_a.astype(cp.float64)
        eta_A = cp.minimum(eta_A, eta_cap)
        eta_O = cp.minimum(eta_O, eta_cap)
        eta_H = cp.clip(eta_H, -0.25 * eta_cap, 0.25 * eta_cap)

    JdotB = (J_a * B_a).sum(axis=1)
    B2_safe = cp.maximum(B2, cp.float32(1e-30))
    proj = cp.where(B2 > 1e-30, JdotB / B2_safe, cp.float32(0.0))
    J_perp = J_a - proj[:, None] * B_a

    B_hat = cp.where((B2 > 1e-30)[:, None], B_a / Bmag[:, None], cp.float32(0.0))
    J_cross_Bhat = cp.cross(J_a, B_hat)

    eta_O_f = eta_O.astype(cp.float32)
    eta_A_f = eta_A.astype(cp.float32)
    eta_H_f = eta_H.astype(cp.float32)
    E_ni_a = (eta_O_f[:, None] * J_a + eta_H_f[:, None] * J_cross_Bhat
              + eta_A_f[:, None] * J_perp).astype(cp.float32)
    eta_tot_a = (eta_O_f + eta_A_f + cp.abs(eta_H_f)).astype(cp.float32)
    dudt_ni_a = ((J_a * (eta_O_f[:, None] * J_a + eta_A_f[:, None] * J_perp)).sum(axis=1)
                 / cp.maximum(rho_a, cp.float32(1e-30))).astype(cp.float32)
    if active_idx is not None:
        E_ni[active_idx] = E_ni_a
        eta_tot[active_idx] = eta_tot_a
        dudt_ni[active_idx] = dudt_ni_a
    elif out is not None:
        E_ni[...] = E_ni_a
        eta_tot[...] = eta_tot_a
        dudt_ni[...] = dudt_ni_a
    else:
        E_ni = cp.ascontiguousarray(E_ni_a)
        eta_tot = eta_tot_a
        dudt_ni = dudt_ni_a
    return divB, J, E_ni, eta_tot, dudt_ni


def mhd_forces(tree, pos, vel, mass, h, rho, omega, press, csnd, divv, curl2,
               B, psi, divB, E_ni, eta_tot, dudt_ni, acc, ncount=None,
               active_idx=None, out=None,
               alpha=1.0, beta=2.0, alpha_B=1.0, sigma_c=1.0, sigma_damp=1.0,
               cfl=0.25, pmag_ext=0.0, rho_floor=0.0, nimhd=True, block=128):
    """Compute symmetric grad-h SPMHD forces, du/dt, d(B/rho)/dt, dpsi/dt, dt."""
    n = int(pos.shape[0])
    if out is None:
        dudt = cp.empty(n, dtype=cp.float32)
        dbrhodt = cp.empty((n, 3), dtype=cp.float32)
        dpsidt = cp.empty(n, dtype=cp.float32)
        psi_tau = cp.empty(n, dtype=cp.float32)
        dt = cp.empty(n, dtype=cp.float32)
    else:
        dt, dudt, dbrhodt, dpsidt, psi_tau = out
    n_act = int(active_idx.shape[0]) if active_idx is not None else n
    if n_act == 0:
        return dt, dudt, dbrhodt, dpsidt, psi_tau
    nc_arr = ncount if ncount is not None else cp.full(n, 64, dtype=cp.int32)
    act_ptr = active_idx if active_idx is not None else cp.uint64(0)
    grid = (int((n_act + block - 1) // block),)
    _mhd_force_k(grid, (block,), (
        pos, vel, mass, h, rho, omega, press, csnd, divv, curl2,
        B, psi, divB, E_ni, eta_tot, dudt_ni,
        tree.com, tree.size, tree.hmax, tree.child, tree.nchild,
        tree.pstart, tree.pend, nc_arr, act_ptr,
        acc, dudt, dbrhodt, dpsidt, psi_tau, dt,
        np.float32(alpha), np.float32(beta), np.float32(alpha_B),
        np.float32(sigma_c), np.float32(sigma_damp), np.float32(cfl),
        np.float32(pmag_ext), np.float32(rho_floor),
        np.int32(1 if nimhd else 0), np.int32(n_act)))
    return dt, dudt, dbrhodt, dpsidt, psi_tau
