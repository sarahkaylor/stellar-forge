"""Smoothed-particle hydrodynamics: density, smoothing length, and forces.

Standard variational Lagrangian SPH (Springel & Hernquist 2002; Price 2012)
with the M4 cubic-spline kernel:

    W(q) = 1/(pi h^3) * (1 - 3/2 q^2 + 3/4 q^3)      0 <= q < 1
    W(q) = 1/(pi h^3) * 1/4 (2 - q)^3                1 <= q < 2
    q = r/h,  support 2h

Smoothing lengths are solved iteratively to satisfy the continuous relation
h_i = eta (m_i / rho_i)^(1/3) (with eta = (3 N_tgt / (32 pi))^(1/3)) via
Newton-Raphson directly against the octree, eliminating neighbour-list
overflows and integer-counting jitter.

Momentum and internal energy are evolved with the strictly conservative
variable-h (grad-h) equations:

    dv_i/dt = -sum_j m_j [ P_i/(Omega_i rho_i^2) grad_i W(r_ij, h_i)
                         + P_j/(Omega_j rho_j^2) grad_i W(r_ij, h_j)
                         + Pi_ij grad_i Wbar_ij ]

    du_i/dt = (P_i / (Omega_i rho_i^2)) sum_j m_j v_ij . grad_i W(r_ij, h_i)
            + 0.5 sum_j m_j Pi_ij v_ij . grad_i Wbar_ij

where the pair walk visits every pair with r_ij < 2 max(h_i, h_j) using the
octree's per-node h_max bound, ensuring exact Newton's 3rd law (F_ij = -F_ji)
and total energy conservation for arbitrary smoothing-length variations.

Artificial viscosity Pi_ij is Monaghan (1992/1997) with the Balsara (1995)
shear switch:

    Pi_ij = 0.5 (f_i + f_j) * (-alpha c_bar mu_ij + beta mu_ij^2) / rho_bar
    mu_ij = h_ij (v_ij . r_ij) / (r_ij^2 + 0.01 h_ij^2)    for v_ij . r_ij < 0

References
----------
Monaghan 1992, ARA&A 30, 543 (SPH review)
Monaghan 1997, JCP 136, 298 (AV with signal velocity)
Balsara 1995, JCP 121, 357 (shear switch)
Springel & Hernquist 2002, MNRAS 333, 649 (variational grad-h SPH)
Price 2012, JCP 231, 759 (SPH for astrophysics)
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from .units import G as G_CODE

_WKERN_DEV = r"""
#define MAXSTACK 200
#define NPIF 0.3183098861837907f   // 1/pi  (M4 kernel normalisation in 3-D)

__device__ __forceinline__ float wkern(float r, float h, float* dwdr)
{
    float ih = 1.0f / h;
    float q = r * ih;
    float w, dw;
    if (q < 1.0f) {
        float ih3 = ih * ih * ih;
        w  = NPIF * ih3 * (1.0f - 1.5f * q * q + 0.75f * q * q * q);
        dw = NPIF * ih3 * ih * (-3.0f * q + 2.25f * q * q);
    } else if (q < 2.0f) {
        float t = 2.0f - q;
        float ih3 = ih * ih * ih;
        w  = NPIF * ih3 * 0.25f * t * t * t;
        dw = NPIF * ih3 * ih * (-0.75f * t * t);
    } else {
        w = 0.0f;
        dw = 0.0f;
    }
    *dwdr = dw;
    return w;
}
"""

DENS_TREE_SRC = _WKERN_DEV + r"""
extern "C" __global__ void density_h_tree(
    const float* __restrict__ pos,
    const float* __restrict__ pmass,
    const float* __restrict__ vel,
    const float* __restrict__ com,
    const float* __restrict__ nsize,
    const int*   __restrict__ child,
    const int*   __restrict__ nchild,
    const int*   __restrict__ pstart,
    const int*   __restrict__ pend,
    const float* __restrict__ h_in,
    const int*   __restrict__ active_idx,
    float* __restrict__ rho_out,
    float* __restrict__ h_out,
    float* __restrict__ omega_out,
    float* __restrict__ divv_out,
    float* __restrict__ curl2_out,
    int*   __restrict__ ncount_out,
    float ntgt, float cs, float hmin, float hmax, int n_act)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_act) return;
    int i = (active_idx != nullptr) ? active_idx[tid] : tid;

    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float mi = pmass[i];
    float h = fminf(fmaxf(h_in[i], hmin), hmax);
    float inv3 = 1.7320508f;   // sqrt(3): max COM-to-corner distance in cube
    // eta^3 = 3 N_tgt / (32 pi) so (4pi/3)(2h)^3 rho = N_tgt m_i
    float target_mh3 = (3.0f * ntgt / 32.0f) * NPIF * mi;

    int stack[MAXSTACK];

    // ---- Newton-Raphson solve for h_i = eta (m_i / rho_i)^(1/3) ---------
    for (int it = 0; it < 8; it++) {
        float R = 2.0f * h;
        float R2 = R * R;
        float ih = 1.0f / h;
        float ih3 = ih * ih * ih;
        // self-contribution at r = 0
        float rho = mi * NPIF * ih3;
        float drhodh = -3.0f * rho * ih;

        int sp = 0;
        stack[sp++] = 0;
        while (sp > 0) {
            int j = stack[--sp];
            float dx = com[3*j+0] - px, dy = com[3*j+1] - py, dz = com[3*j+2] - pz;
            float d = sqrtf(dx*dx + dy*dy + dz*dz);
            if (d > R + inv3 * nsize[j]) continue;
            int nc = nchild[j];
            if (nc > 0) {
                int c0 = child[j];
                #pragma unroll 1
                for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
            } else {
                int a0 = pstart[j], a1 = pend[j];
                for (int k = a0; k < a1; k++) {
                    if (k == i) continue;
                    float ex = px - pos[3*k+0], ey = py - pos[3*k+1], ez = pz - pos[3*k+2];
                    float r2 = ex*ex + ey*ey + ez*ez;
                    if (r2 >= R2) continue;
                    float r = sqrtf(r2);
                    float dw;
                    float w = wkern(r, h, &dw);
                    float mk = pmass[k];
                    rho += mk * w;
                    drhodh -= mk * (3.0f * w + r * dw) * ih;
                }
            }
        }
        float cur_mh3 = rho * h * h * h;
        float omega = 1.0f + (h / (3.0f * fmaxf(rho, 1e-30f))) * drhodh;
        float h_new;
        if (omega > 0.25f) {
            h_new = h * (1.0f - (cur_mh3 - target_mh3) / (3.0f * fmaxf(cur_mh3, 1e-30f) * omega));
        } else {
            h_new = h * cbrtf(target_mh3 / fmaxf(cur_mh3, 1e-30f));
        }
        // damp large jumps and enforce [hmin, hmax]
        h_new = fminf(fmaxf(h_new, 0.6f * h), 1.5f * h);
        h_new = fminf(fmaxf(h_new, hmin), hmax);
        if (fabsf(h_new - h) <= 1e-5f * h) {
            h = h_new;
            break;
        }
        h = h_new;
    }

    // ---- final pass at converged h: rho, Omega, div v, curl v, ncount ---
    float R = 2.0f * h;
    float R2 = R * R;
    float ih = 1.0f / h;
    float ih3 = ih * ih * ih;
    float rho = mi * NPIF * ih3;
    float drhodh = -3.0f * rho * ih;
    float div = 0.0f;
    float cx = 0.0f, cy = 0.0f, cz = 0.0f;
    float vx = vel[3*i+0], vy = vel[3*i+1], vz = vel[3*i+2];
    int nreal = 0;

    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int j = stack[--sp];
        float dx = com[3*j+0] - px, dy = com[3*j+1] - py, dz = com[3*j+2] - pz;
        float d = sqrtf(dx*dx + dy*dy + dz*dz);
        if (d > R + inv3 * nsize[j]) continue;
        int nc = nchild[j];
        if (nc > 0) {
            int c0 = child[j];
            #pragma unroll 1
            for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
        } else {
            int a0 = pstart[j], a1 = pend[j];
            for (int k = a0; k < a1; k++) {
                if (k == i) continue;
                float ex = px - pos[3*k+0], ey = py - pos[3*k+1], ez = pz - pos[3*k+2];
                float r2 = ex*ex + ey*ey + ez*ez;
                if (r2 >= R2) continue;
                nreal++;
                float r = sqrtf(r2) + 1e-12f;
                float dw;
                float w = wkern(r, h, &dw);
                float mk = pmass[k];
                rho += mk * w;
                drhodh -= mk * (3.0f * w + r * dw) * ih;
                float inv_r = 1.0f / r;
                float gx = dw * ex * inv_r, gy = dw * ey * inv_r, gz = dw * ez * inv_r;
                float ux = vel[3*k+0] - vx, uy = vel[3*k+1] - vy, uz = vel[3*k+2] - vz;
                div += mk * (ux * gx + uy * gy + uz * gz);
                cx  += mk * (uy * gz - uz * gy);
                cy  += mk * (uz * gx - ux * gz);
                cz  += mk * (ux * gy - uy * gx);
            }
        }
    }

    if (rho < 1e-30f) rho = 1e-30f;
    float omega = 1.0f;
    if (h > hmin * 1.001f && h < hmax * 0.999f) {
        omega = 1.0f + (h / (3.0f * rho)) * drhodh;
        omega = fminf(fmaxf(omega, 0.5f), 2.0f);
    }
    float inv_or = 1.0f / (omega * rho);
    div *= inv_or;
    cx *= inv_or; cy *= inv_or; cz *= inv_or;
    float c2 = cx*cx + cy*cy + cz*cz;
    float eps = 1e-4f * cs * ih;

    rho_out[i] = rho;
    h_out[i] = h;
    omega_out[i] = omega;
    divv_out[i] = div;
    curl2_out[i] = c2 + eps * eps;
    ncount_out[i] = nreal;
}
"""

FORCE_TREE_SRC = _WKERN_DEV + r"""
extern "C" __global__ void sph_force_tree(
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
    const float* __restrict__ com,
    const float* __restrict__ nsize,
    const float* __restrict__ nhmax,
    const int*   __restrict__ child,
    const int*   __restrict__ nchild,
    const int*   __restrict__ pstart,
    const int*   __restrict__ pend,
    const int*   __restrict__ active_idx,
    float* __restrict__ acc,
    float* __restrict__ dudt,
    float* __restrict__ dt_out,
    float alpha, float beta, float cfl, int n_act)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= n_act) return;
    int i = (active_idx != nullptr) ? active_idx[tid] : tid;

    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float vx = vel[3*i+0], vy = vel[3*i+1], vz = vel[3*i+2];
    float hi = h[i], rhoi = rho[i], omegai = omega[i], pi = press[i], csi = csnd[i];
    if (!(rhoi > 0.f) || !(hi > 0.f)) {
        dudt[i] = 0.0f;
        dt_out[i] = 1e30f;
        return;
    }

    float fi_p = pi / (omegai * rhoi * rhoi);
    float adivi = fabsf(divv[i]);
    float fi_b = adivi / (adivi + sqrtf(curl2[i]));
    float inv3 = 1.7320508f;

    float ax = 0.f, ay = 0.f, az = 0.f;
    float du = 0.f;
    float vsig = 2.0f * csi;

    int stack[MAXSTACK];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int j = stack[--sp];
        float dxn = com[3*j+0] - px, dyn = com[3*j+1] - py, dzn = com[3*j+2] - pz;
        float dn = sqrtf(dxn*dxn + dyn*dyn + dzn*dzn);
        // Symmetric cull: visit any node that could hold a particle k with
        // r_ik < 2 * max(h_i, h_k).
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
                if (k == i) continue;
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

                float mk = pmass[k];
                float rhok = rho[k];
                float fk_p = press[k] / (omega[k] * rhok * rhok);
                float p_sc = mk * (fi_p * dwi + fk_p * dwk) * inv_r;
                ax -= p_sc * dx;
                ay -= p_sc * dy;
                az -= p_sc * dz;

                float vrx = vx - vel[3*k+0], vry = vy - vel[3*k+1], vrz = vz - vel[3*k+2];
                float vdotr = vrx * dx + vry * dy + vrz * dz;
                // Adiabatic PdV work (Springel & Hernquist 2002 / Price 2012)
                du += mk * fi_p * vdotr * dwi * inv_r;

                float csk = csnd[k];
                if (vdotr < 0.0f) {
                    float hij = 0.5f * (hi + hk);
                    float mu = hij * vdotr / (r2 + 0.01f * hij * hij);   // negative
                    float rhobar = 0.5f * (rhoi + rhok);
                    float csbar = 0.5f * (csi + csk);
                    float adivk = fabsf(divv[k]);
                    float fk_b = adivk / (adivk + sqrtf(curl2[k]));
                    float balsara = 0.5f * (fi_b + fk_b);
                    // Monaghan (1992) AV with Balsara (1995) shear switch
                    float Pi_ij = balsara * (-alpha * csbar * mu + beta * mu * mu)
                                  / fmaxf(rhobar, 1e-30f);
                    float dwbar = 0.5f * (dwi + dwk);
                    float av_sc = mk * Pi_ij * dwbar * inv_r;
                    ax -= av_sc * dx;
                    ay -= av_sc * dy;
                    az -= av_sc * dz;
                    // Viscous shock heating (+0.5 sum m_k Pi_ij v_ik . grad_i Wbar)
                    du += 0.5f * av_sc * vdotr;
                    float wij = vdotr * inv_r;   // negative
                    float vm = csi + csk - 3.0f * wij;
                    if (vm > vsig) vsig = vm;
                } else {
                    float vm = csi + csk;
                    if (vm > vsig) vsig = vm;
                }
            }
        }
    }

    acc[3*i+0] += ax;
    acc[3*i+1] += ay;
    acc[3*i+2] += az;
    dudt[i] = du;
    dt_out[i] = cfl * 2.0f * hi / (vsig + 1e-6f);
}
"""

_BIN_SMOOTH_SRC = r"""
#define MAXSTACK 200
extern "C" __global__ void smooth_bins_tree(
    const float* __restrict__ pos,
    const float* __restrict__ h,
    const int*   __restrict__ bins_in,
    const float* __restrict__ com,
    const float* __restrict__ nsize,
    const float* __restrict__ nhmax,
    const int*   __restrict__ child,
    const int*   __restrict__ nchild,
    const int*   __restrict__ pstart,
    const int*   __restrict__ pend,
    int*   __restrict__ bins_out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    int bi = bins_in[i];
    if (bi < 0) { bins_out[i] = bi; return; }
    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float hi = h[i];
    float inv3 = 1.7320508f;
    int bmax = bi;
    int stack[MAXSTACK], sp = 0;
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
            for (int k = pstart[j]; k < pend[j]; k++) {
                if (k == i) continue;
                int bk = bins_in[k];
                if (bk - 1 <= bmax) continue;
                float hk = h[k];
                float rmax = 2.0f * fmaxf(hi, hk);
                float dx = px - pos[3*k+0], dy = py - pos[3*k+1], dz = pz - pos[3*k+2];
                if (dx*dx + dy*dy + dz*dz < rmax * rmax) {
                    bmax = bk - 1;
                }
            }
        }
    }
    bins_out[i] = bmax;
}
"""

_dens_tree_k = cp.RawKernel(DENS_TREE_SRC, "density_h_tree", options=("-std=c++17",))
_force_tree_k = cp.RawKernel(FORCE_TREE_SRC, "sph_force_tree", options=("-std=c++17",))
_bin_smooth_k = cp.RawKernel(_BIN_SMOOTH_SRC, "smooth_bins_tree", options=("-std=c++17",))


def smooth_timestep_bins(tree, pos, h, bins, block=128):
    """Saitoh & Makino (2009) factor-of-2 neighbour timestep limiter."""
    n = int(pos.shape[0])
    out = cp.empty_like(bins)
    if n == 0:
        return out
    grid = (int((n + block - 1) // block),)
    _bin_smooth_k(grid, (block,), (
        pos, h, bins, tree.com, tree.size, tree.hmax,
        tree.child, tree.nchild, tree.pstart, tree.pend, out, np.int32(n)))
    return out


def compute_density(tree, pos, mass, vel, h_in, ntgt=64.0, cs=0.19,
                    hmin=1e-6, hmax=10.0, active_idx=None, out=None, block=128):
    """Solve smoothing lengths and compute rho, Omega, div v, curl^2, ncount."""
    n = pos.shape[0]
    if out is None:
        rho = cp.empty(n, dtype=cp.float32)
        h_out = cp.empty(n, dtype=cp.float32)
        omega = cp.empty(n, dtype=cp.float32)
        divv = cp.empty(n, dtype=cp.float32)
        curl2 = cp.empty(n, dtype=cp.float32)
        ncount = cp.empty(n, dtype=cp.int32)
    else:
        rho, h_out, omega, divv, curl2, ncount = out
    n_act = int(active_idx.shape[0]) if active_idx is not None else n
    if n_act == 0:
        return rho, h_out, omega, divv, curl2, ncount
    act_ptr = active_idx if active_idx is not None else cp.uint64(0)
    grid = (int((n_act + block - 1) // block),)
    _dens_tree_k(grid, (block,), (
        pos, mass, vel, tree.com, tree.size, tree.child, tree.nchild,
        tree.pstart, tree.pend, h_in, act_ptr,
        rho, h_out, omega, divv, curl2, ncount,
        np.float32(ntgt), np.float32(cs), np.float32(hmin), np.float32(hmax),
        np.int32(n_act)))
    return rho, h_out, omega, divv, curl2, ncount


def sph_forces(tree, pos, vel, mass, h, rho, omega, press, csnd, divv, curl2,
               acc, dudt=None, dt_out=None, active_idx=None,
               alpha=1.0, beta=2.0, cfl=0.25, block=128):
    """Compute symmetric grad-h SPH accelerations, du/dt, and CFL timesteps."""
    n = pos.shape[0]
    if dudt is None:
        dudt = cp.empty(n, dtype=cp.float32)
    dt = dt_out if dt_out is not None else cp.empty(n, dtype=cp.float32)
    n_act = int(active_idx.shape[0]) if active_idx is not None else n
    if n_act == 0:
        return dt, dudt
    act_ptr = active_idx if active_idx is not None else cp.uint64(0)
    grid = (int((n_act + block - 1) // block),)
    _force_tree_k(grid, (block,), (
        pos, vel, mass, h, rho, omega, press, csnd, divv, curl2,
        tree.com, tree.size, tree.hmax, tree.child, tree.nchild,
        tree.pstart, tree.pend, act_ptr, acc, dudt, dt,
        np.float32(alpha), np.float32(beta), np.float32(cfl), np.int32(n_act)))
    return dt, dudt
