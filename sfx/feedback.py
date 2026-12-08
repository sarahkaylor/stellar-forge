"""Protostellar feedback: radiative heating, dust radiation pressure, and bipolar outflows.

1. Radiative heating (Chandler & Richer 2000; Offner et al. 2009; Bate 2009):
   Dust grains with Planck-mean opacity kappa_P(T) ~ T reach radiative
   equilibrium around luminous protostars with flux superposition in T^5:

       T_eq = [ T_baro^5 + RAD_T5_K * sum_s L_s / (r_is^2 + eps_is^2) ]^(1/5)

   calibrated to T_dust = 38 K (L/Lsun)^(1/5) (r / 100 AU)^(-2/5), combined
   with gas-dust collisional coupling f_gd = n_H / (n_H + n_crit) (Goldsmith
   2001, n_crit = 1e4 cm^-3) so dense protostellar envelopes warm to 20-150 K
   (suppressing artificial fragmentation) while diffuse gas remains at ~10 K.

2. Dust radiation pressure (Krumholz et al. 2009; Grudic et al. 2021):
   Direct + reprocessed IR momentum transfer on dusty gas:

       a_rad,i = (kappa_IR / (4 pi c)) * sum_s L_s * phi'(r_is, eps_is) * r_is

   with kappa_IR = 5 cm^2/g, naturally reproducing the dust Eddington limit
   that halts runaway super-massive accretion onto O/B stars.

3. Bipolar protostellar outflows (Matzner & McKee 2000; Federrath et al. 2014):
   When a sink accretes mass dm_s, it launches bipolar momentum
   dp_s = (f_w v_w) * dm_s along its accreted spin axis J_hat = J_s / |J_s|
   within a 30-degree half-opening cone in the shell [0.5 r_acc, 2.5 r_acc].
   Any lobe asymmetry applies exact equal-and-opposite recoil to the sink so
   total linear momentum (gas + sinks) is conserved to float32 precision.
"""
from __future__ import annotations

import math
import numpy as np
import cupy as cp

from . import units as U
from . import stellar as S
from .tree import SPLINE_GRAV_DEV

C_CGS = 2.99792458e10         # cm / s
AU_PC = 1.0 / 206264.806247   # 1 AU in pc
KAPPA_IR = 5.0                # cm^2 / g, dusty molecular gas IR opacity
N_CRIT_GD = 1.0e4             # cm^-3, gas-dust collisional coupling density

# T_dust = 38 K * (L/Lsun)^(1/5) * (r / 100 AU)^(-2/5)
#   => T^5 = 38^5 * (100 AU in pc)^2 * (L/Lsun) / r_pc^2
RAD_T5_K = (38.0 ** 5) * ((100.0 * AU_PC) ** 2)   # ~18.624 K^5 pc^2 / Lsun

# Dust radiation pressure constant in code units [pc^3 / (Lsun Myr^2)]:
#   a_rad = RAD_PRESS_K * L_lsun * (r_i - r_s) / r^3
RAD_PRESS_K = (KAPPA_IR * S.L_SUN * (U.MYR_S ** 2)) / (4.0 * math.pi * C_CGS * (U.PC_CM ** 3))

# Conversion rho [Msun/pc^3] -> n_H [cm^-3]
NH_PER_RHO = U.MSUN_G / (U.MU_H * U.M_H * (U.PC_CM ** 3))

_RAD_FB_SRC = SPLINE_GRAV_DEV + r"""
#define STILE 256
extern "C" __global__ void radiative_feedback_kernel(
    const float* __restrict__ pos,
    const float* __restrict__ rho,
    const float* __restrict__ soft,
    const float* __restrict__ temp_baro,
    const float* __restrict__ spos,
    const float* __restrict__ slum,
    const float* __restrict__ ssoft,
    float* __restrict__ temp_out,
    float* __restrict__ acc,
    float rad_t5_k, float rad_press_k, float nh_per_rho, float n_crit,
    int do_press, int n, int ns)
{
    __shared__ float sh_pos[3 * STILE];
    __shared__ float sh_lum[STILE];
    __shared__ float sh_eps[STILE];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float px = 0.f, py = 0.f, pz = 0.f, ei = 0.f;
    if (i < n) {
        px = pos[3*i+0]; py = pos[3*i+1]; pz = pos[3*i+2];
        ei = soft[i];
    }
    float flux_t5 = 0.f;
    float ax = 0.f, ay = 0.f, az = 0.f;

    for (int s0 = 0; s0 < ns; s0 += STILE) {
        int tile_n = min(STILE, ns - s0);
        for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
            int s = s0 + t;
            sh_pos[3*t+0] = spos[3*s+0];
            sh_pos[3*t+1] = spos[3*s+1];
            sh_pos[3*t+2] = spos[3*s+2];
            sh_lum[t] = slum[s];
            sh_eps[t] = ssoft[s];
        }
        __syncthreads();
        if (i < n) {
            for (int t = 0; t < tile_n; t++) {
                float lum = sh_lum[t];
                if (lum <= 0.f) continue;
                // r_is points FROM star TO gas (repulsive radiation pressure)
                float dx = px - sh_pos[3*t+0];
                float dy = py - sh_pos[3*t+1];
                float dz = pz - sh_pos[3*t+2];
                float r2 = dx*dx + dy*dy + dz*dz;
                float e = 0.5f * (ei + sh_eps[t]);
                flux_t5 += lum / (r2 + e * e + 1e-12f);
                if (do_press) {
                    float f = lum * spline_grav_f(r2, e);
                    ax += f * dx; ay += f * dy; az += f * dz;
                }
            }
        }
        __syncthreads();
    }

    if (i < n) {
        float tb = fmaxf(temp_baro[i], 3.0f);
        float t5 = tb * tb * tb * tb * tb + rad_t5_k * flux_t5;
        float t_eq = fminf(powf(fmaxf(t5, 1.0f), 0.2f), 2000.0f);
        // Goldsmith (2001) gas-dust collisional coupling (n_crit <= 0 returns T_dust directly)
        float nH = fmaxf(rho[i] * nh_per_rho, 0.0f);
        float f_gd = (n_crit <= 0.0f) ? 1.0f : (nH / (nH + n_crit));
        float t_gas = tb + f_gd * (t_eq - tb);
        temp_out[i] = t_gas;
        if (do_press) {
            // Dust sublimates above ~1500 K; suppress dust opacity smoothly
            float f_dust = (t_eq < 1500.0f) ? 1.0f : 0.0f;
            float k = rad_press_k * f_dust;
            acc[3*i+0] += k * ax;
            acc[3*i+1] += k * ay;
            acc[3*i+2] += k * az;
        }
    }
}
"""

_OUTFLOW_SRC = r"""
#define MAXSTACK 200

extern "C" __global__ void outflow_measure(
    const float* __restrict__ pos, const float* __restrict__ pmass,
    const float* __restrict__ com, const float* __restrict__ nsize,
    const int*   __restrict__ child, const int* __restrict__ nchild,
    const int*   __restrict__ pstart, const int* __restrict__ pend,
    const float* __restrict__ spos, const float* __restrict__ saxis,
    const float* __restrict__ sracc, const float* __restrict__ sdp,
    float* __restrict__ wpos, float* __restrict__ wneg,
    float r_in_f, float r_out_f, float cos_open, int ns, int n)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= ns) return;
    if (sdp[s] <= 0.f) { wpos[s] = 0.f; wneg[s] = 0.f; return; }

    float sx = spos[3*s+0], sy = spos[3*s+1], sz = spos[3*s+2];
    float jx = saxis[3*s+0], jy = saxis[3*s+1], jz = saxis[3*s+2];
    float R_in = r_in_f * sracc[s];
    float R_out = r_out_f * sracc[s];
    float R_in2 = R_in * R_in, R_out2 = R_out * R_out;

    float wp = 0.f, wn = 0.f;
    int stack[MAXSTACK];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int node = stack[--sp];
        float dx = com[3*node+0] - sx, dy = com[3*node+1] - sy, dz = com[3*node+2] - sz;
        float d = sqrtf(dx*dx + dy*dy + dz*dz);
        if (d > R_out + 1.7320508f * nsize[node]) continue;
        int nc = nchild[node];
        if (nc > 0) {
            int c0 = child[node];
            #pragma unroll 1
            for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
        } else {
            int a0 = pstart[node], a1 = pend[node];
            for (int k = a0; k < a1; k++) {
                if (k < 0 || k >= n) continue;
                float ex = pos[3*k+0] - sx, ey = pos[3*k+1] - sy, ez = pos[3*k+2] - sz;
                float r2 = ex*ex + ey*ey + ez*ez;
                if (r2 < R_in2 || r2 >= R_out2) continue;
                float inv_r = rsqrtf(r2 + 1e-18f);
                float mu = (ex * jx + ey * jy + ez * jz) * inv_r;
                if (fabsf(mu) < cos_open) continue;
                float w = mu * mu;
                float mk = pmass[k];
                if (mu > 0.f) wp += mk * w;
                else          wn += mk * w;
            }
        }
    }
    wpos[s] = wp;
    wneg[s] = wn;
}

extern "C" __global__ void outflow_inject(
    const float* __restrict__ pos, const float* __restrict__ pmass,
    float* __restrict__ vel,
    const float* __restrict__ com, const float* __restrict__ nsize,
    const int*   __restrict__ child, const int* __restrict__ nchild,
    const int*   __restrict__ pstart, const int* __restrict__ pend,
    const float* __restrict__ spos, const float* __restrict__ saxis,
    const float* __restrict__ sracc, const float* __restrict__ sdp,
    const float* __restrict__ wpos, const float* __restrict__ wneg,
    float* __restrict__ p_injected,
    float r_in_f, float r_out_f, float cos_open, float v_cap, int ns, int n)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= ns) return;
    float dp_tot = sdp[s];
    if (dp_tot <= 0.f) return;
    float wp = wpos[s], wn = wneg[s];
    if (wp <= 0.f && wn <= 0.f) return;

    float sx = spos[3*s+0], sy = spos[3*s+1], sz = spos[3*s+2];
    float jx = saxis[3*s+0], jy = saxis[3*s+1], jz = saxis[3*s+2];
    float R_in = r_in_f * sracc[s];
    float R_out = r_out_f * sracc[s];
    float R_in2 = R_in * R_in, R_out2 = R_out * R_out;
    float dp_lobe = 0.5f * dp_tot;

    float px_inj = 0.f, py_inj = 0.f, pz_inj = 0.f;
    int stack[MAXSTACK];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int node = stack[--sp];
        float dx = com[3*node+0] - sx, dy = com[3*node+1] - sy, dz = com[3*node+2] - sz;
        float d = sqrtf(dx*dx + dy*dy + dz*dz);
        if (d > R_out + 1.7320508f * nsize[node]) continue;
        int nc = nchild[node];
        if (nc > 0) {
            int c0 = child[node];
            #pragma unroll 1
            for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
        } else {
            int a0 = pstart[node], a1 = pend[node];
            for (int k = a0; k < a1; k++) {
                if (k < 0 || k >= n) continue;
                float ex = pos[3*k+0] - sx, ey = pos[3*k+1] - sy, ez = pos[3*k+2] - sz;
                float r2 = ex*ex + ey*ey + ez*ez;
                if (r2 < R_in2 || r2 >= R_out2) continue;
                float inv_r = rsqrtf(r2 + 1e-18f);
                float mu = (ex * jx + ey * jy + ez * jz) * inv_r;
                if (fabsf(mu) < cos_open) continue;
                float w = mu * mu;
                float wsum = (mu > 0.f) ? wp : wn;
                if (wsum <= 0.f) continue;
                float dv = fminf(dp_lobe * w / wsum, v_cap);
                float sign = (mu > 0.f) ? 1.0f : -1.0f;
                float dvx = sign * dv * jx;
                float dvy = sign * dv * jy;
                float dvz = sign * dv * jz;
                atomicAdd(&vel[3*k+0], dvx);
                atomicAdd(&vel[3*k+1], dvy);
                atomicAdd(&vel[3*k+2], dvz);
                float mk = pmass[k];
                px_inj += mk * dvx;
                py_inj += mk * dvy;
                pz_inj += mk * dvz;
            }
        }
    }
    p_injected[3*s+0] = px_inj;
    p_injected[3*s+1] = py_inj;
    p_injected[3*s+2] = pz_inj;
}
"""

_rad_fb_k = cp.RawKernel(_RAD_FB_SRC, "radiative_feedback_kernel", options=("-std=c++17",))
_out_meas_k = cp.RawKernel(_OUTFLOW_SRC, "outflow_measure", options=("-std=c++17",))
_out_inj_k = cp.RawKernel(_OUTFLOW_SRC, "outflow_inject", options=("-std=c++17",))

# Case-B hydrogen recombination coefficient at T = 10^4 K [cm^3 / s]
ALPHA_B_CGS = 2.59e-13
# Per-particle recombination rate in units of 10^48 photons/s:
#   rec_48 = (m [Msun] * MSUN_G / (MU_H * M_H)) * ALPHA_B * (rho * NH_PER_RHO) / 1e48
_REC48_PER_MRHO = (U.MSUN_G / (U.MU_H * U.M_H)) * ALPHA_B_CGS * NH_PER_RHO * 1.0e-48

_HII_KEY_SRC = r"""
extern "C" __global__ void hii_ray_keys(
    const float* __restrict__ pos,
    float sx, float sy, float sz,
    int n_lat, int n_lon,
    int* __restrict__ ray_out,
    unsigned long long* __restrict__ key_out,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float dx = pos[3*i+0] - sx;
    float dy = pos[3*i+1] - sy;
    float dz = pos[3*i+2] - sz;
    float r = sqrtf(dx*dx + dy*dy + dz*dz);
    float inv_r = 1.0f / (r + 1e-12f);
    float cos_t = fminf(fmaxf(dz * inv_r, -1.0f), 1.0f);
    float phi = atan2f(dy, dx);  // [-pi, pi]
    int iz = (int)(0.5f * (cos_t + 1.0f) * (float)n_lat);
    iz = max(0, min(n_lat - 1, iz));
    int ip = (int)(0.5f * (phi * 0.318309886f + 1.0f) * (float)n_lon);
    if (ip < 0) ip = 0;
    if (ip >= n_lon) ip = n_lon - 1;
    int ray = iz * n_lon + ip;
    ray_out[i] = ray;
    // IEEE-754 non-negative float32 bits are strictly monotonic in r
    unsigned int r_bits = __float_as_uint(r);
    key_out[i] = (((unsigned long long)ray) << 32) | (unsigned long long)r_bits;
}
"""

_WIND_SRC = r"""
#define MAXSTACK 200

extern "C" __global__ void wind_measure(
    const float* __restrict__ pos, const float* __restrict__ pmass,
    const float* __restrict__ com, const float* __restrict__ nsize,
    const int*   __restrict__ child, const int* __restrict__ nchild,
    const int*   __restrict__ pstart, const int* __restrict__ pend,
    const float* __restrict__ spos, const float* __restrict__ sracc,
    const float* __restrict__ sdp, float* __restrict__ m_shell,
    float r_in_f, float r_out_f, int ns, int n)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= ns) return;
    if (sdp[s] <= 0.f) { m_shell[s] = 0.f; return; }
    float sx = spos[3*s+0], sy = spos[3*s+1], sz = spos[3*s+2];
    float R_in = r_in_f * sracc[s], R_out = r_out_f * sracc[s];
    float R_in2 = R_in * R_in, R_out2 = R_out * R_out;
    float ms = 0.f;
    int stack[MAXSTACK], sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int node = stack[--sp];
        float dx = com[3*node+0] - sx, dy = com[3*node+1] - sy, dz = com[3*node+2] - sz;
        if (sqrtf(dx*dx + dy*dy + dz*dz) > R_out + 1.7320508f * nsize[node]) continue;
        int nc = nchild[node];
        if (nc > 0) {
            int c0 = child[node];
            #pragma unroll 1
            for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
        } else {
            for (int k = pstart[node]; k < pend[node]; k++) {
                if (k < 0 || k >= n) continue;
                float ex = pos[3*k+0] - sx, ey = pos[3*k+1] - sy, ez = pos[3*k+2] - sz;
                float r2 = ex*ex + ey*ey + ez*ez;
                if (r2 >= R_in2 && r2 < R_out2) ms += pmass[k];
            }
        }
    }
    m_shell[s] = ms;
}

extern "C" __global__ void wind_inject(
    const float* __restrict__ pos, const float* __restrict__ pmass,
    float* __restrict__ vel,
    const float* __restrict__ com, const float* __restrict__ nsize,
    const int*   __restrict__ child, const int* __restrict__ nchild,
    const int*   __restrict__ pstart, const int* __restrict__ pend,
    const float* __restrict__ spos, const float* __restrict__ sracc,
    const float* __restrict__ sdp, const float* __restrict__ m_shell,
    float* __restrict__ p_injected,
    float r_in_f, float r_out_f, float v_cap, int ns, int n)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= ns) return;
    float dp = sdp[s], ms = m_shell[s];
    if (dp <= 0.f || ms <= 0.f) return;
    float sx = spos[3*s+0], sy = spos[3*s+1], sz = spos[3*s+2];
    float R_in = r_in_f * sracc[s], R_out = r_out_f * sracc[s];
    float R_in2 = R_in * R_in, R_out2 = R_out * R_out;
    float dv = fminf(dp / ms, v_cap);
    float px = 0.f, py = 0.f, pz = 0.f;
    int stack[MAXSTACK], sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int node = stack[--sp];
        float dx = com[3*node+0] - sx, dy = com[3*node+1] - sy, dz = com[3*node+2] - sz;
        if (sqrtf(dx*dx + dy*dy + dz*dz) > R_out + 1.7320508f * nsize[node]) continue;
        int nc = nchild[node];
        if (nc > 0) {
            int c0 = child[node];
            #pragma unroll 1
            for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
        } else {
            for (int k = pstart[node]; k < pend[node]; k++) {
                if (k < 0 || k >= n) continue;
                float ex = pos[3*k+0] - sx, ey = pos[3*k+1] - sy, ez = pos[3*k+2] - sz;
                float r2 = ex*ex + ey*ey + ez*ez;
                if (r2 < R_in2 || r2 >= R_out2) continue;
                float inv_r = rsqrtf(r2 + 1e-18f);
                float dvx = dv * ex * inv_r;
                float dvy = dv * ey * inv_r;
                float dvz = dv * ez * inv_r;
                atomicAdd(&vel[3*k+0], dvx);
                atomicAdd(&vel[3*k+1], dvy);
                atomicAdd(&vel[3*k+2], dvz);
                float mk = pmass[k];
                px += mk * dvx; py += mk * dvy; pz += mk * dvz;
            }
        }
    }
    p_injected[3*s+0] = px; p_injected[3*s+1] = py; p_injected[3*s+2] = pz;
}
"""

_hii_key_k = cp.RawKernel(_HII_KEY_SRC, "hii_ray_keys", options=("-std=c++17",))
_wind_meas_k = cp.RawKernel(_WIND_SRC, "wind_measure", options=("-std=c++17",))
_wind_inj_k = cp.RawKernel(_WIND_SRC, "wind_inject", options=("-std=c++17",))


def apply_radiative_feedback(pos, rho, soft, temp_baro, sinks, acc=None,
                             do_pressure=True, n_crit=N_CRIT_GD,
                             return_tdust=False):
    """Compute protostellar-heated gas (or dust) temperature and dust rad. pressure.

    When ``return_tdust=True``, returns the dust radiative-equilibrium
    temperature ``T_dust`` directly (without algebraic gas-dust blending) so
    the non-equilibrium thermochemistry solver can compute collisional gas-dust
    energy transfer explicitly.
    """
    ns = len(sinks)
    n = int(pos.shape[0])
    if ns == 0 or n == 0:
        return temp_baro
    q = sinks.tracker.quantities(sinks.mass)
    slum = cp.asarray(np.asarray(q["luminosity"], dtype=np.float32))
    spos = cp.asarray(sinks.pos, dtype=cp.float32)
    ssoft = cp.asarray(sinks.soft, dtype=cp.float32)
    temp_out = cp.empty_like(temp_baro)
    acc_buf = acc if (acc is not None and do_pressure) else cp.empty((1, 3), dtype=cp.float32)
    blk = 128
    grid = int((n + blk - 1) // blk)
    nc_arg = 0.0 if return_tdust else float(n_crit)
    _rad_fb_k((grid,), (blk,), (
        pos, rho, soft, temp_baro, spos, slum, ssoft, temp_out, acc_buf,
        np.float32(RAD_T5_K), np.float32(RAD_PRESS_K),
        np.float32(NH_PER_RHO), np.float32(nc_arg),
        np.int32(1 if (acc is not None and do_pressure) else 0),
        np.int32(n), np.int32(ns)))
    return temp_out


def compute_hii_ionization(pos, pmass, rho, sinks, n_lat=6, n_lon=8):
    """Compute directional 3-D Strömgren H II ionization fraction x_HII in [0, 1].

    Divides the sphere around each ionizing star (M >= 5 Msun, Q_H > 1e44 s^-1)
    into ``n_lat * n_lon`` (default 48) equal-solid-angle rays and integrates
    exact Case-B recombination rate sum_k (m_k / (mu_H m_H)) alpha_B n_{H,k}
    radially outward along every ray until the ray photon budget Q_H / N_ray
    is exhausted. Dense filaments naturally cast ionization shadows while
    low-density cavities open champagne flows.
    """
    n = int(pos.shape[0])
    x_hii = cp.zeros(n, dtype=cp.float32)
    if n == 0 or len(sinks) == 0:
        return x_hii

    q_h = S.ionizing_photon_rate(sinks.mass)
    ion_idx = np.flatnonzero(q_h > 1.0e44)
    if len(ion_idx) == 0:
        return x_hii

    n_ray = int(n_lat * n_lon)
    rec_48 = (pmass.astype(cp.float64) * rho.astype(cp.float64)) * _REC48_PER_MRHO
    ray_buf = cp.empty(n, dtype=cp.int32)
    key_buf = cp.empty(n, dtype=cp.uint64)
    ray_ids = cp.arange(n_ray, dtype=cp.int32)
    blk = 256
    grid = (int((n + blk - 1) // blk),)

    for s in ion_idx:
        q48_ray = float(q_h[s] * 1.0e-48) / float(n_ray)
        sx, sy, sz = float(sinks.pos[s, 0]), float(sinks.pos[s, 1]), float(sinks.pos[s, 2])
        _hii_key_k(grid, (blk,), (
            pos, np.float32(sx), np.float32(sy), np.float32(sz),
            np.int32(n_lat), np.int32(n_lon), ray_buf, key_buf, np.int32(n)))
        order = cp.argsort(key_buf)
        ray_s = ray_buf[order]
        rec_s = rec_48[order]
        cs = cp.cumsum(rec_s)
        starts = cp.searchsorted(ray_s, ray_ids, side="left")
        base = cp.where(starts > 0, cs[cp.maximum(starts - 1, 0)], 0.0)
        cum_before = cs - rec_s - base[ray_s]
        x_s = cp.clip((q48_ray - cum_before) / cp.maximum(rec_s, 1.0e-30), 0.0, 1.0).astype(cp.float32)
        x_hii[order] = cp.maximum(x_hii[order], x_s)

    return x_hii


def apply_stellar_winds(tree, pos, pmass, vel, sinks, dt,
                        r_in_f=0.5, r_out_f=3.5, v_cap=30.0):
    """Inject momentum-conserving radial OB stellar winds around massive stars."""
    ns = len(sinks)
    n = int(pos.shape[0])
    if ns == 0 or n == 0 or dt <= 0.0:
        return 0.0
    pdot = S.wind_momentum_rate(sinks.mass)
    if not np.any(pdot > 0.0):
        return 0.0
    dp = (pdot * float(dt)).astype(np.float32)
    spos_d = cp.asarray(sinks.pos, dtype=cp.float32)
    sracc_d = cp.asarray(sinks.racc, dtype=cp.float32)
    sdp_d = cp.asarray(dp, dtype=cp.float32)
    mshell_d = cp.zeros(ns, dtype=cp.float32)
    p_inj_d = cp.zeros((ns, 3), dtype=cp.float32)
    blk = 64
    grid = (int((ns + blk - 1) // blk),)
    _wind_meas_k(grid, (blk,), (
        pos, pmass, tree.com, tree.size, tree.child, tree.nchild,
        tree.pstart, tree.pend, spos_d, sracc_d, sdp_d, mshell_d,
        np.float32(r_in_f), np.float32(r_out_f), np.int32(ns), np.int32(n)))
    _wind_inj_k(grid, (blk,), (
        pos, pmass, vel, tree.com, tree.size, tree.child, tree.nchild,
        tree.pstart, tree.pend, spos_d, sracc_d, sdp_d, mshell_d, p_inj_d,
        np.float32(r_in_f), np.float32(r_out_f), np.float32(v_cap),
        np.int32(ns), np.int32(n)))
    p_inj = cp.asnumpy(p_inj_d)
    sinks.vel = (sinks.vel - p_inj / np.maximum(sinks.mass, 1e-30)[:, None]).astype(np.float32)
    return float(dp.sum())


def apply_outflows(tree, pos, pmass, vel, sinks, dm_accreted,
                   f_kep=0.08, v_wind_max=25.0, v_cap=20.0,
                   r_in_f=0.5, r_out_f=2.5, open_deg=30.0):
    """Launch momentum-conserving bipolar protostellar jets along each sink's spin axis.

    Parameters
    ----------
    dm_accreted : ndarray (ns,)
        Mass [Msun] accreted by each sink this step.
    f_kep       : float
        Dimensionless outflow momentum coupling f_w * (v_w / v_Kep) (default 0.08,
        giving f_w v_w ~ 15-25 km/s per Matzner & McKee 2000 / Federrath+ 2014).
    v_wind_max  : float
        Upper cap on specific outflow momentum f_w v_w [km/s].
    v_cap       : float
        Single-step velocity kick cap [pc/Myr] to prevent extreme-speed outliers
        in nearly empty cavities.

    Returns total scalar momentum injected into the gas [Msun pc/Myr].
    """
    ns = len(sinks)
    n = int(pos.shape[0])
    if ns == 0 or n == 0:
        return 0.0
    dm = np.asarray(dm_accreted, dtype=np.float64)
    if not np.any(dm > 0.0):
        return 0.0

    # Specific outflow momentum f_w * v_w = min(f_kep * v_Kep(M, R), v_wind_max)
    r_rsun = np.maximum(sinks.tracker.radius, 0.5)
    m_msun = np.maximum(sinks.mass.astype(np.float64), 1e-3)
    v_kep_kms = 436.7 * np.sqrt(m_msun / r_rsun)
    fw_vw_pcmyr = np.minimum(f_kep * v_kep_kms, v_wind_max) * U.KMS_TO_PCMYR
    dp = (fw_vw_pcmyr * np.maximum(dm, 0.0)).astype(np.float32)

    # Jet unit axis from accreted angular momentum (fallback to deterministic axis)
    jmag = np.linalg.norm(sinks.spin, axis=1)
    axis = np.zeros((ns, 3), dtype=np.float32)
    valid = jmag > 1e-20
    axis[valid] = sinks.spin[valid] / jmag[valid, None]
    if np.any(~valid):
        idx = np.flatnonzero(~valid)
        phi = 2.3999632 * idx
        z = np.cos(1.1 * idx + 0.5)
        rxy = np.sqrt(np.maximum(1.0 - z * z, 0.0))
        axis[~valid, 0] = rxy * np.cos(phi)
        axis[~valid, 1] = rxy * np.sin(phi)
        axis[~valid, 2] = z

    spos_d = cp.asarray(sinks.pos, dtype=cp.float32)
    saxis_d = cp.asarray(axis, dtype=cp.float32)
    sracc_d = cp.asarray(sinks.racc, dtype=cp.float32)
    sdp_d = cp.asarray(dp, dtype=cp.float32)
    wpos_d = cp.zeros(ns, dtype=cp.float32)
    wneg_d = cp.zeros(ns, dtype=cp.float32)
    p_inj_d = cp.zeros((ns, 3), dtype=cp.float32)
    cos_open = float(math.cos(math.radians(open_deg)))

    blk = 64
    grid = (int((ns + blk - 1) // blk),)
    _out_meas_k(grid, (blk,), (
        pos, pmass, tree.com, tree.size, tree.child, tree.nchild,
        tree.pstart, tree.pend, spos_d, saxis_d, sracc_d, sdp_d,
        wpos_d, wneg_d, np.float32(r_in_f), np.float32(r_out_f),
        np.float32(cos_open), np.int32(ns), np.int32(n)))
    _out_inj_k(grid, (blk,), (
        pos, pmass, vel, tree.com, tree.size, tree.child, tree.nchild,
        tree.pstart, tree.pend, spos_d, saxis_d, sracc_d, sdp_d,
        wpos_d, wneg_d, p_inj_d,
        np.float32(r_in_f), np.float32(r_out_f),
        np.float32(cos_open), np.float32(v_cap), np.int32(ns), np.int32(n)))

    # Apply exact equal-and-opposite recoil to each sink so P_gas + P_sink
    # is conserved to floating-point precision even for asymmetric cavities.
    p_inj = cp.asnumpy(p_inj_d)
    sinks.vel = (sinks.vel - p_inj / np.maximum(sinks.mass, 1e-30)[:, None]).astype(np.float32)
    return float(dp.sum())
