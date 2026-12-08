"""Sink particles: formation, gravity, accretion and merging.

A sink particle represents a region that has collapsed beyond what the SPH
resolution can follow.  Creation follows the criteria of Federrath et al.
(2010, ApJ 713, 269) and Bate, Bonnell & Price (1995):

  1. density above a threshold  rho_i > rho_sink
  2. the cell is a local density maximum  (proxy for a potential minimum)
  3. (optional) the gas inside the accretion radius is gravitationally bound:
         E_kin + E_therm + E_grav < 0
  4. no overlap with an existing or newly spawned sink   |r_i - r_s| > r_acc,s
  5. the Jeans length at rho_i is resolved by the kernel:  lambda_J > 4 h_i

Sinks are full N-body particles: they exert cubic-spline softened gravity on
gas, receive the exact Newton's-3rd-law reaction gravity from gas, and interact
gravitationally with each other.  Gas inside r_acc that is bound and infalling
is accreted, conserving mass, linear momentum, and centre-of-mass position.
"""
from __future__ import annotations

import numpy as np
import cupy as cp

from .units import G as G_CODE
from .tree import SPLINE_GRAV_DEV
from .stellar import ProtostarTracker

_LOCALMAX_TREE_SRC = r"""
#define MAXSTACK 200
extern "C" __global__ void local_max_tree(
    const float* __restrict__ pos,
    const float* __restrict__ rho,
    const float* __restrict__ h,
    const float* __restrict__ com,
    const float* __restrict__ nsize,
    const int*   __restrict__ child,
    const int*   __restrict__ nchild,
    const int*   __restrict__ pstart,
    const int*   __restrict__ pend,
    unsigned char* __restrict__ flag,
    float rho_thr, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float ri = rho[i];
    if (ri <= rho_thr) {
        flag[i] = 0;
        return;
    }
    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float R = 2.0f * h[i];
    float R2 = R * R;
    float inv3 = 1.7320508f;
    float rmax = ri;

    int stack[MAXSTACK];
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
                float ex = pos[3*k+0] - px, ey = pos[3*k+1] - py, ez = pos[3*k+2] - pz;
                if (ex*ex + ey*ey + ez*ez < R2) {
                    float rk = rho[k];
                    if (rk > rmax) rmax = rk;
                }
            }
        }
    }
    // "near local maximum" (within 2 % of peak in kernel); mutual exclusion
    // among candidates prevents duplicate sinks inside one core.
    flag[i] = (ri >= 0.98f * rmax) ? 1 : 0;
}
"""

_GATHER_SRC = r"""
#define MAXSTACK 200
#define MAXSAMP 512

// Pass 1: exact count, mass, COM and bulk velocity over ALL particles inside R_ctrl
extern "C" __global__ void bound_pass1(
    const float* __restrict__ pos, const float* __restrict__ vel,
    const float* __restrict__ pmass,
    const float* __restrict__ com, const float* __restrict__ nsize,
    const int*   __restrict__ child, const int* __restrict__ nchild,
    const int*   __restrict__ pstart, const int* __restrict__ pend,
    const int*   __restrict__ cand, const float* __restrict__ rctrl,
    int* __restrict__ n_in_out, float* __restrict__ m_out,
    float* __restrict__ cm_out, float* __restrict__ vcm_out, int n_cand)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_cand) return;
    int i = cand[t];
    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float R = rctrl[t], R2 = R * R;
    int cnt = 0;
    float M = 0.f, cx = 0.f, cy = 0.f, cz = 0.f, vx = 0.f, vy = 0.f, vz = 0.f;
    int stack[MAXSTACK]; int sp = 0; stack[sp++] = 0;
    while (sp > 0) {
        int j = stack[--sp];
        float dx = com[3*j+0] - px, dy = com[3*j+1] - py, dz = com[3*j+2] - pz;
        float d = sqrtf(dx*dx + dy*dy + dz*dz);
        if (d > R + 1.7320508f * nsize[j]) continue;
        int nc = nchild[j];
        if (nc > 0) {
            int c0 = child[j];
            for (int q = c0; q < c0 + nc; q++) stack[sp++] = q;
        } else {
            int a0 = pstart[j], a1 = pend[j];
            for (int k = a0; k < a1; k++) {
                float ex = pos[3*k+0] - px, ey = pos[3*k+1] - py, ez = pos[3*k+2] - pz;
                if (ex*ex + ey*ey + ez*ez < R2) {
                    float mk = pmass[k];
                    M += mk;
                    cx += mk * pos[3*k+0]; cy += mk * pos[3*k+1]; cz += mk * pos[3*k+2];
                    vx += mk * vel[3*k+0]; vy += mk * vel[3*k+1]; vz += mk * vel[3*k+2];
                    cnt++;
                }
            }
        }
    }
    n_in_out[t] = cnt;
    m_out[t] = M;
    float invM = 1.0f / fmaxf(M, 1e-30f);
    cm_out[3*t+0] = cx * invM; cm_out[3*t+1] = cy * invM; cm_out[3*t+2] = cz * invM;
    vcm_out[3*t+0] = vx * invM; vcm_out[3*t+1] = vy * invM; vcm_out[3*t+2] = vz * invM;
}
"""

_BOUND2_SRC = r"""
#define MAXSTACK 200
#define MAXSAMP 512

// Pass 2: exact E_kin, E_therm, v_rad over ALL particles inside R_ctrl, plus
// exact (for n_in <= 512) or uniformly strided unbiased E_grav (zero octant bias).
extern "C" __global__ void bound_eval(
    const float* __restrict__ pos, const float* __restrict__ vel,
    const float* __restrict__ pmass, const float* __restrict__ csnd,
    const float* __restrict__ com, const float* __restrict__ nsize,
    const int*   __restrict__ child, const int* __restrict__ nchild,
    const int*   __restrict__ pstart, const int* __restrict__ pend,
    const int*   __restrict__ cand, const float* __restrict__ rctrl,
    const int*   __restrict__ n_in_arr, const float* __restrict__ m_arr,
    const float* __restrict__ cm_arr, const float* __restrict__ vcm_arr,
    int* __restrict__ store,
    float* __restrict__ out_ratio, float* __restrict__ out_vrad,
    int n_cand, float G)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n_cand) return;
    int n_in = n_in_arr[t];
    if (n_in < 8) { out_ratio[t] = 10.f; out_vrad[t] = 1.f; return; }

    int i = cand[t];
    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float R = rctrl[t], R2 = R * R;
    float cx = cm_arr[3*t+0], cy = cm_arr[3*t+1], cz = cm_arr[3*t+2];
    float vx = vcm_arr[3*t+0], vy = vcm_arr[3*t+1], vz = vcm_arr[3*t+2];
    float M = m_arr[t];

    int stride = (n_in + MAXSAMP - 1) / MAXSAMP;
    if (stride < 1) stride = 1;
    int* row = store + (long)t * MAXSAMP;
    int seen = 0, nsamp = 0;
    float ekin = 0.f, etherm = 0.f, vrad = 0.f, msamp = 0.f;

    int stack[MAXSTACK]; int sp = 0; stack[sp++] = 0;
    while (sp > 0) {
        int j = stack[--sp];
        float dx = com[3*j+0] - px, dy = com[3*j+1] - py, dz = com[3*j+2] - pz;
        float d = sqrtf(dx*dx + dy*dy + dz*dz);
        if (d > R + 1.7320508f * nsize[j]) continue;
        int nc = nchild[j];
        if (nc > 0) {
            int c0 = child[j];
            for (int q = c0; q < c0 + nc; q++) stack[sp++] = q;
        } else {
            int a0 = pstart[j], a1 = pend[j];
            for (int k = a0; k < a1; k++) {
                float ex = pos[3*k+0] - px, ey = pos[3*k+1] - py, ez = pos[3*k+2] - pz;
                if (ex*ex + ey*ey + ez*ez < R2) {
                    float mk = pmass[k];
                    float rx = pos[3*k+0] - cx, ry = pos[3*k+1] - cy, rz = pos[3*k+2] - cz;
                    float ux = vel[3*k+0] - vx, uy = vel[3*k+1] - vy, uz = vel[3*k+2] - vz;
                    ekin += 0.5f * mk * (ux*ux + uy*uy + uz*uz);
                    float ck = csnd[k];
                    etherm += 1.5f * ck * ck * mk;
                    vrad += mk * (rx*ux + ry*uy + rz*uz);
                    if ((seen % stride) == 0 && nsamp < MAXSAMP) {
                        row[nsamp++] = k;
                        msamp += mk;
                    }
                    seen++;
                }
            }
        }
    }

    float egrav = 0.f;
    for (int a = 0; a < nsamp; a++) {
        int j = row[a];
        float ax = pos[3*j+0], ay = pos[3*j+1], az = pos[3*j+2], mj = pmass[j];
        for (int b = a + 1; b < nsamp; b++) {
            int k2 = row[b];
            float dx = ax - pos[3*k2+0], dy = ay - pos[3*k2+1], dz = az - pos[3*k2+2];
            egrav -= mj * pmass[k2] / (sqrtf(dx*dx + dy*dy + dz*dz) + 1e-6f);
        }
    }
    // Scale sampled pair sum by (M / msamp)^2 * (nsamp / (nsamp - 1)) when subsampled
    if (stride > 1 && nsamp > 1) {
        float fac = (M / fmaxf(msamp, 1e-30f));
        egrav *= fac * fac * ((float)nsamp / (float)(nsamp - 1));
    }
    egrav *= G;
    out_ratio[t] = (ekin + etherm + egrav) / (fabsf(egrav) + 1e-30f);
    out_vrad[t] = vrad;
}
"""

_ACCRETE_SRC = r"""
#define MAXSTACK 200
extern "C" __global__ void sink_accrete(
    const float* __restrict__ pos, const float* __restrict__ vel,
    const float* __restrict__ pmass, const float* __restrict__ csnd,
    const float* __restrict__ com, const float* __restrict__ nsize,
    const int* __restrict__ child, const int* __restrict__ nchild,
    const int* __restrict__ pstart, const int* __restrict__ pend,
    const float* __restrict__ spos, const float* __restrict__ svel,
    const float* __restrict__ smass, const float* __restrict__ sracc,
    int* __restrict__ claimed,
    float* __restrict__ dm, float* __restrict__ dp,
    float* __restrict__ dr, float* __restrict__ dj,
    float G, int n_sink, int n)
{
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= n_sink) return;
    float sx = spos[3*s+0], sy = spos[3*s+1], sz = spos[3*s+2];
    float svx = svel[3*s+0], svy = svel[3*s+1], svz = svel[3*s+2];
    float Ms = smass[s];
    float R = sracc[s], R2 = R * R;
    float dmass = 0.f, dpx = 0.f, dpy = 0.f, dpz = 0.f;
    float drx = 0.f, dry = 0.f, drz = 0.f;
    float djx = 0.f, djy = 0.f, djz = 0.f;

    int stack[MAXSTACK];
    int sp = 0;
    stack[sp++] = 0;
    while (sp > 0) {
        int j = stack[--sp];
        float dx = com[3*j+0] - sx, dy = com[3*j+1] - sy, dz = com[3*j+2] - sz;
        float d = sqrtf(dx*dx + dy*dy + dz*dz);
        // COM can lie anywhere in box -> bounding sphere radius is sqrt(3)*size
        if (d > R + 1.7320508f * nsize[j]) continue;
        int nc = nchild[j];
        if (nc > 0) {
            int c0 = child[j];
            #pragma unroll 1
            for (int c = c0; c < c0 + nc; c++) stack[sp++] = c;
        } else {
            int a0 = pstart[j], a1 = pend[j];
            for (int k = a0; k < a1; k++) {
                if (k < 0 || k >= n) continue;
                float mk = pmass[k];
                if (mk <= 0.f) continue;
                float ex = pos[3*k+0] - sx, ey = pos[3*k+1] - sy, ez = pos[3*k+2] - sz;
                float r2 = ex*ex + ey*ey + ez*ez;
                if (r2 > R2) continue;
                float r = sqrtf(r2) + 1e-9f;
                float vrx = vel[3*k+0] - svx, vry = vel[3*k+1] - svy, vrz = vel[3*k+2] - svz;
                float ck = csnd[k];
                // bound and infalling, OR unconditionally inside inner softened
                // core r < 0.25 * r_acc (Bate+ 1995; Price+ 2018 Phantom) to
                // prevent unresolved gas pileup inside a single octree leaf.
                float e = 0.5f * (vrx*vrx + vry*vry + vrz*vrz) - G * Ms / r + ck * ck;
                float vr = vrx*ex + vry*ey + vrz*ez;   // <0 -> moving inward
                if (r < 0.50f * R || (e < 0.f && vr < 0.f)) {
                    if (atomicExch(&claimed[k], 1) == 0) {
                        dmass += mk;
                        dpx += mk * vel[3*k+0];
                        dpy += mk * vel[3*k+1];
                        dpz += mk * vel[3*k+2];
                        drx += mk * pos[3*k+0];
                        dry += mk * pos[3*k+1];
                        drz += mk * pos[3*k+2];
                        // relative angular momentum (r_k - r_s) x (v_k - v_s)
                        djx += mk * (ey * vrz - ez * vry);
                        djy += mk * (ez * vrx - ex * vrz);
                        djz += mk * (ex * vry - ey * vrx);
                    }
                }
            }
        }
    }
    dm[s] = dmass;
    dp[3*s+0] = dpx; dp[3*s+1] = dpy; dp[3*s+2] = dpz;
    dr[3*s+0] = drx; dr[3*s+1] = dry; dr[3*s+2] = drz;
    dj[3*s+0] = djx; dj[3*s+1] = djy; dj[3*s+2] = djz;
}
"""

# Tiled sink-on-gas gravity (works for any sink count without exceeding 48 KB
# shared memory, using the exact same M4 cubic-spline softening as tree.py).
_SINKGRAV_SRC = SPLINE_GRAV_DEV + r"""
#define STILE 256
extern "C" __global__ void sink_grav_accel(
    const float* __restrict__ pos, const float* __restrict__ soft,
    const float* __restrict__ spos, const float* __restrict__ smass,
    const float* __restrict__ seps, float* __restrict__ acc,
    float G, int n, int ns)
{
    __shared__ float sh_pos[3 * STILE];
    __shared__ float sh_mass[STILE];
    __shared__ float sh_eps[STILE];

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    float px = 0.f, py = 0.f, pz = 0.f, ei = 0.f;
    if (i < n) {
        px = pos[3*i+0]; py = pos[3*i+1]; pz = pos[3*i+2];
        ei = soft[i];
    }
    float ax = 0.f, ay = 0.f, az = 0.f;

    for (int s0 = 0; s0 < ns; s0 += STILE) {
        int tile_n = min(STILE, ns - s0);
        for (int t = threadIdx.x; t < tile_n; t += blockDim.x) {
            int s = s0 + t;
            sh_pos[3*t+0] = spos[3*s+0];
            sh_pos[3*t+1] = spos[3*s+1];
            sh_pos[3*t+2] = spos[3*s+2];
            sh_mass[t] = smass[s];
            sh_eps[t] = seps[s];
        }
        __syncthreads();
        if (i < n) {
            for (int t = 0; t < tile_n; t++) {
                float dx = sh_pos[3*t+0] - px;
                float dy = sh_pos[3*t+1] - py;
                float dz = sh_pos[3*t+2] - pz;
                float r2 = dx*dx + dy*dy + dz*dz;
                float e = 0.5f * (ei + sh_eps[t]);
                float f = sh_mass[t] * spline_grav_f(r2, e);
                ax += f * dx; ay += f * dy; az += f * dz;
            }
        }
        __syncthreads();
    }
    if (i < n) {
        acc[3*i+0] += G * ax;
        acc[3*i+1] += G * ay;
        acc[3*i+2] += G * az;
    }
}
"""

# Exact Newton's-3rd-law reaction: direct gas-on-sink gravity with the same
# pair softening e = 0.5*(soft_gas + soft_sink) and cubic-spline kernel.
_GAS_ON_SINK_SRC = SPLINE_GRAV_DEV + r"""
extern "C" __global__ void gas_grav_on_sinks(
    const float* __restrict__ pos, const float* __restrict__ pmass,
    const float* __restrict__ soft,
    const float* __restrict__ spos, const float* __restrict__ seps,
    float* __restrict__ sacc, float G, int n, int ns)
{
    int s = blockIdx.y;
    if (s >= ns) return;
    float sx = spos[3*s+0], sy = spos[3*s+1], sz = spos[3*s+2];
    float es = seps[s];

    float ax = 0.f, ay = 0.f, az = 0.f;
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float dx = pos[3*i+0] - sx;
        float dy = pos[3*i+1] - sy;
        float dz = pos[3*i+2] - sz;
        float r2 = dx*dx + dy*dy + dz*dz;
        float e = 0.5f * (soft[i] + es);
        float f = pmass[i] * spline_grav_f(r2, e);
        ax += f * dx; ay += f * dy; az += f * dz;
    }

    __shared__ float sh_ax[256];
    __shared__ float sh_ay[256];
    __shared__ float sh_az[256];
    int tid = threadIdx.x;
    sh_ax[tid] = ax; sh_ay[tid] = ay; sh_az[tid] = az;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            sh_ax[tid] += sh_ax[tid + off];
            sh_ay[tid] += sh_ay[tid + off];
            sh_az[tid] += sh_az[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        atomicAdd(&sacc[3*s+0], G * sh_ax[0]);
        atomicAdd(&sacc[3*s+1], G * sh_ay[0]);
        atomicAdd(&sacc[3*s+2], G * sh_az[0]);
    }
}
"""

_SINK_SELF_GRAV_SRC = SPLINE_GRAV_DEV + r"""
extern "C" __global__ void sink_self_grav(
    const float* __restrict__ spos, const float* __restrict__ smass,
    const float* __restrict__ seps, float* __restrict__ sacc,
    float G, int ns)
{
    int a = blockIdx.x * blockDim.x + threadIdx.x;
    if (a >= ns) return;
    float px = spos[3*a+0], py = spos[3*a+1], pz = spos[3*a+2];
    float ea = seps[a];
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int b = 0; b < ns; b++) {
        if (b == a) continue;
        float dx = spos[3*b+0] - px;
        float dy = spos[3*b+1] - py;
        float dz = spos[3*b+2] - pz;
        float r2 = dx*dx + dy*dy + dz*dz;
        float e = 0.5f * (ea + seps[b]);
        float f = smass[b] * spline_grav_f(r2, e);
        ax += f * dx; ay += f * dy; az += f * dz;
    }
    sacc[3*a+0] += G * ax;
    sacc[3*a+1] += G * ay;
    sacc[3*a+2] += G * az;
}
"""

_bound1_k = cp.RawKernel(_GATHER_SRC, "bound_pass1", options=("-std=c++17",))
_bound2_k = cp.RawKernel(_BOUND2_SRC, "bound_eval", options=("-std=c++17",))
_max_tree_k = cp.RawKernel(_LOCALMAX_TREE_SRC, "local_max_tree", options=("-std=c++17",))
_acc_k = cp.RawKernel(_ACCRETE_SRC, "sink_accrete", options=("-std=c++17",))
_sg_k = cp.RawKernel(_SINKGRAV_SRC, "sink_grav_accel", options=("-std=c++17",))
_gs_k = cp.RawKernel(_GAS_ON_SINK_SRC, "gas_grav_on_sinks", options=("-std=c++17",))
_ss_k = cp.RawKernel(_SINK_SELF_GRAV_SRC, "sink_self_grav", options=("-std=c++17",))


class Sinks:
    """Sink particle population (host-side bookkeeping + GPU N-body/accretion kernels)."""

    def __init__(self, cs2, rho_thr, h_min_jeans=4.0, acc_radius_factor=2.0):
        self.cs2 = float(cs2)
        self.rho_thr = float(rho_thr)
        self.h_jeans = h_min_jeans
        self.racc_f = acc_radius_factor
        self.pos = np.zeros((0, 3), dtype=np.float32)
        self.vel = np.zeros((0, 3), dtype=np.float32)
        self.acc = np.zeros((0, 3), dtype=np.float32)
        self.spin = np.zeros((0, 3), dtype=np.float32)   # accreted angular momentum [Msun pc^2 / Myr]
        self.mass = np.zeros(0, dtype=np.float32)
        self.racc = np.zeros(0, dtype=np.float32)
        self.soft = np.zeros(0, dtype=np.float32)
        self.formation_time = np.zeros(0, dtype=np.float32)
        self.mcore = np.zeros(0, dtype=np.float32)
        self.tracker = ProtostarTracker()
        self.tbirth = []

    def __len__(self):
        return len(self.mass)

    # ------------------------------------------------------------------
    def gpu_arrays(self):
        return (cp.asarray(self.pos), cp.asarray(self.vel),
                cp.asarray(self.mass), cp.asarray(self.racc),
                cp.asarray(self.soft))

    def local_maxima(self, tree, pos, rho, h):
        n = rho.shape[0]
        flag = cp.zeros(n, dtype=cp.uint8)
        blk = 128
        _max_tree_k((int((n + blk - 1) // blk),), (blk,), (
            pos, rho, h, tree.com, tree.size, tree.child, tree.nchild,
            tree.pstart, tree.pend, flag, np.float32(self.rho_thr), np.int32(n)))
        return flag

    def candidates(self, rho, h, flag, csnd, min_h, divv=None):
        """Particles passing density, peak, converging-flow and Jeans criteria."""
        lam = csnd * cp.sqrt(cp.float32(np.pi) / (G_CODE * cp.maximum(rho, 1e-30)))
        ok = (rho > self.rho_thr) & (flag > 0) & (lam > self.h_jeans * h) & (h > min_h)
        if divv is not None:
            ok = ok & (divv < 0.0)
        idx = cp.flatnonzero(ok).astype(cp.int32)
        return idx

    def bound_test(self, tree, pos, vel, pmass, h, rho, csnd, cand):
        """Federrath et al. (2010) boundness & converging-flow test.

        Evaluates E_kin + E_therm + E_grav < 0 and radial convergence
        sum m_a (r_a - r_cm).(v_a - v_cm) < 0 over a control sphere of radius
        R_ctrl = max(r_acc, lambda_J(rho_i)), matching the Bonnor-Ebert
        critical radius (~1.03 lambda_J(rho_c)) for centrally peaked cores.
        """
        nc = int(cand.shape[0])
        if nc == 0:
            return np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float32)
        lam_c = csnd[cand] * cp.sqrt(cp.float32(np.pi) / (G_CODE * cp.maximum(rho[cand], 1e-30)))
        rctrl = cp.maximum(self.racc_f * h[cand], lam_c).astype(cp.float32)
        n_in = cp.zeros(nc, dtype=cp.int32)
        mass = cp.zeros(nc, dtype=cp.float32)
        cm = cp.zeros((nc, 3), dtype=cp.float32)
        vcm = cp.zeros((nc, 3), dtype=cp.float32)
        blk = 32
        grid = (int((nc + blk - 1) // blk),)
        _bound1_k(grid, (blk,), (
            pos, vel, pmass, tree.com, tree.size, tree.child, tree.nchild,
            tree.pstart, tree.pend, cand, rctrl, n_in, mass, cm, vcm, np.int32(nc)))
        store = cp.zeros((nc, 512), dtype=cp.int32)
        ratio = cp.empty(nc, dtype=cp.float32)
        vrad = cp.empty(nc, dtype=cp.float32)
        _bound2_k(grid, (blk,), (
            pos, vel, pmass, csnd, tree.com, tree.size, tree.child, tree.nchild,
            tree.pstart, tree.pend, cand, rctrl, n_in, mass, cm, vcm, store,
            ratio, vrad, np.int32(nc), np.float32(G_CODE)))
        r = cp.asnumpy(ratio)
        vr = cp.asnumpy(vrad)
        return (r < 0.0) & (vr < 0.0), cp.asnumpy(mass)

    # ------------------------------------------------------------------
    def accrete(self, tree, pos, vel, pmass, csnd, flag_dead):
        """Absorb bound, infalling gas; conserves mass, momentum, COM, and spin.

        Returns (n_absorbed, dm_per_sink).
        """
        ns = len(self)
        n = int(pos.shape[0])
        if ns == 0 or n == 0:
            return 0, np.zeros(ns, dtype=np.float32)
        spos, svel, smass, sracc, ssoft = self.gpu_arrays()
        claimed = cp.zeros(n, dtype=cp.int32)
        dm = cp.zeros(ns, dtype=cp.float32)
        dp = cp.zeros((ns, 3), dtype=cp.float32)
        dr = cp.zeros((ns, 3), dtype=cp.float32)
        dj = cp.zeros((ns, 3), dtype=cp.float32)
        blk = 64
        _acc_k((int((ns + blk - 1) // blk),), (blk,), (
            pos, vel, pmass, csnd, tree.com, tree.size, tree.child,
            tree.nchild, tree.pstart, tree.pend, spos, svel, smass, sracc,
            claimed, dm, dp, dr, dj, np.float32(G_CODE), np.int32(ns), np.int32(n)))
        dmg = cp.asnumpy(dm)
        dpg = cp.asnumpy(dp)
        drg = cp.asnumpy(dr)
        djg = cp.asnumpy(dj)
        dead = cp.asnumpy(claimed) > 0
        nabs = int(dead.sum())
        if nabs:
            old_m = self.mass.copy()
            old_pos = self.pos.copy()
            old_vel = self.vel.copy()
            new_m = (old_m + dmg).astype(np.float32)
            inv_m = 1.0 / np.maximum(new_m, 1e-30)[:, None]
            new_vel = ((old_vel * old_m[:, None] + dpg) * inv_m).astype(np.float32)
            new_pos = ((old_pos * old_m[:, None] + drg) * inv_m).astype(np.float32)
            # Parallel-axis correction for exact spin conservation about new COM
            shift_j = new_m[:, None] * np.cross(new_pos - old_pos, new_vel - old_vel)
            self.spin = (self.spin + djg - shift_j).astype(np.float32)
            self.vel = new_vel
            self.pos = new_pos
            self.mass = new_m
            flag_dead |= cp.asarray(dead)
        return nabs, dmg

    def gravity_on_gas(self, pos, soft, acc):
        """Add cubic-spline softened sink-on-gas gravitational acceleration."""
        ns = len(self)
        n = int(pos.shape[0])
        if ns == 0 or n == 0:
            return acc
        spos, _, smass, _, ssoft = self.gpu_arrays()
        blk = 128
        grid = int((n + blk - 1) // blk)
        _sg_k((grid,), (blk,), (
            pos, soft, spos, smass, ssoft, acc,
            np.float32(G_CODE), np.int32(n), np.int32(ns)))
        return acc

    def compute_gravity(self, pos, pmass, soft):
        """Compute total gravitational acceleration on every sink (gas + sinks).

        Uses the exact same pairwise cubic-spline softening as gravity_on_gas
        so gas-sink forces satisfy Newton's 3rd law to floating-point precision.
        """
        ns = len(self)
        if ns == 0:
            self.acc = np.zeros((0, 3), dtype=np.float32)
            return self.acc
        spos, _, smass, _, ssoft = self.gpu_arrays()
        sacc_d = cp.zeros((ns, 3), dtype=cp.float32)
        n = int(pos.shape[0])
        if n > 0:
            blk = 256
            # Choose enough gas blocks per sink for good GPU occupancy while
            # keeping atomicAdd contention low.
            n_gblk = min(128, max(1, (n + blk - 1) // blk))
            _gs_k((n_gblk, ns), (blk,), (
                pos, pmass, soft, spos, ssoft, sacc_d,
                np.float32(G_CODE), np.int32(n), np.int32(ns)))
        if ns > 1:
            blk = 64
            _ss_k((int((ns + blk - 1) // blk),), (blk,), (
                spos, smass, ssoft, sacc_d, np.float32(G_CODE), np.int32(ns)))
        self.acc = cp.asnumpy(sacc_d).astype(np.float32)
        return self.acc

    def timestep(self, cgrav=0.25, cfl=0.25):
        """Stability timestep for N-body sink orbits and close encounters."""
        ns = len(self)
        if ns == 0:
            return 1e30
        amag = np.linalg.norm(self.acc, axis=1) + 1e-12
        dt_acc = cgrav * np.sqrt(np.maximum(self.soft, 1e-6) / amag)
        dt = float(dt_acc.min())
        if ns > 1:
            # Softening crossing time for relative velocities in close binaries
            vmag = np.linalg.norm(self.vel, axis=1)
            vref = float(vmag.max()) + 1e-6
            dt_vel = cfl * float(self.soft.min()) / vref
            dt = min(dt, max(dt_vel, 1e-6))
        return dt

    # ------------------------------------------------------------------
    def seed_from_core(self, pos, vel, pmass, new_index, cs2, G=G_CODE,
                       available=None):
        """Absorb the bound gas inside a new sink's accretion radius at birth."""
        from scipy.spatial import cKDTree
        r = float(self.racc[new_index])
        c = self.pos[new_index]
        if available is None:
            available = np.ones(len(pos), dtype=bool)
        ids = np.flatnonzero(available)
        if ids.size == 0:
            return None
        t = cKDTree(pos[ids])
        nb = ids[np.array(t.query_ball_point(c, r), dtype=np.int64)]
        if nb.size == 0:
            return None
        dv = vel[nb] - self.vel[new_index]
        dr = pos[nb] - c
        rr = np.linalg.norm(dr, axis=1)
        mcore = float(pmass[nb].sum()) + float(self.mass[new_index])
        cs2_nb = cs2[nb] if np.ndim(cs2) > 0 else cs2
        e = 0.5 * (dv ** 2).sum(1) - G * mcore / np.maximum(rr, 1e-6) + cs2_nb
        nb = nb[e < 0]
        if nb.size == 0:
            return None
        m = pmass[nb]
        mt = float(m.sum())
        old_m = float(self.mass[new_index])
        old_p = self.pos[new_index].copy()
        old_v = self.vel[new_index].copy()
        new_m = old_m + mt
        new_v = (old_v * old_m + (m[:, None] * vel[nb]).sum(0)) / new_m
        new_p = (old_p * old_m + (m[:, None] * pos[nb]).sum(0)) / new_m
        dj = np.cross(pos[nb] - old_p, vel[nb] - old_v)
        dj_sum = (m[:, None] * dj).sum(0)
        shift_j = new_m * np.cross(new_p - old_p, new_v - old_v)
        self.spin[new_index] = (self.spin[new_index] + dj_sum - shift_j).astype(np.float32)
        self.vel[new_index] = new_v
        self.pos[new_index] = new_p
        self.mass[new_index] = new_m
        return nb

    def spawn(self, pos, vel, mass, racc, h, t, indices, mcore=None):
        """Create sinks from gas particles, conserving mass and momentum."""
        if len(indices) == 0:
            return
        self.pos = np.vstack([self.pos, pos[indices]])
        self.vel = np.vstack([self.vel, vel[indices]])
        self.acc = np.vstack([self.acc, np.zeros((len(indices), 3), dtype=np.float32)])
        self.spin = np.vstack([self.spin, np.zeros((len(indices), 3), dtype=np.float32)])
        self.mass = np.concatenate([self.mass, mass[indices]])
        self.racc = np.concatenate([self.racc, racc[indices]])
        self.soft = np.concatenate([self.soft, 0.5 * racc[indices]])
        if mcore is None:
            mcore = mass[indices]
        self.mcore = np.concatenate([self.mcore, np.asarray(mcore, dtype=np.float32)])
        first = len(self.mass) - len(indices)
        for _ in indices:
            self.tracker.grow()
        for k in range(len(indices)):
            self.tracker.seed(first + k, self.mass[first + k])
        self.tbirth.extend([t] * len(indices))

    def drop(self, indices):
        """Remove sinks by index (rejecting too-light candidates)."""
        if not indices:
            return
        keep = np.ones(len(self.mass), dtype=bool)
        keep[np.asarray(indices, dtype=np.int64)] = False
        self.pos = self.pos[keep]; self.vel = self.vel[keep]
        self.acc = self.acc[keep]; self.spin = self.spin[keep]
        self.mass = self.mass[keep]; self.racc = self.racc[keep]
        self.soft = self.soft[keep]; self.mcore = self.mcore[keep]
        self.tracker.drop(keep)
        self.tbirth = [t for t, k in zip(self.tbirth, keep) if k]

    def merge(self):
        """Merge overlapping, mutually bound sinks (conserve mass, momentum & J)."""
        ns = len(self)
        if ns < 2:
            return 0
        from scipy.spatial import cKDTree
        rmax = float(self.racc.max())
        pairs = cKDTree(self.pos).query_pairs(r=rmax)
        if not pairs:
            return 0
        used = np.zeros(ns, dtype=bool)
        pair_list = sorted(pairs, key=lambda ab: -max(self.mass[ab[0]], self.mass[ab[1]]))
        merged = 0
        for i, j in pair_list:
            if used[i] or used[j]:
                continue
            a, b = (i, j) if self.mass[i] >= self.mass[j] else (j, i)
            d = float(np.linalg.norm(self.pos[a] - self.pos[b]))
            if d < 0.5 * (self.racc[a] + self.racc[b]):
                vrel = float(np.linalg.norm(self.vel[a] - self.vel[b]))
                e = 0.5 * vrel**2 - G_CODE * (self.mass[a] + self.mass[b]) / max(d, 1e-6)
                if e < 0:
                    ma, mb = float(self.mass[a]), float(self.mass[b])
                    m = ma + mb
                    pa, pb = self.pos[a].copy(), self.pos[b].copy()
                    va, vb = self.vel[a].copy(), self.vel[b].copy()
                    pnew = (pa * ma + pb * mb) / m
                    vnew = (va * ma + vb * mb) / m
                    # Conserve spin + relative orbital angular momentum
                    j_orb = (ma * mb / m) * np.cross(pa - pb, va - vb)
                    self.spin[a] = (self.spin[a] + self.spin[b] + j_orb).astype(np.float32)
                    self.vel[a] = vnew
                    self.pos[a] = pnew
                    self.acc[a] = (self.acc[a] * ma + self.acc[b] * mb) / m
                    self.mass[a] = m
                    self.racc[a] = max(self.racc[a], self.racc[b])
                    self.soft[a] = max(self.soft[a], self.soft[b])
                    self.mcore[a] = self.mcore[a] + self.mcore[b]
                    self.tracker.merge(a, b, m)
                    used[b] = True
                    merged += 1
        if merged:
            keep = ~used
            self.pos = self.pos[keep]
            self.vel = self.vel[keep]
            self.acc = self.acc[keep]
            self.spin = self.spin[keep]
            self.mass = self.mass[keep]
            self.racc = self.racc[keep]
            self.soft = self.soft[keep]
            self.mcore = self.mcore[keep]
            self.tracker.drop(keep)
            self.tbirth = [t for t, k in zip(self.tbirth, keep) if k]
        return merged
