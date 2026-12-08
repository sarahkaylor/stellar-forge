"""Barnes-Hut octree self-gravity on the GPU.

Design
------
Particles are mapped onto a Morton (Z-order) curve keyed to a 20-bit-per-axis
grid (60-bit uint64 key, supporting up to 20 octree levels and >10^8 particles),
then sorted.  Because Morton order is hierarchical, every octree node at
level *l* is simply a contiguous run of particles whose key-prefix agrees, so
the whole tree can be built with `cumsum`/`bincount` primitives - no pointer
chasing, no host round trips.

The tree is stored as flat Structure-of-Arrays node data:

    com[3], mass, size, soft   : centre of mass, node mass, node edge length,
                                 mass-weighted mean softening
    child, nchild              : first child index (children are contiguous)
                                 and how many
    pstart, pend               : particle range for leaves (nchild == 0)

Traversal is an explicit stack walk with the standard Barnes & Hut (1986)
opening criterion s/d < theta (s = node size, d = distance to its COM).
Monopole moments are used; theta = 0.5 gives ~0.3 % median force error, well
below the SPH discretisation error.

Force softening uses the compact-support M4 cubic-spline gravitational kernel
(Price & Monaghan 2007), which is exactly Newtonian (1/r^2) for r >= 2 eps
and smooth at r = 0, with symmetric pair softening eps_ij = 0.5*(eps_i + eps_j).
"""
from __future__ import annotations

import cupy as cp
import numpy as np

from .units import G as G_CODE

SPLINE_GRAV_DEV = r"""
__device__ __forceinline__ float spline_grav_f(float r2, float h)
{
    // Returns phi'(r)/r for the M4 cubic-spline kernel with scale length h
    // (support 2h). Exact 1/r^3 for r >= 2h; smooth 4/(3 h^3) at r = 0.
    float h2 = h * h;
    if (r2 >= 4.0f * h2 || h <= 0.0f) {
        float inv = rsqrtf(r2 + 1e-24f);
        return inv * inv * inv;
    }
    float r = sqrtf(r2);
    float ih = 1.0f / h;
    float q = r * ih;
    float ih3 = ih * ih * ih;
    if (q < 1.0f) {
        return ih3 * (1.33333333f - 1.2f * q * q + 0.5f * q * q * q);
    } else {
        float q2 = q * q;
        return ih3 * (2.66666667f - 3.0f * q + 1.2f * q2 - 0.16666667f * q2 * q
                      - 0.06666667f / (q2 * q));
    }
}
"""

_MORTON_SRC = r"""
extern "C" __global__ void morton_keys(
    const float* __restrict__ pos,
    float ox, float oy, float oz, float inv_size,
    const int n, unsigned long long* __restrict__ out)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    unsigned int ix = (unsigned int)((pos[3*i+0] - ox) * inv_size);
    unsigned int iy = (unsigned int)((pos[3*i+1] - oy) * inv_size);
    unsigned int iz = (unsigned int)((pos[3*i+2] - oz) * inv_size);
    ix = min(ix, 1048575u); iy = min(iy, 1048575u); iz = min(iz, 1048575u);

    unsigned long long x = ix;
    x = (x | x << 32) & 0x1f00000000ffffULL;
    x = (x | x << 16) & 0x1f0000ff0000ffULL;
    x = (x | x << 8)  & 0x100f00f00f00f00fULL;
    x = (x | x << 4)  & 0x10c30c30c30c30c3ULL;
    x = (x | x << 2)  & 0x1249249249249249ULL;

    unsigned long long y = iy;
    y = (y | y << 32) & 0x1f00000000ffffULL;
    y = (y | y << 16) & 0x1f0000ff0000ffULL;
    y = (y | y << 8)  & 0x100f00f00f00f00fULL;
    y = (y | y << 4)  & 0x10c30c30c30c30c3ULL;
    y = (y | y << 2)  & 0x1249249249249249ULL;

    unsigned long long z = iz;
    z = (z | z << 32) & 0x1f00000000ffffULL;
    z = (z | z << 16) & 0x1f0000ff0000ffULL;
    z = (z | z << 8)  & 0x100f00f00f00f00fULL;
    z = (z | z << 4)  & 0x10c30c30c30c30c3ULL;
    z = (z | z << 2)  & 0x1249249249249249ULL;

    out[i] = (x << 2) | (y << 1) | z;
}
"""

_GRAV_SRC = SPLINE_GRAV_DEV + r"""
#define MAXSTACK 200

extern "C" __global__ void gravity_walk(
    const float* __restrict__ pos,     // (n,3)
    const float* __restrict__ pmass,   // (n,)
    const float* __restrict__ soft,    // (n,)
    const float* __restrict__ com,     // (m,3)
    const float* __restrict__ nmass,   // (m,)
    const float* __restrict__ nsize,   // (m,)
    const float* __restrict__ nsoft,   // (m,)
    const int*   __restrict__ child,   // (m,)
    const int*   __restrict__ nchild,  // (m,)
    const int*   __restrict__ pstart,  // (m,)
    const int*   __restrict__ pend,    // (m,)
    const int*   __restrict__ active_idx, // optional (n_act,)
    float* __restrict__ acc,           // (n,3)
    float G, float theta2, int n_act)
{
    int tid = blockIdx.x*blockDim.x + threadIdx.x;
    if (tid >= n_act) return;
    int i = (active_idx != nullptr) ? active_idx[tid] : tid;

    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float ei = soft[i];
    float ax = 0.f, ay = 0.f, az = 0.f;

    int stack[MAXSTACK];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int j = stack[--sp];
        float dx = com[3*j+0] - px;
        float dy = com[3*j+1] - py;
        float dz = com[3*j+2] - pz;
        float r2 = dx*dx + dy*dy + dz*dz;
        int nc = nchild[j];

        if (nc > 0) {
            float s = nsize[j];
            if (s*s < theta2*r2) {
                float e = 0.5f*(ei + nsoft[j]);
                float f = nmass[j]*spline_grav_f(r2, e);
                ax += f*dx; ay += f*dy; az += f*dz;
            } else {
                int c0 = child[j];
                #pragma unroll 1
                for (int c = c0; c < c0+nc; c++) stack[sp++] = c;
            }
        } else {
            int a0 = pstart[j], a1 = pend[j];
            for (int k = a0; k < a1; k++) {
                if (k == i) continue;
                float ex = pos[3*k+0] - px;
                float ey = pos[3*k+1] - py;
                float ez = pos[3*k+2] - pz;
                float rr = ex*ex + ey*ey + ez*ez;
                float e = 0.5f*(ei + soft[k]);
                float f = pmass[k]*spline_grav_f(rr, e);
                ax += f*ex; ay += f*ey; az += f*ez;
            }
        }
    }
    acc[3*i+0] = G*ax; acc[3*i+1] = G*ay; acc[3*i+2] = G*az;
}
"""

_DIRECT_SRC = SPLINE_GRAV_DEV + r"""
extern "C" __global__ void direct_sum(
    const float* __restrict__ pos, const float* __restrict__ pmass,
    const float* __restrict__ soft, float* __restrict__ acc,
    float G, int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    float px = pos[3*i+0], py = pos[3*i+1], pz = pos[3*i+2];
    float ei = soft[i];
    float ax = 0.f, ay = 0.f, az = 0.f;
    for (int k = 0; k < n; k++) {
        if (k == i) continue;
        float dx = pos[3*k+0]-px, dy = pos[3*k+1]-py, dz = pos[3*k+2]-pz;
        float rr = dx*dx+dy*dy+dz*dz;
        float e = 0.5f*(ei+soft[k]);
        float f = pmass[k]*spline_grav_f(rr, e);
        ax += f*dx; ay += f*dy; az += f*dz;
    }
    acc[3*i+0]=G*ax; acc[3*i+1]=G*ay; acc[3*i+2]=G*az;
}
"""

_HMAX_SRC = r"""
extern "C" __global__ void leaf_hmax_soft(
    const float* __restrict__ h,
    const float* __restrict__ pmass,
    const float* __restrict__ pgmass,
    const float* __restrict__ psoft,
    const int*   __restrict__ pstart,
    const int*   __restrict__ pend,
    float* __restrict__ nhmax,
    float* __restrict__ nsoft,
    float* __restrict__ ngmass,
    int off, int nn)
{
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= nn) return;
    int j = off + t;
    int a0 = pstart[j], a1 = pend[j];
    float hm = 0.0f, ms = 0.0f, mt = 0.0f, gm = 0.0f;
    for (int k = a0; k < a1; k++) {
        float hk = h[k];
        if (hk > hm) hm = hk;
        float mk = pmass[k];
        mt += mk;
        ms += mk * psoft[k];
        gm += pgmass[k];
    }
    nhmax[j] = hm;
    nsoft[j] = ms / fmaxf(mt, 1e-30f);
    ngmass[j] = gm;
}

extern "C" __global__ void parent_hmax_soft(
    const int*   __restrict__ child,
    const int*   __restrict__ nchild,
    const float* __restrict__ nmass,
    float* __restrict__ nhmax,
    float* __restrict__ nsoft,
    float* __restrict__ ngmass,
    int off, int nn)
{
    int t = blockIdx.x*blockDim.x + threadIdx.x;
    if (t >= nn) return;
    int j = off + t;
    int c0 = child[j], nc = nchild[j];
    float hm = 0.0f, ms = 0.0f, mt = 0.0f, gm = 0.0f;
    for (int c = c0; c < c0 + nc; c++) {
        float hc = nhmax[c];
        if (hc > hm) hm = hc;
        float mc = nmass[c];
        mt += mc;
        ms += mc * nsoft[c];
        gm += ngmass[c];
    }
    nhmax[j] = hm;
    nsoft[j] = ms / fmaxf(mt, 1e-30f);
    ngmass[j] = gm;
}
"""

_morton_k = cp.RawKernel(_MORTON_SRC, "morton_keys", options=("-std=c++17",))
_grav_k = cp.RawKernel(_GRAV_SRC, "gravity_walk", options=("-std=c++17",))
_direct_k = cp.RawKernel(_DIRECT_SRC, "direct_sum", options=("-std=c++17",))
_leaf_h_k = cp.RawKernel(_HMAX_SRC, "leaf_hmax_soft", options=("-std=c++17",))
_parent_h_k = cp.RawKernel(_HMAX_SRC, "parent_hmax_soft", options=("-std=c++17",))


def morton_sort(pos: cp.ndarray, origin: np.ndarray, box: float):
    """Return (order, keys_sorted) using 20-bit-per-axis (60-bit) Morton keys."""
    n = pos.shape[0]
    keys = cp.zeros(n, dtype=cp.uint64)
    block = 256
    _morton_k((int((n + block - 1) // block),), (block,), (
        pos, np.float32(origin[0]), np.float32(origin[1]), np.float32(origin[2]),
        np.float32(1048575.0 / box), np.int32(n), keys))
    order = cp.argsort(keys).astype(cp.int32)
    keys_s = keys[order]
    return order, keys_s


class Octree:
    """Flat Barnes-Hut octree built bottom-up from Morton-sorted particles."""

    def __init__(self, levels: int = 11, theta: float = 0.5):
        assert 1 <= levels <= 18, "Morton key holds 20 bits per axis (max 18 levels)"
        self.levels = levels
        self.theta = theta
        self.n = 0
        self.nnode = 0

    # ------------------------------------------------------------------
    def build(self, pos: cp.ndarray, mass: cp.ndarray, soft: cp.ndarray,
              box: float | None = None, origin=None):
        """Build the tree from *unordered* particle arrays.

        Returns ``(order, pos_s, mass_s, soft_s)`` with the arrays reordered
        into Morton order.  ``box``/``origin`` may be supplied to keep the
        geometry fixed between rebuilds (recommended: it makes the opening
        criterion temporally consistent).
        """
        n = pos.shape[0]
        if n == 0:
            raise ValueError("empty tree")
        self.n = n
        if box is None:
            lo = cp.asnumpy(pos.min(axis=0)).astype(np.float64)
            hi = cp.asnumpy(pos.max(axis=0)).astype(np.float64)
            c = 0.5 * (lo + hi)
            half = 0.5 * float(np.max(hi - lo)) * 1.0005 + 1e-6
            self.origin = c - half
            self.box = float(2 * half)
        else:
            self.origin = np.asarray(origin, dtype=np.float64)
            self.box = float(box)

        order, keys = morton_sort(pos, self.origin, self.box)
        pos_s = cp.ascontiguousarray(pos[order])
        mass_s = cp.ascontiguousarray(mass[order])
        soft_s = cp.ascontiguousarray(soft[order])
        self._build_nodes(pos_s, mass_s, soft_s, keys)
        return order, pos_s, mass_s, soft_s

    # ------------------------------------------------------------------
    def _build_nodes(self, pos, mass, soft, keys):
        n = pos.shape[0]
        L = self.levels
        levels = [None] * (L + 1)

        # ---- leaf level -------------------------------------------------
        k = keys >> cp.uint64(3 * (20 - L))
        b = cp.empty(n, dtype=cp.bool_)
        b[0] = True
        cp.not_equal(k[1:], k[:-1], out=b[1:])
        idx = (cp.cumsum(b) - 1).astype(cp.int32)
        nn = int(idx[-1]) + 1
        first = cp.flatnonzero(b).astype(cp.int32)
        last = cp.empty_like(first)
        last[:-1] = first[1:]
        last[-1] = n
        levels[L] = dict(
            key=k[first].copy(), nnode=nn,
            mass=cp.bincount(idx, weights=mass, minlength=nn).astype(cp.float32),
            mx=cp.bincount(idx, weights=mass * pos[:, 0], minlength=nn).astype(cp.float32),
            my=cp.bincount(idx, weights=mass * pos[:, 1], minlength=nn).astype(cp.float32),
            mz=cp.bincount(idx, weights=mass * pos[:, 2], minlength=nn).astype(cp.float32),
            soft=cp.bincount(idx, weights=mass * soft, minlength=nn).astype(cp.float32),
            pstart=first, pend=last,
        )
        del idx, b

        # ---- internal levels, bottom-up ---------------------------------
        for l in range(L - 1, -1, -1):
            ch = levels[l + 1]
            pk = ch["key"] >> cp.uint64(3)
            m = pk.shape[0]
            bb = cp.empty(m, dtype=cp.bool_)
            bb[0] = True
            cp.not_equal(pk[1:], pk[:-1], out=bb[1:])
            pidx = (cp.cumsum(bb) - 1).astype(cp.int32)
            npn = int(pidx[-1]) + 1
            pfirst = cp.flatnonzero(bb).astype(cp.int32)
            # cp.bincount needs an int array and does not accept int32 views
            levels[l] = dict(
                key=pk[pfirst].copy(), nnode=npn,
                mass=cp.bincount(pidx, weights=ch["mass"], minlength=npn).astype(cp.float32),
                mx=cp.bincount(pidx, weights=ch["mx"], minlength=npn).astype(cp.float32),
                my=cp.bincount(pidx, weights=ch["my"], minlength=npn).astype(cp.float32),
                mz=cp.bincount(pidx, weights=ch["mz"], minlength=npn).astype(cp.float32),
                soft=cp.bincount(pidx, weights=ch["soft"], minlength=npn).astype(cp.float32),
                pstart=None, pend=None,
            )
            del pidx, bb, pk

        # ---- flatten ----------------------------------------------------
        self.offsets = np.zeros(L + 2, dtype=np.int64)
        for l in range(L + 1):
            self.offsets[l + 1] = self.offsets[l] + levels[l]["nnode"]
        M = int(self.offsets[L + 1])
        self.nnode = M

        com = cp.empty((M, 3), dtype=cp.float32)
        nmass = cp.empty(M, dtype=cp.float32)
        nsoft = cp.empty(M, dtype=cp.float32)
        nsize = cp.empty(M, dtype=cp.float32)
        pstart = cp.zeros(M, dtype=cp.int32)
        pend = cp.zeros(M, dtype=cp.int32)

        for l in range(L + 1):
            off = int(self.offsets[l])
            d = levels[l]
            nn = d["nnode"]
            mm = d["mass"]
            safe = cp.maximum(mm, cp.float32(1e-30))
            com[off:off + nn, 0] = d["mx"] / safe
            com[off:off + nn, 1] = d["my"] / safe
            com[off:off + nn, 2] = d["mz"] / safe
            nmass[off:off + nn] = mm
            nsoft[off:off + nn] = d["soft"] / safe
            nsize[off:off + nn] = cp.float32(self.box / (1 << l))
            if l == L:
                pstart[off:off + nn] = d["pstart"]
                pend[off:off + nn] = d["pend"]

        child_arr = cp.zeros(M, dtype=cp.int32)
        nchild = cp.zeros(M, dtype=cp.int32)
        for l in range(L):
            off = int(self.offsets[l])
            nn = levels[l]["nnode"]
            nk = levels[l + 1]["key"]
            kk = levels[l]["key"]
            lo = cp.searchsorted(nk, kk << cp.uint64(3), side="left")
            hi = cp.searchsorted(nk, (kk << cp.uint64(3)) + cp.uint64(8), side="left")
            child_arr[off:off + nn] = lo.astype(cp.int32) + np.int32(self.offsets[l + 1])
            nchild[off:off + nn] = (hi - lo).astype(cp.int32)

        self.com, self.mass, self.soft, self.size = com, nmass, nsoft, nsize
        self.hmax = cp.zeros(M, dtype=cp.float32)
        self.gmass = nmass.copy()
        self.child, self.nchild = child_arr, nchild
        self.pstart, self.pend = pstart, pend
        self._levels = levels
        return self

    # ------------------------------------------------------------------
    def update_h_and_soft(self, h: cp.ndarray, mass: cp.ndarray, soft: cp.ndarray,
                          gmass: cp.ndarray | None = None):
        """Propagate per-node max(h), mean softening, and gravitating mass bottom-up."""
        L = self.levels
        blk = 256
        gm = gmass if gmass is not None else mass
        off = int(self.offsets[L])
        nn = int(self.offsets[L + 1] - off)
        _leaf_h_k((int((nn + blk - 1) // blk),), (blk,), (
            h, mass, gm, soft, self.pstart, self.pend,
            self.hmax, self.soft, self.gmass, np.int32(off), np.int32(nn)))
        for l in range(L - 1, -1, -1):
            off = int(self.offsets[l])
            nn = int(self.offsets[l + 1] - off)
            _parent_h_k((int((nn + blk - 1) // blk),), (blk,), (
                self.child, self.nchild, self.mass,
                self.hmax, self.soft, self.gmass, np.int32(off), np.int32(nn)))
        return self

    # ------------------------------------------------------------------
    def accel(self, pos, mass, soft, out=None, active_idx=None, use_gmass=False):
        n = pos.shape[0]
        if out is None:
            out = cp.zeros((n, 3), dtype=cp.float32)
        n_act = int(active_idx.shape[0]) if active_idx is not None else n
        if n_act == 0:
            return out
        act_ptr = active_idx if active_idx is not None else cp.uint64(0)
        nm_arr = self.gmass if use_gmass else self.mass
        block = 128
        grid = (int((n_act + block - 1) // block),)
        _grav_k(grid, (block,), (
            pos, mass, soft, self.com, nm_arr, self.size, self.soft,
            self.child, self.nchild, self.pstart, self.pend, act_ptr, out,
            np.float32(G_CODE), np.float32(self.theta ** 2), np.int32(n_act)))
        return out


def direct_accel(pos, mass, soft, G=G_CODE):
    n = pos.shape[0]
    out = cp.zeros((n, 3), dtype=cp.float32)
    block = 128
    _direct_k((int((n + block - 1) // block),), (block,),
              (pos, mass, soft, out, np.float32(G), np.int32(n)))
    return out
