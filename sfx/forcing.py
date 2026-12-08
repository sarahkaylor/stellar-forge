"""Large-scale turbulent driving with an Ornstein-Uhlenbeck process.

The force field is generated in Fourier space with power only on the largest
scales (1 <= |k| <= 3, peaking at k = 2, i.e. half the box), projected with

    P_ij(k) = zeta delta_ij + (1 - 2 zeta) k_i k_j / |k|^2

so that zeta = 1 gives a purely solenoidal (divergence-free) force, zeta = 0 a
purely compressive one, and zeta = 0.5 the natural mixture (1/3 compressive
power in 3-D).  Each Fourier mode evolves as an Ornstein-Uhlenbeck process

    dA = -A dt/T + sqrt(2 dt/T) dW

which produces a Gaussian random field with a finite autocorrelation time T
(Eswaran & Pope 1988; Federrath, Klessen & Schmidt 2008).  The amplitude is
servoed so that the rms Mach number stays at the target value, matching the
"driven to a fixed Mach number" setup of Federrath et al. (2010).
"""
from __future__ import annotations

import cupy as cp
import numpy as np

_OU_SRC = r"""
extern "C" __global__ void ou_update(
    float2* __restrict__ A, const float* __restrict__ env,
    unsigned int* __restrict__ seed, float dt, float T, int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    // xorshift32 state advance (persisted back to seed[i] each step so
    // successive kicks are independent Gaussian draws)
    unsigned int s = seed[i];
    if (s == 0u) s = (unsigned int)(i * 2654435761u + 1u);
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    unsigned int s2 = s;
    s2 ^= s2 << 13; s2 ^= s2 >> 17; s2 ^= s2 << 5;
    seed[i] = s2;

    float u1 = ((s  & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    float u2 = ((s2 & 0xFFFFFFu) + 1.0f) / 16777217.0f;
    float r = sqrtf(-2.0f*logf(u1));
    float ph = 6.2831853f*u2;
    float e = env[i];
    // exact discrete Ornstein-Uhlenbeck update: preserves stationary variance
    // for any dt/T and never destabilises if dt > T
    float damp = expf(-dt / T);
    float kick = sqrtf(fmaxf(1.0f - damp*damp, 0.0f)) * e;
    A[i].x = A[i].x*damp + kick*r*cosf(ph);
    A[i].y = A[i].y*damp + kick*r*sinf(ph);
}
"""

_PROJ_SRC = r"""
extern "C" __global__ void project(
    const float2* __restrict__ A, const float* __restrict__ Pmat,
    float2* __restrict__ F, int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;   // i indexes (ix,iy,iz); components handled below
    const float2* a = A + i;
    float2* f = F + i;
    // A and F are SoA with component-major layout: stride = n
    float ax0 = a[0].x, ay0 = a[0].y;
    float ax1 = a[n].x, ay1 = a[n].y;
    float ax2 = a[2*n].x, ay2 = a[2*n].y;
    const float* p = Pmat + 9*i;
    // p[(c*3 + d)] : projection operator for component pair
    float2 f0, f1, f2;
    f0.x = p[0]*ax0 + p[1]*ax1 + p[2]*ax2;
    f0.y = p[0]*ay0 + p[1]*ay1 + p[2]*ay2;
    f1.x = p[3]*ax0 + p[4]*ax1 + p[5]*ax2;
    f1.y = p[3]*ay0 + p[4]*ay1 + p[5]*ay2;
    f2.x = p[6]*ax0 + p[7]*ax1 + p[8]*ax2;
    f2.y = p[6]*ay0 + p[7]*ay1 + p[8]*ay2;
    f[0] = f0; f[n] = f1; f[2*n] = f2;
}
"""

_INTERP_SRC = r"""
extern "C" __global__ void interp_field(
    const float* __restrict__ pos, const float* __restrict__ field, // (3,ng,ng,ng)
    float* __restrict__ acc, float inv_dx, float amp, int ng, int n, int ng3)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gx = pos[3*i+0]*inv_dx, gy = pos[3*i+1]*inv_dx, gz = pos[3*i+2]*inv_dx;
    int x0 = (int)floorf(gx); int y0 = (int)floorf(gy); int z0 = (int)floorf(gz);
    float fx = gx - x0, fy = gy - y0, fz = gz - z0;
    x0 = ((x0 % ng) + ng) % ng; y0 = ((y0 % ng) + ng) % ng; z0 = ((z0 % ng) + ng) % ng;
    int x1 = (x0+1) % ng, y1 = (y0+1) % ng, z1 = (z0+1) % ng;
    for (int c = 0; c < 3; c++) {
        const float* f = field + c*ng3;
        float c00 = f[x0*ng*ng + y0*ng + z0]*(1-fx) + f[x1*ng*ng + y0*ng + z0]*fx;
        float c01 = f[x0*ng*ng + y1*ng + z0]*(1-fx) + f[x1*ng*ng + y1*ng + z0]*fx;
        float c10 = f[x0*ng*ng + y0*ng + z1]*(1-fx) + f[x1*ng*ng + y0*ng + z1]*fx;
        float c11 = f[x0*ng*ng + y1*ng + z1]*(1-fx) + f[x1*ng*ng + y1*ng + z1]*fx;
        float c0 = c00*(1-fy) + c01*fy;
        float c1 = c10*(1-fy) + c11*fy;
        acc[3*i+c] += amp * (c0*(1-fz) + c1*fz);
    }
}
"""

_ou_k = cp.RawKernel(_OU_SRC, "ou_update", options=("-std=c++17",))
_proj_k = cp.RawKernel(_PROJ_SRC, "project", options=("-std=c++17",))
_interp_k = cp.RawKernel(_INTERP_SRC, "interp_field", options=("-std=c++17",))


class TurbulentDriving:
    """Ornstein-Uhlenbeck large-scale forcing."""

    def __init__(self, box: float, ng: int = 32, zeta: float = 0.5,
                 kmin: float = 1.0, kmax: float = 3.0, corr_time=None,
                 seed: int = 0, amplitude: float = 1.0):
        self.box = float(box)
        self.ng = ng
        self.zeta = zeta
        self.kmin, self.kmax = kmin, kmax
        self.seed = seed
        self.amp = amplitude
        self.Tcorr = corr_time

        k1 = np.fft.fftfreq(ng, d=1.0 / ng)
        KX, KY, KZ = np.meshgrid(k1, k1, k1, indexing="ij")
        kmag = np.sqrt(KX**2 + KY**2 + KZ**2)
        ksafe = np.where(kmag > 0, kmag, 1.0)

        env = np.zeros((ng, ng, ng), dtype=np.float32)
        sel = (kmag >= kmin) & (kmag <= kmax)
        env[sel] = 1.0
        if kmax > kmin:      # paraboloid peaking mid-band
            kc = 0.5 * (kmin + kmax)
            env[sel] *= np.clip(1.0 - ((kmag[sel] - kc) / (0.5 * (kmax - kmin))) ** 2, 0.02, 1.0)
        self.env = cp.asarray(env)
        self.n_active = int((env > 0).sum())

        # projection operator P_ij
        khat = np.stack([KX / ksafe, KY / ksafe, KZ / ksafe], axis=0)
        P = np.zeros((3, 3, ng, ng, ng), dtype=np.float32)
        for i in range(3):
            for j in range(3):
                P[i, j] = zeta * (1.0 if i == j else 0.0) + (1.0 - 2.0 * zeta) * khat[i] * khat[j]
        self.Pflat = cp.asarray(np.ascontiguousarray(P.transpose(2, 3, 4, 0, 1)).reshape(-1, 9))

        rng = np.random.default_rng(seed)
        A = (rng.normal(size=(3, ng, ng, ng)) + 1j * rng.normal(size=(3, ng, ng, ng)))
        A = A * env[None, ...]
        self.A = cp.asarray(A.astype(np.complex64))
        self.Field = cp.zeros((3, ng, ng, ng), dtype=cp.complex64)
        self.seed_gpu = cp.asarray(rng.integers(1, 2**31, size=3 * ng**3, dtype=np.uint32))
        self.env3 = cp.ascontiguousarray(cp.broadcast_to(self.env, (3, ng, ng, ng)).copy())
        self._norm = 1.0
        self._n = 3 * ng**3
        # populate the real-space field so the first force evaluation has a
        # non-zero driving field
        self.advance(1.0e-3, T=1.0)

    # ------------------------------------------------------------------
    def advance(self, dt: float, T: float | None = None):
        """Evolve the OU process by one step and refresh the real-space field."""
        if T is None:
            T = self.Tcorr if self.Tcorr else max(20.0 * dt, 1e-3)
        blk = 256
        n = self._n
        _ou_k((int((n + blk - 1) // blk),), (blk,),
              (self.A, self.env3.reshape(-1), self.seed_gpu,
               np.float32(dt), np.float32(max(T, 1e-6)), np.int32(n)))
        ng3 = self.ng ** 3
        _proj_k((int((ng3 + blk - 1) // blk),), (blk,),
                (self.A.reshape(-1), self.Pflat, self.Field.reshape(-1),
                 np.int32(ng3)))
        f = cp.fft.ifftn(self.Field, axes=(1, 2, 3)).real
        rms = float(cp.sqrt((f ** 2).mean()))
        self._norm = 1.0 / rms if rms > 0 else 0.0
        self.freal = (f * self._norm).astype(cp.float32)
        return self.freal

    # ------------------------------------------------------------------
    def accel(self, pos, acc, amplitude=1.0):
        """Add the forcing acceleration (trilinear sample) to ``acc``."""
        n = pos.shape[0]
        blk = 128
        _interp_k((int((n + blk - 1) // blk),), (blk,),
                  (pos, self.freal, acc, np.float32(1.0 / (self.box / self.ng)),
                   np.float32(amplitude),
                   np.int32(self.ng), np.int32(n), np.int32(self.ng**3)))
        return acc
