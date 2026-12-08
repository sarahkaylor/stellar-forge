"""Rendering: GPU particle splatting, volumetric ray-marching, frames, video.

Pipeline per snapshot
---------------------
1. splat3d        particles -> a 256^3 mass-density grid (trilinear, atomic)
2. column_density integrate the grid along an axis  -> observable column map
3. vol_render     ray-march the grid with an emission/absorption model
4. frame          compose a 4-panel figure (face-on, edge-on, 3-D view, history)

The column-density panel is what an observer would measure; the 3-D panel shows
the actual spatial structure (filaments, cavities) that the projection hides.
"""
from __future__ import annotations

import os
import numpy as np
import cupy as cp

_SPLAT_SRC = r"""
extern "C" __global__ void splat3d(
    const float* __restrict__ pos, const float* __restrict__ mass,
    float* __restrict__ grid, float ox, float oy, float oz, float inv_dx,
    int ng, int n)
{
    int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gx = (pos[3*i+0]-ox)*inv_dx - 0.5f;
    float gy = (pos[3*i+1]-oy)*inv_dx - 0.5f;
    float gz = (pos[3*i+2]-oz)*inv_dx - 0.5f;
    int x0 = (int)floorf(gx), y0 = (int)floorf(gy), z0 = (int)floorf(gz);
    float fx = gx-x0, fy = gy-y0, fz = gz-z0;
    float m = mass[i];
    #pragma unroll
    for (int dz = 0; dz < 2; dz++) {
        int iz = z0+dz; if (iz < 0 || iz >= ng) continue;
        float wz = dz ? fz : 1.0f-fz;
        #pragma unroll
        for (int dy = 0; dy < 2; dy++) {
            int iy = y0+dy; if (iy < 0 || iy >= ng) continue;
            float wy = dy ? fy : 1.0f-fy;
            #pragma unroll
            for (int dx = 0; dx < 2; dx++) {
                int ix = x0+dx; if (ix < 0 || ix >= ng) continue;
                float wx = dx ? fx : 1.0f-fx;
                atomicAdd(&grid[(iz*ng + iy)*ng + ix], m*wx*wy*wz);
            }
        }
    }
}
"""

_VOL_SRC = r"""
__device__ __forceinline__ float sample3(const float* g, int ng, float x, float y, float z)
{
    if (x < 0 || y < 0 || z < 0 || x > ng-1 || y > ng-1 || z > ng-1) return 0.f;
    int x0 = (int)x, y0 = (int)y, z0 = (int)z;
    int x1 = min(x0+1, ng-1), y1 = min(y0+1, ng-1), z1 = min(z0+1, ng-1);
    float fx = x-x0, fy = y-y0, fz = z-z0;
    float c00 = g[(z0*ng+y0)*ng+x0]*(1-fx) + g[(z0*ng+y0)*ng+x1]*fx;
    float c01 = g[(z0*ng+y1)*ng+x0]*(1-fx) + g[(z0*ng+y1)*ng+x1]*fx;
    float c10 = g[(z1*ng+y0)*ng+x0]*(1-fx) + g[(z1*ng+y0)*ng+x1]*fx;
    float c11 = g[(z1*ng+y1)*ng+x0]*(1-fx) + g[(z1*ng+y1)*ng+x1]*fx;
    float c0 = c00*(1-fy)+c01*fy, c1 = c10*(1-fy)+c11*fy;
    return c0*(1-fz)+c1*fz;
}

__device__ __forceinline__ void cmap(float t, float* rgb)
{
    // dark indigo -> magenta -> orange -> pale yellow
    t = fminf(fmaxf(t, 0.f), 1.f);
    float r, g, b;
    if (t < 0.33f) { float u = t/0.33f;  r = 0.05f+0.55f*u; g = 0.02f+0.06f*u; b = 0.18f+0.42f*u; }
    else if (t < 0.72f) { float u=(t-0.33f)/0.39f; r=0.60f+0.38f*u; g=0.08f+0.55f*u; b=0.60f-0.45f*u; }
    else { float u=(t-0.72f)/0.28f; r=0.98f; g=0.63f+0.34f*u; b=0.15f+0.80f*u; }
    rgb[0]=r; rgb[1]=g; rgb[2]=b;
}

extern "C" __global__ void volrender(
    const float* __restrict__ grid, int ng,
    float camx, float camy, float camz,
    float fx_, float fy_, float fz_,
    float rx_, float ry_, float rz_,
    float ux_, float uy_, float uz_,
    float fov, float rmax, float kappa, float gamma,
    int W, int H, int nsteps, float* __restrict__ out)
{
    int px = blockIdx.x*blockDim.x + threadIdx.x;
    int py = blockIdx.y*blockDim.y + threadIdx.y;
    if (px >= W || py >= H) return;
    float ar = (float)W/(float)H;
    float sx = (2.f*((px+0.5f)/W) - 1.f)*tanf(fov*0.5f)*ar;
    float sy = (1.f - 2.f*((py+0.5f)/H))*tanf(fov*0.5f);
    float dx = fx_ + sx*rx_ + sy*ux_;
    float dy = fy_ + sx*ry_ + sy*uy_;
    float dz = fz_ + sx*rz_ + sy*uz_;
    float dl = sqrtf(dx*dx+dy*dy+dz*dz);
    dx/=dl; dy/=dl; dz/=dl;

    // march cleanly across the bounding sphere of the cube [-rmax, +rmax]^3
    float cam_d = sqrtf(camx*camx + camy*camy + camz*camz);
    float t0 = fmaxf(cam_d - 1.75f * rmax, 0.f);
    float t1 = cam_d + 1.75f * rmax;
    float step = (t1-t0)/(float)nsteps;
    float cr = 0.f, cg = 0.f, cb = 0.f, alpha = 0.f;
    for (int s = 0; s < nsteps; s++) {
        float t = t0 + (s+0.5f)*step;
        float x = (camx + dx*t)*(ng-1)/ (2.f*rmax) + (ng-1)*0.5f;
        float y = (camy + dy*t)*(ng-1)/ (2.f*rmax) + (ng-1)*0.5f;
        float z = (camz + dz*t)*(ng-1)/ (2.f*rmax) + (ng-1)*0.5f;
        float v = sample3(grid, ng, x, y, z);
        if (v <= 0.f) continue;
        float dens = powf(v, gamma);
        float a = 1.f - expf(-dens*kappa*step);
        float rgb[3];
        cmap(fminf(dens*kappa*rmax*0.55f, 1.f), rgb);
        cr += (1.f-alpha)*rgb[0]*a;
        cg += (1.f-alpha)*rgb[1]*a;
        cb += (1.f-alpha)*rgb[2]*a;
        alpha += (1.f-alpha)*a;
        if (alpha > 0.995f) break;
    }
    int o = 3*(py*W + px);
    // background: deep space gradient
    float bg = 0.02f + 0.03f*(1.f - (float)py/H);
    out[o+0] = cr + (1.f-alpha)*bg*0.7f;
    out[o+1] = cg + (1.f-alpha)*bg*0.8f;
    out[o+2] = cb + (1.f-alpha)*bg*1.6f;
}
"""

_splat_k = cp.RawKernel(_SPLAT_SRC, "splat3d", options=("-std=c++17",))
_vol_k = cp.RawKernel(_VOL_SRC, "volrender", options=("-std=c++17",))


def splat3d(pos, mass, box, origin, ng=256):
    grid = cp.zeros(ng ** 3, dtype=cp.float32)
    n = pos.shape[0]
    blk = 128
    dx = box / ng
    _splat_k((int((n + blk - 1) // blk),), (blk,), (
        pos, mass, grid, np.float32(origin[0]), np.float32(origin[1]),
        np.float32(origin[2]), np.float32(1.0 / dx), np.int32(ng), np.int32(n)))
    return grid.reshape(ng, ng, ng), dx


def column_density(grid, dx, axis=2):
    col = cp.sum(grid, axis=axis) * dx
    return col


def vol_render(grid, box, ng, W=760, H=760, azimuth=0.6, elevation=0.35,
               dist=2.6, fov=0.80, kappa=0.09, gamma=0.55, nsteps=200):
    rmax = 0.5 * float(box)
    cam = np.array([np.cos(elevation) * np.cos(azimuth),
                    np.cos(elevation) * np.sin(azimuth),
                    np.sin(elevation)]) * (dist * rmax)
    fwd = -cam / np.linalg.norm(cam)
    upv = np.array([0.0, 0.0, 1.0])
    right = np.cross(fwd, upv)
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    out = cp.zeros((H, W, 3), dtype=cp.float32)
    blk = (16, 16)
    gridp = (int((W + 15) // 16), int((H + 15) // 16))
    _vol_k(gridp, blk, (
        grid.reshape(-1), np.int32(ng),
        np.float32(cam[0]), np.float32(cam[1]), np.float32(cam[2]),
        np.float32(fwd[0]), np.float32(fwd[1]), np.float32(fwd[2]),
        np.float32(right[0]), np.float32(right[1]), np.float32(right[2]),
        np.float32(up[0]), np.float32(up[1]), np.float32(up[2]),
        np.float32(fov), np.float32(rmax), np.float32(kappa), np.float32(gamma),
        np.int32(W), np.int32(H), np.int32(nsteps), out))
    return out


# --------------------------------------------------------------------------
COLORMAPS = {
    "inferno": [(0.0015, 0.0005, 0.0139), (0.1214, 0.0460, 0.3005),
                (0.3665, 0.0715, 0.4304), (0.6500, 0.2000, 0.4000),
                (0.8900, 0.4600, 0.2100), (0.9880, 0.7300, 0.2300),
                (0.9880, 0.9980, 0.6450)],
    "magma": [(0.0015, 0.0005, 0.0139), (0.1120, 0.0650, 0.2770),
              (0.3300, 0.0800, 0.4300), (0.6000, 0.1700, 0.4200),
              (0.8600, 0.4100, 0.2900), (0.9780, 0.7000, 0.3400),
              (0.9870, 0.9910, 0.7500)],
    "ice": [(0.0150, 0.0150, 0.0500), (0.0600, 0.1300, 0.3000),
            (0.1000, 0.3200, 0.5500), (0.2500, 0.6000, 0.7500),
            (0.5500, 0.8500, 0.8800), (0.9000, 0.9700, 0.9900)],
}


def apply_colormap(img, name="inferno", lo=None, hi=None, gamma=1.0):
    """Map a 2-D array to RGB using a piecewise-linear colormap."""
    a = np.asarray(img, dtype=np.float64)
    if lo is None:
        lo = np.nanmin(a)
    if hi is None:
        hi = np.nanmax(a)
    t = (a - lo) / max(hi - lo, 1e-30)
    t = np.clip(t, 0, 1) ** gamma
    stops = np.array(COLORMAPS[name])
    xs = np.linspace(0, 1, len(stops))
    out = np.empty(a.shape + (3,))
    for c in range(3):
        out[..., c] = np.interp(t, xs, stops[:, c])
    return out
