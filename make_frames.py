#!/usr/bin/env python
"""Compose per-snapshot figures and encode the movie."""
from __future__ import annotations

import argparse, glob, json, os, sys
import numpy as np
import cupy as cp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from matplotlib.patches import Circle

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sfx.render import splat3d, vol_render, apply_colormap
from sfx import units as U


def load(f):
    return dict(np.load(f))


def panel_colden(ax, col, dx, title, sinks=None, cmap="magma", vmin=None, vmax=None,
                 extent=None):
    col = np.maximum(col, 1e-6)
    if vmin is None:
        vmin = np.percentile(col[col > 1e-3], 5)
    if vmax is None:
        vmax = np.percentile(col, 99.7)
    im = ax.imshow(col, origin="lower", extent=extent, cmap=cmap,
                   norm=LogNorm(vmin=max(vmin, 1e-6), vmax=max(vmax, vmin * 10)),
                   interpolation="bilinear")
    ax.set_title(title, fontsize=11, color="w", pad=6)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#555")
    return im


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="runs/prod")
    ap.add_argument("--out", default=None)
    ap.add_argument("--ng", type=int, default=256)
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    outdir = a.out or os.path.join(a.run, "frames")
    os.makedirs(outdir, exist_ok=True)
    files = sorted(glob.glob(os.path.join(a.run, "snap_*.npz")))[::a.every]
    if a.limit:
        files = files[:a.limit]
    if not files:
        print("no snapshots"); return
    hist = []
    hp = os.path.join(a.run, "history.json")
    if os.path.exists(hp):
        hist = json.load(open(hp))
    else:
        cp_path = os.path.join(a.run, "checkpoint.npy")
        if os.path.exists(cp_path):
            try:
                hist = list(np.load(cp_path, allow_pickle=True)[0]["history"])
            except Exception:
                hist = []

    # fixed box around the dense cloud so the frames do not jitter
    d0 = np.load(files[0])
    p0 = d0["pos"][d0["ptype"] == 0] if "ptype" in d0.files else d0["pos"]
    c0 = 0.5 * (p0.max(0) + p0.min(0))
    box = float(np.max(p0.max(0) - p0.min(0))) * 1.35
    origin = c0 - 0.5 * box
    extent = [origin[0], origin[0] + box, origin[1], origin[1] + box]
    extent_xz = [origin[0], origin[0] + box, origin[2], origin[2] + box]

    print(f"{len(files)} snapshots, box {box:.2f} pc")
    for i, f in enumerate(files):
        d = np.load(f)
        if "ptype" in d.files:
            cm = d["ptype"] == 0
            pos = cp.asarray(d["pos"][cm]); m = cp.asarray(d["mass"][cm])
        else:
            pos = cp.asarray(d["pos"]); m = cp.asarray(d["mass"])
        grid, dx = splat3d(pos, m, box, origin, ng=a.ng)
        # splat3d layout is grid[iz, iy, ix]:
        #   sum(axis=0) -> [iy, ix] (face-on XY, matching Circle(x, y) directly)
        #   sum(axis=1) -> [iz, ix] (edge-on XZ, matching Circle(x, z) directly)
        col_xy = cp.asnumpy(cp.sum(grid, axis=0))
        col_xz = cp.asnumpy(cp.sum(grid, axis=1))
        nz = grid[grid > 0]
        gamma_v = 0.50
        rho_ref = float(cp.percentile(nz, 90)) if nz.size else 1.0
        kappa_v = 1.4 / max((rho_ref ** gamma_v) * (0.5 * box), 1e-12)
        rgb = cp.asnumpy(vol_render(grid, box, a.ng, W=720, H=720,
                                    azimuth=0.8 + 0.04 * i,
                                    elevation=0.32, dist=2.6, fov=0.78,
                                    kappa=kappa_v, gamma=gamma_v, nsteps=220))
        del grid
        t = float(d["t"])
        sm = d["smass"]; sp = d["spos"]

        fig = plt.figure(figsize=(13.2, 9.6), dpi=170, facecolor="#0a0a0f")
        gs = fig.add_gridspec(2, 2, hspace=0.10, wspace=0.08,
                              left=0.03, right=0.935, top=0.93, bottom=0.06)
        ax1 = fig.add_subplot(gs[0, 0]); ax2 = fig.add_subplot(gs[0, 1])
        ax3 = fig.add_subplot(gs[1, 0]); ax4 = fig.add_subplot(gs[1, 1])
        for ax in (ax1, ax2, ax3, ax4):
            ax.set_facecolor("#05050a")

        im = panel_colden(ax1, col_xy, dx, "column density  (face-on)", extent=extent)
        if len(sm):
            for p, mm in zip(sp, sm):
                ax1.add_patch(Circle((p[0], p[1]), 0.012 + 0.004 * np.log1p(mm),
                                     fill=False, ec="#7fe3ff", lw=0.8, alpha=0.9))
        panel_colden(ax2, col_xz, dx, "column density  (edge-on)", extent=extent_xz)
        if len(sm):
            for p, mm in zip(sp, sm):
                ax2.add_patch(Circle((p[0], p[2]), 0.012 + 0.004 * np.log1p(mm),
                                     fill=False, ec="#7fe3ff", lw=0.8, alpha=0.9))

        ax3.imshow(rgb, origin="upper")
        ax3.set_xticks([]); ax3.set_yticks([])
        ax3.set_title("3-D density (ray-cast volume rendering)", fontsize=11,
                      color="w", pad=6)
        for s in ax3.spines.values():
            s.set_color("#555")

        if hist:
            ht = np.array([h["t"] for h in hist])
            hm = np.array([h["m_sink"] for h in hist])
            hn = np.array([h["n_sink"] for h in hist])
            hg = np.array([h["m_gas"] for h in hist])
            ax4.plot(ht, hm, color="#7fe3ff", lw=1.8, label="stars (sinks)")
            ax4.axvline(t, color="#ffffff", lw=0.9, ls=":", alpha=0.75)
            ax4.set_xlabel("time  [Myr]", color="#bbb")
            ax4.set_ylabel("stellar mass  [M$_\\odot$]", color="#7fe3ff")
            ax4.tick_params(colors="#999", labelsize=8)
            ax4.set_xlim(0, max(ht[-1], 0.05))
            ax4.set_ylim(0, max(hm.max() * 1.15, 1))
            ax4.legend(loc="upper left", fontsize=8, facecolor="#111", edgecolor="#333",
                       labelcolor="#ccc")
            ax4b = ax4.twinx()
            ax4b.plot(ht, hn, color="#c0ff7f", lw=1.2, ls="--", alpha=0.85, label="N_sinks")
            ax4b.set_ylabel("N$_{sinks}$", color="#c0ff7f", fontsize=8)
            ax4b.tick_params(colors="#999", labelsize=8)
            ax4.set_title("star formation history", fontsize=11, color="w", pad=6)
            for s in list(ax4.spines.values()) + list(ax4b.spines.values()):
                s.set_color("#444")
        else:
            ax4.axis("off")

        sfe = (sm.sum() / 1000.0) if len(sm) else 0.0
        fig.suptitle(f"t = {t:.3f} Myr     N$_{{sinks}}$ = {len(sm)}     "
                     f"M$_*$ = {sm.sum():.1f} M$_\\odot$     SFE = {100*sfe:.1f} %",
                     color="w", fontsize=14, y=0.975)
        out = os.path.join(outdir, f"frame_{i:04d}.png")
        fig.savefig(out, facecolor=fig.get_facecolor())
        plt.close(fig)
        if i % 10 == 0:
            print(f"  {i}/{len(files)}  t={t:.2f}  {out}")
    print("frames done:", outdir)


if __name__ == "__main__":
    main()
