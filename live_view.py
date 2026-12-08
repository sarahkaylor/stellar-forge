#!/usr/bin/env python
"""Live viewer: render the newest snapshot of a run and display it updating.

Four panels — column density, ray-cast 3-D density, gas temperature, and the
stellar census (formation stages + central temperatures) — under a status bar.
The window stays responsive: closing it, Escape and q all work, and rendering
happens between UI polls rather than blocking them.

    python live_view.py --run runs/live            # window
    python live_view.py --run runs/live --headless # just write live.png
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

import numpy as np
import cupy as cp
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sfx.render import splat3d, vol_render, apply_colormap, COLORMAPS
from sfx import stellar as S
from sfx import eos as EOS

BG = (12, 12, 18)
FG = (238, 238, 245)
DIM = (150, 152, 170)
ACCENT = (120, 220, 255)

HEAD = 76        # status bar
CAPTION = 22     # caption band under each panel
CBAR = 32        # colour-bar band
GAP = 12
MARGIN = 10

_FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
_FONT_B = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
_font_cache: dict = {}


def get_font(size, bold=False):
    key = (size, bold)
    if key not in _font_cache:
        fnt = None
        for p in ([_FONT_B, _FONT_R] if bold else [_FONT_R]):
            if os.path.exists(p):
                try:
                    fnt = ImageFont.truetype(p, size)
                    break
                except Exception:
                    pass
        _font_cache[key] = fnt or ImageFont.load_default()
    return _font_cache[key]


def canvas_size(panel):
    return (2 * panel + GAP + 2 * MARGIN,
            HEAD + 2 * (panel + CAPTION + CBAR))


def draw_status(dr, W, t, n_sink, m_star, sfe, n_gas, tmin=None, tmax=None,
                n_ign=0):
    f_big, f_val, f_lbl = get_font(30, True), get_font(16), get_font(12)
    dr.text((MARGIN + 2, 13), f"t = {t:.3f} Myr", font=f_big, fill=FG)
    pairs = [("stars", f"{n_sink:,}"),
             ("M*", f"{m_star:.1f} M☉"),
             ("SFE", f"{sfe:.1f} %")]
    if tmin is not None:
        pairs.append(("T_gas", f"{tmin:.0f}–{tmax:.0f} K"))
    pairs.append(("burning H", f"{n_ign}"))
    x = W - MARGIN - 2
    for label, val in reversed(pairs):
        w = max(dr.textlength(val, font=f_val), dr.textlength(label, font=f_lbl))
        dr.text((x - w, 15), label, font=f_lbl, fill=DIM)
        dr.text((x - w, 32), val, font=f_val,
                fill=(255, 140, 140) if (label == "burning H" and n_ign) else FG)
        x -= w + 26


def paste_colormap(out, x0, y0, width, height, lo, hi, fmt, unit, name="magma"):
    stops = np.array(COLORMAPS[name])
    xs = np.linspace(0, 1, 256)
    ramp = np.stack([np.interp(xs, np.linspace(0, 1, len(stops)), stops[:, c])
                     for c in range(3)], axis=1)
    ramp = (np.clip(ramp, 0, 1) * 255).astype(np.uint8).reshape(1, 256, 3)
    out.paste(Image.fromarray(ramp).resize((width, height), Image.BILINEAR),
              (x0, y0))
    dr = ImageDraw.Draw(out)
    dr.rectangle([x0, y0, x0 + width - 1, y0 + height - 1], outline=(58, 58, 76))
    f = get_font(12)
    dr.text((x0, y0 + height + 3), fmt.format(lo), font=f, fill=DIM)
    lab = fmt.format(hi) + unit
    dr.text((x0 + width - dr.textlength(lab, font=f), y0 + height + 3), lab,
            font=f, fill=DIM)


def compose(cells, panel, t, n_sink, m_star, sfe, n_gas, tmin=None, tmax=None,
            n_ign=0, note=None):
    """cells: list of (image|None, caption, (lo,hi,fmt,unit,cmap)|None)."""
    W, H = canvas_size(panel)
    out = Image.new("RGB", (W, H), BG)
    dr = ImageDraw.Draw(out)
    dr.rectangle([0, 0, W, HEAD], fill=(18, 18, 26))
    dr.line([0, HEAD - 1, W, HEAD - 1], fill=(52, 52, 70))
    draw_status(dr, W, t, n_sink, m_star, sfe, n_gas, tmin, tmax, n_ign)

    f_cap = get_font(15)
    for k, (img, cap, bar) in enumerate(cells):
        cx, cy = k % 2, k // 2
        x = MARGIN + cx * (panel + GAP)
        y = HEAD + cy * (panel + CAPTION + CBAR)
        if img is not None:
            out.paste(img, (x, y))
        else:
            dr.rectangle([x, y, x + panel, y + panel], fill=(8, 8, 12),
                         outline=(44, 44, 60))
        dr.text((x + 1, y + panel + 3), cap, font=f_cap, fill=DIM)
        if bar is not None:
            lo, hi, fmt, unit, cmap = bar
            paste_colormap(out, x + 1, y + panel + 21, panel - 4, 10,
                           lo, hi, fmt, unit, cmap)

    if note:
        f = get_font(19)
        cx = MARGIN + panel // 2 - int(dr.textlength(note, font=f) / 2)
        dr.text((cx, HEAD + panel // 2), note, font=f, fill=(118, 122, 148))
    return out


def census_panel(panel, sm, stbirth, t, q):
    """Formation stages as a bar chart, plus the hottest cores and how close
    each is to igniting hydrogen."""
    img = Image.new("RGB", (panel, panel), (8, 8, 12))
    dr = ImageDraw.Draw(img)
    f_t, f_s, f_xs = get_font(17, True), get_font(13), get_font(12)

    if sm.size == 0:
        dr.text((14, 14), "no sinks yet", font=f_t, fill=DIM)
        dr.text((14, 40), "no bound core has reached the sink threshold",
                font=f_xs, fill=(90, 92, 110))
        return img

    total = float(sm.sum())
    dr.text((14, 10), f"{sm.size} objects    {total:.1f} M☉", font=f_t, fill=FG)
    dr.text((14, 32), f"median {np.median(sm):.2f}   max {sm.max():.2f} M☉",
            font=f_xs, fill=DIM)

    stages = q["stage"] if q else []
    order = ["H-burning", "protostar (accreting)", "PMS (contracting)",
             "substellar"]
    counts = {k: sum(1 for s in stages if s == k) for k in order}
    y = 66
    dr.text((14, y - 17), "formation stage", font=f_xs, fill=(110, 112, 132))
    nmax = max(counts.values()) if counts else 1
    bar_w = panel - 150
    for k in order:
        n = counts[k]
        col = S.STAGE_COLOURS.get(k, (140, 140, 160))
        dr.text((14, y), k.split(" (")[0], font=f_xs,
                fill=col if n else (70, 72, 88))
        if n:
            w = max(int(bar_w * n / max(nmax, 1)), 2)
            dr.rectangle([118, y, 118 + w, y + 11], fill=col)
        dr.text((122 + bar_w, y), f"{n}", font=f_xs, fill=DIM)
        y += 23

    y += 12
    dr.text((14, y - 16), "hottest cores", font=f_xs, fill=(110, 112, 132))
    dr.text((panel - 96, y - 16), "T_c/T_c,ZAMS", font=f_xs, fill=(110, 112, 132))
    if q and q["tc"].size:
        for i in np.argsort(-q["tc"])[:7]:
            frac = float(q["ms_frac"][i])
            dr.text((14, y), f"{sm[i]:5.2f} M☉  R {q['radius'][i]:5.2f}  "
                             f"T_c {q['tc'][i]/1e6:5.2f}e6",
                    font=f_xs, fill=FG)
            bw = int(64 * min(frac, 1.0))
            dr.rectangle([panel - 96, y + 2, panel - 26, y + 11],
                         outline=(60, 62, 78))
            dr.rectangle([panel - 96, y + 2, panel - 96 + max(bw, 1), y + 11],
                         fill=(255, 120, 120) if frac >= 0.9 else (255, 190, 90))
            y += 21
    dr.text((14, panel - 26), "ignition = core within 10 % of the ZAMS "
                              "temperature", font=f_xs, fill=(88, 90, 108))
    return img


def temp_panel(d, box, origin, panel, ng):
    """Mass-weighted column temperature, log-scaled from 10 K."""
    T = np.asarray(d["temp"]) if "temp" in d.files else EOS.T_of_rho(d["rho"])
    w = np.asarray(d["mass"], dtype=np.float32)
    gm, _ = splat3d(cp.asarray(d["pos"]), cp.asarray(w), box, origin, ng=ng)
    gs, _ = splat3d(cp.asarray(d["pos"]), cp.asarray((w * T).astype(np.float32)),
                    box, origin, ng=ng)
    up = cp.asnumpy(cp.sum(gs, axis=2)).T
    dn = cp.asnumpy(cp.sum(gm, axis=2)).T
    tcol = np.where(dn > 1e-12, up / np.maximum(dn, 1e-12), 0.0)
    del gm, gs
    pos = tcol[tcol > 0]
    # sit the bulk temperature mid-scale rather than at the dark end: a cloud
    # that is uniformly 10 K should read as a solid blue disc, not black
    t0 = float(np.percentile(pos, 5)) if pos.size else 10.0
    lo = 0.85 * t0
    hi = max(float(np.percentile(pos, 99.5)) if pos.size else t0 * 1.2,
             t0 * 1.2)
    rgb = apply_colormap(np.maximum(tcol, lo), "ice", lo=lo, hi=hi, gamma=0.6)
    rgb[dn < 1e-10] *= 0.12          # empty sky stays dark
    img = Image.fromarray((rgb * 255).astype(np.uint8))
    return (img.resize((panel, panel), Image.BILINEAR), lo, hi,
            float(T.min()), float(T.max()))


def render_frame(snap_path, box, origin, ng, panel, nsteps):
    d = np.load(snap_path)
    mass_np = np.asarray(d["mass"])
    grid, dx = splat3d(cp.asarray(d["pos"]), cp.asarray(mass_np), box, origin,
                       ng=ng)
    col = np.maximum(cp.asnumpy(cp.sum(grid, axis=2)).T, 1e-9)
    lo = max(float(np.percentile(col, 4)) * 0.6, 1e-4)
    hi = max(float(np.percentile(col, 99.6)), lo * 20.0)
    img_col = Image.fromarray(
        (apply_colormap(col, "magma", lo=lo, hi=hi, gamma=0.55) * 255
         ).astype(np.uint8)).resize((panel, panel), Image.BILINEAR)

    sm, sp = d["smass"], d["spos"]
    if len(sm):
        scale = panel / box
        dr = ImageDraw.Draw(img_col)
        for p, mm in zip(sp, sm):
            cx = (p[0] - origin[0]) * scale
            cy = panel - (p[1] - origin[1]) * scale
            r = 2.4 + 1.4 * np.log1p(mm)
            dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=ACCENT)

    nz = grid[grid > 0]
    rho_ref = float(cp.percentile(nz, 75)) if nz.size else 1.0
    rgb3d = cp.asnumpy(vol_render(grid, box, ng, W=panel, H=panel,
                                  azimuth=0.95, elevation=0.32, dist=2.4,
                                  kappa=0.55 / max(rho_ref, 1e-12),
                                  gamma=0.5, nsteps=nsteps))
    img_3d = Image.fromarray((np.clip(rgb3d, 0, 1) * 255).astype(np.uint8))
    del grid

    img_T, tlo, thi, tmin, tmax = temp_panel(d, box, origin, panel, ng)

    sm_f = np.asarray(sm, dtype=np.float64)
    stbirth = (np.asarray(d["stbirth"], np.float64)
               if "stbirth" in d.files else np.zeros_like(sm_f))
    q = None
    if sm_f.size:
        tr = S.ProtostarTracker(len(sm_f))
        if "sradius" in d.files and np.any(d["sradius"] > 0):
            tr.radius = np.maximum(np.asarray(d["sradius"], np.float64), 1e-3)
            tr.mdot = np.asarray(d["smdot"], np.float64)
        else:
            tr.radius = np.maximum(S.initial_radius(sm_f), 1e-3)
        q = tr.quantities(sm_f)
    img_cen = census_panel(panel, sm_f, stbirth, float(d["t"]), q)
    n_ign = sum(1 for s in (q["stage"] if q else []) if s == "H-burning")

    t = float(d["t"])
    ms = float(sm_f.sum()) if sm_f.size else 0.0
    mg = float(mass_np.sum())
    sfe = 100.0 * ms / max(ms + mg, 1e-9)
    cells = [
        (img_col, "column density  (face-on)", (lo, hi, "{:.2g}", " M☉/pc²", "magma")),
        (img_3d, "3-D density  (ray-cast)", None),
        (img_T, "gas temperature", (tlo, thi, "{:.0f}", " K", "ice")),
        (img_cen, "stellar census", None),
    ]
    img = compose(cells, panel, t, len(sm_f), ms, sfe, int(d["pos"].shape[0]),
                  tmin, tmax, n_ign)
    return img, t


def run_finished(run_dir):
    log = os.path.join(run_dir, "run.log")
    if not os.path.exists(log):
        return False
    try:
        tail = open(log, "rb").read()[-4000:].decode("utf8", "ignore")
    except Exception:
        return False
    return ("[done]" in tail) or ("interrupted" in tail)


def newest_snap(run_dir):
    f = sorted(glob.glob(os.path.join(run_dir, "snap_*.npz")))
    return f[-1] if f else None


def establish_box(run_dir, box):
    """Freeze the render box from the first snapshot so frames don't jitter."""
    if box > 0.0:
        return box, np.zeros(3)
    f = newest_snap(run_dir)
    if f is None:
        return 0.0, None
    d0 = np.load(f)
    c0 = 0.5 * (d0["pos"].max(0) + d0["pos"].min(0))
    box = float(np.max(d0["pos"].max(0) - d0["pos"].min(0))) * 1.35
    return box, c0 - 0.5 * box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/live")
    ap.add_argument("--box", type=float, default=0.0)
    ap.add_argument("--ng", type=int, default=176)
    ap.add_argument("--panel", type=int, default=470)
    ap.add_argument("--nsteps", type=int, default=120)
    ap.add_argument("--refresh", type=float, default=1.5)
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--exit-when-done", action="store_true")
    ap.add_argument("--selftest-close", type=float, default=0.0)
    a = ap.parse_args()

    os.makedirs(a.run, exist_ok=True)
    live_png = os.path.join(a.run, "live.png")

    if a.headless:
        box, origin, last = a.box, None, None
        while True:
            snap = newest_snap(a.run)
            if snap and snap != last:
                if origin is None:
                    box, origin = establish_box(a.run, box)
                try:
                    img, _ = render_frame(snap, box, origin, a.ng, a.panel,
                                          a.nsteps)
                    img.save(live_png)
                    last = snap
                    print(f"{os.path.basename(snap)} -> {live_png}", flush=True)
                except Exception as e:
                    print("render error:", e, flush=True)
            if a.exit_when_done and snap and snap == last and run_finished(a.run):
                return
            time.sleep(a.refresh)

    import tkinter as tk
    from PIL import ImageTk

    W, H = canvas_size(a.panel)
    win = tk.Tk()
    win.title("star formation — live")
    win.configure(bg="#0c0c12")
    win.geometry(f"{W}x{H}+40+30")
    win.resizable(False, False)
    label = tk.Label(win, bg="#0c0c12", bd=0, highlightthickness=0)
    label.pack()

    state = {"closing": False}

    def close(*_):
        state["closing"] = True

    win.protocol("WM_DELETE_WINDOW", close)
    win.bind("<Escape>", close)
    win.bind("q", close)

    def show(im):
        ph = ImageTk.PhotoImage(im)
        label.configure(image=ph)
        label.image = ph

    show(compose([(None, "column density  (face-on)", None),
                  (None, "3-D density  (ray-cast)", None),
                  (None, "gas temperature", None),
                  (None, "stellar census", None)],
                 a.panel, 0.0, 0, 0.0, 0.0, 0,
                 note="waiting for the first snapshot…"))

    box, origin, last = a.box, None, None
    next_render = 0.0
    if a.selftest_close > 0:
        win.after(int(a.selftest_close * 1000), close)
    idle_since = None
    while not state["closing"]:
        snap = newest_snap(a.run)
        if snap and snap != last and time.time() >= next_render:
            try:
                if origin is None:
                    box, origin = establish_box(a.run, box)
                img, _ = render_frame(snap, box, origin, a.ng, a.panel, a.nsteps)
                img.save(live_png)
                show(img)
                last = snap
            except Exception as e:
                print("render error:", e, flush=True)
            next_render = time.time() + a.refresh
        idle_since = (idle_since or time.time()) if snap == last else None
        if (a.exit_when_done and idle_since and time.time() - idle_since > 4.0
                and run_finished(a.run)):
            break
        try:
            win.update()
        except tk.TclError:
            break
        time.sleep(0.05)

    try:
        win.destroy()
    except Exception:
        pass
    print("viewer closed", flush=True)


if __name__ == "__main__":
    main()
