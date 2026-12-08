#!/usr/bin/env python
"""Report on gas temperature and the stellar population of a run.

    python report.py runs/prod            # summary + sinks.csv
    python report.py runs/prod --top 20   # longer table
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sfx import stellar as S
from sfx import eos as EOS
from sfx import units as U


def latest(run):
    f = sorted(glob.glob(os.path.join(run, "snap_*.npz")))
    return f[-1] if f else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="runs/prod")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()

    f = latest(a.run)
    if f is None:
        print(f"no snapshots in {a.run}"); return
    d = np.load(f)
    t = float(d["t"])
    t_ff = 1.265
    cfg_path = os.path.join(a.run, "config.json")
    if os.path.exists(cfg_path):
        cfg = json.load(open(cfg_path))
        rho0 = cfg["mass"] / ((4.0 / 3.0) * np.pi * cfg["radius"] ** 3)
        t_ff = U.free_fall_time(rho0)
    print("=" * 78)
    print(f"  {a.run}   t = {t:.3f} Myr = {t/t_ff:.2f} t_ff")
    print("=" * 78)

    # ---------------- gas ----------------
    ptype = d["ptype"] if "ptype" in d.files else np.zeros(len(d["rho"]), dtype=np.int8)
    cm = (ptype == 0)
    mass = d["mass"][cm]; rho = d["rho"][cm]
    T = (d["temp"][cm] if "temp" in d.files else np.full_like(rho, 10.0))
    mg = float(mass.sum())
    nH = U.nH_from_rho(rho)
    print("\nGAS (cloud)")
    amb_note = f"  (+{int((~cm).sum()):,} WNM/boundary)" if np.any(~cm) else ""
    print(f"  {int(cm.sum()):,} particles,  {mg:.1f} Msun{amb_note}")
    print(f"  density      n_H = {np.percentile(nH,50):.0f} cm^-3 (median), "
          f"{np.percentile(nH,99):.0f} (99th), {nH.max():.0f} max")
    print(f"  temperature  T = {np.percentile(T,50):.1f} K (median), "
          f"{np.percentile(T,99):.1f} (99th), {T.max():.1f} max")
    hot = T > 2.0 * float(np.median(T))
    print(f"  heated gas   {hot.mean()*100:.2f} % of particles above 2x median")
    if "B" in d.files:
        B = d["B"][cm]
        bmag = np.linalg.norm(B, axis=1)
        b_uG = bmag * U.B_CODE_TO_UG
        vA = bmag / np.sqrt(np.maximum(rho, 1e-30))
        cs_loc = np.sqrt(EOS.cs2_of_T(T))
        beta = 2.0 * cs_loc**2 / np.maximum(vA**2, 1e-30)
        print(f"  B field      |B| = {np.percentile(b_uG,50):.1f} uG (median), "
              f"{np.percentile(b_uG,99):.1f} (99th), {b_uG.max():.1f} max")
        print(f"  MHD state    plasma beta = {np.median(beta):.3f} (median), "
              f"v_A = {np.median(vA)*U.PCMYR_TO_KMS:.2f} km/s (median)")
        if "divB" in d.files and "h" in d.files:
            err_divb = d["h"][cm] * np.abs(d["divB"][cm]) / np.maximum(bmag, 1e-12)
            print(f"  div B clean  h|div B|/|B| = {np.median(err_divb):.4f} (median), "
                  f"{np.percentile(err_divb,90):.4f} (90th)")
    if "x_hii" in d.files and d["x_hii"].size:
        xh = np.asarray(d["x_hii"][cm], dtype=np.float64)
        m_ion = float((mass * xh).sum())
        print(f"  H II ionised {m_ion:.2f} Msun ({100.0*m_ion/max(mg,1e-30):.2f}% of gas, "
              f"max x_HII = {xh.max():.2f})")
    eos_mode = cfg.get("eos", "barotropic") if cfg else "barotropic"
    if eos_mode == "thermo":
        print("  EOS          Non-equilibrium ISM thermochemistry (CR + PE + CO/CII/OI + dust trapping + H II)")
    else:
        print(f"  EOS          {EOS.__doc__.strip().splitlines()[0]}")
        for name, rng, Tt, g in EOS.summary():
            if Tt is None:
                print(f"    {name:<22} {rng:<24} gamma = {g}")
            else:
                print(f"    {name:<22} {rng:<24} T -> {Tt:6.1f} K   gamma = {g}")

    # ---------------- stars ----------------
    sm = np.asarray(d["smass"], dtype=np.float64)
    print("\nSTARS  (sink particles + sub-grid protostellar model)")
    if sm.size == 0:
        print("  none yet — no bound core has reached the sink threshold")
        return
    stbirth = d["stbirth"] if "stbirth" in d.files else np.zeros_like(sm)
    tr = S.ProtostarTracker(len(sm))
    if "sradius" in d.files and np.any(d["sradius"] > 0):
        tr.radius = np.maximum(np.asarray(d["sradius"], np.float64), 1e-3)
        tr.mdot = np.asarray(d["smdot"], np.float64)
    else:
        tr.radius = np.maximum(S.initial_radius(sm), 1e-3)   # no evolution stored
        tr.mdot = np.zeros_like(sm)
    q = tr.quantities(sm)

    # accretion rate implied by birth time for runs without stored mdot
    if not np.any(tr.mdot > 0):
        age = np.maximum(t - np.asarray(stbirth, np.float64), 1e-3)
        tr.mdot = sm / age              # Msun/Myr (tracker internal unit)
        q = tr.quantities(sm)

    for line in S.report_lines(sm, stbirth, t, tr, top=a.top):
        print(line)

    c = S.census(sm, stbirth, t, tr)
    print(f"\n  total stellar mass {c['total']:.1f} Msun   "
          f"SFE = {100*c['total']/(c['total']+mg):.1f} %")
    above = sm[sm >= S.M_MIN_IGNITE]
    print(f"  {len(above)} object(s) above the {S.M_MIN_IGNITE} Msun "
          f"hydrogen-burning limit ({above.sum():.1f} Msun)")
    ign = [i for i, s in enumerate(q["stage"]) if s == "H-burning"]
    print(f"  {len(ign)} object(s) have ignited hydrogen (on the ZAMS)")
    if len(ign):
        for i in ign[:5]:
            print(f"    - {sm[i]:.2f} Msun, T_c = {q['tc'][i]:.2e} K, "
                  f"R = {q['radius'][i]:.2f} Rsun")
    else:
        i = int(np.argmax(q["tc"]))
        print(f"  hottest core: {sm[i]:.2f} Msun at T_c = {q['tc'][i]:.2e} K "
              f"(ignition needs ~1e7 K)")
        print("  all objects are still contracting — none has reached fusion "
              "within this run")

    # ---------------- csv ----------------
    out = a.csv or os.path.join(a.run, "sinks.csv")
    order = np.argsort(-sm)
    with open(out, "w") as fh:
        fh.write("rank,mass_msun,mdot_msun_yr,radius_rsun,Tc_K,Tc_zams_K,"
                 "L_lsun,t_KH_myr,stage,tbirth_myr\n")
        for rank, i in enumerate(order, 1):
            fh.write(f"{rank},{sm[i]:.6f},{q['mdot_yr'][i]:.3e},"
                     f"{q['radius'][i]:.4f},{q['tc'][i]:.4e},"
                     f"{q['tc_zams'][i]:.4e},{q['luminosity'][i]:.4e},"
                     f"{q['tkh'][i]:.4e},{q['stage'][i]},{stbirth[i]:.4f}\n")
    print(f"\n  wrote {out}")


if __name__ == "__main__":
    main()
