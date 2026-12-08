"""The simulation driver: state, time integration, diagnostics, I/O.

Integration is drift-kick-drift leapfrog for both gas particles and N-body
sink particles:

    x(t+dt/2) = x(t) + v(t) dt/2
    a         = a[x(t+dt/2)]
    v(t+dt)   = v(t) + a dt
    x(t+dt)   = x(t+dt/2) + v(t+dt) dt/2

A single global time step is used, limited by the SPH Courant condition,
gas total acceleration, and sink orbital / close-encounter timescales:

    dt_cfl  = C_cour min_i [ 2 h_i / v_sig,i ]
    dt_acc  = C_grav min_i sqrt(h_i / |a_i|)
"""
from __future__ import annotations

import os
import time as _time
from dataclasses import dataclass, asdict

import numpy as np
import cupy as cp

from . import units as U
from . import ic as IC
from .tree import Octree
from .sph import compute_density, sph_forces, smooth_timestep_bins
from .sinks import Sinks
from .forcing import TurbulentDriving
from . import eos as EOS
from . import feedback as FB
from . import mhd as MHD
from . import thermo as TH


@dataclass
class Config:
    # ---- cloud ---------------------------------------------------------
    name: str = "cloud"
    mass: float = 1000.0            # Msun
    radius: float = 2.5             # pc
    n_particles: int = 200_000
    temperature: float = 10.0       # K
    # ---- turbulence ----------------------------------------------------
    mach: float = 5.0
    zeta: float = 0.5               # 1 solenoidal, 0 compressive, 0.5 mix
    drive: bool = True
    kmin: float = 1.0
    kmax: float = 3.0
    seed: int = 1234
    # ---- gravity / hydro ----------------------------------------------
    theta: float = 0.5
    levels: int = 11
    ntgt: float = 64.0
    alpha_av: float = 1.0           # Monaghan (1992) linear AV (Balsara-switched)
    beta_av: float = 2.0            # Monaghan (1992) quadratic AV
    cfl: float = 0.25
    cgrav: float = 0.25
    softening: float = 0.5          # cubic-spline grav scale length = softening * h
    # ---- sinks ---------------------------------------------------------
    rho_sink: float = 1.0e5         # H nuclei / cm^3
    racc_factor: float = 3.0        # r_acc = racc_factor * h
    h_min: float = 2.0e-4           # pc, floor on smoothing length
    taper: float = 1.0              # radial density cutoff (1 = hard edge)
    jeans_resolve: float = 4.0
    sink_bound: bool = True         # Federrath et al. (2010) bound + converging test
    sink_min_mass: float = 0.01     # Msun, minimum first-core mass a sink may represent
    # ---- protostellar & massive-star feedback --------------------------
    rad_feedback: bool = True       # protostellar dust radiative heating
    rad_pressure: bool = True       # IR dust radiation pressure (Eddington limit)
    outflows: bool = True           # momentum-conserving bipolar protostellar jets
    outflow_fkep: float = 0.08      # outflow momentum coupling f_w * (v_w / v_Kep)
    hii_feedback: bool = True       # anisotropic 48-ray EUV photoionization (H II regions)
    winds: bool = True              # line-driven OB stellar winds (M >= 8 Msun)
    # ---- magnetohydrodynamics (3-D ideal + non-ideal SPMHD) ------------
    mhd: bool = False               # enable 3-D SPMHD
    mu_phi: float = 2.0             # initial mass-to-flux ratio (Crutcher 2012 median ~2)
    b0_uG: float | None = None      # optional explicit uniform B0 [uG], overrides mu_phi
    nimhd: bool = True              # ambipolar diffusion + Ohmic + Hall non-ideal MHD
    hall: bool = True               # include Hall effect in non-ideal MHD
    alpha_B: float = 1.0            # Tricco & Price (2013) artificial resistivity
    sigma_c: float = 1.0            # Tricco, Price & Bate (2016) div-B cleaning wave speed
    sigma_damp: float = 1.0         # div-B cleaning damping factor
    mhd_pmag_ext: bool = True       # subtract ambient 0.5 B0^2 for open-boundary cloud
    eta_ad_override: float | None = None
    eta_ohm_override: float | None = None
    eta_hall_override: float | None = None
    # ---- ambient medium (pressure-matched warm WNM envelope) -----------
    ambient: bool = False           # embed cloud in pressure-matched warm WNM + pinned outer B0 shell
    ambient_rho_ratio: float = 30.0 # rho_cloud / rho_amb (and T_amb / T_cloud)
    ambient_r_env: float = 2.4      # outer radius of ambient shell [in cloud radii]
    ambient_r_bound: float = 2.0    # inner radius of pinned boundary buffer [in cloud radii]
    # ---- time ----------------------------------------------------------
    block_ts: bool = False          # hierarchical power-of-two GPU block timesteps
    max_ts_bins: int = 6            # max power-of-two levels (6 -> up to 32x refinement)
    t_end: float = 6.0              # Myr
    dt_max: float = 2.0e-2          # Myr
    dt_min: float = 1.0e-7
    n_snap: int = 200
    outdir: str = "runs/cloud"
    log_every: int = 20
    # ---- eos -----------------------------------------------------------
    gravity: bool = True
    eos: str = "isothermal"         # isothermal | barotropic | adiabatic | thermo
    gamma: float = 5.0 / 3.0
    p_ext: float = 0.0              # optional confining external pressure [Msun / (pc Myr^2)]

    def to_dict(self):
        return asdict(self)


class Simulation:
    def __init__(self, cfg: Config, verbose=True):
        self.cfg = cfg
        self.t = 0.0
        self.step_count = 0
        self.cs = U.cs_from_T(cfg.temperature)
        self.verbose = verbose
        self.history = []
        self.wall = 0.0
        self.dt = cfg.dt_max
        self.n_absorbed = 0
        self.n_formed = 0

    # ------------------------------------------------------------------
    def initialise(self, pos=None, vel=None, rho_init=None, B_init=None, ptype=None):
        c = self.cfg
        self.t_amb = float(c.temperature * c.ambient_rho_ratio)
        self.r_env = float(c.ambient_r_env * c.radius)
        self.r_bound = float(c.ambient_r_bound * c.radius)
        if pos is None:
            if c.ambient:
                pos, ptype_np, nc, sp = IC.cloud_in_ambient(
                    c.n_particles, c.radius, rho_ratio=c.ambient_rho_ratio,
                    r_env_factor=c.ambient_r_env, r_bound_factor=c.ambient_r_bound,
                    seed=c.seed)
                c.n_particles = nc
                n_cloud = nc
            else:
                pos, sp = IC.lattice_sphere(c.n_particles, c.radius, seed=c.seed,
                                            taper=c.taper)
                c.n_particles = len(pos)
                ptype_np = np.zeros(len(pos), dtype=np.int8)
                n_cloud = len(pos)
        else:
            ptype_np = np.zeros(len(pos), dtype=np.int8) if ptype is None else np.asarray(ptype, dtype=np.int8)
            n_cloud = int(np.sum(ptype_np == 0))
            if n_cloud == 0:
                n_cloud = len(pos)
        n = len(pos)
        self.n0 = n
        self.n_cloud0 = n_cloud
        # Equal particle mass m_p = M_cloud / N_cloud for cloud & ambient
        self.mass = np.full(n, c.mass / n_cloud, dtype=np.float32)
        cloud_mask_np = (ptype_np == 0)
        if vel is None:
            sigma = c.mach * self.cs
            centre = 0.5 * (pos.max(axis=0) + pos.min(axis=0))
            box = float(np.max(pos.max(axis=0) - pos.min(axis=0))) * 1.4
            self.box = box
            self.origin = centre - 0.5 * box
            if c.mach > 0:
                v_np = np.zeros_like(pos, dtype=np.float32)
                c_pos = pos[cloud_mask_np]
                c_box = float(np.max(c_pos.max(axis=0) - c_pos.min(axis=0))) * 1.6
                c_orig = 0.5 * (c_pos.max(axis=0) + c_pos.min(axis=0)) - 0.5 * c_box
                v_np[cloud_mask_np] = IC.turbulent_velocity(
                    c_pos - c_orig, c_box, sigma,
                    zeta=c.zeta, seed=c.seed + 7, kmin=c.kmin, kmax=c.kmax)
            else:
                v_np = np.zeros_like(pos, dtype=np.float32)
        else:
            v_np = np.asarray(vel, dtype=np.float32)
            centre = 0.5 * (pos.max(axis=0) + pos.min(axis=0))
            box = float(np.max(pos.max(axis=0) - pos.min(axis=0))) * 1.4
            self.box = box
            self.origin = centre - 0.5 * box

        self.pos = cp.asarray(pos, dtype=cp.float32)
        self.vel = cp.asarray(v_np, dtype=cp.float32)
        self.pmass = cp.asarray(self.mass)
        self.ptype = cp.asarray(ptype_np, dtype=cp.int8)
        # initial h from the mean interparticle spacing
        rho0 = c.mass / ((4.0 / 3.0) * np.pi * c.radius**3)
        self.rho_amb = float(rho0 / c.ambient_rho_ratio)
        eta = (3.0 * c.ntgt / (4.0 * np.pi * 8.0)) ** (1.0 / 3.0)
        mp_val = c.mass / n_cloud
        if rho_init is not None:
            h0 = eta * (mp_val / np.maximum(rho_init, 1e-8)) ** (1.0 / 3.0)
            h0 = np.clip(h0, max(c.h_min, 1e-5), 0.3 * c.radius)
            rho_arr = np.asarray(rho_init, dtype=np.float32)
        else:
            rho_arr = np.where(cloud_mask_np, rho0, rho0 / c.ambient_rho_ratio).astype(np.float32)
            h0 = eta * (mp_val / rho_arr) ** (1.0 / 3.0)
        self.h = cp.asarray(h0.astype(np.float32))
        self.rho = cp.asarray(rho_arr, dtype=cp.float32)
        self.omega = cp.ones(n, dtype=cp.float32)
        temp_init = np.where(cloud_mask_np, c.temperature, self.t_amb).astype(np.float32)
        self.temp = cp.asarray(temp_init)
        self.t_dust = cp.full(n, c.temperature, dtype=cp.float32)
        self.x_hii = cp.zeros(n, dtype=cp.float32)
        self.csnd = cp.full(n, self.cs, dtype=cp.float32)
        self.press = cp.full(n, rho0 * self.cs**2, dtype=cp.float32)
        # u = P / ((gamma - 1) rho) = c_s,iso^2 / (gamma - 1)
        if c.eos == "thermo":
            u0 = TH.u_from_T(temp_init, 0.0).astype(np.float32)
            self.u = cp.asarray(u0)
        else:
            cs2_init = EOS.cs2_of_T(temp_init)
            self.u = cp.asarray((cs2_init / max(c.gamma - 1.0, 1e-6)).astype(np.float32))
        self.dudt = cp.zeros(n, dtype=cp.float32)
        self.divv = cp.zeros(n, dtype=cp.float32)
        self.curl2 = cp.zeros(n, dtype=cp.float32)
        self.ncount = cp.zeros(n, dtype=cp.int32)
        self.acc = cp.zeros((n, 3), dtype=cp.float32)
        self.dt_part = cp.full(n, c.dt_max, dtype=cp.float32)
        self.ts_bin = cp.zeros(n, dtype=cp.int32)
        self._u_start = None
        # ---- MHD arrays ------------------------------------------------
        self.b0_code = 0.0
        # When embedded in a warm pressure-matched ambient envelope with a pinned
        # outer B0 shell, magnetic field lines never terminate in vacuum, so neither
        # pmag_ext subtraction nor a vacuum density floor is needed.
        self.pmag_ext = 0.0
        self.rho_mhd_floor = (0.0 if c.ambient else (1.0e-3 * float(rho0) if c.mhd_pmag_ext else 0.0))
        self.brho = cp.zeros((n, 3), dtype=cp.float32)
        self.B = cp.zeros((n, 3), dtype=cp.float32)
        self.psi = cp.zeros(n, dtype=cp.float32)
        self.divB = cp.zeros(n, dtype=cp.float32)
        self.J = cp.zeros((n, 3), dtype=cp.float32)
        self.E_ni = cp.zeros((n, 3), dtype=cp.float32)
        self.eta_tot = cp.zeros(n, dtype=cp.float32)
        self.dudt_ni = cp.zeros(n, dtype=cp.float32)
        self.dbrhodt = cp.zeros((n, 3), dtype=cp.float32)
        self.dpsidt = cp.zeros(n, dtype=cp.float32)
        self.psi_tau = cp.full(n, 1e30, dtype=cp.float32)
        self._brho_start = None
        self._psi_start = None
        self.tree = Octree(levels=c.levels, theta=c.theta)
        if c.mhd:
            if B_init is not None:
                B_np = np.asarray(B_init, dtype=np.float32)
                b0 = float(np.median(np.linalg.norm(B_np, axis=1)))
            else:
                b0 = (c.b0_uG * U.B_UG_TO_CODE) if (c.b0_uG is not None) else U.B0_for_mu_phi(c.mass, c.radius, c.mu_phi)
                B_np = np.zeros((n, 3), dtype=np.float32)
                B_np[:, 2] = b0
            self.b0_code = float(b0)
            self.pmag_ext = (0.0 if c.ambient else (0.5 * b0 * b0 if c.mhd_pmag_ext else 0.0))
            # Solve initial SPH density once so brho = B_init / rho_true gives
            # exact B(t=0) == B_init (and divB == 0) across cloud & ambient.
            soft0 = self.h * c.softening
            ord0, ps0, ms0, _ = self.tree.build(self.pos, self.pmass, soft0)
            self._reorder(ord0)
            self.pos, self.pmass = ps0, ms0
            B_sorted = cp.asarray(B_np, dtype=cp.float32)[ord0]
            self.rho, self.h, self.omega, self.divv, self.curl2, self.ncount = compute_density(
                self.tree, self.pos, self.pmass, self.vel, self.h,
                ntgt=c.ntgt, cs=self.cs, hmin=c.h_min, hmax=0.10 * self.box)
            self.B = cp.ascontiguousarray(B_sorted)
            self.brho = cp.ascontiguousarray(self.B / cp.maximum(self.rho, cp.float32(1e-30))[:, None])
            if c.ambient:
                # Set initial interface temperature from true SPH density so
                # thermal pressure P = rho * k_B T / (mu m_H) == P_0 smoothly
                # across the cloud-ambient contact discontinuity (zero pressure blip).
                rho_h = cp.asnumpy(self.rho)
                pt_h = cp.asnumpy(self.ptype)
                T_pm = np.where(
                    pt_h == 0,
                    c.temperature,
                    np.where(pt_h == 1, self.t_amb,
                             np.clip(self.t_amb * self.rho_amb / np.maximum(rho_h, 1e-30),
                                     c.temperature, self.t_amb))
                ).astype(np.float32)
                self.temp = cp.asarray(T_pm)
                if c.eos == "thermo":
                    self.u = cp.asarray(TH.u_from_T(T_pm, 0.0).astype(np.float32))
                else:
                    self.u = cp.asarray((EOS.cs2_of_T(T_pm) / max(c.gamma - 1.0, 1e-6)).astype(np.float32))
        self.sinks = Sinks(cs2=self.cs**2, rho_thr=U.rho_from_nH(c.rho_sink),
                           h_min_jeans=c.jeans_resolve,
                           acc_radius_factor=c.racc_factor)
        self.drive = None
        if c.drive:
            drive_box = float(2.0 * c.radius * 1.6) if c.ambient else self.box
            self.drive = TurbulentDriving(box=drive_box, ng=32, zeta=c.zeta,
                                          kmin=c.kmin, kmax=c.kmax, seed=c.seed + 3)
        self.rho_sink = U.rho_from_nH(c.rho_sink)
        self.Tcorr = (2.0 * c.radius * 1.6 if c.ambient else self.box) / (2.0 * max(c.mach * self.cs, 1e-3))
        self.dt = c.dt_max
        if self.verbose:
            amb_str = ""
            if c.ambient:
                n_free_amb = int(np.sum(ptype_np == 2))
                n_pin = int(np.sum(ptype_np == 1))
                amb_str = f"  [ambient: +{n_free_amb:,} WNM + {n_pin:,} pinned @ T={self.t_amb:.0f}K, chi={c.ambient_rho_ratio:.0f}]"
            print(f"[init] N_cloud={n_cloud:,} (total {n:,})  M={c.mass} Msun  R={c.radius} pc  T={c.temperature} K{amb_str}")
            mhd_str = ""
            if c.mhd:
                vA0 = self.b0_code / np.sqrt(max(rho0, 1e-30))
                beta0 = 2.0 * self.cs**2 / max(vA0**2, 1e-30)
                mhd_str = f"  B0={self.b0_code*U.B_CODE_TO_UG:.1f} uG (vA={vA0:.2f}, beta={beta0:.3f}, NIMHD={'on' if c.nimhd else 'off'})"
            bts_str = f"  block_ts={c.max_ts_bins}bins" if c.block_ts else ""
            print(f"       cs={self.cs:.4f} pc/Myr ({self.cs/U.KMS_TO_PCMYR:.3f} km/s)  "
                  f"Mach={c.mach}  t_ff={U.free_fall_time(rho0):.3f} Myr  h0~{float(np.mean(h0[cloud_mask_np])):.4f} pc{mhd_str}{bts_str}")
        # one full force evaluation to establish initial accelerations and per-particle dt
        self.dt = min(self.compute_forces(0.0), c.dt_max)
        self._record()
        return self

    # ------------------------------------------------------------------
    def _reorder(self, order):
        self.pos = cp.ascontiguousarray(self.pos[order])
        self.vel = cp.ascontiguousarray(self.vel[order])
        self.pmass = cp.ascontiguousarray(self.pmass[order])
        self.ptype = cp.ascontiguousarray(self.ptype[order])
        self.h = cp.ascontiguousarray(self.h[order])
        self.rho = cp.ascontiguousarray(self.rho[order])
        self.omega = cp.ascontiguousarray(self.omega[order])
        self.u = cp.ascontiguousarray(self.u[order])
        self.dudt = cp.ascontiguousarray(self.dudt[order])
        self.temp = cp.ascontiguousarray(self.temp[order])
        self.t_dust = cp.ascontiguousarray(self.t_dust[order])
        self.x_hii = cp.ascontiguousarray(self.x_hii[order])
        self.csnd = cp.ascontiguousarray(self.csnd[order])
        self.press = cp.ascontiguousarray(self.press[order])
        self.divv = cp.ascontiguousarray(self.divv[order])
        self.curl2 = cp.ascontiguousarray(self.curl2[order])
        self.ncount = cp.ascontiguousarray(self.ncount[order])
        self.acc = cp.ascontiguousarray(self.acc[order])
        self.dt_part = cp.ascontiguousarray(self.dt_part[order])
        self.ts_bin = cp.ascontiguousarray(self.ts_bin[order])
        if self._u_start is not None:
            self._u_start = cp.ascontiguousarray(self._u_start[order])
        if self.cfg.mhd:
            self.brho = cp.ascontiguousarray(self.brho[order])
            self.B = cp.ascontiguousarray(self.B[order])
            self.psi = cp.ascontiguousarray(self.psi[order])
            self.divB = cp.ascontiguousarray(self.divB[order])
            self.J = cp.ascontiguousarray(self.J[order])
            self.E_ni = cp.ascontiguousarray(self.E_ni[order])
            self.eta_tot = cp.ascontiguousarray(self.eta_tot[order])
            self.dudt_ni = cp.ascontiguousarray(self.dudt_ni[order])
            self.dbrhodt = cp.ascontiguousarray(self.dbrhodt[order])
            self.dpsidt = cp.ascontiguousarray(self.dpsidt[order])
            self.psi_tau = cp.ascontiguousarray(self.psi_tau[order])
            if self._brho_start is not None:
                self._brho_start = cp.ascontiguousarray(self._brho_start[order])
            if self._psi_start is not None:
                self._psi_start = cp.ascontiguousarray(self._psi_start[order])

    def _gmass(self):
        if self.cfg.ambient:
            return cp.where(self.ptype == 0, self.pmass, cp.float32(0.0))
        return self.pmass

    def _rebuild_tree(self):
        """Rebuild the octree to match current gas positions and reorder arrays."""
        if self.pos.shape[0] == 0:
            return
        soft = self.h * self.cfg.softening
        order, ps, ms, _ = self.tree.build(self.pos, self.pmass, soft)
        self._reorder(order)
        self.pos, self.pmass = ps, ms
        self.tree.update_h_and_soft(self.h, self.pmass, self.h * self.cfg.softening,
                                    gmass=self._gmass())

    def compute_forces(self, dt, active_mask=None):
        c = self.cfg
        n = int(self.pos.shape[0])
        if n == 0:
            if c.gravity and len(self.sinks):
                self.sinks.compute_gravity(self.pos, self.pmass, cp.empty(0, dtype=cp.float32))
                return self.sinks.timestep(cgrav=c.cgrav, cfl=c.cfl)
            return c.dt_max

        is_partial = active_mask is not None
        soft = self.h * c.softening
        order, ps, ms, _ = self.tree.build(self.pos, self.pmass, soft)
        self._reorder(order)
        self.pos, self.pmass = ps, ms
        if is_partial:
            active_mask = active_mask[order] & (self.ptype != 1)
            active_idx = cp.flatnonzero(active_mask).astype(cp.int32)
            if active_idx.shape[0] == 0:
                return c.dt_max
        elif c.ambient and self.step_count > 0:
            # Pinned outer boundary (ptype == 1) keeps fixed rho, h, B, T_amb
            active_mask = (self.ptype != 1)
            active_idx = cp.flatnonzero(active_mask).astype(cp.int32)
        else:
            active_idx = None

        hmax_val = (0.10 if c.ambient else 0.05) * self.box
        if active_idx is not None:
            compute_density(
                self.tree, self.pos, self.pmass, self.vel, self.h,
                ntgt=c.ntgt, cs=self.cs, hmin=c.h_min, hmax=hmax_val,
                active_idx=active_idx,
                out=(self.rho, self.h, self.omega, self.divv, self.curl2, self.ncount))
        else:
            self.rho, self.h, self.omega, self.divv, self.curl2, self.ncount = compute_density(
                self.tree, self.pos, self.pmass, self.vel, self.h,
                ntgt=c.ntgt, cs=self.cs, hmin=c.h_min, hmax=hmax_val)
        soft = self.h * c.softening
        gmass = self._gmass()
        self.tree.update_h_and_soft(self.h, self.pmass, soft, gmass=gmass)

        if is_partial:
            self.acc[active_idx] = 0.0
            acc = self.acc
        else:
            acc = cp.zeros((n, 3), dtype=cp.float32)

        if not is_partial:
            if c.hii_feedback and len(self.sinks):
                self.x_hii = FB.compute_hii_ionization(self.pos, self.pmass, self.rho, self.sinks)
            else:
                self.x_hii.fill(0.0)

        if c.eos == "thermo":
            if not is_partial:
                t_bg = cp.full_like(self.rho, c.temperature)
                if c.rad_feedback and len(self.sinks):
                    self.t_dust = FB.apply_radiative_feedback(
                        self.pos, self.rho, soft, t_bg, self.sinks,
                        acc=acc, do_pressure=c.rad_pressure, return_tdust=True)
                else:
                    self.t_dust = t_bg
            elif c.rad_feedback and c.rad_pressure and len(self.sinks):
                # Add radiation pressure on active particles using current dust temp
                acc_rad = cp.zeros((int(active_idx.shape[0]), 3), dtype=cp.float32)
                FB.apply_radiative_feedback(
                    cp.ascontiguousarray(self.pos[active_idx]),
                    cp.ascontiguousarray(self.rho[active_idx]),
                    cp.ascontiguousarray(soft[active_idx]),
                    cp.full(int(active_idx.shape[0]), c.temperature, dtype=cp.float32),
                    self.sinks, acc=acc_rad, do_pressure=True, return_tdust=True)
                acc[active_idx] += acc_rad
            self.temp, press, csnd = TH.state_from_u(
                self.rho, self.u, x_hii=self.x_hii if c.hii_feedback else None)
        elif c.eos == "isothermal":
            temp_base = cp.where(self.ptype == 0, cp.float32(c.temperature), cp.float32(self.t_amb)) if c.ambient else cp.full_like(self.rho, c.temperature)
            if c.rad_feedback and len(self.sinks) and not is_partial:
                self.temp = FB.apply_radiative_feedback(
                    self.pos, self.rho, soft, temp_base, self.sinks,
                    acc=acc, do_pressure=c.rad_pressure)
                cs2_iso = EOS.cs2_of_T_cupy(self.temp)
                press = self.rho * cs2_iso
                csnd = cp.sqrt(cs2_iso)
            else:
                self.temp = temp_base
                cs2_iso = EOS.cs2_of_T_cupy(self.temp) if c.ambient else cp.full_like(self.rho, self.cs ** 2)
                press = self.rho * cs2_iso
                csnd = cp.sqrt(cs2_iso)
        elif c.eos == "barotropic":
            temp_base = EOS.T_of_rho_cupy(self.rho, T0_val=c.temperature)
            if c.ambient:
                temp_base = cp.where(self.ptype == 0, temp_base, cp.float32(self.t_amb))
            if c.rad_feedback and len(self.sinks) and not is_partial:
                self.temp = FB.apply_radiative_feedback(
                    self.pos, self.rho, soft, temp_base, self.sinks,
                    acc=acc, do_pressure=c.rad_pressure)
            else:
                self.temp = temp_base
            cs2_iso = EOS.cs2_of_T_cupy(self.temp)
            press = self.rho * cs2_iso
            csnd = cp.sqrt(EOS.gamma_eff_cupy(self.rho) * cs2_iso)
        else:
            press = (c.gamma - 1.0) * self.rho * cp.maximum(self.u, 1e-12)
            csnd = cp.sqrt(cp.maximum(c.gamma * press / cp.maximum(self.rho, 1e-30), 1e-12))
            self.temp = cp.maximum(press / cp.maximum(self.rho, 1e-30), 1e-12) * (
                (U.PCMYR_TO_CMS ** 2) * U.MU_MOL * U.M_H / U.K_B)
        # Apply H II thermal pressure boost for non-thermo EOS modes too
        if c.eos != "thermo" and c.hii_feedback and len(self.sinks) and float(self.x_hii.max()) > 0.0:
            x = self.x_hii
            t_ion = (1.0 - x) * self.temp + x * cp.float32(TH.T_HII)
            inv_mu = (1.0 - x) / cp.float32(U.MU_MOL) + x / cp.float32(TH.MU_ION)
            cs2_hii = cp.float32(TH._KB_OVER_MH_CODE) * t_ion * inv_mu
            self.temp = t_ion
            press = self.rho * cs2_hii
            csnd = cp.sqrt(cp.maximum(cs2_hii, 1e-12))
        self.csnd = csnd
        if c.p_ext != 0.0:
            press = press - cp.float32(c.p_ext)
        self.press = press

        dt_cfl = cp.full(n, 1e30, dtype=cp.float32) if is_partial else cp.empty(n, dtype=cp.float32)
        if c.mhd:
            if not c.ambient:
                mhd_ok = (self.ncount >= 12) & (self.rho > cp.float32(self.rho_mhd_floor))
                self.psi = cp.where(mhd_ok, self.psi, cp.float32(0.0))
            else:
                self.psi = cp.where(self.ptype != 1, self.psi, cp.float32(0.0))
            if active_idx is not None:
                self.B[active_idx] = self.brho[active_idx] * self.rho[active_idx, None]
            else:
                self.B = cp.ascontiguousarray(self.brho * self.rho[:, None])
            if c.ambient:
                # Pinned boundary shell keeps exact fixed B0 = (0, 0, b0_code)
                pin = (self.ptype == 1)
                self.B[pin, 0] = 0.0
                self.B[pin, 1] = 0.0
                self.B[pin, 2] = cp.float32(self.b0_code)
            MHD.compute_mhd_derivs(
                self.tree, self.pos, self.pmass, self.h, self.rho, self.omega,
                self.B, self.temp, ncount=self.ncount, csnd=csnd,
                x_hii=self.x_hii if c.hii_feedback else None,
                nimhd=c.nimhd, do_hall=c.hall,
                eta_ad_override=c.eta_ad_override,
                eta_ohm_override=c.eta_ohm_override,
                eta_hall_override=c.eta_hall_override,
                rho_floor=self.rho_mhd_floor, active_idx=active_idx,
                out=(self.divB, self.J, self.E_ni, self.eta_tot, self.dudt_ni))
            MHD.mhd_forces(
                self.tree, self.pos, self.vel, self.pmass, self.h, self.rho,
                self.omega, press, csnd, self.divv, self.curl2,
                self.B, self.psi, self.divB, self.E_ni, self.eta_tot,
                self.dudt_ni, acc, ncount=self.ncount, active_idx=active_idx,
                out=(dt_cfl, self.dudt, self.dbrhodt, self.dpsidt, self.psi_tau),
                alpha=c.alpha_av, beta=c.beta_av,
                alpha_B=c.alpha_B, sigma_c=c.sigma_c, sigma_damp=c.sigma_damp,
                cfl=c.cfl, pmag_ext=self.pmag_ext,
                rho_floor=self.rho_mhd_floor, nimhd=c.nimhd)
        else:
            sph_forces(
                self.tree, self.pos, self.vel, self.pmass, self.h, self.rho,
                self.omega, press, csnd, self.divv, self.curl2, acc,
                dudt=self.dudt, dt_out=dt_cfl, active_idx=active_idx,
                alpha=c.alpha_av, beta=c.beta_av, cfl=c.cfl)

        # ---- gravity (cloud self-gravity + sinks; ambient is non-gravitating)
        cloud_mask = (self.ptype == 0) if c.ambient else None
        if active_idx is not None:
            act_cloud = active_idx[self.ptype[active_idx] == 0] if c.ambient else active_idx
        else:
            act_cloud = cp.flatnonzero(cloud_mask).astype(cp.int32) if c.ambient else None

        mtot_cloud = float(gmass.sum())
        if c.gravity:
            ag = cp.zeros((n, 3), dtype=cp.float32)
            self.tree.accel(self.pos, gmass, soft, out=ag,
                            active_idx=act_cloud, use_gmass=c.ambient)
            if not is_partial and mtot_cloud > 0.0:
                if c.ambient:
                    net_ag = (gmass[:, None] * ag).sum(axis=0) / mtot_cloud
                    ag[cloud_mask] -= net_ag
                else:
                    ag -= (gmass[:, None] * ag).sum(axis=0) / mtot_cloud
            if act_cloud is not None:
                acc[act_cloud] += ag[act_cloud]
            else:
                acc += ag
            if len(self.sinks):
                if act_cloud is not None:
                    if act_cloud.shape[0] > 0:
                        ag_s = cp.zeros((int(act_cloud.shape[0]), 3), dtype=cp.float32)
                        self.sinks.gravity_on_gas(
                            cp.ascontiguousarray(self.pos[act_cloud]),
                            cp.ascontiguousarray(soft[act_cloud]), ag_s)
                        acc[act_cloud] += ag_s
                else:
                    acc = self.sinks.gravity_on_gas(self.pos, soft, acc)
                self.sinks.compute_gravity(self.pos, gmass, soft)
        elif len(self.sinks):
            self.sinks.acc = np.zeros((len(self.sinks), 3), dtype=np.float32)

        # ---- turbulence driving (cloud particles only) -----------------
        if self.drive is not None:
            amp = getattr(self, "_drive_amp", 1.0)
            if act_cloud is not None:
                if act_cloud.shape[0] > 0:
                    f = cp.zeros((int(act_cloud.shape[0]), 3), dtype=cp.float32)
                    self.drive.accel(cp.ascontiguousarray(self.pos[act_cloud]), f, amplitude=amp)
                    if not is_partial:
                        f -= f.mean(axis=0)
                    acc[act_cloud] += f
            else:
                f = cp.zeros_like(acc)
                self.drive.accel(self.pos, f, amplitude=amp)
                f -= (self.pmass[:, None] * f).sum(axis=0) / max(mtot_cloud, 1e-30)
                acc += f

        if c.ambient:
            pin = (self.ptype == 1)
            acc[pin] = 0.0
            self.dudt[pin] = 0.0
            if c.mhd:
                self.dbrhodt[pin] = 0.0
                self.dpsidt[pin] = 0.0
        self.acc = acc

        # ---- per-particle & global time step ---------------------------
        if active_idx is not None:
            amag_a = cp.sqrt((acc[active_idx] ** 2).sum(axis=1)) + 1e-12
            dt_acc_a = c.cgrav * cp.sqrt(cp.maximum(self.h[active_idx], 1e-8) / amag_a)
            dt_a = cp.minimum(dt_cfl[active_idx], dt_acc_a)
            self.dt_part[active_idx] = dt_a
            if is_partial:
                return float(dt_a.min()) if dt_a.shape[0] > 0 else c.dt_max
        else:
            amag = cp.sqrt((acc ** 2).sum(axis=1)) + 1e-12
            dt_acc = c.cgrav * cp.sqrt(cp.maximum(self.h, 1e-8) / amag)
            self.dt_part = cp.minimum(dt_cfl, dt_acc)

        good = (self.ptype != 1)
        if c.mhd and not c.ambient:
            good = good & (self.ncount >= 12) & (self.rho > cp.float32(self.rho_mhd_floor))
        elif not c.ambient:
            good = good & (self.ncount >= 8)
        dt_all = cp.where(good, self.dt_part, cp.float32(1e30)) if bool(good.any()) else self.dt_part
        dt_gas = float(dt_all.min())
        if c.gravity and len(self.sinks):
            dt_sink = self.sinks.timestep(cgrav=c.cgrav, cfl=c.cfl)
            return min(dt_gas, dt_sink)
        return dt_gas

    # ------------------------------------------------------------------
    def do_sinks(self):
        c = self.cfg
        if len(self.sinks) >= 4000 or self.pos.shape[0] == 0:
            return False
        flag = self.sinks.local_maxima(self.tree, self.pos, self.rho, self.h)
        cand = self.sinks.candidates(
            self.rho, self.h, flag, self.csnd, c.h_min,
            divv=self.divv if c.sink_bound else None)
        if c.ambient and cand.shape[0] > 0:
            cand = cand[self.ptype[cand] == 0]
        if cand.shape[0] == 0:
            return False
        # drop candidates that overlap an existing sink
        keep = []
        if len(self.sinks):
            cpos = cp.asnumpy(self.pos[cand])
            for k, p in enumerate(cpos):
                d = np.linalg.norm(self.sinks.pos - p, axis=1)
                if np.all(d > self.sinks.racc * 1.0):
                    keep.append(k)
        else:
            keep = list(range(int(cand.shape[0])))
        if not keep:
            return False
        cand = cand[cp.asarray(np.array(keep, dtype=np.int32))]
        if c.sink_bound:
            bound, mvol = self.sinks.bound_test(
                self.tree, self.pos, self.vel, self.pmass,
                self.h, self.rho, self.csnd, cand)
            bidx = np.flatnonzero(bound)
        else:
            bidx = np.arange(int(cand.shape[0]))
            mvol = np.full(len(bidx), c.ntgt * (c.racc_factor / 2.0) ** 3
                           * float(cp.median(self.pmass)))
        if len(bidx) == 0:
            return False
        acc_idx = cand[cp.asarray(bidx.astype(np.int32))]

        # densest first, at most 25 new sinks per step, with mutual exclusion
        # so two particles inside the same dense core cannot both spawn sinks
        rho_c = cp.asnumpy(self.rho[acc_idx])
        order = np.argsort(-rho_c)
        cand_idx_h = cp.asnumpy(acc_idx)
        pos_h = cp.asnumpy(self.pos)
        h_h = cp.asnumpy(self.h)
        chosen_list = []
        chosen_pos = []
        chosen_racc = []
        for o in order:
            ci = int(cand_idx_h[o])
            pi = pos_h[ci]
            ri = float(c.racc_factor * h_h[ci])
            if chosen_pos:
                dists = np.linalg.norm(np.asarray(chosen_pos) - pi, axis=1)
                if np.any(dists <= np.maximum(np.asarray(chosen_racc), ri)):
                    continue
            chosen_list.append(ci)
            chosen_pos.append(pi)
            chosen_racc.append(ri)
            if len(chosen_list) >= 25:
                break
        if not chosen_list:
            return False
        chosen = np.asarray(chosen_list, dtype=np.int32)

        vel_h = cp.asnumpy(self.vel)
        m_h = cp.asnumpy(self.pmass)
        cs2_h = cp.asnumpy(self.csnd) ** 2
        p = pos_h[chosen]; v = vel_h[chosen]
        m = m_h[chosen]; hh = h_h[chosen]
        racc = (c.racc_factor * hh).astype(np.float32)

        self.sinks.spawn(p, v, m, racc, hh, self.t, list(range(len(chosen))))
        self.n_formed += len(chosen)

        dead = cp.zeros(self.pos.shape[0], dtype=bool)
        dead[cp.asarray(chosen)] = True
        claimed_gas = cp.asnumpy(dead).copy()

        first_new = len(self.sinks) - len(chosen)
        reject = []
        for k in range(len(chosen)):
            si = first_new + k
            nb = self.sinks.seed_from_core(pos_h, vel_h, m_h, si, cs2_h,
                                           available=~claimed_gas)
            if nb is not None and self.sinks.mass[si] >= c.sink_min_mass:
                dead[cp.asarray(nb)] = True
                claimed_gas[nb] = True
                self.sinks.tracker.seed(si, self.sinks.mass[si])
            else:
                reject.append(si)
        if reject:
            self.sinks.drop(reject)
            self.n_formed -= len(reject)
            bad = cp.asarray([int(chosen[k]) for k in range(len(chosen))
                              if first_new + k in set(reject)])
            dead[bad] = False
        n_kept = len(chosen) - len(reject)
        if n_kept > 0:
            self._compact(~dead)
            if self.verbose:
                print(f"  [sink] +{n_kept} at t={self.t:.3f} Myr  (total {len(self.sinks)})")
            return True
        return False

    def _compact(self, alive):
        self.pos = cp.ascontiguousarray(self.pos[alive])
        self.vel = cp.ascontiguousarray(self.vel[alive])
        self.pmass = cp.ascontiguousarray(self.pmass[alive])
        self.ptype = cp.ascontiguousarray(self.ptype[alive])
        self.h = cp.ascontiguousarray(self.h[alive])
        self.rho = cp.ascontiguousarray(self.rho[alive])
        self.omega = cp.ascontiguousarray(self.omega[alive])
        self.u = cp.ascontiguousarray(self.u[alive])
        self.dudt = cp.ascontiguousarray(self.dudt[alive])
        self.temp = cp.ascontiguousarray(self.temp[alive])
        self.t_dust = cp.ascontiguousarray(self.t_dust[alive])
        self.x_hii = cp.ascontiguousarray(self.x_hii[alive])
        self.csnd = cp.ascontiguousarray(self.csnd[alive])
        self.press = cp.ascontiguousarray(self.press[alive])
        self.divv = cp.ascontiguousarray(self.divv[alive])
        self.curl2 = cp.ascontiguousarray(self.curl2[alive])
        self.ncount = cp.ascontiguousarray(self.ncount[alive])
        self.acc = cp.ascontiguousarray(self.acc[alive])
        self.dt_part = cp.ascontiguousarray(self.dt_part[alive])
        self.ts_bin = cp.ascontiguousarray(self.ts_bin[alive])
        if self.cfg.mhd:
            self.brho = cp.ascontiguousarray(self.brho[alive])
            self.B = cp.ascontiguousarray(self.B[alive])
            self.psi = cp.ascontiguousarray(self.psi[alive])
            self.divB = cp.ascontiguousarray(self.divB[alive])
            self.J = cp.ascontiguousarray(self.J[alive])
            self.E_ni = cp.ascontiguousarray(self.E_ni[alive])
            self.eta_tot = cp.ascontiguousarray(self.eta_tot[alive])
            self.dudt_ni = cp.ascontiguousarray(self.dudt_ni[alive])
            self.dbrhodt = cp.ascontiguousarray(self.dbrhodt[alive])
            self.dpsidt = cp.ascontiguousarray(self.dpsidt[alive])
            self.psi_tau = cp.ascontiguousarray(self.psi_tau[alive])

    # ------------------------------------------------------------------
    def _half_kick_bins(self, act_mask, dt_top, b_max, update_B=False):
        """Apply KDK half-kick to all active particles using their per-bin dt_i."""
        c = self.cfg
        if not bool(act_mask.any()):
            return
        idx = cp.flatnonzero(act_mask).astype(cp.int32)
        dt_vec = cp.float32(dt_top) / cp.ldexp(cp.ones(int(idx.shape[0]), dtype=cp.float32),
                                               self.ts_bin[idx])
        half_dt = 0.5 * dt_vec
        self.vel[idx] += half_dt[:, None] * self.acc[idx]
        if c.eos == "adiabatic":
            self.u[idx] = cp.maximum(self.u[idx] + half_dt * self.dudt[idx], 1e-12)
        elif c.eos == "thermo":
            # Implicit cooling/heating per active bin (at most max_ts_bins launches)
            for b in range(b_max + 1):
                bm = act_mask & (self.ts_bin == b)
                if not bool(bm.any()):
                    continue
                b_idx = cp.flatnonzero(bm).astype(cp.int32)
                dt_b = 0.5 * (dt_top / float(1 << b))
                TH.implicit_step(
                    self.rho, self.u, self.dudt, self.t_dust, dt_b,
                    x_hii=self.x_hii if c.hii_feedback else None,
                    ptype=self.ptype if c.ambient else None,
                    t_amb=self.t_amb, rho_amb=self.rho_amb,
                    active_idx=b_idx, out=(self.u, self.temp, self.press, self.csnd))
        if c.mhd:
            self.brho[idx] += half_dt[:, None] * self.dbrhodt[idx]
            self.psi[idx] = (self.psi[idx] * cp.exp(-half_dt / cp.maximum(self.psi_tau[idx], 1e-12))
                             + half_dt * self.dpsidt[idx])
            if update_B:
                self.B[idx] = self.brho[idx] * self.rho[idx, None]

    def _finish_sinks_and_drive(self, dt):
        c = self.cfg
        if self.drive is not None and self.pos.shape[0] > 0:
            cm = (self.ptype == 0) if c.ambient else cp.ones(self.pos.shape[0], dtype=bool)
            mc = float(self.pmass[cm].sum())
            if mc > 0.0:
                vrms = float(cp.sqrt((self.pmass[cm, None] * self.vel[cm] ** 2).sum() / mc))
                target = c.mach * self.cs
                amp = getattr(self, "_drive_amp", 1.0)
                amp *= (target / max(vrms, 1e-6)) ** 0.25
                self._drive_amp = float(np.clip(amp, 0.05, 200.0))
            self.drive.advance(dt, T=self.Tcorr)

        # ---- sink formation, accretion, merging, protostellar evolution -
        did_sink_change = False
        if self.step_count % 5 == 0:
            if self.do_sinks():
                did_sink_change = True
        if len(self.sinks):
            if self.pos.shape[0] > 0:
                self._rebuild_tree()
                flag_dead = cp.zeros(self.pos.shape[0], dtype=bool)
                nabs, dmg = self.sinks.accrete(self.tree, self.pos, self.vel,
                                               self.pmass, self.csnd, flag_dead)
                if nabs:
                    self.n_absorbed += nabs
                    self._compact(~flag_dead)
                    did_sink_change = True
                if c.outflows and self.pos.shape[0] > 0 and np.any(dmg > 0.0):
                    if nabs:
                        self._rebuild_tree()
                        nabs = 0
                    FB.apply_outflows(self.tree, self.pos, self.pmass, self.vel,
                                      self.sinks, dmg, f_kep=c.outflow_fkep)
                if c.winds and self.pos.shape[0] > 0:
                    if nabs:
                        self._rebuild_tree()
                    FB.apply_stellar_winds(self.tree, self.pos, self.pmass,
                                           self.vel, self.sinks, dt)
            self.sinks.merge()
        if len(self.sinks) and self.sinks.tracker is not None:
            self.sinks.tracker.evolve(dt, self.sinks.mass)
        return did_sink_change

    def step_block(self):
        """Synchronized power-of-two KDK hierarchical block timestep (GADGET-2 / PHANTOM)."""
        c = self.cfg
        t0 = _time.time()
        n = int(self.pos.shape[0])
        free = (self.ptype != 1)
        good = free
        if c.mhd and not c.ambient:
            good = good & (self.ncount >= 12) & (self.rho > cp.float32(self.rho_mhd_floor))
        elif not c.ambient:
            good = good & (self.ncount >= 8)

        dt_valid = self.dt_part[good] if bool(good.any()) else self.dt_part
        dt_min_gas = float(dt_valid.min())
        dt_p80 = float(cp.percentile(dt_valid, 80))
        dt_sink = self.sinks.timestep(cgrav=c.cgrav, cfl=c.cfl) if (c.gravity and len(self.sinks)) else c.dt_max
        dt_min_all = max(min(dt_min_gas, dt_sink), c.dt_min)

        target_top = min(c.dt_max, dt_p80)
        rem = max(c.t_end - self.t, c.dt_min)
        if target_top > rem:
            target_top = rem
        ratio = max(1.0, target_top / max(dt_min_all, c.dt_min))
        b_max = min(max(c.max_ts_bins - 1, 0), max(0, int(np.floor(np.log2(ratio)))))
        M = 1 << b_max
        dt_base = min(dt_min_all, target_top / M)
        dt_top = dt_base * M

        # Assign power-of-two bin b_i in [0, b_max] such that dt_top / 2^b_i <= dt_part[i]
        ratio_i = cp.maximum(cp.float32(dt_top) / cp.maximum(self.dt_part, cp.float32(dt_base)), cp.float32(1.0))
        bins = cp.clip(cp.ceil(cp.log2(ratio_i)).astype(cp.int32), 0, b_max)
        bins = cp.where(free, bins, cp.int32(-1))
        if b_max > 0:
            # Saitoh & Makino (2009) factor-of-2 neighbour timestep limiter
            bins = smooth_timestep_bins(self.tree, self.pos, self.h, bins)
            bins = cp.where(free, cp.clip(bins, 0, b_max), cp.int32(-1))
        self.ts_bin = bins

        # Initial opening half-kick: all free particles start a step at tick=0
        act_mask = free.copy()
        for tick in range(M):
            self._half_kick_bins(act_mask, dt_top, b_max, update_B=False)
            if len(self.sinks):
                self.sinks.vel += (0.5 * dt_base) * self.sinks.acc

            # Drift all free particles & sinks by dt_base to synchronized time
            free_now = (self.ptype != 1)
            self.pos[free_now] += cp.float32(dt_base) * self.vel[free_now]
            if c.ambient:
                # Smooth non-reflecting sponge layer near R_bound: gently damps
                # outward radial velocity without teleporting/piling up particles.
                r_mag = cp.sqrt((self.pos ** 2).sum(axis=1))
                r_sp0 = cp.float32(0.90 * self.r_bound)
                in_sp = free_now & (r_mag > r_sp0)
                if bool(in_sp.any()):
                    sp_idx = cp.flatnonzero(in_sp)
                    p_sp = self.pos[sp_idx]
                    rm = cp.maximum(r_mag[sp_idx], cp.float32(1e-12))
                    rhat = p_sp / rm[:, None]
                    frac = cp.clip((rm - r_sp0) / cp.float32(0.10 * self.r_bound), 0.0, 2.0)
                    vr = (self.vel[sp_idx] * rhat).sum(axis=1)
                    out_v = cp.maximum(vr, cp.float32(0.0))
                    # Smooth exponential damping of outward radial motion
                    damp = cp.float32(1.0) - cp.exp(-cp.float32(dt_base) * (cp.float32(20.0) * frac * frac))
                    self.vel[sp_idx] -= (damp * out_v)[:, None] * rhat
                    # Hard outer safety only beyond 0.99 * r_env (never reached in practice)
                    far = rm > cp.float32(0.98 * self.r_env)
                    if bool(far.any()):
                        f_idx = sp_idx[far]
                        self.vel[f_idx] *= cp.float32(0.5)
            if len(self.sinks):
                self.sinks.pos += (dt_base) * self.sinks.vel

            tick_next = tick + 1
            if tick_next == M:
                # Full synchronization at end of macro-step
                self.compute_forces(dt_top, active_mask=None)
                act_mask = (self.ptype != 1)
            else:
                stride = cp.left_shift(cp.ones_like(self.ts_bin), cp.maximum(b_max - self.ts_bin, 0))
                act_mask = (self.ptype != 1) & ((tick_next & (stride - 1)) == 0)
                if bool(act_mask.any()):
                    self.compute_forces(dt_base, active_mask=act_mask)
                    # Note: compute_forces Morton-reordered arrays -> recompute act_mask
                    stride = cp.left_shift(cp.ones_like(self.ts_bin), cp.maximum(b_max - self.ts_bin, 0))
                    act_mask = (self.ptype != 1) & ((tick_next & (stride - 1)) == 0)

            # Closing half-kick for particles that finished their step at tick_next
            self._half_kick_bins(act_mask, dt_top, b_max, update_B=True)
            if len(self.sinks):
                self.sinks.vel += (0.5 * dt_base) * self.sinks.acc

            # Dynamic mid-step shock promotion: if an active particle's new dt_part
            # dropped below half its bin's dt, promote it to b_max immediately.
            if tick_next < M and bool(act_mask.any()):
                idx_a = cp.flatnonzero(act_mask)
                dt_i = cp.float32(dt_top) / cp.ldexp(cp.ones(int(idx_a.shape[0]), dtype=cp.float32),
                                                     self.ts_bin[idx_a])
                need_promo = (self.dt_part[idx_a] < 0.5 * dt_i) & (self.ts_bin[idx_a] < b_max)
                if bool(need_promo.any()):
                    self.ts_bin[idx_a[need_promo]] = b_max

        self._last_bmax = b_max
        did_sink_change = self._finish_sinks_and_drive(dt_top)
        if did_sink_change and self.pos.shape[0] > 0:
            # Refresh synchronized forces after particles were absorbed into sinks
            self.compute_forces(dt_top, active_mask=None)

        self.t += dt_top
        self.step_count += 1
        self.dt = dt_top
        self.wall += _time.time() - t0
        self._record()
        return dt_top

    # ------------------------------------------------------------------
    def step(self):
        c = self.cfg
        if c.block_ts:
            return self.step_block()
        t0 = _time.time()
        dt = min(self.dt, c.dt_max)

        # ---- step rejection: snapshot ALL particle & sink arrays because
        # compute_forces() Morton-reorders the particle state.
        pos0 = self.pos.copy()
        vel0 = self.vel.copy()
        pmass0 = self.pmass.copy()
        ptype0 = self.ptype.copy()
        h0 = self.h.copy()
        rho0 = self.rho.copy()
        omega0 = self.omega.copy()
        u0 = self.u.copy()
        dudt0 = self.dudt.copy()
        temp0 = self.temp.copy()
        tdust0 = self.t_dust.copy()
        xhii0 = self.x_hii.copy()
        csnd0 = self.csnd.copy()
        spos0 = self.sinks.pos.copy()
        svel0 = self.sinks.vel.copy()
        if c.mhd:
            brho0 = self.brho.copy()
            psi0 = self.psi.copy()
            dbrhodt0 = self.dbrhodt.copy()
            dpsidt0 = self.dpsidt.copy()
            psi_tau0 = self.psi_tau.copy()

        for attempt in range(6):
            self.pos = pos0 + (0.5 * dt) * vel0
            if len(self.sinks):
                self.sinks.pos = spos0 + (0.5 * dt) * svel0
            if c.eos == "adiabatic":
                self._u_start = u0.copy()
                self.u = cp.maximum(u0 + (0.5 * dt) * dudt0, 1e-12)
            elif c.eos == "thermo":
                self._u_start = u0.copy()
                self.u, _, _, _ = TH.implicit_step(
                    rho0, u0, dudt0, tdust0, 0.5 * dt,
                    x_hii=xhii0 if c.hii_feedback else None,
                    ptype=ptype0 if c.ambient else None,
                    t_amb=self.t_amb, rho_amb=self.rho_amb)
            else:
                self._u_start = None
            if c.mhd:
                self._brho_start = brho0.copy()
                self._psi_start = psi0.copy()
                self.brho = brho0 + (0.5 * dt) * dbrhodt0
                self.psi = psi0 * cp.exp(-0.5 * dt / cp.maximum(psi_tau0, 1e-12)) + (0.5 * dt) * dpsidt0
            else:
                self._brho_start = None
                self._psi_start = None
            dt_new = self.compute_forces(dt)
            if dt_new < 0.65 * dt and attempt < 5:
                self.pos = pos0.copy()
                self.vel = vel0.copy()
                self.pmass = pmass0.copy()
                self.ptype = ptype0.copy()
                self.h = h0.copy()
                self.rho = rho0.copy()
                self.omega = omega0.copy()
                self.u = u0.copy()
                self.dudt = dudt0.copy()
                self.temp = temp0.copy()
                self.t_dust = tdust0.copy()
                self.x_hii = xhii0.copy()
                self.csnd = csnd0.copy()
                self.sinks.pos = spos0.copy()
                self.sinks.vel = svel0.copy()
                self._u_start = None
                if c.mhd:
                    self.brho = brho0.copy()
                    self.psi = psi0.copy()
                    self.dbrhodt = dbrhodt0.copy()
                    self.dpsidt = dpsidt0.copy()
                    self.psi_tau = psi_tau0.copy()
                    self._brho_start = None
                    self._psi_start = None
                dt = max(dt_new, c.dt_min)
                continue
            break

        # servo the driving amplitude to the target Mach number
        if self.drive is not None and self.pos.shape[0] > 0:
            vrms = float(cp.sqrt((self.pmass[:, None] * self.vel ** 2).sum() / self.pmass.sum()))
            target = c.mach * self.cs
            amp = getattr(self, "_drive_amp", 1.0)
            amp *= (target / max(vrms, 1e-6)) ** 0.25
            self._drive_amp = float(np.clip(amp, 0.05, 200.0))
            self.drive.advance(dt, T=self.Tcorr)

        # ---- kick (gas + sinks + adiabatic u + MHD B/rho & psi) --------
        self.vel += dt * self.acc
        if len(self.sinks):
            self.sinks.vel += dt * self.sinks.acc
        if c.eos == "adiabatic" and self._u_start is not None:
            self.u = cp.maximum(self._u_start + dt * self.dudt, 1e-12)
            self._u_start = None
        elif c.eos == "thermo" and self._u_start is not None:
            self.u, self.temp, self.press, self.csnd = TH.implicit_step(
                self.rho, self._u_start, self.dudt, self.t_dust, dt,
                x_hii=self.x_hii if c.hii_feedback else None,
                ptype=self.ptype if c.ambient else None,
                t_amb=self.t_amb, rho_amb=self.rho_amb)
            self._u_start = None
        if c.mhd and self._brho_start is not None:
            self.brho = self._brho_start + dt * self.dbrhodt
            self.B = cp.ascontiguousarray(self.brho * self.rho[:, None])
            # Exact exponential damping of psi over full step dt
            self.psi = (self._psi_start * cp.exp(-dt / cp.maximum(self.psi_tau, 1e-12))
                        + dt * self.dpsidt)
            self._brho_start = None
            self._psi_start = None

        # ---- second half-drift (gas + sinks) ---------------------------
        self.pos += 0.5 * dt * self.vel
        if len(self.sinks):
            self.sinks.pos += 0.5 * dt * self.sinks.vel

        # ---- sink formation, accretion, merging, protostellar evolution -
        if self.step_count % 5 == 0:
            self.do_sinks()
        if len(self.sinks):
            # Always rebuild the octree before accretion so COMs and particle
            # indices match the drifted / compacted gas arrays exactly.
            if self.pos.shape[0] > 0:
                self._rebuild_tree()
                flag_dead = cp.zeros(self.pos.shape[0], dtype=bool)
                nabs, dmg = self.sinks.accrete(self.tree, self.pos, self.vel,
                                               self.pmass, self.csnd, flag_dead)
                if nabs:
                    self.n_absorbed += nabs
                    self._compact(~flag_dead)
                if c.outflows and self.pos.shape[0] > 0 and np.any(dmg > 0.0):
                    if nabs:
                        self._rebuild_tree()
                        nabs = 0
                    FB.apply_outflows(self.tree, self.pos, self.pmass, self.vel,
                                      self.sinks, dmg, f_kep=c.outflow_fkep)
                if c.winds and self.pos.shape[0] > 0:
                    if nabs:
                        self._rebuild_tree()
                    FB.apply_stellar_winds(self.tree, self.pos, self.pmass,
                                           self.vel, self.sinks, dt)
            self.sinks.merge()
        if len(self.sinks) and self.sinks.tracker is not None:
            self.sinks.tracker.evolve(dt, self.sinks.mass)

        self.t += dt
        self.step_count += 1
        self.dt = max(min(dt_new, c.dt_max), c.dt_min)
        self.wall += _time.time() - t0
        self._record()
        return dt

    # ------------------------------------------------------------------
    def _record(self):
        n = self.pos.shape[0]
        if n == 0 and len(self.sinks) == 0:
            return
        cm = (self.ptype == 0) if (self.cfg.ambient and n) else None
        if cm is not None and bool(cm.any()):
            pm_c = self.pmass[cm]
            v_c = self.vel[cm]
            rho_c = self.rho[cm]
            n_c = int(cm.sum())
            m_gas = float(pm_c.sum())
            v2 = float((pm_c[:, None] * v_c ** 2).sum() / max(m_gas, 1e-12))
            rho_max = float(rho_c.max())
        else:
            n_c = n
            m_gas = float(self.pmass.sum()) if n else 0.0
            v2 = float((self.pmass[:, None] * self.vel ** 2).sum() / max(m_gas, 1e-12)) if n else 0.0
            rho_max = float(self.rho.max()) if n else 0.0
        m_sink = float(self.sinks.mass.sum()) if len(self.sinks) else 0.0
        rec = dict(t=self.t, step=self.step_count, n=n_c, n_total=n, m_gas=m_gas, m_sink=m_sink,
                   n_sink=len(self.sinks), vrms=np.sqrt(v2),
                   dt=self.dt, wall=self.wall,
                   rho_max=rho_max,
                   rho_mean=m_gas / ((4.0 / 3.0) * np.pi * self.cfg.radius ** 3))
        if self.cfg.mhd and n:
            if cm is not None and bool(cm.any()):
                B_c = self.B[cm]; h_c = self.h[cm]; divB_c = self.divB[cm]
            else:
                B_c = self.B; h_c = self.h; divB_c = self.divB
            bmag = cp.sqrt((B_c ** 2).sum(axis=1))
            rec["b_med_uG"] = float(cp.median(bmag)) * U.B_CODE_TO_UG
            rec["divb_med"] = float(cp.median(h_c * cp.abs(divB_c) / cp.maximum(bmag, 1e-12)))
        self.history.append(rec)
        if self.verbose and self.step_count % self.cfg.log_every == 0:
            extra = ""
            if self.cfg.mhd and n:
                extra = f"  B={rec['b_med_uG']:5.1f}uG  h|divB|/B={rec['divb_med']:.3f}"
            if self.cfg.block_ts:
                extra += f"  bins=1..{1 << getattr(self, '_last_bmax', 0)}"
            print(f"t={rec['t']:.4f} Myr  step={rec['step']:5d}  N={n_c:7d}  "
                  f"Mg={m_gas:7.1f}  Ms={m_sink:7.1f}  ns={rec['n_sink']:3d}  "
                  f"v={rec['vrms']:.3f} pc/Myr  dt={rec['dt']*1e3:.3f} kyr  "
                  f"wall={self.wall:6.1f}s{extra}")

    # ------------------------------------------------------------------
    def snapshot(self, tag=None):
        c = self.cfg
        os.makedirs(c.outdir, exist_ok=True)
        i = self.step_count if tag is None else tag
        path = os.path.join(c.outdir, f"snap_{int(i):05d}.npz")
        tmp = path + ".tmp"
        with open(tmp, "wb") as _fh:
            payload = dict(
                t=self.t,
                pos=cp.asnumpy(self.pos), vel=cp.asnumpy(self.vel),
                mass=cp.asnumpy(self.pmass), rho=cp.asnumpy(self.rho),
                h=cp.asnumpy(self.h), temp=cp.asnumpy(self.temp),
                spos=self.sinks.pos, svel=self.sinks.vel,
                smass=self.sinks.mass, sracc=self.sinks.racc,
                stbirth=np.array(self.sinks.tbirth, dtype=np.float32),
                sradius=self.sinks.tracker.radius.astype(np.float32),
                smdot=self.sinks.tracker.mdot.astype(np.float32),
            )
            if self.cfg.ambient:
                payload["ptype"] = cp.asnumpy(self.ptype)
            if self.cfg.mhd:
                payload["B"] = cp.asnumpy(self.B)
                payload["divB"] = cp.asnumpy(self.divB)
            if self.cfg.hii_feedback:
                payload["x_hii"] = cp.asnumpy(self.x_hii)
            np.savez_compressed(_fh, **payload)
        os.replace(tmp, path)
        return path

    def save_checkpoint(self, path):
        state = dict(t=self.t, step=self.step_count, dt=self.dt, wall=self.wall,
                     n_formed=self.n_formed, n_absorbed=self.n_absorbed,
                     pos=cp.asnumpy(self.pos), vel=cp.asnumpy(self.vel),
                     pmass=cp.asnumpy(self.pmass), ptype=cp.asnumpy(self.ptype),
                     h=cp.asnumpy(self.h),
                     rho=cp.asnumpy(self.rho), omega=cp.asnumpy(self.omega),
                     u=cp.asnumpy(self.u), dudt=cp.asnumpy(self.dudt),
                     temp=cp.asnumpy(self.temp),
                     t_dust=cp.asnumpy(self.t_dust),
                     x_hii=cp.asnumpy(self.x_hii),
                     b0_code=self.b0_code, pmag_ext=self.pmag_ext,
                     brho=cp.asnumpy(self.brho), B=cp.asnumpy(self.B),
                     psi=cp.asnumpy(self.psi), dbrhodt=cp.asnumpy(self.dbrhodt),
                     dpsidt=cp.asnumpy(self.dpsidt), psi_tau=cp.asnumpy(self.psi_tau),
                     spos=self.sinks.pos, svel=self.sinks.vel,
                     sacc=self.sinks.acc, sspin=self.sinks.spin,
                     smass=self.sinks.mass, sracc=self.sinks.racc,
                     ssoft=self.sinks.soft, stbirth=np.array(self.sinks.tbirth, np.float32),
                     sradius=self.sinks.tracker.radius,
                     smdot=self.sinks.tracker.mdot,
                     slastmass=self.sinks.tracker._last_mass,
                     history=np.array(self.history, dtype=object), cfg=self.cfg.to_dict())
        np.save(path, np.array([state], dtype=object), allow_pickle=True)

    def load_checkpoint(self, path):
        st = np.load(path, allow_pickle=True)[0]
        self.t = float(st["t"]); self.step_count = int(st["step"])
        self.dt = float(st["dt"]); self.wall = float(st["wall"])
        self.n_formed = int(st["n_formed"]); self.n_absorbed = int(st["n_absorbed"])
        self.pos = cp.asarray(st["pos"]); self.vel = cp.asarray(st["vel"])
        p_np = np.asarray(st["pos"], dtype=np.float64)
        c_box = 0.5 * (p_np.max(axis=0) + p_np.min(axis=0))
        self.box = float(np.max(p_np.max(axis=0) - p_np.min(axis=0))) * 1.4
        self.origin = c_box - 0.5 * self.box
        self.pmass = cp.asarray(st["pmass"]); self.h = cp.asarray(st["h"])
        self.ptype = cp.asarray(st.get("ptype", np.zeros(len(st["rho"]), dtype=np.int8)), dtype=cp.int8)
        self.rho = cp.asarray(st["rho"])
        self.omega = cp.asarray(st.get("omega", np.ones_like(st["rho"])))
        self.u = cp.asarray(st["u"])
        self.dudt = cp.asarray(st.get("dudt", np.zeros_like(st["u"])))
        self.temp = cp.asarray(st.get("temp", np.full_like(st["rho"], self.cfg.temperature)))
        self.t_dust = cp.asarray(st.get("t_dust", np.full_like(st["rho"], self.cfg.temperature)))
        self.x_hii = cp.asarray(st.get("x_hii", np.zeros_like(st["rho"])))
        self.b0_code = float(st.get("b0_code", 0.0))
        self.pmag_ext = float(st.get("pmag_ext", 0.0))
        self.brho = cp.asarray(st.get("brho", np.zeros_like(st["pos"])))
        self.B = cp.asarray(st.get("B", np.zeros_like(st["pos"])))
        self.psi = cp.asarray(st.get("psi", np.zeros_like(st["rho"])))
        self.divB = cp.zeros_like(self.rho)
        self.J = cp.zeros_like(self.pos)
        self.E_ni = cp.zeros_like(self.pos)
        self.eta_tot = cp.zeros_like(self.rho)
        self.dudt_ni = cp.zeros_like(self.rho)
        self.dbrhodt = cp.asarray(st.get("dbrhodt", np.zeros_like(st["pos"])))
        self.dpsidt = cp.asarray(st.get("dpsidt", np.zeros_like(st["rho"])))
        self.psi_tau = cp.asarray(st.get("psi_tau", np.full_like(st["rho"], 1e30)))
        self.csnd = cp.full_like(self.rho, self.cs)
        self.press = cp.zeros_like(self.rho)
        self.divv = cp.zeros_like(self.rho)
        self.curl2 = cp.zeros_like(self.rho)
        self.ncount = cp.zeros(self.rho.shape[0], dtype=cp.int32)
        self.acc = cp.zeros_like(self.pos)
        self.dt_part = cp.full_like(self.rho, self.dt)
        self.ts_bin = cp.zeros(self.rho.shape[0], dtype=cp.int32)
        self.sinks.pos = st["spos"]; self.sinks.vel = st["svel"]
        self.sinks.acc = st.get("sacc", np.zeros_like(st["spos"]))
        self.sinks.spin = st.get("sspin", np.zeros_like(st["spos"]))
        self.sinks.mass = st["smass"]; self.sinks.racc = st["sracc"]
        self.sinks.soft = st["ssoft"]
        self.sinks.mcore = st.get("smcore", st["smass"].copy())
        self.sinks.tbirth = list(st["stbirth"])
        ns = len(self.sinks.mass)
        self.sinks.tracker = type(self.sinks.tracker)(ns)
        if "sradius" in st:
            self.sinks.tracker.radius = np.asarray(st["sradius"], dtype=np.float64)
            self.sinks.tracker.mdot = np.asarray(st["smdot"], dtype=np.float64)
            self.sinks.tracker._last_mass = np.asarray(st.get("slastmass", st["smass"]), dtype=np.float64)
        self.history = list(st["history"])
        # Recompute synchronized forces on resume for block-timestep consistency
        self.compute_forces(0.0, active_mask=None)
