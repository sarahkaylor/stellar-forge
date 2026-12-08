# Stellar Forge — GPU star-formation simulation

A from-scratch, GPU-resident simulation of star formation from a turbulent
molecular cloud: self-gravity, SPH hydrodynamics, large-scale turbulence
driving, sink particles and volumetric rendering. Runs entirely on the local
RTX 5090 (CuPy + hand-written CUDA kernels, single precision).

```
sfx/
  units.py    code units (pc, Msun, Myr), Jeans/free-fall/virial formulae
  tree.py     20-bit Morton-keyed Barnes-Hut octree, GPU build + traversal
  sph.py      M4 cubic-spline SPH: direct-tree h-solve, density, forces
  mhd.py      3-D ideal + non-ideal SPMHD (Ohmic, Hall, ambipolar, psi/c_h cleaning)
  thermo.py   non-equilibrium ISM thermochemistry + optically-thick radiative cooling
  feedback.py protostellar radiative heating/pressure, bipolar jets, 48-ray H II, OB winds
  forcing.py  Ornstein-Uhlenbeck large-scale turbulence driving (FFT)
  sinks.py    Federrath+ (2010) bound sinks, N-body leapfrog, accretion, merging
  sim.py      drift-kick-drift integrator, CFL, diagnostics, checkpoints
  ic.py       lattices, Bonnor-Ebert spheres, turbulent velocity fields
  render.py   GPU splatting + volumetric ray-marching
run_cloud.py  production driver
make_frames.py  per-snapshot figures + movie
tests/        validation suite (see below)
```

## Physics

| ingredient | scheme | reference |
|---|---|---|
| Hydrodynamics | Variational grad-h SPH, M4 kernel, ~64 neighbours, Newton-Raphson h-solve | Springel & Hernquist 2002; Price 2012 |
| Magnetohydrodynamics | 3-D ideal + non-ideal SPMHD (Borve tensile correction, Tricco-Price-Bate 2016 $\psi/c_h$ cleaning & artificial resistivity, Ohmic + Hall + ambipolar diffusion) | Price et al. 2018; Tricco+ 2016; Wurster+ 2016 |
| Momentum & Energy | symmetric pair-walk (r < 2 max(h_i,h_j)), exact momentum & adiabatic energy conservation | Springel & Hernquist 2002; Price 2012 |
| Shocks | Monaghan (1992/1997) AV (linear + quadratic) with Balsara (1995) shear switch, α=1.0, β=2.0 | Monaghan 1992/1997; Balsara 1995 |
| Self-gravity | 20-bit Morton Barnes-Hut octree (up to 18 levels), θ=0.5, monopole | Barnes & Hut 1986 |
| Softening | Compact M4 cubic-spline kernel (Price & Monaghan 2007), ε=0.5 h | Price & Monaghan 2007 |
| Turbulence | Ornstein-Uhlenbeck (exact discrete update), P_ij(k)=ζδ+(1−2ζ)k_ik_j/k², k=1–3 | Eswaran & Pope 1988; Federrath+ 2008/2010 |
| Thermodynamics | Non-equilibrium ISM cooling/heating (CR + PE + CO/CII/OI + gas–dust + Rosseland trapping + H II), or barotropic / isothermal / adiabatic | Goldsmith 2001; Stamatellos+ 2007; Bate & Keto 2015 |
| Sinks | Federrath+ (2010) density + peak + converging-flow + Jeans-scale bound check, N-body leapfrog, spin tracking, merging | Bate+ 1995; Federrath+ 2010 |
| Radiative & H II feedback | Protostellar dust heating + IR dust radiation pressure + 48-ray anisotropic EUV Strömgren H II regions | Offner+ 2009; Dale+ 2012; Grudić+ 2021 |
| Outflows & Winds | Momentum-conserving bipolar protostellar jets ($\theta = 30^\circ$) + line-driven OB stellar winds ($M \ge 8\ M_\odot$) | Matzner & McKee 2000; Vink+ 2001; Federrath+ 2014 |
| Boundary & Time | Pressure-matched warm WNM ambient envelope ($\rho_0/\rho_{\mathrm{amb}}=30$, $T_{\mathrm{amb}}=300\ \mathrm{K}$) + pinned outer $\mathbf{B}_0$ shell; hierarchical power-of-two KDK block timesteps (up to $32\times$) with Saitoh–Makino (2009) limiter | Price & Bate 2007; Springel 2005; Saitoh & Makino 2009 |
| Units | pc, M☉, Myr | — |

## Validation against the literature

| test | measured | reference | status |
|---|---|---|---|
| Barnes-Hut force error (θ=0.5, 20-bit Morton) | 0.042 % median, 0.23 % at 99 % | θ=0.5 ≈ 0.1–1 % | ✅ |
| SPH momentum conservation & AV scaling | err = 4.45×10⁻⁹; density-invariance 6.23×10⁻⁷ | exact | ✅ |
| Adiabatic energy conservation | ΔE/E = 0.00 % | exact | ✅ |
| Sink N-body binary (1 orbit) & Newton-3 | ΔE/E = 2.0×10⁻⁶, Newton-3 = 3.8×10⁻⁷ | exact | ✅ |
| 3-D Alfvén wave ($\beta = 0.07$) | $v_{\mathrm{meas}} = 0.958\,v_A$ (−4.2 %) | $1.00\,v_A$ | ✅ |
| Tricco–Price–Bate (2016) $\psi/c_h$ cleaning | 6.9× RMS $h|\nabla\cdot\mathbf{B}|/|\mathbf{B}|$ reduction | — | ✅ |
| Non-ideal ambipolar diffusion & Hall effect | decay +3.2 %, $-dE_u/dE_{\mathrm{mag}} = 1.0000$; Hall $dB_z/dt$ corr 1.0000, Joule heat 0 | exact | ✅ |
| 48-ray Strömgren sphere & Spitzer D-type H II | $R_{\mathrm{meas}} = 0.5397$ vs $0.5397\ \mathrm{pc}$ (0.00 %); 3-D clump shadowing $x=0$ vs $1$ | Spitzer 1978 | ✅ |
| OB winds & bipolar jet momentum | linear momentum error 4.4×10⁻⁹ / 8.8×10⁻⁸ | exact | ✅ |
| Velocity power spectrum, solenoidal / compressive | $E(k) \propto k^{-2.05}$ / $k^{-2.00}$; $\sigma_\rho$ ratio 3.77 | −2.0; ~3 (Federrath+ 2010) | ✅ |
| **Star formation efficiency (3.0M full-physics GMC)** | **active $\varepsilon_{\mathrm{ff}} = 1.95\,\%/t_{\mathrm{ff}}$** ($t = 1.11\,t_{\mathrm{ff}}$, 44 protostars) | **1–3 % / $t_{\mathrm{ff}}$** (Krumholz & Tan 2007; Pokhrel+ 2021) | ✅ |

## Temperature, formation stage and fusion ignition

**Gas.** `--eos thermo` (default) evolves specific internal energy $u$ with
non-equilibrium ISM heating and cooling (`sfx/thermo.py`): cosmic-ray and
$A_V$-shielded photoelectric heating, C II / O I / H₂ / Lyα shock cooling,
Goldsmith (2001) CO molecular line cooling, gas–dust collisional coupling in
series with Stamatellos et al. (2007) Rosseland optical-depth trapping, and H II
photoionization heating to $10^4\ \mathrm{K}$ ($\mu = 0.62$). Legacy
`--eos barotropic`, `--eos isothermal`, and `--eos adiabatic` modes remain
available.

**Stars.** Each sink carries one extra state variable — its radius — evolved by
Kelvin-Helmholtz contraction (`sfx/stellar.py`):

    T_c = 1.1 G M mu_c m_H / (k_B R)          calibrated to the Sun: 1.577e7 K
    t_KH = G M^2 / (R L(M)),   dR/dt = -R / t_KH

with L(M) the main-sequence relation (M^3.5 above 1 Msun, M^2.5 below) and
contraction stopping at R_ZAMS(M). Ignition is defined as the core reaching
90 % of the ZAMS central temperature for that mass, plus a CNO branch
(T_c >= 1.8e7 K) for massive protostars that ignite while still accreting.

`python report.py runs/prod2` prints the gas state, a per-object table and the
census, and writes `sinks.csv`. The live viewer shows a gas-temperature panel
and a stellar-census panel (stage counts, hottest cores, and each object's
T_c / T_c,ZAMS as a progress bar toward ignition).

## Production run

`runs/amb_block_3m/` — 1000 M☉, R = 1.8 pc (Σ = 100 M☉ pc⁻²), T = 10 K,
Mach 6.4, ζ = 0.5, $\mu_\Phi = 2.0$ ($B_0 = 16.7\,\mu\mathrm{G}$),
**3,001,937 cloud particles** ($m_p = 3.33\times 10^{-4}\ M_\odot$,
$M_{\mathrm{res}} = 0.042\ M_\odot$) + 1,282,573 warm WNM ambient & pinned
outer boundary particles (`4.28M` total), full non-equilibrium ISM
thermochemistry, 3-term non-ideal SPMHD, and hierarchical GPU block timesteps.

Result at $t = 1.400\ \mathrm{Myr}$ ($1.11\,t_{\mathrm{ff}}$): **44 protostars &
brown dwarfs (`0.013–0.86 M☉`, mean `0.15 M☉`), `6.47 M☉` total, active
$\varepsilon_{\mathrm{ff}} = 1.95\,\%/t_{\mathrm{ff}}$**, median
$h|\nabla\cdot\mathbf{B}|/|\mathbf{B}| = 0.0053$, bulk $T = 11.2\ \mathrm{K}$
with $9{,}471\ \mathrm{K}$ jet bow shocks, and exact mass conservation
(`999.9999 M☉`).

## Watching it run

```bash
./watch_cloud.sh                       # defaults: 500k particles, 2 Myr
./watch_cloud.sh --n 200000 --tend 0.8 # any run_cloud.py flag overrides
./watch_cloud.sh --no-window           # headless: writes runs/live/live.png
```

The script starts the simulation in the background and opens a live window
that re-renders the newest snapshot every 1.5 s: column-density map with sink
markers on the left, ray-cast 3-D density on the right, a status bar with time,
star count, stellar mass, SFE and gas particle count, and a colour bar in
M☉ pc⁻².  When the run finishes it renders full-resolution frames and encodes
`evolution.mp4` by itself.  Every knob is in the CONFIG block at the top.

Closing the window (or pressing Escape/q) stops the viewer only — the
simulation keeps running, and you can reattach with
`./.venv/bin/python live_view.py --run runs/<name>`.  Ctrl-C in the terminal
stops both and leaves the checkpoint.

Set `--no-window` on a headless machine and point any image viewer at
`runs/<name>/live.png`, or just `xdg-open` it.

## Running directly

```bash
.venv/bin/python run_cloud.py --n 500000 --mass 1000 --radius 1.8 \
    --mach 6.4 --tend 3.2 --rho-sink 1e4 --racc 3
.venv/bin/python make_frames.py runs/prod --ng 224
ffmpeg -framerate 24 -i runs/prod/frames/frame_%04d.png -c:v libx264 \
    -pix_fmt yuv420p runs/prod/evolution.mp4
```

Validation suite: `tests/test_gravity.py`, `tests/test_pressure.py`,
`tests/test_soundwave.py`, `tests/test_turbulence.py`, `tests/test_be.py`,
`tests/test_physics_checks.py`, `tests/test_mhd.py`, `tests/test_thermo_hii.py`,
`tests/test_ambient_blockts.py`.

## Performance

RTX 5090 Laptop (24 GB VRAM): full non-equilibrium thermo + 3-term non-ideal
SPMHD + gravity + feedback with hierarchical block timesteps runs 258k cloud
particles (+83k ambient) to $0.91\,t_{\mathrm{ff}}$ in **139 s**, and 3.00M
cloud particles (`4.28M` total, `levels=14`) at ~`2–3 GB` VRAM.
