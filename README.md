# micmesh

3-D GPU acoustic wave simulation, graded-foam optimization, and direct support-free G-code generation for a 3D-printable omnidirectional acoustic attachment on a **Brüel & Kjær 1" Type 4144 / 4145** microphone ($23.77\,\mathrm{mm}$ OD, $18.6\,\mathrm{mm}$ diaphragm).

## Overview

![Wave-slice animation: Bare 1" vs. Optimized Graded Foam](./figures/overnight_foam_wave_animation.gif)

A bare 1" pressure microphone (`Type 4144`) exhibits $+8\text{--}9\,\mathrm{dB}$ on-axis pressure doubling and $16\text{--}26\,\mathrm{dB}$ front-hemisphere directional spread across $0.5\text{--}20\,\mathrm{kHz}$. Using a reciprocal 3-D GPU FDTD solver (`0.4 mm` grid, $42.9\,\mathrm{PPW}$ at $20\,\mathrm{kHz}$, Helmholtz–Kirchhoff far-field extrapolation, semi-infinite microphone body + printed bore sleeve), we optimized an $8 \times 10$ rotationally symmetric $(r, z)$ foam-density grid inside a **support-free upside-down-printable $45^\circ$-flared envelope** with a minimum support-lattice damping floor ($\sigma_{\min} = 0.002$, $10{,}300$ GPU evaluations):

- **Front-hemisphere ($-90^\circ\dots +90^\circ$) performance (`Type 4144`, evaluated in $400\times 400\times 460$ / $160\times 160\times 184\,\mathrm{mm}$ box):**
  - Max directional spread ($\le 15\,\mathrm{kHz}$): $17.61\,\mathrm{dB}$ (bare) $\to$ **$10.87\,\mathrm{dB}$**
  - Max directional spread ($\le 20\,\mathrm{kHz}$): $24.41\,\mathrm{dB}$ (bare) $\to$ **$16.87\,\mathrm{dB}$**
  - Weighted objective: $15.07 \to \mathbf{10.80}$
- **Direct G-code generation (`generate_gcode.py`):** Converts the optimized density field directly into **Original Prusa i3 MK3S/MK3S+ (Prusament PETG, `0.4 mm` nozzle)** G-code with:
  - $0.20\,\mathrm{mm}$ first layer + $0.25\,\mathrm{mm}$ alternating $x$/$y$ layers (`216` layers, `54.0 mm` tall),
  - Axis-centered staggered half-pitch ($1.5\,\mathrm{mm}$) grid lines with continuous variable extrusion width (`0.33–0.80 mm`),
  - **Zero mid-air bar starts:** every bar starts strictly on top of a previous-layer bar or bore sleeve; only bar ends cantilever outward ($\le 0.95\,\mathrm{mm}$) with 4-layer cycle direction alternation for exact $+$/$-$ symmetry (`0.000 mm` $x$-asymmetry, `0.014 mm` $y$-asymmetry).

## Figures

### Optimization Summary
![Optimization summary: density field, directional response, spread, and convergence](./figures/overnight_foam_best.png)

### Cross-Sections & Flared Envelope
![Side cross-sections and top silhouette of the 45-degree flared envelope](./figures/overnight_foam_cross_section.png)

### Comparison with B&K UA 0055
![Comparison of Bare B&K 1" 4144, B&K UA 0055 solid disk, and Graded Foam](./figures/ua0055_comparison.png)

### G-Code Support & Bar Profile
![Progressive 45-degree flare growth and printed bar profile](./figures/gcode_support_profile.png)

## Repository Layout

| Path | Description |
|---|---|
| [`sim_core.py`](./sim_core.py) | 3-D Triton FDTD kernel, B&K 1" geometry constants, and frequency-weighted objective |
| [`overnight_foam_opt.py`](./overnight_foam_opt.py) | Resumable GPU evolutionary optimizer for the $8 \times 10$ $(r, z)$ density grid |
| [`generate_gcode.py`](./generate_gcode.py) | Support-aware symmetric direct MK3S PETG G-code generator + profile diagnostics |
| [`render_animation.py`](./render_animation.py) | Side-by-side $y = 0$ acoustic wave-slice GIF renderer (Bare vs. Optimized Foam) |
| [`compare_ua0055.py`](./compare_ua0055.py) | Apples-to-apples comparison: Bare 1" vs. B&K UA 0055 solid disk vs. Graded Foam |
| [`results/overnight_foam_ckpt.json`](./results/overnight_foam_ckpt.json) | 10,250-evaluation optimization checkpoint & best $8 \times 10$ density grid |
| [`output/bk_1in_overnight_mk3s_petg.gcode`](./output/bk_1in_overnight_mk3s_petg.gcode) | Ready-to-preview/print MK3S PETG G-code (`216` layers, `24.5 g`, `0` unsupported starts) |
| [`figures/`](./figures/) | Optimization summary, cross-sections, wave animation, UA 0055 comparison, and G-code support profile |
| [`LICENSE`](./LICENSE) | CC0 1.0 Universal public domain dedication |

## Setup

```sh
pip install -r requirements.txt
```

`generate_gcode.py` runs on CPU using the saved checkpoint. `overnight_foam_opt.py`, `render_animation.py`, and `compare_ua0055.py` require a CUDA GPU (`torch` + `triton`).

## Usage

```sh
# Regenerate MK3S PETG G-code from saved checkpoint (CPU):
python generate_gcode.py

# Render wave-slice animation (CUDA GPU):
python render_animation.py

# Compare Bare 1" vs. B&K UA 0055 vs. Graded Foam (CUDA GPU):
python compare_ua0055.py

# Re-evaluate saved checkpoint and regenerate overnight_foam_best.png in the larger 400x400x460 box (CUDA GPU):
python overnight_foam_opt.py --eval-only --large-box

# Resume or run a new GPU optimization (CUDA GPU; defaults to sigma_min=0.002 and includes the bore sleeve):
python overnight_foam_opt.py --hours 8.0 --resume
# Override the minimum support-lattice damping floor or disable the bore sleeve:
python overnight_foam_opt.py --hours 8.0 --sigma-min 0.002
```

## License

Dedicated to the public domain under [CC0 1.0 Universal](./LICENSE).
