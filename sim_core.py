"""Core 3-D GPU FDTD acoustic wave kernel, B&K 1" microphone constants,
and frequency-weighted objective shared across micmesh scripts.
"""
from __future__ import annotations

import numpy as np
import triton
import triton.language as tl

C0 = 343.0        # speed of sound in air (m/s, 20 C)
R_MIC_MM = 11.885 # B&K 1" Type 4144 / 4145 outer radius (23.77 mm OD)
R_DIAPH_MM = 9.30 # active diaphragm radius (~18.6 mm diameter)

# Printed attachment & bore sleeve geometry (shared with generate_gcode.py)
R_BORE_IN_MM = 12.00
BORE_WALL_W_MM = 0.45
R_BORE_OUT_MM = R_BORE_IN_MM + 2.0 * BORE_WALL_W_MM  # 12.90 mm (2-perimeter sleeve)
R_MAX_MM = 28.0
Z_MIN_MM = -24.0
Z_MAX_MM = 30.0

# Default FDTD damping floor for the minimum-density printed support lattice
# (0.33 mm bars on 1.5 mm pitch; flow resistivity ~8 kPa*s/m^2, ~0.087 dB/mm at DX=0.4 mm).
SIGMA_MIN_DEFAULT = 0.002
SIGMA_MAX = 0.30
SIGMA_W_MAX = 0.20  # sigma value mapped to W_MAX in generate_gcode.py


@triton.jit
def fdtd_step_kernel(
    p_curr_ptr, p_prev_ptr, p_next_ptr,
    air_ptr, sponge_ptr,
    Nx: tl.constexpr, Ny: tl.constexpr, Nz: tl.constexpr,
    nu2,
    BLOCK_Z: tl.constexpr,
):
    """3-D 7-pt FDTD step with rigid-wall Neumann masking (air=1, solid=0)
    and damped-wave sponge/foam absorption `sigma >= 0`.
    """
    ix = tl.program_id(0)
    iy = tl.program_id(1)
    if ix <= 0 or ix >= Nx - 1 or iy <= 0 or iy >= Ny - 1:
        return
    iz = tl.arange(0, BLOCK_Z)
    valid = (iz > 0) & (iz < Nz - 1)
    stride_x = Ny * Nz
    stride_y = Nz
    idx = ix * stride_x + iy * stride_y + iz

    a_c = tl.load(air_ptr + idx, mask=valid, other=0.0)
    pc = tl.load(p_curr_ptr + idx, mask=valid, other=0.0)
    pp = tl.load(p_prev_ptr + idx, mask=valid, other=0.0)
    sp = tl.load(sponge_ptr + idx, mask=valid, other=0.0)

    axp = tl.load(air_ptr + idx + stride_x, mask=valid, other=0.0)
    axm = tl.load(air_ptr + idx - stride_x, mask=valid, other=0.0)
    ayp = tl.load(air_ptr + idx + stride_y, mask=valid, other=0.0)
    aym = tl.load(air_ptr + idx - stride_y, mask=valid, other=0.0)
    azp = tl.load(air_ptr + idx + 1, mask=valid, other=0.0)
    azm = tl.load(air_ptr + idx - 1, mask=valid, other=0.0)

    pxp = tl.load(p_curr_ptr + idx + stride_x, mask=valid, other=0.0)
    pxm = tl.load(p_curr_ptr + idx - stride_x, mask=valid, other=0.0)
    pyp = tl.load(p_curr_ptr + idx + stride_y, mask=valid, other=0.0)
    pym = tl.load(p_curr_ptr + idx - stride_y, mask=valid, other=0.0)
    pzp = tl.load(p_curr_ptr + idx + 1, mask=valid, other=0.0)
    pzm = tl.load(p_curr_ptr + idx - 1, mask=valid, other=0.0)

    lap = (
        axp * (pxp - pc) + axm * (pxm - pc)
        + ayp * (pyp - pc) + aym * (pym - pc)
        + azp * (pzp - pc) + azm * (pzm - pc)
    )
    pn = ((2.0 * pc - (1.0 - sp) * pp + nu2 * lap) / (1.0 + sp)) * a_c
    tl.store(p_next_ptr + idx, pn, mask=valid)


def score_weighted(db: np.ndarray, freqs: np.ndarray) -> tuple[float, dict]:
    """Frequency-weighted omnidirectional flatness objective:
    weight 1.0 on f <= 15 kHz, weight 0.25 on 15..20 kHz.
    """
    wf = np.where(freqs <= 15000.0, 1.0, 0.25)
    wf = wf / np.mean(wf)
    spr_f = db.max(axis=0) - db.min(axis=0)
    rms_spr_w = float(np.sqrt(np.mean(wf * (spr_f ** 2))))
    rms_flat_w = float(np.sqrt(np.mean(wf[None, :] * (db ** 2))))
    mask_15 = freqs <= 15000.0
    max_spr_15 = float(np.max(spr_f[mask_15]))
    max_flat_15 = float(np.max(np.abs(db[:, mask_15])))
    obj = rms_flat_w + 0.8 * rms_spr_w + 0.25 * max_flat_15
    return obj, {
        "max_spread_15k_db": max_spr_15,
        "max_flat_15k_db": max_flat_15,
        "max_spread_20k_db": float(np.max(spr_f)),
        "max_flat_20k_db": float(np.max(np.abs(db))),
        "rms_spread_w_db": rms_spr_w,
        "rms_flat_w_db": rms_flat_w,
    }
