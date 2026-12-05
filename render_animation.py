#!/usr/bin/env python3
"""Render a side-by-side 2-D wave-slice animation (y = 0 mm) comparing the
Bare Semi-Infinite B&K 1" microphone against the 10,250-evaluation overnight
optimized 45-deg-flared foam design (.tmp/overnight_foam_ckpt.json).
"""
from __future__ import annotations

import json
import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

import sim_core as sc
import overnight_foam_opt as ov


NX, NY, NZ = ov.LARGE_NX, ov.LARGE_NY, ov.LARGE_NZ  # 160 mm x 160 mm x 184 mm
CX, CY, Z_DIAPH = NX // 2, NY // 2, NZ // 2 - 10


def capture_slices(air_t, src_t, sponge_t, n_steps=850, stride=10):
    device = air_t.device
    p_prev = torch.zeros((NX, NY, NZ), device=device, dtype=torch.float32)
    p_curr = torch.zeros((NX, NY, NZ), device=device, dtype=torch.float32)
    p_next = torch.zeros((NX, NY, NZ), device=device, dtype=torch.float32)
    src_idx = torch.nonzero(src_t.view(-1), as_tuple=False).squeeze(1)
    nu2 = float(ov.NU ** 2)

    frames, times_us = [], []
    for n in range(n_steps):
        sc.fdtd_step_kernel[(NX, NY)](p_curr, p_prev, p_next, air_t, sponge_t, NX, NY, NZ, nu2, BLOCK_Z=512)
        pulse_n = math.exp(-0.5 * ((n - 60.0) / 16.0) ** 2)
        if pulse_n > 1e-7:
            p_next.view(-1)[src_idx] += pulse_n
        p_prev, p_curr, p_next = p_curr, p_next, p_prev
        if n >= 30 and (n % stride == 0):
            frames.append(p_curr[:, CY, :].detach().cpu().numpy().copy())
            times_us.append(n * ov.DT * 1e6)
    return np.stack(frames, axis=0), np.array(times_us)


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "results", "overnight_foam_ckpt.json")) as f:
        ck = json.load(f)
    sigma_min = float(ck.get("sigma_min", 0.0))
    include_bore_sleeve = bool(ck.get("include_bore_sleeve", False))
    best_ctrl = np.clip(np.array(ck["best_ctrl"], dtype=np.float32), sigma_min, sc.SIGMA_MAX)

    device = torch.device("cuda")
    pad_s = 60
    x_t = torch.arange(NX, device=device, dtype=torch.float32)
    y_t = torch.arange(NY, device=device, dtype=torch.float32)
    z_t = torch.arange(NZ, device=device, dtype=torch.float32)
    def _d(c, N):
        return torch.maximum(torch.clamp((pad_s - c) / pad_s, min=0.0), torch.clamp((c - (N - 1 - pad_s)) / pad_s, min=0.0))
    r_sp = torch.sqrt(_d(x_t, NX)[:, None, None] ** 2 + _d(y_t, NY)[None, :, None] ** 2 + _d(z_t, NZ)[None, None, :] ** 2)
    sponge_base = (0.25 * (r_sp ** 3)).contiguous()

    x_m = (np.arange(NX) - CX) * ov.DX_MM
    y_m = (np.arange(NY) - CY) * ov.DX_MM
    z_m = (np.arange(NZ) - Z_DIAPH) * ov.DX_MM
    XX, YY, ZZ = np.meshgrid(x_m, y_m, z_m, indexing="ij")
    rr = np.sqrt(XX ** 2 + YY ** 2)

    solid_mic = (rr <= sc.R_MIC_MM) & (ZZ < 0.0)
    src_np = (rr <= sc.R_DIAPH_MM) & (np.abs(ZZ) < 0.21)
    air_bare = torch.from_numpy((~solid_mic).astype(np.float32)).to(device).contiguous()
    src_t = torch.from_numpy(src_np).to(device)

    NR, NZ_C = 8, 10
    R_MAX, Z_MIN, Z_MAX = sc.R_MAX_MM, sc.Z_MIN_MM, sc.Z_MAX_MM
    if include_bore_sleeve:
        solid_bore = (rr >= sc.R_MIC_MM) & (rr <= sc.R_BORE_OUT_MM) & (ZZ >= Z_MIN) & (ZZ < 0.0)
    else:
        solid_bore = np.zeros_like(solid_mic)
    solid_foam_mic = solid_mic | solid_bore
    air_foam = torch.from_numpy((~solid_foam_mic).astype(np.float32)).to(device).contiguous()

    r_outer = np.minimum(R_MAX, sc.R_MIC_MM + np.maximum(0.0, Z_MAX - ZZ))
    in_env = torch.from_numpy((~solid_foam_mic) & (ZZ >= Z_MIN) & (ZZ <= Z_MAX) & (rr <= r_outer)).to(device)
    rn = torch.from_numpy(((rr / R_MAX) * 2.0 - 1.0).astype(np.float32)).to(device)
    zn = torch.from_numpy((((ZZ - Z_MIN) / (Z_MAX - Z_MIN)) * 2.0 - 1.0).astype(np.float32)).to(device)
    gp = torch.stack([zn, rn], dim=-1).view(1, NX * NY, NZ, 2)

    c_t = torch.from_numpy(best_ctrl).to(device).view(1, 1, NR, NZ_C)
    samp = F.grid_sample(c_t, gp, mode="bilinear", align_corners=True).view(NX, NY, NZ)
    foam = torch.where(in_env, samp, torch.zeros_like(samp))
    sponge_foam = (sponge_base + foam).contiguous()

    f_bare, times_us = capture_slices(air_bare, src_t, sponge_base)
    f_foam, _ = capture_slices(air_foam, src_t, sponge_foam)

    foam_2d = foam[:, CY, :].cpu().numpy().T
    xs, xe = 60, 340
    zs, ze = 70, 380
    x_a = (np.arange(xs, xe) - CX) * ov.DX_MM
    z_a = (np.arange(zs, ze) - Z_DIAPH) * ov.DX_MM
    extent = [x_a[0], x_a[-1], z_a[0], z_a[-1]]
    sb_2d = (solid_mic[xs:xe, CY, zs:ze]).T
    bore_2d = (solid_bore[xs:xe, CY, zs:ze]).T
    env_2d = (in_env[xs:xe, CY, zs:ze]).cpu().numpy().T
    fm_2d = foam_2d[zs:ze, xs:xe]

    vmax = float(np.percentile(np.abs(f_bare[:, xs:xe, zs:ze]), 99.3))
    cmap = plt.get_cmap("RdBu_r")

    pil_frames = []
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 5.2), dpi=120)
    for k in range(len(times_us)):
        for ax_p, fld, is_f, ttl in [
            (axes[0], f_bare[k, xs:xe, zs:ze].T, False, "Bare Semi-Inf. B&K 1\""),
            (axes[1], f_foam[k, xs:xe, zs:ze].T, True, "Overnight Optimized Foam"),
        ]:
            ax_p.clear()
            norm = np.sign(fld) * np.sqrt(np.clip(np.abs(fld) / vmax, 0.0, 1.0))
            rgb = cmap(0.5 + 0.5 * norm)[..., :3]
            if is_f:
                af = np.clip(fm_2d / sc.SIGMA_W_MAX, 0.0, 1.0)[..., None] * 0.55
                rgb = rgb * (1.0 - af) + np.array([0.12, 0.55, 0.22]) * af
                rgb[bore_2d] = [0.42, 0.45, 0.50]
            rgb[sb_2d] = [0.18, 0.20, 0.24]
            ax_p.imshow(rgb, origin="lower", extent=extent, aspect="equal")
            if is_f:
                ax_p.contour(x_a, z_a, env_2d.astype(float), levels=[0.5], colors=["#1b7837"], linewidths=0.8, linestyles="--", alpha=0.75)
            ax_p.set_title(ttl, fontsize=10, fontweight="bold")
            ax_p.set_xlabel("x (mm)")
            ax_p.set_xlim(extent[0], extent[1])
            ax_p.set_ylim(extent[2], extent[3])
        axes[0].set_ylabel("z (mm)")
        fig.suptitle(f"Overnight Foam vs. Bare B&K 1\" (y = 0 mm)   t = {times_us[k]:.1f} µs", fontsize=11, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.94])
        fig.canvas.draw()
        pil_frames.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:, :, :3]))
    plt.close(fig)

    out_path = os.path.join(root, "figures", "overnight_foam_wave_animation.gif")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    pil_frames[0].save(out_path, save_all=True, append_images=pil_frames[1:], duration=60, loop=0)
    print(f"Saved {out_path} ({len(pil_frames)} frames)")


if __name__ == "__main__":
    main()
