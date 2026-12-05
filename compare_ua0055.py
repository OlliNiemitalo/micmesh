#!/usr/bin/env python3
"""Apples-to-apples comparison on the semi-infinite B&K 1" mic (280x280x320 box,
-90..+90 deg, 0.5..20 kHz):
  1. Bare B&K 1" (Type 4144)
  2. B&K UA 0055 Random Incidence Corrector (solid cap r=12.5 mm, gap=2.5 mm, 3 struts)
  3. Optimized Taller Graded Foam (H=24 mm, r=7.5 mm, z=12..24 mm)
"""
from __future__ import annotations

import math
import os
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sim_core as sc
from sim_core import score_weighted

DX = 0.0003
DX_MM = 0.3
NU = 0.50
DT = NU * DX / sc.C0
NX, NY, NZ = 280, 280, 320
CX, CY, Z_DIAPH = NX // 2, NY // 2, NZ // 2 - 20


def main():
    device = torch.device("cuda")
    pad_s, pad_k, n_steps = 48, 54, 1600

    x_t = torch.arange(NX, device=device, dtype=torch.float32)
    y_t = torch.arange(NY, device=device, dtype=torch.float32)
    z_t = torch.arange(NZ, device=device, dtype=torch.float32)
    def _d(c, N):
        return torch.maximum(torch.clamp((pad_s - c) / pad_s, min=0.0), torch.clamp((c - (N - 1 - pad_s)) / pad_s, min=0.0))
    r = torch.sqrt(_d(x_t, NX)[:, None, None] ** 2 + _d(y_t, NY)[None, :, None] ** 2 + _d(z_t, NZ)[None, None, :] ** 2)
    sponge_base = (0.25 * (r ** 3)).contiguous()

    x0, x1 = pad_k, NX - 1 - pad_k
    y0, y1 = pad_k, NY - 1 - pad_k
    z0, z1 = pad_k, NZ - 1 - pad_k
    pts, nrms = [], []
    for axis, val, nrm in [
        (0, x0, [-1, 0, 0]), (0, x1, [1, 0, 0]),
        (1, y0, [0, -1, 0]), (1, y1, [0, 1, 0]),
        (2, z0, [0, 0, -1]), (2, z1, [0, 0, 1]),
    ]:
        if axis == 0:
            a, b = np.meshgrid(np.arange(y0, y1 + 1), np.arange(z0, z1 + 1), indexing="ij")
            p = np.stack([np.full_like(a, val).ravel(), a.ravel(), b.ravel()], 1)
        elif axis == 1:
            a, b = np.meshgrid(np.arange(x0, x1 + 1), np.arange(z0, z1 + 1), indexing="ij")
            p = np.stack([a.ravel(), np.full_like(a, val).ravel(), b.ravel()], 1)
        else:
            a, b = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1), indexing="ij")
            p = np.stack([a.ravel(), b.ravel(), np.full_like(a, val).ravel()], 1)
        pts.append(p)
        nrms.append(np.tile(nrm, (p.shape[0], 1)))

    pts_np, nrms_np = np.concatenate(pts, 0), np.concatenate(nrms, 0)
    y_phys = np.stack([(pts_np[:, 0] - CX) * DX, (pts_np[:, 1] - CY) * DX, (pts_np[:, 2] - Z_DIAPH) * DX], 1)
    idx_flat = torch.from_numpy(pts_np[:, 0] * (NY * NZ) + pts_np[:, 1] * NZ + pts_np[:, 2]).to(device)
    n_step = nrms_np[:, 0].astype(np.int64) * (NY * NZ) + nrms_np[:, 1].astype(np.int64) * NZ + nrms_np[:, 2].astype(np.int64)
    idx_out = torch.from_numpy(idx_flat.cpu().numpy() + n_step).to(device)
    idx_in = torch.from_numpy(idx_flat.cpu().numpy() - n_step).to(device)
    y_phys_t = torch.from_numpy(y_phys.astype(np.float32)).to(device)
    nrms_t = torch.from_numpy(nrms_np.astype(np.float32)).to(device)

    freqs = np.linspace(500.0, 20000.0, 40)
    thetas = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])

    def sim_run(air_t, src_t, sponge_t):
        p_prev = torch.zeros((NX, NY, NZ), device=device, dtype=torch.float32)
        p_curr = torch.zeros((NX, NY, NZ), device=device, dtype=torch.float32)
        p_next = torch.zeros((NX, NY, NZ), device=device, dtype=torch.float32)
        t = np.arange(n_steps) * DT
        pulse = np.exp(-0.5 * ((t - 60 * DT) / (16 * DT)) ** 2)
        pulse_t = torch.from_numpy(pulse.astype(np.float32)).to(device)
        src_idx = torch.nonzero(src_t.view(-1), as_tuple=False).squeeze(1)
        omega = 2 * math.pi * freqs
        omega_t = torch.from_numpy(omega.astype(np.float32)).to(device)
        p_hat = torch.zeros((len(freqs), idx_flat.numel()), device=device, dtype=torch.complex64)
        dn_hat = torch.zeros_like(p_hat)
        for n in range(n_steps):
            sc.fdtd_step_kernel[(NX, NY)](p_curr, p_prev, p_next, air_t, sponge_t, NX, NY, NZ, float(NU ** 2), BLOCK_Z=512)
            if abs(float(pulse[n])) > 1e-7:
                p_next.view(-1)[src_idx] += pulse_t[n]
            p_prev, p_curr, p_next = p_curr, p_next, p_prev
            flat = p_curr.view(-1)
            phase = torch.exp(1j * (omega_t * float(t[n])))
            p_hat += phase[:, None] * flat[idx_flat][None, :]
            dn_hat += phase[:, None] * ((flat[idx_out] - flat[idx_in]) / (2 * DX))[None, :]
        th = np.deg2rad(thetas)
        u_t = torch.tensor(np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], 1), device=device, dtype=torch.float32)
        uy = u_t @ y_phys_t.T
        un = u_t @ nrms_t.T
        k_t = torch.from_numpy((omega / sc.C0).astype(np.float32)).to(device)
        out = torch.zeros((len(thetas), len(freqs)), device=device, dtype=torch.complex64)
        for jf in range(len(freqs)):
            kf = k_t[jf]
            out[:, jf] = torch.sum(torch.exp(-1j * kf * uy) * (dn_hat[jf][None, :] + 1j * kf * un * p_hat[jf][None, :]), 1) * (DX ** 2)
        ps = np.sum(pulse[None, :] * np.exp(1j * omega[:, None] * t[None, :]), 1)
        return out.cpu().numpy() / ps[None, :]

    ones_f = torch.ones((NX, NY, NZ), device=device, dtype=torch.float32)
    src_pt = torch.zeros((NX, NY, NZ), device=device, dtype=torch.bool); src_pt[CX, CY, Z_DIAPH] = True
    ref_pt = sim_run(ones_f, src_pt, sponge_base)
    ref_spec = np.mean(np.abs(ref_pt), 0)

    x_m = (np.arange(NX) - CX) * DX_MM
    y_m = (np.arange(NY) - CY) * DX_MM
    z_m = (np.arange(NZ) - Z_DIAPH) * DX_MM
    XX, YY, ZZ = np.meshgrid(x_m, y_m, z_m, indexing="ij")
    rr = np.sqrt(XX ** 2 + YY ** 2)
    phi = np.arctan2(YY, XX)

    solid_mic = (rr <= sc.R_MIC_MM) & (ZZ < 0.0)
    src_np = (rr <= sc.R_DIAPH_MM) & (np.abs(ZZ) < 0.16)
    n_src = int(src_np.sum())
    src_t = torch.from_numpy(src_np).to(device)

    def eval_case(solid_np, sponge_t):
        air_t = torch.from_numpy((~solid_np).astype(np.float32)).to(device).contiguous()
        res = sim_run(air_t, src_t, sponge_t) / n_src
        norm0 = np.mean(np.abs(res[:, 0])) / ref_spec[0]
        db = 20 * np.log10(np.abs(res) / (norm0 * ref_spec[None, :]) + 1e-12)
        obj, m = score_weighted(db, freqs)
        return obj, m, db

    # 1. Bare 1"
    obj_b, m_b, db_b = eval_case(solid_mic, sponge_base)
    print(f"Bare 1\":        obj={obj_b:.2f} | {m_b}")

    # 2. B&K UA 0055 Random Incidence Corrector shape:
    #    Slip-on ring + 3 thin legs + solid beveled disk (r=12.5 mm, z=2.5..5.5 mm)
    ring_ua = (rr >= 11.9) & (rr <= 13.0) & (ZZ >= -5.0) & (ZZ <= 0.6)
    legs_ua = (np.abs(np.sin(1.5 * phi)) > 0.96) & (rr >= 10.5) & (rr <= 12.5) & (ZZ >= 0.0) & (ZZ < 2.5)
    t_bevel = np.clip((ZZ - 4.0) / 1.5, 0.0, 1.0)
    r_ua = 12.5 * (1.0 - 0.15 * t_bevel)
    disk_ua = (ZZ >= 2.5) & (ZZ <= 5.5) & (rr <= r_ua)
    solid_ua = (solid_mic | ring_ua | legs_ua | disk_ua) & (~src_np)
    obj_u, m_u, db_u = eval_case(solid_ua, sponge_base)
    print(f"B&K UA 0055:    obj={obj_u:.2f} | {m_u}")

    # 3. Optimized Taller Graded Foam (from optimize_taller_foam_hemi)
    ctrl = np.zeros((6, 6), dtype=np.float32)
    ctrl[:3, 3:] = 0.12
    ctrl[2, 5] = 0.105
    c_t = torch.from_numpy(ctrl).to(device).view(1, 1, 6, 6)
    rn = torch.from_numpy(((rr / 15.0) * 2.0 - 1.0).astype(np.float32)).to(device)
    zn = torch.from_numpy((((ZZ - 0.3) / 24.0) * 2.0 - 1.0).astype(np.float32)).to(device)
    gp = torch.stack([zn, rn], dim=-1).view(1, NX * NY, NZ, 2)
    in_box = torch.from_numpy((rr <= 15.0) & (ZZ >= 0.3) & (ZZ <= 24.3)).to(device)
    samp = F.grid_sample(c_t, gp, mode="bilinear", align_corners=True).view(NX, NY, NZ)
    sponge_f = (sponge_base + torch.where(in_box, samp, torch.zeros_like(samp))).contiguous()
    obj_f, m_f, db_f = eval_case(solid_mic, sponge_f)
    print(f"Taller Foam:    obj={obj_f:.2f} | {m_f}")

    # 4-panel comparison plot
    fk = freqs / 1000.0
    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.1), dpi=160)
    for ax_p, db_arr, ttl in [
        (axes[0], db_b, "Bare B&K 1\" (4144)"),
        (axes[1], db_u, "B&K UA 0055 (Solid Disk)"),
        (axes[2], db_f, "Taller Graded Foam (H=24 mm)"),
    ]:
        for idx, col, ls in [(0, "#d62728", "-"), (2, "#ff7f0e", "--"), (4, "#2ca02c", "-."), (6, "#1f77b4", "-")]:
            ax_p.plot(fk, db_arr[idx], color=col, linestyle=ls, lw=1.6, label=f"{thetas[idx]:.0f}°")
        ax_p.axhline(0.0, color="k", lw=0.7, ls=":")
        ax_p.set_title(ttl, fontsize=10, fontweight="bold")
        ax_p.set_xlabel("Frequency (kHz)")
        ax_p.set_ylim(-24, 16)
        ax_p.set_xlim(0.5, 20.0)
        ax_p.grid(True, alpha=0.3)
        ax_p.legend(fontsize=8, loc="lower left")
    axes[0].set_ylabel("Relative Response (dB)")

    axes[3].plot(fk, db_b.max(0) - db_b.min(0), color="#d62728", lw=1.7, label=f"Bare (<=15k: {m_b['max_spread_15k_db']:.1f}, <=20k: {m_b['max_spread_20k_db']:.1f})")
    axes[3].plot(fk, db_u.max(0) - db_u.min(0), color="#ff7f0e", lw=1.7, label=f"UA 0055 (<=15k: {m_u['max_spread_15k_db']:.1f}, <=20k: {m_u['max_spread_20k_db']:.1f})")
    axes[3].plot(fk, db_f.max(0) - db_f.min(0), color="#2ca02c", lw=1.9, label=f"Taller Foam (<=15k: {m_f['max_spread_15k_db']:.1f}, <=20k: {m_f['max_spread_20k_db']:.1f})")
    axes[3].set_title("Front-Hemisphere Spread (0°–90°)", fontsize=10, fontweight="bold")
    axes[3].set_xlabel("Frequency (kHz)")
    axes[3].set_ylabel("Max − Min Spread (dB)")
    axes[3].set_ylim(0, 32)
    axes[3].grid(True, alpha=0.3)
    axes[3].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    out_png = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures", "ua0055_comparison.png")
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=160)
    print(f"Saved {out_png}")


if __name__ == "__main__":
    main()
