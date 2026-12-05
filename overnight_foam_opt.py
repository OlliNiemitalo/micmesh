#!/usr/bin/env python3
"""Overnight 3-D GPU optimization of a larger, 45-deg-flared, flat-topped,
upside-down-printable (support-free) graded-foam block around a semi-infinite
B&K 1" Type 4144 microphone (extending radially to 28 mm, z in [-24, +30] mm).

Usage:
  scripts/python .tmp/overnight_foam_opt.py --hours 8.0
  scripts/python .tmp/overnight_foam_opt.py --max-evals 3000 --resume
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
import numpy as np
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sim_core as sc
from sim_core import score_weighted

ROOT = os.path.dirname(os.path.abspath(__file__))
DX = 0.0004      # 0.4 mm -> 42.9 PPW at 20 kHz
DX_MM = 0.4
NU = 0.50
DT = NU * DX / sc.C0
NX, NY, NZ = 280, 280, 320  # 112 mm x 112 mm x 128 mm (fast optimization box)
CX, CY, Z_DIAPH = NX // 2, NY // 2, NZ // 2 - 10
LARGE_NX, LARGE_NY, LARGE_NZ = 400, 400, 460  # 160 mm x 160 mm x 184 mm (final figure box)


def save_progress_plot(
    foam_2d: np.ndarray,
    solid_mic_2d: np.ndarray,
    solid_bore_2d: np.ndarray,
    env_2d: np.ndarray,
    x_m: np.ndarray,
    z_m: np.ndarray,
    freqs: np.ndarray,
    thetas: np.ndarray,
    bare_db: np.ndarray,
    best_db: np.ndarray,
    bare_m: dict,
    best_m: dict,
    history: list[float],
    out_path: str,
    sigma_min: float = 0.0,
    cx: int = CX,
    z_diaph: int = Z_DIAPH,
):
    fk = freqs / 1000.0
    fig, axes = plt.subplots(1, 4, figsize=(17.0, 4.2), dpi=150)

    # 1. Foam density map
    xs, xe = cx - 80, cx + 81
    zs, ze = z_diaph - 70, z_diaph + 85
    xm, zm = x_m[xs:xe], z_m[zs:ze]
    im = axes[0].imshow(foam_2d[zs:ze, xs:xe], origin="lower", extent=[xm[0], xm[-1], zm[0], zm[-1]], cmap="YlGn", vmin=0.0, vmax=sc.SIGMA_MAX, aspect="equal")
    axes[0].contour(xm, zm, env_2d[zs:ze, xs:xe].astype(float), levels=[0.5], colors=["#2c7fb8"], linewidths=0.9, linestyles="--")
    if np.any(solid_bore_2d[zs:ze, xs:xe]):
        axes[0].contourf(xm, zm, solid_bore_2d[zs:ze, xs:xe].astype(float), levels=[0.5, 1.5], colors=["#6c757d"])
    axes[0].contourf(xm, zm, solid_mic_2d[zs:ze, xs:xe].astype(float), levels=[0.5, 1.5], colors=["#3a3d45"])
    axes[0].plot([-9.3, 9.3], [0.0, 0.0], color="#d62728", lw=2.2)
    plt.colorbar(im, ax=axes[0], fraction=0.046, pad=0.04, label=r"$\sigma(r,z)$")
    ttl_suffix = f" ($\\sigma_{{\\min}}={sigma_min:g}$)" if sigma_min > 0.0 else ""
    axes[0].set_title(f"Optimized 45°-Flared Foam{ttl_suffix}", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("x (mm)"); axes[0].set_ylabel("z (mm)")

    # 2. Frequency response
    for idx, col, ls in [(0, "#d62728", "-"), (2, "#ff7f0e", "--"), (4, "#2ca02c", "-."), (6, "#1f77b4", "-")]:
        axes[1].plot(fk, best_db[idx], color=col, linestyle=ls, lw=1.6, label=f"{thetas[idx]:.0f}°")
    axes[1].axhline(0.0, color="k", lw=0.7, ls=":")
    axes[1].set_title("Response (-90°..+90°, Type 4144)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("Frequency (kHz)"); axes[1].set_ylabel("dB")
    axes[1].set_ylim(-20, 14); axes[1].set_xlim(0.5, 20.0); axes[1].grid(True, alpha=0.3); axes[1].legend(fontsize=8)

    # 3. Directional spread
    axes[2].plot(fk, bare_db.max(0) - bare_db.min(0), color="#d62728", lw=1.7, label=f"Bare (<=15k: {bare_m['max_spread_15k_db']:.1f}, <=20k: {bare_m['max_spread_20k_db']:.1f})")
    axes[2].plot(fk, best_db.max(0) - best_db.min(0), color="#2ca02c", lw=1.8, label=f"Foam (<=15k: {best_m['max_spread_15k_db']:.1f}, <=20k: {best_m['max_spread_20k_db']:.1f})")
    axes[2].set_title("Front-Hemisphere Spread (0°–90°)", fontsize=10, fontweight="bold")
    axes[2].set_xlabel("Frequency (kHz)"); axes[2].set_ylabel("Max − Min (dB)")
    axes[2].set_ylim(0, 32); axes[2].grid(True, alpha=0.3); axes[2].legend(fontsize=7.5)

    # 4. Optimization convergence
    axes[3].plot(history, color="#1f77b4", lw=1.6)
    axes[3].set_title("Best Objective vs. Iteration", fontsize=10, fontweight="bold")
    axes[3].set_xlabel("Evaluation"); axes[3].set_ylabel("Weighted Objective")
    axes[3].grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=8.0, help="Max wall-clock hours")
    ap.add_argument("--max-evals", type=int, default=100000, help="Max evaluations")
    ap.add_argument("--resume", action="store_true", help="Resume from results/overnight_foam_ckpt.json")
    ap.add_argument(
        "--sigma-min",
        type=float,
        default=sc.SIGMA_MIN_DEFAULT,
        help="Minimum FDTD damping sigma inside the support envelope (default: %(default)s)",
    )
    ap.add_argument(
        "--no-bore-sleeve",
        action="store_true",
        help="Exclude the printed 12.00..12.90 mm bore sleeve from the foam solid mask",
    )
    ap.add_argument(
        "--large-box",
        action="store_true",
        help="Use larger 400x400x460 (160x160x184 mm) FDTD box for cleaner final-figure simulation",
    )
    ap.add_argument(
        "--eval-only",
        action="store_true",
        help="Evaluate saved checkpoint and regenerate overnight_foam_best.png without optimizing",
    )
    args = ap.parse_args()
    if not (0.0 <= args.sigma_min <= sc.SIGMA_MAX):
        ap.error(f"--sigma-min must be in [0.0, {sc.SIGMA_MAX}], got {args.sigma_min}")
    sigma_min = float(args.sigma_min)
    include_bore_sleeve = not args.no_bore_sleeve

    rng = np.random.default_rng(20261116)
    device = torch.device("cuda")
    if args.large_box:
        nx, ny, nz = LARGE_NX, LARGE_NY, LARGE_NZ
        pad_s, pad_k, n_steps = 60, 68, 2000
    else:
        nx, ny, nz = NX, NY, NZ
        pad_s, pad_k, n_steps = 44, 50, 1500
    cx, cy, z_diaph = nx // 2, ny // 2, nz // 2 - 10
    print(f"FDTD box: {nx}x{ny}x{nz} ({nx*DX_MM:.0f}x{ny*DX_MM:.0f}x{nz*DX_MM:.0f} mm), pad_s={pad_s}, pad_k={pad_k}, steps={n_steps}", flush=True)

    x_t = torch.arange(nx, device=device, dtype=torch.float32)
    y_t = torch.arange(ny, device=device, dtype=torch.float32)
    z_t = torch.arange(nz, device=device, dtype=torch.float32)
    def _d(c, N):
        return torch.maximum(torch.clamp((pad_s - c) / pad_s, min=0.0), torch.clamp((c - (N - 1 - pad_s)) / pad_s, min=0.0))
    r_sp = torch.sqrt(_d(x_t, nx)[:, None, None] ** 2 + _d(y_t, ny)[None, :, None] ** 2 + _d(z_t, nz)[None, None, :] ** 2)
    sponge_base = (0.25 * (r_sp ** 3)).contiguous()

    x0, x1 = pad_k, nx - 1 - pad_k
    y0, y1 = pad_k, ny - 1 - pad_k
    z0, z1 = pad_k, nz - 1 - pad_k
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
    y_phys = np.stack([(pts_np[:, 0] - cx) * DX, (pts_np[:, 1] - cy) * DX, (pts_np[:, 2] - z_diaph) * DX], 1)
    idx_flat = torch.from_numpy(pts_np[:, 0] * (ny * nz) + pts_np[:, 1] * nz + pts_np[:, 2]).to(device)
    n_step = nrms_np[:, 0].astype(np.int64) * (ny * nz) + nrms_np[:, 1].astype(np.int64) * nz + nrms_np[:, 2].astype(np.int64)
    idx_out = torch.from_numpy(idx_flat.cpu().numpy() + n_step).to(device)
    idx_in = torch.from_numpy(idx_flat.cpu().numpy() - n_step).to(device)
    y_phys_t = torch.from_numpy(y_phys.astype(np.float32)).to(device)
    nrms_t = torch.from_numpy(nrms_np.astype(np.float32)).to(device)

    freqs = np.linspace(500.0, 20000.0, 40)
    thetas = np.array([0.0, 15.0, 30.0, 45.0, 60.0, 75.0, 90.0])

    def sim_run(air_t, src_t, sponge_t):
        p_prev = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
        p_curr = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
        p_next = torch.zeros((nx, ny, nz), device=device, dtype=torch.float32)
        t = np.arange(n_steps) * DT
        pulse = np.exp(-0.5 * ((t - 60 * DT) / (16 * DT)) ** 2)
        pulse_t = torch.from_numpy(pulse.astype(np.float32)).to(device)
        src_idx = torch.nonzero(src_t.view(-1), as_tuple=False).squeeze(1)
        omega = 2 * math.pi * freqs
        omega_t = torch.from_numpy(omega.astype(np.float32)).to(device)
        p_hat = torch.zeros((len(freqs), idx_flat.numel()), device=device, dtype=torch.complex64)
        dn_hat = torch.zeros_like(p_hat)
        for n in range(n_steps):
            sc.fdtd_step_kernel[(nx, ny)](p_curr, p_prev, p_next, air_t, sponge_t, nx, ny, nz, float(NU ** 2), BLOCK_Z=512)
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

    ones_f = torch.ones((nx, ny, nz), device=device, dtype=torch.float32)
    src_pt = torch.zeros((nx, ny, nz), device=device, dtype=torch.bool); src_pt[cx, cy, z_diaph] = True
    ref_pt = sim_run(ones_f, src_pt, sponge_base)
    ref_spec = np.mean(np.abs(ref_pt), 0)

    x_m = (np.arange(nx) - cx) * DX_MM
    y_m = (np.arange(ny) - cy) * DX_MM
    z_m = (np.arange(nz) - z_diaph) * DX_MM
    XX, YY, ZZ = np.meshgrid(x_m, y_m, z_m, indexing="ij")
    rr = np.sqrt(XX ** 2 + YY ** 2)

    solid_mic = (rr <= sc.R_MIC_MM) & (ZZ < 0.0)
    src_np = (rr <= sc.R_DIAPH_MM) & (np.abs(ZZ) < 0.21)
    n_src = int(src_np.sum())
    air_bare = torch.from_numpy((~solid_mic).astype(np.float32)).to(device).contiguous()
    src_t = torch.from_numpy(src_np).to(device)

    res_b = sim_run(air_bare, src_t, sponge_base) / n_src
    norm0_b = np.mean(np.abs(res_b[:, 0])) / ref_spec[0]
    bare_db = 20 * np.log10(np.abs(res_b) / (norm0_b * ref_spec[None, :]) + 1e-12)
    bare_obj, bare_m = score_weighted(bare_db, freqs)
    print(f"Bare 1\" (-90..+90): obj={bare_obj:.2f} | {bare_m}", flush=True)

    # Support-free upside-down 45-deg envelope:
    # Flat top at Z_MAX = 30.0 mm with radius R_MIC_MM (11.885 mm), flaring at 45 deg
    # downward to R_MAX = 28.0 mm, and extending down along mic body to Z_MIN = -24.0 mm.
    NR, NZ_C = 8, 10
    R_MAX, Z_MIN, Z_MAX = sc.R_MAX_MM, sc.Z_MIN_MM, sc.Z_MAX_MM
    SIGMA_MAX = sc.SIGMA_MAX

    # Printed 2-perimeter PETG bore sleeve around the mic body (z in [Z_MIN, 0)).
    # Starts at R_MIC_MM to avoid a sub-voxel (<0.4 mm) clearance slit on the FDTD grid.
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
    gp = torch.stack([zn, rn], dim=-1).view(1, nx * ny, nz, 2)

    print(f"Foam model: sigma_min={sigma_min:g}, sigma_max={SIGMA_MAX:g}, bore_sleeve={include_bore_sleeve}", flush=True)

    def eval_ctrl(ctrl):
        ctrl = np.clip(ctrl, sigma_min, SIGMA_MAX)
        c_t = torch.from_numpy(ctrl.astype(np.float32)).to(device).view(1, 1, NR, NZ_C)
        samp = F.grid_sample(c_t, gp, mode="bilinear", align_corners=True).view(nx, ny, nz)
        foam = torch.where(in_env, samp, torch.zeros_like(samp))
        res = sim_run(air_foam, src_t, (sponge_base + foam).contiguous()) / n_src
        norm0 = np.mean(np.abs(res[:, 0])) / ref_spec[0]
        db = 20 * np.log10(np.abs(res) / (norm0 * ref_spec[None, :]) + 1e-12)
        obj, m = score_weighted(db, freqs)
        return obj, m, db, ctrl, foam

    ckpt_path = os.path.join(ROOT, "results", "overnight_foam_ckpt.json")
    plot_path = os.path.join(ROOT, "figures", "overnight_foam_best.png")
    os.makedirs(os.path.dirname(ckpt_path), exist_ok=True)
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    if args.eval_only:
        with open(ckpt_path) as f:
            ck = json.load(f)
        best_ctrl = np.array(ck["best_ctrl"])
        best_obj, best_m, best_db, best_ctrl, foam_t = eval_ctrl(best_ctrl)
        history = ck["history"]
        save_progress_plot(
            foam_t[:, cy, :].cpu().numpy().T,
            solid_mic[:, cy, :].T,
            solid_bore[:, cy, :].T,
            in_env[:, cy, :].cpu().numpy().T,
            x_m, z_m, freqs, thetas, bare_db, best_db, bare_m, best_m, history, plot_path,
            sigma_min=sigma_min, cx=cx, z_diaph=z_diaph,
        )
        print(f"Eval-only: obj={best_obj:.3f} | {best_m} -> saved {plot_path}", flush=True)
        return
    if args.resume and os.path.isfile(ckpt_path):
        with open(ckpt_path) as f:
            ck = json.load(f)
        best_ctrl = np.array(ck["best_ctrl"])
        best_obj, best_m, best_db, best_ctrl, _ = eval_ctrl(best_ctrl)
        history = ck["history"]
        pop = [(best_obj, best_ctrl, best_m, best_db)]
        print(f"Resumed from {ckpt_path} at eval {len(history)}, best_obj={best_obj:.2f}", flush=True)
    else:
        history = []
        pop = []
        # Initial seeds (seed 0 = uniform minimum-density support lattice)
        seed_hi = min(SIGMA_MAX, max(0.12, sigma_min + 0.05))
        for i in range(min(8, args.max_evals)):
            c = np.full((NR, NZ_C), sigma_min) if i == 0 else rng.uniform(sigma_min, seed_hi, size=(NR, NZ_C))
            obj, m, db, c, _ = eval_ctrl(c)
            pop.append((obj, c, m, db))
            pop.sort(key=lambda x: x[0])
            history.append(pop[0][0])

    t_start = time.perf_counter()
    deadline = t_start + args.hours * 3600.0
    eval_count = len(history)

    while eval_count < args.max_evals and time.perf_counter() < deadline:
        parent = pop[eval_count % min(6, len(pop))][1]
        # Annealed multi-scale mutation
        prog = min(1.0, (time.perf_counter() - t_start) / max(1.0, args.hours * 3600.0))
        sm = 0.05 * (1.0 - 0.7 * prog)
        child = parent.copy()
        mode = rng.random()
        if mode < 0.35:
            child[rng.integers(0, NR), rng.integers(0, NZ_C)] += float(rng.normal(0.0, sm * 1.8))
        elif mode < 0.75:
            mask = rng.random((NR, NZ_C)) < 0.30
            child[mask] += rng.normal(0.0, sm, size=int(mask.sum()))
        else:
            # Smooth 2-D block perturbation
            ir0, iz0 = rng.integers(0, NR - 1), rng.integers(0, NZ_C - 1)
            child[ir0:ir0+2, iz0:iz0+2] += float(rng.normal(0.0, sm))

        obj, m, db, child, _ = eval_ctrl(child)
        eval_count += 1
        if len(pop) < 12 or obj < pop[-1][0]:
            pop.append((obj, child, m, db))
            pop.sort(key=lambda x: x[0])
            pop = pop[:12]
        history.append(pop[0][0])

        if obj == pop[0][0]:
            print(f"[eval {eval_count:5d}] NEW BEST obj={obj:.3f} | <=15k: spr={m['max_spread_15k_db']:.2f}, err={m['max_flat_15k_db']:.2f} | <=20k: spr={m['max_spread_20k_db']:.2f}", flush=True)

        if eval_count % 25 == 0 or eval_count == args.max_evals:
            best_obj, best_ctrl, best_m, best_db = pop[0]
            _, _, _, _, foam_t = eval_ctrl(best_ctrl)
            foam_2d = foam_t[:, cy, :].cpu().numpy().T
            solid_2d = solid_mic[:, cy, :].T
            bore_2d = solid_bore[:, cy, :].T
            env_2d = in_env[:, cy, :].cpu().numpy().T
            save_progress_plot(foam_2d, solid_2d, bore_2d, env_2d, x_m, z_m, freqs, thetas, bare_db, best_db, bare_m, best_m, history, plot_path, sigma_min=sigma_min, cx=cx, z_diaph=z_diaph)
            with open(ckpt_path, "w") as f:
                json.dump({
                    "evals": eval_count,
                    "sigma_min": sigma_min,
                    "include_bore_sleeve": include_bore_sleeve,
                    "best_obj": best_obj,
                    "best_metrics": best_m,
                    "best_ctrl": best_ctrl.tolist(),
                    "history": history,
                }, f, indent=2)

    best_obj, best_ctrl, best_m, best_db = pop[0]
    _, _, _, _, foam_t = eval_ctrl(best_ctrl)
    env_2d = in_env[:, cy, :].cpu().numpy().T
    save_progress_plot(foam_t[:, cy, :].cpu().numpy().T, solid_mic[:, cy, :].T, solid_bore[:, cy, :].T, env_2d, x_m, z_m, freqs, thetas, bare_db, best_db, bare_m, best_m, history, plot_path, sigma_min=sigma_min, cx=cx, z_diaph=z_diaph)
    with open(ckpt_path, "w") as f:
        json.dump({
            "evals": eval_count,
            "sigma_min": sigma_min,
            "include_bore_sleeve": include_bore_sleeve,
            "best_obj": best_obj,
            "best_metrics": best_m,
            "best_ctrl": best_ctrl.tolist(),
            "history": history,
        }, f, indent=2)
    print(f"Done ({eval_count} evals in {(time.perf_counter()-t_start)/60:.1f} min). Best obj={best_obj:.3f}")


if __name__ == "__main__":
    main()
