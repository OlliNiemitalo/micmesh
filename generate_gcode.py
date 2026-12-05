#!/usr/bin/env python3
"""Direct G-code generator for Original Prusa i3 MK3S/MK3S+ (0.4 mm nozzle,
Prusament PETG) from the overnight optimized graded-foam checkpoint
(.tmp/overnight_foam_ckpt.json).

Support-aware bar scheduling:
  - Layer 0 (build plate) prints the flat-top base circle (r = 11.885 mm).
  - For every layer k >= 1, EVERY bar segment's START point is strictly placed
    on top of an actual printed bar (or inner bore sleeve) from layer k - 1.
    Zero mid-air bar starts!
  - Only the END of a bar cantilevers outward (capped at MAX_CANTILEVER) past
    its last supporting bar to reach the next layer's grid lines, allowing the
    radius to flare progressively from 11.885 mm to 28.0 mm with no supports.
  - Alternates bar print direction across adjacent bars / layers so both + and -
    sides of the circle grow symmetrically; bore-split bars always start at the
    solid bore sleeve and print outward.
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

BED_CX = 125.0
BED_CY = 105.0

FILAMENT_D = 1.75
FILAMENT_AREA = math.pi * (0.5 * FILAMENT_D) ** 2

R_MIC_MM = 11.885
R_MAX = 28.0
Z_MIN = -24.0
Z_MAX = 30.0
TOTAL_H = Z_MAX - Z_MIN  # 54.0 mm

FIRST_LAYER_H = 0.20
LAYER_H = 0.25
PITCH = 1.5
W_MIN = 0.33
W_MAX = 0.80
SIGMA_W_MAX = 0.20  # must match sim_core.SIGMA_W_MAX

# Maximum cantilever extension at a bar's END past its last support crossing.
# 0.95 mm lets a bar cleanly cross the next half-pitch (0.75 mm) grid line
# (+0.20 mm landing margin) so the next layer can start squarely on top of it.
MAX_CANTILEVER = 0.95

SPEED_FIRST = 1200.0
SPEED_BAR = 1500.0
SPEED_WALL = 2100.0
SPEED_TRAVEL = 10800.0
SPEED_Z = 720.0
SPEED_RETRACT = 2100.0
RETRACT_LEN = 1.0
Z_HOP = 0.20


def e_per_mm(width: float, height: float) -> float:
    if width >= height:
        area = (width - height) * height + math.pi * (0.5 * height) ** 2
    else:
        area = math.pi * (0.5 * width) * (0.5 * height)
    return area / FILAMENT_AREA


def eval_width(px: float, py: float, zc_m: float, c_cpu: torch.Tensor, sigma_min: float = 0.0) -> float:
    rn = (math.hypot(px, py) / R_MAX) * 2.0 - 1.0
    zn = ((zc_m - Z_MIN) / (Z_MAX - Z_MIN)) * 2.0 - 1.0
    sv = float(
        F.grid_sample(
            c_cpu,
            torch.tensor([[[[zn, rn]]]], dtype=torch.float32),
            mode="bilinear",
            align_corners=True,
        ).item()
    )
    denom = max(1e-6, SIGMA_W_MAX - sigma_min)
    frac = min(1.0, max(0.0, (sv - sigma_min) / denom))
    return W_MIN + frac * (W_MAX - W_MIN)


def layer_grid_lines(r_lim: float, layer_k: int) -> list[tuple[int, float]]:
    """Return list of (m, c_off) where c_off = m*PITCH + offset."""
    pair_idx = layer_k // 2
    offset = (0.5 * PITCH) if (pair_idx % 2 == 1) else 0.0
    m_max = int(math.floor((r_lim - offset) / PITCH))
    m_min = int(math.ceil((-r_lim - offset) / PITCH))
    return [(m, m * PITCH + offset) for m in range(m_min, m_max + 1)]


def symmetric_bar_dir(m: int, layer_k: int) -> bool:
    """Choose print direction (True = - -> +, False = + -> -) with exact
    alternation in z (every 4-layer cycle) and 180-deg rotational symmetry
    between +c_off and -c_off on every layer.
    """
    pair_idx = layer_k // 2
    cycle = (layer_k // 4) % 2
    if pair_idx % 2 == 1:
        # offset = 0.5*PITCH: mirror of m is (-m - 1), which already has opposite parity
        return ((m + cycle) % 2) == 0
    else:
        # offset = 0.0: mirror of +m is -m; flip sign for m < 0 for exact 180-deg symmetry
        if m > 0:
            return ((m + cycle) % 2) == 0
        elif m < 0:
            return (((-m) + cycle) % 2) != 0
        else:
            return cycle == 0


def find_supports_for_bar(
    c_off: float,
    s_lo_target: float,
    s_hi_target: float,
    prev_bars: list[tuple[float, float, float]],  # (prev_c, prev_s_lo, prev_s_hi)
    prev_has_bore: bool,
    r_bore_in: float,
    r_bore_out: float,
    prev_has_outer_ring: bool,
    prev_r_ring: float,
) -> list[float]:
    """Return sorted coordinate values `s` along this bar (at perpendicular offset `c_off`)
    that lie on top of an actual printed feature from the previous layer.
    """
    sups: list[float] = []
    for prev_c, prev_s_lo, prev_s_hi in prev_bars:
        if prev_s_lo - 0.12 <= c_off <= prev_s_hi + 0.12:
            if s_lo_target - 0.25 <= prev_c <= s_hi_target + 0.25:
                sups.append(prev_c)

    if prev_has_bore and abs(c_off) <= r_bore_out - 0.05:
        r_mid = 0.5 * (r_bore_in + r_bore_out)
        if abs(c_off) < r_mid:
            s_b = math.sqrt(r_mid * r_mid - c_off * c_off)
            for sb in (-s_b, s_b):
                if s_lo_target - 0.5 <= sb <= s_hi_target + 0.5:
                    sups.append(sb)

    if prev_has_outer_ring and abs(c_off) < prev_r_ring - 0.05:
        s_r = math.sqrt(prev_r_ring * prev_r_ring - c_off * c_off)
        for sr in (-s_r, s_r):
            if s_lo_target - 0.5 <= sr <= s_hi_target + 0.5:
                sups.append(sr)

    sups.sort()
    return sups


class GCodeWriter:
    def __init__(self):
        self.lines: list[str] = []
        self.x = 100.0
        self.y = -3.0
        self.z = 0.20
        self.retracted = False
        self.total_e = 0.0
        self.total_time_s = 0.0
        self.max_vol_flow = 0.0
        self.last_w = -1.0

    def emit(self, s: str):
        self.lines.append(s)

    def retract(self):
        if not self.retracted:
            self.emit(f"G1 E-{RETRACT_LEN:.4f} F{SPEED_RETRACT:.0f}")
            self.total_time_s += RETRACT_LEN / (SPEED_RETRACT / 60.0)
            self.retracted = True

    def unretract(self):
        if self.retracted:
            self.emit(f"G1 E{RETRACT_LEN:.4f} F{SPEED_RETRACT:.0f}")
            self.total_time_s += RETRACT_LEN / (SPEED_RETRACT / 60.0)
            self.retracted = False

    def travel_to(self, x: float, y: float, z: float, hop: bool = True):
        dx = x - self.x
        dy = y - self.y
        dist = math.hypot(dx, dy)
        if dist < 1e-4 and abs(z - self.z) < 1e-4:
            return
        need_retract = dist > 1.8
        if need_retract:
            self.retract()
        if hop and need_retract:
            zh = max(self.z, z) + Z_HOP
            self.emit(f"G1 Z{zh:.3f} F{SPEED_Z:.0f}")
            self.total_time_s += abs(zh - self.z) / (SPEED_Z / 60.0)
            self.z = zh
        self.emit(f"G1 X{x:.3f} Y{y:.3f} F{SPEED_TRAVEL:.0f}")
        self.total_time_s += dist / (SPEED_TRAVEL / 60.0)
        self.x, self.y = x, y
        if abs(z - self.z) > 1e-4:
            self.emit(f"G1 Z{z:.3f} F{SPEED_Z:.0f}")
            self.total_time_s += abs(z - self.z) / (SPEED_Z / 60.0)
            self.z = z
        if need_retract:
            self.unretract()

    def extrude_to(self, x: float, y: float, width: float, height: float, feed: float):
        dx = x - self.x
        dy = y - self.y
        dist = math.hypot(dx, dy)
        if dist < 1e-4:
            return
        if self.retracted:
            self.unretract()
        if abs(width - self.last_w) > 0.015:
            self.emit(f";WIDTH:{width:.4f}")
            self.last_w = width
        de = e_per_mm(width, height) * dist
        vol_flow = (de * FILAMENT_AREA) / (dist / (feed / 60.0))
        if vol_flow > self.max_vol_flow:
            self.max_vol_flow = vol_flow
        self.emit(f"G1 X{x:.3f} Y{y:.3f} E{de:.5f} F{feed:.0f}")
        self.total_e += de
        self.total_time_s += dist / (feed / 60.0)
        self.x, self.y = x, y

    def draw_circle(self, r: float, z: float, width: float, height: float, feed: float, n_seg: int = 96):
        ang = np.linspace(0.0, 2.0 * math.pi, n_seg + 1)
        x0 = BED_CX + r * math.cos(ang[0])
        y0 = BED_CY + r * math.sin(ang[0])
        self.travel_to(x0, y0, z, hop=True)
        for a in ang[1:]:
            self.extrude_to(BED_CX + r * math.cos(a), BED_CY + r * math.sin(a), width, height, feed)


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(root, "results", "overnight_foam_ckpt.json")) as f:
        ck = json.load(f)
    sigma_min = float(ck.get("sigma_min", 0.0))
    best_ctrl = np.array(ck["best_ctrl"], dtype=np.float32)
    c_cpu = torch.from_numpy(best_ctrl).view(1, 1, best_ctrl.shape[0], best_ctrl.shape[1])

    layer_zs: list[tuple[float, float]] = [(FIRST_LAYER_H, FIRST_LAYER_H)]
    z_cur = FIRST_LAYER_H
    while z_cur + LAYER_H <= TOTAL_H + 1e-6:
        z_cur += LAYER_H
        layer_zs.append((round(z_cur, 4), LAYER_H))

    g = GCodeWriter()

    x_min = BED_CX - R_MAX - 2.0
    y_min = BED_CY - R_MAX - 2.0
    w_box = 2.0 * (R_MAX + 2.0)
    g.emit("; Direct G-code for B&K 1\" Overnight Optimized Graded Acoustic Grating")
    g.emit(f"; Target: Prusa i3 MK3S/MK3S+ (0.4 mm nozzle, Prusament PETG, {len(layer_zs)} layers)")
    g.emit(f"; Support-aware: every bar starts on previous-layer support; ends cantilever <= {MAX_CANTILEVER:.2f} mm")
    g.emit(f"; Width mapping: sigma in [{sigma_min:g}, {SIGMA_W_MAX:g}] -> [{W_MIN:.2f}, {W_MAX:.2f}] mm")
    g.emit("M201 X1000 Y1000 Z200 E5000 ; sets maximum accelerations, mm/sec^2")
    g.emit("M203 X200 Y200 Z12 E120 ; sets maximum feedrates, mm/sec")
    g.emit("M204 S1250 T1250 ; sets acceleration (S) and retract acceleration (T)")
    g.emit("M205 X8.00 Y8.00 Z0.40 E4.50 ; sets jerk limits, mm/sec")
    g.emit("M205 S0 T0")
    g.emit('M862.3 P "MK3S" ; printer model check')
    g.emit("M862.1 P0.4 ; nozzle diameter check")
    g.emit("M115 U3.14.0 ; tell printer latest fw version")
    g.emit("G90 ; use absolute coordinates")
    g.emit("M83 ; extruder relative mode")
    g.emit("M104 S240 ; set first-layer extruder temp")
    g.emit("M140 S85 ; set first-layer bed temp")
    g.emit("M190 S85 ; wait for bed temp")
    g.emit("M109 S240 ; wait for extruder temp")
    g.emit("G28 W ; home all without mesh bed level")
    g.emit(f"G80 X{x_min:.3f} Y{y_min:.3f} W{w_box:.3f} H{w_box:.3f} ; mesh bed levelling")
    g.emit("G1 Z0.2 F720")
    g.emit("G1 Y-3 F1000 ; go outside print area")
    g.emit("G92 E0")
    g.emit("G1 X60 E9 F1000 ; intro line")
    g.emit("G1 X100 E12.5 F1000 ; intro line")
    g.emit("G92 E0")
    g.emit("M221 S95")
    g.emit("G21 ; set units to millimeters")
    g.emit("G90 ; use absolute coordinates")
    g.emit("M83 ; use relative distances for extrusion")
    g.emit("M900 K0.08 ; Filament gcode LA 1.5")
    g.emit("M900 K45 ; Filament gcode LA 1.0")
    g.emit("M107 ; fan off for first 3 layers")

    r_bore_in = 12.00
    wall_w = 0.45
    r_bore_out = r_bore_in + 2.0 * wall_w  # 12.90 mm

    prev_bars: list[tuple[float, float, float]] = []
    prev_has_bore = False
    prev_has_outer_ring = False
    prev_r_ring = 0.0

    total_bars = 0
    unsupported_starts = 0
    max_cantilever_used = 0.0
    radius_by_z: list[tuple[float, float, float]] = []
    xz_profile_pts: list[tuple[float, float, float]] = []

    for k, (z_top, lh) in enumerate(layer_zs):
        zc_p = z_top - 0.5 * lh
        zc_m = Z_MAX - zc_p
        r_out_target = min(R_MAX, R_MIC_MM + max(0.0, Z_MAX - zc_m))
        has_bore = (zc_m < 0.0)

        g.emit(";LAYER_CHANGE")
        g.emit(f";Z:{z_top:.3f}")
        g.emit(f";HEIGHT:{lh:.3f}")
        g.emit("G92 E0.0")
        g.last_w = -1.0

        if k == 1:
            g.emit("M104 S250 ; set extruder temp")
            g.emit("M140 S90 ; set bed temp")
        elif k == 3:
            g.emit("M106 S77 ; fan 30%")
        elif k == 4:
            g.emit("M106 S102 ; fan 40%")

        has_outer_ring = False
        r_ring = 0.0
        if k == 0:
            g.emit("M204 S800")
            g.emit(";TYPE:Skirt/Brim")
            g.draw_circle(r_out_target + 2.5, z_top, 0.45, lh, SPEED_FIRST, n_seg=96)

        if has_bore:
            g.emit("M204 S800")
            g.emit(";TYPE:External perimeter")
            g.draw_circle(r_bore_in + 0.5 * wall_w, z_top, wall_w, lh, SPEED_WALL, n_seg=96)
            g.emit(";TYPE:Perimeter")
            g.draw_circle(r_bore_in + 1.5 * wall_w, z_top, wall_w, lh, SPEED_WALL, n_seg=96)

        is_x = (k % 2 == 0)
        r_bar_lim = r_out_target - 0.20
        c_offs = layer_grid_lines(r_bar_lim, k)

        if k + 1 < len(layer_zs):
            zc_p_next = layer_zs[k + 1][0] - 0.5 * layer_zs[k + 1][1]
            r_next = min(R_MAX, R_MIC_MM + max(0.0, zc_p_next)) - 0.20
            next_grid = [c for _, c in layer_grid_lines(r_next, k + 1)]
        else:
            next_grid = []

        directed_segs: list[tuple[float, float, float]] = []
        for m_idx, c_off in c_offs:
            hs = math.sqrt(max(0.0, r_bar_lim * r_bar_lim - c_off * c_off))
            if hs < 0.8:
                continue

            if has_bore and abs(c_off) < r_bore_out - 0.225:
                # Exact centerline of outer bore perimeter (r = r_bore_in + 1.5*wall_w = 12.675 mm)
                r_anchor = r_bore_in + 1.5 * wall_w
                hb = math.sqrt(max(0.0, r_anchor * r_anchor - c_off * c_off))
                raw_spans = []
                if hs - hb >= 0.8:
                    if prev_has_bore:
                        # Previous layer has bore sleeve directly underneath: start on bore, print outward
                        raw_spans.append((-hb, -hs, "bore_out"))
                        raw_spans.append((hb, hs, "bore_out"))
                    else:
                        # First bore layer: start on prev-layer outer bar, print inward into new bore ring
                        raw_spans.append((-hs, -hb, "bore_in"))
                        raw_spans.append((hs, hb, "bore_in"))
            else:
                go_pos = symmetric_bar_dir(m_idx, k)
                raw_spans = [(-hs, hs, "full")] if go_pos else [(hs, -hs, "full")]

            for s_a, s_b, mode in raw_spans:
                slo_t, shi_t = min(s_a, s_b), max(s_a, s_b)
                if k == 0:
                    directed_segs.append((c_off, s_a, s_b))
                    continue

                sups = find_supports_for_bar(
                    c_off, slo_t, shi_t, prev_bars,
                    prev_has_bore, r_bore_in, r_bore_out,
                    prev_has_outer_ring, prev_r_ring,
                )
                if len(sups) == 0:
                    continue

                if mode == "bore_out":
                    go_pos = (s_b > s_a)
                    s_start = s_a
                    if go_pos:
                        s_last_sup = max(s_start, sups[-1])
                        s_end = min(s_b, s_last_sup + MAX_CANTILEVER)
                        reach = [g_l for g_l in next_grid if s_last_sup < g_l <= s_last_sup + MAX_CANTILEVER and g_l <= s_b + 0.25]
                        if reach:
                            s_end = max(s_end, min(reach[-1] + 0.20, s_last_sup + MAX_CANTILEVER))
                    else:
                        s_last_sup = min(s_start, sups[0])
                        s_end = max(s_b, s_last_sup - MAX_CANTILEVER)
                        reach = [g_l for g_l in next_grid if s_last_sup - MAX_CANTILEVER <= g_l < s_last_sup and g_l >= s_b - 0.25]
                        if reach:
                            s_end = min(s_end, max(reach[0] - 0.20, s_last_sup - MAX_CANTILEVER))
                elif mode == "bore_in":
                    # Start on outermost previous-layer bar support, end cleanly on bore ring (s_b)
                    s_start = sups[0] if s_b > s_a else sups[-1]
                    s_end = s_b
                else:
                    if len(sups) < 2 and (sups[-1] - sups[0]) < 0.1:
                        continue
                    go_pos = (s_b > s_a)
                    if go_pos:
                        s_start = sups[0]
                        s_last_sup = sups[-1]
                        s_end = min(s_b, s_last_sup + MAX_CANTILEVER)
                        reach = [g_l for g_l in next_grid if s_last_sup < g_l <= s_last_sup + MAX_CANTILEVER and g_l <= s_b + 0.25]
                        if reach:
                            s_end = max(s_end, min(reach[-1] + 0.20, s_last_sup + MAX_CANTILEVER))
                    else:
                        s_start = sups[-1]
                        s_last_sup = sups[0]
                        s_end = max(s_b, s_last_sup - MAX_CANTILEVER)
                        reach = [g_l for g_l in next_grid if s_last_sup - MAX_CANTILEVER <= g_l < s_last_sup and g_l >= s_b - 0.25]
                        if reach:
                            s_end = min(s_end, max(reach[0] - 0.20, s_last_sup - MAX_CANTILEVER))

                if abs(s_end - s_start) < 0.8:
                    continue

                if mode != "bore_out":
                    if not any(abs(s_start - sp) < 1e-4 for sp in sups):
                        unsupported_starts += 1
                cant = max(0.0, (s_end - sups[-1]) if s_end > s_start else (sups[0] - s_end)) if mode != "bore_in" else 0.0
                if cant > max_cantilever_used:
                    max_cantilever_used = cant

                directed_segs.append((c_off, s_start, s_end))

        feed_bar = SPEED_FIRST if k == 0 else SPEED_BAR
        g.emit("M204 S800")
        g.emit(";TYPE:Internal infill" if k > 0 else ";TYPE:External perimeter")

        cur_bars_for_next: list[tuple[float, float, float]] = []
        actual_max_r = r_bore_out if has_bore else 0.0
        remaining = list(directed_segs)
        while remaining:
            best_i = 0
            best_d = 1e9
            for i_s, (co, ss, se) in enumerate(remaining):
                p0 = (BED_CX + ss, BED_CY + co) if is_x else (BED_CX + co, BED_CY + ss)
                d0 = math.hypot(p0[0] - g.x, p0[1] - g.y)
                if d0 < best_d:
                    best_d, best_i = d0, i_s
            co, s_start, s_end = remaining.pop(best_i)
            total_bars += 1
            slo_a, shi_a = min(s_start, s_end), max(s_start, s_end)
            cur_bars_for_next.append((co, slo_a, shi_a))
            actual_max_r = max(actual_max_r, math.hypot(co, slo_a), math.hypot(co, shi_a))
            if is_x and abs(co) <= 0.8:
                xz_profile_pts.append((slo_a, shi_a, z_top))

            span = abs(s_end - s_start)
            n_sub = max(1, int(math.ceil(span / 0.8)))
            s_pts = np.linspace(s_start, s_end, n_sub + 1)
            x0, y0 = (BED_CX + s_pts[0], BED_CY + co) if is_x else (BED_CX + co, BED_CY + s_pts[0])
            g.travel_to(x0, y0, z_top, hop=(best_d > 3.0))
            for j in range(n_sub):
                sm = 0.5 * (s_pts[j] + s_pts[j + 1])
                px_m, py_m = (sm, co) if is_x else (co, sm)
                wv = eval_width(px_m, py_m, zc_m, c_cpu, sigma_min=sigma_min)
                if k == 0:
                    wv = max(wv, 0.42)
                xn, yn = (BED_CX + s_pts[j + 1], BED_CY + co) if is_x else (BED_CX + co, BED_CY + s_pts[j + 1])
                g.extrude_to(xn, yn, wv, lh, feed_bar)

        radius_by_z.append((z_top, r_out_target, actual_max_r))
        prev_bars = cur_bars_for_next
        prev_has_bore = has_bore
        prev_has_outer_ring = has_outer_ring
        prev_r_ring = r_ring

    g.retract()
    g.emit("M107 ; turn off fan")
    g.emit(";TYPE:Custom")
    z_up1 = min(layer_zs[-1][0] + 1.0, 210.0)
    z_up2 = min(layer_zs[-1][0] + 49.0, 210.0)
    g.emit(f"G1 Z{z_up1:.2f} F720 ; Move print head up")
    g.emit("G1 X0 Y200 F3600 ; park")
    g.emit(f"G1 Z{z_up2:.2f} F720 ; Move print head further up")
    g.emit("G4 ; wait")
    g.emit("M221 S100 ; reset flow")
    g.emit("M900 K0 ; reset LA")
    g.emit("M104 S0 ; turn off temperature")
    g.emit("M140 S0 ; turn off heatbed")
    g.emit("M107 ; turn off fan")
    g.emit("M84 ; disable motors")

    out_path = os.path.join(root, "output", "bk_1in_overnight_mk3s_petg.gcode")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(g.lines) + "\n")

    vol_cm3 = g.total_e * FILAMENT_AREA / 1000.0
    mass_g = vol_cm3 * 1.27
    print(f"Wrote {out_path}")
    print(f"  Layers: {len(layer_zs)} (Z = 0.20 .. {layer_zs[-1][0]:.2f} mm), Total bars: {total_bars}")
    print(f"  Unsupported bar starts: {unsupported_starts} (MUST BE 0)")
    print(f"  Max cantilever at bar ends: {max_cantilever_used:.3f} mm")
    print(f"  Lines of G-code: {len(g.lines):,}")
    print(f"  Filament: {g.total_e/1000.0:.2f} m ({vol_cm3:.2f} cm^3, {mass_g:.1f} g PETG)")
    print(f"  Max volumetric flow: {g.max_vol_flow:.2f} mm^3/s (PETG limit: 8.0)")
    print(f"  Estimated print time: {g.total_time_s/60.0:.1f} min")

    rz = np.array(radius_by_z)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=150)
    axes[0].plot(rz[:, 0], rz[:, 1], "k--", lw=1.6, label="Target 45° radius")
    axes[0].plot(rz[:, 0], rz[:, 2], color="#1f77b4", lw=1.8, label="Actual supported G-code max R")
    axes[0].axvline(30.0, color="r", ls=":", lw=1.0, label="Bore sleeve start (z_print=30 mm)")
    axes[0].set_title("Progressive 45° Flare Growth (Zero Mid-Air Starts)", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("Print Height z_print (mm)")
    axes[0].set_ylabel("Outer Radius (mm)")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    for s0, s1, zp in xz_profile_pts:
        axes[1].plot([s0, s1], [zp, zp], color="#1f77b4", lw=1.2)
    axes[1].plot([-12.45, -12.45], [30.0, 54.0], color="#d62728", lw=2.0, label="Bore sleeve (ID 24 mm)")
    axes[1].plot([12.45, 12.45], [30.0, 54.0], color="#d62728", lw=2.0)
    axes[1].set_title("Printed Bar Profile near y = 0 (Upside-Down)", fontsize=10, fontweight="bold")
    axes[1].set_xlabel("x (mm)")
    axes[1].set_ylabel("z_print (mm, build plate at 0)")
    axes[1].set_aspect("equal")
    axes[1].set_xlim(-30, 30)
    axes[1].set_ylim(-1, 56)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    prof_path = os.path.join(root, "figures", "gcode_support_profile.png")
    os.makedirs(os.path.dirname(prof_path), exist_ok=True)
    fig.savefig(prof_path, dpi=150)
    print(f"Saved {prof_path}")


if __name__ == "__main__":
    main()
