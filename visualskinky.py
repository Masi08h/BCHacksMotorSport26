import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import time
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pygame

LAP_M = 993.85


@dataclass
class WheelCueState:
    blue_led: bool = False
    red_led: bool = False
    buzzer_on: bool = False
    buzzer_freq_hz: int = 1050
    mode_label: str = "POWER"
    brake_led: bool = False


def _smooth_closed_seam_1d(arr: np.ndarray, blend_half: int = 4) -> np.ndarray:
    """Cubic Hermite blend across the end -> start seam, so the closed lap has no kink at the line."""
    n = len(arr)
    if n <= 2 * blend_half + 2:
        return arr.copy()
    out = arr.astype(float).copy()
    seam = list(range(n - 1 - blend_half, n)) + list(range(0, blend_half + 1))
    m = len(seam)
    p0, p1 = out[seam[0]], out[seam[-1]]
    v0 = (out[seam[1]] - out[seam[0]]) * (m - 1)
    v1 = (out[seam[-1]] - out[seam[-2]]) * (m - 1)
    for k, i in enumerate(seam):
        t = k / (m - 1)
        h00 = 2.0 * t**3 - 3.0 * t**2 + 1.0
        h10 = t**3 - 2.0 * t**2 + t
        h01 = -2.0 * t**3 + 3.0 * t**2
        h11 = t**3 - t**2
        out[i] = h00 * p0 + h10 * v0 + h01 * p1 + h11 * v1
    return out


def generate_fallback_track(num_points: int = 500, lap_length_m: float = LAP_M) -> pd.DataFrame:
    """An FS UK-like closed loop, used only when track.csv is missing."""
    t = np.linspace(0.0, 2.0 * np.pi, num_points, endpoint=False)
    x = 135.0 * np.cos(t) + 38.0 * np.cos(2.0 * t - 0.5) - 18.0 * np.sin(3.0 * t)
    z = 95.0 * np.sin(t) + 28.0 * np.sin(2.0 * t + 0.3) + 14.0 * np.cos(3.0 * t)

    dx = np.gradient(x)
    dz = np.gradient(z)
    seg_len = np.hypot(dx, dz)
    cum = np.concatenate([[0.0], np.cumsum(seg_len[:-1])])
    lap_distance_m = cum * (lap_length_m / max(cum[-1] + seg_len[-1], 1e-6))

    ddx = np.gradient(dx)
    ddz = np.gradient(dz)
    curv = np.abs(dx * ddz - dz * ddx) / (np.power(np.hypot(dx, dz), 3) + 1e-6)
    curv_norm = curv / (np.max(curv) + 1e-9)

    sector = np.where(lap_distance_m < lap_length_m / 3.0, 1,
                      np.where(lap_distance_m < 2.0 * lap_length_m / 3.0, 2, 3))

    zone_d = lap_distance_m[curv_norm > 0.42]
    dist_to_zone = np.full(num_points, 120.0)
    if len(zone_d) > 0:
        for i, d in enumerate(lap_distance_m):
            ahead = zone_d[zone_d >= d]
            dist_to_zone[i] = ahead[0] - d if len(ahead) > 0 else (lap_length_m - d) + zone_d[0]

    return pd.DataFrame({
        "lap_distance_m": lap_distance_m,
        "pos_x_m": x,
        "pos_z_m": z,
        "sector": sector,
        "grade_pct": 2.2 * np.sin(t * 2.0) - 1.1 * np.cos(t),
        "curvature_inv_m": curv,
        "ref_speed_kmh": np.clip(158.0 - 82.0 * curv_norm, 55.0, 165.0),
        "braking_zone": np.zeros(num_points, dtype=int),
        "dist_to_next_brake_m": dist_to_zone,
    })


def load_track_df(track_path: Optional[str], lap_length_m: float = LAP_M) -> pd.DataFrame:
    for p in [track_path] if track_path else ["track.csv", os.path.join("data", "track.csv")]:
        if p and os.path.exists(p):
            df = pd.read_csv(p)
            if "lap_distance_m" not in df.columns and {"pos_x_m", "pos_z_m"}.issubset(df.columns):
                dx = np.diff(df["pos_x_m"], prepend=df["pos_x_m"].iloc[0])
                dz = np.diff(df["pos_z_m"], prepend=df["pos_z_m"].iloc[0])
                d = np.cumsum(np.hypot(dx, dz))
                df["lap_distance_m"] = d * (lap_length_m / max(d[-1], 1e-6))
            for col, default in [("sector", 1), ("grade_pct", 0.0), ("curvature_inv_m", 0.01),
                                 ("ref_speed_kmh", 120.0), ("braking_zone", 0), ("dist_to_next_brake_m", 80.0)]:
                if col not in df.columns:
                    df[col] = default
            df = df.sort_values("lap_distance_m").reset_index(drop=True)
            if {"pos_x_m", "pos_z_m"}.issubset(df.columns) and len(df) > 10:
                df["pos_x_m"] = _smooth_closed_seam_1d(df["pos_x_m"].to_numpy(dtype=float))
                df["pos_z_m"] = _smooth_closed_seam_1d(df["pos_z_m"].to_numpy(dtype=float))
            return df
    return generate_fallback_track(lap_length_m=lap_length_m)


def sample_track_at_distance(track_df: pd.DataFrame, dist_m: float, lap_length_m: float = LAP_M) -> Dict[str, float]:
    i = int(np.searchsorted(track_df["lap_distance_m"].values, dist_m % lap_length_m, side="right")) - 1
    row = track_df.iloc[max(0, min(i, len(track_df) - 1))]
    return {
        "pos_x_m": float(row.get("pos_x_m", 0.0)),
        "pos_z_m": float(row.get("pos_z_m", 0.0)),
        "sector": int(row.get("sector", 1)),
        "grade_pct": float(row.get("grade_pct", 0.0)),
        "curvature_inv_m": float(row.get("curvature_inv_m", 0.01)),
        "ref_speed_kmh": float(row.get("ref_speed_kmh", 120.0)),
        "braking_zone": 0,
        "dist_to_next_brake_m": float(row.get("dist_to_next_brake_m", 80.0)),
    }


def evaluate_wheel_cues(telemetry: Dict[str, float], track_info: Dict[str, float],
                        force_mode: Optional[str] = None) -> WheelCueState:
    if force_mode in ("POWER", "COAST"):
        power = force_mode == "POWER"
    elif "lift_cue" in telemetry:
        # Braking is its own state so it never reads as POWER on the wheel.
        if int(telemetry["lift_cue"]) == 0 and float(telemetry.get("brake_pct", 0.0)) > 0.0:
            return WheelCueState(mode_label="BRAKE", brake_led=True)
        power = int(telemetry["lift_cue"]) == 0
    else:
        # Synthetic stint has no strategy cues; fall back to a simple rule.
        power = (float(track_info.get("dist_to_next_brake_m", 999.0)) <= 55.0
                 or (float(telemetry.get("throttle_pct", 0.0)) > 1.0 and float(telemetry.get("dc_power_kw", 0.0)) > 1.0))
    if power:
        return WheelCueState(blue_led=True, mode_label="POWER")
    return WheelCueState(red_led=True, buzzer_on=True, mode_label="COAST")


class BuzzerAudioEngine:
    """Looping square-wave tone on the laptop speakers; silently disabled when there is no audio device."""

    def __init__(self) -> None:
        self.channel: Optional[pygame.mixer.Channel] = None
        self.current_freq: Optional[int] = None
        self.sounds: Dict[int, pygame.mixer.Sound] = {}
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=22050, size=-16, channels=1, buffer=512)
            self.channel = pygame.mixer.Channel(0)
        except Exception:
            pass

    def _sound(self, freq_hz: int) -> pygame.mixer.Sound:
        if freq_hz not in self.sounds:
            sr, dur = 22050, 0.25
            t = np.linspace(0, dur, int(sr * dur), endpoint=False)
            wave = 0.22 * np.sign(np.sin(2.0 * np.pi * freq_hz * t))
            env = np.clip(np.minimum(t / 0.01, (dur - t) / 0.01), 0.0, 1.0)  # 10 ms ramps, no clicks at the loop seam
            self.sounds[freq_hz] = pygame.mixer.Sound(buffer=(wave * env * 32767).astype(np.int16).tobytes())
        return self.sounds[freq_hz]

    def update(self, active: bool, freq_hz: int, mute: bool = False) -> None:
        if self.channel is None:
            return
        if mute or not active:
            if self.channel.get_busy():
                self.channel.stop()
            self.current_freq = None
            return
        if not self.channel.get_busy() or self.current_freq != freq_hz:
            self.channel.play(self._sound(freq_hz), loops=-1)
            self.current_freq = freq_hz


def build_telemetry_stream(track_df: pd.DataFrame, csv_path: Optional[str] = None,
                           lap_length_m: float = LAP_M) -> List[Dict[str, float]]:
    """Rows of a telemetry CSV, or a synthetic 22-lap stint when there is no file."""
    if csv_path and os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        records: List[Dict[str, float]] = []
        for i, r in df.iterrows():
            dist = float(r.get("lap_distance_m", (i * 4.5) % lap_length_m))
            rec = {
                "time_s": float(r.get("time_s", i * 0.1)),
                "lap": int(r.get("lap", 1)),
                "lap_distance_m": dist,
                "speed_kmh": float(r.get("speed_kmh", 110.0)),
                "throttle_pct": float(r.get("throttle_pct", 70.0)),
                "brake_pct": float(r.get("brake_pct", 0.0)),
                "bus_voltage_v": float(r.get("bus_voltage_v", 495.0)),
                "soc_pct": float(r.get("soc_pct", 55.0)),
                "dc_power_kw": float(r.get("dc_power_kw", 42.0)),
                "cum_energy_kwh": float(r.get("cum_energy_kwh", 0.0)),
                "_track": sample_track_at_distance(track_df, dist, lap_length_m),
            }
            if "lift_cue" in df.columns:  # sim_laps/ from simulate.py
                rec["lift_cue"] = int(r["lift_cue"])
                rec["total_laps"] = int(r.get("total_laps", 22))
            elif "lift_and_coast_active" in df.columns:  # race-log format: play the cue stored in the file
                rec["lift_cue"] = int(r["lift_and_coast_active"])
                rec["total_laps"] = int(df["lap"].max())
            records.append(rec)
        if records:
            return records

    dt = 0.1
    stream: List[Dict[str, float]] = []
    lap, lap_dist, total_dist, time_s = 1, 0.0, 0.0, 0.0
    speed, soc, energy_kwh = 92.0, 88.0, 0.0
    while lap <= 22:
        t_info = sample_track_at_distance(track_df, lap_dist, lap_length_m)
        target_soc = 88.0 - 81.5 * (total_dist / (22.0 * lap_length_m))
        if t_info["dist_to_next_brake_m"] <= 55.0:
            target_spd = min(158.0, t_info["ref_speed_kmh"] + 12.0)
            throttle = 82.0 if speed < target_spd else 48.0
            speed = max(62.0, min(160.0, speed + (14.0 if speed < target_spd else -1.5) * dt))
            power_kw = min(74.0, max(18.0, (throttle / 100.0) * 64.0 + 3.5 * math.sin(time_s * 1.3)))
        else:
            throttle = 0.0
            speed = max(62.0, min(160.0, speed - (4.2 + 0.025 * max(0.0, speed - 60.0)) * dt))
            power_kw = 0.0

        energy_kwh += power_kw * (dt / 3600.0)
        soc = max(2.0, min(100.0, target_soc + 0.6 * math.sin(lap * 0.5) - (energy_kwh / 5.04) * 12.0))
        stream.append({
            "time_s": round(time_s, 2),
            "lap": lap,
            "lap_distance_m": lap_dist,
            "speed_kmh": float(speed),
            "throttle_pct": float(throttle),
            "brake_pct": 0.0,
            "bus_voltage_v": float(392.0 + (soc / 100.0) * (588.0 - 392.0) - power_kw * 0.14),
            "soc_pct": float(soc),
            "dc_power_kw": float(power_kw),
            "_track": t_info,
        })

        step_m = (speed / 3.6) * dt
        lap_dist += step_m
        total_dist += step_m
        time_s += dt
        if lap_dist >= lap_length_m:
            lap_dist -= lap_length_m
            lap += 1
    return stream


def follow_cue_speed(shown_kmh: float, data_kmh: float, mode: str, dt_s: float) -> float:
    """
    Speed shown on screen, made to obey the cue. test.py's own trace can speed up during a
    COAST cue (it follows the recorded driver when throttle <= 5 %), which looks wrong to a viewer.
      COAST  only slows, at the drag + rolling-resistance rate test.py uses
      POWER  only speeds up, towards (and a little past) the simulated speed
      BRAKE  moves to the simulated speed at ~1.5 g
    """
    if dt_s <= 0.0:
        return shown_kmh
    v = shown_kmh / 3.6
    if mode == "COAST":
        decel = (0.5 * 1.225 * 1.15 * v * v + 0.015 * 295.0 * 9.81) / 295.0  # m/s^2, test.py's CdA / Crr / mass
        return max(0.0, shown_kmh - decel * 3.6 * dt_s)
    if mode == "POWER":
        accel = 35.0 if data_kmh > shown_kmh else 3.0  # km/h/s: ~1 g catching up, a gentle push otherwise
        return min(max(shown_kmh, data_kmh + 15.0), shown_kmh + accel * dt_s)
    step = 53.0 * dt_s
    return shown_kmh + max(-step, min(step, data_kmh - shown_kmh))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _heading_at(track_df: pd.DataFrame, dist_m: float, lap_length_m: float) -> Tuple[float, float]:
    p0 = sample_track_at_distance(track_df, dist_m - 1.5, lap_length_m)
    p1 = sample_track_at_distance(track_df, dist_m + 1.5, lap_length_m)
    dx = p1["pos_x_m"] - p0["pos_x_m"]
    dz = p1["pos_z_m"] - p0["pos_z_m"]
    length = math.hypot(dx, dz)
    if length < 1e-6:
        return 1.0, 0.0
    return dx / length, dz / length


def _world_to_camera(wx: float, wy: float, wz: float, cam_x: float, cam_y: float, cam_z: float,
                     fwd_x: float, fwd_z: float, right_x: float, right_z: float) -> Tuple[float, float, float]:
    """World (x, y-up, z) -> camera (x right, y up, z forward)."""
    dx, dz = wx - cam_x, wz - cam_z
    return dx * right_x + dz * right_z, wy - cam_y, dx * fwd_x + dz * fwd_z


def _project_camera_point(x_cam: float, y_cam: float, z_cam: float, screen_w: int, horizon_y: int,
                          focal_px: float, min_z: float = 0.15, max_coord: float = 24000.0) -> Optional[Tuple[int, int]]:
    """Pin-hole projection. Clamped because pygame misdraws polygons with huge coordinates."""
    if z_cam <= min_z:
        return None
    sx = screen_w * 0.5 + (x_cam * focal_px) / z_cam
    sy = horizon_y - (y_cam * focal_px) / z_cam
    sx = max(-max_coord, min(screen_w + max_coord, sx))
    sy = max(-max_coord, min(max_coord, sy))
    return int(sx), int(sy)


def _projector(cam: Tuple[float, ...], screen_w: int, horizon_y: int, focal_px: float):
    """proj(wx, wy, wz, min_z) for one camera pose."""
    def proj(wx: float, wy: float, wz: float, min_z: float) -> Optional[Tuple[int, int]]:
        return _project_camera_point(*_world_to_camera(wx, wy, wz, *cam), screen_w, horizon_y, focal_px, min_z=min_z)
    return proj


def _draw_sky_and_clouds(surface: pygame.Surface, screen_w: int, horizon_y: int, car_dist_m: float) -> None:
    top_col, bot_col = (46, 126, 224), (162, 214, 250)
    for y in range(0, horizon_y, 4):
        t = y / max(1, horizon_y - 1)
        pygame.draw.rect(surface, tuple(int(lerp(a, b, t)) for a, b in zip(top_col, bot_col)), (0, y, screen_w, 4))

    sun_x, sun_y = int(screen_w * 0.76), 62
    glow = pygame.Surface((180, 180), pygame.SRCALPHA)
    pygame.draw.circle(glow, (255, 240, 175, 55), (90, 90), 76)
    pygame.draw.circle(glow, (255, 244, 195, 110), (90, 90), 48)
    surface.blit(glow, (sun_x - 90, sun_y - 90))
    pygame.draw.circle(surface, (255, 248, 205), (sun_x, sun_y), 26)

    parallax_px = (car_dist_m * 0.45) % (screen_w + 400)
    for base_x, cy, scale in [(140, 68, 1.0), (430, 52, 0.8), (740, 84, 1.15), (1040, 62, 0.9), (1290, 76, 1.0)]:
        cx = int(((base_x - parallax_px) % (screen_w + 360)) - 180)
        puffs = [
            (0, 0, int(34 * scale)),
            (-int(26 * scale), int(6 * scale), int(24 * scale)),
            (int(28 * scale), int(5 * scale), int(26 * scale)),
            (int(10 * scale), -int(10 * scale), int(22 * scale)),
        ]
        for dx, dy, rad in puffs:
            pygame.draw.circle(surface, (238, 245, 255), (cx + dx, cy + dy), rad)
            pygame.draw.circle(surface, (252, 254, 255), (cx + dx, cy + dy - 2), max(4, rad - 4))


def _is_clear_of_track(track_df: pd.DataFrame, wx: float, wz: float, center_dist_m: float,
                       lap_length_m: float, min_clearance_m: float) -> bool:
    """
    Keep tyres off the road: check every track point more than 18 m along the lap (so the tyre's
    own stretch doesn't count) and the stretch either side of it, which matters in tight corners.
    """
    xs = track_df["pos_x_m"].values
    zs = track_df["pos_z_m"].values
    raw = np.abs(track_df["lap_distance_m"].values - center_dist_m % lap_length_m)
    far = np.minimum(raw, lap_length_m - raw) >= 18.0
    if np.any(far) and float(np.min((xs[far] - wx) ** 2 + (zs[far] - wz) ** 2)) < (min_clearance_m + 1.2) ** 2:
        return False

    for offset in np.linspace(-16.0, 16.0, 17):
        if abs(float(offset)) < 4.5:
            continue
        p = sample_track_at_distance(track_df, center_dist_m + float(offset), lap_length_m)
        if math.hypot(wx - p["pos_x_m"], wz - p["pos_z_m"]) < min_clearance_m + 0.8:
            return False
    return True


def _draw_3d_tire_barrier(surface: pygame.Surface, wx: float, wz: float, proj, fwd_x: float, fwd_z: float,
                          right_x: float, right_z: float) -> None:
    outer_r, inner_r, tire_h, segs = 0.50, 0.22, 0.34, 16
    base, top_out, top_in = [], [], []
    for k in range(segs):
        ang = (2.0 * math.pi * k) / segs
        ca, sa = math.cos(ang), math.sin(ang)
        ux, uz = right_x * ca + fwd_x * sa, right_z * ca + fwd_z * sa
        pb = proj(wx + ux * outer_r, 0.0, wz + uz * outer_r, 2.0)
        po = proj(wx + ux * outer_r, tire_h, wz + uz * outer_r, 2.0)
        pi = proj(wx + ux * inner_r, tire_h, wz + uz * inner_r, 2.0)
        if not (pb and po and pi):
            return
        base.append(pb)
        top_out.append(po)
        top_in.append(pi)

    for k in range(segs):
        nk = (k + 1) % segs
        pygame.draw.polygon(surface, (20, 22, 26), [base[k], base[nk], top_out[nk], top_out[k]])
        pygame.draw.line(surface, (58, 64, 74), base[k], top_out[k], 1)
    pygame.draw.polygon(surface, (48, 52, 60), top_out)
    pygame.draw.polygon(surface, (128, 136, 148), top_out, width=1)
    pygame.draw.polygon(surface, (14, 16, 20), top_in)


def _draw_finish_line_and_gantry(surface: pygame.Surface, track_df: pd.DataFrame, car_dist_m: float,
                                 lap_length_m: float, half_road_w: float, kerb_w: float, proj) -> None:
    finish_d = math.floor(car_dist_m / lap_length_m) * lap_length_m
    if finish_d + 4.0 < car_dist_m:
        finish_d += lap_length_m
    if not 3.0 <= finish_d - car_dist_m <= 92.0:
        return

    pt = sample_track_at_distance(track_df, finish_d, lap_length_m)
    tx, tz = _heading_at(track_df, finish_d, lap_length_m)
    nrx, nrz = -tz, tx
    cx_w, cz_w = pt["pos_x_m"], pt["pos_z_m"]

    rows, cols, half_len = 3, 8, 1.25
    grid = []
    for r in range(rows + 1):
        s = (-1.0 + 2.0 * (r / rows)) * half_len
        row = []
        for c in range(cols + 1):
            w = (-1.0 + 2.0 * (c / cols)) * half_road_w
            row.append(proj(cx_w + tx * s + nrx * w, 0.02, cz_w + tz * s + nrz * w, 2.0))
        grid.append(row)
    for r in range(rows):
        for c in range(cols):
            quad = [grid[r][c], grid[r][c + 1], grid[r + 1][c + 1], grid[r + 1][c]]
            if all(quad):
                pygame.draw.polygon(surface, (248, 248, 248) if (r + c) % 2 == 0 else (20, 22, 26), quad)

    span = half_road_w + kerb_w + 0.65
    lx, lz = cx_w - nrx * span, cz_w - nrz * span
    rx, rz = cx_w + nrx * span, cz_w + nrz * span
    tower_h, banner_bot, banner_top = 4.2, 3.25, 4.05
    p_lb, p_lt = proj(lx, 0.0, lz, 2.0), proj(lx, tower_h, lz, 2.0)
    p_rb, p_rt = proj(rx, 0.0, rz, 2.0), proj(rx, tower_h, rz, 2.0)
    banner = [proj(lx, banner_bot, lz, 2.0), proj(rx, banner_bot, rz, 2.0),
              proj(rx, banner_top, rz, 2.0), proj(lx, banner_top, lz, 2.0)]
    if p_lb and p_lt and p_rb and p_rt:
        pygame.draw.line(surface, (215, 222, 232), p_lb, p_lt, 6)
        pygame.draw.line(surface, (215, 222, 232), p_rb, p_rt, 6)
    if all(banner):
        pygame.draw.polygon(surface, (28, 34, 46), banner)
        pygame.draw.polygon(surface, (235, 65, 65), banner, width=3)


def draw_driver_pov_road(surface: pygame.Surface, track_df: pd.DataFrame, car_dist_m: float,
                         lap_length_m: float = LAP_M, screen_w: int = 1240, screen_h: int = 740,
                         horizon_y: int = 260) -> float:
    """Draws the driver's-eye view (sky, road, kerbs, finish gantry, tyre walls); returns steer demand in [-1, 1]."""
    _draw_sky_and_clouds(surface, screen_w, horizon_y, car_dist_m)
    pygame.draw.rect(surface, (52, 148, 56), (0, horizon_y, screen_w, screen_h - horizon_y))
    pygame.draw.line(surface, (130, 175, 205), (0, horizon_y), (screen_w, horizon_y), 2)
    if len(track_df) < 4:
        return 0.0

    cam_y, focal_px, half_road_w, kerb_w = 1.65, 540.0, 4.4, 0.85
    p_cur = sample_track_at_distance(track_df, car_dist_m, lap_length_m)
    cam_x, cam_z = p_cur["pos_x_m"], p_cur["pos_z_m"]
    fwd_x, fwd_z = _heading_at(track_df, car_dist_m, lap_length_m)
    right_x, right_z = -fwd_z, fwd_x
    proj = _projector((cam_x, cam_y, cam_z, fwd_x, fwd_z, right_x, right_z), screen_w, horizon_y, focal_px)

    # Steer towards the heading 18 m ahead.
    ax, az = _heading_at(track_df, car_dist_m + 18.0, lap_length_m)
    turn = math.atan2(fwd_x * az - fwd_z * ax, max(-1.0, min(1.0, fwd_x * ax + fwd_z * az)))
    steer_demand = max(-1.0, min(1.0, turn * 1.65))

    step_m = 3.0
    slices = []
    for i in range(34):
        d0 = car_dist_m - 0.8 + i * step_m
        d1 = d0 + step_m
        pt0 = sample_track_at_distance(track_df, d0, lap_length_m)
        pt1 = sample_track_at_distance(track_df, d1, lap_length_m)
        tx0, tz0 = _heading_at(track_df, d0, lap_length_m)
        tx1, tz1 = _heading_at(track_df, d1, lap_length_m)
        nrx0, nrz0, nrx1, nrz1 = -tz0, tx0, -tz1, tx1

        def quad(w_in: float, w_out: float, side: float) -> Optional[List[Tuple[int, int]]]:
            pts = [proj(pt0["pos_x_m"] + side * nrx0 * w_in, 0.0, pt0["pos_z_m"] + side * nrz0 * w_in, 0.15),
                   proj(pt0["pos_x_m"] + side * nrx0 * w_out, 0.0, pt0["pos_z_m"] + side * nrz0 * w_out, 0.15),
                   proj(pt1["pos_x_m"] + side * nrx1 * w_out, 0.0, pt1["pos_z_m"] + side * nrz1 * w_out, 0.15),
                   proj(pt1["pos_x_m"] + side * nrx1 * w_in, 0.0, pt1["pos_z_m"] + side * nrz1 * w_in, 0.15)]
            return pts if all(pts) else None

        c0 = proj(pt0["pos_x_m"], 0.0, pt0["pos_z_m"], 0.15)
        c1 = proj(pt1["pos_x_m"], 0.0, pt1["pos_z_m"], 0.15)
        stripe = int(max(0.0, d0) // step_m) % 2 == 0
        slices.append((quad(-half_road_w, half_road_w, 1.0),
                       quad(half_road_w, half_road_w + kerb_w, -1.0),
                       quad(half_road_w, half_road_w + kerb_w, 1.0),
                       (225, 45, 45) if stripe else (244, 244, 244),
                       (c0, c1) if (c0 and c1 and stripe) else None))

    for road, l_kerb, r_kerb, kerb_col, centre in reversed(slices):  # far to near
        if road:
            pygame.draw.polygon(surface, (36, 40, 48), road)
        if l_kerb:
            pygame.draw.polygon(surface, kerb_col, l_kerb)
        if r_kerb:
            pygame.draw.polygon(surface, kerb_col, r_kerb)
        if centre:
            pygame.draw.line(surface, (245, 195, 55), centre[0], centre[1], 3)

    # Near slices clip at the camera; extend the tarmac to the bottom edge so sharp turns don't show grass.
    near = [p for road, *_ in slices[:4] if road for p in road]
    if near:
        low = sorted(near, key=lambda p: p[1], reverse=True)[:4]
        left, right, top = min(p[0] for p in low) - 180, max(p[0] for p in low) + 180, min(p[1] for p in low)
        pygame.draw.polygon(surface, (36, 40, 48),
                            [(left, top), (right, top), (right + 240, screen_h + 80), (left - 240, screen_h + 80)])

    _draw_finish_line_and_gantry(surface, track_df, car_dist_m, lap_length_m, half_road_w, kerb_w, proj)

    spacing = 5.0
    base_d = math.floor((car_dist_m + 3.0) / spacing) * spacing
    clearance = half_road_w + kerb_w + 1.45
    for td in [base_d + k * spacing for k in range(18, -1, -1)]:  # far to near
        pt = sample_track_at_distance(track_df, td, lap_length_m)
        tx, tz = _heading_at(track_df, td, lap_length_m)
        for side in (-1.0, 1.0):
            wx = pt["pos_x_m"] + side * -tz * (half_road_w + kerb_w + 0.90)
            wz = pt["pos_z_m"] + side * tx * (half_road_w + kerb_w + 0.90)
            if _is_clear_of_track(track_df, wx, wz, td, lap_length_m, clearance):
                _draw_3d_tire_barrier(surface, wx, wz, proj, fwd_x, fwd_z, right_x, right_z)

    return steer_demand


def draw_f1_cockpit_dashboard(surface: pygame.Surface, screen_w: int, screen_h: int, steer_angle_deg: float) -> None:
    sx = int(max(-18.0, min(18.0, -steer_angle_deg * 0.25)))  # cowling sways against the steering
    left_pod = [(0, screen_h), (0, 460), (260 + sx, 500), (395 + sx, 615), (430 + sx, screen_h)]
    right_pod = [(screen_w, screen_h), (screen_w, 460), (screen_w - 260 + sx, 500), (screen_w - 395 + sx, 615),
                 (screen_w - 430 + sx, screen_h)]
    pygame.draw.polygon(surface, (20, 24, 32), left_pod)
    pygame.draw.polygon(surface, (20, 24, 32), right_pod)
    pygame.draw.lines(surface, (72, 86, 110), False, left_pod[1:4], 3)
    pygame.draw.lines(surface, (72, 86, 110), False, right_pod[1:4], 3)

    shelf = [(0, screen_h), (0, 565), (360 + sx, 545), (screen_w - 360 + sx, 545), (screen_w, 565), (screen_w, screen_h)]
    pygame.draw.polygon(surface, (15, 19, 26), shelf)
    for a, b in zip(shelf[1:4], shelf[2:5]):
        pygame.draw.line(surface, (85, 102, 130), a, b, 3)
    for rx in range(60, screen_w - 40, 110):
        pygame.draw.line(surface, (26, 32, 43), (rx, 562), (rx + 18, screen_h), 2)


def draw_minimap(surface: pygame.Surface, rect: pygame.Rect, track_df: pd.DataFrame, car_x: float, car_z: float,
                 providing_power: bool, font: pygame.font.Font, coast_m: Optional[set] = None) -> None:
    """coast_m: whole track metres where the strategy cues COAST on this lap, drawn red."""
    pygame.draw.rect(surface, (14, 18, 25), rect, border_radius=10)
    pygame.draw.rect(surface, (62, 82, 112), rect, width=2, border_radius=10)
    surface.blit(font.render("MINIMAP — FS UK (90°)", True, (190, 210, 235)), (rect.x + 10, rect.y + 6))

    # Rotated 90 degrees so the long straight runs across the panel.
    xs = -track_df["pos_z_m"].values
    zs = track_df["pos_x_m"].values
    min_x, min_z = float(np.min(xs)), float(np.min(zs))
    pad = 14
    plot_w = max(10, rect.width - 2 * pad)
    plot_h = max(10, rect.height - 32)
    span_x = max(float(np.max(xs)) - min_x, 1e-3)
    span_z = max(float(np.max(zs)) - min_z, 1e-3)
    scale = min(plot_w / span_x, plot_h / span_z)
    off_x = rect.x + pad + (plot_w - span_x * scale) * 0.5
    off_y = rect.y + 24 + (plot_h - span_z * scale) * 0.5

    def to_px(rx: float, rz: float) -> Tuple[int, int]:
        return int(off_x + (rx - min_x) * scale), int(off_y + (rz - min_z) * scale)

    pts = [to_px(float(x), float(z)) for x, z in zip(xs, zs)]
    if len(pts) > 1:
        pygame.draw.lines(surface, (95, 110, 135), True, pts, 4)
    if coast_m:
        dists = track_df["lap_distance_m"].values
        for k in range(len(pts) - 1):
            if int(round(dists[k])) in coast_m:
                pygame.draw.line(surface, (255, 55, 65), pts[k], pts[k + 1], 5)
    if pts:
        pygame.draw.circle(surface, (240, 240, 240), pts[0], 4)

    car = to_px(-car_z, car_x)
    pygame.draw.circle(surface, (35, 170, 255) if providing_power else (255, 55, 65), car, 7)
    pygame.draw.circle(surface, (255, 255, 255), car, 7, width=2)


def draw_steering_wheel_and_dashboard(surface: pygame.Surface, cx: int, cy: int, telemetry: Dict[str, float],
                                      track_info: Dict[str, float], cues: WheelCueState, steer_angle_deg: float,
                                      font_md: pygame.font.Font, font_sm: pygame.font.Font) -> None:
    dash = pygame.Rect(cx - 210, 578, 420, 102)
    pygame.draw.rect(surface, (12, 16, 23), dash, border_radius=10)
    pygame.draw.rect(surface, (62, 82, 112), dash, width=2, border_radius=10)

    surface.blit(font_md.render(f"{telemetry['speed_kmh']:5.1f} km/h", True, (245, 250, 255)), (dash.x + 14, dash.y + 10))
    surface.blit(font_sm.render(
        f"LAP {int(telemetry['lap'])}/{int(telemetry.get('total_laps', 22))} | S{int(track_info['sector'])} | "
        f"{telemetry['lap_distance_m']:5.1f}m | BRAKE IN {track_info['dist_to_next_brake_m']:4.1f}m",
        True, (165, 185, 210)), (dash.x + 14, dash.y + 38))
    volt = telemetry["bus_voltage_v"]
    surface.blit(font_sm.render(
        f"SoC:{telemetry['soc_pct']:4.1f}%  BUS:{volt:5.1f}V  PWR:{telemetry['dc_power_kw']:4.1f}/75kW",
        True, (255, 75, 75) if volt <= 398.0 else (120, 235, 165)), (dash.x + 14, dash.y + 66))

    brk = max(0.0, min(1.0, float(telemetry.get("brake_pct", 0.0)) / 100.0))
    if cues.brake_led:
        brk = max(brk, 0.12)  # light brake taps (0.2-2 %) would otherwise be invisible
    thr = max(0.0, min(1.0, telemetry["throttle_pct"] / 100.0))
    bx = dash.right - 44
    for x, frac, col, label in [(bx, thr, (55, 215, 115), "THR"), (bx - 34, brk, (255, 70, 60), "BRK")]:
        pygame.draw.rect(surface, (28, 36, 50), (x, dash.y + 14, 22, 62), border_radius=4)
        fill_h = int(62 * frac)
        if fill_h > 0:
            pygame.draw.rect(surface, col, (x, dash.y + 14 + (62 - fill_h), 22, fill_h), border_radius=4)
        surface.blit(font_sm.render(label, True, (180, 195, 215)), (x - 1, dash.y + 80))

    # Drawn on its own surface so the whole wheel can be rotated with the steering.
    wheel = pygame.Surface((460, 360), pygame.SRCALPHA)
    wcx, wcy = 230, 185
    body = pygame.Rect(wcx - 175, wcy - 105, 350, 210)
    pygame.draw.rect(wheel, (28, 32, 40), body, border_radius=46)
    pygame.draw.rect(wheel, (85, 96, 115), body, width=5, border_radius=46)
    pygame.draw.rect(wheel, (20, 24, 30), (wcx - 85, wcy - 68, 170, 136), border_radius=18)
    pygame.draw.rect(wheel, (50, 62, 80), (wcx - 85, wcy - 68, 170, 136), width=2, border_radius=18)

    blue_fill, blue_glow = ((35, 170, 255), (120, 215, 255)) if cues.blue_led else ((22, 42, 68), (40, 68, 105))
    for lx in [wcx - 142, wcx + 114]:
        pygame.draw.rect(wheel, blue_fill, (lx, wcy - 54, 28, 108), border_radius=7)
        pygame.draw.rect(wheel, blue_glow, (lx, wcy - 54, 28, 108), width=2, border_radius=7)
    wheel.blit(font_sm.render("BLUE", True, (135, 215, 255)), (wcx - 144, wcy - 76))
    wheel.blit(font_sm.render("BLUE", True, (135, 215, 255)), (wcx + 112, wcy - 76))

    red_fill, red_glow = ((255, 55, 65), (255, 140, 145)) if cues.red_led else ((68, 24, 28), (110, 42, 48))
    for rx in [wcx - 72, wcx + 44]:
        pygame.draw.circle(wheel, red_fill, (rx + 14, wcy - 44), 14)
        pygame.draw.circle(wheel, red_glow, (rx + 14, wcy - 44), 14, width=2)
    wheel.blit(font_sm.render("RED LED", True, (255, 145, 150)), (wcx - 82, wcy - 24))
    wheel.blit(font_sm.render("RED LED", True, (255, 145, 150)), (wcx + 34, wcy - 24))

    # Amber, not red: red already means COAST.
    brake_rect = pygame.Rect(wcx - 85, wcy - 100, 170, 26)
    on = cues.brake_led
    pygame.draw.rect(wheel, (255, 176, 0) if on else (60, 46, 18), brake_rect, border_radius=8)
    pygame.draw.rect(wheel, (255, 226, 130) if on else (105, 85, 40), brake_rect, width=2, border_radius=8)
    txt = font_sm.render("BRAKE", True, (30, 20, 0) if on else (150, 125, 70))
    wheel.blit(txt, txt.get_rect(center=brake_rect.center))

    buz = pygame.Rect(wcx - 64, wcy + 12, 128, 42)
    on = cues.buzzer_on
    pygame.draw.rect(wheel, (255, 195, 40) if on else (38, 42, 52), buz, border_radius=8)
    pygame.draw.rect(wheel, (255, 220, 110) if on else (75, 85, 105), buz, width=2, border_radius=8)
    txt = font_sm.render(f"BUZZER {'ON' if on else 'OFF'}", True, (15, 18, 24) if on else (165, 175, 190))
    wheel.blit(txt, txt.get_rect(center=buz.center))

    rotated = pygame.transform.rotozoom(wheel, -steer_angle_deg, 1.0)
    surface.blit(rotated, rotated.get_rect(center=(cx, cy)))

    col = {"POWER": (35, 170, 255), "BRAKE": (255, 190, 60)}.get(cues.mode_label, (255, 75, 75))
    mode = font_md.render(f"MODE: {cues.mode_label}  ({steer_angle_deg:+.0f}°)", True, col)
    surface.blit(mode, mode.get_rect(center=(cx, dash.bottom + 24)))


def _panel(surface: pygame.Surface, rect: pygame.Rect) -> Tuple[int, int]:
    pygame.draw.rect(surface, (12, 16, 23), rect, border_radius=10)
    pygame.draw.rect(surface, (62, 82, 112), rect, width=2, border_radius=10)
    return rect.x + 12, rect.y + 10


def draw_score_panel(surface: pygame.Surface, rect: pygame.Rect, name: str, ds_index: int, ds_count: int,
                     d: Optional[Dict], weighted: Optional[float], coast_m_this_lap: int,
                     font_md: pygame.font.Font, font_sm: pygame.font.Font) -> None:
    """test.py's score for the dataset being replayed, from sim_laps/scores.json."""
    x, y = _panel(surface, rect)
    surface.blit(font_md.render(f"{name}  ({ds_index + 1}/{max(ds_count, 1)})", True, (230, 238, 250)), (x, y))
    if not d:
        surface.blit(font_sm.render("No score for this file - run simulate.py", True, (155, 172, 195)), (x, y + 30))
        return
    ok_col = (120, 235, 165) if d["passed"] else (255, 75, 75)
    surface.blit(font_md.render(f"SCORE {d['score']:5.2f} / 85", True, ok_col), (x, y + 26))
    surface.blit(font_sm.render("PASS" if d["passed"] else "FAIL", True, ok_col), (x + 220, y + 29))
    coast = f"Coast this lap: {coast_m_this_lap} m"
    lines = [
        (f"Pace {d['pace_45']:5.2f}/45  Energy {d['energy_25']:5.2f}/25", (210, 225, 245)),
        (f"Ergonomics {d['ergonomics_15']:5.2f}/15", (210, 225, 245)),
        (f"Time    {d['orig_time_s']:7.1f} -> {d['time_s']:7.1f} s ({d['time_s'] - d['orig_time_s']:+.1f})",
         (155, 172, 195)),
        (f"End SoC {d['orig_soc_pct']:6.1f} -> {d['soc_pct']:6.1f} %", (155, 172, 195)),
        (f"Min V {d['min_voltage_v']:.0f}  Chatter {d['chatter']}  Timing F1 {d['spatial_f1']:.2f}", (155, 172, 195)),
        (f"{coast}   All 5 weighted: {weighted:.2f}" if weighted is not None else coast, (255, 140, 145)),
    ]
    if not d["passed"]:
        lines.insert(0, (f"-> {d['failure']}", (255, 75, 75)))
    for i, (txt, col) in enumerate(lines):
        surface.blit(font_sm.render(txt, True, col), (x, y + 56 + i * 21))


class BatteryWarning:
    """
    Low-battery / low-voltage warning that can't flicker on noisy sensors (the judges' noisy lap
    swings 392.8-394.5 V): voltage is smoothed, the warning comes on at once, and goes off only
    after HOLD_S seconds of race time clear.
    """
    HOLD_S = 3.0

    def __init__(self) -> None:
        self.v_filt: Optional[float] = None
        self.level = 0  # 0 none, 1 low SoC, 2 voltage near cutoff
        self.clear_for = 0.0

    def reset(self) -> None:
        self.__init__()

    def update(self, soc_pct: float, volt_v: float, race_dt_s: float) -> int:
        a = 1.0 - math.exp(-max(race_dt_s, 0.0) / 0.5)  # 0.5 s time constant, independent of frame rate
        self.v_filt = volt_v if self.v_filt is None else self.v_filt + a * (volt_v - self.v_filt)
        want = 2 if self.v_filt < 397.0 else (1 if soc_pct < 5.0 else 0)
        if want >= self.level:
            self.level, self.clear_for = want, 0.0
        else:
            self.clear_for += race_dt_s
            if self.clear_for >= self.HOLD_S:
                self.level, self.clear_for = want, 0.0
        return self.level


def draw_battery_warning(surface: pygame.Surface, warn: BatteryWarning, soc_pct: float, font: pygame.font.Font) -> None:
    if warn.level == 2:
        text, col = f"VOLTAGE {warn.v_filt:.0f} V - NEAR 392 V CUTOFF", (255, 75, 75)
    elif warn.level == 1:
        text, col = f"LOW BATTERY {soc_pct:.1f}% - SAVE ENERGY", (255, 190, 60)
    else:
        return
    r = pygame.Rect(440, 16, 420, 40)
    pygame.draw.rect(surface, (30, 14, 16), r, border_radius=10)
    pygame.draw.rect(surface, col, r, width=3, border_radius=10)
    s = font.render(text, True, col)
    surface.blit(s, s.get_rect(center=r.center))


class Esp32Link:
    """
    Mirrors the wheel state to the ESP32 (firmware/wheel_receiver/wheel_receiver.ino) over USB serial:
        lap,lap_distance_m,cum_energy_kwh,soc_pct,power,brake,coast,buzzer_freq_hz,warn
    sent on every change and again every KEEPALIVE_S, because the sketch blanks the wheel after 2 s
    of silence. Any serial error drops back to screen-only instead of stopping the visualiser.
    """
    # Espressif's native USB, then the USB-serial bridges common on ESP32 dev boards.
    ESP32_VIDS = {0x303A: "Espressif", 0x10C4: "CP210x", 0x1A86: "CH340", 0x0403: "FTDI"}
    KEEPALIVE_S = 0.5
    BOOT_WAIT_S = 2.0  # opening the port resets most ESP32 boards

    def __init__(self, port: str, baud: int = 115200) -> None:
        import serial
        self.ser = serial.serial_for_url(port, baudrate=baud, timeout=0, write_timeout=0.05)
        if not port.startswith("loop://"):
            print(f"ESP32: connected on {port}, waiting {self.BOOT_WAIT_S:.0f} s for it to boot ...")
            time.sleep(self.BOOT_WAIT_S)
        self.ser.reset_input_buffer()
        self.ser.reset_output_buffer()
        self.last_key, self.last_t = None, 0.0
        self.acks = 0
        self._rx = b""
        self.status = port

    @classmethod
    def find_port(cls) -> Optional[str]:
        try:
            from serial.tools import list_ports
        except ImportError:
            return None
        ports = [p for p in list_ports.comports() if p.vid in cls.ESP32_VIDS]
        ports.sort(key=lambda p: p.vid != 0x303A)
        return ports[0].device if ports else None

    def update(self, frame: Dict, cues: WheelCueState, warn_level: int) -> None:
        if self.ser is None:
            return
        mode = cues.mode_label
        line = "%d,%.1f,%.3f,%.1f,%d,%d,%d,%d,%d\n" % (
            int(frame.get("lap", 0)), float(frame.get("lap_distance_m", 0.0)),
            float(frame.get("cum_energy_kwh", 0.0)), float(frame.get("soc_pct", 0.0)),
            int(mode == "POWER"), int(mode == "BRAKE"), int(mode == "COAST"), int(cues.buzzer_freq_hz),
            int(warn_level))
        key = line.rsplit(",", 5)[1:]  # only the wheel state decides "changed"; position/SoC ride along
        now = time.monotonic()
        if key == self.last_key and now - self.last_t < self.KEEPALIVE_S:
            self._read_acks()
            return
        try:
            self.ser.write(line.encode("ascii"))
            self.last_key, self.last_t = key, now
            self._read_acks()
        except Exception as e:  # unplugged mid-run
            print(f"ESP32: lost the connection ({e}) - carrying on with the screen only.")
            self.status = "lost"
            self.close(send_off=False)

    def _read_acks(self) -> None:
        try:
            n = self.ser.in_waiting
            if n:
                self._rx += self.ser.read(n)
                *lines, self._rx = self._rx.split(b"\n")
                self.acks += sum(1 for ln in lines if ln.startswith(b"ACK"))
        except Exception:
            pass

    def close(self, send_off: bool = True) -> None:
        if self.ser is None:
            return
        try:
            if send_off:
                self.ser.write(b"0,0,0,0,0,0,0,0,0\n")
                self.ser.flush()
            self.ser.close()
        except Exception:
            pass
        self.ser = None


def open_esp32(port: Optional[str], baud: int, disabled: bool) -> Tuple[Optional[Esp32Link], str]:
    if disabled:
        return None, "off"
    try:
        import serial  # noqa: F401
    except ImportError:
        print("ESP32: pyserial is not installed (pip install pyserial) - screen only.")
        return None, "no pyserial"
    port = port or Esp32Link.find_port()
    if not port:
        print("ESP32: none found - screen only. Plug it in, or use --port COM3.")
        return None, "none"
    try:
        link = Esp32Link(port, baud)
        return link, link.status
    except Exception as e:
        print(f"ESP32: could not open {port} ({e}) - screen only.")
        return None, "error"


def _load_module(name: str, path: str):
    """Import a .py file by path, fresh every call - the way test.py loads a submission."""
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # test.py's "\_" escape warnings
        spec.loader.exec_module(mod)
    return mod


def build_live_stream(track_df: pd.DataFrame, official, official_track: pd.DataFrame, csv_path: str) -> List[Dict]:
    """
    One record per CSV row for live judging. '_pkt' and '_ctx' are exactly what test.py passes to
    step() (same fields, test.py's own track lookup); 'lift_cue' is filled in as each row is fed.
    """
    records: List[Dict] = []
    for _, r in official.load_clean_csv(csv_path).iterrows():
        dist = float(r["lap_distance_m"])
        pkt = {
            "time_s": float(r["time_s"]), "lap": int(r["lap"]), "lap_distance_m": dist,
            "total_distance_m": float(r["total_distance_m"]), "speed_kmh": float(r["speed_kmh"]),
            "throttle_pct": float(r["throttle_pct"]), "brake_pct": float(r["brake_pct"]),
            "bus_voltage_v": float(r["bus_voltage_v"]), "bus_current_a": float(r["bus_current_a"]),
            "soc_pct": float(r["soc_pct"]), "cum_energy_kwh": float(r["cum_energy_kwh"]),
            "g_lat": float(r["g_lat"]), "g_long": float(r["g_long"]), "total_laps": official.TOTAL_LAPS,
        }
        records.append({
            "time_s": pkt["time_s"], "lap": pkt["lap"], "lap_distance_m": dist, "speed_kmh": pkt["speed_kmh"],
            "throttle_pct": pkt["throttle_pct"], "brake_pct": pkt["brake_pct"],
            "bus_voltage_v": pkt["bus_voltage_v"], "soc_pct": pkt["soc_pct"],
            "dc_power_kw": float(r["dc_power_kw"]), "cum_energy_kwh": pkt["cum_energy_kwh"],
            "lift_cue": 0, "total_laps": official.TOTAL_LAPS,
            "_track": sample_track_at_distance(track_df, dist), "_pkt": pkt,
            "_ctx": official.lookup_track_context(official_track, dist),
        })
    return records


def draw_live_panel(surface: pygame.Surface, rect: pygame.Rect, name: str, i: int, n: int, stats: Dict,
                    n_rows: int, playback_speed: float, font_md: pygame.font.Font, font_sm: pygame.font.Font) -> None:
    """Shows the judges every row went through the submitted step() in real time."""
    x, y = _panel(surface, rect)
    surface.blit(font_md.render(f"LIVE  {name}  ({i + 1}/{n})", True, (230, 238, 250)), (x, y))
    surface.blit(font_sm.render("step() from team_submission.py", True, (120, 235, 165)), (x, y + 28))
    times = stats["step_ms"]
    avg = sum(times) / len(times) if times else 0.0
    lines = [
        (f"Rows fed {stats['fed']}/{n_rows} at 10 Hz ({playback_speed:.4g}x)", (210, 225, 245)),
        (f"step(): avg {avg:.3f} ms   max {max(times, default=0.0):.3f} ms", (210, 225, 245)),
        (f"Rows skipped: {stats['skipped']}   Slow frames: {stats['slow_frames']}", (155, 172, 195)),
        (f"Lift cues: {stats['lifts']}   On/off switches: {stats['switches']}", (155, 172, 195)),
        (f"Coast this lap: {len(stats['coast_m'])} m", (255, 140, 145)),
    ]
    for k, (txt, col) in enumerate(lines):
        surface.blit(font_sm.render(txt, True, col), (x, y + 52 + k * 21))


def _sim_laps_out_of_date(scores_path: str, submission_path: str) -> bool:
    """True when there are no simulated laps, or they were made with different PARAMS."""
    if not os.path.exists(scores_path):
        return True
    try:
        with open(scores_path) as f:
            return json.load(f).get("params", {}) != _load_module("current_submission", submission_path).PARAMS
    except Exception:
        return False  # can't tell: play what is there


def main() -> None:
    parser = argparse.ArgumentParser(description="EV Driver POV + Minimap + Power/Coast Wheel Cue Simulator")
    parser.add_argument("--track", type=str, default=None, help="Path to track.csv")
    parser.add_argument("--telemetry", type=str, default=None, help="Path to telemetry CSV (optional)")
    parser.add_argument("--speed", type=float, default=None,
                        help="Initial playback speed multiplier (default: 1 = real time for --live, else 0.25)")
    parser.add_argument("--live", type=str, default=None,
                        help="Live judging mode: stream this CSV (e.g. data/hid/hid_test_1_nominal_push.csv) row by "
                             "row through team_submission.py's step() in real time")
    parser.add_argument("--mute", action="store_true", help="Mute synthesized buzzer audio")
    parser.add_argument("--lap", type=int, default=1, help="Lap to start playback from (default: 1)")
    parser.add_argument("--sim-dir", type=str, default=None,
                        help="Folder of simulated laps from simulate.py (default: sim_laps next to this file)")
    parser.add_argument("--synthetic", action="store_true", help="Play the built-in synthetic stint instead")
    parser.add_argument("--port", type=str, default=None,
                        help="ESP32 serial port, e.g. COM3 (default: found automatically)")
    parser.add_argument("--baud", type=int, default=115200, help="ESP32 serial speed (default: 115200)")
    parser.add_argument("--no-serial", action="store_true", help="Screen only: do not look for an ESP32")
    args = parser.parse_args()
    here = os.path.dirname(os.path.abspath(__file__))

    for flag, path in (("--live", args.live), ("--telemetry", args.telemetry)):
        if path and not os.path.isfile(path):
            print(f"\nFile not found: {path}  (given with {flag}, looked in {os.getcwd()})")
            hid_dir = os.path.join(here, "data", "hid")
            if os.path.isdir(hid_dir):
                print("Single laps you can run live:")
                for f in sorted(os.listdir(hid_dir)):
                    if f.lower().endswith(".csv"):
                        print(f"   python visualskinky.py --live {os.path.relpath(os.path.join(hid_dir, f))}")
            print("On judging day, use the path of the file the judges give you "
                  "(e.g. --live C:\\Users\\you\\Downloads\\hid_judging_single_lap.csv).")
            sys.exit(1)

    esp32, esp32_status = open_esp32(args.port, args.baud, args.no_serial)
    if args.track is None and os.path.exists(os.path.join(here, "data", "track.csv")):
        args.track = os.path.join(here, "data", "track.csv")

    scores: Dict = {}
    datasets: List[Tuple[str, str]] = []  # (name, csv path), switchable with 1-9 / TAB
    live = args.live is not None
    if args.speed is None:
        args.speed = 1.0 if live else 0.25
    if live:
        live_dir = os.path.dirname(os.path.abspath(args.live))
        datasets = [(os.path.splitext(f)[0], os.path.join(live_dir, f))
                    for f in sorted(os.listdir(live_dir)) if f.lower().endswith(".csv")]
        official = _load_module("official_test", os.path.join(here, "test.py"))
        official_track = official.load_clean_csv(args.track or os.path.join(here, "data", "track.csv"))
        submission_path = os.path.join(here, "team_submission.py")
    elif not args.synthetic:
        sim_dir = args.sim_dir or (os.path.dirname(os.path.abspath(args.telemetry)) if args.telemetry
                                   else os.path.join(here, "sim_laps"))
        scores_path = os.path.join(sim_dir, "scores.json")
        if args.telemetry is None and _sim_laps_out_of_date(scores_path, os.path.join(here, "team_submission.py")):
            print("Simulated laps missing or made with different PARAMS - running simulate.py first ...")
            subprocess.run([sys.executable, os.path.join(here, "simulate.py"), "--out-dir", sim_dir], check=True)
        if os.path.exists(scores_path):
            with open(scores_path) as f:
                scores = json.load(f)
            datasets = [(n, os.path.join(sim_dir, d["file"])) for n, d in scores.get("datasets", {}).items()]
        if args.telemetry:
            tel_name = os.path.splitext(os.path.basename(args.telemetry))[0]
            if tel_name not in [n for n, _ in datasets]:
                datasets = [(tel_name, args.telemetry)] + datasets
    ds_index = 0
    if live:
        ds_index = [p for _, p in datasets].index(os.path.join(live_dir, os.path.basename(args.live)))
    elif args.telemetry:
        ds_index = [n for n, _ in datasets].index(os.path.splitext(os.path.basename(args.telemetry))[0])

    pygame.init()
    screen = pygame.display.set_mode((1240, 740))
    pygame.display.set_caption("EV Driver POV — Power/Coast Steering Wheel + Minimap")
    clock = pygame.time.Clock()
    font_md = pygame.font.SysFont("consolas", 18, bold=True)
    font_sm = pygame.font.SysFont("consolas", 14)

    track_df = load_track_df(args.track)
    audio = BuzzerAudioEngine()

    loaded: Dict[int, Tuple[List[Dict[str, float]], Dict[int, int], Dict[int, set]]] = {}

    def load_dataset(i: int):
        """(stream, first row of each lap, coast metres on each lap), cached."""
        if i not in loaded:
            screen.fill((12, 15, 22))
            screen.blit(font_md.render(f"Loading {datasets[i][0]} ..." if datasets else "Loading ...", True,
                                       (210, 225, 245)), (40, 40))
            pygame.display.flip()
            if live:
                s = build_live_stream(track_df, official, official_track, datasets[i][1])
            else:
                s = build_telemetry_stream(track_df, datasets[i][1] if datasets else None)
            starts: Dict[int, int] = {}
            coast: Dict[int, set] = {}
            for j, fr in enumerate(s):
                lp = int(fr["lap"])
                starts.setdefault(lp, j)
                if int(fr.get("lift_cue", 0)) == 1:
                    coast.setdefault(lp, set()).add(int(round(float(fr["lap_distance_m"]))))
            loaded[i] = (s, starts, coast)
        return loaded[i]

    stream, lap_starts, coast_spots = load_dataset(ds_index)
    simulated = bool(stream) and "lift_cue" in stream[0]
    idx = next((i for i, f in enumerate(stream) if int(f["lap"]) >= args.lap), 0)
    step_accum = 0.0
    shown_speed: Optional[float] = None
    last_idx = idx
    paused = False
    playback_speed = max(0.015625, min(8.0, float(args.speed)))
    smooth_steer_deg = 0.0
    force_mode: Optional[str] = None
    base_steps_per_sec = 10.0 if simulated else 3.0  # simulated laps are 10 Hz, so 1x = real time
    warn = BatteryWarning()

    # Live mode: every row goes through step() exactly once, in order, as playback reaches it.
    L: Dict = {}

    def live_reset() -> None:
        L["step"] = _load_module("team_submission_live", submission_path).step  # fresh state, like test.py
        L.update(fed_to=-1, fed=0, step_ms=[], slow_frames=0, skipped=0, lifts=0, switches=0, prev=0,
                 coast_m=set(), lap=None)
        warn.reset()

    def live_feed(upto: int) -> None:
        for j in range(L["fed_to"] + 1, upto + 1):
            rec = stream[j]
            t_start = time.perf_counter()
            out = L["step"](dict(rec["_pkt"]), dict(rec["_ctx"])) or {}
            L["step_ms"].append((time.perf_counter() - t_start) * 1000.0)
            cue = 1 if int(out.get("lift_cue", 0)) > 0 else 0
            rec["lift_cue"] = cue
            if rec["lap"] != L["lap"]:
                L["lap"], L["coast_m"] = rec["lap"], set()
            if cue != L["prev"]:
                L["switches"] += 1
                L["lifts"] += cue
            if cue:
                L["coast_m"].add(int(round(float(rec["lap_distance_m"]))))
            L["prev"] = cue
        L["fed_to"] = max(L["fed_to"], upto)
        L["fed"] = L["fed_to"] + 1

    if live:
        idx = 0
        live_reset()
        live_feed(0)

    while True:
        dt = min(clock.tick(60) / 1000.0, 0.05)

        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                audio.update(False, 1000, mute=True)
                if esp32:
                    esp32.close()
                pygame.quit()
                sys.exit(0)
            if event.type != pygame.KEYDOWN:
                continue
            if event.key == pygame.K_SPACE:
                paused = not paused
            elif event.key == pygame.K_LEFTBRACKET:
                playback_speed = max(0.015625, playback_speed * 0.5)
            elif event.key == pygame.K_RIGHTBRACKET:
                playback_speed = min(8.0, playback_speed * 2.0)
            elif event.key == pygame.K_p:
                force_mode = None if force_mode == "POWER" else "POWER"
            elif event.key == pygame.K_o:
                force_mode = None if force_mode == "COAST" else "COAST"
            elif event.key == pygame.K_c:
                force_mode = None
            elif datasets and (event.key == pygame.K_TAB or pygame.K_1 <= event.key <= pygame.K_9):
                new_i = (ds_index + 1) % len(datasets) if event.key == pygame.K_TAB else event.key - pygame.K_1
                if new_i < len(datasets) and new_i != ds_index:
                    cur_lap = int(stream[idx]["lap"])
                    ds_index = new_i
                    stream, lap_starts, coast_spots = load_dataset(ds_index)
                    idx = 0 if live else lap_starts.get(min(cur_lap, max(lap_starts)), 0)  # stay on the same lap
                    step_accum, shown_speed = 0.0, None
                    if live:
                        live_reset()
            elif event.key in (pygame.K_LEFT, pygame.K_RIGHT) and lap_starts:
                cur_lap = int(stream[idx]["lap"])
                target = cur_lap + (1 if event.key == pygame.K_RIGHT else -1)
                if event.key == pygame.K_LEFT and idx - lap_starts.get(cur_lap, 0) > 30:
                    target = cur_lap  # first press rewinds to the start of this lap
                if target in lap_starts:
                    idx, step_accum, shown_speed = lap_starts[target], 0.0, None

        if not paused and stream:
            step_accum += playback_speed * base_steps_per_sec * dt
            while step_accum >= 1.0:
                nxt = (idx + 1) % len(stream)
                if live and nxt == 0:  # end of the file: feed the tail, then loop with a fresh step()
                    live_feed(len(stream) - 1)
                    live_reset()
                idx = nxt
                step_accum -= 1.0
            if live and clock.get_time() > 50:  # < 20 fps
                L["slow_frames"] += 1
        if live:
            if idx < L["fed_to"]:  # jumped back: step() state would be out of order
                live_reset()
            live_feed(idx)

        f0 = dict(stream[idx])
        t0 = f0.pop("_track")
        f1 = dict(stream[(idx + 1) % len(stream)])
        t1 = f1.pop("_track")
        alpha = 0.0 if paused else max(0.0, min(1.0, step_accum))

        frame = dict(f0)
        frame["speed_kmh"] = lerp(float(f0["speed_kmh"]), float(f1["speed_kmh"]), alpha)
        if float(f1["lap_distance_m"]) >= float(f0["lap_distance_m"]):  # don't sweep backwards across the line
            frame["lap_distance_m"] = lerp(float(f0["lap_distance_m"]), float(f1["lap_distance_m"]), alpha)
        track_info = dict(t0)
        for k in ("pos_x_m", "pos_z_m", "curvature_inv_m"):
            track_info[k] = lerp(float(t0[k]), float(t1[k]), alpha)

        cues = evaluate_wheel_cues(frame, track_info, force_mode=force_mode)
        if simulated:
            if shown_speed is None or abs(idx - last_idx) > 50:  # start, or a jump / loop
                shown_speed = float(frame["speed_kmh"])
            last_idx = idx
            shown_speed = follow_cue_speed(shown_speed, float(frame["speed_kmh"]), cues.mode_label,
                                           0.0 if paused else playback_speed * dt)
            frame["speed_kmh"] = shown_speed
        if cues.mode_label == "POWER":
            frame["throttle_pct"] = max(float(frame["throttle_pct"]), 65.0)
            frame["dc_power_kw"] = max(float(frame["dc_power_kw"]), 25.0)
        else:
            frame["throttle_pct"] = 0.0
            frame["dc_power_kw"] = 0.15 if simulated and cues.mode_label == "COAST" else 0.0

        audio.update(cues.buzzer_on, cues.buzzer_freq_hz, mute=args.mute)
        if esp32:
            esp32.update(frame, cues, warn.level)
            if esp32.ser is None:
                esp32, esp32_status = None, "lost"

        screen.fill((12, 15, 22))
        steer_demand = draw_driver_pov_road(screen, track_df=track_df, car_dist_m=frame["lap_distance_m"],
                                            lap_length_m=LAP_M, screen_w=1240, screen_h=740, horizon_y=260)

        # Rate-limit the wheel so it turns like a driver's hands, not in jumps.
        target_steer = max(-52.0, min(52.0, steer_demand * 52.0))
        max_step = max(110.0, 210.0 * max(0.35, playback_speed)) * dt
        delta = target_steer - smooth_steer_deg
        smooth_steer_deg = target_steer if abs(delta) <= max_step else smooth_steer_deg + math.copysign(max_step, delta)

        draw_f1_cockpit_dashboard(surface=screen, screen_w=1240, screen_h=740, steer_angle_deg=smooth_steer_deg)
        draw_steering_wheel_and_dashboard(surface=screen, cx=620, cy=442, telemetry=frame, track_info=track_info,
                                          cues=cues, steer_angle_deg=smooth_steer_deg, font_md=font_md, font_sm=font_sm)
        draw_minimap(screen, pygame.Rect(940, 568, 284, 156), track_df, car_x=track_info["pos_x_m"],
                     car_z=track_info["pos_z_m"], providing_power=(cues.mode_label == "POWER"), font=font_sm,
                     coast_m=(L["coast_m"] if live else coast_spots.get(int(frame["lap"]))) if simulated else None)

        if simulated:
            name = datasets[ds_index][0] if datasets else "simulated laps"
            if live:
                draw_live_panel(screen, pygame.Rect(16, 16, 392, 176), name, ds_index, len(datasets), L,
                                len(stream), playback_speed, font_md, font_sm)
            else:
                draw_score_panel(screen, pygame.Rect(16, 16, 392, 196), name, ds_index, len(datasets),
                                 scores.get("datasets", {}).get(name), scores.get("weighted_score"),
                                 len(coast_spots.get(int(frame["lap"]), ())), font_md, font_sm)
            warn.update(float(frame["soc_pct"]), float(frame["bus_voltage_v"]), 0.0 if paused else playback_speed * dt)
            draw_battery_warning(screen, warn, float(frame["soc_pct"]), font_md)

        ctrl = pygame.Rect(16, 578, 305, 146)
        pygame.draw.rect(screen, (12, 16, 23), ctrl, border_radius=10)
        pygame.draw.rect(screen, (62, 82, 112), ctrl, width=2, border_radius=10)
        lines = [
            f"SPD:{playback_speed:.4g}x | {cues.mode_label} ({force_mode or ('STRATEGY' if simulated else 'AUTO')})",
            f"FRM:{idx}/{len(stream)}  [SPACE] Pause",
            "[[ / ]] Speed   [C] Strategy",
            "[P]/[O] Force  ESP32: " + (f"{esp32.status} ({esp32.acks} ack)" if esp32 else esp32_status),
        ]
        if live:
            lines += [f"[1-{len(datasets)}]/[TAB] Test lap", "Loops with a fresh step()"]
        elif simulated:
            lines += ["[1-5]/[TAB] Dataset", "[<- / ->] Prev / next lap"]
        for i, line in enumerate(lines):
            screen.blit(font_sm.render(line, True, (210, 225, 245) if i == 0 else (155, 172, 195)),
                        (ctrl.x + 10, ctrl.y + 8 + i * 22))

        pygame.display.flip()


if __name__ == "__main__":
    main()
