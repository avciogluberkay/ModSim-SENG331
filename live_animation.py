# -*- coding: utf-8 -*-
"""
live_animation.py — Interactive top-down 2D animation of the toll plaza (bonus)
==============================================================================

Opens a live window that replays one simulation run (same engine and same
data as the notebook) from a bird's-eye view: cars drive up the road, queue in
front of the toll gantry, are served at their booth and drive away.
Lights on the gantry: green = booth free, red = booth busy.

Run
---
    python live_animation.py                     # baseline, starts 5 min before the rush
    python live_animation.py --scenario 2M3E     # overloaded manual lanes
    python live_animation.py --speed 5           # slower start (simulated s per real s)
    python live_animation.py --gif out.gif --gif-seconds 240   # save a GIF instead of a window

Keys (click the window first)
-----------------------------
    SPACE        pause / resume
    UP / DOWN    faster / slower
    LEFT / RIGHT jump -60 s / +60 s
    1 .. 4       jump to 02:00 / 04:00 (rush start) / 05:00 / 06:00 (rush end)
    R            restart from the start time
    Q            quit
"""

from __future__ import annotations

import argparse
import time
from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from config import SimulationConfig
from simulation import TollPlazaSimulation

GRASS = "#8ab33f"
ASPHALT = "#8d9399"
LANE_COLORS = {"manual": "#c0504d", "etc": "#2e75b6", "hybrid": "#7b5ea7"}
KIND_TEXT = {"manual": "CASH", "etc": "ETC", "hybrid": "HYBRID"}
CAR_COLORS = ["#d9b92e", "#e8e8e8", "#c0392b", "#2c3e50", "#e67e9a", "#3d9970",
              "#e07b39", "#4a90c2", "#7f8c8d", "#8e5a3c", "#f0f0f0", "#a93226"]
RUSH_COLOR = "#f4b183"
SPEEDS = [1, 2, 5, 10, 20, 30, 60, 120, 300, 600]

# --- geometry (lane width = 1 unit, booth gantry at y = 0.6 .. 1.7, cars stop at y = 0) ---
VIEW_BOT, VIEW_TOP = -9.0, 4.2
CAR_W, CAR_L = 0.5, 0.9
SPACING = 1.15           # distance between queued cars
T_APP = 8.0              # s a car needs to drive in from the bottom of the view
V_IN = 1.2               # approach speed (units / s)
V_OUT = 1.6              # departure speed (units / s)
TAU = 0.8                # s for the queue to close the gap left by a departing car
POOL = 140

SCENARIOS = {
    "baseline": dict(),
    "2M3E": dict(n_manual_lanes=2, n_etc_lanes=3),
    "4M1E": dict(n_manual_lanes=4, n_etc_lanes=1),
    "p40": dict(p_etc=0.40),
    "p80": dict(p_etc=0.80),
    "hybrid": dict(n_manual_lanes=2, n_etc_lanes=2, n_hybrid_lanes=1),
}


class LiveToll:
    def __init__(self, config: SimulationConfig, t_start: float, speed: float):
        self.cfg = config
        self.t_start = t_start
        self.t = t_start
        self.paused = False
        self.speed_idx = int(np.argmin([abs(s - speed) for s in SPEEDS]))

        res = TollPlazaSimulation(config).run()
        v = res.vehicle_records
        self.lane_ids = list(dict.fromkeys(res.lane_state_events["lane_id"]))
        kinds = res.lane_state_events.drop_duplicates("lane_id").set_index("lane_id")["lane_kind"]
        self.kinds = {l: kinds[l] for l in self.lane_ids}
        self.data = []
        for lane in self.lane_ids:
            g = v[v["lane_id"] == lane].sort_values("queue_entry_time")
            q = g["queue_entry_time"].to_numpy(float)
            self.data.append(dict(
                q=q,
                s=g["service_start_time"].astype(float).fillna(np.inf).to_numpy(),
                d=g["departure_time"].astype(float).fillna(np.inf).to_numpy(),
                spawn=q - T_APP,
                color=np.array([CAR_COLORS[int(i) % len(CAR_COLORS)] for i in g["vehicle_id"]]),
            ))
        self._build_figure()
        self._last = time.perf_counter()

    # ------------------------------------------------------------------
    def _build_figure(self):
        n = len(self.lane_ids)
        self.n = n
        self.fig = plt.figure(figsize=(7.2, 8.6), facecolor=GRASS)
        try:
            self.fig.canvas.manager.set_window_title("Toll plaza — live simulation")
        except Exception:
            pass
        self.ax = self.fig.add_axes([0.0, 0.17, 1.0, 0.72], facecolor=GRASS)
        pad = 2.3
        self.ax.set_xlim(-0.5 - pad, n - 0.5 + pad)
        self.ax.set_ylim(VIEW_BOT, VIEW_TOP)
        self.ax.set_aspect("equal", adjustable="box")
        self.ax.axis("off")
        ax = self.ax

        # trees on the grass
        rng = np.random.default_rng(7)
        for side in (-1, 1):
            for _ in range(26):
                x = (-0.5 - 0.45 - rng.uniform(0.15, pad - 0.2)) if side < 0 else (n - 0.5 + 0.45 + rng.uniform(0.15, pad - 0.2))
                y = rng.uniform(VIEW_BOT + 0.3, VIEW_TOP - 0.2)
                r = rng.uniform(0.18, 0.38)
                ax.add_patch(Circle((x, y), r, fc=rng.choice(["#2f7d32", "#3d9a40", "#256b2a"]), ec="none", zorder=0.6))

        # road
        ax.add_patch(Rectangle((-0.5 - 0.35, VIEW_BOT), n + 0.7, VIEW_TOP - VIEW_BOT, fc=ASPHALT, ec="none", zorder=1))
        for x in (-0.5 - 0.3, n - 0.5 + 0.3):
            ax.plot([x, x], [VIEW_BOT, VIEW_TOP], color="white", lw=2, zorder=1.2)
        for i in range(n - 1):
            x = i + 0.5
            ax.plot([x, x], [VIEW_BOT, -1.0], color="white", lw=1.4, ls=(0, (5, 5)), zorder=1.2)
            ax.plot([x, x], [1.8, VIEW_TOP], color="white", lw=1.4, ls=(0, (5, 5)), zorder=1.2)
        # booth islands with hazard marker
        for i in range(-1, n):
            x = i + 0.5
            ax.add_patch(Rectangle((x - 0.07, -0.95), 0.14, 1.55, fc="#6b747a", ec="none", zorder=2))
            ax.add_patch(Rectangle((x - 0.07, -1.15), 0.14, 0.22, fc="#f2c200", ec="#222", lw=0.6, zorder=2.1))

        # cars (pool of artists, re-used every frame)
        self.bodies = [ax.add_patch(Rectangle((0, 0), CAR_W, CAR_L, fc="white", ec="#222", lw=0.8, zorder=3, visible=False)) for _ in range(POOL)]
        self.glass = [ax.add_patch(Rectangle((0, 0), CAR_W * 0.74, CAR_L * 0.24, fc="#27323c", ec="none", zorder=3.1, visible=False)) for _ in range(POOL)]

        # gantry above the booths (cars drive under it)
        ax.add_patch(Rectangle((-0.5 - 0.5, 0.62), n + 1.0, 1.1, fc="#aab3ba", ec="#58626a", lw=1.5, zorder=6))
        self.lights, self.overflow, self.lane_q = [], [], []
        for i, lane in enumerate(self.lane_ids):
            kind = self.kinds[lane]
            ax.add_patch(Rectangle((i - 0.45, 1.42), 0.9, 0.2, fc=LANE_COLORS[kind], ec="none", zorder=6.5))
            ax.text(i, 1.52, KIND_TEXT[kind], ha="center", va="center", fontsize=7, color="white", weight="bold", zorder=7)
            ax.text(i, 1.05, lane, ha="center", va="center", fontsize=12, color="#1f2a33", weight="bold", zorder=7)
            ax.add_patch(Rectangle((i - 0.42, 0.62), 0.84, 0.12, fc="white", ec="none", zorder=6.5))
            for k in range(4):
                ax.add_patch(Rectangle((i - 0.42 + k * 0.21, 0.62), 0.105, 0.12, fc="#d62828", ec="none", zorder=6.6))
            self.lights.append(ax.add_patch(Circle((i + 0.33, 0.96), 0.1, fc="#2ecc71", ec="#222", lw=0.8, zorder=7)))
            self.overflow.append(ax.text(i, VIEW_BOT + 0.35, "", ha="center", va="center", fontsize=11, color="white", weight="bold",
                                         bbox=dict(boxstyle="round,pad=0.2", fc="#b00020", ec="none"), zorder=8))
            self.lane_q.append(ax.text(i, VIEW_TOP - 0.35, "", ha="center", va="center", fontsize=8, color="#1f2a33", zorder=8,
                                       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85)))

        box = dict(boxstyle="round,pad=0.35", fc="white", ec="#999", alpha=0.92)
        self.title = self.fig.text(0.5, 0.965, "", ha="center", va="top", fontsize=14, weight="bold", bbox=box)
        self.info = self.fig.text(0.5, 0.905, "", ha="center", va="top", fontsize=11, bbox=box)
        self.fig.text(0.5, 0.008, "SPACE pause · ↑/↓ speed · ←/→ ±60 s · 1-4 jump · R restart · Q quit",
                      ha="center", fontsize=9, color="#1f2a33")
        # timeline strip
        self.tl = self.fig.add_axes([0.08, 0.075, 0.84, 0.04], facecolor="white")
        H = self.cfg.horizon / 3600
        self.tl.set_xlim(0, H)
        self.tl.set_ylim(0, 1)
        self.tl.axvspan(self.cfg.rush_start / 3600, self.cfg.rush_end / 3600, color=RUSH_COLOR, alpha=0.8)
        self.tl.set_yticks([])
        self.tl.set_xticks(range(0, int(H) + 1, 2))
        self.tl.tick_params(labelsize=8)
        self.tl.set_xlabel("hours (shaded = rush period)", fontsize=8, labelpad=1)
        self.cursor = self.tl.axvline(0, color="k", lw=2)
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

    # ------------------------------------------------------------------
    def draw(self, t: float):
        k = 0
        tq = ts = 0
        for i, d in enumerate(self.data):
            # smooth "queue position": every earlier car still in the system counts 1;
            # a departing car fades out over TAU seconds so the queue closes up smoothly
            w = np.where(t < d["d"], 1.0, np.clip(1.0 - (t - d["d"]) / TAU, 0.0, 1.0))
            ahead = np.cumsum(w) - w
            vis = np.flatnonzero((d["spawn"] <= t) & (t <= d["d"] + (VIEW_TOP + 1) / V_OUT))
            hidden = 0
            for j in vis:
                if t >= d["d"][j]:
                    y = V_OUT * (t - d["d"][j])
                else:
                    y_in = -V_IN * T_APP + V_IN * (t - d["spawn"][j])
                    y = min(y_in, -ahead[j] * SPACING)
                if y < VIEW_BOT + 0.35:
                    hidden += 1 if d["q"][j] <= t < d["s"][j] else 0
                    continue
                if k >= POOL:
                    break
                b, g = self.bodies[k], self.glass[k]
                b.set_xy((i - CAR_W / 2, y - CAR_L / 2))
                b.set_facecolor(d["color"][j])
                b.set_visible(True)
                g.set_xy((i - CAR_W * 0.37, y + CAR_L * 0.12))
                g.set_visible(True)
                k += 1
            nq = int(np.count_nonzero((d["q"] <= t) & (t < d["s"])))
            busy = bool(np.any((d["s"] <= t) & (t < d["d"])))
            tq += nq
            ts += int(busy)
            self.lights[i].set_facecolor("#e74c3c" if busy else "#2ecc71")
            self.overflow[i].set_text(f"+{hidden}" if hidden else "")
            self.lane_q[i].set_text(f"Q={nq}")
        for j in range(k, POOL):
            if not self.bodies[j].get_visible():
                break
            self.bodies[j].set_visible(False)
            self.glass[j].set_visible(False)
        rush = self.cfg.rush_start <= t < self.cfg.rush_end
        h, rem = divmod(int(t), 3600)
        self.title.set_text(f"Toll plaza   {h:02d}:{rem // 60:02d}:{rem % 60:02d}   " + ("[RUSH HOUR]" if rush else "[off-peak]"))
        self.title.set_color("#c55a11" if rush else "#222")
        state = "PAUSED" if self.paused else f"speed x{SPEEDS[self.speed_idx]}"
        self.info.set_text(f"waiting: {tq}   in service: {ts}   in plaza: {tq + ts}      [{state}]")
        self.cursor.set_xdata([t / 3600, t / 3600])

    def step(self, _frame=None):
        now = time.perf_counter()
        dt = now - self._last
        self._last = now
        if not self.paused:
            self.t += dt * SPEEDS[self.speed_idx]
            if self.t >= self.cfg.horizon:
                self.t = self.t_start
        self.draw(self.t)
        return []

    def _on_key(self, e):
        k = (e.key or "").lower()
        if k == " ":
            self.paused = not self.paused
        elif k == "up":
            self.speed_idx = min(self.speed_idx + 1, len(SPEEDS) - 1)
        elif k == "down":
            self.speed_idx = max(self.speed_idx - 1, 0)
        elif k == "right":
            self.t = min(self.t + 60, self.cfg.horizon - 1)
        elif k == "left":
            self.t = max(self.t - 60, 0)
        elif k == "r":
            self.t = self.t_start
        elif len(k) == 1 and k in "1234":
            self.t = {"1": 7200, "2": self.cfg.rush_start, "3": 18000, "4": self.cfg.rush_end}[k]
        elif k == "q":
            plt.close(self.fig)
            return
        self.draw(self.t)
        self.fig.canvas.draw_idle()

    def run(self):
        from matplotlib.animation import FuncAnimation

        self._anim = FuncAnimation(self.fig, self.step, interval=40, blit=False, cache_frame_data=False)
        plt.show()

    def save_gif(self, path: str, seconds: float = 240, step: float = 1.0, fps: int = 20):
        from matplotlib.animation import FuncAnimation, PillowWriter

        times = np.arange(self.t_start, min(self.t_start + seconds, self.cfg.horizon), step)
        anim = FuncAnimation(self.fig, lambda i: self.draw(times[i]), frames=len(times), blit=False)
        anim.save(path, writer=PillowWriter(fps=fps), dpi=70)
        plt.close(self.fig)


def main():
    ap = argparse.ArgumentParser(description="Live top-down toll-plaza animation")
    ap.add_argument("--scenario", choices=list(SCENARIOS), default="baseline")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--speed", type=float, default=10, help="simulated seconds per real second")
    ap.add_argument("--start", type=float, default=None, help="start time in simulated seconds")
    ap.add_argument("--gif", default=None, help="write a GIF to this path instead of opening a window")
    ap.add_argument("--gif-seconds", type=float, default=240, help="simulated seconds to record")
    ap.add_argument("--gif-step", type=float, default=1.0, help="simulated seconds per GIF frame")
    a = ap.parse_args()
    cfg = replace(SimulationConfig(seed=a.seed), **SCENARIOS[a.scenario])
    start = a.start if a.start is not None else cfg.rush_start - 300
    app = LiveToll(cfg, start, a.speed)
    if a.gif:
        app.save_gif(a.gif, a.gif_seconds, a.gif_step)
        print(a.gif)
    else:
        app.run()


if __name__ == "__main__":
    main()
