# -*- coding: utf-8 -*-
"""
visuals.py — Visualization & Animation (Phase 3)
================================================

Plot helpers used by the notebook, plus a 2D animation of the toll plaza
(bonus item of the project brief).

* ``plot_queue_length``  — Q_i(t) step plots, one panel per lane
* ``plot_busy_servers``  — B_i(t) step plots, one panel per lane
* ``plot_plaza_occupancy`` — N(t) = sum_i (Q_i + B_i)
* ``animate_plaza``      — 2D animation built from ``vehicle_records``

Run ``python visuals.py`` to render the animation to ``results/animation``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

LANE_COLORS = {"manual": "#c0504d", "etc": "#2e75b6", "hybrid": "#7b5ea7"}
RUSH_COLOR = "#f4b183"


# ----------------------------------------------------------------------
# Step-function helpers
# ----------------------------------------------------------------------
def lane_series(lane_state_events: pd.DataFrame, lane_id: str, column: str):
    """Return ``(times, values)`` of one lane's step function (state after each event)."""
    d = lane_state_events[lane_state_events["lane_id"] == lane_id]
    return d["time"].to_numpy(float), d[column].to_numpy(float)


def _lane_ids(lane_state_events: pd.DataFrame) -> list[str]:
    return list(dict.fromkeys(lane_state_events["lane_id"]))


def _lane_kind(lane_state_events: pd.DataFrame, lane_id: str) -> str:
    return lane_state_events.loc[lane_state_events["lane_id"] == lane_id, "lane_kind"].iloc[0]


def _step_panels(lane_state_events, config, column, ylabel, title, ymax_integer=True, window=None):
    lanes = _lane_ids(lane_state_events)
    fig, axes = plt.subplots(len(lanes), 1, figsize=(11, 1.9 * len(lanes) + 0.8), sharex=True)
    axes = np.atleast_1d(axes)
    for ax, lane in zip(axes, lanes):
        kind = _lane_kind(lane_state_events, lane)
        t, v = lane_series(lane_state_events, lane, column)
        ax.axvspan(config.rush_start / 3600, config.rush_end / 3600, color=RUSH_COLOR, alpha=0.35, lw=0)
        ax.step(t / 3600, v, where="post", color=LANE_COLORS[kind], lw=0.9)
        ax.set_ylabel(f"{lane}\n{ylabel}")
        ax.set_ylim(-0.1 * max(1, v.max()), max(1, v.max()) * 1.15)
        if ymax_integer:
            ax.yaxis.get_major_locator().set_params(integer=True)
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Time of day (hours since start)  —  shaded = rush period")
    axes[-1].set_xlim(*(window if window else (0, config.horizon / 3600)))
    fig.suptitle(title, y=0.995)
    fig.tight_layout()
    return fig


def plot_queue_length(lane_state_events, config, title="Q(t) — queue length per lane", window=None):
    """Q_i(t) (``window`` = (t0, t1) in hours to zoom): number of vehicles waiting in each lane (one panel per lane)."""
    return _step_panels(lane_state_events, config, "queue_length", "Q(t)", title, window=window)


def plot_busy_servers(lane_state_events, config, title="B(t) — server status per lane (1 = busy)", window=None):
    """B_i(t) (``window`` = (t0, t1) in hours to zoom): server busy indicator of each lane (one panel per lane)."""
    return _step_panels(lane_state_events, config, "busy_servers", "B(t)", title, window=window)


def plot_plaza_occupancy(lane_state_events, config, title="Number of vehicles in the plaza N(t)"):
    """N(t) = sum_i (Q_i(t) + B_i(t)) on the merged event grid."""
    d = lane_state_events.copy()
    d["n"] = d["queue_length"] + d["busy_servers"]
    pivot = d.pivot_table(index="time", columns="lane_id", values="n", aggfunc="last").sort_index()
    pivot = pivot.ffill().fillna(0)
    total = pivot.sum(axis=1)
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.axvspan(config.rush_start / 3600, config.rush_end / 3600, color=RUSH_COLOR, alpha=0.35, lw=0)
    ax.step(total.index / 3600, total.values, where="post", color="#333", lw=0.8)
    ax.set_xlabel("Time (hours)")
    ax.set_ylabel("N(t)")
    ax.set_xlim(0, config.horizon / 3600)
    ax.set_title(title)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------
# 2D animation
# ----------------------------------------------------------------------
def _prepare_lane_arrays(vehicle_records: pd.DataFrame):
    v = vehicle_records.copy()
    for c in ("queue_entry_time", "service_start_time", "departure_time"):
        v[c] = v[c].astype(float)
    v["service_start_time"] = v["service_start_time"].fillna(np.inf)
    v["departure_time"] = v["departure_time"].fillna(np.inf)
    return {lane: g.sort_values("queue_entry_time") for lane, g in v.groupby("lane_id", sort=False)}


def animate_plaza(
    vehicle_records: pd.DataFrame,
    lane_state_events: pd.DataFrame,
    config,
    t_start: float | None = None,
    t_end: float | None = None,
    step: float = 1.0,
    fps: int = 20,
    outfile: str | Path = "results/animation/toll_plaza.gif",
    max_queue_drawn: int = 14,
):
    """Render a 2D animation of the plaza (cars queue in lanes, booths serve them).

    Parameters
    ----------
    t_start, t_end : simulated-time window in seconds. Default: the 10 minutes
        around the start of the rush period so the surge is visible.
    step : simulated seconds per frame (time compression = step * fps).
    """
    t_start = config.rush_start - 300 if t_start is None else t_start
    t_end = config.rush_start + 600 if t_end is None else t_end
    lanes = _prepare_lane_arrays(vehicle_records)
    order = _lane_ids(lane_state_events)
    kinds = {l: _lane_kind(lane_state_events, l) for l in order}
    n = len(order)

    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(-1.6, max_queue_drawn + 3.0)
    ax.axis("off")
    for i, lane in enumerate(order):
        ax.add_patch(Rectangle((i - 0.38, 0.55), 0.76, max_queue_drawn + 0.3, fc="#f2f2f2", ec="#cccccc", lw=0.8, zorder=0))
        ax.text(i, -1.15, lane, ha="center", fontsize=12, weight="bold", color=LANE_COLORS[kinds[lane]])
    booth_patches, in_service, queue_scat, overflow = {}, {}, {}, {}
    for i, lane in enumerate(order):
        booth_patches[lane] = ax.add_patch(
            Rectangle((i - 0.4, -0.5), 0.8, 1.0, fc="white", ec=LANE_COLORS[kinds[lane]], lw=2.5, zorder=2)
        )
        in_service[lane] = ax.plot([], [], "s", ms=18, color=LANE_COLORS[kinds[lane]], zorder=3)[0]
        queue_scat[lane] = ax.plot([], [], "s", ms=14, color="#8c8c8c", zorder=3)[0]
        overflow[lane] = ax.text(i, max_queue_drawn + 1.0, "", ha="center", fontsize=10, color="#b00020", weight="bold")
    title = ax.text(0.5, 1.0, "", transform=ax.transAxes, ha="center", va="bottom", fontsize=13, weight="bold")
    info = ax.text(0.5, 0.965, "", transform=ax.transAxes, ha="center", fontsize=10, va="top")
    legend_txt = "grey = waiting   coloured = in service   (ETC = blue, manual = red)"
    ax.text(0.5, -0.02, legend_txt, transform=ax.transAxes, ha="center", va="top", fontsize=9, color="#555")

    times = np.arange(t_start, t_end, step)

    def draw(t):
        total_q = total_b = 0
        for i, lane in enumerate(order):
            g = lanes.get(lane)
            if g is None:
                continue
            q = g[(g.queue_entry_time <= t) & (t < g.service_start_time)]
            s = g[(g.service_start_time <= t) & (t < g.departure_time)]
            total_q += len(q)
            total_b += len(s)
            qs = q.head(max_queue_drawn)
            queue_scat[lane].set_data(np.full(len(qs), i), 1.2 + np.arange(len(qs)))
            if len(s):
                in_service[lane].set_data([i], [0.0])
                col = LANE_COLORS["etc"] if s.iloc[0].vehicle_type == "etc" else LANE_COLORS["manual"]
                in_service[lane].set_color(col)
            else:
                in_service[lane].set_data([], [])
            overflow[lane].set_text(f"+{len(q) - max_queue_drawn}" if len(q) > max_queue_drawn else "")
        rush = config.rush_start <= t < config.rush_end
        h, rem = divmod(int(t), 3600)
        title.set_text(f"Toll plaza — t = {h:02d}:{rem // 60:02d}:{rem % 60:02d}   " + ("[RUSH HOUR]" if rush else "[off-peak]"))
        title.set_color("#c55a11" if rush else "#222")
        info.set_text(f"waiting: {total_q}   in service: {total_b}   in plaza: {total_q + total_b}")
        return []

    from matplotlib.animation import FuncAnimation, PillowWriter

    anim = FuncAnimation(fig, lambda k: draw(times[k]), frames=len(times), blit=False)
    outfile = Path(outfile)
    outfile.parent.mkdir(parents=True, exist_ok=True)
    anim.save(outfile, writer=PillowWriter(fps=fps), dpi=80)
    plt.close(fig)
    return outfile


def main():
    from simulation import TollPlazaSimulation
    from config import SimulationConfig

    ap = argparse.ArgumentParser(description="Render the toll-plaza animation")
    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--manual-lanes", type=int, default=3)
    ap.add_argument("--etc-lanes", type=int, default=2)
    ap.add_argument("--hybrid-lanes", type=int, default=0)
    ap.add_argument("--out", default="results/animation/toll_plaza.gif")
    ap.add_argument("--t-start", type=float, default=None)
    ap.add_argument("--t-end", type=float, default=None)
    a = ap.parse_args()
    cfg = SimulationConfig(seed=a.seed, n_manual_lanes=a.manual_lanes, n_etc_lanes=a.etc_lanes, n_hybrid_lanes=a.hybrid_lanes)
    res = TollPlazaSimulation(cfg).run()
    print(animate_plaza(res.vehicle_records, res.lane_state_events, cfg, a.t_start, a.t_end, outfile=a.out))


if __name__ == "__main__":
    main()
