from __future__ import annotations

"""Step 2: z-t diagram of modulation window and pulse existence regions.

This corresponds to output (2) in the user's incremental plan.

Usage (PowerShell):
  $env:RING_RADIUS_M='0.4'
  $env:L_PRE_M='...'
  # Provide at least PULSE_WIDTH_LPRE_S (or BETA2_S2_M and DOMEGA_RAD_S)
  $env:PULSE_WIDTH_LPRE_S='...'
  python .\scripts\step2_zt_fig.py
"""

import os
import sys
from pathlib import Path

import numpy as np

# allow running as a script
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from petst.config import load_config_from_env
from petst.pulse import suggest_pulse_indices_around_time, pulse_support_at_z
from petst.forward import make_demo_event
from petst.modulation import select_carrier_index
from petst.plotting import plot_zt_modulation_and_pulses
from petst.plotting import plot_ring_geometry


def main() -> None:
    cfg = load_config_from_env()

    demo = make_demo_event(cfg)
    fig1_out = "outputs/fig1_ring_geometry.png"
    plot_ring_geometry(
        outpath=fig1_out,
        ring_radius_m=cfg.ring_radius_m,
        r_emit_xy_m=demo.r_emit_xy_m,
        p1_xy_m=demo.p1_xy_m,
        p2_xy_m=demo.p2_xy_m,
    )
    print("Step 1 done.")
    print(f"fig: {fig1_out}")

    # Modulation point: default to the middle of the modulator section if not specified.
    z_mod_m = float(
        np.clip(
            float(os.getenv("Z_MOD_M", cfg.L_pre_m + 0.5 * cfg.L_mod_m)),
            0.0,
            cfg.L_pre_m + cfg.L_mod_m,
        )
    )
    # A reasonable default is around the group-delay to z_mod.
    default_t_mod = cfg.beta1_s_m * z_mod_m + 0.5 * cfg.dt_pd_s
    t_mod_s = float(os.getenv("T_MOD_S", default_t_mod))

    indices = suggest_pulse_indices_around_time(t_mod_s=t_mod_s, z_mod_m=z_mod_m, cfg=cfg, span=6)
    i_carrier, scores, win = select_carrier_index(indices, z_mod_m=z_mod_m, t_mod_s=t_mod_s, cfg=cfg, amp_thresh=0.1)

    # Build pulse bands on a common z grid.
    z_min = 0.0
    z_max = cfg.L_pre_m + cfg.L_mod_m
    z_grid = np.linspace(z_min, z_max, 400)
    pulses = []
    for i in indices:
        t_low = np.zeros_like(z_grid)
        t_high = np.zeros_like(z_grid)
        for k, z in enumerate(z_grid):
            sl = pulse_support_at_z(i, float(z), cfg)
            t_low[k] = sl.t_low_s
            t_high[k] = sl.t_high_s
        pulses.append((i, t_low, t_high))

    outpath = "outputs/fig2_zt.png"
    plot_zt_modulation_and_pulses(
        outpath=outpath,
        z_min_m=z_min,
        z_max_m=z_max,
        pulses=pulses,
        z_mod_m=z_mod_m,
        t_mod_s=t_mod_s,
        T_mod_s=win.duration(),
        i_carrier=i_carrier,
    )

    # --- zoomed view around the optical modulator section ---
    # User requirement: use the carrier pulse arrival time at z=L_pre as time origin.
    z0 = cfg.L_pre_m
    zend = cfg.L_pre_m + cfg.L_mod_m
    z_grid_zoom = np.linspace(z0, zend, 400)

    # carrier arrival (use lower edge at z=L_pre)
    carrier_at_z0 = pulse_support_at_z(i_carrier, float(z0), cfg)
    t0 = carrier_at_z0.t_low_s
    carrier_at_zend = pulse_support_at_z(i_carrier, float(zend), cfg)
    t_end = carrier_at_zend.t_high_s

    pulses_zoom = []
    for i in indices:
        t_low = np.zeros_like(z_grid_zoom)
        t_high = np.zeros_like(z_grid_zoom)
        for k, z in enumerate(z_grid_zoom):
            sl = pulse_support_at_z(i, float(z), cfg)
            t_low[k] = sl.t_low_s
            t_high[k] = sl.t_high_s
        pulses_zoom.append((i, t_low, t_high))

    outpath_zoom = "outputs/fig2_zt_zoom.png"
    # show until the carrier fully traverses the modulator (upper edge at z=L_pre+L_mod)
    y_min = 0.0
    y_max = float(t_end - t0)
    plot_zt_modulation_and_pulses(
        outpath=outpath_zoom,
        z_min_m=float(z0),
        z_max_m=float(zend),
        pulses=pulses_zoom,
        z_mod_m=z_mod_m,
        t_mod_s=t_mod_s,
        T_mod_s=win.duration(),
        i_carrier=i_carrier,
        title=f"z–t (zoom, OM only) | time origin: carrier at z=L_pre (i={i_carrier})",
        time_shift_s=t0,
        y_min_s=y_min,
        y_max_s=y_max,
    )

    print("Step 2 done.")
    print(f"fig: {outpath}")
    print(f"fig (zoom): {outpath_zoom}")
    print(f"z_mod={z_mod_m:.6g} m, t_mod={t_mod_s:.6g} s")
    print(f"T_mod={win.duration():.6g} s (tau_mod={cfg.tau_mod_s():.6g} s)")
    print(f"zoom time origin t0 (carrier at z=L_pre) = {t0:.6g} s")
    print(f"zoom time span (carrier through OM)      = {(t_end - t0):.6g} s")
    print(f"i_carrier={i_carrier}, overlap scores (top3):")
    for i, sc in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:3]:
        print(f"  i={i:4d}: overlap={sc:.6g} s")


if __name__ == "__main__":
    main()
