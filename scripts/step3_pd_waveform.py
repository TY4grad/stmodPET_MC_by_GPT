from __future__ import annotations

"""Step 3: PD waveform generation (clean + noisy) using the submitted-demo mapping model.

Rules:
- Running this script must re-generate figures 1..3 (overwrite OK).

Usage (PowerShell example):
  $env:RING_RADIUS_M='0.4'
  $env:L_PRE_M='1700'
  $env:PULSE_WIDTH_LPRE_S='310e-12'
  $env:KAPPA_TAU='0.1'
  $env:BETA2_S2_M='-21e-27'        # optional but required for M unless BETA2_CHIRP_S2_M set
  $env:L_POST_M='15000'            # optional
  $env:NOISE_ALPHA='0.05'          # optional
  python .\scripts\step3_pd_waveform.py

Notes:
- In the submitted demo, time origin for fig2_zoom is the carrier pulse arrival at z=L_pre.
- Step3 uses the same origin for the PD waveform.
"""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from petst.config import load_config_from_env
from petst.forward import make_demo_event
from petst.modulation import select_carrier_index
from petst.pulse import suggest_pulse_indices_around_time, pulse_support_at_z
from petst.plotting import plot_ring_geometry, plot_zt_modulation_and_pulses, plot_pd_waveform
from petst.waveform import generate_pd_waveform
from petst.geometry import arc_length_to_xy, xy_to_arc_length


def main() -> None:
    cfg = load_config_from_env()

    # --- Step1: ring geometry ---
    demo = make_demo_event(cfg)
    print("[demo0 truth]")
    print(f"  R={cfg.ring_radius_m} m")
    print(f"  r_emit_xy_m={demo.r_emit_xy_m}")
    print(f"  phi_deg={demo.phi_rad*180.0/3.141592653589793}")
    print(f"  p1_xy_m={demo.p1_xy_m}, p2_xy_m={demo.p2_xy_m}")
    print(f"  h1: l={demo.h1.l_m} m, t={demo.h1.t_s} s")
    print(f"  h2: l={demo.h2.l_m} m, t={demo.h2.t_s} s")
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

    # --- Step2: z-t diagram (same logic as step2_zt_fig.py) ---
    z_mod_m = float(
        np.clip(
            float(os.getenv("Z_MOD_M", cfg.L_pre_m + 0.5 * cfg.L_mod_m)),
            0.0,
            cfg.L_pre_m + cfg.L_mod_m,
        )
    )
    default_t_mod = cfg.beta1_s_m * z_mod_m + 0.5 * cfg.dt_pd_s
    t_mod_s = float(os.getenv("T_MOD_S", default_t_mod))

    indices = suggest_pulse_indices_around_time(t_mod_s=t_mod_s, z_mod_m=z_mod_m, cfg=cfg, span=6)
    i_carrier, scores, win = select_carrier_index(
        indices,
        z_mod_m=z_mod_m,
        t_mod_s=t_mod_s,
        cfg=cfg,
        amp_thresh=0.1,
    )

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

    fig2_out = "outputs/fig2_zt.png"
    plot_zt_modulation_and_pulses(
        outpath=fig2_out,
        z_min_m=z_min,
        z_max_m=z_max,
        pulses=pulses,
        z_mod_m=z_mod_m,
        t_mod_s=t_mod_s,
        T_mod_s=win.duration(),
        i_carrier=i_carrier,
    )

    # zoom around OM, using carrier arrival at z=L_pre as time origin
    z0 = cfg.L_pre_m
    zend = cfg.L_pre_m + cfg.L_mod_m
    z_grid_zoom = np.linspace(z0, zend, 400)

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

    fig2_zoom_out = "outputs/fig2_zt_zoom.png"
    plot_zt_modulation_and_pulses(
        outpath=fig2_zoom_out,
        z_min_m=float(z0),
        z_max_m=float(zend),
        pulses=pulses_zoom,
        z_mod_m=z_mod_m,
        t_mod_s=t_mod_s,
        T_mod_s=win.duration(),
        i_carrier=i_carrier,
        title=f"z–t (zoom, OM only) | time origin: carrier at z=L_pre (i={i_carrier})",
        time_shift_s=t0,
        y_min_s=0.0,
        y_max_s=float(t_end - t0),
    )

    print("Step 2 done.")
    print(f"fig: {fig2_out}")
    print(f"fig (zoom): {fig2_zoom_out}")
    print(f"z_mod={z_mod_m:.6g} m, t_mod={t_mod_s:.6g} s")
    xy_mod = arc_length_to_xy(z_mod_m, cfg.ring_radius_m)
    l_mod_m = xy_to_arc_length(xy_mod, cfg.ring_radius_m)
    print(f"l_mod={l_mod_m:.6f} m, t_mod={t_mod_s:.6e} s ({t_mod_s*1e9:.6f} ns)")
    print(f"T_mod={win.duration():.6g} s (tau_mod={cfg.tau_mod_s():.6g} s)")
    print(f"zoom time origin t0 (carrier at z=L_pre) = {t0:.6g} s")
    print(f"zoom time span (carrier through OM)      = {(t_end - t0):.6g} s")
    print(f"i_carrier={i_carrier}, overlap scores (top3):")
    for i, sc in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)[:3]:
        print(f"  i={i:4d}: overlap={sc:.6g} s")

    # --- Step3: PD waveform ---
    # Use the same time origin as fig2_zoom for waveform generation.
    # Then shift the plot back to absolute time (modulation start no longer at t=0).
    t_mod_rel_s = t_mod_s - t0
    t_shift_s = float(t_mod_s) - float(t0)

    wf = generate_pd_waveform(cfg, t_mod_s=float(t_mod_rel_s))
    t_pd_plot_s = wf.t_pd_s + t_shift_s

    fig3_out = "outputs/fig3_waveform.png"
    plot_pd_waveform(
        outpath=fig3_out,
        t_pd_s=t_pd_plot_s,
        f_clean=wf.f_clean,
        f_noisy=wf.f_noisy,
        title=(
            "PD waveform (demo0) | "
            f"M={wf.meta['M']:.3g}, tau_mod={wf.meta['tau_mod_s']:.3g} s, "
            f"alpha={wf.meta['noise_alpha']:.3g}"
        ),
        x_unit="ns",
        vline_s=t_shift_s,
        vline_label="t_mod",
    )

    # Optional save (debug): controlled by env SAVE_STEP3_NPZ=1
    if str(os.getenv("SAVE_STEP3_NPZ", "0")).strip() == "1":
        npz_out = "outputs/step3_output.npz"
        np.savez(
            npz_out,
            t_pd_s=wf.t_pd_s,
            f_clean=wf.f_clean,
            f_noisy=wf.f_noisy,
            i_carrier=i_carrier,
            t_mod_rel_s=float(t_mod_rel_s),
            **{k: float(v) for k, v in wf.meta.items()},
        )
        print(f"npz: {npz_out}")

    print("Step 3 done.")
    print(f"fig: {fig3_out}")
    print(
        "PD meta: "
        f"M={wf.meta['M']:.6g}, tau_mod={wf.meta['tau_mod_s']:.6g} s, "
        f"T_mod={wf.meta['T_mod_s']:.6g} s, sigma={wf.meta['sigma']:.6g}"
    )


if __name__ == "__main__":
    main()
