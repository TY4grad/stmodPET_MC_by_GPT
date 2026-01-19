from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from petst.config import load_config_from_env
from petst.forward import make_demo_event
from petst.pulse import suggest_pulse_indices_around_time, pulse_support_at_z, pulse_emission_time
from petst.modulation import select_carrier_index
from petst.plotting import plot_ring_geometry, plot_zt_modulation_and_pulses, plot_pd_waveform
from petst.waveform import generate_pd_waveform


def _interp_crossing(t0_s: float, y0: float, t1_s: float, y1: float, level: float) -> float:
    if y1 == y0:
        return float(t0_s)
    return float(t0_s + (level - y0) * (t1_s - t0_s) / (y1 - y0))


def find_threshold_crossing(t_s: np.ndarray, y: np.ndarray, level: float, mode: str) -> float:
    if mode == "rising":
        for i in range(len(y) - 1):
            if y[i] < level and y[i + 1] >= level:
                return _interp_crossing(float(t_s[i]), float(y[i]), float(t_s[i + 1]), float(y[i + 1]), float(level))
        raise RuntimeError("No rising threshold crossing found")
    if mode == "falling":
        for i in range(len(y) - 2, -1, -1):
            if y[i] >= level and y[i + 1] < level:
                return _interp_crossing(float(t_s[i]), float(y[i]), float(t_s[i + 1]), float(y[i + 1]), float(level))
        raise RuntimeError("No falling threshold crossing found")
    raise ValueError("mode must be 'rising' or 'falling'")


def main() -> None:
    cfg = load_config_from_env()

    # --- Step1: geometry (fig1) ---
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

    # --- Step2: z-t diagram (fig2, fig2_zoom) ---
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

    # z-t full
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

    # z-t zoom (OM only), time origin = carrier at z=L_pre
    z0 = cfg.L_pre_m
    zend = cfg.L_pre_m + cfg.L_mod_m
    z_grid_zoom = np.linspace(z0, zend, 400)

    carrier_at_z0 = pulse_support_at_z(i_carrier, float(z0), cfg)
    t0 = carrier_at_z0.t_low_s  # absolute time of carrier leading edge at z=L_pre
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
    print(f"T_mod={win.duration():.6g} s (tau_mod={cfg.tau_mod_s():.6g} s)")
    print(f"zoom time origin t0 (carrier at z=L_pre) = {t0:.6g} s")

    # --- Step3+4: waveform regenerate + pick points (but Step5 uses pulse-emission reference) ---
    # generate waveform with origin at carrier at z=L_pre (t=0), as in Step4
    t_mod_rel_s = t_mod_s - t0
    wf = generate_pd_waveform(cfg, t_mod_s=float(t_mod_rel_s))

    # absolute PD-time axis (reference: t_ref=0 at input)
    t_pd_abs_s = wf.t_pd_s + t0

    # For fig3 (keep same as Step4: shift so modulation start isn't fixed at t=0)
    t_shift_s = (t_mod_s - t0)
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
    print("Step 3 done.")
    print(f"fig: {fig3_out}")
    print(
        "PD meta: "
        f"M={wf.meta['M']:.6g}, tau_mod={wf.meta['tau_mod_s']:.6g} s, "
        f"T_mod={wf.meta['T_mod_s']:.6g} s, sigma={wf.meta['sigma']:.6g}"
    )

    # Step4 picking (on the same axis as fig3/fig4)
    y = wf.f_noisy
    Imax = float(y.max())
    Ith = 0.1 * Imax

    # pick on absolute axis (pulse-emission reference will be built from this)
    t_start_abs_s = find_threshold_crossing(t_pd_abs_s, y, Ith, mode="rising")
    t_tail_abs_s = find_threshold_crossing(t_pd_abs_s, y, Ith, mode="falling")
    dt_pd_s = float(t_tail_abs_s - t_start_abs_s)

    # also make fig4 (same as Step4 visual convention)
    fig4_out = "outputs/fig4_pick_points.png"
    x_ns = t_pd_plot_s * 1e9
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x_ns, y, linewidth=1, label="noisy")
    ax.axhline(Ith, linestyle="--", linewidth=1, label="0.1 Imax")

    # markers in plot-axis coordinates
    # convert abs-time picks to plot-axis: t_plot = (t_abs - t0) + t_shift = t_abs - t0 + (t_mod - t0)
    def abs_to_plot(t_abs: float) -> float:
        return float((t_abs - t0) + t_shift_s)

    def _mark_abs(t_abs: float, label: str) -> None:
        t_plot = abs_to_plot(t_abs)
        x = t_plot * 1e9
        yv = float(np.interp(t_plot, t_pd_plot_s, y))
        ax.axvline(x, linestyle="--", linewidth=1)
        ax.scatter([x], [yv], s=40, marker="o")
        ax.text(x, 0.98, label, transform=ax.get_xaxis_transform(), rotation=90, va="top", ha="right")

    _mark_abs(t_start_abs_s, "t_start")
    # max marker (use plot axis)
    idx_max = int(y.argmax())
    _mark_abs(float(t_pd_abs_s[idx_max]), "t_max")
    _mark_abs(t_tail_abs_s, "t_tail")

    ax.text(0.02, 0.95, f"dt_PD = {dt_pd_s*1e9:.6g} ns", transform=ax.transAxes, va="top")
    ax.set_xlabel("t [ns]")
    ax.set_ylabel(r"$f_{PD}(t)$ [a.u.]")
    ax.grid(True, alpha=0.3)
    ax.set_title("Picked feature points on noisy waveform (demo0)")
    ax.legend(loc="best")
    Path(fig4_out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig4_out, dpi=200)
    plt.close(fig)

    print("Step 4 done.")
    print(f"fig: {fig4_out}")

    # --- Step5: perspective projection inverse (your intended method) ---
    # pulse emission time of the carrier (absolute)
    t_emit_s = pulse_emission_time(i_carrier, cfg, t_ref_s=0.0)

    # observation start relative to pulse generation
    t_PD_start_hat_s = float(t_start_abs_s - t_emit_s)
    dt_PD_hat_s = float(dt_pd_s)

    dt_mod_s = float(cfg.T_mod_s())   # = Δt_mod (original)
    z_PD_m = float(cfg.L_pre_m + cfg.L_mod_m + cfg.L_post_m)  # = z_post

    # estimate beta1 from the observed ray (origin -> (z_PD, t_PD_start))
    beta1_hat = t_PD_start_hat_s / z_PD_m  # [s/m]

    # recover z_mod and t_mod on that ray using similar-triangle scaling
    # (written to keep the geometric meaning explicit)
    z_mod_hat_m = (dt_PD_hat_s / dt_mod_s) * (t_PD_start_hat_s / beta1_hat)  # [m] == (dt_PD/dt_mod)*z_PD
    t_mod_hat_s = beta1_hat * z_mod_hat_m

    l_mod_hat_m = z_mod_hat_m - cfg.L_pre_m

    # truths (relative to pulse emission)
    t_mod_true_rel_s = t_mod_s - t_emit_s
    z_mod_true_m = z_mod_m
    l_mod_true_m = z_mod_true_m - cfg.L_pre_m

    print("[Step5 inverse via perspective projection]")
    print(f"  (given)  dt_mod = T_mod = {dt_mod_s*1e12:.3f} ps")
    print(f"  (given)  z_PD = z_post = {z_PD_m:.6f} m")
    print(f"  (obs)    t_PD_start_hat = {t_PD_start_hat_s*1e9:.6f} ns  (relative to pulse emission)")
    print(f"  (obs)    dt_PD_hat      = {dt_PD_hat_s*1e9:.6f} ns")
    print(f"  (est)    beta1_hat      = {beta1_hat:.6e} s/m")
    print(f"  (est)    z_mod_hat      = {z_mod_hat_m:.6f} m")
    print(f"  (est)    t_mod_hat      = {t_mod_hat_s*1e9:.6f} ns")
    print(f"  (est)    l_mod_hat      = {l_mod_hat_m:.6f} m")
    print("[truth]")
    print(f"  z_mod_true = {z_mod_true_m:.6f} m")
    print(f"  t_mod_true = {t_mod_true_rel_s*1e9:.6f} ns  (relative to pulse emission)")
    print(f"  l_mod_true = {l_mod_true_m:.6f} m")
    print("[errors]")
    print(f"  dz_mod = {(z_mod_hat_m - z_mod_true_m):.6f} m")
    print(f"  dt_mod = {(t_mod_hat_s - t_mod_true_rel_s)*1e12:.3f} ps")
    print(f"  dl_mod = {(l_mod_hat_m - l_mod_true_m):.6f} m")

    # fig5: projection line and (true vs est) points in (z,t) plane
    fig5_out = "outputs/fig5_inverse_projection.png"
    fig, ax = plt.subplots(figsize=(8, 4.8))

    # draw the "ray" defined by (0,0) -> (z_PD, t_PD_start_hat)
    z_line = np.array([0.0, z_PD_m])
    t_line = beta1_hat * z_line
    ax.plot(z_line, t_line*1e9, linewidth=2, label="projection ray")

    # points
    ax.scatter([z_mod_true_m], [t_mod_true_rel_s*1e9], marker="x", s=80, label="true (z_mod,t_mod)")
    ax.scatter([z_mod_hat_m],  [t_mod_hat_s*1e9], marker="o", s=60, label="est (z_mod,t_mod)")
    ax.scatter([z_PD_m], [t_PD_start_hat_s*1e9], marker="^", s=60, label="(z_PD, t_PD_start)")

    ax.set_xlabel("z [m]")
    ax.set_ylabel("t [ns] (relative to pulse emission)")
    ax.grid(True, alpha=0.3)
    ax.set_title("Step5 inverse: perspective projection (demo0)")
    ax.legend(loc="best")
    Path(fig5_out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig5_out, dpi=200)
    plt.close(fig)

    print(f"fig: {fig5_out}")


if __name__ == "__main__":
    main()
