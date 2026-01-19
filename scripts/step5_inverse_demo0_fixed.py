#!/usr/bin/env python3
"""Step 5: Inverse estimation using perspective projection (similarity model A).

Fixed version with unified time reference (pulse emission as t=0) and analytical similarity.

Rules:
- Running this script must re-generate figures 1..5 (overwrite OK).
- Uses NOISE_ALPHA=0 for analytical validation.
- Time reference: pulse emission time as t=0.
- Analytical similarity: z_mod_hat = z_PD * (dt_mod / dt_PD).

Usage (PowerShell example):
  $env:RING_RADIUS_M='2.5'
  $env:L_PRE_M='1700'
  $env:PULSE_WIDTH_LPRE_S='3.10e-10'
  $env:BETA2_S2_M='1.7e-5'
  $env:NOISE_ALPHA='0'  # Critical: set to 0 for analytical validation
  python .\scripts\step5_inverse_demo0_fixed.py
"""

import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from petst.config import load_config_from_env
from petst.forward import make_demo_event
from petst.modulation import select_carrier_index
from petst.pulse import pulse_emission_time, suggest_pulse_indices_around_time, pulse_support_at_z
from petst.plotting import plot_ring_geometry, plot_zt_modulation_and_pulses, plot_pd_waveform
from petst.waveform import generate_pd_waveform
from petst.geometry import arc_length_to_xy, xy_to_arc_length


def find_threshold_crossing(t_array, y_array, threshold, mode="rising"):
    """Find threshold crossing with linear interpolation."""
    if mode == "rising":
        mask = y_array >= threshold
        if not np.any(mask):
            return float(t_array[0])
        idx = np.argmax(mask)
    else:  # falling
        mask = y_array >= threshold
        if not np.any(mask):
            return float(t_array[-1])
        indices = np.where(mask)[0]
        idx = indices[-1] + 1 if indices[-1] + 1 < len(y_array) else indices[-1]
    
    if idx == 0 or idx >= len(y_array) - 1:
        return float(t_array[idx if idx < len(y_array) else -1])
    
    # Linear interpolation
    t1, t2 = t_array[idx-1], t_array[idx]
    y1, y2 = y_array[idx-1], y_array[idx]
    
    if abs(y2 - y1) < 1e-15:
        return float(t1)
    
    t_cross = t1 + (threshold - y1) * (t2 - t1) / (y2 - y1)
    return float(t_cross)


def main() -> None:
    cfg = load_config_from_env()
    
    print("=== Step5: Analytical inverse with unified time reference ===")
    print(f"NOISE_ALPHA = {cfg.noise_alpha} (should be 0 for analytical validation)")
    
    # --- Step1: ring geometry (same as before) ---
    demo = make_demo_event(cfg)
    print("\n[demo0 truth]")
    print(f"  R={cfg.ring_radius_m} m")
    print(f"  r_emit_xy_m={demo.r_emit_xy_m}")
    print(f"  phi_deg={demo.phi_rad*180.0/np.pi:.3f}")
    print(f"  h1: l={demo.h1.l_m:.6f} m, t={demo.h1.t_s:.6e} s")
    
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

    # --- Step2: z-t diagram and carrier selection ---
    z_mod_m = float(
        np.clip(
            float(os.getenv("Z_MOD_M", cfg.L_pre_m + 0.5 * cfg.L_mod_m)),
            0.0,
            cfg.L_pre_m + cfg.L_mod_m,
        )
    )
    
    # Fixed: use unified pulse emission time reference
    t_mod_abs_s = cfg.beta1_s_m * z_mod_m + 0.5 * cfg.dt_pd_s
    t_mod_s = float(os.getenv("T_MOD_S", t_mod_abs_s))

    indices = suggest_pulse_indices_around_time(t_mod_s=t_mod_s, z_mod_m=z_mod_m, cfg=cfg, span=6)
    i_carrier, scores, win = select_carrier_index(
        indices,
        z_mod_m=z_mod_m,
        t_mod_s=t_mod_s,
        cfg=cfg,
        amp_thresh=0.1,
    )

    # Truth values for validation
    z_mod_true_m = z_mod_m
    l_mod_true_m = z_mod_true_m - cfg.L_pre_m
    t_emit_s = pulse_emission_time(i_carrier, cfg)
    t_mod_true_rel_s = t_mod_s - t_emit_s  # True relative time
    
    print(f"\n[Truth values - unified reference]")
    print(f"  z_mod_true = {z_mod_true_m:.6f} m")
    print(f"  l_mod_true = {l_mod_true_m:.6f} m") 
    print(f"  t_emit = {t_emit_s:.6e} s ({t_emit_s*1e9:.6f} ns)")
    print(f"  t_mod_abs = {t_mod_s:.6e} s")
    print(f"  t_mod_true_rel = {t_mod_true_rel_s:.6e} s ({t_mod_true_rel_s*1e9:.6f} ns)")

    # Generate z-t plots (unchanged)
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

    # zoom version
    z0 = cfg.L_pre_m
    zend = cfg.L_pre_m + cfg.L_mod_m
    z_grid_zoom = np.linspace(z0, zend, 400)

    carrier_at_z0 = pulse_support_at_z(i_carrier, float(z0), cfg)
    t0 = carrier_at_z0.t_low_s  # Carrier arrival at z=L_pre
    
    # Validation: check if t0 matches expected value
    t0_expected = t_emit_s + cfg.beta1_s_m * cfg.L_pre_m
    t0_error_ns = (t0 - t0_expected) * 1e9
    print(f"\n[Time reference validation]")
    print(f"  t0 (carrier at L_pre) = {t0:.6e} s ({t0*1e9:.6f} ns)")
    print(f"  t0_expected = t_emit + beta1*L_pre = {t0_expected:.6e} s ({t0_expected*1e9:.6f} ns)")
    print(f"  t0_error = {t0_error_ns:.6f} ns (should be ~0)")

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

    # --- Step3: PD waveform with unified time reference ---
    # Generate waveform with t=0 at carrier arrival at z=L_pre
    t_mod_rel_s = t_mod_s - t0
    wf = generate_pd_waveform(cfg, t_mod_s=float(t_mod_rel_s))
    
    # Convert to absolute time (pulse emission reference)
    t_pd_abs_s = wf.t_pd_s + t0
    t_pd_rel_s = t_pd_abs_s - t_emit_s  # Relative to pulse emission
    
    # Plot time (for visualization, same as before)
    t_shift_s = t_mod_s - t0
    t_pd_plot_s = wf.t_pd_s + t_shift_s

    fig3_out = "outputs/fig3_waveform.png"
    plot_pd_waveform(
        outpath=fig3_out,
        t_pd_s=t_pd_plot_s,
        f_clean=wf.f_clean,
        f_noisy=wf.f_noisy,
        title=(
            "PD waveform (demo0, NOISE=0) | "
            f"M={wf.meta['M']:.3g}, tau_mod={wf.meta['tau_mod_s']:.3g} s, "
            f"alpha={wf.meta.get('noise_alpha', cfg.noise_alpha):.3g}"
        ),
        x_unit="ns",
        vline_s=t_shift_s,
        vline_label="t_mod",
    )
    print("Step 3 done.")
    print(f"fig: {fig3_out}")

    # --- Step4: Feature point extraction with unified time reference ---
    y = wf.f_noisy if cfg.noise_alpha > 0 else wf.f_clean
    Imax = float(y.max())
    Ith = 0.1 * Imax

    # Extract features on pulse-emission relative time axis
    t_start_rel_s = find_threshold_crossing(t_pd_rel_s, y, Ith, mode="rising")
    t_tail_rel_s = find_threshold_crossing(t_pd_rel_s, y, Ith, mode="falling")
    dt_pd_s = float(t_tail_rel_s - t_start_rel_s)

    # Convert back to absolute for fig4 display
    t_start_abs_s = t_start_rel_s + t_emit_s
    t_tail_abs_s = t_tail_rel_s + t_emit_s

    # Generate fig4 (same visual as before)
    fig4_out = "outputs/fig4_pick_points.png"
    x_ns = t_pd_plot_s * 1e9
    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x_ns, y, linewidth=1, label="clean" if cfg.noise_alpha == 0 else "noisy")
    ax.axhline(Ith, linestyle="--", linewidth=1, label="0.1 Imax")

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
    idx_max = int(y.argmax())
    t_max_abs_s = t_pd_abs_s[idx_max]
    _mark_abs(t_max_abs_s, "t_max")
    _mark_abs(t_tail_abs_s, "t_tail")

    # Add unified time reference info
    ax.text(0.02, 0.95, f"dt_PD = {dt_pd_s*1e9:.6g} ns\nt_start_rel = {t_start_rel_s*1e9:.6g} ns", 
            transform=ax.transAxes, va="top", fontsize=9)
    ax.set_xlabel("t [ns] (plot axis)")
    ax.set_ylabel(r"$f_{PD}(t)$ [a.u.]")
    ax.grid(True, alpha=0.3)
    ax.set_title("Feature points (unified time reference)")
    ax.legend(loc="best")
    Path(fig4_out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig4_out, dpi=200)
    plt.close(fig)

    print("Step 4 done.")
    print(f"fig: {fig4_out}")
    print(f"\n[Feature points - pulse emission reference]")
    print(f"  t_start_rel = {t_start_rel_s*1e9:.6f} ns")
    print(f"  t_tail_rel = {t_tail_rel_s*1e9:.6f} ns") 
    print(f"  dt_PD = {dt_pd_s*1e9:.6f} ns")

    # --- Step5: Analytical inverse using similarity model (A) ---
    # Known parameters
    dt_mod_s = cfg.T_mod_s()  # True modulation duration
    z_pd_m = cfg.L_pre_m + cfg.L_mod_m + cfg.L_post_m  # PD position
    
    print(f"\n[Analytical inverse - similarity model A]")
    print(f"  dt_mod = T_mod = {dt_mod_s*1e9:.6f} ns")
    print(f"  dt_PD = {dt_pd_s*1e9:.6f} ns") 
    print(f"  z_PD = {z_pd_m:.6f} m")
    
    # Similarity equations (A)
    if dt_pd_s > 0:
        duration_ratio = dt_mod_s / dt_pd_s
        z_mod_hat_m = z_pd_m * duration_ratio
        l_mod_hat_m = z_mod_hat_m - cfg.L_pre_m
        
        # For start time similarity, use the relative time
        if z_pd_m > 0:
            t_mod_hat_rel_s = t_start_rel_s * (z_mod_hat_m / z_pd_m)
        else:
            t_mod_hat_rel_s = 0.0
    else:
        z_mod_hat_m = z_pd_m
        l_mod_hat_m = cfg.L_mod_m * 0.5
        t_mod_hat_rel_s = 0.0
    
    # Validation errors
    dz_m = z_mod_hat_m - z_mod_true_m
    dl_m = l_mod_hat_m - l_mod_true_m  
    dt_rel_s = t_mod_hat_rel_s - t_mod_true_rel_s
    
    print(f"\n[Estimation results]")
    print(f"  z_mod_hat = {z_mod_hat_m:.6f} m")
    print(f"  l_mod_hat = {l_mod_hat_m:.6f} m")
    print(f"  t_mod_hat_rel = {t_mod_hat_rel_s*1e9:.6f} ns")
    
    print(f"\n[Errors (hat - true)]")
    print(f"  dz = {dz_m:.6f} m ({dz_m*1000:.3f} mm)")
    print(f"  dl = {dl_m:.6f} m ({dl_m*1000:.3f} mm)") 
    print(f"  dt_rel = {dt_rel_s*1e9:.6f} ns")
    
    # Check if analytical similarity works (errors should be ~0 for noise=0)
    max_error_mm = max(abs(dz_m), abs(dl_m)) * 1000
    print(f"\n[Validation]")
    print(f"  Max spatial error = {max_error_mm:.6f} mm")
    if max_error_mm < 1.0:  # Less than 1mm
        print("  OK ANALYTICAL SIMILARITY VALIDATED")
    else:
        print("  FAIL FORWARD/INVERSE MISMATCH DETECTED")
    
    # --- Fig5: Perspective projection visualization ---
    fig5_out = "outputs/fig5_inverse_projection.png"
    fig, ax = plt.subplots(figsize=(10, 6))

    # Draw ray from origin to PD observation point
    beta1_hat = cfg.beta1_s_m  # Use known value for visualization
    z_line = np.array([0.0, z_pd_m])
    t_line_rel = beta1_hat * z_line  # Relative to pulse emission
    ax.plot(z_line, t_line_rel*1e9, 'k-', linewidth=2, label="perspective ray (β₁z)")

    # Points
    ax.scatter([z_mod_true_m], [t_mod_true_rel_s*1e9], marker="x", s=100, c='red', 
               label=f"true (z={z_mod_true_m:.1f}m, t={t_mod_true_rel_s*1e9:.1f}ns)")
    ax.scatter([z_mod_hat_m], [t_mod_hat_rel_s*1e9], marker="o", s=80, c='blue',
               label=f"est (z={z_mod_hat_m:.1f}m, t={t_mod_hat_rel_s*1e9:.1f}ns)")
    ax.scatter([z_pd_m], [t_start_rel_s*1e9], marker="^", s=80, c='green',
               label=f"obs (z={z_pd_m:.0f}m, t={t_start_rel_s*1e9:.1f}ns)")

    ax.set_xlabel("z [m]")
    ax.set_ylabel("t [ns] (relative to pulse emission)")
    ax.grid(True, alpha=0.3)
    ax.set_title("Step5: Perspective projection inverse (similarity model A)")
    ax.legend(loc="best")
    
    # Add error info
    error_text = f"Errors: dZ={dz_m*1000:.1f}mm, dT={dt_rel_s*1e9:.1f}ns"
    ax.text(0.02, 0.98, error_text, transform=ax.transAxes, va="top", 
            bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))
    
    Path(fig5_out).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(fig5_out, dpi=200)
    plt.close(fig)

    print("Step 5 done.")
    print(f"fig: {fig5_out}")
    
    # Final summary
    print(f"\n=== SUMMARY ===")
    print(f"Time reference: Unified (pulse emission at t=0)")
    print(f"Noise level: alpha = {cfg.noise_alpha}")
    print(f"Carrier index: i = {i_carrier}")
    print(f"Max error: {max_error_mm:.6f} mm")
    if max_error_mm < 1.0:
        print("Result: OK ANALYTICAL SIMILARITY VALIDATED")
    else:
        print("Result: FAIL FORWARD/INVERSE MISMATCH DETECTED")
        print("  Need to align Step3 forward with similarity model A")


if __name__ == "__main__":
    main()
