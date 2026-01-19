from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


def plot_zt_modulation_and_pulses(
    outpath: str | Path,
    z_min_m: float,
    z_max_m: float,
    pulses: list[tuple[int, np.ndarray, np.ndarray]],
    z_mod_m: float,
    t_mod_s: float,
    T_mod_s: float,
    i_carrier: int,
    title: str | None = None,
    time_shift_s: float = 0.0,
    show_carrier_text: bool = True,
    y_min_s: float | None = None,
    y_max_s: float | None = None,
) -> None:
    """Plot z-t diagram with pulse existence regions and modulation window.

    Parameters
    - pulses: list of (i, t_low(z), t_high(z)) arrays evaluated on a z grid.
    """
    outpath = Path(outpath)

    fig, ax = plt.subplots(figsize=(8, 4.8))
    z_grid = np.linspace(z_min_m, z_max_m, 400)

    for i, t_low, t_high in pulses:
        # filled band for each pulse
        label = None
        alpha = 0.12
        lw = 1.0
        if i == i_carrier:
            alpha = 0.25
            lw = 2.0
            label = f"carrier pulse (i={i_carrier})"
        ax.fill_between(z_grid, t_low - time_shift_s, t_high - time_shift_s, alpha=alpha, label=label)
        ax.plot(z_grid, t_low - time_shift_s, linewidth=lw)
        ax.plot(z_grid, t_high - time_shift_s, linewidth=lw)

    # modulation at fixed z
    ax.plot(
        [z_mod_m, z_mod_m],
        [t_mod_s - time_shift_s, t_mod_s + T_mod_s - time_shift_s],
        linestyle="--",
        linewidth=2,
        label="modulation window",
    )
    ax.scatter([z_mod_m], [t_mod_s - time_shift_s], s=30, marker="x", label=r"$(z_{mod},t_{mod})$")

    ax.set_xlabel("z [m]")
    ax.set_ylabel("t [s]")
    if y_min_s is not None or y_max_s is not None:
        ax.set_ylim(
            bottom=y_min_s if y_min_s is not None else None,
            top=y_max_s if y_max_s is not None else None,
        )
    ax.grid(True, alpha=0.3)
    if title is None:
        title = f"z–t diagram (carrier i={i_carrier})"
    ax.set_title(title)
    ax.legend(loc="best")

    if show_carrier_text:
        ax.text(
            0.02,
            0.98,
            f"carrier pulse index i={i_carrier}",
            transform=ax.transAxes,
            va="top",
        )

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_ring_geometry(
    outpath: str | Path,
    ring_radius_m: float,
    r_emit_xy_m: np.ndarray,
    p1_xy_m: np.ndarray,
    p2_xy_m: np.ndarray,
    show_arc_lengths: bool = True,
) -> None:
    outpath = Path(outpath)

    fig, ax = plt.subplots(figsize=(6, 6))

    # ring
    theta = np.linspace(0, 2 * np.pi, 600)
    ax.plot(ring_radius_m * np.cos(theta), ring_radius_m * np.sin(theta))

    # points
    ax.scatter([r_emit_xy_m[0]], [r_emit_xy_m[1]], marker="x", s=80, label=r"$r_{emit}$")
    ax.scatter([p1_xy_m[0]], [p1_xy_m[1]], s=50, label=r"$p_1$")
    ax.scatter([p2_xy_m[0]], [p2_xy_m[1]], s=50, label=r"$p_2$")

    # LOR line
    ax.plot([p1_xy_m[0], p2_xy_m[0]], [p1_xy_m[1], p2_xy_m[1]], linestyle="--", label="LOR")

    if show_arc_lengths:
        # simple annotations at the hit points
        ax.annotate("p1", (p1_xy_m[0], p1_xy_m[1]), textcoords="offset points", xytext=(6, 6))
        ax.annotate("p2", (p2_xy_m[0], p2_xy_m[1]), textcoords="offset points", xytext=(6, 6))

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x [m]")
    ax.set_ylabel("y [m]")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)


def plot_pd_waveform(
    outpath: str | Path,
    t_pd_s: np.ndarray,
    f_clean: np.ndarray,
    f_noisy: np.ndarray,
    title: str | None = None,
    x_unit: str = "ns",
    vline_s: float | None = None,
    vline_label: str | None = None,
) -> None:
    """Plot clean and noisy PD waveform on the same axes.

    Notes
    - The submitted demo uses dimensionless intensity.
    - Time origin is whatever the caller defines.
    """
    outpath = Path(outpath)

    if x_unit == "ps":
        x = t_pd_s * 1e12
        vline_x = None if vline_s is None else vline_s * 1e12
        xlabel = "t [ps]"
    elif x_unit == "us":
        x = t_pd_s * 1e6
        vline_x = None if vline_s is None else vline_s * 1e6
        xlabel = "t [µs]"
    else:
        x = t_pd_s * 1e9
        vline_x = None if vline_s is None else vline_s * 1e9
        xlabel = "t [ns]"

    fig, ax = plt.subplots(figsize=(8, 4.8))
    ax.plot(x, f_clean, linewidth=2, label="clean")
    ax.plot(x, f_noisy, linewidth=1, label="noisy")
    if vline_x is not None:
        ax.axvline(vline_x, linestyle="--", linewidth=1, color="k")
        if vline_label:
            ax.text(
                vline_x,
                0.98,
                vline_label,
                transform=ax.get_xaxis_transform(),
                rotation=90,
                va="top",
                ha="right",
            )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(r"$f_{PD}(t)$ [a.u.]")
    ax.grid(True, alpha=0.3)
    if title is None:
        title = "PD waveform (clean vs noisy)"
    ax.set_title(title)
    ax.legend(loc="best")

    outpath.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200)
    plt.close(fig)
