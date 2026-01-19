from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config


@dataclass(frozen=True)
class PDWaveform:
    """Container for Step3 PD waveform output."""

    t_pd_s: np.ndarray
    f_clean: np.ndarray
    f_noisy: np.ndarray
    sigma_noise: float
    meta: dict[str, float]


def make_pd_time_axis(cfg: Config, *, M: float) -> tuple[np.ndarray, dict[str, float]]:
    """Create the PD time axis for Step3.

    Conventions (submitted demo):
    - The caller defines the time origin. In Step3 we use the carrier pulse arrival at z=L_pre as t=0.
    - PD observation window is centered around the modulation duration mapped by M.
    """

    tau_mod_s = cfg.tau_mod_s()
    T_mod_s = cfg.T_mod_s()

    # Window length on the PD time axis.
    T_window_s = cfg.pd_window_factor * M * T_mod_s

    # Sampling step on the PD time axis.
    dt_s = (M * tau_mod_s) / float(cfg.pd_dt_divisor)
    dt_s = max(dt_s, 1e-15)

    # We use [-0.2, 1.2] margins (total span = 1.4 * T_window).
    span_s = 1.4 * T_window_s
    n = int(math.ceil(span_s / dt_s)) + 1
    n = max(n, 50)

    t_pd_s = np.linspace(-0.2 * T_window_s, 1.2 * T_window_s, n)

    meta = {
        "tau_mod_s": float(tau_mod_s),
        "T_mod_s": float(T_mod_s),
        "T_window_s": float(T_window_s),
        "dt_s": float(dt_s),
        "M": float(M),
    }
    return t_pd_s, meta


def modulation_exponential(t_om_s: np.ndarray, *, t_mod_s: float, A: float, tau_s: float) -> np.ndarray:
    """m(t) = A exp(-(t-t_mod)/tau) H(t-t_mod)."""

    out = np.zeros_like(t_om_s, dtype=float)
    mask = t_om_s >= t_mod_s
    if np.any(mask):
        out[mask] = A * np.exp(-(t_om_s[mask] - t_mod_s) / tau_s)
    return out


def generate_pd_waveform(cfg: Config, *, t_mod_s: float, rng: np.random.Generator | None = None) -> PDWaveform:
    """Generate PD waveform using the submitted-demo mapping model.

    Mapping model (inverse mapping form):
      t_om = t_pd / M + t_mod
      f_PD_clean(t_pd) = m(t_om)

    Noise model:
      sigma = alpha * max(f_clean)
      f_noisy = f_clean + N(0, sigma^2)
    """

    if rng is None:
        rng = np.random.default_rng()

    M = cfg.M_time_mag()
    t_pd_s, meta = make_pd_time_axis(cfg, M=M)

    # Inverse mapping to OM-time coordinate.
    t_om_s = t_pd_s / M + float(t_mod_s)
    f_clean = modulation_exponential(
        t_om_s,
        t_mod_s=float(t_mod_s),
        A=float(cfg.A_mod),
        tau_s=float(cfg.tau_mod_s()),
    )

    f_max = float(np.max(f_clean))
    sigma = float(cfg.noise_alpha) * f_max
    noise = rng.normal(loc=0.0, scale=sigma, size=f_clean.shape)
    f_noisy = f_clean + noise

    meta = {
        **meta,
        "t_mod_s": float(t_mod_s),
        "A_mod": float(cfg.A_mod),
        "noise_alpha": float(cfg.noise_alpha),
        "f_max": float(f_max),
        "sigma": float(sigma),
    }

    return PDWaveform(
        t_pd_s=t_pd_s,
        f_clean=f_clean,
        f_noisy=f_noisy,
        sigma_noise=sigma,
        meta=meta,
    )
