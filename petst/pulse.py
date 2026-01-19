from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Config


@dataclass(frozen=True)
class PulseSlice:
    """Time support of a pulse at a particular z."""

    i: int
    t_low_s: float
    t_high_s: float

    def interval(self) -> tuple[float, float]:
        return (self.t_low_s, self.t_high_s)


def pulse_emission_time(i: int, cfg: Config, t_ref_s: float = 0.0) -> float:
    """Pulse emission time at the system input.

    This uses the effective interval seen from the modulation (Δt_FI,eff).
    """

    return t_ref_s + i * cfg.dt_fi_eff_s


def pulse_support_at_z(i: int, z_m: float, cfg: Config, t_ref_s: float = 0.0) -> PulseSlice:
    """Return [t_low, t_high] for pulse i at position z.

    Model:
      - Central arrival time: t_c = t_emit(i) + β1 z
      - If (β2, Δω) available: wedge half-width = |β2| (Δω/2) z
      - Else: rectangle width scaled linearly so that width(L_pre)=Δt_p(L_pre)
    """

    t_emit = pulse_emission_time(i, cfg, t_ref_s=t_ref_s)
    t_c = t_emit + cfg.beta1_s_m * z_m

    if cfg.beta2_s2_m is not None and cfg.domega_rad_s is not None:
        half = abs(cfg.beta2_s2_m) * 0.5 * abs(cfg.domega_rad_s) * z_m
        return PulseSlice(i=i, t_low_s=t_c - half, t_high_s=t_c + half)

    # Rectangle (no spectral params): scale linearly with z to keep physical monotonicity
    width_Lpre = cfg.pulse_width_at_Lpre()
    scale = (z_m / cfg.L_pre_m) if cfg.L_pre_m > 0 else 1.0
    width = width_Lpre * max(scale, 0.0)
    half = 0.5 * width
    return PulseSlice(i=i, t_low_s=t_c - half, t_high_s=t_c + half)


def pulse_band_at_z_for_indices(indices: list[int], z_m: float, cfg: Config, t_ref_s: float = 0.0) -> list[PulseSlice]:
    return [pulse_support_at_z(i, z_m, cfg, t_ref_s=t_ref_s) for i in indices]


def suggest_pulse_indices_around_time(t_mod_s: float, z_mod_m: float, cfg: Config, span: int = 6) -> list[int]:
    """Pick pulse indices around the expected carrier region.

    Uses the central-arrival-time estimate to locate the nearest i.
    """
    t_ref = 0.0
    # t_mod ≈ i*Δt_eff + β1 z_mod => i ≈ (t_mod - β1 z_mod)/Δt_eff
    i0 = int(round((t_mod_s - cfg.beta1_s_m * z_mod_m - t_ref) / cfg.dt_fi_eff_s))
    return list(range(i0 - span, i0 + span + 1))
