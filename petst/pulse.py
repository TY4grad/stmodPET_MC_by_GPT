"""Pulse time model with unified time reference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Config


@dataclass(frozen=True)
class PulseSlice:
    """Time support interval for a pulse at given z position."""

    t_low_s: float
    t_high_s: float

    def duration_s(self) -> float:
        return self.t_high_s - self.t_low_s

    def center_s(self) -> float:
        return 0.5 * (self.t_low_s + self.t_high_s)

    def interval(self) -> tuple[float, float]:
        return (self.t_low_s, self.t_high_s)


PulseSupport = PulseSlice


def pulse_emission_time(i: int, cfg: Config) -> float:
    """Pulse emission time at the input (z=0, t=0 reference)."""
    dt_fi_eff = cfg.dt_pd_s / cfg.n_channels
    return i * dt_fi_eff


def pulse_support_at_z(i: int, z: float, cfg: Config) -> PulseSlice:
    """Pulse support time at position z with unified reference."""
    t_emit = pulse_emission_time(i, cfg)
    t_low = t_emit + cfg.beta1_s_m * z
    width = cfg.pulse_width_at_Lpre()
    return PulseSlice(
        t_low_s=t_low,
        t_high_s=t_low + width,
    )


def suggest_pulse_indices_around_time(
    *, t_mod_s: float, z_mod_m: float, cfg: Config, span: int = 6
) -> list[int]:
    """Suggest pulse indices around modulation time/position."""
    dt_fi_eff = cfg.dt_pd_s / cfg.n_channels
    i_center_est = (t_mod_s - cfg.beta1_s_m * z_mod_m) / dt_fi_eff
    i_center = int(round(i_center_est))

    half_span = span // 2
    indices = []
    for di in range(-half_span, span - half_span):
        i = i_center + di
        if i >= 0:
            indices.append(i)

    return indices


def validate_time_reference_consistency(
    cfg: Config, *, i_test: int = 50, z_test: float = 1000.0
) -> dict[str, Any]:
    """Validate consistent time origin between emission and support."""
    t_emit = pulse_emission_time(i_test, cfg)
    support_at_origin = pulse_support_at_z(i_test, 0.0, cfg)
    t_low_at_origin = support_at_origin.t_low_s
    consistency_error_s = t_low_at_origin - t_emit

    support_at_z = pulse_support_at_z(i_test, z_test, cfg)
    t_low_at_z = support_at_z.t_low_s
    expected_t_low = t_emit + cfg.beta1_s_m * z_test
    propagation_error_s = t_low_at_z - expected_t_low

    return {
        "i_test": i_test,
        "z_test": z_test,
        "t_emit_s": t_emit,
        "t_low_at_origin_s": t_low_at_origin,
        "consistency_error_s": consistency_error_s,
        "consistency_error_ns": consistency_error_s * 1e9,
        "t_low_at_z_s": t_low_at_z,
        "expected_t_low_s": expected_t_low,
        "propagation_error_s": propagation_error_s,
        "propagation_error_ns": propagation_error_s * 1e9,
        "is_consistent": abs(consistency_error_s) < 1e-12
        and abs(propagation_error_s) < 1e-12,
    }
