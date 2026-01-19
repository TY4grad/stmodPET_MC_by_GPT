"""Pulse time model with unified time reference.

Fixed version ensuring pulse_emission_time() and pulse_support_at_z() 
use consistent reference (t=0 at input, z=0).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import Config


@dataclass(frozen=True)
class PulseSupport:
    """Time support interval for a pulse at given z position."""
    t_low_s: float
    t_high_s: float

    def duration_s(self) -> float:
        return self.t_high_s - self.t_low_s

    def center_s(self) -> float:
        return 0.5 * (self.t_low_s + self.t_high_s)


def pulse_emission_time(i: int, cfg: Config, *, t_ref: float = 0.0) -> float:
    """Return pulse emission time with unified reference.
    
    Args:
        i: pulse index
        cfg: configuration
        t_ref: reference time offset (default: 0.0 for input end)
        
    Returns:
        Emission time in seconds from input end (z=0, t=0)
    """
    dt_fi_eff = cfg.dt_pd_s / cfg.n_channels
    return t_ref + i * dt_fi_eff


def pulse_support_at_z(i: int, z: float, cfg: Config, *, t_ref: float = 0.0) -> PulseSupport:
    """Return pulse time support at given z position with unified reference.
    
    Ensures consistency with pulse_emission_time() by using the same t_ref.
    
    Args:
        i: pulse index  
        z: position along fiber (meters)
        cfg: configuration
        t_ref: reference time offset (default: 0.0 for input end)
        
    Returns:
        PulseSupport with times relative to input end (z=0, t=0)
    """
    # Use unified emission time
    t_emit = pulse_emission_time(i, cfg, t_ref=t_ref)
    
    # Pulse center arrives at z after group delay
    t_center = t_emit + cfg.beta1_s_m * z
    
    # Pulse width (FWHM)
    width = cfg.pulse_width_at_Lpre()
    
    # Support interval (simple rectangular model)
    t_low = t_center - 0.5 * width
    t_high = t_center + 0.5 * width
    
    return PulseSupport(t_low_s=t_low, t_high_s=t_high)


def suggest_pulse_indices_around_time(
    *, t_mod_s: float, z_mod_m: float, cfg: Config, span: int = 6
) -> list[int]:
    """Suggest pulse indices around modulation time/position.
    
    Args:
        t_mod_s: modulation time (absolute)
        z_mod_m: modulation z position 
        cfg: configuration
        span: number of indices to return (centered around estimate)
        
    Returns:
        List of pulse indices to consider
    """
    # Estimate which pulse would arrive at z_mod at t_mod
    dt_fi_eff = cfg.dt_pd_s / cfg.n_channels
    
    # Pulse that arrives at z_mod at time t_mod
    # t_mod ≈ t_emit + beta1 * z_mod
    # t_emit ≈ i * dt_fi_eff  
    # Therefore: i ≈ (t_mod - beta1 * z_mod) / dt_fi_eff
    i_center_est = (t_mod_s - cfg.beta1_s_m * z_mod_m) / dt_fi_eff
    i_center = int(round(i_center_est))
    
    # Generate span around center
    half_span = span // 2
    indices = []
    for di in range(-half_span, span - half_span):
        i = i_center + di
        if i >= 0:  # Only non-negative indices
            indices.append(i)
    
    return indices


def validate_time_reference_consistency(cfg: Config, *, i_test: int = 50, z_test: float = 1000.0) -> dict[str, Any]:
    """Validate that pulse_emission_time and pulse_support_at_z use consistent reference.
    
    Args:
        cfg: configuration
        i_test: test pulse index
        z_test: test position
        
    Returns:
        Dictionary with validation results
    """
    # Test at z=0: pulse support should match emission time
    t_emit = pulse_emission_time(i_test, cfg)
    support_at_origin = pulse_support_at_z(i_test, 0.0, cfg)
    
    # Center of pulse support at z=0 should equal emission time
    t_center_at_origin = support_at_origin.center_s()
    consistency_error_s = t_center_at_origin - t_emit
    
    # Test at arbitrary z: should follow group velocity
    support_at_z = pulse_support_at_z(i_test, z_test, cfg)
    t_center_at_z = support_at_z.center_s()
    expected_delay = cfg.beta1_s_m * z_test
    expected_t_center = t_emit + expected_delay
    propagation_error_s = t_center_at_z - expected_t_center
    
    return {
        'i_test': i_test,
        'z_test': z_test,
        't_emit_s': t_emit,
        't_center_at_origin_s': t_center_at_origin,
        'consistency_error_s': consistency_error_s,
        'consistency_error_ns': consistency_error_s * 1e9,
        't_center_at_z_s': t_center_at_z,
        'expected_t_center_s': expected_t_center,
        'propagation_error_s': propagation_error_s,
        'propagation_error_ns': propagation_error_s * 1e9,
        'is_consistent': abs(consistency_error_s) < 1e-12 and abs(propagation_error_s) < 1e-12
    }
