"""Configuration for analytical validation with noise=0 default."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

CARRIER_TIEBREAK: str = "min_i"


def env_float(name: str, default: float | None = None) -> float | None:
    """Read a float from environment variables."""
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return float(v)


def env_int(name: str, default: int | None = None) -> int | None:
    """Read an int from environment variables."""
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return int(v)


@dataclass(frozen=True)
class Config:
    """Global configuration.

    v07 analytical-validation policy:
    - NOISE_ALPHA=0 by default for analytical validation
    - Must run out-of-the-box on Windows without requiring env vars
    - Env vars, when provided, override defaults for easy sweeps
    """

    # --- Geometry ---
    ring_radius_m: float
    L_pre_m: float

    # --- Optical/modulator lengths ---
    L_mod_m: float = 2.5

    # --- Post-chirp length (time magnification) ---
    L_post_m: float = 1.5e4

    # --- Timing / sampling ---
    rep_rate_hz: float = 100e6
    n_channels: int = 100
    dt_sample_s: float = 2e-12  # time grid step for waveform/zt plots

    # --- Pulse / dispersion model for z-t visualization ---
    pulse_width_Lpre_s: float | None = 3.10e-10  # 310 ps # Δt_p(L_pre)
    domega_rad_s: float | None = None        # spectral width used to render wedge, optional
    beta2_s2_m: float | None = 1.7e-5        # β2 at ωc, optional

    # --- Modulation model ---
    kappa_tau: float = 0.1
    A_mod: float = 1.0

    # --- Step 3 (PD waveform) ---
    noise_alpha: float = 0.0  # Changed: 0.0 for analytical validation (was 0.05)
    pd_window_factor: float = 2.0
    pd_dt_divisor: int = 200

    # --- Dispersion for time magnification (optional) ---
    beta2_chirp_s2_m: float | None = None
    beta2_om_s2_m: float = 0.0

    # --- Physical constants ---
    c_m_s: float = 299_792_458.0
    ng: float = 1.46

    @property
    def dt_pd_s(self) -> float:
        return 1.0 / self.rep_rate_hz

    @property
    def dt_fi_eff_s(self) -> float:
        return self.dt_pd_s / self.n_channels

    @property
    def beta1_s_m(self) -> float:
        return self.ng / self.c_m_s

    def pulse_width_at_Lpre(self) -> float:
        """Return Δt_p(L_pre).

        Priority:
        1) Explicit pulse_width_Lpre_s
        2) Compute from |beta2|*|domega|*L_pre if all present
        """
        if self.pulse_width_Lpre_s is not None:
            return float(self.pulse_width_Lpre_s)
        if self.beta2_s2_m is not None and self.domega_rad_s is not None:
            return abs(self.beta2_s2_m) * abs(self.domega_rad_s) * self.L_pre_m
        raise ValueError(
            "pulse_width_Lpre_s is required unless beta2_s2_m and domega_rad_s are provided"
        )

    def tau_mod_s(self) -> float:
        return self.kappa_tau * self.pulse_width_at_Lpre()

    def T_mod_s(self) -> float:
        return self.tau_mod_s() * math.log(10.0)

    def M_time_mag(self) -> float:
        """Time magnification factor M (v05 §2.4.2).

        Submitted-demo definition:
          M = |β2_chirp L_pre + β2_om L_mod + β2_chirp L_post| / |β2_chirp L_pre + β2_om L_mod|
        where β2_om defaults to 0.
        """
        beta2_ch = self.beta2_chirp_s2_m if self.beta2_chirp_s2_m is not None else self.beta2_s2_m
        if beta2_ch is None:
            raise ValueError("beta2_s2_m (or beta2_chirp_s2_m) is required to compute M")
        num = beta2_ch * (self.L_pre_m + self.L_post_m) + self.beta2_om_s2_m * self.L_mod_m
        den = beta2_ch * self.L_pre_m + self.beta2_om_s2_m * self.L_mod_m
        if abs(den) == 0.0:
            raise ValueError("Invalid parameters: denominator for M is zero")
        return abs(num) / abs(den)


def _validate_positive(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number, got {value!r}")
    if value <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value!r}")
    return float(value)


def load_config_from_env() -> Config:
    """Load config from environment variables.
    
    v07 policy: noise_alpha defaults to 0.0 for analytical validation.
    
    Env vars override defaults:
      - RING_RADIUS_M (default 2.5)
      - L_PRE_M       (default 1700)
    Optional:
      - L_MOD_M, L_POST_M, REP_RATE_HZ, N_CHANNELS, DT_SAMPLE_S
      - PULSE_WIDTH_LPRE_S
      - DOMEGA_RAD_S, BETA2_S2_M (default 1.7e-5)
      - KAPPA_TAU, A_MOD
      - NOISE_ALPHA (default 0.0), PD_WINDOW_FACTOR, PD_DT_DIVISOR
      - BETA2_CHIRP_S2_M, BETA2_OM_S2_M
    """

    # Defaults for submitted demo (matches your v05 notes)
    defaults = {
        "ring_radius_m": 2.5,
        "L_pre_m": 1700.0,
        "L_mod_m": 2.5,
        "L_post_m": 15000.0,
        "rep_rate_hz": 100e6,
        "n_channels": 100,
        "dt_sample_s": 2e-12,
        "pulse_width_Lpre_s": 3.10e-10,
        "domega_rad_s": None,
        "beta2_s2_m": 1.7e-5,
        "kappa_tau": 0.1,
        "A_mod": 1.0,
        "noise_alpha": 0.0,  # KEY CHANGE: analytical validation default
        "pd_window_factor": 2.0,
        "pd_dt_divisor": 200,
        "beta2_chirp_s2_m": None,
        "beta2_om_s2_m": 0.0,
        "c_m_s": 299_792_458.0,
        "ng": 1.46,
    }

    # Load from env, falling back to defaults
    ring_radius_m = env_float("RING_RADIUS_M", defaults["ring_radius_m"])
    L_pre_m = env_float("L_PRE_M", defaults["L_pre_m"])

    if ring_radius_m is None or L_pre_m is None:
        raise ValueError("RING_RADIUS_M and L_PRE_M are required")

    return Config(
        ring_radius_m=_validate_positive("ring_radius_m", ring_radius_m),
        L_pre_m=_validate_positive("L_pre_m", L_pre_m),
        L_mod_m=_validate_positive("L_mod_m", env_float("L_MOD_M", defaults["L_mod_m"])),
        L_post_m=_validate_positive("L_post_m", env_float("L_POST_M", defaults["L_post_m"])),
        rep_rate_hz=_validate_positive("rep_rate_hz", env_float("REP_RATE_HZ", defaults["rep_rate_hz"])),
        n_channels=env_int("N_CHANNELS", defaults["n_channels"]),
        dt_sample_s=_validate_positive("dt_sample_s", env_float("DT_SAMPLE_S", defaults["dt_sample_s"])),
        pulse_width_Lpre_s=env_float("PULSE_WIDTH_LPRE_S", defaults["pulse_width_Lpre_s"]),
        domega_rad_s=env_float("DOMEGA_RAD_S", defaults["domega_rad_s"]),
        beta2_s2_m=env_float("BETA2_S2_M", defaults["beta2_s2_m"]),
        kappa_tau=_validate_positive("kappa_tau", env_float("KAPPA_TAU", defaults["kappa_tau"])),
        A_mod=_validate_positive("A_mod", env_float("A_MOD", defaults["A_mod"])),
        noise_alpha=env_float("NOISE_ALPHA", defaults["noise_alpha"]),  # Can be 0.0
        pd_window_factor=_validate_positive("pd_window_factor", env_float("PD_WINDOW_FACTOR", defaults["pd_window_factor"])),
        pd_dt_divisor=env_int("PD_DT_DIVISOR", defaults["pd_dt_divisor"]),
        beta2_chirp_s2_m=env_float("BETA2_CHIRP_S2_M", defaults["beta2_chirp_s2_m"]),
        beta2_om_s2_m=env_float("BETA2_OM_S2_M", defaults["beta2_om_s2_m"]),
        c_m_s=defaults["c_m_s"],
        ng=defaults["ng"],
    )
