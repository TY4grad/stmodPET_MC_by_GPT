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

    v04 submitted-demo policy:
    - Must run out-of-the-box on Windows without requiring env vars.
    - Env vars, when provided, override defaults for easy sweeps.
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
    noise_alpha: float = 0.05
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
    """Load config from environment variables (v04 policy: defaults available).

    Env vars override defaults:
      - RING_RADIUS_M (default 2.5)
      - L_PRE_M       (default 1700)
    Optional:
      - L_MOD_M, L_POST_M, REP_RATE_HZ, N_CHANNELS, DT_SAMPLE_S
      - PULSE_WIDTH_LPRE_S
      - DOMEGA_RAD_S, BETA2_S2_M (default 1.7e-5)
      - KAPPA_TAU, A_MOD
      - NOISE_ALPHA, PD_WINDOW_FACTOR, PD_DT_DIVISOR
      - BETA2_CHIRP_S2_M, BETA2_OM_S2_M
    """

    # Defaults chosen for the submitted demo (matches your v04 notes).
    R = env_float("RING_RADIUS_M", 2.5)
    Lpre = env_float("L_PRE_M", 1700.0)

    R = _validate_positive("ring_radius_m", float(R))
    Lpre = _validate_positive("L_pre_m", float(Lpre))

    n_channels = int(env_int("N_CHANNELS", 100) or 100)
    if n_channels <= 0:
        raise ValueError(f"n_channels must be > 0, got {n_channels!r}")

    pd_dt_divisor = int(env_int("PD_DT_DIVISOR", 200) or 200)
    if pd_dt_divisor <= 0:
        raise ValueError(f"pd_dt_divisor must be > 0, got {pd_dt_divisor!r}")

    return Config(
        ring_radius_m=R,
        L_pre_m=Lpre,
        L_mod_m=float(env_float("L_MOD_M", 2.5)),
        L_post_m=float(env_float("L_POST_M", 1.5e4)),
        rep_rate_hz=float(env_float("REP_RATE_HZ", 100e6)),
        n_channels=n_channels,
        dt_sample_s=float(env_float("DT_SAMPLE_S", 2e-12)),
        pulse_width_Lpre_s=env_float("PULSE_WIDTH_LPRE_S"),
        domega_rad_s=env_float("DOMEGA_RAD_S"),
        beta2_s2_m=env_float("BETA2_S2_M", 1.7e-5),
        kappa_tau=float(env_float("KAPPA_TAU", 0.1)),
        A_mod=float(env_float("A_MOD", 1.0)),
        noise_alpha=float(env_float("NOISE_ALPHA", 0.05)),
        pd_window_factor=float(env_float("PD_WINDOW_FACTOR", 2.0)),
        pd_dt_divisor=pd_dt_divisor,
        beta2_chirp_s2_m=env_float("BETA2_CHIRP_S2_M"),
        beta2_om_s2_m=float(env_float("BETA2_OM_S2_M", 0.0)),
    )
