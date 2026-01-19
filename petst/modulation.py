from __future__ import annotations

import math
from dataclasses import dataclass

from .config import CARRIER_TIEBREAK, Config
from .pulse import PulseSlice, pulse_support_at_z


@dataclass(frozen=True)
class ModulationWindow:
    t_start_s: float
    t_end_s: float

    def duration(self) -> float:
        return self.t_end_s - self.t_start_s


def modulation_window(t_mod_s: float, cfg: Config, amp_thresh: float = 0.1) -> ModulationWindow:
    """Time interval where m(t) >= amp_thresh * A.

    For exponential decay m(t)=A exp(-(t-t_mod)/tau) (t>=t_mod),
    the time to reach amp_thresh is tau*ln(1/amp_thresh).
    """
    tau = cfg.tau_mod_s()
    T = tau * math.log(1.0 / amp_thresh)
    return ModulationWindow(t_start_s=t_mod_s, t_end_s=t_mod_s + T)


def overlap_len(a: tuple[float, float], b: tuple[float, float]) -> float:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    return max(0.0, hi - lo)


def select_carrier_index(
    indices: list[int],
    z_mod_m: float,
    t_mod_s: float,
    cfg: Config,
    amp_thresh: float = 0.1,
    t_ref_s: float = 0.0,
) -> tuple[int, dict[int, float], ModulationWindow]:
    """Return i_carrier maximizing overlap with modulation window at z_mod.

    Overlap is computed between:
      - modulation window [t_mod, t_mod+T_mod]
      - pulse support at z_mod: [t_low(i), t_high(i)]
    """
    win = modulation_window(t_mod_s, cfg, amp_thresh=amp_thresh)
    scores: dict[int, float] = {}
    t_in: dict[int, float] = {}
    for i in indices:
        sl = pulse_support_at_z(i, z_mod_m, cfg, t_ref_s=t_ref_s)
        s = overlap_len(sl.interval(), (win.t_start_s, win.t_end_s))
        scores[i] = s
        t_in[i] = sl.t_low_s

    max_ol = max(scores.values())
    tol = max(1e-15, 1e-12 * max_ol)
    cands = [i for i, ol in scores.items() if ol >= max_ol - tol]

    if CARRIER_TIEBREAK == "closest_tmod":
        pulse_width = cfg.pulse_width_at_Lpre()
        i_carrier = min(
            cands, key=lambda i: abs((t_in[i] + 0.5 * pulse_width) - t_mod_s)
        )
    else:
        i_carrier = min(cands)

    return i_carrier, scores, win


def carrier_pulse_slice(i_carrier: int, z_mod_m: float, cfg: Config, t_ref_s: float = 0.0) -> PulseSlice:
    return pulse_support_at_z(i_carrier, z_mod_m, cfg, t_ref_s=t_ref_s)
