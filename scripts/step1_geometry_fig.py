from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

# allow running as a script
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


from petst.geometry import EventTruth, forward_hits_from_event
from petst.plotting import plot_ring_geometry


def _read_required_float(env_key: str) -> float:
    v = os.environ.get(env_key, "")
    if not v:
        raise RuntimeError(
            f"Missing environment variable {env_key}. "
            f"Set it from thesis v05 section 4.5, e.g.:\n"
            f"  export {env_key}=0.3\n"
        )
    try:
        return float(v)
    except ValueError as e:
        raise RuntimeError(f"Invalid {env_key} value: {v}") from e


def main() -> None:
    R = _read_required_float("RING_RADIUS_M")

    # Example event (edit later; future extension will sample many events)
    event = EventTruth(
        r_emit_xy_m=np.array([0.02 * R, 0.01 * R], dtype=float),
        t_emit_s=0.0,
        phi_rad=0.7,
    )

    g = forward_hits_from_event(event, ring_radius_m=R)

    out = Path(__file__).resolve().parents[1] / "outputs" / "fig1_ring_geometry.png"
    plot_ring_geometry(out, R, event.r_emit_xy_m, g.p1_xy_m, g.p2_xy_m)

    print("Saved:", out)
    print("h1=(l1[m], t1[s])=", g.h1)
    print("h2=(l2[m], t2[s])=", g.h2)


if __name__ == "__main__":
    main()
