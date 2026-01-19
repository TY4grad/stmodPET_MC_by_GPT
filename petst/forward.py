from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import Config
from .geometry import EventTruth, Hit, GeometryResult, forward_hits_from_event


@dataclass(frozen=True)
class DemoEvent:
    r_emit_xy_m: np.ndarray
    phi_rad: float
    p1_xy_m: np.ndarray
    p2_xy_m: np.ndarray
    h1: Hit
    h2: Hit
    lor: tuple[np.ndarray, np.ndarray]


def make_demo_event(cfg: Config) -> DemoEvent:
    """Create a demo event with representative geometry for plotting."""
    R = cfg.ring_radius_m
    r_emit_xy = np.array([0.05 * R, 0.0], dtype=float)
    phi_rad = math.radians(30.0)
    event = EventTruth(r_emit_xy_m=r_emit_xy, t_emit_s=0.0, phi_rad=phi_rad)
    geom: GeometryResult = forward_hits_from_event(event, ring_radius_m=R, c_m_per_s=cfg.c_m_s)
    lor = (geom.p1_xy_m, geom.p2_xy_m)
    return DemoEvent(
        r_emit_xy_m=r_emit_xy,
        phi_rad=phi_rad,
        p1_xy_m=geom.p1_xy_m,
        p2_xy_m=geom.p2_xy_m,
        h1=geom.h1,
        h2=geom.h2,
        lor=lor,
    )
