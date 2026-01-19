from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EventTruth:
    r_emit_xy_m: np.ndarray
    t_emit_s: float
    phi_rad: float


@dataclass(frozen=True)
class Hit:
    l_m: float
    t_s: float


@dataclass(frozen=True)
class GeometryResult:
    p1_xy_m: np.ndarray
    p2_xy_m: np.ndarray
    h1: Hit
    h2: Hit


def _wrap_0_2pi(theta: float) -> float:
    twopi = 2.0 * np.pi
    theta = theta % twopi
    return theta


def xy_to_arc_length(xy_m: np.ndarray, ring_radius_m: float) -> float:
    """Map ring point to arc length l in [0, 2πR)."""
    theta = np.arctan2(float(xy_m[1]), float(xy_m[0]))
    theta = _wrap_0_2pi(theta)
    return ring_radius_m * theta


def arc_length_to_xy(l_m: float, ring_radius_m: float) -> np.ndarray:
    theta = l_m / ring_radius_m
    return ring_radius_m * np.array([np.cos(theta), np.sin(theta)], dtype=float)


def line_circle_intersections(r0: np.ndarray, u: np.ndarray, ring_radius_m: float) -> tuple[np.ndarray, np.ndarray]:
    """Intersections between line r(s)=r0 + s u and circle ||r|| = R.

    Returns two points on the circle. Assumes r0 is inside the circle.
    """
    u = u / np.linalg.norm(u)
    R = ring_radius_m

    # Solve ||r0 + s u||^2 = R^2 -> s^2 + 2 (r0·u) s + (||r0||^2 - R^2) = 0
    b = 2.0 * float(np.dot(r0, u))
    c = float(np.dot(r0, r0) - R * R)
    disc = b * b - 4.0 * c
    if disc < 0:
        raise ValueError(f"No real intersections (disc={disc}).")
    sqrt_disc = float(np.sqrt(disc))
    s1 = (-b - sqrt_disc) / 2.0
    s2 = (-b + sqrt_disc) / 2.0

    p1 = r0 + s1 * u
    p2 = r0 + s2 * u
    return p1, p2


def forward_hits_from_event(event: EventTruth, ring_radius_m: float, c_m_per_s: float = 299_792_458.0) -> GeometryResult:
    """Forward geometry: event -> (p1,p2) and hits h1,h2=(l,t)."""
    r0 = np.asarray(event.r_emit_xy_m, dtype=float).reshape(2)
    u1 = np.array([np.cos(event.phi_rad), np.sin(event.phi_rad)], dtype=float)

    p1, p2 = line_circle_intersections(r0, u1, ring_radius_m)

    # Arrival times = emission time + flight distance / c
    d1 = float(np.linalg.norm(p1 - r0))
    d2 = float(np.linalg.norm(p2 - r0))
    t1 = event.t_emit_s + d1 / c_m_per_s
    t2 = event.t_emit_s + d2 / c_m_per_s

    l1 = xy_to_arc_length(p1, ring_radius_m)
    l2 = xy_to_arc_length(p2, ring_radius_m)

    return GeometryResult(p1_xy_m=p1, p2_xy_m=p2, h1=Hit(l1, t1), h2=Hit(l2, t2))


def lor_midpoint_and_unitdir(p1: np.ndarray, p2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    m = (p1 + p2) / 2.0
    d = p2 - p1
    u = d / np.linalg.norm(d)
    return m, u
