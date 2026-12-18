"""
Frenet-frame helpers.

The environment measures every quantity in a straight-road Frenet frame
anchored at the ego spawn point (see carla_env.py). This module holds the
small pieces shared by the grid rasterizer: angle wrapping and the
curved-road Jacobian correction, which is disabled on the straight
Town03 corridor used here.
"""

from __future__ import annotations
import numpy as np


def jacobian_scale(kappa: float, d: float, enabled: bool,
                   max_correction: float = 5.0) -> float:
    """
    Curved-road cell-size correction for the occupancy grid.

    A Frenet cell at lateral offset d spans a real-world arc length of
    (1 - kappa*d) * ds, so a vehicle of fixed length covers a different
    number of cells depending on lane and curvature. Multiplying its
    footprint by 1 / (1 - kappa*d) keeps it a constant size in the grid.

    Returns 1.0 (no correction) when disabled or on a straight road
    (kappa = 0). Enable it with env.yaml grid.jacobian_normalize: true when
    moving to curved roads. The clamp guards the singularity at kappa*d -> 1.
    """
    if not enabled or kappa == 0.0:
        return 1.0
    denom = 1.0 - kappa * d
    eps = 1.0 / max_correction
    if abs(denom) < eps:
        denom = eps if denom >= 0 else -eps
    return float(np.clip(1.0 / denom, 1.0 / max_correction, max_correction))


def wrap_angle(a: float) -> float:
    """Wrap an angle to [-pi, pi]."""
    return float((a + np.pi) % (2 * np.pi) - np.pi)
