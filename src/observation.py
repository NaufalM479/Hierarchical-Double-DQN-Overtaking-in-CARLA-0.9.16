"""
Two-stream observation builder (high level).

  Stream A  ->  Frenet occupancy grid  (3 x N x N)  ->  CNN
      ch0: occupancy (1 = occupied, 0 = free)
      ch1: relative longitudinal velocity dv_s in occupied cells
      ch2: relative lateral velocity dv_d in occupied cells

  Stream B  ->  ego scalars  ->  MLP projection
      e_y, e_psi, v_ego, kappa, one-hot(target lane)

This module builds the GROUND-TRUTH grid from neighbour states supplied by
the environment (already reduced to ego-relative Frenet quantities
ds, dd, dvs, dvd). With perception.mode = lidar_radar the grid comes from
perception.LidarRadarGrid instead, in the same layout. Grid indexing:
grid[channel, row = s, col = d], +d = physical right of the ego.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List
import numpy as np

from frenet import jacobian_scale


@dataclass
class Neighbour:
    ds: float    # longitudinal offset from ego (Frenet s), [m]
    dd: float    # lateral offset from ego (Frenet d, + = right), [m]
    dvs: float   # relative longitudinal velocity, [m/s]
    dvd: float   # relative lateral velocity, [m/s]
    length: float = 4.5   # vehicle length [m]
    width: float = 2.0    # vehicle width  [m]


@dataclass
class EgoState:
    e_y: float       # signed cross-track error to the reference [m]
    e_psi: float     # heading error to the reference [rad]
    v_ego: float     # ego speed [m/s]
    kappa: float     # road curvature at the ego [1/m]
    target_lane: int # index of the committed target lane


class ObservationBuilder:
    def __init__(self, env_cfg: dict):
        g = env_cfg["grid"]
        self.N = int(g["size"])
        self.s_lo, self.s_hi = g["s_range"]
        self.d_lo, self.d_hi = g["d_range"]
        self.channels = int(g["channels"])
        self.jac_enabled = bool(g["jacobian_normalize"])

        s = env_cfg["scalars"]
        self.e_y_scale = float(s["e_y_scale"])
        self.e_psi_scale = float(s["e_psi_scale"])
        self.v_scale = float(s["v_scale"])
        self.kappa_scale = float(s["kappa_scale"])
        self.n_lanes = int(s["n_lanes"])

        self._ds_per_cell = (self.s_hi - self.s_lo) / self.N
        self._dd_per_cell = (self.d_hi - self.d_lo) / self.N

    # ---- Stream A -------------------------------------------------
    def build_grid(self, neighbours: List[Neighbour],
                   kappa: float = 0.0) -> np.ndarray:
        grid = np.zeros((self.channels, self.N, self.N), dtype=np.float32)
        for nb in neighbours:
            # footprint half-extents in cells (Jacobian is a no-op at kappa = 0)
            scale = jacobian_scale(kappa, nb.dd, self.jac_enabled)
            hs = max(1, int(round((nb.length * scale / 2) / self._ds_per_cell)))
            hd = max(1, int(round((nb.width / 2) / self._dd_per_cell)))
            cs = self._s_to_row(nb.ds)
            cd = self._d_to_col(nb.dd)
            if cs is None or cd is None:
                continue
            r0, r1 = max(0, cs - hs), min(self.N, cs + hs + 1)
            c0, c1 = max(0, cd - hd), min(self.N, cd + hd + 1)
            grid[0, r0:r1, c0:c1] = 1.0            # occupancy
            grid[1, r0:r1, c0:c1] = nb.dvs         # rel. longitudinal velocity
            grid[2, r0:r1, c0:c1] = nb.dvd         # rel. lateral velocity
        return grid

    def _s_to_row(self, ds: float):
        if ds < self.s_lo or ds >= self.s_hi:
            return None
        return int((ds - self.s_lo) / self._ds_per_cell)

    def _d_to_col(self, dd: float):
        if dd < self.d_lo or dd >= self.d_hi:
            return None
        return int((dd - self.d_lo) / self._dd_per_cell)

    # ---- Stream B -------------------------------------------------
    def build_scalars(self, ego: EgoState) -> np.ndarray:
        # every physical quantity is scaled to ~unit range before the network
        onehot = np.zeros(self.n_lanes, dtype=np.float32)
        if 0 <= ego.target_lane < self.n_lanes:
            onehot[ego.target_lane] = 1.0
        vec = np.array([
            ego.e_y   / self.e_y_scale,
            ego.e_psi / self.e_psi_scale,
            ego.v_ego / self.v_scale,
            ego.kappa / self.kappa_scale,
        ], dtype=np.float32)
        return np.concatenate([vec, onehot]).astype(np.float32)

    @property
    def scalar_dim(self) -> int:
        return 4 + self.n_lanes

    def build(self, neighbours, ego: EgoState) -> dict:
        return {
            "grid": self.build_grid(neighbours, ego.kappa),
            "scalars": self.build_scalars(ego),
        }
