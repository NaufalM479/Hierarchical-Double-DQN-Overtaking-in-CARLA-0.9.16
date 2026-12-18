"""
Sensor-fed occupancy grid (LiDAR + radar), used when perception.mode is
'lidar_radar'.

  occupancy (ch0) <- LiDAR point cloud: ground-filtered, binned, thresholded
  dv_s (ch1)      <- radar Doppler velocity projected on the longitudinal axis
  dv_d (ch2)      <- radar Doppler velocity projected on the lateral axis

A single LiDAR frame carries geometry but no velocity, so the radar is the
source of closing speed (the LiDAR-radar fusion idea follows Lodhi et al.,
2026; the implementation here is a simpler grid-level fusion).

Radar limitation: Doppler only measures the RADIAL velocity component. The
2D vector is recovered under a purely radial assumption,
v ~= v_r * (cos az, sin az), so tangential motion is not observed. For
highway overtaking the dominant relative motion is longitudinal, so a car
roughly ahead (az ~ 0) has its closing speed captured almost exactly.

LidarRadarGrid is pure numpy and runs without CARLA; SensorRig holds the
CARLA plumbing. Grid indexing matches observation.py: grid[ch, row=s, col=d].
"""

from __future__ import annotations
import math
import queue
import numpy as np

try:
    import carla
except ImportError:
    carla = None


# ======================================================================
#  Grid math (pure numpy, no CARLA)
# ======================================================================
class LidarRadarGrid:
    def __init__(self, env_cfg: dict):
        g = env_cfg["grid"]
        self.N = int(g["size"])
        self.s_lo, self.s_hi = g["s_range"]
        self.d_lo, self.d_hi = g["d_range"]
        self._ds = (self.s_hi - self.s_lo) / self.N
        self._dd = (self.d_hi - self.d_lo) / self.N

        p = env_cfg["perception"]
        self.l_flip_y = bool(p["lidar"]["flip_y"])
        self.l_ground_z = float(p["lidar"]["ground_z_thresh"])
        self.l_thresh = int(p["lidar"]["point_threshold"])
        self.r_flip_y = bool(p["radar"]["flip_y"])
        self.r_vsign = float(p["radar"]["velocity_sign"])

    # ---- occupancy from LiDAR ---------------------------------------
    def occupancy(self, pts: np.ndarray) -> np.ndarray:
        """pts: (M, >=3) array of x, y, z in the sensor frame (ego-aligned)."""
        occ = np.zeros((self.N, self.N), np.float32)
        if pts is None or len(pts) == 0:
            return occ
        x, y, z = pts[:, 0], pts[:, 1].copy(), pts[:, 2]
        if self.l_flip_y:                       # lateral axis convention, see env.yaml
            y = -y
        keep = z > self.l_ground_z              # drop ground / low returns
        s, d = x[keep], y[keep]
        rows = ((s - self.s_lo) / self._ds).astype(np.int32)
        cols = ((d - self.d_lo) / self._dd).astype(np.int32)
        ok = (rows >= 0) & (rows < self.N) & (cols >= 0) & (cols < self.N)
        counts = np.zeros((self.N, self.N), np.float32)
        np.add.at(counts, (rows[ok], cols[ok]), 1.0)
        occ[counts >= self.l_thresh] = 1.0
        return occ

    # ---- velocity from radar ----------------------------------------
    def velocity(self, dets):
        """dets: iterable of (velocity, azimuth, altitude, depth) in the sensor frame."""
        vs = np.zeros((self.N, self.N), np.float32)
        vd = np.zeros((self.N, self.N), np.float32)
        cnt = np.zeros((self.N, self.N), np.float32)
        for v, az, alt, depth in dets:
            ca = math.cos(alt)
            x = depth * ca * math.cos(az)
            y = depth * ca * math.sin(az)
            vr = self.r_vsign * v               # purely radial assumption
            dvs = vr * math.cos(az)
            dvd = vr * math.sin(az)
            if self.r_flip_y:
                y = -y
                dvd = -dvd
            row = int((x - self.s_lo) / self._ds)
            col = int((y - self.d_lo) / self._dd)
            if 0 <= row < self.N and 0 <= col < self.N:
                vs[row, col] += dvs
                vd[row, col] += dvd
                cnt[row, col] += 1.0
        m = cnt > 0
        vs[m] /= cnt[m]                          # mean per cell
        vd[m] /= cnt[m]
        return vs, vd

    def build(self, lidar_pts, radar_dets) -> np.ndarray:
        grid = np.zeros((3, self.N, self.N), np.float32)
        grid[0] = self.occupancy(lidar_pts)
        grid[1], grid[2] = self.velocity(radar_dets)
        return grid


# ======================================================================
#  CARLA sensor plumbing
# ======================================================================
class _Receiver:
    """Thread-safe queue that returns the most recent measurement."""
    def __init__(self):
        self.q = queue.Queue()

    def put(self, data):
        self.q.put(data)

    def latest(self, timeout=2.0):
        data = self.q.get(timeout=timeout)     # block for at least one frame
        while not self.q.empty():              # drain to the newest
            data = self.q.get_nowait()
        return data


class SensorRig:
    """Attaches a LiDAR and a radar to a vehicle and parses their data."""
    def __init__(self, world, ego, env_cfg):
        self.world = world
        self.ego = ego
        p = env_cfg["perception"]
        bl = world.get_blueprint_library()

        # --- LiDAR ---
        l = p["lidar"]
        lbp = bl.find("sensor.lidar.ray_cast")
        lbp.set_attribute("channels", str(l["channels"]))
        lbp.set_attribute("range", str(l["range"]))
        lbp.set_attribute("points_per_second", str(l["points_per_second"]))
        lbp.set_attribute("rotation_frequency", str(l["rotation_frequency"]))
        lbp.set_attribute("upper_fov", str(l["upper_fov"]))
        lbp.set_attribute("lower_fov", str(l["lower_fov"]))
        ltf = carla.Transform(carla.Location(x=l["x"], z=l["z"]))
        self.lidar = world.spawn_actor(lbp, ltf, attach_to=ego)
        self._lrx = _Receiver()
        self.lidar.listen(self._lrx.put)

        # --- radar ---
        r = p["radar"]
        rbp = bl.find("sensor.other.radar")
        rbp.set_attribute("horizontal_fov", str(r["horizontal_fov"]))
        rbp.set_attribute("vertical_fov", str(r["vertical_fov"]))
        rbp.set_attribute("range", str(r["range"]))
        rbp.set_attribute("points_per_second", str(r["points_per_second"]))
        rtf = carla.Transform(carla.Location(x=r["x"], z=r["z"]))
        self.radar = world.spawn_actor(rbp, rtf, attach_to=ego)
        self._rrx = _Receiver()
        self.radar.listen(self._rrx.put)

    def grab(self):
        """Return (lidar_pts Nx4, radar_dets list) for the latest frames."""
        lm = self._lrx.latest()
        pts = np.frombuffer(lm.raw_data, dtype=np.float32).reshape(-1, 4)
        rm = self._rrx.latest()
        dets = [(d.velocity, d.azimuth, d.altitude, d.depth) for d in rm]
        return pts, dets

    def destroy(self):
        for s in (self.lidar, self.radar):
            try:
                if s is not None and s.is_alive:
                    s.stop()
                    s.destroy()
            except Exception:
                pass
