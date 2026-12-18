"""
CARLA environment for hierarchical overtaking (CARLA 0.9.16, synchronous mode).

Per episode
  * spawn the ego and the "trap" vehicles (slow cars held at a constant
    speed ahead of the ego), attach a collision sensor and, with
    perception.mode = lidar_radar, a LiDAR + radar rig.

Per step (low-level decision, low_level_hz)
  * every k_high steps apply the high-level option (left / keep / right),
    which moves the target lane offset and starts a reference blend
  * decode and apply the low-level (steer, accel) for `decimation` physics ticks
  * measure the ego in a spawn-anchored straight-road Frenet frame
  * build the two-stream observation and compute the reward

Conventions
  * +d (lateral) = physical RIGHT of the spawn heading, in every quantity:
    e_y, neighbour dd, grid columns, target_lane_offset.
  * +e_psi = heading turned right of the reference; +steer = steer right.
  * Frenet frame: a straight line through the ego spawn point at the spawn
    heading. Exact on the straight Town03 corridor used here; curved roads
    need per-vehicle s/d from map waypoints instead.
"""

from __future__ import annotations
import math
import numpy as np

try:
    import carla
except ImportError:
    carla = None  # lets the module import without CARLA for offline tests

from observation import ObservationBuilder, Neighbour, EgoState
from reward import RewardFunction, RewardInputs
from frenet import wrap_angle
from perception import LidarRadarGrid, SensorRig


class CarlaOvertakingEnv:
    def __init__(self, env_cfg, reward_yaml, phase=1, phase2_episode=0):
        self.cfg = env_cfg
        self.phase = phase
        self.phase2_episode = phase2_episode

        self.obs_builder = ObservationBuilder(env_cfg)
        self.reward_fn = RewardFunction(reward_yaml)

        # Perception: 'lidar_radar' (grid sensed from LiDAR + radar Doppler)
        # or 'ground_truth' (grid rasterised from actor states). Only the
        # OBSERVATION grid is sensed; the reward's proximity term always uses
        # ground-truth neighbours (a privileged training signal).
        self.perception_mode = env_cfg["perception"]["mode"]
        self._lrgrid = (LidarRadarGrid(env_cfg)
                        if self.perception_mode == "lidar_radar" else None)
        self._rig = None

        c = env_cfg["carla"]
        self._ego_spawn_index = int(c.get("ego_spawn_index", 250))
        self._blueprint = str(c.get("vehicle_blueprint", "vehicle.tesla.model3"))
        self._route_length = float(c.get("route_length", 170.0))

        self.client = carla.Client(c["host"], c["port"])
        self.client.set_timeout(float(c["timeout"]))
        self.world = self.client.load_world(c["town"])

        settings = self.world.get_settings()
        settings.synchronous_mode = bool(c["synchronous"])
        settings.fixed_delta_seconds = float(c["fixed_delta_seconds"])
        self.world.apply_settings(settings)
        self.map = self.world.get_map()

        d = env_cfg["decision"]
        self.dt_phys = float(c["fixed_delta_seconds"])
        self.decimation = max(1, int(round((1.0 / d["low_level_hz"]) / self.dt_phys)))
        self.k_high = int(d["k_high"])
        self.max_steps = int(d["max_steps"])

        # Episode-shaping terms (env-side because they depend on the route):
        #   time_cost             c_t, per-step cost
        #   progress_gain         k_p, reward per metre of along-track progress
        #   route_complete_bonus  R_rt, paid when the route end is reached
        #   lane_change_cost      c_lc, per APPLIED lane change (phase 2)
        self._time_cost = float(d.get("time_cost", 0.0))
        self._k_prog = float(d.get("progress_gain", 0.0))
        self._route_bonus = float(d.get("route_complete_bonus", 0.0))
        self._lc_cost = float(d.get("lane_change_cost", 0.0))

        # Decision-rate normalisation lambda = reward_ref_hz / low_level_hz.
        # The dense terms and c_t are PER STEP, so raising low_level_hz would
        # pay them more often per second and re-weight them against the
        # terminals, bonuses and progress. Scaling by lambda keeps every
        # weight meaning "per 1/reward_ref_hz seconds". Terminals, progress,
        # shaping and the event terms are not scaled.
        ref_hz = float(d.get("reward_ref_hz", d["low_level_hz"]))
        self._dense_scale = ref_hz / float(d["low_level_hz"])

        # Potential-based lateral shaping (Ng, Harada & Russell, 1999):
        #   F = gamma_s * Phi(s') - Phi(s),  Phi(s) = -c * |e_y|
        # Gives a gradient toward the reference across the whole lane width,
        # where the Gaussian r_y is flat. c = 0 disables it.
        ls = env_cfg.get("lateral_shaping", {})
        self._shape_c = float(ls.get("c", 0.0))
        self._shape_gamma = float(ls.get("gamma", 0.99))

        a = env_cfg["action"]
        self.steer_set = a["steer_set"]
        self.accel_set = a["accel_set"]
        self.max_steer_rad = float(a["max_steer_rad"])
        self.throttle_gain = float(a["throttle_gain"])
        self.brake_gain = float(a["brake_gain"])
        self.blend_window = float(env_cfg["reference"]["blend_window"])
        self.blend_profile = str(env_cfg["reference"].get("blend_profile", "cosine"))
        if self.blend_profile not in ("linear", "cosine"):
            raise ValueError(f"unknown reference.blend_profile '{self.blend_profile}'")

        # Overtake definition (phase 2), all distances bumper-to-bumper [m]:
        #   pass_margin     a car counts as PASSED once the ego's rear bumper
        #                   is this far ahead of its front bumper
        #   return_clear    minimum rear gap to every passed origin-lane car
        #                   when the ego re-enters the origin lane; a tighter
        #                   cut-in forfeits the overtake bonus for the episode
        #   lateral_margin  added to the half-width sum in the same-lane test
        #                   used by the TTC / gap terms
        #   bonus           R_ov, one-shot full-overtake bonus
        ov = env_cfg.get("overtake", {})
        self._pass_margin = float(ov.get("pass_margin", 0.5))
        self._return_clear = float(ov.get("return_clear", 10.0))
        self._lat_margin = float(ov.get("lateral_margin", 0.0))
        self._overtake_bonus = float(ov.get("bonus",
                                            self.reward_fn.term.get("success", 0.0)))

        self.ego = None
        self.collision_sensor = None
        self._collided = False
        self.traffic = []

    # ==================================================================
    #  RESET
    # ==================================================================
    def reset(self, n_traffic=0, slow_speed=8.0, lateral_offset=0.0,
              gap_offsets=None):
        """
        n_traffic       number of trap cars (taken in order from
                        carla.traffic_spawn_indices)
        slow_speed      trap-car speed [m/s]
        lateral_offset  metres to displace the ego at spawn, measured TOWARD
                        the valid adjacent lane (negative = toward the kerb).
                        The reference stays on the spawn-lane centre, so the
                        episode starts with a real cross-track error. Phase-1
                        training only.
        gap_offsets     per trap car, metres to shift it ALONG the road from
                        its spawn point (+ = further ahead). Phase-2
                        scenario randomisation.
        """
        self._destroy()
        self._collided = False
        self._offroad_streak = 0
        self._prev_s = 0.0
        self._step_count = 0
        self.lc_commands = 0             # lane changes applied this episode
        self.lc_log = []                 # (step, s [m], v [m/s], new target offset)
        self._overtaken = False          # full overtake done (bonus paid)
        self._all_passed = False         # every trap car behind (lane-agnostic)
        self._cutin_violation = False    # re-entered the origin lane too close

        spawn_points = self.map.get_spawn_points()
        sp = spawn_points[self._ego_spawn_index]
        spawn_wp = self.map.get_waypoint(sp.location)
        # Which physical side has a real, same-direction Driving lane?
        #   +1 = right (+d) is valid, -1 = left (-d) is valid, 0 = neither.
        # Detected before spawning so the lateral offset knows which way is road.
        self._valid_lc_sign = self._detect_valid_lc(spawn_wp)

        bp = self.world.get_blueprint_library().filter(self._blueprint)[0]
        if bp.has_attribute("color"):    # visual only, no effect on LiDAR/radar
            bp.set_attribute("color", str(self.cfg["carla"].get("ego_color", "255,0,0")))
        if bp.has_attribute("role_name"):
            bp.set_attribute("role_name", "hero")
        self.ego = None
        if lateral_offset != 0.0:
            sign = self._valid_lc_sign if self._valid_lc_sign != 0 else 1
            d = float(lateral_offset) * sign          # signed, + = physical right
            yaw = math.radians(sp.rotation.yaw)
            right = (-math.sin(yaw), math.cos(yaw))   # +d = physical right
            off_tf = carla.Transform(
                carla.Location(x=sp.location.x + d * right[0],
                               y=sp.location.y + d * right[1],
                               z=sp.location.z),
                sp.rotation)
            self.ego = self.world.try_spawn_actor(bp, off_tf)  # None if blocked
        if self.ego is None:
            self.ego = self.world.spawn_actor(bp, sp)
        ext = self.ego.bounding_box.extent            # half-sizes [m]
        self._ego_half_len, self._ego_half_w = float(ext.x), float(ext.y)

        # collision sensor
        cbp = self.world.get_blueprint_library().find("sensor.other.collision")
        self.collision_sensor = self.world.spawn_actor(
            cbp, carla.Transform(), attach_to=self.ego)
        self.collision_sensor.listen(lambda e: setattr(self, "_collided", True))

        if self.perception_mode == "lidar_radar":
            self._rig = SensorRig(self.world, self.ego, self.cfg)

        # Spawn-anchored straight-road frame: e_y, e_psi and s are measured
        # against THIS line, not the nearest map lane, so a lane split or the
        # junction at the end of the corridor cannot inject phantom error.
        self._spawn_loc = sp.location
        self._yaw0 = math.radians(sp.rotation.yaw)
        self._lane_w = spawn_wp.lane_width
        self.route_length = self._route_length

        # Reference state. Offsets are in lanes relative to the spawn lane.
        self._ego_lane_id0 = spawn_wp.lane_id
        self.target_lane_offset = 0
        self._blend_from = 0
        self._blend_to = 0
        self._blend_s0 = 0.0             # s at which the current blend started

        self._spawn_traffic(n_traffic, slow_speed, spawn_points, gap_offsets)

        for _ in range(10):              # let physics settle
            self.world.tick()
        obs = self._build_obs()
        self._prev_phi = self._phi()     # shaping potential at the start state
        return obs

    def _phi(self):
        """Shaping potential Phi = -c * |e_y| (metres from the blended reference)."""
        return -self._shape_c * abs(self._cache[0])

    def _detect_valid_lc(self, wp):
        # A neighbour lane is a valid lane-change target iff it exists, is a
        # Driving lane and runs the SAME direction (lane_id with the same
        # sign). On a 2-lane corridor exactly one side qualifies.
        def ok(nwp):
            return (nwp is not None
                    and nwp.lane_type == carla.LaneType.Driving
                    and (nwp.lane_id * wp.lane_id) > 0)
        if ok(wp.get_right_lane()):     # get_right_lane() == physical +d
            return +1
        if ok(wp.get_left_lane()):
            return -1
        return 0

    def _spawn_traffic(self, n, slow_speed, spawn_points, gap_offsets=None):
        # Deterministic placement on the ego's corridor. The indices in
        # carla.traffic_spawn_indices sit on the ego's lane with the same
        # heading; each one is a slow trap car ahead of the ego.
        idxs = self.cfg["carla"].get("traffic_spawn_indices", [1, 147])
        self._slow_speed = float(slow_speed)
        bp = self.world.get_blueprint_library().filter(self._blueprint)[0]
        tc = self.cfg["carla"].get("traffic_color")   # e.g. "200,200,200"
        if tc and bp.has_attribute("color"):
            bp.set_attribute("color", str(tc))
        for k, idx in enumerate(idxs[:n]):           # the index list caps the count
            if idx >= len(spawn_points):
                continue
            sp = spawn_points[idx]
            off = float(gap_offsets[k]) if gap_offsets and k < len(gap_offsets) else 0.0
            if off != 0.0:                           # slide along the (straight) road
                f = sp.get_forward_vector()
                sp = carla.Transform(carla.Location(x=sp.location.x + off * f.x,
                                                    y=sp.location.y + off * f.y,
                                                    z=sp.location.z), sp.rotation)
            v = self.world.try_spawn_actor(bp, sp)
            if v is None:                            # spawn point occupied / invalid
                continue
            v.set_autopilot(False)
            fwd = sp.get_forward_vector()
            v.set_target_velocity(carla.Vector3D(
                fwd.x * slow_speed, fwd.y * slow_speed, 0.0))
            self.traffic.append(v)

    def _tick_traffic(self):
        # Re-assert each trap car's velocity every physics tick: a one-shot
        # set_target_velocity decays under drag and the car would stop.
        # Velocity is along each car's own current heading.
        if not self.traffic:
            return
        for v in self.traffic:
            if v is not None and v.is_alive:
                fwd = v.get_transform().get_forward_vector()
                v.set_target_velocity(carla.Vector3D(
                    fwd.x * self._slow_speed, fwd.y * self._slow_speed, 0.0))

    # ==================================================================
    #  STEP
    # ==================================================================
    def step(self, high_action: int, low_action: int):
        # --- high level: applied every k_high steps (one option) ---------
        lc_before = self.lc_commands
        if self._step_count % self.k_high == 0:
            self._apply_high(high_action)
        lc_applied = self.lc_commands > lc_before

        # --- low level: decode (steer, accel) ----------------------------
        steer_idx, accel_idx = divmod(low_action, len(self.accel_set))
        theta = float(self.steer_set[steer_idx])
        accel = float(self.accel_set[accel_idx])
        control = self._to_control(theta, accel)

        # hold the command for `decimation` physics ticks
        for _ in range(self.decimation):
            self.ego.apply_control(control)
            self._tick_traffic()
            self.world.tick()

        self._step_count += 1
        obs = self._build_obs()
        rin = self._reward_inputs(theta)

        # dense bracket (or a crash / off-road terminal, which replaces it)
        r, done, info = self.reward_fn.compute(rin, self.phase, self.phase2_episode)
        if not done:
            r *= self._dense_scale                    # lambda * [dense terms]

        # progress and time cost: an idle car earns no progress and still
        # pays c_t, so standing still is net-negative
        cur_s = self._ego_s()
        r += self._k_prog * (cur_s - self._prev_s)    # + k_p * delta_s
        r -= self._time_cost * self._dense_scale      # - lambda * c_t
        self._prev_s = cur_s

        # potential-based lateral shaping. Strict PBRS sets Phi(terminal) = 0;
        # the actual Phi(s') is used at terminals as well, so an off-centre
        # crash is never paid a shaping bonus (a small bias toward ending
        # near the reference).
        phi = self._phi()
        shaping = self._shape_gamma * phi - self._prev_phi
        r += shaping
        self._prev_phi = phi
        info["shaping"] = shaping
        info["lc_commands"] = self.lc_commands

        # lane-change cost (phase 2: phase-1 lane changes are scripted by the
        # curriculum, not a policy decision). Without it Q(left) ~ Q(keep)
        # after the overtake and the policy changes lanes without reason.
        if lc_applied and self.phase == 2:
            r -= self._lc_cost
        info["lc_cost"] = self._lc_cost if (lc_applied and self.phase == 2) else 0.0

        # Full-overtake bonus (one-shot, non-terminal): paid the first step
        # the ego is back in the ORIGIN lane, with the reference on it and
        # every trap car passed, provided the rear gap at re-entry is at
        # least return_clear. Passing alone pays nothing, so staying in the
        # passing lane is never optimal. The episode continues to the route end.
        if not done and self.phase == 2 and not self._overtaken \
                and not self._cutin_violation:
            if self._all_passed and self.target_lane_offset == 0 \
                    and self._ego_in_lane(0):
                if self._min_rear_gap_origin() >= self._return_clear:
                    self._overtaken = True
                    r += self._overtake_bonus
                else:
                    self._cutin_violation = True
        info["overtaken"] = self._overtaken
        info["passed"] = self._all_passed
        info["cutin_violation"] = self._cutin_violation

        # reaching the end of the corridor is success: positive terminal
        # bonus, so finishing strictly beats dawdling. Guarded by `not done`
        # so a collision at the finish still reads as a collision.
        if not done and cur_s >= self.route_length:
            done = True
            info["terminal"] = "route_complete"
            r += self._route_bonus
        if self._step_count >= self.max_steps:
            done = True
            info["terminal"] = info.get("terminal", "timeout")
        return obs, r, done, info

    def _apply_high(self, high_action: int):
        # 0 = left, 1 = keep, 2 = right
        delta = {0: -1, 1: 0, 2: +1}[high_action]
        if delta == 0:
            return
        new_off = self.target_lane_offset + delta
        new_off = int(np.clip(new_off, -(self.cfg["scalars"]["n_lanes"] // 2),
                              self.cfg["scalars"]["n_lanes"] // 2))
        if new_off != self.target_lane_offset:
            # start the blend FROM WHERE THE REFERENCE IS NOW, so a reversal
            # in the middle of a blend does not make the reference jump
            self._blend_from = self._blended_target_offset()
            self._blend_to = new_off
            self._blend_s0 = self._ego_s()
            self.target_lane_offset = new_off
            self.lc_commands += 1
            self.lc_log.append((self._step_count, round(self._ego_s(), 1),
                                round(float(self._cache[2]), 1) if self._cache else 0.0,
                                new_off))

    def valid_high_mask(self):
        """Bool mask over [left, keep, right]. Keep is always valid. A lane
        change is valid iff it moves the target to a lane that exists
        (offsets {0, _valid_lc_sign} on this 2-lane corridor); a change that
        would be clipped to a no-op is masked as well."""
        allowed = {0} | ({self._valid_lc_sign} if self._valid_lc_sign != 0 else set())
        mask = np.zeros(3, dtype=bool)
        for a, delta in ((0, -1), (1, 0), (2, +1)):
            new_off = self.target_lane_offset + delta
            mask[a] = (delta == 0) or (new_off in allowed)
        return mask

    # ---- traffic geometry (bumper-to-bumper, from bounding boxes) ----------
    def _ego_lat(self):
        return self._cache[0] + self._blended_target_offset() * self._lane_w

    def _ego_in_lane(self, lane):
        return abs(self._ego_lat() - lane * self._lane_w) < 0.5 * self._lane_w

    def _nb_in_lane(self, nb, lane):
        return abs(self._ego_lat() + nb.dd - lane * self._lane_w) < 0.5 * self._lane_w

    def _passed(self, nb):
        """ego rear bumper at least pass_margin ahead of nb's front bumper."""
        return nb.ds < -(self._ego_half_len + 0.5 * nb.length + self._pass_margin)

    def _same_lane(self, nb):
        """laterally overlapping (+ margin): the TTC / gap filter."""
        return abs(nb.dd) < self._ego_half_w + 0.5 * nb.width + self._lat_margin

    def _min_rear_gap_origin(self):
        """smallest bumper gap to an origin-lane car behind the ego (inf if none)."""
        gaps = [-nb.ds - self._ego_half_len - 0.5 * nb.length
                for nb in self._cache[4]
                if nb.ds < 0 and self._nb_in_lane(nb, 0)]
        return min(gaps) if gaps else float("inf")

    def _to_control(self, theta: float, accel: float):
        """Map the discrete (steer [rad], accel [m/s^2]) command to CARLA
        controls: steer normalised by max_steer_rad, accel to throttle or
        brake through a linear gain."""
        steer = float(np.clip(theta / self.max_steer_rad, -1.0, 1.0))
        if accel >= 0:
            throttle, brake = min(1.0, accel * self.throttle_gain), 0.0
        else:
            throttle, brake = 0.0, min(1.0, -accel * self.brake_gain)
        return carla.VehicleControl(throttle=throttle, steer=steer, brake=brake)

    # ==================================================================
    #  FRENET STATE (spawn-anchored straight-road frame)
    # ==================================================================
    def _ego_tf(self):
        return self.ego.get_transform()

    def _ego_s(self):
        """Along-track progress from the spawn point [m]."""
        loc = self.ego.get_location()
        dx = loc.x - self._spawn_loc.x
        dy = loc.y - self._spawn_loc.y
        return dx * math.cos(self._yaw0) + dy * math.sin(self._yaw0)

    def _blend_frac(self):
        """f = clip((s - s0) / L_lc, 0, 1): progress through the lane change."""
        travelled = self._ego_s() - self._blend_s0
        return float(np.clip(travelled / max(self.blend_window, 1e-6), 0.0, 1.0))

    def _blended_target_offset(self):
        """Reference lane offset during a lane change, over blend_window metres.
          cosine: o_from + (o_to - o_from) * 0.5 * (1 - cos(pi f));
                  the reference heading is zero at both ends (no kink)
          linear: o_from + (o_to - o_from) * f;
                  constant slope, but the heading jumps at both ends"""
        if self._blend_from == self._blend_to:
            return float(self._blend_to)
        frac = self._blend_frac()
        if self.blend_profile == "cosine":
            frac = 0.5 * (1.0 - math.cos(math.pi * frac))
        return self._blend_from + frac * (self._blend_to - self._blend_from)

    def _reference_heading(self):
        """Heading of the reference path relative to the road [rad]
        (+ = toward physical right, matching +yaw = turning right).

        cosine: atan((o_to - o_from) * w * pi / (2 L_lc) * sin(pi f))
        Zero on a straight lane. Measuring e_psi against this, not the road,
        makes the heading term damp oscillation without penalising the
        heading a lane change needs."""
        if self._blend_from == self._blend_to:
            return 0.0
        frac = self._blend_frac()
        if frac >= 1.0:
            return 0.0
        slope = (self._blend_to - self._blend_from) * self._lane_w / max(self.blend_window, 1e-6)
        if self.blend_profile == "cosine":
            slope *= 0.5 * math.pi * math.sin(math.pi * frac)
        return math.atan(slope)

    def _ego_frenet(self):
        """e_y: signed lateral offset from the blended reference centerline
        (+ = ego right of the reference); e_psi: heading error vs the
        reference path."""
        tf = self._ego_tf()
        yaw = self._yaw0
        right = (-math.sin(yaw), math.cos(yaw))   # +d = physical right
        dx = tf.location.x - self._spawn_loc.x
        dy = tf.location.y - self._spawn_loc.y
        lat = dx * right[0] + dy * right[1]
        e_y = lat - self._blended_target_offset() * self._lane_w
        e_psi = wrap_angle(math.radians(tf.rotation.yaw) - yaw
                           - self._reference_heading())
        kappa = 0.0                               # straight corridor
        v = self.ego.get_velocity()
        v_ego = math.hypot(v.x, v.y)
        return e_y, e_psi, v_ego, kappa, yaw, right

    def _neighbours(self, yaw, right):
        """Each trap car reduced to ego-relative Frenet (ds, dd, dvs, dvd)."""
        fwd = (math.cos(yaw), math.sin(yaw))
        ego_loc = self.ego.get_location()
        ego_v = self.ego.get_velocity()
        out = []
        for v in self.traffic:
            if not v.is_alive:
                continue
            loc = v.get_location()
            dx, dy = loc.x - ego_loc.x, loc.y - ego_loc.y
            ds = dx * fwd[0] + dy * fwd[1]         # longitudinal
            dd = dx * right[0] + dy * right[1]     # lateral
            vv = v.get_velocity()
            rvx, rvy = vv.x - ego_v.x, vv.y - ego_v.y
            dvs = rvx * fwd[0] + rvy * fwd[1]
            dvd = rvx * right[0] + rvy * right[1]
            ext = v.bounding_box.extent            # half-sizes [m]
            out.append(Neighbour(ds=ds, dd=dd, dvs=dvs, dvd=dvd,
                                 length=2.0 * float(ext.x), width=2.0 * float(ext.y)))
        return out

    def _build_obs(self):
        e_y, e_psi, v_ego, kappa, yaw, right = self._ego_frenet()
        neighbours = self._neighbours(yaw, right)
        ego = EgoState(e_y=e_y, e_psi=e_psi, v_ego=v_ego, kappa=kappa,
                       target_lane=int(np.clip(
                           self.target_lane_offset + self.cfg["scalars"]["n_lanes"] // 2,
                           0, self.cfg["scalars"]["n_lanes"] - 1)))
        self._cache = (e_y, e_psi, v_ego, kappa, neighbours)

        # high level: grid + scalars
        scalars = self.obs_builder.build_scalars(ego)
        if self.perception_mode == "lidar_radar" and self._rig is not None:
            pts, dets = self._rig.grab()
            grid = self._lrgrid.build(pts, dets)
        else:
            grid = self.obs_builder.build_grid(neighbours, ego.kappa)

        # low level: reference-relative errors only, scaled to ~unit range.
        # No grid and no target-lane one-hot (see networks.py).
        sc = self.cfg["scalars"]
        low = np.array([e_y / float(sc["e_y_scale"]),
                        e_psi / float(sc["e_psi_scale"]),
                        v_ego / float(sc["v_scale"]),
                        kappa / float(sc["kappa_scale"])], dtype=np.float32)
        return {"grid": grid, "scalars": scalars, "low": low}

    def _reward_inputs(self, theta):
        e_y, e_psi, v_ego, kappa, neighbours = self._cache
        # min TTC / gap to a vehicle ahead in the same lane. proximity.distance:
        # 'bumper' measures between bumpers (consistent with the pass and
        # cut-in geometry); 'centre' is centre-to-centre.
        bumper = self.reward_fn.c["proximity"].get("distance", "bumper") == "bumper"
        ttc, gap = 1e9, 1e9
        for nb in neighbours:
            if nb.ds > 0 and self._same_lane(nb):
                d = (max(nb.ds - self._ego_half_len - 0.5 * nb.length, 0.0)
                     if bumper else nb.ds)
                gap = min(gap, d)
                closing = -nb.dvs                        # > 0 if closing
                if closing > 0.1:
                    ttc = min(ttc, d / closing)

        # OFF-ROAD: ask the map whether the ego is on a Driving lane. The
        # |e_y| limit alone misses the median and sidewalk, which lie within
        # about one lane width of the spawn line. project_to_road=False
        # returns None outside a Driving lane and stays valid across a lane
        # change. Debounced over `offroad_patience` consecutive steps so a
        # one-frame projection glitch on a lane line cannot end an episode.
        loc = self.ego.get_location()
        on_drivable = self.map.get_waypoint(
            loc, project_to_road=False,
            lane_type=carla.LaneType.Driving) is not None
        self._offroad_streak = 0 if on_drivable else self._offroad_streak + 1
        patience = int(self.cfg["decision"].get("offroad_patience", 3))
        offroad = (self._offroad_streak >= patience) or \
            (abs(e_y) > self.cfg["scalars"]["e_y_scale"] * 1.5)

        # pass detection (every trap car behind, bumper-to-bumper); not a
        # terminal: step() pays the bonus once, on the FULL overtake
        self._all_passed = (len(neighbours) > 0 and
                            all(self._passed(nb) for nb in neighbours) and self.phase == 2)
        return RewardInputs(
            v_ego=v_ego, e_y=e_y, e_psi=e_psi, theta_cmd=theta,
            ttc=ttc, gap=gap, ds=0.0,
            collision=self._collided, offroad=offroad, success=False)

    # ==================================================================
    def _destroy(self):
        if self._rig is not None:
            self._rig.destroy()
            self._rig = None
        for a in [self.collision_sensor, self.ego, *self.traffic]:
            try:
                if a is not None and a.is_alive:
                    a.destroy()
            except Exception:
                pass
        self.traffic = []
        self.ego = None
        self.collision_sensor = None

    def close(self):
        self._destroy()
