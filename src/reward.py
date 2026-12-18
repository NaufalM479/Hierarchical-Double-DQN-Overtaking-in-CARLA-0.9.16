"""
Dense per-step tracking reward and terminal penalties. Every number comes
from configs/reward.yaml.

This module computes the bracketed DENSE term of the total reward and the
crash / off-road terminals. The episode-shaping terms (progress, time cost,
potential-based lateral shaping, lane-change cost, overtake and route
bonuses) are added on the environment side in carla_env.step(), because
they depend on route and episode state. See the README for the full
reward equation.

Dense terms (defaults = configuration used in this prototype):
  r_v      speed tracking,      linear tent   max(1 - |v - v*| / v*, -1)
  r_y      lateral tracking,    exp(-k_y e_y^2) * min(1, v / v*)   (speed gate)
  r_psi    heading alignment,   -k_psi |e_psi|
  r_theta  steering effort,     -|sin theta|
  r_p      proximity (phase 2), -(1 - TTC / TTC_thr) for TTC < TTC_thr
  c_tp     constant time penalty per step

Collision and off-road are TERMINAL (they end the episode with a fixed
penalty), never a per-step tax. The proximity weight is ramped in over the
first `curriculum.blend_episodes` episodes of phase 2.

The alternative forms kept below (speed 'gaussian' / 'linear_capped',
lateral 'interp', proximity 'gap', the in-module progress term) are
selectable from reward.yaml; they are not used by the default config.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
import yaml


@dataclass
class RewardInputs:
    v_ego: float          # [m/s]
    e_y: float            # cross-track error to the reference centerline [m]
    e_psi: float          # heading error to the reference [rad]
    theta_cmd: float      # steering command applied this step [rad]
    ttc: float            # min time-to-collision to a leading vehicle [s]
    gap: float            # min longitudinal gap to a leading vehicle [m]
    ds: float             # arc length advanced this step [m] (alt. progress term)
    # terminal flags
    collision: bool = False
    offroad: bool = False
    success: bool = False


class RewardFunction:
    def __init__(self, reward_yaml: str):
        with open(reward_yaml, "r") as f:
            c = yaml.safe_load(f)
        self.c = c
        self.v_star = float(c["target_speed"])
        self.w = c["weights"]
        self.term = c["terminal"]
        self.blend_episodes = int(c["curriculum"]["blend_episodes"])

    # ------------------------------------------------------------------
    def blend_lambda(self, episode_in_phase2: int) -> float:
        """beta: proximity ramp, min(1, episode / blend_episodes)."""
        if self.blend_episodes <= 0:
            return 1.0
        return min(1.0, episode_in_phase2 / self.blend_episodes)

    # ------------------------------------------------------------------
    def compute(self, x: RewardInputs, phase: int,
                episode_in_phase2: int = 0):
        """Returns (reward, done, info)."""
        # --- terminals first --------------------------------------------
        if x.collision:
            return float(self.term["collision"]), True, {"terminal": "collision"}
        if x.offroad:
            return float(self.term["offroad"]), True, {"terminal": "offroad"}
        if x.success:
            return float(self.term["success"]), True, {"terminal": "success"}

        c = self.c
        # --- speed tracking ---------------------------------------------
        sp = c["speed"]
        form = sp.get("form", "linear_tent")
        if form == "linear_tent":
            # constant slope +/- 1/v* toward v* from both sides, floored;
            # gives a usable gradient from standstill and penalises overspeed
            r_v = 1.0 - abs(x.v_ego - self.v_star) / max(self.v_star, 1e-6)
            r_v = max(r_v, float(sp.get("floor", -1.0)))
        elif form == "gaussian":
            # alternative: smooth and symmetric, but the gradient vanishes
            # far from v*, so learning from standstill is slow
            r_v = math.exp(-float(sp["k_v"]) * (x.v_ego - self.v_star) ** 2)
        elif form == "linear_capped":
            # alternative: "faster is better" up to v*, flat above
            r_v = min(x.v_ego / max(self.v_star, 1e-6), 1.0)
        else:
            raise ValueError(f"unknown speed.form '{form}'")

        # --- lateral tracking -------------------------------------------
        lat = c["lateral"]
        k_y = float(lat["k_y"])
        g_y = math.exp(-k_y * x.e_y ** 2)          # tracking quality in [0, 1]
        r_y = g_y
        if lat["speed_scale"]:
            ref = float(lat["speed_scale_ref"])
            mode = lat.get("speed_scale_mode", "gate")
            if mode == "gate":
                # tracking pays in proportion to speed, so a stationary car
                # on the centerline earns nothing here
                r_y = g_y * min(1.0, max(x.v_ego, 0.0) / max(ref, 1e-6))
            elif mode == "interp":
                # alternative: r_y = 1 at v = 0, the Gaussian at v = ref
                # (pays a parked car the full weight; not recommended)
                r_y = 1.0 - (1.0 - g_y) * (x.v_ego / max(ref, 1e-6))
            else:
                raise ValueError(f"unknown lateral.speed_scale_mode '{mode}'")

        # --- heading alignment ------------------------------------------
        r_psi = -float(c["heading"]["k"]) * abs(x.e_psi)

        # --- steering effort --------------------------------------------
        r_theta = -(abs(math.sin(x.theta_cmd)) if c["steering"]["use_sin"]
                    else abs(x.theta_cmd))

        # --- proximity (phase 2 only) -----------------------------------
        r_prox = 0.0
        w_prox = 0.0
        if phase == 2:
            p = c["proximity"]
            if p["mode"] == "ttc":
                thr = float(p["ttc_threshold"])
                if 0.0 <= x.ttc < thr:
                    r_prox = -(1.0 - x.ttc / thr)      # 0 at thr -> -1 at 0
            else:  # 'gap'
                thr = float(p["gap_threshold"])
                if 0.0 <= x.gap < thr:
                    r_prox = -(1.0 - x.gap / thr)
            w_prox = float(self.w["w_prox"]) * self.blend_lambda(episode_in_phase2)

        # --- weighted sum -----------------------------------------------
        r = (float(self.w["w_v"])     * r_v
             + float(self.w["w_y"])     * r_y
             + float(self.w["w_psi"])   * r_psi
             + float(self.w["w_theta"]) * r_theta
             + w_prox                   * r_prox)

        # --- alternative in-module progress term (off: progress is env-side)
        prog = c["progress"]
        if prog["enabled"]:
            r += float(prog["k_prog"]) * x.ds

        # --- constant time penalty c_tp ---------------------------------
        tp = c["time_penalty"]
        if tp["enabled"]:
            r -= float(tp["c"])

        info = {"r_v": r_v, "r_y": r_y, "g_y": g_y, "r_psi": r_psi,
                "r_theta": r_theta, "r_prox": r_prox, "w_prox": w_prox}
        return float(r), False, info
