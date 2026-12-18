"""
Greedy playback and behaviour evaluation (no training).

Loads trained checkpoints and rolls the policy out in CARLA, so it can be
watched in the spectator view, and prints per-episode behaviour metrics
(terminal, return, |e_y|, speed, steering sign flips, lane changes, min
bumper-to-bumper TTC and gaps, overtake events). It never stores
transitions, never learns and never changes the exploration schedule.

Checkpoints (unless overridden with --low / --high):
  phase 1 :  low  <- <checkpoint.dir>/low_best_p1.pt
  phase 2 :  low  <- <checkpoint.dir>/low_best_p1.pt   (frozen tracker)
             high <- <checkpoint.dir>/high_best_p2.pt

Examples (from src/):
  python play.py --phase 1 --episodes 10
  python play.py --phase 2 --episodes 10
  python play.py --phase 2 --eval-set --episodes 10     # fixed eval scenarios

Baselines and diagnostics:
  # constant high-level option: does the low level execute a lane change?
  python play.py --phase 2 --force-high left --traffic 0 --episodes 3

  # scripted P-controller on (e_y, e_psi) with the SAME discrete action set
  # in place of the learned low level (the low-level baseline)
  python play.py --phase 2 --force-high left --traffic 0 --episodes 1 --scripted-low

  # rule-based high level (pull out, pass, return) over the learned low
  # level; add --scripted-low for a fully rule-based reference
  python play.py --phase 2 --scripted-high --traffic 2 --episodes 1
  python play.py --phase 2 --scripted-high --scripted-low --traffic 2 --episodes 1

  # hide the occupancy grid from the policy (ablation)
  python play.py --phase 2 --zero-grid --episodes 5
"""

from __future__ import annotations
import os
import argparse
import yaml
import numpy as np

from carla_env import CarlaOvertakingEnv
from train import load_cfgs, make_agents, HIGH_KEEP, phase2_eval_scenarios


class ScriptedLow:
    """P-controller on the Frenet errors, quantized to the env's action set.

    Sign conventions (locked): +e_y = ego RIGHT of the reference, +e_psi =
    heading turned right, +steer = steer right. Both errors therefore call for
    NEGATIVE steer:  delta = -(kp_y * e_y + kp_psi * e_psi), snapped to the
    nearest value in steer_set. kp_psi acts as the damping (D) term, since
    lateral velocity ~ v * sin(e_psi). Speed: bang-bang around v*.
    """

    def __init__(self, env, v_star, kp_y, kp_psi):
        self.steer_set = np.asarray(env.steer_set, dtype=float)
        self.accel_set = list(env.accel_set)
        self.v_star, self.kp_y, self.kp_psi = v_star, kp_y, kp_psi

    def act(self, env):
        e_y, e_psi, v, _, _ = env._cache
        delta = -(self.kp_y * e_y + self.kp_psi * e_psi)
        si = int(np.argmin(np.abs(self.steer_set - delta)))
        a = 1.0 if v < self.v_star - 1.0 else (-1.0 if v > self.v_star + 1.0 else 0.0)
        ai = int(np.argmin([abs(x - a) for x in self.accel_set]))
        return si * len(self.accel_set) + ai


class ScriptedHigh:
    """Rule-based lane decision: pull out, pass, return to the spawn lane.

    State machine (lane offsets relative to the spawn lane, 0 = origin):

      cruise  -> out     a car in the ORIGIN lane is ahead within trigger_gap
      out     -> return  the out-blend has finished AND every origin-lane car
                         behind has a bumper gap >= clear_gap and none is
                         ahead within ahead_gap (front clearance so it does
                         not return behind the next car)
      return  -> done    reference back at offset 0, blend finished,
                         |e_y| < settle_tol

    It never reverses a lane change in the middle of a blend. Commands are
    expressed as a DESIRED offset and re-issued every step until the env
    applies them (the env only reads the high action when
    step_count % k_high == 0), like Phase1Weaver; issuing raw lane-change
    actions every step would overshoot on the return (0 -> +1 = kerb).

    Lane membership of a car: its absolute lateral position
    lat_car = lat_ego + dd is assigned to the lane whose centre
    (offset * lane_w) is within half a lane width.

    This is the rule-based high-level baseline, the high-level counterpart
    of ScriptedLow.
    """

    def __init__(self, trigger_gap=25.0, clear_gap=10.0, ahead_gap=30.0,
                 settle_tol=0.5):
        self.trigger_gap = trigger_gap
        self.clear_gap = clear_gap
        self.ahead_gap = ahead_gap
        self.settle_tol = settle_tol
        self.reset()

    def reset(self):
        self.desired = 0
        self.state = "cruise"
        self.events = {}                   # name -> s [m] at which it happened

    @staticmethod
    def _in_lane(env, nb, ego_lat, lane):
        w = env._lane_w
        return abs(ego_lat + nb.dd - lane * w) < 0.5 * w

    def act(self, env):
        e_y, _, _, _, nbrs = env._cache
        ego_lat = e_y + env._blended_target_offset() * env._lane_w
        s = env._ego_s()
        sign = env._valid_lc_sign
        applied = env.target_lane_offset == self.desired
        blend_done = applied and env._blend_frac() >= 1.0

        if self.state == "cruise":
            lead = [nb.ds for nb in nbrs
                    if nb.ds > 0 and self._in_lane(env, nb, ego_lat, 0)]
            if sign != 0 and lead and min(lead) < self.trigger_gap:
                self.desired = sign
                self.state = "out"
                self.events["out_cmd"] = s
        elif self.state == "out":
            # bumper-to-bumper, same geometry as the env's overtake check
            def rear_gap(nb):
                return -nb.ds - env._ego_half_len - 0.5 * nb.length
            blocking = [nb for nb in nbrs
                        if self._in_lane(env, nb, ego_lat, 0)
                        and ((nb.ds < 0 and rear_gap(nb) < self.clear_gap)
                             or (0 <= nb.ds < self.ahead_gap))]
            if blend_done and not blocking:
                self.desired = 0
                self.state = "return"
                self.events["back_cmd"] = s
        elif self.state == "return":
            if blend_done and abs(e_y) < self.settle_tol:
                self.state = "done"
                self.events["settled"] = s

        cur = env.target_lane_offset
        return 2 if cur < self.desired else (0 if cur > self.desired else HIGH_KEEP)


def rollout(env, high, low, phase, n_episodes, n_traffic, slow_speed,
            force_high=None, scripted=None, zero_grid=False, scripted_high=None,
            scenarios=None):
    term_counts = {}
    summary = []
    n_acc = len(env.accel_set)
    for ep in range(n_episodes):
        env.phase = phase
        env.phase2_episode = 10**6          # phase-2 reward fully ramped in
        spd, gaps = scenarios[ep] if scenarios else (slow_speed, None)
        obs = env.reset(n_traffic=n_traffic, slow_speed=spd, gap_offsets=gaps)
        if ep == 0:
            print(f"[env] _valid_lc_sign = {env._valid_lc_sign}  "
                  f"(+1 = right lane is real, -1 = left lane is real, 0 = neither)")
        done, info = False, {}
        ret, steps = 0.0, 0
        ey_abs, v_hist, steers = [], [], []
        nbrs_last = []
        # traffic / overtake instrumentation
        nb0 = env._cache[4]
        ds0 = [round(nb.ds, 1) for nb in nb0]
        dd0 = [round(nb.dd, 1) for nb in nb0]
        passed_s = None                  # s when every car first had ds < -5
        min_front = float("inf")         # closest car ahead within |dd| < 2 m
        min_rear_cutin = float("inf")    # closest car behind within |dd| < 2 m,
                                         # measured only after the return command
        ey_return_max = 0.0              # max |e_y| from the return command on
        min_ttc = float("inf")           # bumper-to-bumper TTC to a closing car
                                         # ahead in the same lane [s]
        settled_s = None                 # s when the ego is back and SETTLED on
                                         # the spawn lane (policy-agnostic)
        settle_tol = 0.5                 # [m] |e_y| to count as settled
        if scripted_high is not None:
            scripted_high.reset()
        ha = HIGH_KEEP
        while not done:
            if zero_grid:                   # ablation: hide Stream A from BOTH levels
                # copy the dict so obs["low"] and obs["scalars"] are kept
                obs = dict(obs, grid=np.zeros_like(obs["grid"]))
            if force_high is not None:      # diagnostic: constant option
                ha = force_high
            elif scripted_high is not None: # diagnostic / rule-based baseline
                ha = scripted_high.act(env)
            elif phase == 1:
                ha = HIGH_KEEP
            elif env._step_count % env.k_high == 0:   # learned high: decide when applied
                ha = high.act(obs, greedy=True, mask=env.valid_high_mask())
            la = scripted.act(env) if scripted is not None else low.act(obs, greedy=True)
            steers.append(env.steer_set[la // n_acc])
            obs, r, done, info = env.step(ha, la)
            e_y, _, v_ego, _, nbrs = env._cache
            ey_abs.append(abs(e_y)); v_hist.append(v_ego)
            nbrs_last = nbrs
            ret += r; steps += 1
            s_now = env._ego_s()
            if passed_s is None and info.get("passed"):
                passed_s = s_now
            for nb in nbrs:                   # bumper-to-bumper gaps
                if env._same_lane(nb):
                    gap = abs(nb.ds) - env._ego_half_len - 0.5 * nb.length
                    if nb.ds > 0:
                        min_front = min(min_front, gap)
                        closing = -nb.dvs
                        if closing > 0.1:
                            min_ttc = min(min_ttc, max(gap, 0.0) / closing)
                    elif passed_s is not None and env.target_lane_offset == 0:
                        min_rear_cutin = min(min_rear_cutin, gap)
            if scripted_high is not None and "back_cmd" in scripted_high.events:
                ey_return_max = max(ey_return_max, abs(e_y))
            if (settled_s is None and passed_s is not None and env.lc_commands >= 2
                    and env.target_lane_offset == 0 and env._blend_frac() >= 1.0
                    and abs(e_y) < settle_tol):
                settled_s = s_now

        # snaking metric: how often the steering command reverses sign
        nz = [np.sign(s) for s in steers if s != 0.0]
        flips = int(sum(1 for a, b in zip(nz, nz[1:]) if a != b))

        term = info.get("terminal", "-")
        term_counts[term] = term_counts.get(term, 0) + 1
        dist = env._ego_s()
        passed = bool(info.get("passed")) if nbrs_last else None
        # FULL overtake = the env's definition-B flag (the one the reward pays
        # and the eval scores) AND route completed. settled_s stays as a
        # stricter diagnostic of the low level's return quality.
        full = bool(info.get("overtaken")) and term == "route_complete"
        summary.append(dict(term=term, ret=ret, steps=steps, dist=dist,
                            mean_ey=float(np.mean(ey_abs)),
                            max_ey=float(np.max(ey_abs)),
                            mean_v=float(np.mean(v_hist)),
                            flips=flips, passed=passed,
                            full=full if passed is not None else None,
                            ev=dict(scripted_high.events) if scripted_high else {},
                            passed_s=passed_s, settled_s=settled_s,
                            lc=env.lc_commands, min_ttc=min_ttc,
                            min_front=min_front, min_rear=min_rear_cutin))
        if passed is None:
            pstr = ""
        else:
            pstr = ("  FULL-overtake" if full else
                    ("  passed-no-return" if passed else "  NOT-passed"))
        fstr = "  [forced-high]" if force_high is not None else ""
        fstr += "  [scripted-high]" if scripted_high is not None else ""
        sstr = "  [scripted-low]" if scripted is not None else ""
        sstr += "  [zero-grid]" if zero_grid else ""
        print(f"[play p{phase}] ep {ep:3d}  term {term:14s}  ret {ret:8.2f}  "
              f"steps {steps:4d}  dist {dist:6.1f}m  "
              f"mean|e_y| {summary[-1]['mean_ey']:.2f}  "
              f"max|e_y| {summary[-1]['max_ey']:.2f}  "
              f"mean_v {summary[-1]['mean_v']:4.1f}  "
              f"steer_flips {flips:3d}{pstr}{fstr}{sstr}")
        if nb0 or nbrs_last:
            f = lambda x: "-" if x is None or x == float("inf") else f"{x:.1f}"
            ev = scripted_high.events if scripted_high else {}
            print(f"      traffic  v_trap {spd:.1f}  ds0 {ds0} dd0 {dd0}  ds_end "
                  f"{[round(nb.ds, 1) for nb in nbrs_last]}  v_end {v_hist[-1]:.1f}")
            print(f"      events s[m]  out_cmd {f(ev.get('out_cmd'))}  "
                  f"passed {f(passed_s)}  back_cmd {f(ev.get('back_cmd'))}  "
                  f"settled {f(settled_s)}  route_end {env.route_length:.0f}"
                  f"  | min_front_bbgap {f(min_front)}  "
                  f"min_rear_bbgap_after_return {f(min_rear_cutin)}  "
                  f"max|e_y|_return {ey_return_max:.2f}  lc {env.lc_commands}"
                  f"{'  CUTIN-VIOLATION' if info.get('cutin_violation') else ''}")
            print(f"      min_TTC_bb {f(min_ttc)} s  lane changes (step, s, v, ->offset): "
                  f"{env.lc_log}")

    n = len(summary)
    print("\n================ SUMMARY ================")
    print(f"episodes            {n}")
    print(f"terminals           {term_counts}")
    print(f"mean return         {np.mean([s['ret'] for s in summary]):8.2f}")
    print(f"mean distance       {np.mean([s['dist'] for s in summary]):8.1f} m")
    print(f"mean |e_y| (avg)    {np.mean([s['mean_ey'] for s in summary]):8.2f} m")
    print(f"worst |e_y| (max)   {np.max([s['max_ey'] for s in summary]):8.2f} m")
    print(f"mean speed          {np.mean([s['mean_v'] for s in summary]):8.1f} m/s")
    print(f"steer sign flips    {np.mean([s['flips'] for s in summary]):8.1f} per episode")
    print(f"lane changes        {np.mean([s['lc'] for s in summary]):8.1f} per episode"
          f"  (full overtake needs 2)")
    ttcs = [s['min_ttc'] for s in summary if s['min_ttc'] != float("inf")]
    if ttcs:
        print(f"min TTC (bumper)    {np.min(ttcs):8.2f} s  (worst episode)")
        print(f"min front gap       {np.min([s['min_front'] for s in summary]):8.1f} m  "
              f"(bumper, same lane)")
    passes = [s['passed'] for s in summary if s['passed'] is not None]
    if passes:
        print(f"pass rate (lane-agnostic) {100.0 * sum(passes) / len(passes):6.1f} %  "
              f"({sum(passes)}/{len(passes)})")
        fulls = [s['full'] for s in summary if s['full'] is not None]
        print(f"FULL overtake rate        {100.0 * sum(fulls) / len(fulls):6.1f} %  "
              f"({sum(fulls)}/{len(fulls)})")
        settled = [s['settled_s'] for s in summary if s['settled_s'] is not None]
        if settled:
            print(f"return settled at s     {np.mean(settled):8.1f} m  "
                  f"(margin to route end {env.route_length - np.mean(settled):.1f} m)")
    print("=========================================")


def main():
    ap = argparse.ArgumentParser(
        description="Greedy playback of a trained policy in CARLA (no training).")
    ap.add_argument("--config-dir", default="../configs")
    ap.add_argument("--phase", choices=["1", "2"], required=True)
    ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--low", default=None, help="low-level checkpoint override")
    ap.add_argument("--high", default=None, help="high-level checkpoint override")
    ap.add_argument("--traffic", type=int, default=None,
                    help="override number of trap cars (default: from train.yaml)")
    ap.add_argument("--force-high", choices=["left", "keep", "right"], default=None,
                    help="DIAGNOSTIC: override the high-level policy with a "
                         "constant option every step.")
    ap.add_argument("--scripted-low", action="store_true",
                    help="DIAGNOSTIC: replace the learned low level with a "
                         "P-controller on (e_y, e_psi) using the same action set.")
    ap.add_argument("--zero-grid", action="store_true",
                    help="DIAGNOSTIC: feed an all-zero occupancy grid (Stream A). "
                         "If behaviour changes, the policy relies on the grid; "
                         "in phase 1 (empty road) that means static clutter "
                         "(kerb/barrier/median) is being used as a position cue.")
    ap.add_argument("--scripted-high", action="store_true",
                    help="DIAGNOSTIC / BASELINE: rule-based high level that "
                         "pulls out, passes, and returns to the spawn lane.")
    ap.add_argument("--trigger-gap", type=float, default=25.0,
                    help="scripted-high: pull out when a car in the origin lane "
                         "is closer than this ahead [m]")
    ap.add_argument("--clear-gap", type=float, default=10.0,
                    help="scripted-high: return only when every origin-lane car behind "
                         "has at least this BUMPER gap [m] (cut-in clearance)")
    ap.add_argument("--ahead-gap", type=float, default=30.0,
                    help="scripted-high: return only when no origin-lane car is "
                         "within this distance AHEAD [m]")
    ap.add_argument("--slow-speed", type=float, default=None,
                    help="override trap-car speed [m/s] (default: train.yaml)")
    ap.add_argument("--gap-offsets", type=str, default=None,
                    help="per-car shift along the road [m], e.g. '-4,6'")
    ap.add_argument("--eval-set", action="store_true",
                    help="run the FIXED phase-2 eval scenarios (speeds spread "
                         "over slow_speed_range, seeded gaps); --episodes sets N")
    ap.add_argument("--kp-y", type=float, default=0.08,
                    help="scripted-low lateral gain [rad/m]")
    ap.add_argument("--kp-psi", type=float, default=0.8,
                    help="scripted-low heading (damping) gain [rad/rad]")
    args = ap.parse_args()

    phase = int(args.phase)
    env_cfg, train_cfg, reward_yaml = load_cfgs(args.config_dir)
    device = train_cfg.get("device", "cuda")
    ckpt_dir = train_cfg["checkpoint"]["dir"]
    traf = train_cfg["traffic"]

    env = CarlaOvertakingEnv(env_cfg, reward_yaml, phase=phase)
    high, low = make_agents(env_cfg, train_cfg, device)

    scripted = None
    if args.scripted_low:
        with open(reward_yaml) as f:
            v_star = float(yaml.safe_load(f)["target_speed"])
        scripted = ScriptedLow(env, v_star, args.kp_y, args.kp_psi)
        print(f"[diagnostic] scripted low level: kp_y={args.kp_y} kp_psi={args.kp_psi} "
              f"steer_set={list(env.steer_set)}; low checkpoint NOT loaded")
    else:
        low_path = args.low or os.path.join(ckpt_dir, "low_best_p1.pt")
        if not os.path.exists(low_path):
            raise SystemExit(f"low checkpoint not found: {low_path}")
        low.load(low_path)
        print(f"loaded low  <- {low_path}")

    force_idx = ({"left": 0, "keep": 1, "right": 2}[args.force_high]
                 if args.force_high else None)
    if args.scripted_high and force_idx is not None:
        raise SystemExit("--scripted-high and --force-high are mutually exclusive")
    scripted_high = None
    if args.scripted_high:
        scripted_high = ScriptedHigh(args.trigger_gap, args.clear_gap, args.ahead_gap)
        print(f"[diagnostic] scripted high level: trigger_gap={args.trigger_gap} "
              f"clear_gap={args.clear_gap} ahead_gap={args.ahead_gap}; "
              f"high-level checkpoint NOT loaded")

    if phase == 2 and force_idx is None and scripted_high is None:
        high_path = args.high or os.path.join(ckpt_dir, "high_best_p2.pt")
        if not os.path.exists(high_path):
            raise SystemExit(f"high checkpoint not found: {high_path}")
        high.load(high_path)
        print(f"loaded high <- {high_path}")
    elif force_idx is not None:
        print(f"[diagnostic] forcing high-level option = {args.force_high} "
              f"every step; high-level checkpoint NOT loaded")

    if args.traffic is not None:
        n_traffic = args.traffic
    else:
        n_traffic = int(traf["phase1_vehicles"] if phase == 1
                        else traf["phase2_vehicles"])
    slow_speed = float(args.slow_speed if args.slow_speed is not None
                       else traf["slow_vehicle_speed"])
    scenarios = None
    if args.eval_set:
        scenarios = phase2_eval_scenarios(traf, args.episodes)
        if args.slow_speed is not None:     # keep the seeded gaps, force the speed
            scenarios = [(slow_speed, g) for _, g in scenarios]
    elif args.gap_offsets:
        gaps = [float(x) for x in args.gap_offsets.split(",")]
        scenarios = [(slow_speed, gaps)] * args.episodes

    try:
        rollout(env, high, low, phase, args.episodes,
                n_traffic, slow_speed, force_high=force_idx, scripted=scripted,
                zero_grid=args.zero_grid, scripted_high=scripted_high,
                scenarios=scenarios)
    finally:
        env.close()


if __name__ == "__main__":
    main()