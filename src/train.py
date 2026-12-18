"""
Two-phase curriculum training (easier task first, then the full task, in
the spirit of Kaushik et al., 2018).

  PHASE 1  (reference tracking):
      the high level is SCRIPTED (Phase1Weaver): it switches the target
      between the spawn lane and the adjacent lane at random distances.
      The LOW-level agent is trained on an empty road to keep the lane,
      track the speed setpoint and follow lane-change references.

  PHASE 2  (overtaking):
      the phase-1 low-level weights are loaded and FROZEN (default), and
      the HIGH-level agent is trained with trap traffic. Exploration is
      re-warmed for the fresh high-level agent and the proximity weight
      ramps in over the first episodes.

Because the reference centerline BLENDS on a lane switch, the frozen low
level executes a lane change as ordinary moving-reference tracking, a skill
it learned in phase 1.

Run (from src/):
    python train.py --config-dir ../configs                  # both phases
    python train.py --config-dir ../configs --phase 1
    python train.py --config-dir ../configs --phase 2        # needs low_best_p1.pt
"""

from __future__ import annotations
import os
import random
import argparse
import yaml
import numpy as np

from agent import DoubleDQNAgent
from carla_env import CarlaOvertakingEnv

HIGH_KEEP = 1   # index of "keep" in [left, keep, right]


class Phase1Weaver:
    """Scripted phase-1 high level: switch between the spawn lane and the
    valid adjacent lane, holding each long enough to complete the merge.

    Switch points are in METRES of along-track progress (env._ego_s()), not
    decision steps, so the number of lane changes per episode does not
    depend on how fast the agent drives: the first switch after
    phase1_lc_first_m, then one every phase1_lc_dwell_m. With probability
    phase1_lc_at_reset_prob the first switch is commanded at s = 0.

    Used both to TRAIN and to EVALUATE the low level, so the phase-1 eval
    score reflects lane-change tracking, not only lane keeping."""

    def __init__(self, rng, first_m, dwell_m, p_at_reset, enabled=True):
        self.rng = rng
        self.first_m = first_m          # [lo, hi] m before the first switch
        self.dwell_m = dwell_m          # [lo, hi] m to hold each lane
        self.p_at_reset = p_at_reset    # prob. of commanding a switch at s=0
        self.enabled = enabled
        self.reset()

    def reset(self):
        self.desired = 0
        if self.rng.random() < self.p_at_reset:
            self.next_switch_s = 0.0    # lane change commanded from the start
        else:
            self.next_switch_s = self.rng.uniform(*self.first_m)

    def action(self, env):
        if not self.enabled or env._valid_lc_sign == 0:
            return HIGH_KEEP
        s = env._ego_s()
        if s >= self.next_switch_s:
            self.desired = 0 if self.desired != 0 else env._valid_lc_sign
            self.next_switch_s = s + self.rng.uniform(*self.dwell_m)
        cur = env.target_lane_offset
        return 2 if cur < self.desired else (0 if cur > self.desired else HIGH_KEEP)


def make_weaver(cur, seed, enabled):
    return Phase1Weaver(random.Random(seed),
                        list(cur.get("phase1_lc_first_m", [10.0, 30.0])),
                        list(cur.get("phase1_lc_dwell_m", [40.0, 70.0])),
                        float(cur.get("phase1_lc_at_reset_prob", 0.3)),
                        enabled=enabled)


def load_cfgs(cfg_dir):
    with open(os.path.join(cfg_dir, "env.yaml")) as f:
        env = yaml.safe_load(f)
    with open(os.path.join(cfg_dir, "train.yaml")) as f:
        train = yaml.safe_load(f)
    reward_yaml = os.path.join(cfg_dir, "reward.yaml")
    return env, train, reward_yaml


def make_agents(env_cfg, train_cfg, device):
    grid = env_cfg["grid"]
    grid_shape = (grid["channels"], grid["size"], grid["size"])
    from observation import ObservationBuilder
    scalar_dim = ObservationBuilder(env_cfg).scalar_dim
    # high level: lane decisions from perception -> two-stream (grid + scalars)
    # It acts once per OPTION (every k_high env steps), so its epsilon schedule
    # and replay are sized in decisions: high_eps_decay_steps / high_replay_size.
    high = DoubleDQNAgent(grid_shape, scalar_dim, 3, train_cfg, device,
                          inputs="two_stream", scalar_key="scalars",   # left/keep/right
                          eps_decay_steps=train_cfg["exploration"].get("high_eps_decay_steps"),
                          replay_size=train_cfg["rl"].get("high_replay_size"),
                          min_replay=train_cfg["rl"].get("high_min_replay"),
                          hold_max=int(train_cfg["exploration"].get("high_hold_max", 1)),
                          noop_action=HIGH_KEEP)
    # low level: reference tracking. "scalars" (default) = obs["low"] only
    # (e_y, e_psi, v, kappa); "two_stream" = grid + full scalars (alternative).
    low_inputs = train_cfg["network"].get("low_level_inputs", "scalars")
    n_low = len(env_cfg["action"]["steer_set"]) * len(env_cfg["action"]["accel_set"])
    if low_inputs == "scalars":
        low = DoubleDQNAgent(grid_shape, 4, n_low, train_cfg, device,
                             inputs="scalars", scalar_key="low")
    else:
        low = DoubleDQNAgent(grid_shape, scalar_dim, n_low, train_cfg, device,
                             inputs="two_stream", scalar_key="scalars")
    return high, low


def phase2_scenario(rng, traf):
    """One randomised phase-2 scenario: (trap speed, per-car gap offsets).
    Speed is drawn from slow_speed_range and each car is shifted by up to
    +/- gap_jitter_m along the road, so a fixed lane-change schedule cannot
    succeed and the high level has to time both lane changes from the grid."""
    if not traf.get("randomize", False):
        return float(traf["slow_vehicle_speed"]), None
    lo, hi = traf.get("slow_speed_range", [traf["slow_vehicle_speed"]] * 2)
    j = float(traf.get("gap_jitter_m", 0.0))
    n = int(traf["phase2_vehicles"])
    return rng.uniform(lo, hi), [rng.uniform(-j, j) for _ in range(n)]


def phase2_eval_scenarios(traf, n):
    """FIXED eval set (identical at every eval, so scores are comparable):
    speeds evenly spaced over the training range, gaps from a fixed seed."""
    if not traf.get("randomize", False):
        return [(float(traf["slow_vehicle_speed"]), None)] * n
    lo, hi = traf.get("slow_speed_range", [traf["slow_vehicle_speed"]] * 2)
    j = float(traf.get("gap_jitter_m", 0.0))
    rng = random.Random(4343)
    speeds = np.linspace(lo, hi, n) if n > 1 else [0.5 * (lo + hi)]
    return [(float(v), [rng.uniform(-j, j) for _ in range(int(traf["phase2_vehicles"]))])
            for v in speeds]


def evaluate(env, high, low, phase, n_episodes, n_traffic, slow_speed,
             v_target, e_y_scale, weights, weaver=None, weights_p2=None,
             scenarios=None):
    """Greedy (eps = 0) rollout used ONLY for checkpoint selection.

    Ranks a policy on the task objective rather than on episode return:
        phase 1: score = safe * (w_complete*complete + w_lateral*lateral + w_speed*speed)
        phase 2: score = safe * (w_complete*complete + w_overtake*overtake
                                 + w_lateral*lateral + w_speed*speed)
    with lateral = exp(-mean|e_y| / lateral_scale_m) and
    speed = mean over episodes of exp(-((v_mean - v*) / v*)^2). The safe rate
    multiplies, so a policy that crashes in eval is never selected.

    In phase 1 it runs the same lane-change weave it trains on (via
    `weaver`). Pushes nothing to replay and never learns. Restores each
    agent's exploration step counter afterwards, because agent.act()
    increments it even when greedy.
    """
    saved_low_step, saved_high_step = low._step, high._step
    saved_phase, saved_p2ep = env.phase, env.phase2_episode

    terms, mean_ey, mean_v, passed, lcs, flips = [], [], [], [], [], []
    n_acc = len(env.accel_set)
    for i in range(n_episodes):
        env.phase = phase
        spd, gaps = scenarios[i] if scenarios else (slow_speed, None)
        obs = env.reset(n_traffic=n_traffic, slow_speed=spd, gap_offsets=gaps)
        if weaver is not None:
            weaver.reset()
        done, info, ey, vv, steers = False, {}, [], [], []
        ha = HIGH_KEEP
        while not done:
            if phase == 1:
                ha = weaver.action(env) if weaver is not None else HIGH_KEEP
            elif env._step_count % env.k_high == 0:   # decide only when applied
                ha = high.act(obs, greedy=True, mask=env.valid_high_mask())
            la = low.act(obs, greedy=True)
            steers.append(env.steer_set[la // n_acc])
            obs, _, done, info = env.step(ha, la)
            e_y, _, v_ego, _, nbrs = env._cache       # (e_y, e_psi, v_ego, kappa, nbrs)
            ey.append(abs(e_y)); vv.append(v_ego)
        nz = [np.sign(x) for x in steers if x != 0.0]
        flips.append(sum(1 for a, b in zip(nz, nz[1:]) if a != b))
        terms.append(info.get("terminal", "-"))
        lcs.append(int(info.get("lc_commands", 0)))
        mean_ey.append(float(np.mean(ey)) if ey else float("nan"))
        mean_v.append(float(np.mean(vv)) if vv else 0.0)
        # overtaking = FULL overtake (definition B, env flag), NaN if no traffic
        passed.append(bool(info.get("overtaken", False)) if nbrs else float("nan"))

    low._step, high._step = saved_low_step, saved_high_step
    env.phase, env.phase2_episode = saved_phase, saved_p2ep

    n = len(terms)
    completion = sum(t == "route_complete" for t in terms) / n
    safe = sum(t not in ("collision", "offroad") for t in terms) / n
    lateral = float(np.exp(-np.nanmean(mean_ey) / max(e_y_scale, 1e-6)))
    speed = float(np.mean([np.exp(-((v - v_target) / max(v_target, 1e-6)) ** 2)
                           for v in mean_v]))
    overtake = float(np.nanmean(passed)) if not all(
        isinstance(p, float) and p != p for p in passed) else float("nan")
    if phase == 2 and weights_p2 is not None:
        # phase 2 includes the overtake rate, so a policy that never
        # overtakes but completes safely does not tie with a real overtaker
        ov = 0.0 if overtake != overtake else overtake
        score = safe * (weights_p2["w_complete"] * completion
                        + weights_p2["w_overtake"] * ov
                        + weights_p2["w_lateral"] * lateral
                        + weights_p2["w_speed"] * speed)
    else:
        score = safe * (weights["w_complete"] * completion
                        + weights["w_lateral"] * lateral
                        + weights["w_speed"] * speed)
    return dict(score=score, safe=safe, completion=completion,
                lateral=lateral, speed=speed, overtake=overtake,
                lc_mean=float(np.mean(lcs)) if lcs else 0.0,
                flips=float(np.mean(flips)) if flips else 0.0,
                mean_ey=float(np.nanmean(mean_ey)),
                mean_v=float(np.mean(mean_v)),
                terms={t: terms.count(t) for t in set(terms)})


def run_phase(phase, env, high, low, train_cfg, n_episodes,
              n_traffic, slow_speed, train_low, train_high, ckpt_dir,
              eval_cfg, v_target, e_y_scale):
    save_every = int(train_cfg["checkpoint"]["save_every"])

    eval_every = int(eval_cfg["eval_every"])
    eval_eps = int(eval_cfg["eval_episodes"])
    traf = train_cfg["traffic"]
    scen_rng = random.Random(int(train_cfg.get("seed", 0)) + 3000)
    eval_scenarios = None
    if phase == 2:
        eval_eps = int(eval_cfg.get("phase2_episodes", eval_eps))
        eval_scenarios = phase2_eval_scenarios(traf, eval_eps)
    early_stop = bool(eval_cfg["early_stop"])
    patience = int(eval_cfg["patience"])
    weights = {k: float(eval_cfg[k]) for k in ("w_complete", "w_lateral", "w_speed")}
    weights_p2 = eval_cfg.get("phase2")

    trained = high if train_high else low          # the level we select on
    level = "high" if train_high else "low"
    best_path = os.path.join(ckpt_dir, f"{level}_best_p{phase}.pt")
    best_score, stale = -1.0, 0

    # phase-1 curriculum: weave the target between the spawn lane and the valid
    # adjacent lane so the low level learns to TRACK a moving lateral reference.
    # A keep-only phase 1 would leave every phase-2 lane change out of
    # distribution for the frozen low level.
    cur = train_cfg["curriculum"]
    p1_weave = bool(cur.get("phase1_lane_changes", False)) and phase == 1
    train_weaver = make_weaver(cur, int(train_cfg.get("seed", 0)) + 1000, p1_weave)
    # a separate, fixed-seed weaver for eval so scoring is repeatable and does
    # not perturb the training weave's RNG stream.
    eval_weaver = make_weaver(cur, 4242, p1_weave) if phase == 1 else None

    # phase-1 randomized lateral spawn offset: starts some episodes with a real
    # cross-track error (up to a full lane toward the valid side), teaching
    # "large e_y -> steer back" directly. Training only; eval/phase 2 use 0.
    off_prob = float(cur.get("phase1_reset_offset_prob", 0.0)) if phase == 1 else 0.0
    off_lo, off_hi = list(cur.get("phase1_reset_offset_m", [-1.0, 3.0]))
    off_rng = random.Random(int(train_cfg.get("seed", 0)) + 2000)

    for ep in range(n_episodes):
        env.phase = phase
        env.phase2_episode = ep if phase == 2 else 0
        lat0 = off_rng.uniform(off_lo, off_hi) if off_rng.random() < off_prob else 0.0
        spd, gaps = phase2_scenario(scen_rng, traf) if phase == 2 else (slow_speed, None)
        obs = env.reset(n_traffic=n_traffic, slow_speed=spd,
                        lateral_offset=lat0, gap_offsets=gaps)
        ep_ret = 0.0
        done, info = False, {}
        train_weaver.reset()
        use_high = train_high and phase == 2
        if use_high:
            high.reset_episode()
        opt = None             # open option: {"obs", "a", "R", "n"}
        ha = HIGH_KEEP
        while not done:
            # high-level action. OPTION-LEVEL (semi-Markov) transitions: the env
            # only applies the high action when step_count % k_high == 0, so
            # the high agent acts only then and ONE transition spans the k_high
            # env steps of that option:  R = sum_i gamma^i r_i, bootstrap gamma^n.
            if phase == 1 or not train_high:
                ha = train_weaver.action(env)
            elif env._step_count % env.k_high == 0:
                mask = env.valid_high_mask()
                if opt is not None:           # close the previous option at s'
                    high.remember(opt["obs"], opt["a"], opt["R"], obs, False,
                                  n_steps=opt["n"], next_mask=mask)
                    high.learn()
                ha = high.act(obs, mask=mask)
                opt = {"obs": obs, "a": ha, "R": 0.0, "n": 0}
            # low-level action
            la = low.act(obs, greedy=(not train_low))

            nobs, r, done, info = env.step(ha, la)
            ep_ret += r
            # A timeout is a TIME LIMIT, not an outcome, and the state carries no
            # clock, so the agent can't anticipate it. Store it as non-terminal
            # (keep bootstrapping) and stop only on real terminals: collision,
            # offroad, route_complete. (Pardo et al. 2018)
            term_flag = done and info.get("terminal") != "timeout"

            # store transitions per the level(s) being trained
            if train_low:
                low.remember(obs, la, r, nobs, term_flag)
                low.learn()
            if use_high and opt is not None:
                opt["R"] += (high.gamma ** opt["n"]) * r
                opt["n"] += 1
                if done:                      # episode ends inside this option
                    high.remember(opt["obs"], opt["a"], opt["R"], nobs, term_flag,
                                  n_steps=opt["n"], next_mask=env.valid_high_mask())
                    high.learn()
                    opt = None
            obs = nobs

        if ep % 10 == 0:
            print(f"[phase {phase}] ep {ep:4d}  return {ep_ret:8.2f}  "
                  f"eps {trained.epsilon():.3f}  term {info.get('terminal','-'):14s}  "
                  f"lc {info.get('lc_commands', 0)}  lat0 {lat0:+.1f}  "
                  + (f"v_trap {spd:.1f}  " if phase == 2 else "")
                  + (f"ov {int(info.get('overtaken', False))}"
                     f"{' CUTIN' if info.get('cutin_violation') else ''}  "
                     f"buf {len(high.buffer)}{'' if len(high.buffer) >= high.min_replay else ' (warmup)'}  "
                     if phase == 2 else "") +
                  f"lat_end {env._cache[0] + env._blended_target_offset() * env._lane_w:+.1f}")

        # ---- periodic greedy eval + best-checkpoint selection ----------
        if eval_every > 0 and ep > 0 and ep % eval_every == 0:
            m = evaluate(env, high, low, phase, eval_eps, n_traffic,
                         slow_speed, v_target, e_y_scale, weights,
                         weaver=eval_weaver, weights_p2=weights_p2,
                         scenarios=eval_scenarios)
            print(f"    [eval ep {ep:4d}] score {m['score']:.3f}  "
                  f"safe {m['safe']:.2f}  complete {m['completion']:.2f}  "
                  f"overtake {m['overtake']:.2f}  lc/ep {m['lc_mean']:.1f}  "
                  f"flips {m['flips']:.0f}  "
                  f"mean|e_y| {m['mean_ey']:.2f}  mean_v {m['mean_v']:.1f}  "
                  f"{m['terms']}")
            if m["score"] > best_score:
                best_score = m["score"]
                trained.save(best_path)
                print(f"    [eval] new best {best_score:.3f} -> "
                      f"{os.path.basename(best_path)}")
                stale = 0
            else:
                stale += 1
                if early_stop and stale >= patience:
                    print(f"    [eval] no improvement in {patience} evals; "
                          f"early-stopping phase {phase} at ep {ep}")
                    break

        # periodic time-based snapshots (kept for post-hoc inspection)
        if save_every > 0 and ep % save_every == 0:
            low.save(os.path.join(ckpt_dir, f"low_p{phase}_{ep}.pt"))
            if phase == 2:
                high.save(os.path.join(ckpt_dir, f"high_p{phase}_{ep}.pt"))

    # guarantee a best checkpoint exists even if no eval ever ran/improved
    if best_score < 0:
        trained.save(best_path)
        print(f"    [eval] no eval improvement recorded; saved final weights "
              f"-> {os.path.basename(best_path)}")
    return best_path, best_score


def main():
    ap = argparse.ArgumentParser(
        description="Two-phase curriculum trainer. Run phases together or "
                    "separately; phase 2 loads the phase-1 low-level weights.")
    ap.add_argument("--config-dir", default="../configs")
    ap.add_argument("--phase", choices=["1", "2", "both"], default="both",
                    help="which phase(s) to train this run (default: both)")
    ap.add_argument("--load-low", default=None,
                    help="low-level checkpoint to start from. In --phase 1 it "
                         "resumes low training; in --phase 2 it is the weight "
                         "set to freeze (overrides the default low_best_p1.pt).")
    ap.add_argument("--load-high", default=None,
                    help="high-level checkpoint to resume in --phase 2 / both.")
    es = ap.add_mutually_exclusive_group()
    es.add_argument("--early-stop", dest="early_stop", action="store_true",
                    default=None, help="force early stopping ON for this run")
    es.add_argument("--no-early-stop", dest="early_stop", action="store_false",
                    help="force early stopping OFF (recommended for phase 2)")
    args = ap.parse_args()

    env_cfg, train_cfg, reward_yaml = load_cfgs(args.config_dir)
    device = train_cfg.get("device", "cuda")
    np.random.seed(train_cfg["seed"])

    ckpt_dir = train_cfg["checkpoint"]["dir"]
    os.makedirs(ckpt_dir, exist_ok=True)

    env = CarlaOvertakingEnv(env_cfg, reward_yaml, phase=1)
    high, low = make_agents(env_cfg, train_cfg, device)

    cur = train_cfg["curriculum"]
    traf = train_cfg["traffic"]

    # eval / checkpoint-selection config (with defaults for missing keys)
    _ev = train_cfg.get("eval", {})
    eval_cfg = {
        "eval_every":    int(_ev.get("eval_every", 25)),
        "eval_episodes": int(_ev.get("eval_episodes", 5)),
        "early_stop":    bool(_ev.get("early_stop", False)),
        "patience":      int(_ev.get("patience", 6)),
        "w_complete":    float(_ev.get("w_complete", 0.5)),
        "w_lateral":     float(_ev.get("w_lateral", 0.3)),
        "w_speed":       float(_ev.get("w_speed", 0.2)),
    }
    if "phase2_episodes" in _ev:
        eval_cfg["phase2_episodes"] = int(_ev["phase2_episodes"])
    _p2 = _ev.get("phase2", {})
    eval_cfg["phase2"] = {k: float(_p2.get(k, d)) for k, d in
                          (("w_complete", 0.3), ("w_overtake", 0.4),
                           ("w_lateral", 0.15), ("w_speed", 0.15))}
    # Eval lateral scale [m]: lateral = exp(-mean|e_y| / scale). At 0.5 m the
    # scripted P-controller (~0.14 m mean error) scores ~0.76 and a car
    # averaging 1.5 m off the reference scores ~0.05.
    e_y_scale = float(_ev.get("lateral_scale_m", 0.5))
    with open(reward_yaml) as f:
        v_target = float(yaml.safe_load(f)["target_speed"])

    # CLI override of the yaml early_stop (per-run, per-phase control)
    if args.early_stop is not None:
        eval_cfg["early_stop"] = args.early_stop

    run_p1 = args.phase in ("1", "both")
    run_p2 = args.phase in ("2", "both")
    low_best_default = os.path.join(ckpt_dir, "low_best_p1.pt")
    best_low_p1 = None

    # ---------------- PHASE 1: lane-keeping (train low) ----------------
    if run_p1:
        if args.load_low:                 # optional: resume low-level training
            low.load(args.load_low)
            print(f"[phase 1] resumed low-level from {args.load_low}")
        best_low_p1, best_score_p1 = run_phase(
            1, env, high, low, train_cfg,
            n_episodes=int(cur["phase1_episodes"]),
            n_traffic=int(traf["phase1_vehicles"]),
            slow_speed=float(traf["slow_vehicle_speed"]),
            train_low=True, train_high=False, ckpt_dir=ckpt_dir,
            eval_cfg=eval_cfg, v_target=v_target, e_y_scale=e_y_scale)
        low.save(os.path.join(ckpt_dir, "low_final_phase1.pt"))
        print(f"[phase 1] done. best eval score {best_score_p1:.3f} -> "
              f"{os.path.basename(best_low_p1)}")

    # ---------------- PHASE 2: overtaking (train high) -----------------
    if run_p2:
        # Resolve which low-level weights to carry in and FREEZE. Priority:
        #   both       -> the best checkpoint just produced by phase 1
        #   2 + --load-low -> the explicit path
        #   2 (bare)   -> ./checkpoints/low_best_p1.pt from an earlier run
        if run_p1:
            low_ckpt = best_low_p1
        elif args.load_low:
            low_ckpt = args.load_low
        else:
            low_ckpt = low_best_default
        if not os.path.exists(low_ckpt):
            raise SystemExit(
                f"[phase 2] low-level checkpoint not found: {low_ckpt}\n"
                f"          run `--phase 1` first, or pass `--load-low PATH`.")
        low.load(low_ckpt)
        print(f"[phase 2] loaded low-level weights to freeze: {low_ckpt}")

        if args.load_high:                # optional: resume a high-level run
            high.load(args.load_high)
            print(f"[phase 2] resumed high-level from {args.load_high}")

        ll_ft_lr = float(cur["low_level_finetune_lr"])
        if ll_ft_lr > 0:
            low.set_lr(ll_ft_lr)          # fine-tune low level slowly
            train_low_p2 = True
        else:
            low.freeze()                  # default: freeze low level
            train_low_p2 = False

        if bool(cur["reset_noise_at_phase2"]) and not args.load_high:
            high.reset_exploration()      # re-warm exploration for fresh high level

        best_high_p2, best_score_p2 = run_phase(
            2, env, high, low, train_cfg,
            n_episodes=int(cur["phase2_episodes"]),
            n_traffic=int(traf["phase2_vehicles"]),
            slow_speed=float(traf["slow_vehicle_speed"]),
            train_low=train_low_p2, train_high=True, ckpt_dir=ckpt_dir,
            eval_cfg=eval_cfg, v_target=v_target, e_y_scale=e_y_scale)
        print(f"[phase 2] done. best eval score {best_score_p2:.3f} -> "
              f"{os.path.basename(best_high_p2)}")

        high.save(os.path.join(ckpt_dir, "high_final.pt"))
        low.save(os.path.join(ckpt_dir, "low_final.pt"))

    env.close()


if __name__ == "__main__":
    main()