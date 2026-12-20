# Hierarchical Double DQN Overtaking in CARLA 0.9.16

A working prototype of a two-level reinforcement-learning controller that overtakes slow vehicles on a straight two-lane road in CARLA. A **high-level** Double DQN chooses lanes (left / keep / right) once per second from a LiDAR + radar occupancy grid. A **low-level** Double DQN tracks the resulting reference path four times per second, choosing from 15 discrete steering and acceleration commands.

This prototype was built while preparing an undergraduate thesis. It is **not** the thesis code: it combines ideas from several papers into one working system (see [Inspiration](#inspiration)), and it is shared to help others getting started with RL on recent CARLA versions. Read the [caveats](#caveats) before building on it.

<p align="center">
  <img src="docs/figures/controller_block_diagram.png" width="85%" alt="Controller block diagram">
</p>

---

## Contents
- [Simulation setup](#simulation-setup)
- [Architecture](#architecture)
- [Observation and action spaces](#observation-and-action-spaces)
- [Reference path](#reference-path)
- [Reward](#reward)
- [Training](#training) (with [hardware and training time](#test-hardware-and-training-time))
- [Result and caveats](#result)
- [Installation and usage](#installation-and-usage)
- [Configuration options](#configuration-options)
- [Inspiration and references](#inspiration)
- [Citation](#citation) · [License](#license)

---

## Simulation setup

| | |
|---|---|
| Simulator | CARLA 0.9.16, synchronous mode, 20 Hz physics (Python 3.12) |
| Map | Town03 (left-hand driving) |
| Ego vehicle | spawn point 250 (Tesla Model 3) |
| Trap vehicles | spawn point 1 and/or 147, in the ego's lane, held at a constant slow speed |
| Route | ~170 m, from the roundabout to just before the T-junction on the far right |
| Episode ends | collision, off-road, route complete, or step limit |

<p align="center">
  <img src="docs/figures/town03_spawn_points.png" width="95%" alt="Town03 spawn point indices along the corridor"><br>
  <em>(a) Spawn point indices along the corridor</em>
</p>
<p align="center">
  <img src="docs/figures/town03_route_birdseye.png" width="95%" alt="Bird's-eye view of the corridor"><br>
  <em>(b) The same corridor in CARLA</em>
</p>

All positions are measured in a **Frenet frame anchored at the ego spawn point**: `s` is along-track distance, `d` is lateral offset, and **+d is always the physical right** (for `e_y`, neighbour offsets, grid columns and the target lane offset). On this straight corridor the frame is exact. Curved roads would need per-vehicle `s/d` from map waypoints.

---

## Architecture

| Level | Rate | Input | Output | Network |
|---|---|---|---|---|
| High (lane decision) | 1 Hz (every 4 low-level steps) | occupancy grid 3×64×64 + 6 scalars | left / keep / right (invalid lanes masked) | two-stream CNN + MLP |
| Low (reference tracking) | 4 Hz | 4 scalars `(e_y, e_ψ, v, κ)` | 5 steering × 3 acceleration = 15 actions | MLP |

The high-level action is an **option** that lasts `k_high = 4` low-level steps. Its replay transitions are semi-Markov: one transition per option, with return $\sum_i \gamma^i r_i$ and a $\gamma^n$ bootstrap. A selected lane change moves the target lane, and the reference generator blends the centreline over 30 m. To the low level, a lane change is simply a moving reference.

The low level sees **reference-relative errors only**, like a classical tracking controller. It is never given the grid or the target-lane one-hot, so it cannot learn a fixed lane preference from absolute position.

**High-level Q-network.** The grid stream (3 × [conv 3×3, stride 2, padding 1, ReLU], 16/32/64 channels → 4096 features) and the scalar stream are each projected to 128 features with LayerNorm and ReLU, then concatenated and passed through two 256-unit layers. Projecting both streams to the same width keeps the 4096 grid features from swamping the 6 scalars.

<p align="center"><img src="docs/figures/high_level_qnet.png" width="90%" alt="High-level Q-network"></p>

**Low-level Q-network.** 4 → 256 → 256 → 15 (ReLU).

<p align="center"><img src="docs/figures/low_level_qnet.png" width="75%" alt="Low-level Q-network"></p>

---

## Observation and action spaces

**High level**
- **Occupancy grid** (3 × 64 × 64, ego-centred, rows = `s`, columns = `d`):
  - ch 0: occupancy from the LiDAR point cloud (ground-filtered, binned, thresholded)
  - ch 1, ch 2: relative longitudinal and lateral velocity from radar Doppler, projected under a purely radial assumption
- **Scalars:** `e_y, e_ψ, v, κ` (normalised) + one-hot of the target lane

**Low level:** `e_y, e_ψ, v, κ`, normalised to roughly unit range.

`e_y` is the cross-track error to the current (blended) reference centreline. `e_ψ` is the heading error to the reference path, not to the road. Because of that, the heading term damps oscillation without fighting the heading a lane change needs. `κ = 0` on this corridor.

**Low-level actions** (all 15 combinations):

$$\theta \in \lbrace -0.1257,\ -0.0628,\ 0,\ 0.0628,\ 0.1257\rbrace \ \text{rad}\ \ (\pm\pi/25,\ \pm\pi/50), \qquad a \in \lbrace -1,\ 0,\ +1\rbrace \ \text{m/s}^2$$

Steering is normalised by `max_steer_rad`. The acceleration command maps linearly to throttle or brake through `throttle_gain` / `brake_gain`.

**High-level actions:** left / keep / right. A mask removes lane changes toward a lane that does not exist or does not run in the ego's direction.

---

## Reference path

A lane change commanded at arc length $s_0$ blends the reference over a window $L_{lc}$ = 30 m:

$$f = \mathrm{clip}\negthinspace \left(\frac{s - s_0}{L_{lc}},\ 0,\ 1\right)$$

$$d_{ref}(s) = w\left[o_{from} + (o_{to} - o_{from})\thinspace \tfrac{1}{2}\big(1 - \cos \pi f\big)\right]$$

$$\psi_{ref}(s) = \arctan\negthinspace \left[(o_{to} - o_{from})\thinspace \frac{w\pi}{2L_{lc}}\thinspace \sin \pi f\right]$$

Here $w$ is the lane width, and $o_{from}$, $o_{to}$ are the start and target lane offsets. The cosine profile starts and ends with zero reference heading, so the reference has no kink. A new command in the middle of a blend starts from the reference's current position, so it does not jump.

---

## Reward

Total reward for low-level step $t$:

$$r_t = \lambda\Big[w_v r_v + w_y r_y + w_\psi r_\psi + w_\theta r_\theta + \beta\thinspace  w_p r_p - c_{tp}\Big] + k_p\thinspace \Delta s - \lambda c_t + \big(\gamma_s \Phi_{t+1} - \Phi_t\big) - c_{lc}\mathbb{1}_{lc} + R_{ov}\mathbb{1}_{ov} + R_{rt}\mathbb{1}_{rt}$$

On a collision or off-road termination, the bracketed term is replaced by the terminal penalty.

**Dense terms**

| Term | Definition | Parameters |
|---|---|---|
| Speed tracking | $r_v = \max\negthinspace \left(1 - \frac{\lvert v - v^\ast\rvert}{v^\ast},\ -1\right)$ | $v^\ast = 15$ m/s, $w_v = 1.5$ |
| Lateral tracking | $r_y = e^{-k_y e_y^2}\cdot\min\negthinspace \left(1, \frac{v}{v^\ast}\right)$ | $k_y = 1.5$, $w_y = 3.0$ |
| Heading alignment | $r_\psi = -k_\psi \lvert e_\psi \rvert$ | $k_\psi = 1.0$, $w_\psi = 1.0$ |
| Steering effort | $r_\theta = -\lvert\sin\theta\rvert$ | $w_\theta = 0.1$ |
| Proximity (phase 2) | $r_p = -\left(1 - \frac{TTC}{4}\right)$ if $TTC < 4$ s, else $0$ | $w_p = 3.0$ |
| Time penalty | constant per step | $c_{tp} = 0.025$ |

TTC is measured bumper to bumper, to the vehicle ahead in the same lane. The $\min(1, v/v^\ast)$ factor on $r_y$ means a stationary car earns no lateral reward.

**Scaling and phase terms**
- $\lambda = f_{ref} / f_{low}$ normalises the per-step terms to the decision rate (4 Hz), so changing the rate does not silently re-weight them against the bonuses.
- $\beta = \min(1, \text{episode}/100)$ in phase 2 and $0$ in phase 1. It fades the proximity term in.

**Episode-shaping terms**

| Term | Meaning | Value |
|---|---|---|
| $k_p\thinspace \Delta s$ | progress, per metre advanced along the route | $k_p = 1.0$ |
| $\lambda c_t$ | time cost per step | $c_t = 1.0$ |
| $\gamma_s\Phi_{t+1} - \Phi_t$ | potential-based lateral shaping, $\Phi = -c\lvert e_y\rvert$ | $c = 2.0$, $\gamma_s = 0.995$ |

**Event terms (phase 2)**

| Term | Meaning | Value |
|---|---|---|
| $c_{lc}\mathbb{1}_{lc}$ | cost per applied lane change | 5 |
| $R_{ov}\mathbb{1}_{ov}$ | one-shot full-overtake bonus, paid when the ego is back in its original lane with every trap car passed and at least 10 m of rear gap | 50 |
| $R_{rt}\mathbb{1}_{rt}$ | route-complete bonus (ends the episode) | 150 |

**Terminals** (end the episode)

| Event | Reward |
|---|---|
| Collision with any actor | −100 |
| Off-road: 6 consecutive steps off a Driving lane, or $\lvert e_y\rvert > 6$ m | −100 |

---

## Training

**Curriculum** (easier task first, then the full task):

| Phase | Episodes | Trains | Traffic | Setup |
|---|---|---|---|---|
| 1: lane keeping, speed tracking, lane changing | 300 | low level | none | A scripted high level switches lanes after a random 10–30 m, then holds each lane for 40–70 m. 30% of episodes switch at s = 0. 50% start with the ego shifted off the lane centre. |
| 2: overtaking | 1500 | high level (low level frozen) | 2 trap cars | Trap speed drawn from 3–5 m/s each episode; each car's start shifted by up to ±6 m along the road. |

**Hyperparameters** (both levels use Double DQN with Adam)

| | Low level | High level |
|---|---|---|
| Discount γ | 0.995 | 0.995 |
| Learning rate | 5×10⁻⁴ | 5×10⁻⁴ |
| Batch size | 64 | 64 |
| Gradient clip (norm) | 10 | 10 |
| Target update | soft, τ = 0.005 | soft, τ = 0.005 |
| Replay buffer | 100k steps | 50k decisions |
| Warm-up | 1k steps | 256 decisions |
| Exploration | ε-greedy, ε₀ = 0.5 | ε-greedy over valid actions, ε₀ = 0.5 |

Timeouts are stored as non-terminal transitions (Pardo et al., 2018).

**Checkpoint selection.** Every 25 episodes the policy is run greedily and the best-scoring weights are kept. In phase 2 the evaluation uses 10 fixed scenarios (trap speeds spread over 3–5 m/s, seeded gaps) and the score is:

$$\text{score} = \text{safe}\cdot\Big(0.3\thinspace \text{complete} + 0.4\thinspace \text{overtake} + 0.15\thinspace e^{-\overline{\lvert e_y\rvert}/0.5} + 0.15\thinspace \text{speed}\Big)$$

`safe` is the fraction of episodes without a collision or off-road, and `speed` = mean of $\exp(-((\bar v - v^\ast)/v^\ast)^2)$. Because `safe` multiplies the whole score, a policy that crashes in evaluation is never selected. Phase 1 uses the same form without the overtake term.

### Test hardware and training time

The prototype was trained and tested on a single desktop, with the CARLA server and PyTorch training sharing the same GPU:

| Component | |
|---|---|
| CPU | AMD Ryzen 7 3700X |
| RAM | 32 GB DDR4 |
| GPU | NVIDIA GeForce RTX 5070 Ti, 16 GB |
| Software | CARLA 0.9.16, Python 3.12, PyTorch (CUDA) |

| Run | Episodes | Wall-clock time |
|---|---|---|
| Phase 1 + phase 2 | 300 + 1500 | roughly 5–8 hours in total |

The time is an approximate figure, not a precise log, and includes the periodic greedy evaluations. Most of it is spent stepping CARLA in synchronous mode (5 physics ticks per decision, plus LiDAR and radar rendering), not updating the networks. `train.py` prints the wall-clock time of each phase when it finishes.

---

<a id="result"></a>
## Result

With the configuration above, the agent completes a **full overtake** (pull out, pass both trap cars, return to the original lane) in **100%** of greedy evaluation episodes. It often returns to the lane with a poor TTC.

## Caveats

- The prototype was trained only to accomplish the lane changes. It is not optimised for other situations, and other metrics may be poor.
- 170 m on Town03 is slightly too short for overtaking; a town with a longer straight road would suit it better.
- Some episodes return to the original lane with a poor TTC.
- The low-level controller snakes slightly; the reward still needs tuning.
- Many reward terms were added to suppress unwanted behaviour, so some overlap (for example, progress and the route bonus).
- The dense reward is tied to its sampling rate. Changing the low- or high-level loop frequency requires re-scaling the rewards (λ covers only the per-step terms).

---

## Installation and usage

```bash
# Python 3.12 and a running CARLA 0.9.16 server
pip install -r requirements.txt
pip install <carla_root>/PythonAPI/carla/dist/carla-0.9.16-*.whl
```

All scripts are run from `src/` and read `../configs/`:

```bash
cd src

# train both phases (phase 2 loads checkpoints/low_best_p1.pt)
python train.py --config-dir ../configs
python train.py --config-dir ../configs --phase 1
python train.py --config-dir ../configs --phase 2 --no-early-stop

# greedy playback with behaviour metrics (watch in the CARLA spectator)
python play.py --phase 1 --episodes 10
python play.py --phase 2 --eval-set --episodes 10

# baselines and diagnostics
python play.py --phase 2 --scripted-high --traffic 2 --episodes 1                  # rule-based high level
python play.py --phase 2 --scripted-high --scripted-low --traffic 2 --episodes 1   # fully rule-based
python play.py --phase 2 --force-high left --traffic 0 --episodes 3               # constant option
python play.py --phase 2 --zero-grid --episodes 5                                 # hide the grid
```

Checkpoints are written to `src/checkpoints/`: `low_best_p1.pt` and `high_best_p2.pt` (best eval score), `*_final*.pt`, and periodic snapshots.

```
configs/
  env.yaml        simulator, decision rates, actions, reference, overtake geometry,
                  perception, grid, episode-shaping reward terms
  reward.yaml     dense reward terms, weights, terminals
  train.yaml      Double DQN, exploration, networks, curriculum, traffic, eval
src/
  carla_env.py    environment: spawning, Frenet state, reference blend, reward assembly
  reward.py       dense reward and terminals
  observation.py  ground-truth grid and scalar observations
  perception.py   LiDAR + radar occupancy grid
  frenet.py       Frenet helpers
  networks.py     two-stream and scalar Q-networks
  agent.py        Double DQN agent, replay buffer, masked epsilon-greedy
  train.py        two-phase curriculum training and checkpoint selection
  play.py         greedy playback, metrics, scripted baselines
```

---

## Configuration options

The defaults above are the configuration this prototype was trained with. Alternatives that are still in the code and can be switched from the YAML files:

| Setting | Default | Alternatives |
|---|---|---|
| `env.perception.mode` | `lidar_radar` | `ground_truth`: grid rasterised from actor states (no sensors, faster) |
| `env.reference.blend_profile` | `cosine` | `linear`: constant slope, but the reference heading jumps at both ends of the blend |
| `env.decision.reward_ref_hz` | = `low_level_hz` | another rate: re-scales the per-step terms by λ |
| `env.lateral_shaping.c` | `2.0` | `0`: no potential-based shaping |
| `reward.speed.form` | `linear_tent` | `gaussian` (gradient vanishes far from v\*), `linear_capped` (no overspeed penalty) |
| `reward.lateral.speed_scale_mode` | `gate` | `interp` (pays a parked car the full lateral reward; not recommended) |
| `reward.proximity.mode` | `ttc` | `gap`: linear penalty under `gap_threshold` metres |
| `reward.proximity.distance` | `bumper` | `centre`: centre-to-centre distance (overstates TTC) |
| `reward.progress.enabled` | `false` | in-module progress term (would double-count the env-side progress) |
| `train.network.fusion_dim` | `128` | `0`: raw concatenation of the LayerNorm'd streams |
| `train.network.low_level_inputs` | `scalars` | `two_stream`: low level also sees the grid and one-hot |
| `train.exploration.high_hold_max` | `1` | `> 1`: temporally-extended ε-greedy, holding an exploratory option for up to N decisions (Dabney et al., 2021) |
| `train.curriculum.low_level_finetune_lr` | `0` (frozen) | `> 0`: fine-tune the low level in phase 2 |
| `train.traffic.randomize` | `true` | `false`: fixed trap speed `slow_vehicle_speed`, no gap jitter |
| `train.eval.early_stop` | `false` | `true`, with `patience` evaluations |

---

<a id="inspiration"></a>
## Inspiration and references

The system combines ideas from the following works. Each is adapted, not reproduced:

| Part of the system | Inspired by |
|---|---|
| High level: Frenet occupancy grid as input, two-stream (grid + ego state) network | Wang et al. (2020) |
| High level: LiDAR + radar fusion for perception, option-based (semi-Markov) high-level decisions | Lodhi et al. (2026) |
| Low level: value-based hierarchy with Double DQN, tracking reward | Zhang et al. (2026) |
| Low level: curriculum (easier task first), heading-alignment term | Kaushik et al. (2018) |

Other methods used:
- CARLA simulator (Dosovitskiy et al., 2017)
- Double DQN (van Hasselt et al., 2016)
- Potential-based reward shaping (Ng et al., 1999)
- Time limits as non-terminal transitions (Pardo et al., 2018)
- State abstraction per hierarchy level (Dietterich, 2000)
- Temporally-extended ε-greedy, optional (Dabney et al., 2021)

**References**

- Dabney, W., Ostrovski, G., and Barreto, A. (2021). Temporally-extended ε-greedy exploration. *International Conference on Learning Representations (ICLR)*.
- Dietterich, T. G. (2000). Hierarchical reinforcement learning with the MAXQ value function decomposition. *Journal of Artificial Intelligence Research*, 13, 227–303.
- Dosovitskiy, A., Ros, G., Codevilla, F., López, A., and Koltun, V. (2017). CARLA: An open urban driving simulator. *Proceedings of the 1st Annual Conference on Robot Learning (CoRL)*, PMLR 78, 1–16.
- Kaushik, M., Prasad, V., Krishna, K. M., and Ravindran, B. (2018). Overtaking maneuvers in simulated highway driving using deep reinforcement learning. *2018 IEEE Intelligent Vehicles Symposium (IV)*, 1885–1890. https://doi.org/10.1109/IVS.2018.8500718
- Lodhi, S. S., Kumar, N., and Pandey, P. K. (2026). Semi-Markov options enabled DDPG method for autonomous vehicle overtaking with LiDAR and RADAR fusion. *IEEE Transactions on Mobile Computing*, 25(3), 3247–3260. https://doi.org/10.1109/TMC.2025.3615629
- Ng, A. Y., Harada, D., and Russell, S. (1999). Policy invariance under reward transformations: Theory and application to reward shaping. *Proceedings of the 16th International Conference on Machine Learning (ICML)*, 278–287.
- Pardo, F., Tavakoli, A., Levdik, V., and Kormushev, P. (2018). Time limits in reinforcement learning. *Proceedings of the 35th International Conference on Machine Learning (ICML)*, PMLR 80, 4045–4054.
- van Hasselt, H., Guez, A., and Silver, D. (2016). Deep reinforcement learning with double Q-learning. *Proceedings of the AAAI Conference on Artificial Intelligence*, 30(1).
- Wang, J., Wang, Y., Zhang, D., Yang, Y., and Xiong, R. (2020). Learning hierarchical behavior and motion planning for autonomous driving. *2020 IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS)*, 2235–2242. https://doi.org/10.1109/IROS45743.2020.9341647
- Zhang, Z., Yurtsever, E., and Redmill, K. A. (2026). Extensive exploration in highway overtaking scenarios using hierarchical reinforcement learning. *IEEE Access*, 14, 123965–123978. (Preprint: arXiv:2501.14992)

---

## Citation

If this code helps you, a cite would be appreciated ❤️:

```bibtex
@software{naufal2026hrlovertaking,
  author       = {Naufal},
  title        = {Hierarchical Double {DQN} Overtaking in {CARLA} 0.9.16: A Working Prototype},
  year         = {2026},
  publisher    = {GitHub},
  url          = {https://github.com/NaufalM479/Hierarchical-Double-DQN-Overtaking-in-CARLA-0.9.16},
  note         = {Prototype developed during undergraduate thesis work, Universitas Gadjah Mada}
}
```

GitHub also shows a **Cite this repository** button generated from [`CITATION.cff`](CITATION.cff).

## License

Released under the [MIT License](LICENSE). You are free to use, modify and distribute it.