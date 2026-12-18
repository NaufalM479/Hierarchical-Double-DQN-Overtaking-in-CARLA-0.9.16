"""
Double DQN agent (van Hasselt et al., 2016). One instance per hierarchy
level, following the value-based hierarchy of Zhang et al. (2026):

  * high level -> 3 actions (left / keep / right), TWO-STREAM input
                  (grid + scalars): decides lanes from perception.
  * low level  -> len(steer_set) x len(accel_set) actions, SCALAR-ONLY input
                  (obs["low"] = e_y, e_psi, v, kappa): tracks the reference.

`inputs` selects the network and which observation keys are read/stored:
  "two_stream" -> TwoStreamQNet(obs["grid"], obs[scalar_key])
  "scalars"    -> ScalarQNet(obs[scalar_key])      (no grid stored at all)

The replay buffer stores only what the network reads, so a scalar-only agent
does not keep two 3x64x64 grids per transition (~98 KB each, ~10 GB at 100k).

Exploration is epsilon-greedy over the VALID actions (an optional mask), with
a linear schedule that can be reset at the curriculum phase boundary.
"""

from __future__ import annotations
from collections import deque
import random
import numpy as np
import torch
import torch.nn.functional as F

from networks import TwoStreamQNet, ScalarQNet


class ReplayBuffer:
    """Stores (g, s, a, r, g2, s2, done, n, m2).

      g / g2 : grids, or None for scalar-only agents. Stored as float16 to
               halve RAM (a 3x64x64 grid pair is ~98 KB in float32); cast
               back to float32 on sampling.
      n      : number of env steps the transition spans. The bootstrap uses
               gamma**n, so one class serves one-step (low level, n = 1) and
               option-level SMDP transitions (high level, n <= k_high).
      m2     : boolean mask of the actions valid in s2 (all True if unmasked).
               Used to restrict the Double DQN argmax to valid actions.
    """

    def __init__(self, capacity: int, use_grid: bool, n_actions: int):
        self.buf = deque(maxlen=capacity)
        self.use_grid = use_grid
        self.n_actions = n_actions

    def push(self, g, s, a, r, g2, s2, done, n=1, m2=None):
        if self.use_grid:
            g = np.asarray(g, dtype=np.float16)
            g2 = np.asarray(g2, dtype=np.float16)
        else:
            g = g2 = None
        if m2 is None:
            m2 = np.ones(self.n_actions, dtype=bool)
        self.buf.append((g, s, a, r, g2, s2, done, int(n), np.asarray(m2, dtype=bool)))

    def sample(self, batch_size: int):
        batch = random.sample(self.buf, batch_size)
        g, s, a, r, g2, s2, d, n, m2 = zip(*batch)
        g = np.stack(g).astype(np.float32) if self.use_grid else None
        g2 = np.stack(g2).astype(np.float32) if self.use_grid else None
        return (g, np.stack(s), np.array(a), np.array(r, np.float32),
                g2, np.stack(s2), np.array(d, np.float32),
                np.array(n, np.float32), np.stack(m2))

    def __len__(self):
        return len(self.buf)


class DoubleDQNAgent:
    def __init__(self, grid_shape, scalar_dim, n_actions, cfg, device="cuda",
                 inputs: str = "two_stream", scalar_key: str = "scalars",
                 eps_decay_steps: int | None = None,
                 replay_size: int | None = None,
                 min_replay: int | None = None,
                 hold_max: int = 1, noop_action: int | None = None):
        """eps_decay_steps / replay_size / min_replay override the shared
        train.yaml values per level. The high level acts once per option
        (every k_high env steps), so these are counted in DECISIONS.

        hold_max > 1 turns on temporally-extended epsilon-greedy (ez-greedy,
        Dabney, Ostrovski & Barreto, ICLR 2021): an exploratory action is
        HELD for z ~ U{1..hold_max} decisions instead of one. A held action
        that the mask forbids (e.g. LC_left once already in the left lane)
        becomes noop_action, so "hold Left" = change lane, then stay there.
        hold_max = 1 is exactly plain epsilon-greedy (same RNG calls)."""
        if inputs not in ("two_stream", "scalars"):
            raise ValueError(f"unknown agent inputs '{inputs}'")
        self.device = device
        self.n_actions = n_actions
        self.inputs = inputs
        self.use_grid = inputs == "two_stream"
        self.scalar_key = scalar_key
        net_cfg = cfg["network"]
        rl = cfg["rl"]

        def make_net():
            if self.use_grid:
                return TwoStreamQNet(
                    grid_shape, scalar_dim, n_actions,
                    net_cfg["cnn_channels"], net_cfg["cnn_kernel"],
                    net_cfg["mlp_hidden"],
                    net_cfg.get("scalar_layernorm", True),
                    net_cfg.get("cnn_layernorm", True),
                    fusion_dim=int(net_cfg.get("fusion_dim", 0)),
                ).to(device)
            return ScalarQNet(scalar_dim, n_actions,
                              net_cfg.get("low_mlp_hidden", net_cfg["mlp_hidden"])).to(device)

        self.online = make_net()
        self.target = make_net()
        self.target.load_state_dict(self.online.state_dict())
        self.opt = torch.optim.Adam(self.online.parameters(), lr=rl["lr"])

        self.gamma = float(rl["gamma"])
        self.tau = float(rl["target_tau"])
        self.batch_size = int(rl["batch_size"])
        self.min_replay = int(min_replay or rl["min_replay"])
        self.grad_clip = float(rl["grad_clip"])
        self.buffer = ReplayBuffer(int(replay_size or rl["replay_size"]),
                                   self.use_grid, n_actions)

        exp = cfg["exploration"]
        self.eps_start = float(exp["eps_start"])
        self.eps_end = float(exp["eps_end"])
        self.eps_decay = int(eps_decay_steps or exp["eps_decay_steps"])
        self._step = 0
        self.hold_max = max(1, int(hold_max))
        self.noop_action = noop_action
        self._hold_a, self._hold_left = None, 0

    # ---- network call (input-aware) --------------------------------
    def _q(self, net, g, s):
        return net(g, s) if self.use_grid else net(s)

    def _tensor(self, x):
        return None if x is None else torch.as_tensor(x, device=self.device)

    def _ftensor(self, x):
        return None if x is None else torch.as_tensor(
            np.asarray(x, dtype=np.float32), device=self.device)

    # ---- exploration ------------------------------------------------
    def reset_exploration(self):
        """Re-warm epsilon at a curriculum phase boundary."""
        self._step = 0
        self.reset_episode()

    def reset_episode(self):
        """Drop any held exploratory action (call at every episode start)."""
        self._hold_a, self._hold_left = None, 0

    def epsilon(self) -> float:
        frac = min(1.0, self._step / max(1, self.eps_decay))
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, obs: dict, greedy: bool = False, mask=None) -> int:
        """epsilon-greedy over the VALID actions only (mask: bool array, None =
        all valid). Invalid actions are never explored and never chosen."""
        self._step += 1
        valid = (np.arange(self.n_actions) if mask is None
                 else np.flatnonzero(np.asarray(mask, dtype=bool)))
        if not greedy:
            if self._hold_left > 0:                 # continue a held exploration
                self._hold_left -= 1
                if self._hold_a in valid:
                    return int(self._hold_a)
                if self.noop_action is not None and self.noop_action in valid:
                    return int(self.noop_action)
                self._hold_left = 0                 # nothing sensible to hold
            if random.random() < self.epsilon():
                a = int(random.choice(valid))
                if self.hold_max > 1:
                    self._hold_a = a
                    self._hold_left = random.randint(1, self.hold_max) - 1
                return a
        with torch.no_grad():
            s = self._ftensor(obs[self.scalar_key]).unsqueeze(0)
            g = self._ftensor(obs["grid"]).unsqueeze(0) if self.use_grid else None
            q = self._q(self.online, g, s).squeeze(0)
            if mask is not None:
                m = torch.as_tensor(np.asarray(mask, dtype=bool), device=self.device)
                q = q.masked_fill(~m, float("-inf"))
            return int(q.argmax().item())

    # ---- memory -----------------------------------------------------
    def remember(self, obs: dict, a: int, r: float, nobs: dict, done: bool,
                 n_steps: int = 1, next_mask=None):
        """Store a transition, reading only the keys this agent uses.
        n_steps > 1 for option-level (SMDP) transitions: r must then be the
        discounted in-option return  sum_i gamma^i r_i."""
        self.buffer.push(obs["grid"] if self.use_grid else None, obs[self.scalar_key],
                         a, r,
                         nobs["grid"] if self.use_grid else None, nobs[self.scalar_key],
                         done, n_steps, next_mask)

    # ---- learning ---------------------------------------------------
    def learn(self):
        if len(self.buffer) < self.min_replay:
            return None
        g, s, a, r, g2, s2, d, n, m2 = self.buffer.sample(self.batch_size)
        g, s, g2, s2 = (self._ftensor(g), self._ftensor(s),
                        self._ftensor(g2), self._ftensor(s2))
        a = torch.as_tensor(a, device=self.device).long().unsqueeze(1)
        r = torch.as_tensor(r, device=self.device).unsqueeze(1)
        d = torch.as_tensor(d, device=self.device).unsqueeze(1)
        n = torch.as_tensor(n, device=self.device).unsqueeze(1)
        m2 = torch.as_tensor(m2, device=self.device)

        q = self._q(self.online, g, s).gather(1, a)
        with torch.no_grad():
            # Double DQN: online picks the action (among VALID ones in s'),
            # target evaluates it. SMDP bootstrap: gamma^n for an n-step option.
            q_next_online = self._q(self.online, g2, s2).masked_fill(~m2, float("-inf"))
            next_a = q_next_online.argmax(dim=1, keepdim=True)
            next_q = self._q(self.target, g2, s2).gather(1, next_a)
            y = r + torch.pow(self.gamma, n) * (1.0 - d) * next_q
        loss = F.smooth_l1_loss(q, y)

        self.opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.online.parameters(), self.grad_clip)
        self.opt.step()

        # soft target update
        with torch.no_grad():
            for tp, op in zip(self.target.parameters(), self.online.parameters()):
                tp.data.mul_(1 - self.tau).add_(self.tau * op.data)
        return float(loss.item())

    def set_lr(self, lr: float):
        for g in self.opt.param_groups:
            g["lr"] = lr

    def freeze(self):
        for p in self.online.parameters():
            p.requires_grad = False

    # ---- checkpoint -------------------------------------------------
    def save(self, path):
        torch.save(self.online.state_dict(), path)

    def load(self, path):
        self.online.load_state_dict(torch.load(path, map_location=self.device))
        self.target.load_state_dict(self.online.state_dict())