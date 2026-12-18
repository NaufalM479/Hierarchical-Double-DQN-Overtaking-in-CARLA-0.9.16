"""
Q-networks for the two levels of the hierarchy.

  LOW LEVEL (reference tracker)      ScalarQNet
      (e_y, e_psi, v, kappa) -> MLP -> Q(steer x accel)
      The tracker sees reference-relative errors only, like a classical
      tracking controller. Inputs that encode ABSOLUTE lateral position
      (the kerb in the grid, or the target-lane one-hot together with e_y)
      would let it learn a fixed lane preference instead of tracking.
      Giving each level only the inputs its subtask needs is standard state
      abstraction in hierarchical RL (Dietterich, 2000).

  HIGH LEVEL (lane decision)         TwoStreamQNet
      grid (3xNxN) -> CNN -> flatten -> Linear(F) -> LayerNorm -> ReLU --+
                                                                         +-> concat(2F) -> MLP -> Q(left, keep, right)
      scalars (D)  -> Linear(F) -> LayerNorm -> ReLU --------------------+

Why the per-stream projection (network.fusion_dim > 0): the flattened CNN
output is 64 x 8 x 8 = 4096 features against ~6 scalars. A raw
concatenation lets the grid dominate the first fused layer by roughly
660:1 at initialisation, because LayerNorm equalises features, not
streams. Projecting both streams to the same width F before concatenating
puts them on equal footing. fusion_dim = 0 selects the raw-concat variant.
"""

from __future__ import annotations
from typing import List
import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden: List[int], out_dim: int) -> nn.Sequential:
    layers, prev = [], in_dim
    for h in hidden:
        layers += [nn.Linear(prev, h), nn.ReLU()]
        prev = h
    layers += [nn.Linear(prev, out_dim)]
    return nn.Sequential(*layers)


class ScalarQNet(nn.Module):
    """Scalar-only Q-network for the low level. Inputs are pre-scaled to
    ~unit range by the env, so no normalisation layer is applied."""

    def __init__(self, scalar_dim: int, n_actions: int, mlp_hidden: List[int]):
        super().__init__()
        self.mlp = _mlp(scalar_dim, mlp_hidden, n_actions)

    def forward(self, scalars: torch.Tensor) -> torch.Tensor:
        return self.mlp(scalars)


class TwoStreamQNet(nn.Module):
    def __init__(self, grid_shape, scalar_dim: int, n_actions: int,
                 cnn_channels: List[int], cnn_kernel: int,
                 mlp_hidden: List[int],
                 scalar_layernorm: bool = True,
                 cnn_layernorm: bool = True,
                 fusion_dim: int = 0):
        super().__init__()
        c_in, N, _ = grid_shape

        # --- CNN over the Frenet grid (stride 2, "same" padding) ---
        conv, prev = [], c_in
        for ch in cnn_channels:
            conv += [nn.Conv2d(prev, ch, cnn_kernel, stride=2, padding=cnn_kernel // 2),
                     nn.ReLU()]
            prev = ch
        self.conv = nn.Sequential(*conv)

        with torch.no_grad():
            flat_dim = self.conv(torch.zeros(1, c_in, N, N)).flatten(1).shape[1]
        self.flat_dim = flat_dim
        self.fusion_dim = int(fusion_dim)

        if self.fusion_dim > 0:
            F = self.fusion_dim
            self.grid_proj = nn.Sequential(nn.Linear(flat_dim, F), nn.LayerNorm(F), nn.ReLU())
            self.scal_proj = nn.Sequential(nn.Linear(scalar_dim, F), nn.LayerNorm(F), nn.ReLU())
            trunk_in = 2 * F
        else:
            # raw concatenation of the LayerNorm'd streams
            self.cnn_norm = nn.LayerNorm(flat_dim) if cnn_layernorm else nn.Identity()
            self.scalar_norm = nn.LayerNorm(scalar_dim) if scalar_layernorm else nn.Identity()
            trunk_in = flat_dim + scalar_dim

        self.mlp = _mlp(trunk_in, mlp_hidden, n_actions)

    def forward(self, grid: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        f_grid = self.conv(grid).flatten(1)
        if self.fusion_dim > 0:
            x = torch.cat([self.grid_proj(f_grid), self.scal_proj(scalars)], dim=1)
        else:
            x = torch.cat([self.cnn_norm(f_grid), self.scalar_norm(scalars)], dim=1)
        return self.mlp(x)
