"""Self-Supervised Eagle Landscape Benchmark: egocentric terrain vision + [v_fwd, omega] (ZERO GPS!)."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
import torch
from torch import Tensor

from neurons.benchmarks.path_integration import PathIntConfig, sample_foraging_batch


@dataclass
class EagleLandscapeConfig:
    """2D mountain-valley terrain and egocentric visual patch sensor for the soaring Eagle."""

    arena_half: float = 1.6
    dt: float = 0.05
    patch_grid: int = 5          # P x P egocentric terrain samples around the eagle
    patch_radius: float = 0.48   # half-width of the eagle's local field of view (m)
    num_hills: int = 18          # localized peaks & basins so local views are rich yet ambiguous
    num_channels: int = 1        # 1 = elevation only; 2 = elevation + independent biome/color field
    landscape_seed: int = 1234


class TopographicLandscape:
    """Smooth, locally ambiguous 2D topographic heightmap `h(x, y)` (zero global linear tilt!).

    Built from a fixed seed of localized Gaussian mountains/valleys + medium-frequency ripples,
    then centered and scaled to roughly [-1, +1] so a single rotated local view cannot
    trivially reveal global `(x, y, theta)` linearly — forcing true spatial self-localization
    and path integration to predict future terrain patches accurately.
    """

    def __init__(self, cfg: EagleLandscapeConfig | None = None) -> None:
        self.cfg = cfg or EagleLandscapeConfig()
        L = self.cfg.arena_half * 1.15

        self.centers_list: list[Tensor] = []
        self.amps_list: list[Tensor] = []
        self.sigmas_list: list[Tensor] = []
        self.phase_list: list[tuple[float, float]] = []
        for ch in range(self.cfg.num_channels):
            gen = torch.Generator().manual_seed(self.cfg.landscape_seed + 97 * ch)
            c_ch = (torch.rand(self.cfg.num_hills, 2, generator=gen) * 2.0 - 1.0) * L
            signs = torch.where(torch.rand(self.cfg.num_hills, generator=gen) > 0.45, 1.0, -1.0)
            a_ch = signs * (0.55 + 0.65 * torch.rand(self.cfg.num_hills, generator=gen))
            s_ch = 0.28 + 0.26 * torch.rand(self.cfg.num_hills, generator=gen)
            self.centers_list.append(c_ch)
            self.amps_list.append(a_ch)
            self.sigmas_list.append(s_ch)
            self.phase_list.append((0.4 + 1.3 * ch, -0.3 + 1.7 * ch))

        # Keep backward-compatible attributes for channel 0
        self.centers = self.centers_list[0]
        self.amps = self.amps_list[0]
        self.sigmas = self.sigmas_list[0]

        # Precompute local egocentric patch grid offsets (P*P, 2): [fwd, right]
        g = torch.linspace(-self.cfg.patch_radius, self.cfg.patch_radius, self.cfg.patch_grid)
        # row = forward (top=+r to bottom=-r), col = right (-r to +r)
        gf, gr = torch.meshgrid(g.flip(0), g, indexing="ij")
        self.local_offsets = torch.stack([gf.reshape(-1), gr.reshape(-1)], dim=-1)  # (P^2, 2)

        # Compute per-channel normalization stats on a dense grid so each channel has mean ~0, std ~1
        xs = torch.linspace(-self.cfg.arena_half, self.cfg.arena_half, 64)
        gx, gy = torch.meshgrid(xs, xs, indexing="ij")
        pts = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)
        self.mean_vals: list[float] = []
        self.std_vals: list[float] = []
        for ch in range(self.cfg.num_channels):
            raw = self._eval_raw_ch(pts, ch)
            self.mean_vals.append(float(raw.mean().item()))
            self.std_vals.append(float(raw.std().item()) + 1e-6)
        self.mean_val = self.mean_vals[0]
        self.std_val = self.std_vals[0]

    def _eval_raw_ch(self, xy: Tensor, ch: int) -> Tensor:
        """Evaluate unnormalized terrain channel `ch` at `xy` of shape `(..., 2)`."""
        centers = self.centers_list[ch].to(device=xy.device, dtype=xy.dtype)
        amps = self.amps_list[ch].to(device=xy.device, dtype=xy.dtype)
        sigmas = self.sigmas_list[ch].to(device=xy.device, dtype=xy.dtype)
        p1, p2 = self.phase_list[ch]

        diff = xy.unsqueeze(-2) - centers
        d2 = (diff * diff).sum(dim=-1)
        gauss = (amps * torch.exp(-0.5 * d2 / (sigmas * sigmas))).sum(dim=-1)
        x, y = xy[..., 0], xy[..., 1]
        ripples = 0.28 * torch.sin(2.6 * x + p1) * torch.cos(2.6 * y + p2) + 0.16 * torch.cos(3.7 * (x - y) + p1)
        return gauss + ripples

    def elevation(self, xy: Tensor, ch: int = 0) -> Tensor:
        """Normalized terrain channel `ch` (mean ~0, std ~1) at `xy` shape `(..., 2)`."""
        return (self._eval_raw_ch(xy, ch) - self.mean_vals[ch]) / self.std_vals[ch]

    def render_egocentric_patch(self, poses: Tensor) -> Tensor:
        """Render rotated `C x P x P` local landscape patches in the eagle's heading frame.

        Args:
            poses: `(..., 3)` containing `[x, y, theta]`
        Returns:
            patches: `(..., C*P*P)` normalized local terrain values (ZERO GPS, ZERO heading labels!)
        """
        offs = self.local_offsets.to(device=poses.device, dtype=poses.dtype)  # (N_p, 2): [fwd, right]
        px = poses[..., 0:1]
        py = poses[..., 1:2]
        th = poses[..., 2:3]
        c = torch.cos(th)
        s = torch.sin(th)

        fwd = offs[:, 0]
        rgt = offs[:, 1]
        wx = px + fwd * c + rgt * s
        wy = py + fwd * s - rgt * c
        pts = torch.stack([wx, wy], dim=-1)  # (..., N_p, 2)
        if self.cfg.num_channels == 1:
            return self.elevation(pts, 0)
        return torch.cat([self.elevation(pts, ch) for ch in range(self.cfg.num_channels)], dim=-1)

    def sample_flight_batch(
        self,
        batch_size: int,
        num_steps: int,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Sample smooth soaring Eagle trajectories, egocentric `[v, omega]`, and `P^2` terrain patches."""
        pi_cfg = PathIntConfig(
            arena_half=self.cfg.arena_half,
            dt=self.cfg.dt,
            v_min=0.35,
            v_max=1.05,
            omega_std=1.6,
            omega_max=2.6,
        )
        poses, vw = sample_foraging_batch(batch_size, num_steps, cfg=pi_cfg, generator=generator)
        patches = self.render_egocentric_patch(poses)  # (T+1, B, P^2)
        return poses, vw, patches

    def grid_map(self, res: int = 120) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(xs, ys, H[y, x])` dense elevation grid for plotting & video rendering."""
        lim = self.cfg.arena_half * 1.15
        xs = np.linspace(-lim, lim, res, dtype=np.float32)
        ys = np.linspace(-lim, lim, res, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys, indexing="xy")
        pts = torch.tensor(np.stack([gx, gy], axis=-1), dtype=torch.float32)
        with torch.no_grad():
            h = self.elevation(pts).numpy()
        return xs, ys, h
