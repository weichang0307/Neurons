"""Unit tests for 2D egocentric path-integration benchmark."""

from __future__ import annotations

import math

import numpy as np
import torch

from neurons.benchmarks.path_integration import (
    PathIntConfig,
    compute_path_integration_metrics,
    pose_to_obs,
    sample_foraging_batch,
    step_unicycle_rk4,
)


def test_unicycle_circle_exact_integration() -> None:
    """Constant `(v, omega)` traces an exact circle and returns to start after `2*pi/omega`."""
    pose = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    v = 1.0
    omega = math.pi / 2.0  # 1 full circle in 4.0s
    dt = 0.02
    vw = torch.tensor([[v, omega]], dtype=torch.float32)
    for _ in range(200):  # 200 * 0.02 = 4.0s
        pose = step_unicycle_rk4(pose, vw, dt)
    assert float(pose[0, :2].norm().item()) < 1e-4
    assert abs(float(torch.sin(pose[0, 2]).item())) < 1e-4


def test_foraging_batch_kinematic_consistency_and_metrics() -> None:
    """Generated egocentric `(v, omega)` reproduces poses exactly via RK4 and stays bounded."""
    cfg = PathIntConfig(arena_half=1.5, dt=0.05)
    gen = torch.Generator().manual_seed(7)
    poses, vw = sample_foraging_batch(batch_size=8, num_steps=80, cfg=cfg, generator=gen)
    assert poses.shape == (81, 8, 3)
    assert vw.shape == (80, 8, 2)
    assert float(poses[..., :2].abs().max().item()) < cfg.arena_half * 1.15

    # Exact open-loop replay from pose[0] using ONLY vw matches poses to 1e-5
    cur = poses[0].clone()
    for t in range(80):
        cur = step_unicycle_rk4(cur, vw[t], cfg.dt)
    assert torch.allclose(cur, poses[-1], atol=1e-5)

    obs = pose_to_obs(poses[1:], cfg)
    m = compute_path_integration_metrics(poses[1:].numpy(), obs.numpy(), cfg)
    assert m["mean_pos_err_m"] < 1e-5
    assert m["mean_heading_err_deg"] < 1e-3
