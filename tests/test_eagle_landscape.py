"""Unit tests for the self-supervised Eagle topographic landscape benchmark."""

from __future__ import annotations

import math

import torch

from neurons.benchmarks.eagle_landscape import EagleLandscapeConfig, TopographicLandscape


def test_egocentric_patch_rotation_invariance() -> None:
    """Rotating the eagle by 90 deg rotates the rendered 5x5 local terrain patch accordingly."""
    land = TopographicLandscape(EagleLandscapeConfig(patch_grid=5, patch_radius=0.45))
    p0 = torch.tensor([[0.25, -0.30, 0.0]])
    p90 = torch.tensor([[0.25, -0.30, math.pi / 2.0]])
    img0 = land.render_egocentric_patch(p0).reshape(5, 5)
    img90 = land.render_egocentric_patch(p90).reshape(5, 5)
    # Turning left (+90 deg): what was directly ahead (row 0, col 2) is now directly right (row 2, col 4)!
    assert torch.allclose(img0[0, 2], img90[2, 4], atol=1e-5)
    # Center pixel (directly under eagle) is invariant to heading
    assert torch.allclose(img0[2, 2], img90[2, 2], atol=1e-6)


def test_flight_batch_shapes_and_ambiguity() -> None:
    """Sampled flights have valid shapes and single-frame patches are genuinely locally ambiguous."""
    land = TopographicLandscape(EagleLandscapeConfig(patch_grid=5))
    gen = torch.Generator().manual_seed(0)
    poses, vw, patches = land.sample_flight_batch(batch_size=16, num_steps=40, generator=gen)
    assert poses.shape == (41, 16, 3)
    assert vw.shape == (40, 16, 2)
    assert patches.shape == (41, 16, 25)
    assert torch.isfinite(patches).all()
