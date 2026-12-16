"""Minimal loader for pretrained TD-MPC2 single-task DMControl agents (policy prior only).

Checkpoints: https://huggingface.co/nicklashansen/tdmpc2 (MIT), 5M-parameter state-based models.
Only the state encoder and the policy head are rebuilt here (no tensordict / hydra dependency):
    z = SimNorm(enc(obs));  a = tanh(mean(pi(z)))
The agents were trained with action repeat 2 and actions in [-1, 1].
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CKPT_DIR = Path(__file__).resolve().parents[2] / "third_party" / "tdmpc2_ckpt"

# behaviour variants per dataset domain (task name in the TD-MPC2 release)
AGENTS = {
    "pendulum": ["pendulum-swingup", "pendulum-spin"],
    "cartpole": ["cartpole-swingup", "cartpole-swingup-sparse"],
    "acrobot": ["acrobot-swingup"],
    "reacher": ["reacher-easy"],
    "cheetah": ["cheetah-run", "cheetah-run-backwards", "cheetah-run-front"],
    "walker": ["walker-walk", "walker-run", "walker-stand", "walker-walk-backwards", "walker-run-backwards"],
    "quadruped": ["quadruped-walk", "quadruped-run"],
}


class _NormedLinear(nn.Linear):
    def __init__(self, i, o, act=None):
        super().__init__(i, o)
        self.ln = nn.LayerNorm(o)
        self.act = act

    def forward(self, x):
        x = self.ln(super().forward(x))
        return self.act(x) if self.act is not None else F.mish(x)


class _SimNorm(nn.Module):
    def __init__(self, dim=8):
        super().__init__()
        self.dim = dim

    def forward(self, x):
        s = x.shape
        return F.softmax(x.view(*s[:-1], -1, self.dim), -1).view(s)


# older checkpoints store each layer as separate Linear / LayerNorm / activation modules
_OLD_ENC = {"1": "0", "2": "0.ln", "4": "1", "5": "1.ln"}
_OLD_PI = {"0": "0", "1": "0.ln", "3": "1", "4": "1.ln", "6": "2"}


def _convert_old_keys(sd: dict) -> dict:
    if "_encoder.state.0.weight" in sd:
        return sd
    out = {}
    for k, v in sd.items():
        for pre, mp in (("_encoder.state.", _OLD_ENC), ("_pi.", _OLD_PI)):
            if k.startswith(pre):
                idx, rest = k[len(pre):].split(".", 1)
                if idx in mp:
                    out[f"{pre}{mp[idx]}.{rest}"] = v
    return out


class TDMPC2Policy(nn.Module):
    def __init__(self, path: str | Path):
        super().__init__()
        sd = _convert_old_keys(torch.load(path, map_location="cpu", weights_only=True)["model"])
        obs_dim = sd["_encoder.state.0.weight"].shape[1]
        enc_dim = sd["_encoder.state.0.weight"].shape[0]
        lat = sd["_encoder.state.1.weight"].shape[0]
        mlp = sd["_pi.0.weight"].shape[0]
        self.act_dim = sd["_pi.2.weight"].shape[0] // 2
        self.obs_dim = obs_dim
        self.enc = nn.Sequential(_NormedLinear(obs_dim, enc_dim), _NormedLinear(enc_dim, lat, act=_SimNorm()))
        self.pi = nn.Sequential(_NormedLinear(lat, mlp), _NormedLinear(mlp, mlp), nn.Linear(mlp, 2 * self.act_dim))
        own = {}
        for k, v in sd.items():
            if k.startswith("_encoder.state."):
                own["enc." + k[len("_encoder.state."):]] = v
            elif k.startswith("_pi."):
                own["pi." + k[len("_pi."):]] = v
        self.load_state_dict(own, strict=True)
        self.eval()

    @torch.no_grad()
    def act(self, obs: np.ndarray) -> np.ndarray:
        x = torch.as_tensor(obs, dtype=torch.float32).view(1, -1)
        mean = self.pi(self.enc(x))[..., : self.act_dim]
        return torch.tanh(mean)[0].numpy()


def flat_obs(time_step_obs) -> np.ndarray:
    return np.concatenate([np.asarray(v, np.float32).ravel() for v in time_step_obs.values()])


def load_agents(domain: str) -> list[tuple[str, TDMPC2Policy]]:
    out = []
    for task in AGENTS[domain]:
        for s in (1, 2, 3):
            p = CKPT_DIR / f"{task}-{s}.pt"
            # skip checkpoints in an undocumented older layer layout (not loadable by the official code either)
            if p.exists() and "_encoder.state.0.weight" in torch.load(p, map_location="cpu", weights_only=True)["model"]:
                out.append((f"{task}-{s}", TDMPC2Policy(p)))
    return out
