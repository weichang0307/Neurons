"""Model-predictive control with the benchmark world models (MPPI planning in observation space).

Pieces:
    RewardModel   r(o_t, a_t, o_{t+1}) -> reward collected while executing a_t; trained on the dataset,
                  shared by every world model so that only the dynamics differ between planners
    WMPlanner     keeps the world model's filtered state from real observations (assimilate / evolve)
                  and plans with MPPI by imagining candidate action sequences without observations
    run_episode   evaluates any controller in dm_control with per-episode hidden physics, drawn from
                  the same distribution as the training data (or the OOD one)
"""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from .datasets import DMC_SPECS, _dmc_draw
from .protocol import normalizer


# =====================================================================================
# reward model
# =====================================================================================

class RewardModel(nn.Module):
    def __init__(self, D: int, A: int, h: int = 256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * D + A, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, o0: Tensor, a: Tensor, o1: Tensor) -> Tensor:   # normalized inputs
        return self.net(torch.cat([o0, a, o1], -1)).squeeze(-1)


def train_reward_model(data: dict[str, Any], dev: torch.device, steps: int = 4000, seed: int = 0,
                       key: str = "reward") -> tuple[RewardModel, float]:
    torch.manual_seed(seed)
    nz = normalizer(data)

    def flat(split):
        o = ((split["obs"][:, :, 0] - nz["mu"]) / nz["sd"]).to(dev)
        a = ((split["act"] - nz["amu"]) / nz["asd"]).to(dev)
        r = split[key].to(dev)
        return o[:, :-1].reshape(-1, o.shape[-1]), a[:, :-1].reshape(-1, a.shape[-1]), o[:, 1:].reshape(-1, o.shape[-1]), r[:, :-1].reshape(-1)

    tr, te = flat(data["splits"]["train"]), flat(data["splits"]["test"])
    rm = RewardModel(tr[0].shape[-1], tr[1].shape[-1]).to(dev)
    opt = torch.optim.AdamW(rm.parameters(), lr=1e-3, weight_decay=1e-4)
    n = tr[0].shape[0]
    for it in range(steps):
        i = torch.randint(0, n, (1024,), device=dev)
        loss = ((rm(tr[0][i], tr[1][i], tr[2][i]) - tr[3][i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        p = rm(*te[:3])
        r2 = float(1 - ((p - te[3]) ** 2).mean() / te[3].var())
    return rm.eval(), r2


# =====================================================================================
# MPPI planner over a recurrent world model
# =====================================================================================

class WMPlanner:
    def __init__(self, model, rm: RewardModel, data: dict[str, Any], dev: torch.device, horizon: int = 25,
                 n_samples: int = 512, n_elites: int = 64, iters: int = 4, temperature: float = 0.5,
                 std_init: float = 1.0, std_min: float = 0.05, discount: float = 0.99, seed: int = 0):
        self.m, self.rm, self.dev = model.eval(), rm, dev
        self.nz = {k: v.to(dev) for k, v in normalizer(data).items()}
        self.dt = float(data["dt"])
        self.K, self.D, self.A = data["K"], data["D"], data["A"]
        self.H, self.N, self.E, self.iters = horizon, n_samples, n_elites, iters
        self.temp, self.std_init, self.std_min, self.gamma = temperature, std_init, std_min, discount
        self.g = torch.Generator(device=dev).manual_seed(seed)
        self.reset()

    def reset(self):
        self.st = self.m.init_state(1, self.dev)
        self.mean = torch.zeros(self.H, self.A, device=self.dev)
        self.o_last = None

    def _norm_obs(self, o):
        return (torch.as_tensor(o, dtype=torch.float32, device=self.dev).view(1, self.K, self.D) - self.nz["mu"]) / self.nz["sd"]

    @torch.no_grad()
    def observe(self, o: np.ndarray):
        on = self._norm_obs(o)
        self.st, _ = self.m.assimilate(self.st, on, torch.ones(1, self.K, device=self.dev))
        self.o_last = on

    @torch.no_grad()
    def commit(self, a: np.ndarray):
        an = (torch.as_tensor(a, dtype=torch.float32, device=self.dev).view(1, -1) - self.nz["amu"]) / self.nz["asd"]
        self.st, _ = self.m.evolve(self.st, an, self.dt)

    @torch.no_grad()
    def _returns(self, acts: Tensor) -> Tensor:              # acts (N, H, A) in [-1, 1]
        N = acts.shape[0]
        st = {k: v.expand(N, *v.shape[1:]).contiguous() for k, v in self.st.items()}
        an = (acts - self.nz["amu"]) / self.nz["asd"]
        o_prev = self.o_last.expand(N, -1, -1)
        blind_o = torch.zeros(N, self.K, self.D, device=self.dev)
        blind_v = torch.zeros(N, self.K, device=self.dev)
        R = torch.zeros(N, device=self.dev)
        for h in range(self.H):
            if h > 0:
                st, _ = self.m.assimilate(st, blind_o, blind_v)
            st, _ = self.m.evolve(st, an[:, h], self.dt)
            o_next = self.m.predict(st)
            R = R + (self.gamma ** h) * self.rm(o_prev.flatten(1), an[:, h], o_next.flatten(1))
            o_prev = o_next
        return R

    @torch.no_grad()
    def act(self) -> np.ndarray:
        mean = torch.cat([self.mean[1:], self.mean[-1:]])          # warm start: shift last plan
        std = torch.full_like(mean, self.std_init)
        for _ in range(self.iters):
            eps = torch.randn(self.N, self.H, self.A, device=self.dev, generator=self.g)
            acts = (mean + std * eps).clamp(-1, 1)
            acts[0] = mean.clamp(-1, 1)
            R = self._returns(acts)
            top = torch.topk(R, self.E).indices
            w = torch.softmax(self.temp * (R[top] - R[top].max()) / (R[top].std() + 1e-6), 0)
            el = acts[top]
            mean = (w[:, None, None] * el).sum(0)
            std = ((w[:, None, None] * (el - mean) ** 2).sum(0)).sqrt().clamp_min(self.std_min)
        self.mean = mean
        return mean[0].clamp(-1, 1).cpu().numpy()


# =====================================================================================
# environment loop with hidden physics
# =====================================================================================

def make_env(domain: str, seed: int, task: str | None = None):
    import warnings
    warnings.filterwarnings("ignore")
    from dm_control import suite

    S = DMC_SPECS[domain]
    env = suite.load(domain, task or S["task"], task_kwargs={"random": int(seed)})
    m = env.physics.model
    nom = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), damp=m.dof_damping.copy(),
               fric=m.geom_friction.copy(), grav=m.opt.gravity.copy())
    bodies = list(range(m.nbody)) if S["bodies"] == "all" else S["bodies"]
    joints = [(int(m.jnt_qposadr[j]), int(m.jnt_type[j])) for j in range(m.njnt)
              if m.id2name(j, "joint") not in S["excl"] and m.jnt_type[j] in (2, 3)]

    def set_params(p):
        m.opt.gravity[:] = nom["grav"] * (p[0] if S["grav"] else 1.0)
        base = nom["damp"] if S["damp"] is None else np.full_like(nom["damp"], S["damp"])
        m.dof_damping[:] = base * p[1]
        m.body_mass[:] = nom["mass"]
        m.body_inertia[:] = nom["inertia"]
        m.body_mass[bodies] = nom["mass"][bodies] * p[2]
        m.body_inertia[bodies] = nom["inertia"][bodies] * p[2]
        if S["fric"]:
            m.geom_friction[:, 0] = nom["fric"][:, 0] * p[3]

    def obs_now():
        q = env.physics.data.qpos
        o = []
        if S.get("free_root"):                       # torso height + orientation (x, y dropped: unbounded)
            adr = int(m.jnt_qposadr[0])
            o += [q[adr + 2]] + [float(v) for v in q[adr + 3:adr + 7]]
        for adr, jt in joints:
            o += [math.sin(q[adr]), math.cos(q[adr])] if jt == 3 else [q[adr]]
        return np.array(o, np.float32)

    return env, set_params, obs_now


def run_episode(domain: str, controller: Callable, seed: int, steps: int = 250, ood: bool = False,
                nominal: bool = False, render: int = 0, camera: int = 0, task: str | None = None,
                on_reward: Callable | None = None, vel: bool = False) -> dict[str, Any]:
    """controller(kind, payload): 'reset' / 'observe'(obs) / 'act'(time_step) -> action / 'commit'(action).
    on_reward(t, r), if given, is called after each control step's commit with that step's reward."""
    env, set_params, obs_now = make_env(domain, seed, task)
    rng = np.random.default_rng(10_000 + seed)
    S = DMC_SPECS[domain]
    p = _dmc_draw(rng, ood, S["fric"])
    if nominal:
        p = np.ones_like(p)
    set_params(p)
    ts = env.reset()
    controller("reset", None)
    R, rs, frames = 0.0, [], []
    for t in range(steps):
        if render:
            frames.append(env.physics.render(render, render, camera_id=camera))
        controller("observe", list(obs_now()) + (list(env.physics.data.qvel) if vel else []))
        a = controller("act", ts)
        r = 0.0
        for _ in range(S["rep"]):
            ts = env.step(a)
            r += ts.reward or 0.0
        controller("commit", a)
        if on_reward is not None:
            on_reward(t, r)
        R += r
        rs.append(r)
    return {"return": R, "rewards": rs, "phys": p.tolist(), "frames": frames}


# =====================================================================================
# online (test-time) world-model learning
# =====================================================================================

class OnlineLearner:
    """Keeps training the world model on the controller's own experience while it acts.

    Batches mix the experience collected so far (previous episodes + the current one) with the offline
    dataset (to avoid forgetting). Loss = the benchmark training loss on windows of L steps: C observed,
    B blind (weight 2.5), R re-lock, plus the model's own auxiliary loss.
    """

    def __init__(self, model, data: dict[str, Any], dev: torch.device, lr: float = 3e-4, bs: int = 64,
                 frac_online: float = 0.5, C: int = 16, B: int = 24, R: int = 8, seed: int = 0):
        self.m, self.dev, self.bs, self.frac = model, dev, bs, frac_online
        self.C, self.B, self.L = C, B, C + B + R
        self.nz = {k: v.to(dev) for k, v in normalizer(data).items()}
        self.dt = float(data["dt"])
        tr = data["splits"]["train"]
        self.off_o = ((tr["obs"] - self.nz["mu"].cpu()) / self.nz["sd"].cpu()).to(dev)
        self.off_a = ((tr["act"] - self.nz["amu"].cpu()) / self.nz["asd"].cpu()).to(dev)
        self.opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        self.episodes: list[tuple[Tensor, Tensor]] = []          # finished episodes (normalized)
        self.g = torch.Generator(device="cpu").manual_seed(seed)
        self.n_updates = 0

    def norm(self, obs: list, act: list) -> tuple[Tensor, Tensor]:
        o = torch.as_tensor(np.stack(obs), dtype=torch.float32, device=self.dev).view(len(obs), *self.off_o.shape[2:])
        a = torch.as_tensor(np.stack(act), dtype=torch.float32, device=self.dev)
        return (o - self.nz["mu"]) / self.nz["sd"], (a - self.nz["amu"]) / self.nz["asd"]

    def _windows(self, seqs: list[tuple[Tensor, Tensor]], n: int):
        seqs = [s for s in seqs if s[0].shape[0] >= self.L + 1]
        if not seqs or n == 0:
            return None
        lens = torch.tensor([s[0].shape[0] for s in seqs], dtype=torch.float32)
        idx = torch.multinomial(lens, n, replacement=True, generator=self.g)
        os_, as_ = [], []
        for i in idx.tolist():
            o, a = seqs[i]
            t0 = int(torch.randint(0, o.shape[0] - self.L, (1,), generator=self.g))
            os_.append(o[t0:t0 + self.L + 1])
            as_.append(a[t0:t0 + self.L + 1])
        return torch.stack(os_), torch.stack(as_)

    def update(self, current: tuple[Tensor, Tensor] | None, n_steps: int = 4) -> float:
        seqs = self.episodes + ([current] if current is not None else [])
        losses = []
        self.m.train()
        for _ in range(n_steps):
            n_on = int(self.bs * self.frac)
            on = self._windows(seqs, n_on)
            n_off = self.bs - (on[0].shape[0] if on is not None else 0)
            ei = torch.randint(0, self.off_o.shape[0], (n_off,), generator=self.g)
            ts = torch.randint(0, self.off_o.shape[1] - self.L, (n_off,), generator=self.g)
            tt = ts[:, None] + torch.arange(self.L + 1)
            o_off, a_off = self.off_o[ei[:, None], tt], self.off_a[ei[:, None], tt]
            o = torch.cat([on[0], o_off]) if on is not None else o_off
            a = torch.cat([on[1], a_off]) if on is not None else a_off
            Bn, K = o.shape[0], o.shape[2]
            vis = torch.ones(Bn, self.L, K, device=self.dev)
            vis[:, self.C:self.C + self.B] = 0.0
            pred, _, aux = self.m.forward_sequence(o[:, :self.L], vis, a[:, :self.L], self.dt)
            w = torch.ones(self.L, device=self.dev)
            w[self.C - 1:self.C + self.B - 1] = 2.5
            err = ((pred - o[:, 1:]) ** 2).mean((-1, -2))
            loss = (err * w).sum() / (w.sum() * Bn) + aux
            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.m.parameters(), 1.0)
            self.opt.step()
            losses.append(float(loss))
        self.m.eval()
        self.n_updates += n_steps
        return float(np.mean(losses))


def refilter(planner: "WMPlanner", obs_hist: list, act_hist: list, window: int = 64) -> None:
    """Recompute the planner's filtered state with the (updated) weights over the recent history.
    Called right after commit(a_t): ends with the state after evolve(a_t)."""
    t0 = max(0, len(obs_hist) - window)
    planner.st = planner.m.init_state(1, planner.dev)
    with torch.no_grad():
        for i in range(t0, len(obs_hist)):
            on = planner._norm_obs(obs_hist[i])
            planner.st, _ = planner.m.assimilate(planner.st, on, torch.ones(1, planner.K, device=planner.dev))
            planner.o_last = on
            if i < len(act_hist):
                an = (torch.as_tensor(act_hist[i], dtype=torch.float32, device=planner.dev).view(1, -1) - planner.nz["amu"]) / planner.nz["asd"]
                planner.st, _ = planner.m.evolve(planner.st, an, planner.dt)


# =====================================================================================
# MPPI with a learned value bootstrap and policy-prior samples (TD-MPC2 style)
# =====================================================================================

class ValuePlanner(WMPlanner):
    """Return of a plan = discounted imagined reward over H steps + gamma^H * V(z_H), V from a ValueAgent.
    n_pi of the candidate trajectories are sampled from the agent's policy in imagination."""

    def __init__(self, model, rm, data, dev, agent, horizon: int = 5, n_pi: int = 24, **kw):
        self.agent, self.n_pi = agent, n_pi
        super().__init__(model, rm, data, dev, horizon=horizon, **kw)

    @torch.no_grad()
    def _returns(self, acts: Tensor) -> Tensor:
        N = acts.shape[0]
        st = {k: v.expand(N, *v.shape[1:]).contiguous() for k, v in self.st.items()}
        an = (acts - self.nz["amu"]) / self.nz["asd"]
        o_prev = self.o_last.expand(N, -1, -1)
        blind_o = torch.zeros(N, self.K, self.D, device=self.dev)
        blind_v = torch.zeros(N, self.K, device=self.dev)
        R = torch.zeros(N, device=self.dev)
        for h in range(self.H):
            if h > 0:
                st, _ = self.m.assimilate(st, blind_o, blind_v)
            if self.bonus is not None:                      # exploration bonus, e.g. ensemble disagreement
                R = R + (self.gamma ** h) * self.bonus(self.m.feat(st), an[:, h])
            st, _ = self.m.evolve(st, an[:, h], self.dt)
            o_next = self.m.predict(st)
            R = R + (self.gamma ** h) * self.rm(o_prev.flatten(1), an[:, h], o_next.flatten(1))
            o_prev = o_next
        return R + (self.gamma ** self.H) * self.agent.value(self.m.feat(st))

    @torch.no_grad()
    def _policy_trajs(self) -> Tensor:
        n = self.n_pi
        st = {k: v.expand(n, *v.shape[1:]).contiguous() for k, v in self.st.items()}
        blind_o = torch.zeros(n, self.K, self.D, device=self.dev)
        blind_v = torch.zeros(n, self.K, device=self.dev)
        out = []
        for h in range(self.H):
            if h > 0:
                st, _ = self.m.assimilate(st, blind_o, blind_v)
            a = self.agent.sample_action(self.m.feat(st))
            out.append(a)
            st, _ = self.m.evolve(st, (a - self.nz["amu"]) / self.nz["asd"], self.dt)
        return torch.stack(out, 1)

    bonus = None             # optional callable (z, a_norm) -> per-candidate bonus reward
    sample_elite = False     # exploration: execute one elite plan drawn by its weight instead of the weighted mean
    greedy = None            # (sig0, sig1[, k]): warm-start best-of-N (top-k mean) -- one pass, candidates = shifted last best plan
                             # + noise whose std grows linearly from sig0 (step 0) to sig1 (step H-1); take the argmax

    @torch.no_grad()
    def act(self) -> np.ndarray:
        if self.greedy is not None:
            base = torch.cat([self.mean[1:], self.mean[-1:]])
            s0, s1 = self.greedy[0], self.greedy[1]
            k = int(self.greedy[2]) if len(self.greedy) > 2 else 1
            rounds = int(self.greedy[3]) if len(self.greedy) > 3 else 1      # refinement rounds around the last mean
            shrink = float(self.greedy[4]) if len(self.greedy) > 4 else 0.5  # noise scale multiplier per round
            sig = torch.linspace(s0, s1, self.H, device=self.dev).view(1, self.H, 1)
            best = base.clamp(-1, 1)
            for r_ in range(rounds):
                eps = torch.randn(self.N, self.H, self.A, device=self.dev, generator=self.g)
                acts = (best + (shrink ** r_) * sig * eps).clamp(-1, 1)
                acts[0] = best
                R = self._returns(acts)
                best = acts[torch.topk(R, k).indices].mean(0)    # k = 1: argmax; k > 1: uniform mean of the top k
            self.mean = best
            return best[0].clamp(-1, 1).cpu().numpy()
        pi_acts = self._policy_trajs() if self.n_pi else None
        mean = torch.cat([self.mean[1:], self.mean[-1:]])
        std = torch.full_like(mean, self.std_init)
        E = min(self.E, max(2, self.N // 4))
        for _ in range(self.iters):
            eps = torch.randn(self.N, self.H, self.A, device=self.dev, generator=self.g)
            acts = (mean + std * eps).clamp(-1, 1)
            acts[0] = mean.clamp(-1, 1)
            if pi_acts is not None:
                acts = torch.cat([pi_acts, acts])
            R = self._returns(acts)
            top = torch.topk(R, E).indices
            w = torch.softmax(self.temp * (R[top] - R[top].max()) / (R[top].std() + 1e-6), 0)
            el = acts[top]
            mean = (w[:, None, None] * el).sum(0)
            std = ((w[:, None, None] * (el - mean) ** 2).sum(0)).sqrt().clamp_min(self.std_min)
        self.mean = mean
        if self.sample_elite:
            k = torch.multinomial(w, 1, generator=self.g).item()
            return el[k, 0].clamp(-1, 1).cpu().numpy()
        return mean[0].clamp(-1, 1).cpu().numpy()


# =====================================================================================
# CUDA-graph actor: sliding-window filtering + the whole MPPI loop as one replayable graph
# =====================================================================================

class GraphedActor:
    """Same computation as re-filtering the last Wf observations + ValuePlanner.act (no policy prior, no
    bonus), captured as one CUDA graph per (n_samples, sample_elite). All randomness (MPPI noise, Gumbel noise
    for elite sampling) is drawn into static buffers before each replay. Weights and the planner's value
    function are read by reference, so in-place training updates are seen by later replays."""

    def __init__(self, planner: ValuePlanner, window: int, seed: int = 0):
        self.p, self.Wf = planner, window
        p, dev = planner, planner.dev
        self.dev = dev
        self.hist_o = torch.zeros(window, 1, p.K, p.D, device=dev)       # normalized obs, oldest first
        self.hist_a = torch.zeros(window, 1, p.A, device=dev)            # normalized actions (last unused)
        self.hmask = torch.zeros(window, device=dev)                    # 1 = real step (valid suffix)
        self.mean = torch.zeros(p.H, p.A, device=dev)                   # warm-start plan
        self.out = torch.zeros(p.A, device=dev)
        self.graphs: dict = {}
        self.g = torch.Generator(device=dev).manual_seed(seed)

    def reset(self):
        self.mean.zero_()

    def _blend(self, old, new, m):
        return {k: old[k] + m * (new[k] - old[k]) for k in old}

    def _body(self, N: int, elite: bool, eps: Tensor, gum: Tensor):
        p, m, dev = self.p, self.p.m, self.dev
        vis = torch.ones(1, p.K, device=dev)
        st = m.init_state(1, dev)
        for i in range(self.Wf):
            new, _ = m.assimilate(st, self.hist_o[i], vis)
            st = self._blend(st, new, self.hmask[i])
            if i < self.Wf - 1:
                new, _ = m.evolve(st, self.hist_a[i], p.dt)
                st = self._blend(st, new, self.hmask[i])
        o_last = self.hist_o[-1]
        mean = torch.cat([self.mean[1:], self.mean[-1:]])
        std = torch.full_like(mean, p.std_init)
        E = min(p.E, max(2, N // 4))
        blind_o = torch.zeros(N, p.K, p.D, device=dev)
        blind_v = torch.zeros(N, p.K, device=dev)
        for it in range(p.iters):
            acts = (mean + std * eps[it]).clamp(-1, 1)
            acts = torch.cat([mean.clamp(-1, 1)[None], acts[1:]])
            an = (acts - p.nz["amu"]) / p.nz["asd"]
            s = {k: v.expand(N, *v.shape[1:]).contiguous() for k, v in st.items()}
            o_prev = o_last.expand(N, -1, -1)
            R = torch.zeros(N, device=dev)
            for h in range(p.H):
                if h > 0:
                    s, _ = m.assimilate(s, blind_o, blind_v)
                s, _ = m.evolve(s, an[:, h], p.dt)
                o_next = m.predict(s)
                R = R + (p.gamma ** h) * p.rm(o_prev.flatten(1), an[:, h], o_next.flatten(1))
                o_prev = o_next
            R = R + (p.gamma ** p.H) * p.agent.value(m.feat(s))
            top = torch.topk(R, E).indices
            w = torch.softmax(p.temp * (R[top] - R[top].max()) / (R[top].std() + 1e-6), 0)
            el = acts[top]
            mean = (w[:, None, None] * el).sum(0)
            std = ((w[:, None, None] * (el - mean) ** 2).sum(0)).sqrt().clamp_min(p.std_min)
        self.mean.copy_(mean)
        if elite:
            k = torch.argmax(torch.log(w + 1e-12) + gum[:E])
            a = el.index_select(0, k.view(1))[0, 0]            # no host sync (graph-safe)
        else:
            a = mean[0]
        self.out.copy_(a.clamp(-1, 1))

    def _get(self, N: int, elite: bool):
        key = (N, elite)
        if key not in self.graphs:
            p = self.p
            eps = torch.zeros(p.iters, N, p.H, p.A, device=self.dev)
            gum = torch.zeros(max(2, N), device=self.dev)
            saved = self.mean.clone()
            with torch.no_grad():
                s_ = torch.cuda.Stream()
                s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    for _ in range(2):
                        self._body(N, elite, eps, gum)
                torch.cuda.current_stream().wait_stream(s_)
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    self._body(N, elite, eps, gum)
            self.mean.copy_(saved)
            self.graphs[key] = (gr, eps, gum)
        return self.graphs[key]

    @torch.no_grad()
    def act(self, obs_hist: list, act_hist: list, N: int, elite: bool, eager: bool = False) -> np.ndarray:
        p, Wf = self.p, self.Wf
        t = len(obs_hist) - 1
        lo = max(0, t - Wf + 1)
        k = t - lo + 1                                                  # number of real steps in the window
        o = torch.as_tensor(np.stack(obs_hist[lo:]), dtype=torch.float32, device=self.dev).view(k, 1, p.K, p.D)
        self.hist_o.zero_(), self.hist_a.zero_(), self.hmask.zero_()
        self.hist_o[Wf - k:] = (o - p.nz["mu"]) / p.nz["sd"]
        if k > 1:
            a = torch.as_tensor(np.stack(act_hist[lo:t]), dtype=torch.float32, device=self.dev).view(k - 1, 1, p.A)
            self.hist_a[Wf - k:Wf - 1] = (a - p.nz["amu"]) / p.nz["asd"]
        self.hmask[Wf - k:] = 1.0
        if eager:                                   # same computation without the graph (for checking)
            eps = torch.randn(p.iters, N, p.H, p.A, device=self.dev, generator=self.g)
            u = torch.rand(max(2, N), device=self.dev, generator=self.g).clamp(1e-9, 1 - 1e-9)
            self._body(N, elite, eps, -torch.log(-torch.log(u)))
            return self.out.cpu().numpy()
        gr, eps, gum = self._get(N, elite)
        eps.normal_(generator=self.g)
        gum.uniform_(1e-9, 1 - 1e-9, generator=self.g)
        gum.log_().neg_().log_().neg_()                                  # Gumbel(0, 1)
        gr.replay()
        return self.out.cpu().numpy()
