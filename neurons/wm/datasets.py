"""Dataset suite (v2) for the wide world-model benchmark.

Tier A — standard-style datasets used by other world-model / learned-simulator papers:
    nri_springs5, nri_charged5      NRI recipe (Kipf et al. 2018): 5 particles, hidden spring graph / charges
    dmc_{pendulum,cartpole,acrobot,reacher,cheetah}
                                    dm_control, position-only obs, hidden gravity / damping / mass (/ friction)
                                    per episode; behaviour = pretrained TD-MPC2 agents (+ noise / random
                                    switches) and some smooth random-action episodes
Tier B — controlled tests of our own:
    drone_wind, drone_multiphys     2D quadrotor with hidden wind (+ mass, inertia, drag, rotor efficiency)
    drone_gusty                     stochastic: wind jumps at random times + observation noise
    drone_switch                    hidden wind flips and a rotor is damaged mid-episode
    balls3_occ                      3 colliding balls, hidden masses, rotating wind, occluding pillar (K=3)
    springs_switch                  NRI springs whose hidden graph is rewired mid-episode

Every dataset uses one format (see `_split`): obs (N,T,K,D), vis, valid, act, lat{name: (N,T,d)}.
Extra evaluation splits:
    twin_a / twin_b    counterfactual pairs: same initial state and actions, different hidden
                       properties (Physion++-style: prediction requires inferring the property)
    switch / noswitch  identical episodes except that hidden parameters change at t = SWITCH_T
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

DATA_DIR = Path(os.environ.get("WM_SUITE_DATA", Path(__file__).resolve().parents[2] / "outputs" / "wm_suite" / "data_v2"))
T_EP = 96
SWITCH_T = 48


def _split(obs, act, lat, vis=None, valid=None) -> dict[str, Any]:
    obs = np.asarray(obs, dtype=np.float32)
    if obs.ndim == 3:
        obs = obs[:, :, None, :]
    N, T, K, _ = obs.shape
    vis = np.ones((N, T, K), np.float32) if vis is None else vis
    valid = np.ones((N, T, K), np.float32) if valid is None else valid
    act = np.zeros((N, T, 0), np.float32) if act is None else act
    lat_out = {}
    for k, v in lat.items():
        v = np.asarray(v, dtype=np.float32)
        if v.ndim == 1:
            v = v[:, None]
        if v.ndim == 2:
            v = np.repeat(v[:, None, :], T, axis=1)
        lat_out[k] = torch.from_numpy(v.reshape(N, T, -1).copy())
    return {"obs": torch.from_numpy(obs.copy()), "vis": torch.from_numpy(np.asarray(vis, np.float32).copy()),
            "valid": torch.from_numpy(np.asarray(valid, np.float32).copy()),
            "act": torch.from_numpy(np.asarray(act, np.float32).copy()), "lat": lat_out}


def _switch_times(n, rng, mode):
    """train: 50% of episodes switch at a random time; switch: all at SWITCH_T; else never."""
    if mode == "switch":
        return np.full(n, SWITCH_T)
    if mode == "train_switch":
        return np.where(rng.random(n) < 0.5, rng.integers(20, 80, n), 10 ** 6)
    return np.full(n, 10 ** 6)


# =====================================================================================
# 2D quadrotor family
# =====================================================================================

G = 9.81
ARM = 0.25
MAXT = 10.5


def _quad_deriv(s, u, P):
    x, y, vx, vy, th, om = (s[:, i] for i in range(6))
    tl, tr = u[:, 0] * P["eta"][:, 0], u[:, 1] * P["eta"][:, 1]
    tot = tl + tr
    exx, exy = np.maximum(np.abs(x) - 3.0, 0.0), np.maximum(np.abs(y) - 2.0, 0.0)
    wfx = -np.sign(x) * (60.0 * exx + 10.0 * (exx > 0) * vx * np.sign(x))
    wfy = -np.sign(y) * (60.0 * exy + 10.0 * (exy > 0) * vy * np.sign(y))
    m = P["mass"]
    ax = (-tot * np.sin(th) + P["wind"][:, 0] - P["drag"] * vx + wfx) / m
    ay = (tot * np.cos(th) - m * G + P["wind"][:, 1] - P["drag"] * vy + wfy) / m
    al = (ARM * (tr - tl) - 0.04 * om) / P["inertia"]
    return np.stack([vx, vy, ax, ay, om, al], -1)


def _quad_step(s, u, P, dt, sub=2):
    h = dt / sub
    for _ in range(sub):
        k1 = _quad_deriv(s, u, P)
        k2 = _quad_deriv(s + 0.5 * h * k1, u, P)
        k3 = _quad_deriv(s + 0.5 * h * k2, u, P)
        k4 = _quad_deriv(s + h * k3, u, P)
        s = s + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    return s


def _quad_params(n, rng, variant, ood):
    ws = 1.5 if (ood and variant != "multiphys") else 1.0
    P = {"wind": np.stack([rng.uniform(-4.5, 4.5, n) * ws, rng.uniform(-1.8, 1.8, n) * ws], -1),
         "mass": np.ones(n), "inertia": np.full(n, 0.04), "drag": np.full(n, 0.12), "eta": np.ones((n, 2))}
    if variant in ("multiphys", "switch"):
        if not ood:
            P.update(mass=rng.uniform(0.7, 1.4, n), inertia=rng.uniform(0.03, 0.06, n),
                     drag=rng.uniform(0.05, 0.4, n), eta=rng.uniform(0.75, 1.1, (n, 2)))
        else:
            P.update(mass=rng.uniform(1.45, 1.7, n), inertia=rng.uniform(0.065, 0.08, n),
                     drag=rng.uniform(0.45, 0.6, n), eta=rng.uniform(0.6, 0.72, (n, 2)))
    return P


def _quad_sample(n, rng, variant, ood):
    init = np.stack([rng.uniform(-1.8, 1.8, n), rng.uniform(-1.0, 1.0, n), rng.uniform(-1.8, 1.8, n),
                     rng.uniform(-1.2, 1.2, n), rng.uniform(-0.45, 0.45, n), rng.uniform(-1.2, 1.2, n)], -1)
    pol = {"id": rng.integers(0, 3, n), "tx": rng.uniform(-2, 2, (3, n)), "ty": rng.uniform(-1.2, 1.2, (3, n)),
           "kpx": rng.uniform(0.18, 0.35, n), "kdx": rng.uniform(0.18, 0.35, n), "kpy": rng.uniform(2.5, 4.5, n),
           "kdy": rng.uniform(1.6, 3.0, n), "at": rng.uniform(1.5, 5.5, n), "ad": rng.uniform(0.8, 3.2, n),
           "fr": rng.uniform(1.0, 3.8, n), "ph": rng.uniform(0, 2 * np.pi, n), "pt": rng.integers(18, 70, n),
           "pd": rng.uniform(-2.2, 2.2, n), "ptot": rng.uniform(-3, 3.5, n),
           "noise": rng.standard_normal((T_EP, n, 2)) * np.array([0.15, 0.10])}
    return init, _quad_params(n, rng, variant, ood), pol


def _quad_sim(init, P, pol, rng, variant, T=T_EP, dt=0.04, actions=None, sw=None, P2=None):
    n = init.shape[0]
    s = init.copy()
    obs = np.zeros((n, T, 4), np.float32)
    act = np.zeros((n, T, 2), np.float32)
    vel = np.zeros((n, T, 3), np.float32)
    wind_t = np.zeros((n, T, 2), np.float32)
    par_t = np.zeros((n, T, 5), np.float32)
    P = {k: v.copy() for k, v in P.items()}
    for t in range(T):
        if sw is not None:
            hit = sw == t
            if hit.any():
                for k in P:
                    P[k][hit] = P2[k][hit]
        if variant == "gusty":
            jump = rng.random(n) < 0.03
            new = np.stack([rng.uniform(-4.5, 4.5, n), rng.uniform(-1.8, 1.8, n)], -1)
            P["wind"] = np.where(jump[:, None], new, P["wind"])
        x, y, vx, vy, th, om = (s[:, i] for i in range(6))
        obs[:, t] = np.stack([x / 3.0, y / 2.0, np.sin(th), np.cos(th)], -1)
        vel[:, t] = np.stack([vx, vy, om], -1)
        wind_t[:, t] = P["wind"]
        par_t[:, t] = np.stack([P["mass"], P["inertia"], P["drag"], P["eta"][:, 0], P["eta"][:, 1]], -1)
        if actions is not None:
            u = actions[:, t] * (0.5 * G) + 0.5 * G
        else:
            seg = min(2, t // 40) if t < 72 else 2
            tx, ty = pol["tx"][seg], pol["ty"][seg]
            ts = t * dt
            th_des = np.clip(-pol["kpx"] * (tx - x) + pol["kdx"] * vx, -0.55, 0.55)
            tot_pd = G + pol["kpy"] * (ty - y) - pol["kdy"] * vy
            diff_pd = -4.0 * (th - th_des) - 1.1 * om
            tot_sin = G - 1.8 * y - 1.0 * vy + pol["at"] * np.sin(pol["fr"] * ts + pol["ph"])
            diff_sin = -2.4 * th - 0.7 * om + pol["ad"] * np.sin(1.45 * pol["fr"] * ts + 0.7 * pol["ph"])
            pulse = ((t >= pol["pt"]) & (t < pol["pt"] + 8)).astype(np.float64)
            pid = pol["id"]
            tot = np.where(pid == 0, tot_pd, np.where(pid == 1, tot_sin, tot_pd + pulse * pol["ptot"])) + pol["noise"][t, :, 0]
            diff = np.where(pid == 0, diff_pd, np.where(pid == 1, diff_sin, diff_pd + pulse * pol["pd"])) + pol["noise"][t, :, 1]
            u = np.clip(np.stack([0.5 * (tot - diff), 0.5 * (tot + diff)], -1), 0.2, MAXT)
        act[:, t] = (u - 0.5 * G) / (0.5 * G)
        s = _quad_step(s, u, P, dt)
    if variant == "gusty":
        obs = obs + 0.02 * rng.standard_normal(obs.shape).astype(np.float32)
    lat = {"vel": vel, "wind": wind_t}
    if variant in ("multiphys", "switch"):
        lat["params"] = par_t
    return obs, act, lat


def _gen_quad(n, seed, variant, mode):
    rng = np.random.default_rng(seed)
    ood = mode == "ood"
    init, P, pol = _quad_sample(n, rng, variant, ood)
    if mode == "twin":
        Pb = _quad_params(n, rng, variant, False)
        # same start + same closed-loop controller (incl. its noise), different hidden physics
        oa, aa, la = _quad_sim(init, P, pol, np.random.default_rng(seed + 9), variant)
        ob, ab, lb = _quad_sim(init, Pb, pol, np.random.default_rng(seed + 9), variant)
        return {"twin_a": _split(oa, aa, la), "twin_b": _split(ob, ab, lb)}
    P2 = {k: v.copy() for k, v in P.items()}
    if variant == "switch":  # wind reverses and one rotor loses 30-45% efficiency
        P2["wind"] = -P["wind"]
        side = rng.integers(0, 2, n)
        P2["eta"][np.arange(n), side] *= rng.uniform(0.55, 0.7, n)
    if mode == "switch":
        sw = _switch_times(n, rng, "switch")
        o1, a1, l1 = _quad_sim(init, P, pol, np.random.default_rng(seed + 7), variant, sw=sw, P2=P2)
        o0, a0, l0 = _quad_sim(init, P, pol, np.random.default_rng(seed + 7), variant)
        return {"switch": _split(o1, a1, l1), "noswitch": _split(o0, a0, l0)}
    sw = _switch_times(n, rng, "train_switch") if variant == "switch" else None
    o, a, lat = _quad_sim(init, P, pol, rng, variant, sw=sw, P2=P2)
    return _split(o, a, lat)


# =====================================================================================
# NRI springs / charged particles (Kipf et al. 2018 recipe), observed positions only
# =====================================================================================

NRI = {"springs": dict(box=5.0, loc_std=0.5, vel_norm=0.5, strength=0.1),
       "charged": dict(box=5.0, loc_std=1.0, vel_norm=0.5, strength=1.0),
       "springs_strong": dict(box=5.0, loc_std=0.5, vel_norm=0.5, strength=0.5)}


def _nri_params(n, rng, kind, K, ood):
    if kind.startswith("springs"):
        p = 0.8 if ood else 0.5
        up = (rng.random((n, K * (K - 1) // 2)) < p).astype(np.float64)
        return up
    p = np.array([0.5, 0.5]) if not ood else np.array([0.85, 0.15])
    return rng.choice([1.0, -1.0], size=(n, K), p=p)


def _nri_edges(kind, par, K):
    n = par.shape[0]
    if kind.startswith("springs"):
        E = np.zeros((n, K, K))
        iu = np.triu_indices(K, 1)
        E[:, iu[0], iu[1]] = par
        return E + E.transpose(0, 2, 1)
    return par[:, :, None] * par[:, None, :]


def _nri_sim(kind, loc, vel, par, T=T_EP, sw=None, par2=None, K=5):
    cfg = NRI[kind]
    box, k = cfg["box"], cfg["strength"]
    dt, sample_freq = 0.001, 100
    loc, vel = loc.copy(), vel.copy()
    E = _nri_edges(kind, par, K)
    E2 = _nri_edges(kind, par2, K) if par2 is not None else None
    n = loc.shape[0]
    obs = np.zeros((n, T, K, 2), np.float32)
    v_out = np.zeros((n, T, K, 2), np.float32)
    par_t = np.zeros((n, T) + par.shape[1:], np.float32)
    max_f = 0.1 / dt

    def force(loc, E):
        diff = loc[:, :, None, :] - loc[:, None, :, :]          # x_i - x_j
        if kind.startswith("springs"):
            return -k * (E[..., None] * diff).sum(2)
        d3 = np.maximum((diff ** 2).sum(-1), 1e-2) ** 1.5
        np.einsum("nii->ni", d3)[:] = np.inf
        f = (k * E / d3)[..., None] * diff
        return np.clip(f.sum(2), -max_f, max_f)

    cur_par = par.copy()
    for t in range(T):
        if sw is not None:
            hit = sw == t
            if hit.any():
                E[hit] = E2[hit]
                cur_par[hit] = par2[hit]
        obs[:, t], v_out[:, t], par_t[:, t] = loc, vel, cur_par
        for _ in range(sample_freq):
            loc = loc + dt * vel
            over, under = loc > box, loc < -box
            loc = np.where(over, 2 * box - loc, np.where(under, -2 * box - loc, loc))
            vel = np.where(over | under, -vel, vel)
            vel = vel + dt * force(loc, E)
    return obs, v_out, par_t


def _gen_nri(n, seed, kind, mode, switching=False, K=5):
    rng = np.random.default_rng(seed)
    cfg = NRI[kind]
    loc = rng.standard_normal((n, K, 2)) * cfg["loc_std"]
    vel = rng.standard_normal((n, K, 2))
    vel = vel * cfg["vel_norm"] / np.linalg.norm(vel, axis=-1, keepdims=True)
    par = _nri_params(n, rng, kind, K, mode == "ood")
    lname = "edges" if kind.startswith("springs") else "charges"

    def pack(o, v, p):
        return _split(o, None, {"vel": v.reshape(n, T_EP, -1), lname: p.reshape(n, T_EP, -1)})

    if mode == "twin":
        pb = _nri_params(n, rng, kind, K, False)
        return {"twin_a": pack(*_nri_sim(kind, loc, vel, par)), "twin_b": pack(*_nri_sim(kind, loc, vel, pb))}
    par2 = _nri_params(n, rng, kind, K, False)
    if mode == "switch":
        sw = _switch_times(n, rng, "switch")
        return {"switch": pack(*_nri_sim(kind, loc, vel, par, sw=sw, par2=par2)), "noswitch": pack(*_nri_sim(kind, loc, vel, par))}
    sw = _switch_times(n, rng, "train_switch") if switching else None
    return pack(*_nri_sim(kind, loc, vel, par, sw=sw, par2=par2))


# =====================================================================================
# dm_control: position-only obs, smooth random actions, hidden physical parameters
# =====================================================================================

# per domain: excluded joints, gravity used?, damping base per dof (None = nominal), bodies to rescale, friction.
# Action repeat is 2 everywhere (the rate the TD-MPC2 agents were trained at), so dt = 2 x physics timestep.
DMC_SPECS = {
    "pendulum": dict(task="swingup", rep=2, excl=(), grav=True, damp=0.1, bodies="all", fric=False),
    "cartpole": dict(task="swingup", rep=2, excl=(), grav=True, damp=0.02, bodies=[2], fric=False),
    "acrobot": dict(task="swingup", rep=2, excl=(), grav=True, damp=0.05, bodies=[2], fric=False),
    "reacher": dict(task="easy", rep=2, excl=(), grav=False, damp=0.01, bodies="all", fric=False),
    "cheetah": dict(task="run", rep=2, excl=("rootx",), grav=True, damp=None, bodies=[1], fric=True),
    # legged, contact-rich; walker is planar, quadruped has a free-floating 3D torso
    "walker": dict(task="walk", rep=2, excl=("rootx",), grav=True, damp=None, bodies=[1], fric=True),
    "quadruped": dict(task="walk", rep=2, excl=(), grav=True, damp=None, bodies=[1], fric=True),
    # 3D, 21 actuators; free_root: observe torso height + orientation quaternion (the free joint) as well
    "humanoid": dict(task="stand", rep=2, excl=(), grav=True, damp=None, bodies=[1], fric=True, free_root=True),
}
DMC_DT = {"pendulum": 0.04, "cartpole": 0.02, "acrobot": 0.02, "reacher": 0.04, "cheetah": 0.02,
          "walker": 0.05, "quadruped": 0.04, "humanoid": 0.05}   # 2 x control timestep
# extra task rewards recorded alongside the dataset's own task (same physics, different objective)
def _extra_tasks(name):
    if name == "walker":
        from dm_control.suite import walker
        return {"stand": walker.PlanarWalker(move_speed=0.0)}
    return {}


# Generation seeds. These reproduce the benchmark data files exactly (an earlier late-binding bug gave the first
# five domains seed 160 and walker / quadruped seed 180); domains differ in their environments anyway.
DMC_SEED = {"pendulum": 160, "cartpole": 160, "acrobot": 160, "reacher": 160, "cheetah": 160, "walker": 180, "quadruped": 180}
DMC_LONG_HORIZON_UNINFORMATIVE = {"acrobot", "walker", "quadruped"}

# behaviour mixture per episode (Dreamer-style replay data: mostly competent agents, some noise / exploration)
BEHAVIOUR = (("agent", 0.55), ("agent_noisy", 0.15), ("agent_then_random", 0.15), ("random", 0.15))


def _dmc_draw(rng, ood, fric):
    if not ood:
        p = [rng.uniform(0.6, 1.4), math.exp(rng.uniform(math.log(0.3), math.log(3.0))), rng.uniform(0.6, 1.6)]
        if fric:
            p.append(rng.uniform(0.5, 1.5))
    else:
        p = [rng.uniform(1.6, 1.9), rng.uniform(4.0, 6.0), rng.uniform(2.0, 2.5)]
        if fric:
            p.append(rng.uniform(0.2, 0.3))
    return np.array(p)


def _dmc_worker(args):
    name, n, seed, mode, T = args
    import warnings
    warnings.filterwarnings("ignore")
    torch.set_num_threads(1)
    import mujoco
    from dm_control import suite

    from .tdmpc2_policy import flat_obs, load_agents

    S = DMC_SPECS[name]
    env = suite.load(name, S["task"], task_kwargs={"random": int(seed)})
    agents = load_agents(name)
    phys = env.physics
    m = phys.model
    nom = dict(mass=m.body_mass.copy(), inertia=m.body_inertia.copy(), damp=m.dof_damping.copy(),
               fric=m.geom_friction.copy(), grav=m.opt.gravity.copy())
    bodies = list(range(m.nbody)) if S["bodies"] == "all" else S["bodies"]
    joints = [(int(m.jnt_qposadr[j]), int(m.jnt_type[j])) for j in range(m.njnt)
              if m.id2name(j, "joint") not in S["excl"] and m.jnt_type[j] in (0, 2, 3)]
    rng = np.random.default_rng(seed)
    nu = m.nu
    D = sum({0: 10, 2: 1, 3: 2}[jt] for _, jt in joints)
    kinds, probs = zip(*BEHAVIOUR)
    extra = _extra_tasks(name)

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
        q = phys.data.qpos
        o = []
        for adr, jt in joints:
            if jt == 0:   # free joint: height + 3x3 orientation matrix (horizontal position excluded)
                R = np.zeros(9)
                mujoco.mju_quat2Mat(R, q[adr + 3: adr + 7])
                o += [q[adr + 2], *R]
            else:
                o += [math.sin(q[adr]), math.cos(q[adr])] if jt == 3 else [q[adr]]
        return o

    def make_behaviour():
        kind = kinds[rng.choice(len(kinds), p=probs)]
        beh = {"kind": kind, "agent": agents[rng.integers(len(agents))][1],
               "sig": rng.uniform(0.0, 0.25) if kind == "agent" else rng.uniform(0.3, 0.8),
               "t_switch": rng.integers(16, 72) if kind == "agent_then_random" else 10 ** 6,
               "rho": rng.uniform(0.8, 0.97), "ou_sig": rng.uniform(0.3, 0.7), "a": rng.uniform(-0.5, 0.5, nu)}
        if kind == "agent_then_random":
            beh["sig"] = rng.uniform(0.0, 0.25)
        return beh

    def policy(beh, ts, t):
        if beh["kind"] == "random" or t >= beh["t_switch"]:
            beh["a"] = beh["rho"] * beh["a"] + math.sqrt(1 - beh["rho"] ** 2) * beh["ou_sig"] * rng.standard_normal(nu) * 1.5
            return np.clip(beh["a"], -1, 1)
        a = beh["agent"].act(flat_obs(ts.observation)) + beh["sig"] * rng.standard_normal(nu)
        beh["a"] = np.clip(a, -1, 1)
        return beh["a"]

    def rollout(ts, beh=None, actions=None):
        obs = np.zeros((T, D), np.float32)
        act = np.zeros((T, nu), np.float32)
        qv = np.zeros((T, m.nv), np.float32)
        rew = np.zeros(T, np.float32)       # task reward collected while executing act[t]
        rex = {k: np.zeros(T, np.float32) for k in extra}
        for t in range(T):
            obs[t], qv[t] = obs_now(), phys.data.qvel
            a = policy(beh, ts, t) if actions is None else actions[t]
            act[t] = a
            for _ in range(S["rep"]):
                ts = env.step(a)
                rew[t] += ts.reward or 0.0
                for k, task in extra.items():
                    rex[k][t] += task.get_reward(phys)
        return obs, act, qv, (rew, rex)

    out = {k: [] for k in ("obs", "act", "qv", "par", "beh", "rew", "obs_b", "qv_b", "par_b")}
    for _ in range(n):
        p = _dmc_draw(rng, mode == "ood", S["fric"])
        set_params(p)
        ts = env.reset()
        beh = make_behaviour()
        # burn-in: start recording at a random point of the agent's episode (balancing, running at speed, ...)
        for t in range(int(rng.integers(0, 150))):
            a = policy(beh, ts, -1)
            for _ in range(S["rep"]):
                ts = env.step(a)
        st0 = phys.get_state().copy()
        o, a, q, (rw, rx) = rollout(ts, beh)
        out["obs"].append(o), out["act"].append(a), out["qv"].append(q), out["par"].append(p), out["rew"].append(rw)
        for k, v in rx.items():
            out.setdefault("rew_" + k, []).append(v)
        out["beh"].append(kinds.index(beh["kind"]))
        if mode == "twin":  # same start state + same action sequence, different hidden physics
            pb = _dmc_draw(rng, False, S["fric"])
            env.reset()
            set_params(pb)
            with phys.reset_context():
                phys.set_state(st0)
            ob, _, qb, _ = rollout(None, actions=a)
            out["obs_b"].append(ob), out["qv_b"].append(qb), out["par_b"].append(pb)
    return {k: np.stack(v) for k, v in out.items() if v}


def _phys_lat(p, name):
    p = p.copy()
    p[:, 1] = np.log(p[:, 1])
    return p if DMC_SPECS[name]["grav"] else p[:, 1:]   # gravity has no effect on the horizontal reacher


def _gen_dmc(name, n, seed, mode, T=T_EP, workers=12):
    chunks = max(1, min(workers, n // 25))
    sizes = [n // chunks + (1 if i < n % chunks else 0) for i in range(chunks)]
    with ProcessPoolExecutor(max_workers=chunks) as ex:
        res = list(ex.map(_dmc_worker, [(name, sz, seed * 1000 + i, mode, T) for i, sz in enumerate(sizes)]))
    cat = {k: np.concatenate([r[k] for r in res]) for k in res[0]}
    a = _split(cat["obs"], cat["act"], {"qvel": cat["qv"], "phys": _phys_lat(cat["par"], name)})
    a["behaviour"] = torch.from_numpy(cat["beh"])
    a["reward"] = torch.from_numpy(cat["rew"])
    for k in cat:
        if k.startswith("rew_"):
            a["reward_" + k[4:]] = torch.from_numpy(cat[k])
    if mode == "twin":
        b = _split(cat["obs_b"], cat["act"], {"qvel": cat["qv_b"], "phys": _phys_lat(cat["par_b"], name)})
        return {"twin_a": a, "twin_b": b}
    return a


# =====================================================================================
# 3 colliding balls, hidden masses + rotating wind, occluding pillar
# =====================================================================================

OCC = (-0.24, 0.24, -0.55, 0.55)
BALL_R = 0.10


def _balls_step(p, v, mass, force, dt, sub=5, rest=0.96, drag=0.06):
    h = dt / sub
    lim, md = 1.0 - BALL_R, 2 * BALL_R
    inv_m = (1.0 / mass)[:, :, None]
    K = p.shape[1]
    for _ in range(sub):
        v = v + h * (force[:, None, :] - drag * v) * inv_m
        p = p + h * v
        for d in (0, 1):
            lo, hi = p[:, :, d] < -lim, p[:, :, d] > lim
            p[:, :, d] = np.where(lo, -2 * lim - p[:, :, d], np.where(hi, 2 * lim - p[:, :, d], p[:, :, d]))
            v[:, :, d] = np.where(lo, np.abs(v[:, :, d]) * rest, np.where(hi, -np.abs(v[:, :, d]) * rest, v[:, :, d]))
        for i in range(K):
            for j in range(i + 1, K):
                dp = p[:, j] - p[:, i]
                dist = np.hypot(dp[:, 0], dp[:, 1])
                hit = (dist > 1e-6) & (dist < md)
                if not hit.any():
                    continue
                nn_ = dp[hit] / dist[hit, None]
                ov = (md - dist[hit])[:, None]
                mi, mj = mass[hit, i:i + 1], mass[hit, j:j + 1]
                p[hit, i] -= ov * (mj / (mi + mj)) * nn_
                p[hit, j] += ov * (mi / (mi + mj)) * nn_
                rv = np.sum((v[hit, j] - v[hit, i]) * nn_, -1, keepdims=True)
                jimp = np.where(rv < 0, -(1 + rest) * rv / (1 / mi + 1 / mj), 0.0)
                v[hit, i] -= jimp / mi * nn_
                v[hit, j] += jimp / mj * nn_
    return p, v


def _balls_params(n, rng, ood, K=3):
    if not ood:
        return {"mass": rng.uniform(0.4, 2.5, (n, K)), "amp": rng.uniform(0.35, 1.05, n),
                "w": rng.uniform(-2.2, 2.2, n), "phi": rng.uniform(0, 2 * np.pi, n)}
    heavy = rng.random((n, K)) < 0.5
    return {"mass": np.where(heavy, rng.uniform(2.8, 4.2, (n, K)), rng.uniform(0.22, 0.34, (n, K))),
            "amp": rng.uniform(1.15, 1.65, n), "w": rng.choice([-1.0, 1.0], n) * rng.uniform(2.4, 3.4, n),
            "phi": rng.uniform(0, 2 * np.pi, n)}


def _balls_sim(p, v, P, T=T_EP, dt=0.05):
    p, v = p.copy(), v.copy()
    n, K = p.shape[:2]
    obs = np.zeros((n, T, K, 2), np.float32)
    vis = np.zeros((n, T, K), np.float32)
    vel = np.zeros((n, T, K, 2), np.float32)
    frc = np.zeros((n, T, 2), np.float32)
    for t in range(T):
        f = np.stack([P["amp"] * np.cos(P["w"] * t * dt + P["phi"]), P["amp"] * np.sin(P["w"] * t * dt + P["phi"])], -1)
        inocc = (p[:, :, 0] >= OCC[0]) & (p[:, :, 0] <= OCC[1]) & (p[:, :, 1] >= OCC[2]) & (p[:, :, 1] <= OCC[3])
        obs[:, t], vis[:, t], vel[:, t], frc[:, t] = p, ~inocc, v, f
        p, v = _balls_step(p, v, P["mass"], f, dt)
    return _split(obs, None, {"vel": vel.reshape(n, T, -1), "force": frc, "log_mass": np.log(P["mass"])}, vis=vis)


def _gen_balls(n, seed, mode, K=3):
    rng = np.random.default_rng(seed)
    lim = 1.0 - BALL_R - 0.06
    p = np.zeros((n, K, 2))
    for e in range(n):
        for i in range(K):
            for _ in range(200):
                c = rng.uniform(-lim, lim, 2)
                if OCC[0] - 0.05 <= c[0] <= OCC[1] + 0.05 and OCC[2] - 0.05 <= c[1] <= OCC[3] + 0.05:
                    continue
                if all(np.hypot(*(c - p[e, j])) > 2.3 * BALL_R for j in range(i)):
                    p[e, i] = c
                    break
    ang, spd = rng.uniform(0, 2 * np.pi, (n, K)), rng.uniform(0.45, 1.15, (n, K))
    v = np.stack([spd * np.cos(ang), spd * np.sin(ang)], -1)
    P = _balls_params(n, rng, mode == "ood", K)
    if mode == "twin":
        return {"twin_a": _balls_sim(p, v, P), "twin_b": _balls_sim(p, v, _balls_params(n, rng, False, K))}
    return _balls_sim(p, v, P)


# =====================================================================================
# Registry
# =====================================================================================

def _bundle(gen, n_train=2400, n_test=400, n_ood=300, n_twin=300, n_switch=0, seed=0, ood=True):
    out = {"train": gen(n_train, seed + 1, "train"), "test": gen(n_test, seed + 2, "test")}
    if ood:
        out["ood"] = gen(n_ood, seed + 3, "ood")
    if n_twin:
        out.update(gen(n_twin, seed + 4, "twin"))
    if n_switch:
        out.update(gen(n_switch, seed + 5, "switch"))
    return out


DATASETS: dict[str, dict[str, Any]] = {
    # ---- Tier A
    "nri_springs5": dict(tier="A", dt=0.1, build=lambda: _bundle(lambda n, s, m: _gen_nri(n, s, "springs", m), seed=100)),
    "nri_charged5": dict(tier="A", dt=0.1, build=lambda: _bundle(lambda n, s, m: _gen_nri(n, s, "charged", m), seed=110)),
    **{f"dmc_{k}": dict(tier="A", dt=DMC_DT[k], chaotic=(k in DMC_LONG_HORIZON_UNINFORMATIVE),
                        build=(lambda k=k: _bundle(lambda n, s, m: _gen_dmc(k, n, s, m), n_train=2000, seed=DMC_SEED[k])))
       for k in DMC_SPECS},
    # ---- Tier B
    "drone_wind": dict(tier="B", dt=0.04, build=lambda: _bundle(lambda n, s, m: _gen_quad(n, s, "wind", m), seed=200)),
    "drone_multiphys": dict(tier="B", dt=0.04, build=lambda: _bundle(lambda n, s, m: _gen_quad(n, s, "multiphys", m), seed=210)),
    "drone_gusty": dict(tier="B", dt=0.04, build=lambda: _bundle(lambda n, s, m: _gen_quad(n, s, "gusty", m), n_twin=0, seed=220)),
    "drone_switch": dict(tier="B", dt=0.04, build=lambda: _bundle(lambda n, s, m: _gen_quad(n, s, "switch", m), n_twin=0, n_switch=300, ood=False, seed=230)),
    "balls3_occ": dict(tier="B", dt=0.05, build=lambda: _bundle(lambda n, s, m: _gen_balls(n, s, m), seed=240)),
    "springs_switch": dict(tier="B", dt=0.1, build=lambda: _bundle(lambda n, s, m: _gen_nri(n, s, "springs_strong", m, switching=(m == "train" or m == "test")),
                                                                   n_twin=0, n_switch=300, ood=False, seed=250)),
}


def load_dataset(name: str, rebuild: bool = False) -> dict[str, Any]:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_DIR / f"{name}.pt"
    if path.exists() and not rebuild:
        return torch.load(path, weights_only=False)
    splits = DATASETS[name]["build"]()
    tr = splits["train"]
    d = {"name": name, "tier": DATASETS[name]["tier"], "dt": DATASETS[name]["dt"],
         "chaotic": DATASETS[name].get("chaotic", False),
         "K": tr["obs"].shape[2], "D": tr["obs"].shape[3], "A": tr["act"].shape[2],
         "has_occlusion": bool((tr["vis"] < 0.5).any()), "splits": splits}
    torch.save(d, path)
    return d


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("--names", default=",".join(DATASETS))
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    for nm in args.names.split(","):
        t0 = time.time()
        d = load_dataset(nm, rebuild=args.rebuild)
        tr = d["splits"]["train"]
        print(f"{nm:<16} K={d['K']} D={d['D']:>2} A={d['A']} dt={d['dt']} occ={d['has_occlusion']} "
              f"splits={ {k: v['obs'].shape[0] for k, v in d['splits'].items()} } "
              f"lat={ {k: v.shape[-1] for k, v in tr['lat'].items()} } ({time.time()-t0:.0f}s)", flush=True)
