"""Diagnostics, timescale separation metrics, and plotting utilities."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np


def rolling_mean(values: np.ndarray, window: int = 20) -> np.ndarray:
    """Causal moving average over the last `window` samples."""
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return arr
    w = max(1, min(int(window), len(arr)))
    csum = np.cumsum(np.insert(arr, 0, 0.0))
    out = np.empty_like(arr)
    for i in range(len(arr)):
        start = max(0, i + 1 - w)
        out[i] = (csum[i + 1] - csum[start]) / (i + 1 - start)
    return out


def compute_autocorrelation(states: np.ndarray, max_lag: int = 100) -> np.ndarray:
    """Mean normalized autocorrelation across state dimensions up to max_lag."""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n, d = x.shape
    max_lag = min(max_lag, n - 1)
    x_centered = x - x.mean(axis=0, keepdims=True)
    var = np.sum(x_centered * x_centered, axis=0)
    valid = var > 1e-12
    if not np.any(valid):
        return np.zeros(max_lag + 1, dtype=np.float64)

    x_v = x_centered[:, valid]
    var_v = var[valid]
    acf = np.empty(max_lag + 1, dtype=np.float64)
    acf[0] = 1.0
    for lag in range(1, max_lag + 1):
        cov = np.sum(x_v[:-lag] * x_v[lag:], axis=0)
        acf[lag] = float(np.mean(cov / var_v))
    return acf


def autocorrelation_half_life(
    states: np.ndarray,
    dt: float,
    max_lag: int = 150,
) -> tuple[float, np.ndarray]:
    """Return (half_life_seconds, acf_curve) where |acf| drops below 0.5."""
    acf = compute_autocorrelation(states, max_lag=max_lag)
    below = np.where(acf <= 0.5)[0]
    if len(below) == 0:
        return float(max_lag * dt), acf
    idx = int(below[0])
    if idx == 0:
        return 0.0, acf
    # Linear interpolation between idx - 1 and idx
    y0, y1 = acf[idx - 1], acf[idx]
    frac = (0.5 - y0) / (y1 - y0) if abs(y1 - y0) > 1e-12 else 0.0
    lag_interp = (idx - 1) + np.clip(frac, 0.0, 1.0)
    return float(lag_interp * dt), acf


def compute_psd(states: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Hann-windowed mean power spectral density across state dimensions."""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    x_centered = x - x.mean(axis=0, keepdims=True)
    window = np.hanning(n)[:, None]
    spec = np.fft.rfft(x_centered * window, axis=0)
    power = np.mean(np.abs(spec) ** 2, axis=1)
    freqs = np.fft.rfftfreq(n, d=dt)
    # Exclude DC bin (index 0)
    return freqs[1:], power[1:]


def spectral_centroid(states: np.ndarray, dt: float) -> float:
    """Power-weighted mean frequency (Hz) of a state trajectory."""
    freqs, power = compute_psd(states, dt)
    total = float(np.sum(power))
    if total <= 1e-12:
        return 0.0
    return float(np.sum(freqs * power) / total)


def linear_regime_probe(
    features: np.ndarray,
    regimes: np.ndarray,
    split_frac: float = 0.6,
    reg: float = 1e-2,
) -> float:
    """Frozen ridge classifier accuracy decoding ground-truth regime on held-out tail."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    y = np.asarray(regimes, dtype=np.int64)
    n = len(y)
    split = int(n * split_frac)
    if split < 10 or n - split < 10:
        return 0.0

    classes = np.unique(y)
    num_c = len(classes)
    if num_c < 2:
        return 1.0
    class_to_idx = {int(c): i for i, c in enumerate(classes)}
    y_idx = np.array([class_to_idx[int(c)] for c in y], dtype=np.int64)

    x_tr, x_te = x[:split], x[split:]
    y_tr, y_te = y_idx[:split], y_idx[split:]

    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True) + 1e-6
    x_tr_n = np.hstack([(x_tr - mean) / std, np.ones((len(x_tr), 1))])
    x_te_n = np.hstack([(x_te - mean) / std, np.ones((len(x_te), 1))])

    y_onehot = np.zeros((len(y_tr), num_c), dtype=np.float64)
    y_onehot[np.arange(len(y_tr)), y_tr] = 1.0

    d = x_tr_n.shape[1]
    reg_mat = reg * np.eye(d)
    reg_mat[-1, -1] = 0.0  # Do not regularize bias
    weights = np.linalg.solve(x_tr_n.T @ x_tr_n + reg_mat, x_tr_n.T @ y_onehot)
    preds = np.argmax(x_te_n @ weights, axis=1)
    return float(np.mean(preds == y_te))


def pca_2d(states: np.ndarray) -> np.ndarray:
    """Project (N, D) state matrix onto its top 2 principal components."""
    x = np.asarray(states, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    xc = x - x.mean(axis=0, keepdims=True)
    if xc.shape[1] == 1:
        return np.hstack([xc, np.zeros_like(xc)])
    _, _, vt = np.linalg.svd(xc, full_matrices=False)
    return xc @ vt[:2].T


def compute_regime_sine_metrics(
    history: dict[str, np.ndarray],
    dt: float,
    eval_start_frac: float = 0.5,
    layer2_horizon: int = 1,
) -> dict[str, Any]:
    """Compute prediction skill, online adaptation, and timescale separation metrics."""
    u_t = history["u_t"]
    u_next = history["u_next"]
    e1 = history["e1"]
    e2 = history["e2"]
    x1 = history["x1"]
    x2 = history["x2"]
    dx1_norm = history["dx1_norm"]
    dx2_norm = history["dx2_norm"]
    x1_norm = history["x1_norm"]
    x2_norm = history["x2_norm"]
    regimes = history["regime"]

    n = len(e1)
    start = int(n * eval_start_frac)
    h = max(1, int(layer2_horizon))

    # Persistence baselines (horizon-matched for Layer 2: MSE(x1[t - H], x1[t]))
    u_persist_all = float(np.mean((u_next - u_t) ** 2))
    u_persist_tail = float(np.mean((u_next[start:] - u_t[start:]) ** 2))
    x1_persist_tail = float(np.mean((x1[start + h :] - x1[start : n - h]) ** 2))

    e1_mean_all = float(np.mean(e1))
    e1_mean_tail = float(np.mean(e1[start:]))
    e2_mean_all = float(np.mean(e2))
    e2_mean_tail = float(np.mean(e2[start:]))

    e1_skill_tail = 1.0 - (e1_mean_tail / max(u_persist_tail, 1e-12))
    e2_skill_tail = 1.0 - (e2_mean_tail / max(x1_persist_tail, 1e-12))

    # Regime switch adaptation analysis
    switch_indices = np.where(regimes[1:] != regimes[:-1])[0] + 1
    seg_bounds = np.concatenate([[0], switch_indices, [n]])
    e1_roll = rolling_mean(e1, window=10)

    recovery_steps: list[int] = []
    first_visit_errs: list[float] = []
    revisit_errs: list[float] = []
    seen_regimes: set[int] = set()

    for idx in range(len(seg_bounds) - 1):
        s0, s1 = int(seg_bounds[idx]), int(seg_bounds[idx + 1])
        r_id = int(regimes[s0])
        seg_e1 = float(np.mean(e1[s0:s1]))
        if r_id not in seen_regimes:
            first_visit_errs.append(seg_e1)
            seen_regimes.add(r_id)
        else:
            revisit_errs.append(seg_e1)

        if idx > 0:  # Measure post-switch recovery after actual switches
            seg_persist = float(np.mean((u_next[s0:s1] - u_t[s0:s1]) ** 2))
            thresh = 0.25 * seg_persist
            recovered = np.where(e1_roll[s0:s1] <= thresh)[0]
            recovery_steps.append(int(recovered[0]) if len(recovered) > 0 else (s1 - s0))

    # Timescale separation metrics (evaluated on second half after initial burn-in)
    rel_vel_x1 = float(np.mean(dx1_norm[start:] / (x1_norm[start:] + 1e-6)))
    rel_vel_x2 = float(np.mean(dx2_norm[start:] / (x2_norm[start:] + 1e-6)))
    vel_ratio_x2_over_x1 = rel_vel_x2 / max(rel_vel_x1, 1e-12)

    tau_half_x1, acf_x1 = autocorrelation_half_life(x1[start:], dt=dt, max_lag=120)
    tau_half_x2, acf_x2 = autocorrelation_half_life(x2[start:], dt=dt, max_lag=120)
    tau_ratio_x2_over_x1 = tau_half_x2 / max(tau_half_x1, 1e-12)

    centroid_x1 = spectral_centroid(x1[start:], dt=dt)
    centroid_x2 = spectral_centroid(x2[start:], dt=dt)

    # Linear and quadratic (energy) regime decoding accuracy (fit on first 60%, test on last 40%)
    probe_u = linear_regime_probe(u_t, regimes, split_frac=0.6)
    probe_x1 = linear_regime_probe(x1, regimes, split_frac=0.6)
    probe_x2 = linear_regime_probe(x2, regimes, split_frac=0.6)
    probe_u_quad = linear_regime_probe(np.hstack([u_t, u_t**2]), regimes, split_frac=0.6)
    probe_x1_quad = linear_regime_probe(np.hstack([x1, x1**2]), regimes, split_frac=0.6)
    probe_x2_quad = linear_regime_probe(np.hstack([x2, x2**2]), regimes, split_frac=0.6)

    return {
        "num_steps": int(n),
        "num_switches": int(len(switch_indices)),
        "u_persist_mse_all": u_persist_all,
        "u_persist_mse_tail": u_persist_tail,
        "e1_mse_all": e1_mean_all,
        "e1_mse_tail": e1_mean_tail,
        "e1_skill_tail": e1_skill_tail,
        "x1_persist_mse_tail": x1_persist_tail,
        "e2_mse_all": e2_mean_all,
        "e2_mse_tail": e2_mean_tail,
        "e2_skill_tail": e2_skill_tail,
        "mean_recovery_steps": float(np.mean(recovery_steps)) if recovery_steps else 0.0,
        "median_recovery_steps": float(np.median(recovery_steps)) if recovery_steps else 0.0,
        "first_visit_e1_mean": float(np.mean(first_visit_errs)) if first_visit_errs else 0.0,
        "revisit_e1_mean": float(np.mean(revisit_errs)) if revisit_errs else 0.0,
        "rel_velocity_x1": rel_vel_x1,
        "rel_velocity_x2": rel_vel_x2,
        "velocity_ratio_x2_over_x1": vel_ratio_x2_over_x1,
        "acf_half_life_x1_s": tau_half_x1,
        "acf_half_life_x2_s": tau_half_x2,
        "acf_ratio_x2_over_x1": tau_ratio_x2_over_x1,
        "spectral_centroid_x1_hz": centroid_x1,
        "spectral_centroid_x2_hz": centroid_x2,
        "regime_probe_acc_u": probe_u,
        "regime_probe_acc_x1": probe_x1,
        "regime_probe_acc_x2": probe_x2,
        "regime_probe_quad_acc_u": probe_u_quad,
        "regime_probe_quad_acc_x1": probe_x1_quad,
        "regime_probe_quad_acc_x2": probe_x2_quad,
        "_acf_x1": acf_x1,
        "_acf_x2": acf_x2,
    }


def plot_regime_sine_diagnostics(
    history: dict[str, np.ndarray],
    metrics: dict[str, Any],
    dt: float,
    output_path: str | Path,
) -> Path:
    """Save a 3x2 diagnostic figure summarizing adaptation and timescale separation."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t = history["t"]
    u_next = history["u_next"][:, 0]
    u_pred = history["u_pred"][:, 0]
    e1 = history["e1"]
    e2 = history["e2"]
    x1 = history["x1"]
    x2 = history["x2"]
    regimes = history["regime"]

    n = len(e1)
    start = n // 2
    switches = np.where(regimes[1:] != regimes[:-1])[0] + 1

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), constrained_layout=True)

    # 1. Online signal tracking around the final 3 regime segments
    ax = axes[0, 0]
    if len(switches) >= 3:
        z0 = max(0, int(switches[-3]) - 30)
    else:
        z0 = max(0, n - 600)
    ax.plot(t[z0:], u_next[z0:], label="True u(t+dt)", color="#1f77b4", lw=1.4)
    ax.plot(t[z0:], u_pred[z0:], label="Pred g1(x1)", color="#ff7f0e", lw=1.1, ls="--")
    for sw in switches:
        if sw >= z0:
            ax.axvline(t[sw], color="gray", ls=":", alpha=0.6)
    ax.set_title("Online Tracking Across Regime Switches (Tail Window)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("u")
    ax.legend(loc="upper right")

    # 2. Rolling online local errors e1 & e2 (log scale)
    ax = axes[0, 1]
    ax.semilogy(t, rolling_mean(e1, 25) + 1e-12, label="e1 (Layer 1 MSE)", color="#1f77b4")
    ax.semilogy(t, rolling_mean(e2, 25) + 1e-12, label="e2 (Layer 2 MSE)", color="#2ca02c")
    ax.axhline(
        metrics["u_persist_mse_tail"],
        color="#1f77b4",
        ls="--",
        alpha=0.6,
        label="u persistence",
    )
    ax.axhline(
        metrics["x1_persist_mse_tail"],
        color="#2ca02c",
        ls="--",
        alpha=0.6,
        label="x1 persistence",
    )
    for sw in switches:
        ax.axvline(t[sw], color="gray", ls=":", alpha=0.35)
    ax.set_title("Online Local Predictive Coding Losses (Rolling 25-step)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MSE (log scale)")
    ax.legend(loc="upper right", fontsize=8)

    # 3. Autocorrelation comparison
    ax = axes[1, 0]
    acf_x1 = metrics["_acf_x1"]
    acf_x2 = metrics["_acf_x2"]
    lags_s = np.arange(len(acf_x1)) * dt
    ax.plot(lags_s, acf_x1, label=f"x1 (t1/2={metrics['acf_half_life_x1_s']:.2f}s)", color="#1f77b4")
    ax.plot(lags_s, acf_x2, label=f"x2 (t1/2={metrics['acf_half_life_x2_s']:.2f}s)", color="#d62728")
    ax.axhline(0.5, color="gray", ls="--", alpha=0.5)
    ax.set_title("State Autocorrelation Decay (Second Half)")
    ax.set_xlabel("Lag (s)")
    ax.set_ylabel("Mean Autocorrelation")
    ax.legend()

    # 4. Normalized Power Spectral Density
    ax = axes[1, 1]
    f1, p1 = compute_psd(x1[start:], dt=dt)
    f2, p2 = compute_psd(x2[start:], dt=dt)
    p1_n = p1 / (np.max(p1) + 1e-12)
    p2_n = p2 / (np.max(p2) + 1e-12)
    mask = f1 <= 3.0
    ax.plot(
        f1[mask],
        p1_n[mask],
        label=f"x1 (centroid={metrics['spectral_centroid_x1_hz']:.2f}Hz)",
        color="#1f77b4",
    )
    ax.plot(
        f2[mask],
        p2_n[mask],
        label=f"x2 (centroid={metrics['spectral_centroid_x2_hz']:.2f}Hz)",
        color="#d62728",
    )
    ax.set_title("Normalized Power Spectral Density (0–3 Hz)")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized Power")
    ax.legend()

    # 5. PCA of x1 colored by regime
    regime_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
    unique_regimes = np.unique(regimes[start:])

    ax = axes[2, 0]
    p_x1 = pca_2d(x1[start:])
    for r_id in unique_regimes:
        m = regimes[start:] == r_id
        ax.scatter(
            p_x1[m, 0],
            p_x1[m, 1],
            color=regime_colors[int(r_id) % len(regime_colors)],
            s=8,
            alpha=0.55,
            label=f"Regime {int(r_id)}",
        )
    ax.set_title(
        f"x1 2D PCA (Lin: {metrics['regime_probe_acc_x1']:.1%}, Quad: {metrics['regime_probe_quad_acc_x1']:.1%})"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="upper right", markerscale=2.0, fontsize=8)

    # 6. PCA of x2 colored by regime
    ax = axes[2, 1]
    p_x2 = pca_2d(x2[start:])
    for r_id in unique_regimes:
        m = regimes[start:] == r_id
        ax.scatter(
            p_x2[m, 0],
            p_x2[m, 1],
            color=regime_colors[int(r_id) % len(regime_colors)],
            s=8,
            alpha=0.55,
            label=f"Regime {int(r_id)}",
        )
    ax.set_title(
        f"x2 2D PCA (Lin: {metrics['regime_probe_acc_x2']:.1%}, Quad: {metrics['regime_probe_quad_acc_x2']:.1%})"
    )
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend(loc="upper right", markerscale=2.0, fontsize=8)

    fig.suptitle("Hierarchical Continuous-Time PCN — Benchmark 1 (Regime-Switching Sine)", fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def linear_state_probe(
    features: np.ndarray,
    targets: np.ndarray,
    split_frac: float = 0.6,
    reg: float = 1e-2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fit frozen ridge regressor on first `split_frac` and evaluate R^2 on held-out tail.

    Returns (r2_per_dim, y_true_test, y_pred_test).
    """
    x = np.asarray(features, dtype=np.float64)
    y = np.asarray(targets, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    if y.ndim == 1:
        y = y[:, None]

    n = len(x)
    split = int(n * split_frac)
    x_tr, x_te = x[:split], x[split:]
    y_tr, y_te = y[:split], y[split:]

    mean = x_tr.mean(axis=0, keepdims=True)
    std = x_tr.std(axis=0, keepdims=True) + 1e-6
    x_tr_n = np.hstack([(x_tr - mean) / std, np.ones((len(x_tr), 1))])
    x_te_n = np.hstack([(x_te - mean) / std, np.ones((len(x_te), 1))])

    d = x_tr_n.shape[1]
    reg_mat = reg * np.eye(d)
    reg_mat[-1, -1] = 0.0
    w = np.linalg.solve(x_tr_n.T @ x_tr_n + reg_mat, x_tr_n.T @ y_tr)
    pred = x_te_n @ w

    ss_res = np.sum((y_te - pred) ** 2, axis=0)
    ss_tot = np.sum((y_te - y_te.mean(axis=0, keepdims=True)) ** 2, axis=0) + 1e-12
    r2 = 1.0 - ss_res / ss_tot
    return r2, y_te, pred


def compute_lorenz_metrics(
    history: dict[str, np.ndarray],
    dt: float,
    eval_start_frac: float = 0.5,
    layer2_horizon: int = 1,
    eval_history: dict[str, np.ndarray] | None = None,
    eval_burn_in: int = 200,
    probe_reg: float = 1.0,
) -> dict[str, Any]:
    """Compute online prediction skill, frozen hidden-state (y, z) reconstruction R^2, and timescales.

    If `eval_history` (a frozen-weight rollout on an unseen Lorenz trajectory) is provided,
    hidden-state reconstruction probes and timescale diagnostics are evaluated there to avoid
    non-stationary online weight-drift artifacts.
    """
    u_t = history["u_t"]
    u_next = history["u_next"]
    e1 = history["e1"]
    e2 = history["e2"]
    x1 = history["x1"]
    x2 = history["x2"]

    n = len(e1)
    start = int(n * eval_start_frac)
    h = max(1, int(layer2_horizon))

    u_persist_tail = float(np.mean((u_next[start:] - u_t[start:]) ** 2))
    x1_persist_tail = float(np.mean((x1[start + h :] - x1[start : n - h]) ** 2))
    e1_tail = float(np.mean(e1[start:]))
    e2_tail = float(np.mean(e2[start:]))

    e1_skill_tail = 1.0 - e1_tail / max(u_persist_tail, 1e-12)
    e2_skill_tail = 1.0 - e2_tail / max(x1_persist_tail, 1e-12)

    # Choose source for hidden-state reconstruction probes (frozen eval rollout if supplied)
    if eval_history is not None:
        b = min(eval_burn_in, len(eval_history["e1"]) // 4)
        u_s = eval_history["u_t"][b:]
        x1_s = eval_history["x1"][b:]
        x2_s = eval_history["x2"][b:]
        hid_s = eval_history["hidden"][b:]
        t_s = eval_history["t"][b:]
        dx1_s = eval_history["dx1_norm"][b:]
        dx2_s = eval_history["dx2_norm"][b:]
        x1n_s = eval_history["x1_norm"][b:]
        x2n_s = eval_history["x2_norm"][b:]
        u_pers_ev = float(np.mean((eval_history["u_next"][b:] - eval_history["u_t"][b:]) ** 2))
        e1_ev = float(np.mean(eval_history["e1"][b:]))
        eval_e1_skill = 1.0 - e1_ev / max(u_pers_ev, 1e-12)
    else:
        u_s = u_t[start:]
        x1_s = x1[start:]
        x2_s = x2[start:]
        hid_s = history["hidden"][start:]
        t_s = history["t"][start:]
        dx1_s = history["dx1_norm"][start:]
        dx2_s = history["dx2_norm"][start:]
        x1n_s = history["x1_norm"][start:]
        x2n_s = history["x2_norm"][start:]
        e1_ev = e1_tail
        eval_e1_skill = e1_skill_tail

    r2_u_lin, y_te, _ = linear_state_probe(u_s, hid_s, split_frac=0.6, reg=probe_reg)
    r2_x1_lin, _, pred_x1_lin = linear_state_probe(x1_s, hid_s, split_frac=0.6, reg=probe_reg)
    r2_x2_lin, _, pred_x2_lin = linear_state_probe(x2_s, hid_s, split_frac=0.6, reg=probe_reg)
    r2_both_lin, _, _ = linear_state_probe(np.hstack([x1_s, x2_s]), hid_s, split_frac=0.6, reg=probe_reg)

    r2_u_quad, _, _ = linear_state_probe(np.hstack([u_s, u_s**2]), hid_s, split_frac=0.6, reg=probe_reg)
    r2_x1_quad, _, pred_x1_quad = linear_state_probe(
        np.hstack([x1_s, x1_s**2]), hid_s, split_frac=0.6, reg=probe_reg
    )
    r2_x2_quad, _, pred_x2_quad = linear_state_probe(
        np.hstack([x2_s, x2_s**2]), hid_s, split_frac=0.6, reg=probe_reg
    )

    rel_vel_x1 = float(np.mean(dx1_s / (x1n_s + 1e-6)))
    rel_vel_x2 = float(np.mean(dx2_s / (x2n_s + 1e-6)))
    tau_x1, acf_x1 = autocorrelation_half_life(x1_s, dt=dt, max_lag=150)
    tau_x2, acf_x2 = autocorrelation_half_life(x2_s, dt=dt, max_lag=150)
    cent_x1 = spectral_centroid(x1_s, dt=dt)
    cent_x2 = spectral_centroid(x2_s, dt=dt)

    return {
        "num_steps": int(n),
        "u_persist_mse_tail": u_persist_tail,
        "e1_mse_all": float(np.mean(e1)),
        "e1_mse_tail": e1_tail,
        "e1_skill_tail": e1_skill_tail,
        "eval_e1_mse": e1_ev,
        "eval_e1_skill": eval_e1_skill,
        "x1_persist_mse_tail": x1_persist_tail,
        "e2_mse_all": float(np.mean(e2)),
        "e2_mse_tail": e2_tail,
        "e2_skill_tail": e2_skill_tail,
        "r2_u_lin": {"x": float(r2_u_lin[0]), "y": float(r2_u_lin[1]), "z": float(r2_u_lin[2])},
        "r2_x1_lin": {"x": float(r2_x1_lin[0]), "y": float(r2_x1_lin[1]), "z": float(r2_x1_lin[2])},
        "r2_x2_lin": {"x": float(r2_x2_lin[0]), "y": float(r2_x2_lin[1]), "z": float(r2_x2_lin[2])},
        "r2_both_lin": {
            "x": float(r2_both_lin[0]),
            "y": float(r2_both_lin[1]),
            "z": float(r2_both_lin[2]),
        },
        "r2_u_quad": {"x": float(r2_u_quad[0]), "y": float(r2_u_quad[1]), "z": float(r2_u_quad[2])},
        "r2_x1_quad": {"x": float(r2_x1_quad[0]), "y": float(r2_x1_quad[1]), "z": float(r2_x1_quad[2])},
        "r2_x2_quad": {"x": float(r2_x2_quad[0]), "y": float(r2_x2_quad[1]), "z": float(r2_x2_quad[2])},
        "rel_velocity_x1": rel_vel_x1,
        "rel_velocity_x2": rel_vel_x2,
        "velocity_ratio_x2_over_x1": rel_vel_x2 / max(rel_vel_x1, 1e-12),
        "acf_half_life_x1_s": tau_x1,
        "acf_half_life_x2_s": tau_x2,
        "acf_ratio_x2_over_x1": tau_x2 / max(tau_x1, 1e-12),
        "spectral_centroid_x1_hz": cent_x1,
        "spectral_centroid_x2_hz": cent_x2,
        "_test_t": t_s[int(len(hid_s) * 0.6) :],
        "_test_true": y_te,
        "_test_pred_x1": pred_x1_lin,
        "_test_pred_x2": pred_x2_lin,
        "_test_pred_x1_quad": pred_x1_quad,
        "_test_pred_x2_quad": pred_x2_quad,
        "_acf_x1": acf_x1,
        "_acf_x2": acf_x2,
    }


def plot_lorenz_diagnostics(
    history: dict[str, np.ndarray],
    metrics: dict[str, Any],
    dt: float,
    output_path: str | Path,
) -> Path:
    """Save a 3x2 diagnostic figure showing Lorenz prediction and hidden (y, z) reconstruction."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t = history["t"]
    u_next = history["u_next"][:, 0]
    u_pred = history["u_pred"][:, 0]
    e1 = history["e1"]
    e2 = history["e2"]

    t_te = metrics["_test_t"]
    y_te = metrics["_test_true"]
    p1 = metrics["_test_pred_x1"]
    p2 = metrics["_test_pred_x2"]
    p1q = metrics["_test_pred_x1_quad"]
    p2q = metrics["_test_pred_x2_quad"]

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), constrained_layout=True)

    # 1. Online tracking of observed x(t + dt)
    ax = axes[0, 0]
    win = min(600, len(t))
    ax.plot(t[-win:], u_next[-win:], label="True x(t+dt)", color="#1f77b4", lw=1.4)
    ax.plot(t[-win:], u_pred[-win:], label="Pred g1(x1)", color="#ff7f0e", lw=1.1, ls="--")
    ax.set_title(f"Observed x(t+dt) Tracking (Tail Skill: {metrics['e1_skill_tail']:.2%})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("x (standardized)")
    ax.legend(loc="upper right")

    # 2. Online local losses
    ax = axes[0, 1]
    ax.semilogy(t, rolling_mean(e1, 40) + 1e-12, label="e1 (Layer 1 MSE)", color="#1f77b4")
    ax.semilogy(t, rolling_mean(e2, 40) + 1e-12, label="e2 (Layer 2 MSE)", color="#2ca02c")
    ax.axhline(metrics["u_persist_mse_tail"], color="#1f77b4", ls="--", alpha=0.55, label="x persistence")
    ax.axhline(metrics["x1_persist_mse_tail"], color="#2ca02c", ls="--", alpha=0.55, label="x1 persistence")
    ax.set_title("Online Local Predictive Coding Losses (Rolling 40-step)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MSE (log scale)")
    ax.legend(loc="upper right", fontsize=8)

    # 3. Hidden y(t) linear reconstruction on held-out tail
    ax = axes[1, 0]
    zwin = min(500, len(t_te))
    ax.plot(t_te[-zwin:], y_te[-zwin:, 1], label="True hidden y(t)", color="black", lw=1.5)
    ax.plot(
        t_te[-zwin:],
        p1[-zwin:, 1],
        label=f"From x1 (R²={metrics['r2_x1_lin']['y']:.3f})",
        color="#1f77b4",
        lw=1.1,
        ls="--",
    )
    ax.plot(
        t_te[-zwin:],
        p2[-zwin:, 1],
        label=f"From x2 (R²={metrics['r2_x2_lin']['y']:.3f})",
        color="#d62728",
        lw=1.0,
        ls=":",
    )
    ax.set_title("Held-Out Linear Reconstruction of Unobserved y(t)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("y (standardized)")
    ax.legend(loc="upper right", fontsize=8)

    # 4. Hidden z(t) quadratic reconstruction on held-out tail (z is quadratic in x/y symmetry)
    ax = axes[1, 1]
    ax.plot(t_te[-zwin:], y_te[-zwin:, 2], label="True hidden z(t)", color="black", lw=1.5)
    ax.plot(
        t_te[-zwin:],
        p1q[-zwin:, 2],
        label=f"From x1 quad (R²={metrics['r2_x1_quad']['z']:.3f})",
        color="#1f77b4",
        lw=1.1,
        ls="--",
    )
    ax.plot(
        t_te[-zwin:],
        p2q[-zwin:, 2],
        label=f"From x2 quad (R²={metrics['r2_x2_quad']['z']:.3f})",
        color="#d62728",
        lw=1.0,
        ls=":",
    )
    ax.set_title("Held-Out Reconstruction of Unobserved z(t) (Quadratic Probe)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("z (standardized)")
    ax.legend(loc="upper right", fontsize=8)

    # 5. Butterfly (x, z) reconstructed from x1
    ax = axes[2, 0]
    ax.plot(y_te[:, 0], y_te[:, 2], color="lightgray", lw=1.2, label="True Lorenz (x, z)")
    ax.plot(p1q[:, 0], p1q[:, 2], color="#1f77b4", lw=0.9, alpha=0.85, label="Quad probe from x1")
    ax.set_title(
        f"Butterfly from x1  (Lin y={metrics['r2_x1_lin']['y']:.3f}, Quad z={metrics['r2_x1_quad']['z']:.3f})"
    )
    ax.set_xlabel("x (standardized)")
    ax.set_ylabel("z (standardized)")
    ax.legend(loc="upper right", fontsize=8)

    # 6. Butterfly (x, z) reconstructed from x2
    ax = axes[2, 1]
    ax.plot(y_te[:, 0], y_te[:, 2], color="lightgray", lw=1.2, label="True Lorenz (x, z)")
    ax.plot(p2q[:, 0], p2q[:, 2], color="#d62728", lw=0.9, alpha=0.85, label="Quad probe from x2")
    ax.set_title(
        f"Butterfly from x2  (Lin y={metrics['r2_x2_lin']['y']:.3f}, Quad z={metrics['r2_x2_quad']['z']:.3f})"
    )
    ax.set_xlabel("x (standardized)")
    ax.set_ylabel("z (standardized)")
    ax.legend(loc="upper right", fontsize=8)

    fig.suptitle("Hierarchical Continuous-Time PCN — Benchmark 2 (Partially Observed Lorenz-63)", fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def _bucket_stats(
    e1: np.ndarray,
    u_t: np.ndarray,
    u_next: np.ndarray,
    dts: np.ndarray,
    lo: float,
    hi: float,
) -> dict[str, float]:
    mask = (dts >= lo) & (dts < hi)
    count = int(np.sum(mask))
    if count == 0:
        return {"count": 0, "e1_mse": 0.0, "persist_mse": 0.0, "skill": 0.0}
    mse = float(np.mean(e1[mask]))
    pers = float(np.mean((u_next[mask] - u_t[mask]) ** 2))
    return {
        "count": count,
        "e1_mse": mse,
        "persist_mse": pers,
        "skill": 1.0 - mse / max(pers, 1e-12),
    }


def compute_telemetry_metrics(
    history: dict[str, np.ndarray],
    eval_start_frac: float = 0.5,
    layer2_horizon: int = 1,
    eval_history: dict[str, np.ndarray] | None = None,
    eval_burn_in: int = 150,
) -> dict[str, Any]:
    """Compute overall and dt-stratified metrics for Benchmark 3 irregular telemetry."""
    u_t = history["u_t"]
    u_next = history["u_next"]
    dts = history["dt"]
    e1 = history["e1"]
    e2 = history["e2"]
    x1 = history["x1"]
    x2 = history["x2"]

    n = len(e1)
    start = int(n * eval_start_frac)
    h = max(1, int(layer2_horizon))

    u_persist_tail = float(np.mean((u_next[start:] - u_t[start:]) ** 2))
    x1_persist_tail = float(np.mean((x1[start + h :] - x1[start : n - h]) ** 2))
    e1_tail = float(np.mean(e1[start:]))
    e2_tail = float(np.mean(e2[start:]))

    e1_skill_tail = 1.0 - e1_tail / max(u_persist_tail, 1e-12)
    e2_skill_tail = 1.0 - e2_tail / max(x1_persist_tail, 1e-12)

    dt_buckets_online = {
        "short_lt_30ms": _bucket_stats(e1[start:], u_t[start:], u_next[start:], dts[start:], 0.0, 0.03),
        "med_30_100ms": _bucket_stats(e1[start:], u_t[start:], u_next[start:], dts[start:], 0.03, 0.10),
        "long_ge_100ms": _bucket_stats(e1[start:], u_t[start:], u_next[start:], dts[start:], 0.10, 10.0),
    }

    if eval_history is not None:
        b = min(eval_burn_in, len(eval_history["e1"]) // 4)
        ev_u = eval_history["u_t"][b:]
        ev_un = eval_history["u_next"][b:]
        ev_dt = eval_history["dt"][b:]
        ev_e1 = eval_history["e1"][b:]
        ev_x1 = eval_history["x1"][b:]
        ev_x2 = eval_history["x2"][b:]
        ev_reg = eval_history["regime"][b:]
        ev_pers = float(np.mean((ev_un - ev_u) ** 2))
        ev_mse = float(np.mean(ev_e1))
        ev_skill = 1.0 - ev_mse / max(ev_pers, 1e-12)
        dt_buckets_eval = {
            "short_lt_30ms": _bucket_stats(ev_e1, ev_u, ev_un, ev_dt, 0.0, 0.03),
            "med_30_100ms": _bucket_stats(ev_e1, ev_u, ev_un, ev_dt, 0.03, 0.10),
            "long_ge_100ms": _bucket_stats(ev_e1, ev_u, ev_un, ev_dt, 0.10, 10.0),
        }
        probe_u = linear_regime_probe(ev_u, ev_reg, split_frac=0.6, reg=1.0)
        probe_x1 = linear_regime_probe(ev_x1, ev_reg, split_frac=0.6, reg=1.0)
        probe_x2 = linear_regime_probe(ev_x2, ev_reg, split_frac=0.6, reg=1.0)
        probe_both = linear_regime_probe(np.hstack([ev_x1, ev_x2]), ev_reg, split_frac=0.6, reg=1.0)
    else:
        ev_mse = e1_tail
        ev_skill = e1_skill_tail
        dt_buckets_eval = dt_buckets_online
        reg_s = history["regime"][start:]
        probe_u = linear_regime_probe(u_t[start:], reg_s, split_frac=0.6, reg=1.0)
        probe_x1 = linear_regime_probe(x1[start:], reg_s, split_frac=0.6, reg=1.0)
        probe_x2 = linear_regime_probe(x2[start:], reg_s, split_frac=0.6, reg=1.0)
        probe_both = linear_regime_probe(
            np.hstack([x1[start:], x2[start:]]), reg_s, split_frac=0.6, reg=1.0
        )

    return {
        "num_steps": int(n),
        "dt_mean": float(np.mean(dts)),
        "dt_median": float(np.median(dts)),
        "dt_min": float(np.min(dts)),
        "dt_max": float(np.max(dts)),
        "u_persist_mse_tail": u_persist_tail,
        "e1_mse_all": float(np.mean(e1)),
        "e1_mse_tail": e1_tail,
        "e1_skill_tail": e1_skill_tail,
        "eval_e1_mse": ev_mse,
        "eval_e1_skill": ev_skill,
        "x1_persist_mse_tail": x1_persist_tail,
        "e2_mse_all": float(np.mean(e2)),
        "e2_mse_tail": e2_tail,
        "e2_skill_tail": e2_skill_tail,
        "dt_buckets_online": dt_buckets_online,
        "dt_buckets_eval": dt_buckets_eval,
        "gait_probe_acc_u": probe_u,
        "gait_probe_acc_x1": probe_x1,
        "gait_probe_acc_x2": probe_x2,
        "gait_probe_acc_both": probe_both,
    }


def plot_telemetry_diagnostics(
    history: dict[str, np.ndarray],
    metrics: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Save a 3x2 diagnostic figure for Benchmark 3 irregular 6-DoF walker telemetry."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t = history["t"]
    dts = history["dt"]
    u_next = history["u_next"]
    u_pred = history["u_pred"]
    u_t = history["u_t"]
    e1 = history["e1"]
    e2 = history["e2"]
    x1 = history["x1"]
    x2 = history["x2"]
    regimes = history["regime"]
    n = len(e1)
    start = n // 2

    fig, axes = plt.subplots(3, 2, figsize=(14, 12), constrained_layout=True)

    # 1. Irregular multi-joint tracking (Right Hip + Right Knee) in tail window
    ax = axes[0, 0]
    w = min(220, n)
    t_w = t[-w:]
    ax.plot(t_w, u_next[-w:, 2], color="#1f77b4", lw=1.1, alpha=0.6)
    ax.scatter(t_w, u_next[-w:, 2], color="#1f77b4", s=14, label="True r_hip (samples)")
    ax.plot(t_w, u_pred[-w:, 2], color="#ff7f0e", lw=1.2, ls="--", label="Pred r_hip")
    ax.plot(t_w, u_next[-w:, 3] - 3.2, color="#2ca02c", lw=1.1, alpha=0.6)
    ax.scatter(t_w, u_next[-w:, 3] - 3.2, color="#2ca02c", s=14, label="True r_knee (-3.2)")
    ax.plot(t_w, u_pred[-w:, 3] - 3.2, color="#d62728", lw=1.2, ls="--", label="Pred r_knee")
    # Highlight long dropout gaps >= 0.12s
    for idx in range(n - w, n):
        if dts[idx] >= 0.12:
            ax.axvspan(t[idx], t[idx] + dts[idx], color="gold", alpha=0.22)
    ax.set_title("Irregularly Sampled Joint Tracking (Yellow = Packet-Drop Gaps ≥ 120ms)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Joint Angle (std, offset)")
    ax.legend(loc="upper right", fontsize=7.5)

    # 2. Online local predictive coding losses
    ax = axes[0, 1]
    ax.semilogy(t, rolling_mean(e1, 30) + 1e-12, label="e1 (Layer 1 MSE)", color="#1f77b4")
    ax.semilogy(t, rolling_mean(e2, 30) + 1e-12, label="e2 (Layer 2 MSE)", color="#2ca02c")
    ax.axhline(metrics["u_persist_mse_tail"], color="#1f77b4", ls="--", alpha=0.55, label="u persistence")
    ax.axhline(metrics["x1_persist_mse_tail"], color="#2ca02c", ls="--", alpha=0.55, label="x1 persistence")
    ax.set_title(f"Online Losses (Tail e1 Skill: {metrics['e1_skill_tail']:.1%})")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MSE (log scale)")
    ax.legend(loc="upper right", fontsize=8)

    # 3. Prediction MSE vs gap size dt_k
    ax = axes[1, 0]
    edges = np.array([0.005, 0.02, 0.035, 0.055, 0.08, 0.12, 0.18, 0.25])
    centers, e1_bins, pers_bins = [], [], []
    dt_s, e1_s, ut_s, un_s = dts[start:], e1[start:], u_t[start:], u_next[start:]
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (dt_s >= lo) & (dt_s < hi)
        if np.sum(m) >= 5:
            centers.append(0.5 * (lo + hi) * 1000.0)
            e1_bins.append(float(np.mean(e1_s[m])))
            pers_bins.append(float(np.mean((un_s[m] - ut_s[m]) ** 2)))
    ax.plot(centers, pers_bins, "o--", color="gray", label="Persistence MSE")
    ax.plot(centers, e1_bins, "o-", color="#1f77b4", lw=2.0, label="Continuous-Time PCN e1")
    ax.set_title("Error vs. Sampling Interval dt (Second Half)")
    ax.set_xlabel("Sampling Gap dt (ms)")
    ax.set_ylabel("Mean Squared Error")
    ax.legend()

    # 4. Distribution of irregular dt_k
    ax = axes[1, 1]
    ax.hist(dts * 1000.0, bins=40, color="#1f77b4", alpha=0.75, edgecolor="white", lw=0.4)
    ax.axvline(metrics["dt_median"] * 1000.0, color="#ff7f0e", ls="--", label=f"median={metrics['dt_median']*1000:.1f}ms")
    ax.axvline(100.0, color="#d62728", ls=":", label="100ms dropout threshold")
    ax.set_title("Irregular Telemetry Sampling Interval Distribution")
    ax.set_xlabel("Interval dt (ms)")
    ax.set_ylabel("Count")
    ax.legend()

    # 5 & 6. 2D PCA of x1 and x2 colored by gait regime
    gait_names = ["Slow Walk", "Brisk Stride", "Asym Recovery"]
    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]
    for ax_p, mat, name, acc in (
        (axes[2, 0], x1[start:], "x1", metrics["gait_probe_acc_x1"]),
        (axes[2, 1], x2[start:], "x2", metrics["gait_probe_acc_x2"]),
    ):
        proj = pca_2d(mat)
        for r_id in np.unique(regimes[start:]):
            m = regimes[start:] == r_id
            lbl = gait_names[int(r_id)] if int(r_id) < len(gait_names) else f"Regime {int(r_id)}"
            ax_p.scatter(proj[m, 0], proj[m, 1], s=6, alpha=0.5, color=colors[int(r_id) % len(colors)], label=lbl)
        ax_p.set_title(f"{name} 2D PCA (Gait Probe Acc: {acc:.1%})")
        ax_p.set_xlabel("PC1")
        ax_p.set_ylabel("PC2")
        ax_p.legend(loc="upper right", markerscale=2.0, fontsize=8)

    fig.suptitle("Hierarchical Continuous-Time PCN — Benchmark 3 (Irregular 6-DoF Walker Telemetry)", fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def compute_bouncing_ball_metrics(
    eval_history: dict[str, np.ndarray],
    occluder_x: tuple[float, float] = (-0.35, 0.35),
    burn_in: int = 150,
    probe_reg: float = 1.0,
) -> dict[str, Any]:
    """Compute visible, occluded blind-spot, re-emergence, and x2-memory metrics."""
    b = min(burn_in, len(eval_history["true_u_next"]) // 4)
    u_true = eval_history["true_u_next"][b:]
    u_pred = eval_history["u_pred"][b:]
    vis = eval_history["observed"][b:].astype(bool)
    vis_next = eval_history["next_observed"][b:].astype(bool)
    x1 = eval_history["x1"][b:]
    x2 = eval_history["x2"][b:]
    hidden = eval_history["hidden"][b:]  # [x, y, vx, vy]

    n = len(u_true)
    per_step_mse = np.mean((u_pred - u_true) ** 2, axis=1)

    # Build freeze-at-entry baseline (last visible position carried across occlusion)
    freeze_pred = np.empty_like(u_true)
    last_vis = u_true[0].copy()
    for i in range(n):
        if vis[i]:
            last_vis = eval_history["u_t"][b + i].copy()
        freeze_pred[i] = last_vis
    freeze_mse = np.mean((freeze_pred - u_true) ** 2, axis=1)

    occ_mask = ~vis_next
    vis_mask = vis_next
    reemerge_mask = (~vis) & vis_next

    vis_mse = float(np.mean(per_step_mse[vis_mask])) if np.any(vis_mask) else 0.0
    occ_mse = float(np.mean(per_step_mse[occ_mask])) if np.any(occ_mask) else 0.0
    occ_freeze = float(np.mean(freeze_mse[occ_mask])) if np.any(occ_mask) else 1e-12
    reem_mse = float(np.mean(per_step_mse[reemerge_mask])) if np.any(reemerge_mask) else 0.0
    reem_freeze = float(np.mean(freeze_mse[reemerge_mask])) if np.any(reemerge_mask) else 1e-12

    # Hidden trajectory memory probes strictly during occluded frames!
    occ_state_mask = ~vis
    if np.sum(occ_state_mask) >= 40:
        r2_x1_occ, _, _ = linear_state_probe(x1[occ_state_mask], hidden[occ_state_mask], split_frac=0.6, reg=probe_reg)
        r2_x2_occ, _, _ = linear_state_probe(x2[occ_state_mask], hidden[occ_state_mask], split_frac=0.6, reg=probe_reg)
        r2_both_occ, _, _ = linear_state_probe(
            np.hstack([x1[occ_state_mask], x2[occ_state_mask]]),
            hidden[occ_state_mask],
            split_frac=0.6,
            reg=probe_reg,
        )
    else:
        r2_x1_occ = np.zeros(4)
        r2_x2_occ = np.zeros(4)
        r2_both_occ = np.zeros(4)

    return {
        "eval_steps": int(n),
        "occluded_steps": int(np.sum(occ_mask)),
        "reemergence_events": int(np.sum(reemerge_mask)),
        "occluder_x": [float(occluder_x[0]), float(occluder_x[1])],
        "visible_mse": vis_mse,
        "occluded_mse": occ_mse,
        "occluded_freeze_mse": occ_freeze,
        "occluded_skill": 1.0 - occ_mse / max(occ_freeze, 1e-12),
        "reemergence_mse": reem_mse,
        "reemergence_freeze_mse": reem_freeze,
        "reemergence_skill": 1.0 - reem_mse / max(reem_freeze, 1e-12),
        "x1_occ_memory_r2": {
            "x": float(r2_x1_occ[0]),
            "y": float(r2_x1_occ[1]),
            "vx": float(r2_x1_occ[2]),
            "vy": float(r2_x1_occ[3]),
        },
        "x2_occ_memory_r2": {
            "x": float(r2_x2_occ[0]),
            "y": float(r2_x2_occ[1]),
            "vx": float(r2_x2_occ[2]),
            "vy": float(r2_x2_occ[3]),
        },
        "both_occ_memory_r2": {
            "x": float(r2_both_occ[0]),
            "y": float(r2_both_occ[1]),
            "vx": float(r2_both_occ[2]),
            "vy": float(r2_both_occ[3]),
        },
    }


def plot_bouncing_ball_diagnostics(
    train_history: dict[str, np.ndarray],
    eval_history: dict[str, np.ndarray],
    metrics: dict[str, Any],
    output_path: str | Path,
) -> Path:
    """Save a 2x2 diagnostic figure showing 2D blind-spot crossings and trajectory memory."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    occ_lo, occ_hi = metrics["occluder_x"]
    b = 150
    t_ev = eval_history["t"][b:]
    u_true = eval_history["true_u_next"][b:]
    u_pred = eval_history["u_pred"][b:]
    vis = eval_history["next_observed"][b:].astype(bool)

    fig, axes = plt.subplots(2, 2, figsize=(13, 10), constrained_layout=True)

    # 1. 2D Arena crossing trajectory (first 250 eval steps)
    ax = axes[0, 0]
    w = min(250, len(u_true))
    ax.axvspan(occ_lo, occ_hi, color="gray", alpha=0.35, label="Opaque Occluder")
    ax.plot(u_true[:w, 0], u_true[:w, 1], color="#1f77b4", lw=1.6, label="True Ball Path")
    ax.plot(u_pred[:w, 0], u_pred[:w, 1], color="#ff7f0e", lw=1.3, ls="--", label="Pred g1(x1)")
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.set_title(
        f"2D Arena Crossings (Occluded Skill: {metrics['occluded_skill']:.1%}, Re-emerge: {metrics['reemergence_skill']:.1%})"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right", fontsize=8)

    # 2. x(t) and y(t) across occlusions
    ax = axes[0, 1]
    w2 = min(300, len(t_ev))
    ax.plot(t_ev[:w2], u_true[:w2, 0], color="#1f77b4", lw=1.5, label="True x(t)")
    ax.plot(t_ev[:w2], u_pred[:w2, 0], color="#ff7f0e", lw=1.2, ls="--", label="Pred x")
    ax.plot(t_ev[:w2], u_true[:w2, 1] - 2.4, color="#2ca02c", lw=1.5, label="True y(t) (-2.4)")
    ax.plot(t_ev[:w2], u_pred[:w2, 1] - 2.4, color="#d62728", lw=1.2, ls="--", label="Pred y")
    for i in range(w2 - 1):
        if not vis[i]:
            ax.axvspan(t_ev[i], t_ev[i + 1], color="gray", alpha=0.22, lw=0)
    ax.set_title("Unseen Tracking Through Blind Spots (Gray = Zero Sensory Input)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (offset)")
    ax.legend(loc="upper right", fontsize=8)

    # 3. Online local losses
    ax = axes[1, 0]
    t_tr = train_history["t"]
    ax.semilogy(t_tr, rolling_mean(train_history["e1_true"], 40) + 1e-12, label="True pos MSE (incl. blind)", color="#1f77b4")
    ax.semilogy(t_tr, rolling_mean(train_history["e2"], 40) + 1e-12, label="e2 (Layer 2 MSE)", color="#2ca02c")
    ax.set_title("Online Training Losses (No e1 Supervision Inside Occluder)")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MSE (log)")
    ax.legend(loc="upper right", fontsize=8)

    # 4. Blind-spot memory R^2 bar chart (x, y, vx, vy during occluded frames only)
    ax = axes[1, 1]
    keys = ["x", "y", "vx", "vy"]
    idx = np.arange(len(keys))
    v1 = [metrics["x1_occ_memory_r2"][k] for k in keys]
    v2 = [metrics["x2_occ_memory_r2"][k] for k in keys]
    ax.bar(idx - 0.18, v1, width=0.35, color="#1f77b4", label="Layer 1 (x1)")
    ax.bar(idx + 0.18, v2, width=0.35, color="#d62728", label="Layer 2 (x2)")
    ax.set_xticks(idx)
    ax.set_xticklabels(keys)
    ax.set_ylim(0.0, 1.05)
    ax.set_title("Trajectory Memory R² Strictly During Occluded Frames")
    ax.set_ylabel("Held-Out Linear R²")
    ax.legend()

    fig.suptitle("Hierarchical Continuous-Time PCN — Benchmark 4 (Occluded Bouncing Balls)", fontsize=13)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path
