import torch

from neurons.wm.models import MODEL_SPECS, build_model, n_params
from neurons.wm.protocol import evaluate, train_model


def _toy(K, D, A, N=24, T=60):
    g = torch.Generator().manual_seed(0)
    obs = torch.randn(N, T, K, D, generator=g).cumsum(1) * 0.1
    split = {"obs": obs, "vis": torch.ones(N, T, K), "valid": torch.ones(N, T, K),
             "act": torch.randn(N, T, A, generator=g), "lat": {"z": torch.randn(N, T, 2, generator=g)}}
    return {"name": "toy", "dt": 0.05, "K": K, "D": D, "A": A, "has_occlusion": False,
            "splits": {"train": split, "test": split}}


def test_all_models_shapes_and_param_matching():
    for K, D, A in ((1, 3, 2), (3, 2, 0)):
        for name in MODEL_SPECS:
            m = build_model(name, K, D, A, 0.05, target_params=30_000)
            assert abs(n_params(m) - 30_000) / 30_000 < 0.15, (name, n_params(m))
            obs, vis = torch.randn(2, 7, K, D), torch.ones(2, 7, K)
            pred, feats, aux = m.forward_sequence(obs, vis, torch.randn(2, 7, A), 0.05, return_feats=True)
            assert pred.shape == (2, 7, K, D) and feats.shape[:2] == (2, 7) and torch.isfinite(aux)


def test_train_and_evaluate_cpu():
    d = _toy(3, 2, 1)
    m = build_model("Slot-RepoPCN", 3, 2, 1, 0.05, target_params=20_000)
    info = train_model(m, d, torch.device("cpu"), steps=3, bs=4)
    assert not info["diverged"]
    res = evaluate(m, d, torch.device("cpu"))
    assert "nmse@8" in res and "probe_filt" in res
