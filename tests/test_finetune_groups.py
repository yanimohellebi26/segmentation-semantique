"""Taux d'apprentissage par groupe de l'affinage PTv3 (aucun GPU, faux modèle)."""

from types import SimpleNamespace

import pytest

pytest.importorskip("torch")
from segmentation3d.finetune import param_groups  # noqa: E402

NAMES = ("embedding.proj.weight", "enc.0.down.proj.weight", "enc.0.blocks.0.attn.qkv.weight", "enc.1.blocks.3.mlp.fc1.bias")


def model(names=NAMES):
    return SimpleNamespace(
        encoder=SimpleNamespace(named_parameters=lambda: [(n, n) for n in names]),
        head=SimpleNamespace(parameters=lambda: ["head"]),
    )


def test_pretrained_encoder_is_entirely_slow():
    slow, fast = param_groups(model(), 2e-3, 0.1, scratch=False)
    assert slow == {"params": list(NAMES), "lr": pytest.approx(2e-4)}
    assert fast == {"params": ["head"], "lr": 2e-3}


def test_from_scratch_only_the_blocks_are_slow():
    slow, fast = param_groups(model(), 2e-3, 0.1, scratch=True)
    assert slow["params"] == list(NAMES[2:]) and slow["lr"] == pytest.approx(2e-4)
    assert fast["params"] == ["head", *NAMES[:2]]


def test_unknown_layer_names_are_refused():
    with pytest.raises(ValueError):
        param_groups(model(("conv.weight",)), 2e-3, 0.1, scratch=True)
