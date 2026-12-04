import shutil
import sys
import types

import numpy as np
import pytest
from huggingface_hub import constants

import mouselite.models
from mouselite.models import BASE, MODELS, build_model, get_model

ALL_MODELS = [
    (kind, size)
    for kind, sizes in MODELS.items()
    for size in (["medium"] if kind == "keypoints" else sizes)
]


@pytest.fixture(scope="module")
def hf_cache(tmp_path_factory):
    """A throwaway download cache, removed afterwards, so the user's cache is untouched."""
    cache = tmp_path_factory.mktemp("hf_cache")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(constants, "HF_HUB_CACHE", str(cache))
        yield cache
    shutil.rmtree(cache)


@pytest.mark.weights
@pytest.mark.parametrize(("kind", "size"), ALL_MODELS)
def test_mouselite_weights_load(hf_cache, kind: str, size: str) -> None:
    model = build_model(kind, size)
    assert model.class_names == ["mouse"]
    assert any(hf_cache.rglob("*.pth"))


class FakeRFDETR:
    pass


class FakeInference:
    def __init__(self, model):
        self.model = model


class FakeNano(FakeRFDETR):
    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def inference(self, **kwargs):
        return FakeInference(self)


@pytest.fixture
def fake_rfdetr(monkeypatch):
    """Stand-in rfdetr module and hub download, so no weights are fetched."""
    module = types.ModuleType("rfdetr")
    module.RFDETR = FakeRFDETR
    module.RFDETRInference = FakeInference
    module.RFDETRNano = FakeNano
    monkeypatch.setitem(sys.modules, "rfdetr", module)
    monkeypatch.setattr(mouselite.models, "hf_hub_download", lambda repo, name: f"/hub/{name}")
    return module


@pytest.mark.parametrize("weights", [BASE, mouselite.models.MOUSELITE, "local.pth"])
def test_device_is_forwarded(fake_rfdetr, weights) -> None:
    model = build_model("detection", "nano", weights=weights, device="cpu")
    assert isinstance(model, FakeRFDETR)
    assert model.kwargs["device"] == "cpu"


@pytest.mark.parametrize("device", [None, "auto"])
def test_device_defaults_to_rfdetr_choice(fake_rfdetr, device) -> None:
    model = build_model("detection", "nano", weights=BASE, device=device)
    assert "device" not in model.kwargs


def test_get_model_forwards_device(fake_rfdetr) -> None:
    predictor = get_model("detection", "nano", device="cpu")
    assert isinstance(predictor, FakeInference)
    assert predictor.model.kwargs == {
        "pretrain_weights": "/hub/mouselite-det-nano.pth",
        "device": "cpu",
    }


@pytest.mark.weights
@pytest.mark.parametrize(("kind", "size"), ALL_MODELS)
def test_mouselite_weights_load_on_cpu(hf_cache, kind: str, size: str) -> None:
    from rfdetr import RFDETR, RFDETRInference

    model = build_model(kind, size, device="cpu")
    assert isinstance(model, RFDETR)
    assert {p.device.type for p in model.model.model.parameters()} == {"cpu"}

    predictor = get_model(kind, size, device="cpu")
    assert isinstance(predictor, RFDETRInference)
    predictor.predict(np.zeros((240, 320, 3), dtype=np.uint8))
