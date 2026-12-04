from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from huggingface_hub import hf_hub_download

if TYPE_CHECKING:
    from rfdetr import RFDETR, RFDETRInference

MODELS = {
    "detection": {
        "nano": "RFDETRNano",
        "small": "RFDETRSmall",
        "medium": "RFDETRMedium",
        "large": "RFDETRLarge",
    },
    "segmentation": {
        "nano": "RFDETRSegNano",
        "small": "RFDETRSegSmall",
        "medium": "RFDETRSegMedium",
        "large": "RFDETRSegLarge",
    },
    "keypoints": "RFDETRKeypointPreview",
}

HF_REPO_ID = "juancobos/mouselite"
WEIGHTS = {
    "detection": "mouselite-det-{size}.pth",
    "segmentation": "mouselite-seg-{size}.pth",
    "keypoints": "mouselite-keypoints.pth",
}

BASE = "base"  # rfdetr's own pretrained weights, the fine-tuning starting point
MOUSELITE = "mouselite"  # our fine-tuned weights from HF_REPO_ID


def build_model(
    kind: str,
    size: str = "medium",
    weights: str | Path = MOUSELITE,
    device: str | None = None,
) -> RFDETR:
    """Construct the rfdetr model with `weights`: BASE, MOUSELITE or a local checkpoint."""
    import rfdetr

    cls = getattr(rfdetr, MODELS[kind] if kind == "keypoints" else MODELS[kind][size])
    kwargs = {} if device in (None, "auto") else {"device": device}
    if weights == BASE:
        return cls(**kwargs)  # rfdetr downloads its default pretrain_weights itself
    if weights == MOUSELITE:
        weights = hf_hub_download(HF_REPO_ID, WEIGHTS[kind].format(size=size))
    return cls(pretrain_weights=str(weights), **kwargs)


def get_model(
    kind: str,
    size: str = "medium",
    checkpoint: str | Path | None = None,
    dtype: str = "float32",
    batch_size: int = 1,
    compile: bool = False,
    device: str | None = None,
) -> RFDETRInference:
    """Inference-ready model, using the mouselite weights unless `checkpoint` is given."""
    model = build_model(kind, size, weights=checkpoint or MOUSELITE, device=device)
    return model.inference(compile=compile, batch_size=batch_size, dtype=dtype)
