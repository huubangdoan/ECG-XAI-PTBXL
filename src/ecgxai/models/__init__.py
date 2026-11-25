"""Stage 05 models map z-scored float32 ECGs (B, 12, 1000) to logits (B, 5) in SUPERCLASSES order."""

from ecgxai.models.resnet1d import ResNet1D

_MODELS = {"ResNet1D": ResNet1D}


def build_model(name: str, params: dict) -> ResNet1D:
    """Instantiate the configured ECG model with its saved constructor parameters."""
    if name not in _MODELS:
        raise ValueError(f"model.name: unknown model {name!r}")
    return _MODELS[name](**params)
