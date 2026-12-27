"""Chinese dialogue emotion, sarcasm and implied-hostility estimation."""

__all__ = ["Predictor"]


def __getattr__(name: str):
    if name == "Predictor":
        from .model import Predictor

        return Predictor
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
