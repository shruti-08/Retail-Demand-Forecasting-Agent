"""Reusable forecasting pipeline for the Retail Demand Forecasting project."""

__all__ = ["predict_next_28_days", "train_and_save_model"]


def __getattr__(name: str):
    """Load public functions lazily so ``python -m`` commands stay clean."""
    if name == "predict_next_28_days":
        from .predict import predict_next_28_days

        return predict_next_28_days
    if name == "train_and_save_model":
        from .train import train_and_save_model

        return train_and_save_model
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
