import joblib
from pathlib import Path

import pandas as pd

DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / "house_model.pkl"
_cached_model = None
_cached_model_path = None


def load_model(model_path=None):
    global _cached_model, _cached_model_path
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found at {model_path}")
    if _cached_model is None or _cached_model_path != model_path:
        _cached_model = joblib.load(model_path)
        _cached_model_path = model_path
    return _cached_model


def predict_price(input_data, model_path=None):
    model = load_model(model_path)
    if isinstance(input_data, dict):
        input_df = pd.DataFrame([input_data])
    elif isinstance(input_data, pd.DataFrame):
        input_df = input_data.copy()
    else:
        raise TypeError("input_data must be a dict or pandas DataFrame")

    if hasattr(model, "feature_names_in_"):
        expected_features = list(model.feature_names_in_)
        input_df = input_df.reindex(columns=expected_features, fill_value=0)

    return model.predict(input_df)
