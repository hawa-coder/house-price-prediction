from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import joblib

MODEL_TYPES = {
    "Random Forest": "house_model_rf.pkl",
    "Linear Regression": "house_model_lr.pkl",
}


def make_model(model_type="Random Forest"):
    if model_type == "Linear Regression":
        return LinearRegression()
    return RandomForestRegressor(n_estimators=100, random_state=42)


def train_and_save_model(X, y, model_type="Random Forest", model_path="models/house_model.pkl"):
    model = make_model(model_type)
    model.fit(X, y)
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)

    predictions = model.predict(X)
    mse = mean_squared_error(y, predictions)
    rmse = float(mse ** 0.5)
    metrics = {
        "rmse": rmse,
        "r2": float(r2_score(y, predictions)),
    }
    return model, metrics
