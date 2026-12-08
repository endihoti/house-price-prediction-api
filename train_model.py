"""Train the house price model and export the artifacts the API loads.

Dataset: California Housing (scikit-learn), 20,640 block groups, 8 features.
Target: median house value, converted from units of $100,000 to US dollars.

Outputs:
    model.pkl            trained model (joblib)
    model_metadata.json  feature order, RMSE, training date, version
"""
import json
from datetime import datetime, timezone

import joblib
import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

RANDOM_STATE = 42
MODEL_VERSION = "1.0.0"


def load_data():
    data = fetch_california_housing(as_frame=True)
    X = data.data
    y = data.target * 100_000  # convert to USD
    print(f"Loaded {len(X):,} rows, features: {list(X.columns)}")
    return X, y


def evaluate(name, model, X_test, y_test):
    pred = model.predict(X_test)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    mae = float(mean_absolute_error(y_test, pred))
    r2 = float(r2_score(y_test, pred))
    print(f"{name:<28} RMSE ${rmse:>9,.0f} | MAE ${mae:>9,.0f} | R2 {r2:.3f}")
    return {"rmse": rmse, "mae": mae, "r2": r2}


def main():
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE
    )

    # Baseline to show the final model adds value
    baseline = LinearRegression().fit(X_train, y_train)
    evaluate("Linear Regression (baseline)", baseline, X_test, y_test)

    model = HistGradientBoostingRegressor(
        max_iter=500, learning_rate=0.1, max_leaf_nodes=31,
        early_stopping=True, random_state=RANDOM_STATE,
    )
    model.fit(X_train, y_train)
    scores = evaluate("Gradient Boosting (final)", model, X_test, y_test)

    joblib.dump(model, "model.pkl")
    metadata = {
        "model_type": "HistGradientBoostingRegressor",
        "version": MODEL_VERSION,
        "features": list(X.columns),
        "training_date": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "rmse": round(scores["rmse"], 2),
        "mae": round(scores["mae"], 2),
        "r2": round(scores["r2"], 4),
        "description": "Gradient boosting model predicting median house value (USD) "
                       "for California block groups.",
    }
    with open("model_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)
    print("Saved model.pkl and model_metadata.json")


if __name__ == "__main__":
    main()
