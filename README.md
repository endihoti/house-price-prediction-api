# House Price Prediction API

A **FastAPI** service that predicts the median house value of a California neighborhood (census block group). It loads a trained gradient boosting model at startup and validates every request with **Pydantic**.

## Model
| Model | RMSE | MAE | R² |
|---|---|---|---|
| Linear Regression (baseline) | $74,558 | $53,320 | 0.576 |
| **HistGradientBoostingRegressor (served)** | **$45,407** | **$30,154** | **0.843** |

- **Data:** California Housing dataset (20,640 block groups), 80/20 train/test split
- **Features:** median income, house age, average rooms, average bedrooms, population, average occupancy, latitude, longitude
- **Target:** median house value in USD

## Endpoints
| Method | Path | Description |
|---|---|---|
| GET | `/health` | Service status and whether the model is loaded |
| GET | `/model/info` | Model type, version, feature order, training date, RMSE |
| POST | `/predict` | Predicted house value for one block group |
| GET | `/docs` | Interactive Swagger documentation |

## Example
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"MedInc": 8.3, "HouseAge": 41, "AveRooms": 6.98, "AveBedrms": 1.02, "Population": 322, "AveOccup": 2.56, "Latitude": 37.88, "Longitude": -122.23}'
```
```json
{"predicted_price": 413122.15, "currency": "USD", "model_version": "1.0.0"}
```
Invalid input, such as a negative income, is rejected with HTTP 422.

## How to run
**With Docker**
```bash
docker build -t house-price-api .
docker run -p 8000:8000 house-price-api
```
**Without Docker**
```bash
pip install -r requirements.txt
uvicorn main:app --reload
```
Then open http://localhost:8000/docs.

**Retrain the model** (recreates `model.pkl` and `model_metadata.json`):
```bash
python train_model.py
```

## Project structure
| File | Purpose |
|---|---|
| `main.py` | FastAPI app and routes |
| `api.py` | Model loading, feature ordering and inference |
| `schemas.py` | Pydantic request and response models |
| `train_model.py` | Training script: baseline vs. gradient boosting, exports artifacts |
| `model.pkl`, `model_metadata.json` | Trained model and its metadata |
| `Dockerfile` | Container image for the API |

## Tools
Python, FastAPI, Pydantic, Uvicorn, scikit-learn, NumPy, joblib, Docker
