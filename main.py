from fastapi import FastAPI
import json

app = FastAPI(
    title="F1 Prediction API",
    description="2026 Formula 1 qualifying ve race tahmin servisi",
    version="1.0.0"
)

with open("monza_prediction.json", "r", encoding="utf-8") as f:
    prediction_data = json.load(f)


@app.get("/")
def home():
    return {
        "message": "F1 Prediction API çalışıyor!",
        "status": "ok",
        "season": prediction_data["season"],
        "round": prediction_data["round"]
    }


@app.get("/api/v1/predictions")
def get_predictions():
    return prediction_data


@app.get("/api/v1/predictions/qualifying")
def get_qualifying_prediction():
    return prediction_data["qualifying"]


@app.get("/api/v1/predictions/race")
def get_race_prediction():
    return prediction_data["race"]