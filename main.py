
from fastapi import FastAPI
import json

app = FastAPI(
    title="F1 Prediction API",
    description="F1 yarış sonuç tahmin servisi",
    version="1.0.0"
)

# Monza tahminlerini JSON dosyasından oku
with open("monza_prediction.json", "r", encoding="utf-8") as f:
    monza_prediction = json.load(f)


@app.get("/")
def home():
    return {
        "message": "F1 Prediction API çalışıyor!",
        "status": "ok"
    }


@app.get("/api/v1/predictions/monza")
def get_monza_prediction():

    return monza_prediction
