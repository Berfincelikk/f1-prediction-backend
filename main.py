from fastapi import FastAPI
import csv
import os

app = FastAPI(
    title="F1 Prediction API",
    description="2026 F1 yarış ve qualifying tahmin servisi",
    version="2.0.0"
)


# ============================================================
# CSV OKUMA
# ============================================================

def read_csv_file(filename):
    """
    CSV dosyasını okuyup liste halinde döndürür.
    """
    if not os.path.exists(filename):
        return []

    with open(filename, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        return list(reader)


# ============================================================
# TAHMİNLERİ YÜKLE
# ============================================================

race_prediction = read_csv_file(
    "f1_2026_R12_race_prediction.csv"
)

qualifying_prediction = read_csv_file(
    "f1_2026_R12_qualifying_prediction.csv"
)


# ============================================================
# ANA SAYFA
# ============================================================

@app.get("/")
def home():
    return {
        "message": "F1 Prediction API çalışıyor!",
        "status": "ok",
        "season": 2026,
        "round": 12
    }


# ============================================================
# API DURUMU
# ============================================================

@app.get("/api/status")
def status():

    return {
        "status": "ok",
        "season": 2026,
        "round": 12,
        "race_predictions": len(race_prediction),
        "qualifying_predictions": len(qualifying_prediction)
    }


# ============================================================
# R12 RACE TAHMİNİ
# ============================================================

@app.get("/api/v1/predictions/race/2026/12")
def get_race_prediction():

    return {
        "season": 2026,
        "round": 12,
        "type": "race",
        "predictions": race_prediction
    }


# ============================================================
# R12 QUALIFYING TAHMİNİ
# ============================================================

@app.get("/api/v1/predictions/qualifying/2026/12")
def get_qualifying_prediction():

    return {
        "season": 2026,
        "round": 12,
        "type": "qualifying",
        "predictions": qualifying_prediction
    }
