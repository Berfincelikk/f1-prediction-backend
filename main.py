from fastapi import FastAPI, HTTPException
from pathlib import Path
import json


app = FastAPI(
    title="F1 Prediction API",
    description="2026 Formula 1 qualifying ve race tahmin servisi",
    version="1.0.0"
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PREDICTIONS_DIR = BASE_DIR / "predictions"


# ============================================================
# LOAD PREDICTIONS
# ============================================================

def load_prediction_files():
    """
    predictions klasöründeki bütün JSON dosyalarını yükler.
    """

    predictions = []

    if not PREDICTIONS_DIR.exists():
        return predictions

    for file in PREDICTIONS_DIR.glob("*.json"):

        try:

            with open(file, "r", encoding="utf-8") as f:
                data = json.load(f)

            predictions.append(data)

        except (json.JSONDecodeError, OSError):

            continue

    return predictions


# ============================================================
# CURRENT PREDICTION
# ============================================================

def get_current_prediction():

    predictions = load_prediction_files()

    if not predictions:
        return None

    # En yüksek round numarasını aktif yarış kabul ediyoruz.
    predictions.sort(
        key=lambda x: x.get("round", 0),
        reverse=True
    )

    return predictions[0]


# ============================================================
# HOME
# ============================================================

@app.get("/")
def home():

    current = get_current_prediction()

    if current is None:

        return {
            "message": "F1 Prediction API çalışıyor!",
            "status": "ok",
            "season": None,
            "round": None
        }

    return {

        "message": "F1 Prediction API çalışıyor!",

        "status": "ok",

        "season": current.get("season"),

        "round": current.get("round"),

        "race": current.get("race"),

        "circuit": current.get("circuit")
    }


# ============================================================
# CURRENT PREDICTION
# ============================================================

@app.get("/api/v1/predictions/current")
def get_current():

    current = get_current_prediction()

    if current is None:

        raise HTTPException(
            status_code=404,
            detail="Henüz tahmin dosyası bulunamadı."
        )

    return current


# ============================================================
# ALL PREDICTIONS
# ============================================================

@app.get("/api/v1/predictions")
def get_predictions():

    predictions = load_prediction_files()

    return {
        "count": len(predictions),
        "predictions": predictions
    }


# ============================================================
# SPECIFIC ROUND
# ============================================================

@app.get("/api/v1/predictions/{round_number}")
def get_prediction_by_round(round_number: int):

    predictions = load_prediction_files()

    for prediction in predictions:

        if prediction.get("round") == round_number:

            return prediction

    raise HTTPException(
        status_code=404,
        detail=f"Round {round_number} için tahmin bulunamadı."
    )


# ============================================================
# CURRENT QUALIFYING
# ============================================================

@app.get("/api/v1/predictions/current/qualifying")
def get_current_qualifying():

    current = get_current_prediction()

    if current is None:

        raise HTTPException(
            status_code=404,
            detail="Henüz tahmin bulunamadı."
        )

    return current["prediction"]["qualifying"]


# ============================================================
# CURRENT RACE
# ============================================================

@app.get("/api/v1/predictions/current/race")
def get_current_race():

    current = get_current_prediction()

    if current is None:

        raise HTTPException(
            status_code=404,
            detail="Henüz tahmin bulunamadı."
        )

    return current["prediction"]["race"]