from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from functools import lru_cache

import prediction_service as ps


app = FastAPI(
    title="F1 Prediction System API",
    version="3.0.0",
    description="2026 F1 qualifying and race prediction API"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@lru_cache(maxsize=1)
def schedule_cache():
    return ps.get_2026_schedule()


def race_to_json(race):
    return {
        "season": 2026,
        "round": int(race["round"]),
        "race_name": race["raceName"],
        "date": race["date"],
        "circuit": race["Circuit"]["circuitName"],
        "circuit_id": race["Circuit"]["circuitId"],
    }


@app.get("/")
def root():
    return {
        "service": "F1 Prediction System",
        "version": "3.0.0",
        "status": "running",
        "endpoints": {
            "races": "/api/v1/races",
            "current": "/api/v1/predictions/current",
            "round": "/api/v1/predictions/{round_number}",
            "docs": "/docs",
        }
    }


@app.get("/api/v1/health")
def health():
    return {
        "status": "healthy",
        "service": "f1-prediction-system"
    }


@app.get("/api/v1/races")
def races():
    """2026 takvimindeki tüm yarışları döndürür."""
    try:
        schedule_cache.cache_clear()
        schedule = ps.get_2026_schedule()
        return {
            "season": 2026,
            "races": [race_to_json(r) for r in schedule]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/races/upcoming")
def upcoming_races():
    """Bugünden itibaren gelecek 2026 yarışlarını döndürür."""
    try:
        races = ps.get_upcoming_races()
        return {
            "season": 2026,
            "races": [race_to_json(r) for r in races]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@lru_cache(maxsize=16)
def generate_prediction(round_number: int):
    return ps.predict_selected_round(
        round_number,
        save_files=True
    )


@app.get("/api/v1/predictions/current")
def current_predictions():
    """Sıradaki gelecek yarışın tahminini döndürür."""
    try:
        race = ps.get_next_race()
        return generate_prediction(int(race["round"]))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/predictions/{round_number}")
def round_predictions(round_number: int):
    """Seçilen 2026 round için qualifying + race tahmini üretir."""
    if round_number < 1 or round_number > 30:
        raise HTTPException(
            status_code=400,
            detail="Geçersiz round numarası."
        )

    try:
        # Takvimde gerçekten var mı kontrol et.
        ps.get_race_by_round(round_number)
        return generate_prediction(round_number)
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/v1/predictions/current/qualifying")
def current_qualifying():
    try:
        race = ps.get_next_race()
        data = generate_prediction(int(race["round"]))
        return data["qualifying"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/predictions/current/race")
def current_race():
    try:
        race = ps.get_next_race()
        data = generate_prediction(int(race["round"]))
        return data["race"]
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/v1/predictions/{round_number}/qualifying")
def round_qualifying(round_number: int):
    try:
        data = generate_prediction(round_number)
        return data["qualifying"]
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/v1/predictions/{round_number}/race")
def round_race(round_number: int):
    try:
        data = generate_prediction(round_number)
        return data["race"]
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/v1/predictions/{round_number}/driver/{driver_code}")
def round_driver(round_number: int, driver_code: str):
    """Seçilen round + driver için qualifying ve race detayını döndürür."""
    try:
        data = generate_prediction(round_number)
        code = driver_code.upper()

        q = next(
            (
                p for p in data["qualifying"]["predictions"]
                if str(p.get("driverCode", "")).upper() == code
            ),
            None
        )

        r = next(
            (
                p for p in data["race"]["predictions"]
                if str(p.get("driverCode", "")).upper() == code
            ),
            None
        )

        if q is None and r is None:
            raise HTTPException(
                status_code=404,
                detail=f"Driver code bulunamadı: {driver_code}"
            )

        return {
            "season": data["season"],
            "round": data["round"],
            "race": data["race"],
            "circuit": data["circuit"],
            "qualifying": q,
            "race_prediction": r
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=404, detail=str(e))
