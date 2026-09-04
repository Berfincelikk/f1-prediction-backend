import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = r"C:\Users\berfi\F1_Prediction_System"

DATA_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "feature_dataset.csv"
)

MODEL_DIR = os.path.join(
    PROJECT_DIR,
    "models"
)

OUTPUT_DIR = os.path.join(
    PROJECT_DIR,
    "outputs"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("F1 BACKTEST BAŞLIYOR")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

print(f"\nToplam veri: {len(df)}")

print("\nDataset kolonları:")
print(df.columns.tolist())


# ============================================================
# 3. REQUIRED COLUMNS CHECK
# ============================================================

required_columns = [
    "Season",
    "Round",
    "RaceName",
    "DriverCode",
    "QualifyingPosition",
    "FinishPosition",
    "DriverID",
    "ConstructorID",
    "CircuitID"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    print("\nHATALI: Eksik kolonlar bulundu:")
    print(missing_columns)
    raise ValueError(
        "feature_dataset.csv beklenen kolonları içermiyor."
    )

print("\nGerekli kolonların tamamı mevcut.")


# ============================================================
# 4. MODELS
# ============================================================

qualifying_model_path = os.path.join(
    MODEL_DIR,
    "qualifying_model.pkl"
)

race_model_path = os.path.join(
    MODEL_DIR,
    "race_model.pkl"
)

qualifying_model = joblib.load(
    qualifying_model_path
)

race_model = joblib.load(
    race_model_path
)

print("\nQualifying modeli yüklendi.")
print("Race modeli yüklendi.")


# ============================================================
# 5. FEATURES
# ============================================================

HISTORICAL_FEATURES = [
    "prev_finish_position",
    "prev_qualifying_position",
    "prev_points",
    "prev_grid_position",
    "last_3_avg_position",
    "last_5_avg_position",
    "last_3_points",
    "last_5_points",
    "last_3_top10_rate",
    "last_5_top10_rate",
    "last_5_podium_rate",
    "last_5_win_rate",
    "last_5_qualifying_avg",
    "prev_grid_finish_gain",
    "constructor_prev_finish_avg",
    "constructor_prev_points",
    "driver_circuit_prev_avg",
    "driver_circuit_race_count",
    "season_prev_avg_position",
    "season_prev_points",
    "driver_previous_race_count",
    "driver_season_race_count"
]

CATEGORICAL_FEATURES = [
    "DriverID",
    "ConstructorID",
    "CircuitID"
]

QUALIFYING_FEATURES = (
    HISTORICAL_FEATURES
    + CATEGORICAL_FEATURES
)

RACE_FEATURES = (
    HISTORICAL_FEATURES
    + CATEGORICAL_FEATURES
    + ["QualifyingPosition"]
)

print(
    f"\nFeature sayısı: "
    f"{len(HISTORICAL_FEATURES)} historical"
)


# ============================================================
# 6. QUALIFYING PREDICTIONS
# ============================================================

print("\nQualifying tahminleri hesaplanıyor...")

qualifying_df = df[
    df["QualifyingPosition"].notna()
].copy()

X_qualifying = qualifying_df[
    QUALIFYING_FEATURES
]

qualifying_df["PredictedQualifying"] = (
    qualifying_model.predict(X_qualifying)
)

qualifying_df["QualifyingError"] = (
    qualifying_df["QualifyingPosition"]
    - qualifying_df["PredictedQualifying"]
).abs()


# ============================================================
# 7. RACE PREDICTIONS
# ============================================================

print("Race tahminleri hesaplanıyor...")

race_df = df[
    df["FinishPosition"].notna()
].copy()

X_race = race_df[
    RACE_FEATURES
]

race_df["PredictedRace"] = (
    race_model.predict(X_race)
)

race_df["RaceError"] = (
    race_df["FinishPosition"]
    - race_df["PredictedRace"]
).abs()


# ============================================================
# 8. 2026 DATA
# ============================================================

qualifying_2026 = qualifying_df[
    qualifying_df["Season"] == 2026
].copy()

race_2026 = race_df[
    race_df["Season"] == 2026
].copy()

print(
    f"\n2026 Qualifying kayıtları: "
    f"{len(qualifying_2026)}"
)

print(
    f"2026 Race kayıtları: "
    f"{len(race_2026)}"
)


# ============================================================
# 9. QUALIFYING RACE-BY-RACE
# ============================================================

print("\n")
print("=" * 70)
print("2026 QUALIFYING BACKTEST")
print("=" * 70)

qualifying_summary = []

for round_no in sorted(
    qualifying_2026["Round"].unique()
):

    race = qualifying_2026[
        qualifying_2026["Round"] == round_no
    ]

    if len(race) == 0:
        continue

    mae = mean_absolute_error(
        race["QualifyingPosition"],
        race["PredictedQualifying"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            race["QualifyingPosition"],
            race["PredictedQualifying"]
        )
    )

    qualifying_summary.append({
        "Round": int(round_no),
        "Race": race["RaceName"].iloc[0],
        "Drivers": len(race),
        "MAE": mae,
        "RMSE": rmse
    })


qualifying_summary_df = pd.DataFrame(
    qualifying_summary
)

print(
    qualifying_summary_df.to_string(
        index=False,
        formatters={
            "MAE": "{:.3f}".format,
            "RMSE": "{:.3f}".format
        }
    )
)


# ============================================================
# 10. RACE-BY-RACE
# ============================================================

print("\n")
print("=" * 70)
print("2026 RACE BACKTEST")
print("=" * 70)

race_summary = []

for round_no in sorted(
    race_2026["Round"].unique()
):

    race = race_2026[
        race_2026["Round"] == round_no
    ]

    if len(race) == 0:
        continue

    mae = mean_absolute_error(
        race["FinishPosition"],
        race["PredictedRace"]
    )

    rmse = np.sqrt(
        mean_squared_error(
            race["FinishPosition"],
            race["PredictedRace"]
        )
    )

    race_summary.append({
        "Round": int(round_no),
        "Race": race["RaceName"].iloc[0],
        "Drivers": len(race),
        "MAE": mae,
        "RMSE": rmse
    })


race_summary_df = pd.DataFrame(
    race_summary
)

print(
    race_summary_df.to_string(
        index=False,
        formatters={
            "MAE": "{:.3f}".format,
            "RMSE": "{:.3f}".format
        }
    )
)


# ============================================================
# 11. OVERALL
# ============================================================

print("\n")
print("=" * 70)
print("GENEL PERFORMANS")
print("=" * 70)

qualifying_mae = mean_absolute_error(
    qualifying_2026["QualifyingPosition"],
    qualifying_2026["PredictedQualifying"]
)

qualifying_rmse = np.sqrt(
    mean_squared_error(
        qualifying_2026["QualifyingPosition"],
        qualifying_2026["PredictedQualifying"]
    )
)

race_mae = mean_absolute_error(
    race_2026["FinishPosition"],
    race_2026["PredictedRace"]
)

race_rmse = np.sqrt(
    mean_squared_error(
        race_2026["FinishPosition"],
        race_2026["PredictedRace"]
    )
)

print(
    f"\nQualifying MAE : {qualifying_mae:.4f}"
)

print(
    f"Qualifying RMSE: {qualifying_rmse:.4f}"
)

print(
    f"\nRace MAE       : {race_mae:.4f}"
)

print(
    f"Race RMSE      : {race_rmse:.4f}"
)


# ============================================================
# 12. EXACT POSITION ACCURACY
# ============================================================

qualifying_exact = np.mean(
    np.rint(
        qualifying_2026["PredictedQualifying"]
    )
    ==
    qualifying_2026["QualifyingPosition"]
)

race_exact = np.mean(
    np.rint(
        race_2026["PredictedRace"]
    )
    ==
    race_2026["FinishPosition"]
)

print("\n")
print("=" * 70)
print("POZİSYON DOĞRULUĞU")
print("=" * 70)

print(
    f"Qualifying exact position: "
    f"{qualifying_exact * 100:.2f}%"
)

print(
    f"Race exact position      : "
    f"{race_exact * 100:.2f}%"
)


# ============================================================
# 13. WITHIN 1 / 2 / 3 POSITIONS
# ============================================================

for tolerance in [1, 2, 3]:

    q_accuracy = np.mean(
        qualifying_2026["QualifyingError"]
        <= tolerance
    )

    r_accuracy = np.mean(
        race_2026["RaceError"]
        <= tolerance
    )

    print(
        f"\nQualifying ±{tolerance}: "
        f"{q_accuracy * 100:.2f}%"
    )

    print(
        f"Race ±{tolerance}: "
        f"{r_accuracy * 100:.2f}%"
    )


# ============================================================
# 14. WORST RACES
# ============================================================

print("\n")
print("=" * 70)
print("EN KÖTÜ RACE TAHMİNLERİ")
print("=" * 70)

print(
    race_summary_df
    .sort_values(
        "MAE",
        ascending=False
    )
    .head(5)
    .to_string(
        index=False,
        formatters={
            "MAE": "{:.3f}".format,
            "RMSE": "{:.3f}".format
        }
    )
)


# ============================================================
# 15. DRIVER ERRORS
# ============================================================

driver_errors = (
    race_2026
    .groupby(
        ["DriverID", "DriverCode"],
        as_index=False
    )
    .agg(
        Races=("RaceError", "count"),
        AvgError=("RaceError", "mean"),
        ActualAvgPosition=("FinishPosition", "mean"),
        PredictedAvgPosition=("PredictedRace", "mean")
    )
    .sort_values(
        "AvgError",
        ascending=False
    )
)

print("\n")
print("=" * 70)
print("EN ÇOK HATA YAPILAN PİLOTLAR")
print("=" * 70)

print(
    driver_errors.head(10).to_string(
        index=False,
        formatters={
            "AvgError": "{:.3f}".format,
            "ActualAvgPosition": "{:.2f}".format,
            "PredictedAvgPosition": "{:.2f}".format
        }
    )
)


# ============================================================
# 16. BIGGEST ERRORS
# ============================================================

print("\n")
print("=" * 70)
print("EN BÜYÜK BİREYSEL HATALAR")
print("=" * 70)

biggest_errors = (
    race_2026[
        [
            "Round",
            "RaceName",
            "DriverCode",
            "FinishPosition",
            "PredictedRace",
            "RaceError"
        ]
    ]
    .sort_values(
        "RaceError",
        ascending=False
    )
    .head(20)
)

print(
    biggest_errors.to_string(
        index=False,
        formatters={
            "PredictedRace": "{:.2f}".format,
            "RaceError": "{:.2f}".format
        }
    )
)


# ============================================================
# 17. SAVE
# ============================================================

qualifying_2026.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "backtest_qualifying_2026.csv"
    ),
    index=False
)

race_2026.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "backtest_race_2026.csv"
    ),
    index=False
)

qualifying_summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "backtest_qualifying_summary_2026.csv"
    ),
    index=False
)

race_summary_df.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "backtest_race_summary_2026.csv"
    ),
    index=False
)

driver_errors.to_csv(
    os.path.join(
        OUTPUT_DIR,
        "backtest_driver_errors_2026.csv"
    ),
    index=False
)


# ============================================================
# 18. FINISH
# ============================================================

print("\n")
print("=" * 70)
print("BACKTEST TAMAMLANDI")
print("=" * 70)

print("\nSonuçlar outputs klasörüne kaydedildi.")
print("Şimdi bu sonuçları kullanarak modeli iyileştireceğiz.")