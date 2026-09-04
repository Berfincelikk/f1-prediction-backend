# ============================================================
# F1 PREDICTION SYSTEM - MODEL TRAINING V4
# ============================================================
# V4 Feature Dataset (32 features)
# Separate models:
#   1. Qualifying Position
#   2. Race Position
#
# Time-based split:
#   Train      : 2018-2023
#   Validation : 2024
#   Test       : 2025
#
# 2026 data is kept for future prediction / walk-forward test.
# ============================================================

import os
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

BASE_DIR = r"C:\Users\berfi\F1_Prediction_System"

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "feature_dataset_v4.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ============================================================
# 2. FEATURE LIST
# ============================================================

FEATURES = [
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

    "last_3_qualifying_avg",
    "last_5_qualifying_avg",
    "last_10_qualifying_avg",

    "prev_grid_finish_gain",

    "constructor_prev_finish_avg",
    "constructor_prev_points",

    "driver_circuit_prev_avg",
    "driver_circuit_race_count",

    "season_prev_avg_position",
    "season_prev_points",

    "driver_previous_race_count",
    "driver_season_race_count",

    "driver_prev_dnf_rate",
    "last_5_dnf_rate",
    "last_10_dnf_rate",

    "constructor_prev_dnf_rate",
    "constructor_last_5_dnf_rate",
    "constructor_last_10_dnf_rate",

    "driver_circuit_prev_qualifying_avg",
    "driver_circuit_qualifying_count"
]


# ============================================================
# 3. LOAD DATA
# ============================================================

print("=" * 70)
print("F1 MODEL TRAINING V4")
print("=" * 70)

print("\nFeature dataset yükleniyor...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Feature dataset bulunamadı:\n{DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print(f"Toplam kayıt: {len(df)}")
print(f"Toplam sütun: {len(df.columns)}")


# ============================================================
# 4. BASIC CHECKS
# ============================================================

required_columns = [
    "Season",
    "Round",
    "DriverRef",
    "FinishPosition",
    "QualifyingPosition"
]

for col in required_columns + FEATURES:
    if col not in df.columns:
        raise ValueError(
            f"Gerekli sütun bulunamadı: {col}"
        )

print("\nGerekli sütun kontrolü: OK")


# ============================================================
# 5. SORT CHRONOLOGICALLY
# ============================================================

df = df.sort_values(
    ["Season", "Round", "DriverRef"]
).reset_index(drop=True)


# ============================================================
# 6. NUMERIC CONVERSION
# ============================================================

numeric_columns = FEATURES + [
    "Season",
    "Round",
    "FinishPosition",
    "QualifyingPosition"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )


# ============================================================
# 7. DATASET INFORMATION
# ============================================================

print("\nSezon dağılımı:")

season_counts = (
    df.groupby("Season")
      .size()
      .sort_index()
)

print(season_counts.to_string())


# ============================================================
# 8. TRAIN / VALIDATION / TEST SPLIT
# ============================================================
#
# 2018-2023 -> TRAIN
# 2024      -> VALIDATION
# 2025      -> TEST
# 2026      -> future / walk-forward
#
# 2026 kesinlikle model eğitiminde kullanılmıyor.
# ============================================================

train_df = df[
    (df["Season"] >= 2018) &
    (df["Season"] <= 2023)
].copy()

val_df = df[
    df["Season"] == 2024
].copy()

test_df = df[
    df["Season"] == 2025
].copy()

future_df = df[
    df["Season"] == 2026
].copy()


print("\n" + "=" * 70)
print("DATA SPLIT")
print("=" * 70)

print(f"Train      : {len(train_df)}")
print(f"Validation : {len(val_df)}")
print(f"Test       : {len(test_df)}")
print(f"2026 Future: {len(future_df)}")


# ============================================================
# 9. HELPER FUNCTION
# ============================================================

def prepare_features(data, target):
    """
    Feature matrix ve target oluşturur.

    Eksik feature değerleri:
    - geçmiş verisi olmayan ilk yarışlarda oluşabilir.
    - median ile doldurulur.
    """

    X = data[FEATURES].copy()
    y = data[target].copy()

    # Target olmayan satırları çıkar
    valid_mask = y.notna()

    X = X.loc[valid_mask].copy()
    y = y.loc[valid_mask].copy()

    # Feature değerlerini numeric yap
    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # Median değerleri sadece ilgili dataset üzerinden
    # hesaplanmıyor; burada sadece training medianları
    # dışarıdan uygulanacak.
    return X, y


# ============================================================
# 10. TRAINING MEDIAN VALUES
# ============================================================
#
# Missing historical features için median değerleri
# yalnızca TRAIN datasından hesaplıyoruz.
#
# Böylece validation/test bilgisinin preprocessing'e
# sızmasını engelliyoruz.
# ============================================================

train_feature_medians = (
    train_df[FEATURES]
    .median()
)

print("\nTraining median değerleri hazır.")


def apply_medians(X):
    return X.fillna(
        train_feature_medians
    )


# ============================================================
# 11. QUALIFYING DATA
# ============================================================

print("\n" + "=" * 70)
print("QUALIFYING MODEL")
print("=" * 70)

qual_train = train_df[
    train_df["QualifyingPosition"].notna()
].copy()

qual_val = val_df[
    val_df["QualifyingPosition"].notna()
].copy()

qual_test = test_df[
    test_df["QualifyingPosition"].notna()
].copy()


X_q_train, y_q_train = prepare_features(
    qual_train,
    "QualifyingPosition"
)

X_q_val, y_q_val = prepare_features(
    qual_val,
    "QualifyingPosition"
)

X_q_test, y_q_test = prepare_features(
    qual_test,
    "QualifyingPosition"
)


X_q_train = apply_medians(X_q_train)
X_q_val = apply_medians(X_q_val)
X_q_test = apply_medians(X_q_test)


print(f"Qualifying Train      : {len(X_q_train)}")
print(f"Qualifying Validation : {len(X_q_val)}")
print(f"Qualifying Test       : {len(X_q_test)}")


# ============================================================
# 12. QUALIFYING MODEL
# ============================================================

qualifying_model = RandomForestRegressor(
    n_estimators=700,
    criterion="absolute_error",
    max_features=0.8,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nQualifying modeli eğitiliyor...")

qualifying_model.fit(
    X_q_train,
    y_q_train
)

print("Qualifying modeli eğitildi ✓")


# ============================================================
# 13. QUALIFYING PREDICTIONS
# ============================================================

q_train_pred = qualifying_model.predict(
    X_q_train
)

q_val_pred = qualifying_model.predict(
    X_q_val
)

q_test_pred = qualifying_model.predict(
    X_q_test
)


# ============================================================
# 14. QUALIFYING METRICS
# ============================================================

qual_train_mae = mean_absolute_error(
    y_q_train,
    q_train_pred
)

qual_val_mae = mean_absolute_error(
    y_q_val,
    q_val_pred
)

qual_test_mae = mean_absolute_error(
    y_q_test,
    q_test_pred
)

qual_train_rmse = np.sqrt(
    mean_squared_error(
        y_q_train,
        q_train_pred
    )
)

qual_val_rmse = np.sqrt(
    mean_squared_error(
        y_q_val,
        q_val_pred
    )
)

qual_test_rmse = np.sqrt(
    mean_squared_error(
        y_q_test,
        q_test_pred
    )
)


print("\nQUALIFYING SONUÇLARI")
print("-" * 50)

print(
    f"Train      MAE : {qual_train_mae:.4f}"
)

print(
    f"Validation MAE : {qual_val_mae:.4f}"
)

print(
    f"Test       MAE : {qual_test_mae:.4f}"
)

print(
    f"Train      RMSE: {qual_train_rmse:.4f}"
)

print(
    f"Validation RMSE: {qual_val_rmse:.4f}"
)

print(
    f"Test       RMSE: {qual_test_rmse:.4f}"
)


# ============================================================
# 15. RACE DATA
# ============================================================

print("\n" + "=" * 70)
print("RACE MODEL")
print("=" * 70)

race_train = train_df[
    train_df["FinishPosition"].notna()
].copy()

race_val = val_df[
    val_df["FinishPosition"].notna()
].copy()

race_test = test_df[
    test_df["FinishPosition"].notna()
].copy()


X_r_train, y_r_train = prepare_features(
    race_train,
    "FinishPosition"
)

X_r_val, y_r_val = prepare_features(
    race_val,
    "FinishPosition"
)

X_r_test, y_r_test = prepare_features(
    race_test,
    "FinishPosition"
)


X_r_train = apply_medians(X_r_train)
X_r_val = apply_medians(X_r_val)
X_r_test = apply_medians(X_r_test)


print(f"Race Train      : {len(X_r_train)}")
print(f"Race Validation : {len(X_r_val)}")
print(f"Race Test       : {len(X_r_test)}")


# ============================================================
# 16. RACE MODEL
# ============================================================

race_model = RandomForestRegressor(
    n_estimators=700,
    criterion="absolute_error",
    max_features=0.8,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nRace modeli eğitiliyor...")

race_model.fit(
    X_r_train,
    y_r_train
)

print("Race modeli eğitildi ✓")


# ============================================================
# 17. RACE PREDICTIONS
# ============================================================

r_train_pred = race_model.predict(
    X_r_train
)

r_val_pred = race_model.predict(
    X_r_val
)

r_test_pred = race_model.predict(
    X_r_test
)


# ============================================================
# 18. RACE METRICS
# ============================================================

race_train_mae = mean_absolute_error(
    y_r_train,
    r_train_pred
)

race_val_mae = mean_absolute_error(
    y_r_val,
    r_val_pred
)

race_test_mae = mean_absolute_error(
    y_r_test,
    r_test_pred
)

race_train_rmse = np.sqrt(
    mean_squared_error(
        y_r_train,
        r_train_pred
    )
)

race_val_rmse = np.sqrt(
    mean_squared_error(
        y_r_val,
        r_val_pred
    )
)

race_test_rmse = np.sqrt(
    mean_squared_error(
        y_r_test,
        r_test_pred
    )
)


print("\nRACE SONUÇLARI")
print("-" * 50)

print(
    f"Train      MAE : {race_train_mae:.4f}"
)

print(
    f"Validation MAE : {race_val_mae:.4f}"
)

print(
    f"Test       MAE : {race_test_mae:.4f}"
)

print(
    f"Train      RMSE: {race_train_rmse:.4f}"
)

print(
    f"Validation RMSE: {race_val_rmse:.4f}"
)

print(
    f"Test       RMSE: {race_test_rmse:.4f}"
)


# ============================================================
# 19. FEATURE IMPORTANCE
# ============================================================

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)


qual_importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": qualifying_model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)


race_importance = pd.DataFrame({
    "Feature": FEATURES,
    "Importance": race_model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)


print("\nQUALIFYING TOP 15")
print("-" * 50)

print(
    qual_importance
    .head(15)
    .to_string(index=False)
)


print("\nRACE TOP 15")
print("-" * 50)

print(
    race_importance
    .head(15)
    .to_string(index=False)
)


# ============================================================
# 20. SAVE FEATURE IMPORTANCE
# ============================================================

qual_importance_path = os.path.join(
    OUTPUT_DIR,
    "qualifying_feature_importance_v4.csv"
)

race_importance_path = os.path.join(
    OUTPUT_DIR,
    "race_feature_importance_v4.csv"
)

qual_importance.to_csv(
    qual_importance_path,
    index=False
)

race_importance.to_csv(
    race_importance_path,
    index=False
)


# ============================================================
# 21. SAVE MODELS
# ============================================================

qualifying_model_path = os.path.join(
    MODEL_DIR,
    "qualifying_model_v4.joblib"
)

race_model_path = os.path.join(
    MODEL_DIR,
    "race_position_model_v4.joblib"
)


print("\n" + "=" * 70)
print("MODELLER KAYDEDİLİYOR")
print("=" * 70)

joblib.dump(
    qualifying_model,
    qualifying_model_path
)

print(
    f"Qualifying model:\n{qualifying_model_path}"
)

joblib.dump(
    race_model,
    race_model_path
)

print(
    f"Race model:\n{race_model_path}"
)


# ============================================================
# 22. SAVE METRICS
# ============================================================

metrics = {
    "version": "V4",

    "feature_count": len(FEATURES),

    "features": FEATURES,

    "dataset": {
        "total_records": int(len(df)),
        "train_records": int(len(train_df)),
        "validation_records": int(len(val_df)),
        "test_records": int(len(test_df)),
        "future_2026_records": int(len(future_df))
    },

    "qualifying": {
        "train_records": int(len(X_q_train)),
        "validation_records": int(len(X_q_val)),
        "test_records": int(len(X_q_test)),

        "train_mae": float(qual_train_mae),
        "validation_mae": float(qual_val_mae),
        "test_mae": float(qual_test_mae),

        "train_rmse": float(qual_train_rmse),
        "validation_rmse": float(qual_val_rmse),
        "test_rmse": float(qual_test_rmse)
    },

    "race": {
        "train_records": int(len(X_r_train)),
        "validation_records": int(len(X_r_val)),
        "test_records": int(len(X_r_test)),

        "train_mae": float(race_train_mae),
        "validation_mae": float(race_val_mae),
        "test_mae": float(race_test_mae),

        "train_rmse": float(race_train_rmse),
        "validation_rmse": float(race_val_rmse),
        "test_rmse": float(race_test_rmse)
    }
}


metrics_path = os.path.join(
    OUTPUT_DIR,
    "model_metrics_v4.json"
)


with open(
    metrics_path,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metrics,
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 23. SAMPLE PREDICTIONS
# ============================================================

print("\n" + "=" * 70)
print("ÖRNEK TAHMİNLER")
print("=" * 70)


qual_sample = qual_test[
    [
        "Season",
        "Round",
        "RaceName",
        "DriverRef",
        "QualifyingPosition"
    ]
].copy()

qual_sample["PredictedPosition"] = np.round(
    q_test_pred,
    2
)

qual_sample["AbsoluteError"] = np.round(
    np.abs(
        qual_sample["QualifyingPosition"]
        - qual_sample["PredictedPosition"]
    ),
    2
)


print("\nQUALIFYING TEST ÖRNEKLERİ")
print("-" * 70)

print(
    qual_sample
    .head(15)
    .to_string(index=False)
)


race_sample = race_test[
    [
        "Season",
        "Round",
        "RaceName",
        "DriverRef",
        "FinishPosition"
    ]
].copy()

race_sample["PredictedPosition"] = np.round(
    r_test_pred,
    2
)

race_sample["AbsoluteError"] = np.round(
    np.abs(
        race_sample["FinishPosition"]
        - race_sample["PredictedPosition"]
    ),
    2
)


print("\nRACE TEST ÖRNEKLERİ")
print("-" * 70)

print(
    race_sample
    .head(15)
    .to_string(index=False)
)


# ============================================================
# 24. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("V4 MODEL TRAINING TAMAMLANDI ✓")
print("=" * 70)

print("\nQUALIFYING")
print(
    f"Validation MAE : {qual_val_mae:.4f}"
)
print(
    f"Test MAE       : {qual_test_mae:.4f}"
)

print("\nRACE")
print(
    f"Validation MAE : {race_val_mae:.4f}"
)
print(
    f"Test MAE       : {race_test_mae:.4f}"
)

print("\nDosyalar:")

print(
    f"- {qualifying_model_path}"
)

print(
    f"- {race_model_path}"
)

print(
    f"- {metrics_path}"
)

print(
    f"- {qual_importance_path}"
)

print(
    f"- {race_importance_path}"
)

print("\nSonraki adım:")
print("V4 walk-forward backtest çalıştırılacak.")
print("=" * 70)