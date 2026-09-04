import os
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error


warnings.filterwarnings("ignore")


# ============================================================
# F1 PREDICTION SYSTEM
# MODEL TRAINING V5
# ============================================================
#
# V5 amacı:
#
# 1. Qualifying modelini ayrı eğitmek
# 2. Race modelini ayrı eğitmek
# 3. Race modelinde current qualifying/grid bilgilerini kullanmak
# 4. 2018-2023 -> TRAIN
# 5. 2024      -> VALIDATION
# 6. 2025      -> TEST
# 7. 2026      -> FUTURE
#
# ÖNEMLİ:
#
# Qualifying model:
#   32 geçmiş feature
#
# Race model:
#   32 geçmiş feature
#   + current qualifying
#   + current grid
#   + qualifying/grid farkı
#
# ============================================================


# ============================================================
# 1. AYARLAR
# ============================================================

DATA_DIR = r"C:\Users\berfi\F1_Prediction_System\data"
MODEL_DIR = r"C:\Users\berfi\F1_Prediction_System\models"
OUTPUT_DIR = r"C:\Users\berfi\F1_Prediction_System\outputs"

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


FEATURE_FILE = os.path.join(
    DATA_DIR,
    "feature_dataset_v5.csv"
)


# ============================================================
# 2. MODEL DOSYALARI
# ============================================================

QUALIFYING_MODEL_OUTPUT = os.path.join(
    MODEL_DIR,
    "qualifying_model_v5.joblib"
)

RACE_MODEL_OUTPUT = os.path.join(
    MODEL_DIR,
    "race_position_model_v5.joblib"
)

METRICS_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "model_metrics_v5.json"
)

QUALIFYING_IMPORTANCE_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "qualifying_feature_importance_v5.csv"
)

RACE_IMPORTANCE_OUTPUT = os.path.join(
    OUTPUT_DIR,
    "race_feature_importance_v5.csv"
)


# ============================================================
# 3. BAŞLANGIÇ
# ============================================================

print("=" * 75)
print("F1 MODEL TRAINING V5")
print("=" * 75)

print("\nV5 model mimarisi:")
print("Qualifying Model : 32 feature")
print("Race Model       : 37 feature")

print("\nZaman ayrımı:")
print("TRAIN      : 2018-2023")
print("VALIDATION : 2024")
print("TEST       : 2025")
print("FUTURE     : 2026")


# ============================================================
# 4. FEATURE DATASET YÜKLE
# ============================================================

print("\n" + "=" * 75)
print("FEATURE DATASET YÜKLENİYOR")
print("=" * 75)

if not os.path.exists(FEATURE_FILE):

    raise FileNotFoundError(
        f"Feature dataset bulunamadı:\n{FEATURE_FILE}"
    )


df = pd.read_csv(
    FEATURE_FILE
)

print(
    f"\nDataset boyutu: "
    f"{df.shape[0]} satır x {df.shape[1]} sütun"
)


# ============================================================
# 5. FEATURE LİSTELERİ
# ============================================================

# ------------------------------------------------------------
# QUALIFYING MODEL
# ------------------------------------------------------------

QUALIFYING_FEATURES = [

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


# ------------------------------------------------------------
# RACE MODEL
# ------------------------------------------------------------

RACE_FEATURES = QUALIFYING_FEATURES + [

    "current_qualifying_position",
    "current_grid_position",
    "qualifying_grid_gap",
    "qualifying_grid_gap_abs",
    "qualifying_grid_same"
]


print(
    f"\nQualifying feature sayısı: "
    f"{len(QUALIFYING_FEATURES)}"
)

print(
    f"Race feature sayısı: "
    f"{len(RACE_FEATURES)}"
)


# ============================================================
# 6. GEREKLİ SÜTUNLAR
# ============================================================

required_columns = [
    "Season",
    "Round",
    "RaceID",
    "DriverID",
    "DriverRef",
    "QualifyingPosition",
    "FinishPosition"
]

required_columns += QUALIFYING_FEATURES
required_columns += [
    "current_qualifying_position",
    "current_grid_position",
    "qualifying_grid_gap",
    "qualifying_grid_gap_abs",
    "qualifying_grid_same"
]

missing_columns = [
    column
    for column in required_columns
    if column not in df.columns
]

if missing_columns:

    raise ValueError(
        "Dataset'te eksik sütunlar bulundu:\n"
        + "\n".join(missing_columns)
    )

print("\nGerekli sütun kontrolü: OK")


# ============================================================
# 7. NUMERIC DÖNÜŞÜM
# ============================================================

print("\nNumeric dönüşümler yapılıyor...")

numeric_columns = list(
    set(
        QUALIFYING_FEATURES
        + [
            "current_qualifying_position",
            "current_grid_position",
            "qualifying_grid_gap",
            "qualifying_grid_gap_abs",
            "qualifying_grid_same",
            "QualifyingPosition",
            "FinishPosition"
        ]
    )
)

for column in numeric_columns:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ============================================================
# 8. TARİH SIRALAMASI
# ============================================================

if "RaceDate" in df.columns:

    df["RaceDate"] = pd.to_datetime(
        df["RaceDate"],
        errors="coerce"
    )

    df = df.sort_values(
        [
            "RaceDate",
            "RaceID",
            "DriverID"
        ]
    ).reset_index(drop=True)


# ============================================================
# 9. RANDOM FOREST AYARLARI
# ============================================================

MODEL_PARAMETERS = {

    "n_estimators": 700,

    "criterion": "absolute_error",

    "max_features": 0.8,

    "min_samples_leaf": 2,

    "random_state": 42,

    "n_jobs": -1
}


print("\nRandom Forest ayarları:")

for key, value in MODEL_PARAMETERS.items():

    print(
        f"{key:20}: {value}"
    )


# ============================================================
# 10. YARDIMCI FONKSİYONLAR
# ============================================================

def prepare_training_data(
    data,
    feature_columns,
    target_column,
    require_all_features=False
):
    """
    Model eğitimi için gerekli feature ve target verisini hazırlar.

    require_all_features=True ise bütün feature'larda
    NULL olan kayıtlar çıkarılır.
    """

    work = data.copy()

    if require_all_features:

        mask = (
            work[feature_columns]
            .notna()
            .all(axis=1)
        )

    else:

        mask = (
            work[target_column]
            .notna()
        )

        mask &= (
            work[feature_columns]
            .notna()
            .any(axis=1)
        )

    work = work.loc[mask].copy()

    X = work[
        feature_columns
    ].copy()

    y = work[
        target_column
    ].copy()

    return work, X, y


def fill_feature_medians(
    train_df,
    val_df,
    test_df,
    future_df,
    feature_columns
):
    """
    Missing feature değerlerini yalnızca TRAIN medianları
    kullanılarak doldurur.

    Böylece validation/test/future bilgilerinden median
    öğrenilmez.
    """

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()
    future_df = future_df.copy()

    medians = {}

    for feature in feature_columns:

        median_value = (
            train_df[feature]
            .median()
        )

        if pd.isna(median_value):

            median_value = 0.0

        medians[feature] = float(
            median_value
        )

        train_df[feature] = (
            train_df[feature]
            .fillna(median_value)
        )

        val_df[feature] = (
            val_df[feature]
            .fillna(median_value)
        )

        test_df[feature] = (
            test_df[feature]
            .fillna(median_value)
        )

        future_df[feature] = (
            future_df[feature]
            .fillna(median_value)
        )

    return (
        train_df,
        val_df,
        test_df,
        future_df,
        medians
    )


def evaluate_model(
    model,
    X,
    y,
    name
):

    predictions = model.predict(X)

    predictions = np.asarray(
        predictions,
        dtype=float
    )

    y = np.asarray(
        y,
        dtype=float
    )

    mae = mean_absolute_error(
        y,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y,
            predictions
        )
    )

    print(
        f"{name:15} | "
        f"MAE = {mae:.4f} | "
        f"RMSE = {rmse:.4f}"
    )

    return {
        "mae": float(mae),
        "rmse": float(rmse)
    }


# ============================================================
# 11. YIL BAZLI VERİ AYRIMI
# ============================================================

print("\n" + "=" * 75)
print("ZAMANSAL VERİ AYRIMI")
print("=" * 75)

train_df = df[
    df["Season"] <= 2023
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


print(
    f"\nTRAIN      : {len(train_df)}"
)

print(
    f"VALIDATION : {len(val_df)}"
)

print(
    f"TEST       : {len(test_df)}"
)

print(
    f"FUTURE     : {len(future_df)}"
)


# ============================================================
# 12. QUALIFYING DATA HAZIRLAMA
# ============================================================

print("\n" + "=" * 75)
print("QUALIFYING VERİSİ HAZIRLANIYOR")
print("=" * 75)

q_train = train_df[
    train_df["QualifyingPosition"].notna()
].copy()

q_val = val_df[
    val_df["QualifyingPosition"].notna()
].copy()

q_test = test_df[
    test_df["QualifyingPosition"].notna()
].copy()

q_future = future_df[
    future_df["QualifyingPosition"].notna()
].copy()


print(
    f"\nQualifying TRAIN      : {len(q_train)}"
)

print(
    f"Qualifying VALIDATION : {len(q_val)}"
)

print(
    f"Qualifying TEST       : {len(q_test)}"
)

print(
    f"Qualifying FUTURE     : {len(q_future)}"
)


# ============================================================
# 13. QUALIFYING MEDIAN IMPUTATION
# ============================================================

(
    q_train,
    q_val,
    q_test,
    q_future,
    q_medians
) = fill_feature_medians(
    q_train,
    q_val,
    q_test,
    q_future,
    QUALIFYING_FEATURES
)


# ============================================================
# 14. QUALIFYING X / Y
# ============================================================

X_q_train = q_train[
    QUALIFYING_FEATURES
]

y_q_train = q_train[
    "QualifyingPosition"
]

X_q_val = q_val[
    QUALIFYING_FEATURES
]

y_q_val = q_val[
    "QualifyingPosition"
]

X_q_test = q_test[
    QUALIFYING_FEATURES
]

y_q_test = q_test[
    "QualifyingPosition"
]

X_q_future = q_future[
    QUALIFYING_FEATURES
]


# ============================================================
# 15. QUALIFYING MODEL EĞİTİMİ
# ============================================================

print("\n" + "=" * 75)
print("QUALIFYING MODEL EĞİTİMİ")
print("=" * 75)

qualifying_model = RandomForestRegressor(
    **MODEL_PARAMETERS
)

print(
    "\nQualifying Random Forest eğitiliyor..."
)

qualifying_model.fit(
    X_q_train,
    y_q_train
)

print(
    "Qualifying model eğitimi tamamlandı."
)


# ============================================================
# 16. QUALIFYING MODEL DEĞERLENDİRME
# ============================================================

print("\nQualifying performansı:")

q_train_metrics = evaluate_model(
    qualifying_model,
    X_q_train,
    y_q_train,
    "TRAIN"
)

q_val_metrics = evaluate_model(
    qualifying_model,
    X_q_val,
    y_q_val,
    "VALIDATION"
)

q_test_metrics = evaluate_model(
    qualifying_model,
    X_q_test,
    y_q_test,
    "TEST"
)


# ============================================================
# 17. QUALIFYING FEATURE IMPORTANCE
# ============================================================

q_importance = pd.DataFrame({
    "feature": QUALIFYING_FEATURES,
    "importance": (
        qualifying_model.feature_importances_
    )
})

q_importance = q_importance.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)

q_importance.to_csv(
    QUALIFYING_IMPORTANCE_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)


print("\nQualifying en önemli feature'lar:")

print(
    q_importance
    .head(15)
    .to_string(index=False)
)


# ============================================================
# 18. QUALIFYING MODEL KAYDET
# ============================================================

joblib.dump(
    qualifying_model,
    QUALIFYING_MODEL_OUTPUT
)

print(
    f"\nQualifying model kaydedildi:"
)

print(
    QUALIFYING_MODEL_OUTPUT
)


# ============================================================
# 19. RACE VERİSİ HAZIRLAMA
# ============================================================

print("\n" + "=" * 75)
print("RACE VERİSİ HAZIRLANIYOR")
print("=" * 75)

# ------------------------------------------------------------
# Race modeli current qualifying kullandığı için,
# qualifying'i olmayan satırlar training'den çıkarılır.
#
# Ham veri silinmiyor.
# Sadece race model eğitiminde kullanılmıyor.
# ------------------------------------------------------------

r_train = train_df[
    train_df["FinishPosition"].notna()
    &
    train_df["current_qualifying_position"].notna()
].copy()

r_val = val_df[
    val_df["FinishPosition"].notna()
    &
    val_df["current_qualifying_position"].notna()
].copy()

r_test = test_df[
    test_df["FinishPosition"].notna()
    &
    test_df["current_qualifying_position"].notna()
].copy()

r_future = future_df[
    future_df["FinishPosition"].notna()
    &
    future_df["current_qualifying_position"].notna()
].copy()


print(
    f"\nRace TRAIN      : {len(r_train)}"
)

print(
    f"Race VALIDATION : {len(r_val)}"
)

print(
    f"Race TEST       : {len(r_test)}"
)

print(
    f"Race FUTURE     : {len(r_future)}"
)


# ============================================================
# 20. RACE MEDIAN IMPUTATION
# ============================================================

(
    r_train,
    r_val,
    r_test,
    r_future,
    r_medians
) = fill_feature_medians(
    r_train,
    r_val,
    r_test,
    r_future,
    RACE_FEATURES
)


# ============================================================
# 21. RACE X / Y
# ============================================================

X_r_train = r_train[
    RACE_FEATURES
]

y_r_train = r_train[
    "FinishPosition"
]

X_r_val = r_val[
    RACE_FEATURES
]

y_r_val = r_val[
    "FinishPosition"
]

X_r_test = r_test[
    RACE_FEATURES
]

y_r_test = r_test[
    "FinishPosition"
]

X_r_future = r_future[
    RACE_FEATURES
]


# ============================================================
# 22. RACE MODEL EĞİTİMİ
# ============================================================

print("\n" + "=" * 75)
print("RACE MODEL EĞİTİMİ")
print("=" * 75)

print(
    "\nRace modelinde kullanılan yeni V5 feature'ları:"
)

for feature in RACE_FEATURES[-5:]:

    print(
        f"  + {feature}"
    )


race_model = RandomForestRegressor(
    **MODEL_PARAMETERS
)

print(
    "\nRace Random Forest eğitiliyor..."
)

race_model.fit(
    X_r_train,
    y_r_train
)

print(
    "Race model eğitimi tamamlandı."
)


# ============================================================
# 23. RACE MODEL DEĞERLENDİRME
# ============================================================

print("\nRace performansı:")

r_train_metrics = evaluate_model(
    race_model,
    X_r_train,
    y_r_train,
    "TRAIN"
)

r_val_metrics = evaluate_model(
    race_model,
    X_r_val,
    y_r_val,
    "VALIDATION"
)

r_test_metrics = evaluate_model(
    race_model,
    X_r_test,
    y_r_test,
    "TEST"
)


# ============================================================
# 24. RACE FEATURE IMPORTANCE
# ============================================================

r_importance = pd.DataFrame({
    "feature": RACE_FEATURES,
    "importance": (
        race_model.feature_importances_
    )
})

r_importance = r_importance.sort_values(
    "importance",
    ascending=False
).reset_index(drop=True)

r_importance.to_csv(
    RACE_IMPORTANCE_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)


print("\nRace en önemli feature'lar:")

print(
    r_importance
    .head(20)
    .to_string(index=False)
)


# ============================================================
# 25. YENİ V5 FEATURE'LARININ IMPORTANCE KONTROLÜ
# ============================================================

print("\n" + "=" * 75)
print("V5 CURRENT QUALIFYING / GRID FEATURE IMPORTANCE")
print("=" * 75)

v5_features = [
    "current_qualifying_position",
    "current_grid_position",
    "qualifying_grid_gap",
    "qualifying_grid_gap_abs",
    "qualifying_grid_same"
]

v5_importance = r_importance[
    r_importance["feature"].isin(
        v5_features
    )
].copy()

print(
    v5_importance.to_string(
        index=False
    )
)


# ============================================================
# 26. RACE MODEL KAYDET
# ============================================================

joblib.dump(
    race_model,
    RACE_MODEL_OUTPUT
)

print(
    f"\nRace model kaydedildi:"
)

print(
    RACE_MODEL_OUTPUT
)


# ============================================================
# 27. 2026 FUTURE PREDICTIONS
# ============================================================

print("\n" + "=" * 75)
print("2026 FUTURE PREDICTIONS")
print("=" * 75)

# ------------------------------------------------------------
# Qualifying predictions
# ------------------------------------------------------------

q_future_predictions = (
    qualifying_model
    .predict(X_q_future)
)

q_future = q_future.copy()

q_future[
    "PredictedQualifyingPosition"
] = q_future_predictions


# ------------------------------------------------------------
# Race predictions
# ------------------------------------------------------------

r_future_predictions = (
    race_model
    .predict(X_r_future)
)

r_future = r_future.copy()

r_future[
    "PredictedRacePosition"
] = r_future_predictions


# ============================================================
# 28. 2026 QUALIFYING PREDICTIONS DOSYASI
# ============================================================

qualifying_future_output = os.path.join(
    OUTPUT_DIR,
    "qualifying_predictions_v5_2026.csv"
)

qualifying_prediction_columns = [

    "Season",
    "Round",
    "RaceID",
    "DriverID",
    "DriverRef",

    "QualifyingPosition",

    "PredictedQualifyingPosition"
]

qualifying_prediction_columns = [
    column
    for column in qualifying_prediction_columns
    if column in q_future.columns
]

q_future[
    qualifying_prediction_columns
].to_csv(
    qualifying_future_output,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 29. 2026 RACE PREDICTIONS DOSYASI
# ============================================================

race_future_output = os.path.join(
    OUTPUT_DIR,
    "race_predictions_v5_2026.csv"
)

race_prediction_columns = [

    "Season",
    "Round",
    "RaceID",
    "DriverID",
    "DriverRef",

    "current_qualifying_position",
    "current_grid_position",

    "FinishPosition",

    "PredictedRacePosition"
]

race_prediction_columns = [
    column
    for column in race_prediction_columns
    if column in r_future.columns
]

r_future[
    race_prediction_columns
].to_csv(
    race_future_output,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 30. METRİKLERİ KAYDET
# ============================================================

metrics = {

    "version": "V5",

    "dataset": {
        "total_records": int(len(df)),
        "train_records": int(len(train_df)),
        "validation_records": int(len(val_df)),
        "test_records": int(len(test_df)),
        "future_records": int(len(future_df))
    },

    "features": {
        "qualifying_count": int(
            len(QUALIFYING_FEATURES)
        ),
        "race_count": int(
            len(RACE_FEATURES)
        ),
        "race_v5_features": v5_features
    },

    "split": {
        "train": "2018-2023",
        "validation": "2024",
        "test": "2025",
        "future": "2026"
    },

    "qualifying": {

        "train": q_train_metrics,
        "validation": q_val_metrics,
        "test": q_test_metrics

    },

    "race": {

        "train": r_train_metrics,
        "validation": r_val_metrics,
        "test": r_test_metrics

    },

    "model_parameters": MODEL_PARAMETERS
}


with open(
    METRICS_OUTPUT,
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
# 31. SONUÇ
# ============================================================

print("\n" + "=" * 75)
print("V5 MODEL TRAINING TAMAMLANDI ✓")
print("=" * 75)

print("\nQUALIFYING SONUÇLARI")

print(
    f"Train      MAE: "
    f"{q_train_metrics['mae']:.4f}"
)

print(
    f"Validation MAE: "
    f"{q_val_metrics['mae']:.4f}"
)

print(
    f"Test       MAE: "
    f"{q_test_metrics['mae']:.4f}"
)


print("\nRACE SONUÇLARI")

print(
    f"Train      MAE: "
    f"{r_train_metrics['mae']:.4f}"
)

print(
    f"Validation MAE: "
    f"{r_val_metrics['mae']:.4f}"
)

print(
    f"Test       MAE: "
    f"{r_test_metrics['mae']:.4f}"
)


print("\n" + "=" * 75)
print("DOSYALAR")
print("=" * 75)

print(
    "\nQualifying model:"
)

print(
    QUALIFYING_MODEL_OUTPUT
)

print(
    "\nRace model:"
)

print(
    RACE_MODEL_OUTPUT
)

print(
    "\nMetrics:"
)

print(
    METRICS_OUTPUT
)

print(
    "\nQualifying feature importance:"
)

print(
    QUALIFYING_IMPORTANCE_OUTPUT
)

print(
    "\nRace feature importance:"
)

print(
    RACE_IMPORTANCE_OUTPUT
)

print(
    "\n2026 qualifying predictions:"
)

print(
    qualifying_future_output
)

print(
    "\n2026 race predictions:"
)

print(
    race_future_output
)

print("\n" + "=" * 75)
print("V5 MODEL TRAINING TAMAMLANDI ✓")
print("=" * 75)