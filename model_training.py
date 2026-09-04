import os
import json
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    accuracy_score,
    roc_auc_score
)

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = r"C:\Users\berfi\F1_Prediction_System"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_FILE = os.path.join(DATA_DIR, "feature_dataset.csv")

print("=" * 70)
print("F1 PREDICTION SYSTEM - MODEL TRAINING V3")
print("=" * 70)

print(f"Feature dataset : {FEATURE_FILE}")
print(f"Model directory : {MODEL_DIR}")
print(f"Output directory: {OUTPUT_DIR}")


# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(FEATURE_FILE)

print("\nDataset yüklendi.")
print(f"Shape: {df.shape}")

# ------------------------------------------------------------
# Basic sorting
# ------------------------------------------------------------

df = df.sort_values(
    ["Season", "Round", "DriverID"]
).reset_index(drop=True)


# ============================================================
# 3. DNF / DNS LABELS
# ============================================================

# DNF:
# Only actual Retired status is considered DNF.
#
# DNS:
# Did not start is kept separately.
#
# Lapped is NOT DNF.

# DNF = yarışa başlayıp tamamlayamayan sürücü
# Ergast/Jolpica verisinde PositionText == "R"
# gerçek yarış dışı kalmayı temsil eder.

df["DNF"] = (
    df["PositionText"].astype(str).str.strip().str.upper()
    == "R"
).astype(int)

# DNS ayrı tutulur.
df["DNS"] = (
    df["Status"].astype(str).str.strip().str.lower()
    == "did not start"
).astype(int)

print("\n" + "=" * 70)
print("STATUS ANALİZİ")
print("=" * 70)

print("\nDNF dağılımı:")
print(df["DNF"].value_counts().sort_index())

print("\nDNS dağılımı:")
print(df["DNS"].value_counts().sort_index())

print("\nStatus dağılımı:")
print(df["Status"].value_counts().to_string())


# ============================================================
# 4. FEATURE DEFINITIONS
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

# Race prediction occurs after qualifying.
# Therefore current qualifying position is allowed.
RACE_FEATURES = (
    HISTORICAL_FEATURES
    + CATEGORICAL_FEATURES
    + ["QualifyingPosition"]
)

QUALIFYING_FEATURES = (
    HISTORICAL_FEATURES
    + CATEGORICAL_FEATURES
)

print("\n" + "=" * 70)
print("FEATURE SET")
print("=" * 70)

print(f"Historical features : {len(HISTORICAL_FEATURES)}")
print(f"Categorical features: {len(CATEGORICAL_FEATURES)}")
print(f"Qualifying features : {len(QUALIFYING_FEATURES)}")
print(f"Race features       : {len(RACE_FEATURES)}")


# ============================================================
# 5. TARGETS
# ============================================================

QUALIFYING_TARGET = "QualifyingPosition"
RACE_TARGET = "FinishPosition"


# ============================================================
# 6. TIME SPLIT
# ============================================================

# 2018-2024 -> TRAIN
# 2025      -> VALIDATION
# 2026      -> TEST

TRAIN_END_YEAR = 2024
VALIDATION_YEAR = 2025
TEST_YEAR = 2026

train_df = df[df["Season"] <= TRAIN_END_YEAR].copy()
val_df = df[df["Season"] == VALIDATION_YEAR].copy()
test_df = df[df["Season"] == TEST_YEAR].copy()

print("\n" + "=" * 70)
print("TIME SPLIT")
print("=" * 70)

print(f"Train      : {train_df.shape}")
print(f"Validation : {val_df.shape}")
print(f"Test       : {test_df.shape}")

print(
    f"\nTrain years: "
    f"{train_df['Season'].min()} - {train_df['Season'].max()}"
)

print(f"Validation year: {VALIDATION_YEAR}")
print(f"Test year      : {TEST_YEAR}")


# ============================================================
# 7. PREPROCESSOR
# ============================================================

def build_preprocessor(feature_columns):
    numeric_features = [
        col for col in feature_columns
        if col not in CATEGORICAL_FEATURES
    ]

    categorical_features = [
        col for col in feature_columns
        if col in CATEGORICAL_FEATURES
    ]

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median")
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False
                )
            )
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                numeric_pipeline,
                numeric_features
            ),
            (
                "cat",
                categorical_pipeline,
                categorical_features
            )
        ],
        remainder="drop"
    )

    return preprocessor


# ============================================================
# 8. MODEL FACTORIES
# ============================================================

def build_position_model(feature_columns):
    """
    Normal race / qualifying position regression model.
    """

    preprocessor = build_preprocessor(feature_columns)

    model = RandomForestRegressor(
        n_estimators=700,
        criterion="absolute_error",
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )


def build_dnf_model(feature_columns):
    """
    Binary DNF classifier.

    Target:
        1 = Retired
        0 = not Retired
    """

    preprocessor = build_preprocessor(feature_columns)

    model = RandomForestClassifier(
        n_estimators=700,
        class_weight="balanced",
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )


# ============================================================
# 9. SAFE METRIC FUNCTIONS
# ============================================================

def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def print_regression_metrics(title, y_true, y_pred):
    print("\n" + "-" * 70)
    print(title)
    print("-" * 70)

    print(
        f"MAE  : {mean_absolute_error(y_true, y_pred):.4f}"
    )

    print(
        f"RMSE : {rmse(y_true, y_pred):.4f}"
    )


def calculate_rank_mae(eval_df, prediction_column):
    temp = eval_df[
        ["Season", "Round", RACE_TARGET]
    ].copy()

    temp["Prediction"] = eval_df[prediction_column].values

    temp["PredictedRank"] = (
        temp.groupby(["Season", "Round"])["Prediction"]
        .rank(method="first", ascending=True)
    )

    return mean_absolute_error(
        temp[RACE_TARGET],
        temp["PredictedRank"]
    )


# ============================================================
# 10. QUALIFYING MODEL
# ============================================================

print("\n" + "=" * 70)
print("QUALIFYING MODEL")
print("=" * 70)

qual_model = build_position_model(
    QUALIFYING_FEATURES
)

print("Qualifying modeli eğitiliyor...")

# Qualifying sonucu olmayan kayıtlar qualifying modeline alınmaz.
# Bu kayıtlar race tablosunda korunmaya devam eder.

qual_train_df = train_df[
    train_df[QUALIFYING_TARGET].notna()
].copy()

qual_val_df = val_df[
    val_df[QUALIFYING_TARGET].notna()
].copy()

qual_test_df = test_df[
    test_df[QUALIFYING_TARGET].notna()
].copy()

print("\nQualifying kullanılabilir kayıtları:")
print(f"Train      : {len(qual_train_df)}")
print(f"Validation : {len(qual_val_df)}")
print(f"Test       : {len(qual_test_df)}")

qual_model.fit(
    qual_train_df[QUALIFYING_FEATURES],
    qual_train_df[QUALIFYING_TARGET]
)
print("Qualifying modeli hazır.")


# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

qual_val_pred = qual_model.predict(
    qual_val_df[QUALIFYING_FEATURES]
)

qual_test_pred = qual_model.predict(
    qual_test_df[QUALIFYING_FEATURES]
)

print_regression_metrics(
    "Qualifying Validation",
    qual_val_df[QUALIFYING_TARGET],
    qual_val_pred
)

print_regression_metrics(
    "Qualifying Test 2026",
    qual_test_df[QUALIFYING_TARGET],
    qual_test_pred
)


# ------------------------------------------------------------
# Qualifying race rank MAE
# ------------------------------------------------------------

qual_val_eval = qual_val_df[
    ["Season", "Round", QUALIFYING_TARGET]
].copy()

qual_val_eval["Prediction"] = qual_val_pred

qual_val_eval["PredictedRank"] = (
    qual_val_eval
    .groupby(["Season", "Round"])["Prediction"]
    .rank(method="first", ascending=True)
)

qual_test_eval = qual_test_df[
    ["Season", "Round", QUALIFYING_TARGET]
].copy()

qual_test_eval["Prediction"] = qual_test_pred

qual_test_eval["PredictedRank"] = (
    qual_test_eval
    .groupby(["Season", "Round"])["Prediction"]
    .rank(method="first", ascending=True)
)

print(
    f"\nQualifying Validation Rank MAE: "
    f"{mean_absolute_error(qual_val_eval[QUALIFYING_TARGET], qual_val_eval['PredictedRank']):.4f}"
)

print(
    f"Qualifying Test 2026 Rank MAE: "
    f"{mean_absolute_error(qual_test_eval[QUALIFYING_TARGET], qual_test_eval['PredictedRank']):.4f}"
)


# ============================================================
# 11. RACE POSITION MODEL
# ============================================================

print("\n" + "=" * 70)
print("RACE POSITION MODEL")
print("=" * 70)

race_model = build_position_model(
    RACE_FEATURES
)

print("Race position modeli eğitiliyor...")

race_model.fit(
    train_df[RACE_FEATURES],
    train_df[RACE_TARGET]
)

print("Race position modeli hazır.")


# ------------------------------------------------------------
# Validation
# ------------------------------------------------------------

race_val_pred = race_model.predict(
    val_df[RACE_FEATURES]
)

race_test_pred = race_model.predict(
    test_df[RACE_FEATURES]
)

print_regression_metrics(
    "Race Validation",
    val_df[RACE_TARGET],
    race_val_pred
)

print_regression_metrics(
    "Race Test 2026",
    test_df[RACE_TARGET],
    race_test_pred
)


# ============================================================
# 12. WITHIN-RACE RANKING
# ============================================================

race_val_eval = val_df[
    ["Season", "Round", RACE_TARGET]
].copy()

race_val_eval["RawPrediction"] = race_val_pred

race_val_eval["PredictedRank"] = (
    race_val_eval
    .groupby(["Season", "Round"])["RawPrediction"]
    .rank(method="first", ascending=True)
)

race_test_eval = test_df[
    ["Season", "Round", RACE_TARGET]
].copy()

race_test_eval["RawPrediction"] = race_test_pred

race_test_eval["PredictedRank"] = (
    race_test_eval
    .groupby(["Season", "Round"])["RawPrediction"]
    .rank(method="first", ascending=True)
)

race_val_rank_mae = mean_absolute_error(
    race_val_eval[RACE_TARGET],
    race_val_eval["PredictedRank"]
)

race_test_rank_mae = mean_absolute_error(
    race_test_eval[RACE_TARGET],
    race_test_eval["PredictedRank"]
)

print(
    f"\nRace Validation Rank MAE: "
    f"{race_val_rank_mae:.4f}"
)

print(
    f"Race Test 2026 Rank MAE: "
    f"{race_test_rank_mae:.4f}"
)


# ============================================================
# 13. DNF MODEL
# ============================================================

print("\n" + "=" * 70)
print("DNF MODEL")
print("=" * 70)

dnf_model = build_dnf_model(
    RACE_FEATURES
)

print("DNF modeli eğitiliyor...")

dnf_model.fit(
    train_df[RACE_FEATURES],
    train_df["DNF"]
)

print("DNF modeli hazır.")


# ------------------------------------------------------------
# Validation DNF
# ------------------------------------------------------------

dnf_val_pred = dnf_model.predict(
    val_df[RACE_FEATURES]
)

dnf_val_prob = dnf_model.predict_proba(
    val_df[RACE_FEATURES]
)[:, 1]

print(
    f"\nValidation DNF Accuracy: "
    f"{accuracy_score(val_df['DNF'], dnf_val_pred):.4f}"
)

try:
    print(
        f"Validation DNF ROC-AUC: "
        f"{roc_auc_score(val_df['DNF'], dnf_val_prob):.4f}"
    )
except Exception:
    print("Validation ROC-AUC hesaplanamadı.")


# ------------------------------------------------------------
# Test DNF
# ------------------------------------------------------------

dnf_test_pred = dnf_model.predict(
    test_df[RACE_FEATURES]
)

dnf_test_prob = dnf_model.predict_proba(
    test_df[RACE_FEATURES]
)[:, 1]

print(
    f"\n2026 Test DNF Accuracy: "
    f"{accuracy_score(test_df['DNF'], dnf_test_pred):.4f}"
)

try:
    print(
        f"2026 Test DNF ROC-AUC: "
        f"{roc_auc_score(test_df['DNF'], dnf_test_prob):.4f}"
    )
except Exception:
    print("2026 Test ROC-AUC hesaplanamadı.")


# ============================================================
# 14. DNF-AWARE RACE SCORE
# ============================================================

print("\n" + "=" * 70)
print("DNF-AWARE RACE SCORE")
print("=" * 70)

# Race model predicts finishing position.
#
# Higher DNF probability should worsen the expected race score.
#
# We use a conservative adjustment rather than directly
# replacing position prediction.
#
# Expected score:
#
#     score = normal_position + DNF_probability * penalty
#
# This keeps the model interpretable.

DNF_PENALTY = 8.0

race_val_dnf_prob = dnf_model.predict_proba(
    val_df[RACE_FEATURES]
)[:, 1]

race_test_dnf_prob = dnf_model.predict_proba(
    test_df[RACE_FEATURES]
)[:, 1]

race_val_score = (
    race_val_pred
    + race_val_dnf_prob * DNF_PENALTY
)

race_test_score = (
    race_test_pred
    + race_test_dnf_prob * DNF_PENALTY
)

race_val_dnf_rank = (
    pd.DataFrame({
        "Season": val_df["Season"].values,
        "Round": val_df["Round"].values,
        "Actual": val_df[RACE_TARGET].values,
        "Score": race_val_score
    })
)

race_val_dnf_rank["PredictedRank"] = (
    race_val_dnf_rank
    .groupby(["Season", "Round"])["Score"]
    .rank(method="first", ascending=True)
)

race_test_dnf_rank = (
    pd.DataFrame({
        "Season": test_df["Season"].values,
        "Round": test_df["Round"].values,
        "Actual": test_df[RACE_TARGET].values,
        "Score": race_test_score
    })
)

race_test_dnf_rank["PredictedRank"] = (
    race_test_dnf_rank
    .groupby(["Season", "Round"])["Score"]
    .rank(method="first", ascending=True)
)

race_val_dnf_rank_mae = mean_absolute_error(
    race_val_dnf_rank["Actual"],
    race_val_dnf_rank["PredictedRank"]
)

race_test_dnf_rank_mae = mean_absolute_error(
    race_test_dnf_rank["Actual"],
    race_test_dnf_rank["PredictedRank"]
)

print(
    f"Race Validation DNF-aware Rank MAE: "
    f"{race_val_dnf_rank_mae:.4f}"
)

print(
    f"Race Test 2026 DNF-aware Rank MAE: "
    f"{race_test_dnf_rank_mae:.4f}"
)


# ============================================================
# 15. 2026 RACE PREDICTION TABLE
# ============================================================

prediction_2026 = test_df[
    [
        "Season",
        "Round",
        "RaceName",
        "DriverID",
        "DriverCode",
        "GivenName",
        "FamilyName",
        "ConstructorID",
        "ConstructorName",
        "QualifyingPosition",
        "FinishPosition",
        "Status"
    ]
].copy()

prediction_2026["RaceRawPrediction"] = race_test_pred

prediction_2026["DNFProbability"] = race_test_dnf_prob

prediction_2026["RaceScore"] = race_test_score

prediction_2026["PredictedRacePosition"] = (
    prediction_2026
    .groupby(["Season", "Round"])["RaceScore"]
    .rank(method="first", ascending=True)
    .astype(int)
)

prediction_2026["ActualRacePosition"] = (
    prediction_2026["FinishPosition"]
)

prediction_2026["PositionError"] = (
    prediction_2026["PredictedRacePosition"]
    - prediction_2026["ActualRacePosition"]
).abs()

prediction_2026["DNFActual"] = prediction_2026["Status"].eq(
    "Retired"
).astype(int)


# ------------------------------------------------------------
# Probability categories
# ------------------------------------------------------------

prediction_2026["WinProbability"] = (
    prediction_2026["PredictedRacePosition"] == 1
).astype(float)

prediction_2026["PodiumProbability"] = (
    prediction_2026["PredictedRacePosition"] <= 3
).astype(float)

prediction_2026["Top5Probability"] = (
    prediction_2026["PredictedRacePosition"] <= 5
).astype(float)

prediction_2026["Top10Probability"] = (
    prediction_2026["PredictedRacePosition"] <= 10
).astype(float)


# ============================================================
# 16. SAVE 2026 PREDICTIONS
# ============================================================

prediction_file = os.path.join(
    OUTPUT_DIR,
    "race_predictions_v3_2026.csv"
)

prediction_2026.to_csv(
    prediction_file,
    index=False
)

print(
    f"\n2026 Race prediction dosyası kaydedildi:"
    f"\n{prediction_file}"
)


# ============================================================
# 17. SAVE MODELS
# ============================================================

qual_model_path = os.path.join(
    MODEL_DIR,
    "qualifying_model_v3.joblib"
)

race_model_path = os.path.join(
    MODEL_DIR,
    "race_position_model_v3.joblib"
)

dnf_model_path = os.path.join(
    MODEL_DIR,
    "race_dnf_model_v3.joblib"
)

joblib.dump(
    qual_model,
    qual_model_path
)

joblib.dump(
    race_model,
    race_model_path
)

joblib.dump(
    dnf_model,
    dnf_model_path
)

print("\n" + "=" * 70)
print("MODEL DOSYALARI")
print("=" * 70)

print(qual_model_path)
print(race_model_path)
print(dnf_model_path)


# ============================================================
# 18. SAVE METRICS
# ============================================================

metrics = {
    "qualifying": {
        "validation_mae": float(
            mean_absolute_error(
            qual_val_df[QUALIFYING_TARGET],
            qual_val_pred
         )
        ),
        "test_mae": float(
            mean_absolute_error(
            qual_test_df[QUALIFYING_TARGET],
            qual_test_pred
        )
        ),
        "validation_rank_mae": float(
            mean_absolute_error(
                qual_val_eval[QUALIFYING_TARGET],
                qual_val_eval["PredictedRank"]
            )
        ),
        "test_rank_mae": float(
            mean_absolute_error(
                qual_test_eval[QUALIFYING_TARGET],
                qual_test_eval["PredictedRank"]
            )
        )
    },

    "race": {
        "validation_mae": float(
            mean_absolute_error(
                val_df[RACE_TARGET],
                race_val_pred
            )
        ),
        "test_mae": float(
            mean_absolute_error(
                test_df[RACE_TARGET],
                race_test_pred
            )
        ),
        "validation_rank_mae": float(
            race_val_rank_mae
        ),
        "test_rank_mae": float(
            race_test_rank_mae
        ),
        "validation_dnf_aware_rank_mae": float(
            race_val_dnf_rank_mae
        ),
        "test_dnf_aware_rank_mae": float(
            race_test_dnf_rank_mae
        )
    },

    "dnf": {
        "validation_accuracy": float(
            accuracy_score(
                val_df["DNF"],
                dnf_val_pred
            )
        ),
        "test_accuracy": float(
            accuracy_score(
                test_df["DNF"],
                dnf_test_pred
            )
        )
    }
}

metrics_file = os.path.join(
    OUTPUT_DIR,
    "model_metrics_v3.json"
)

with open(
    metrics_file,
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        metrics,
        f,
        indent=4,
        ensure_ascii=False
    )

print(f"\nMetrics kaydedildi: {metrics_file}")


# ============================================================
# 19. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FINAL MODEL SUMMARY")
print("=" * 70)

print(
    f"\nQualifying Test MAE       : "
    f"{metrics['qualifying']['test_mae']:.4f}"
)

print(
    f"Qualifying Test Rank MAE  : "
    f"{metrics['qualifying']['test_rank_mae']:.4f}"
)

print(
    f"\nRace Test MAE             : "
    f"{metrics['race']['test_mae']:.4f}"
)

print(
    f"Race Test Rank MAE        : "
    f"{metrics['race']['test_rank_mae']:.4f}"
)

print(
    f"Race Test DNF-aware Rank  : "
    f"{metrics['race']['test_dnf_aware_rank_mae']:.4f}"
)

print(
    f"\nDNF Test Accuracy         : "
    f"{metrics['dnf']['test_accuracy']:.4f}"
)

print("\n" + "=" * 70)
print("İLK 20 TAHMİN")
print("=" * 70)

display_columns = [
    "Season",
    "Round",
    "DriverCode",
    "ConstructorName",
    "QualifyingPosition",
    "RaceRawPrediction",
    "DNFProbability",
    "RaceScore",
    "PredictedRacePosition",
    "ActualRacePosition",
    "Status"
]

print(
    prediction_2026[
        display_columns
    ]
    .sort_values(
        ["Round", "PredictedRacePosition"]
    )
    .head(20)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("MODEL TRAINING V3 TAMAMLANDI ✓")
print("=" * 70)