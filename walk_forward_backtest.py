import os
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error

warnings.filterwarnings("ignore")


# ============================================================
# 1. PATHS
# ============================================================

PROJECT_DIR = r"C:\Users\berfi\F1_Prediction_System"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

os.makedirs(OUTPUT_DIR, exist_ok=True)

FEATURE_FILE = os.path.join(
    DATA_DIR,
    "feature_dataset.csv"
)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 75)
print("F1 PREDICTION SYSTEM - WALK-FORWARD BACKTEST")
print("=" * 75)

df = pd.read_csv(FEATURE_FILE)

df = df.sort_values(
    ["Season", "Round", "DriverID"]
).reset_index(drop=True)

print(f"\nDataset: {df.shape}")


# ============================================================
# 3. FEATURES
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


# ============================================================
# 4. PREPROCESSOR
# ============================================================

def build_preprocessor(feature_columns):

    numeric_features = [
        col
        for col in feature_columns
        if col not in CATEGORICAL_FEATURES
    ]

    categorical_features = [
        col
        for col in feature_columns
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

    return ColumnTransformer(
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


# ============================================================
# 5. MODEL
# ============================================================

def build_model(feature_columns):

    preprocessor = build_preprocessor(
        feature_columns
    )

    model = RandomForestRegressor(
        n_estimators=500,
        criterion="absolute_error",
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    return Pipeline(
        steps=[
            (
                "preprocessor",
                preprocessor
            ),
            (
                "model",
                model
            )
        ]
    )


# ============================================================
# 6. METRIC FUNCTIONS
# ============================================================

def calculate_rank_predictions(
    result_df,
    prediction_column
):

    result_df = result_df.copy()

    result_df["PredictedRank"] = (
        result_df
        .groupby(
            ["Season", "Round"]
        )[prediction_column]
        .rank(
            method="first",
            ascending=True
        )
    )

    return result_df


def calculate_exact_accuracy(
    actual,
    predicted
):

    return np.mean(
        np.round(predicted) == actual
    )


def calculate_within_tolerance(
    actual,
    predicted,
    tolerance
):

    return np.mean(
        np.abs(
            np.round(predicted) - actual
        ) <= tolerance
    )


# ============================================================
# 7. WALK-FORWARD SETTINGS
# ============================================================

# Each target season is predicted using ONLY
# seasons before it.

TARGET_YEARS = [
    2024,
    2025,
    2026
]


# ============================================================
# 8. QUALIFYING WALK-FORWARD
# ============================================================

print("\n" + "=" * 75)
print("QUALIFYING WALK-FORWARD")
print("=" * 75)

qualifying_results = []

for target_year in TARGET_YEARS:

    print("\n" + "-" * 75)
    print(
        f"Target Season: {target_year}"
    )

    train = df[
        df["Season"] < target_year
    ].copy()

    test = df[
        df["Season"] == target_year
    ].copy()

    # Qualifying target must exist.
    train = train[
        train["QualifyingPosition"].notna()
    ].copy()

    test = test[
        test["QualifyingPosition"].notna()
    ].copy()

    if len(train) == 0 or len(test) == 0:
        print("Yeterli veri yok, atlanıyor.")
        continue

    print(
        f"Train: {train['Season'].min()}-"
        f"{train['Season'].max()} "
        f"({len(train)} records)"
    )

    print(
        f"Test : {target_year} "
        f"({len(test)} records)"
    )

    model = build_model(
        QUALIFYING_FEATURES
    )

    print("Model eğitiliyor...")

    model.fit(
        train[QUALIFYING_FEATURES],
        train["QualifyingPosition"]
    )

    predictions = model.predict(
        test[QUALIFYING_FEATURES]
    )

    temp = test[
        [
            "Season",
            "Round",
            "DriverCode",
            "QualifyingPosition"
        ]
    ].copy()

    temp["Prediction"] = predictions

    temp = calculate_rank_predictions(
        temp,
        "Prediction"
    )

    raw_mae = mean_absolute_error(
        temp["QualifyingPosition"],
        temp["Prediction"]
    )

    rank_mae = mean_absolute_error(
        temp["QualifyingPosition"],
        temp["PredictedRank"]
    )

    print(
        f"RAW MAE : {raw_mae:.4f}"
    )

    print(
        f"RANK MAE: {rank_mae:.4f}"
    )

    qualifying_results.append(
        {
            "TargetSeason": target_year,
            "TrainEndYear": target_year - 1,
            "Records": len(test),
            "RawMAE": raw_mae,
            "RankMAE": rank_mae
        }
    )


# ============================================================
# 9. RACE WALK-FORWARD
# ============================================================

print("\n" + "=" * 75)
print("RACE WALK-FORWARD")
print("=" * 75)

race_results = []

for target_year in TARGET_YEARS:

    print("\n" + "-" * 75)
    print(
        f"Target Season: {target_year}"
    )

    train = df[
        df["Season"] < target_year
    ].copy()

    test = df[
        df["Season"] == target_year
    ].copy()

    # Race target must exist.
    train = train[
        train["FinishPosition"].notna()
    ].copy()

    test = test[
        test["FinishPosition"].notna()
    ].copy()

    if len(train) == 0 or len(test) == 0:
        print("Yeterli veri yok, atlanıyor.")
        continue

    print(
        f"Train: {train['Season'].min()}-"
        f"{train['Season'].max()} "
        f"({len(train)} records)"
    )

    print(
        f"Test : {target_year} "
        f"({len(test)} records)"
    )

    model = build_model(
        RACE_FEATURES
    )

    print("Model eğitiliyor...")

    model.fit(
        train[RACE_FEATURES],
        train["FinishPosition"]
    )

    predictions = model.predict(
        test[RACE_FEATURES]
    )

    temp = test[
        [
            "Season",
            "Round",
            "DriverCode",
            "FinishPosition"
        ]
    ].copy()

    temp["Prediction"] = predictions

    temp = calculate_rank_predictions(
        temp,
        "Prediction"
    )

    raw_mae = mean_absolute_error(
        temp["FinishPosition"],
        temp["Prediction"]
    )

    rank_mae = mean_absolute_error(
        temp["FinishPosition"],
        temp["PredictedRank"]
    )

    exact = calculate_exact_accuracy(
        temp["FinishPosition"],
        temp["PredictedRank"]
    )

    plus_minus_1 = calculate_within_tolerance(
        temp["FinishPosition"],
        temp["PredictedRank"],
        1
    )

    plus_minus_2 = calculate_within_tolerance(
        temp["FinishPosition"],
        temp["PredictedRank"],
        2
    )

    print(
        f"RAW MAE : {raw_mae:.4f}"
    )

    print(
        f"RANK MAE: {rank_mae:.4f}"
    )

    print(
        f"Exact Rank Accuracy: "
        f"{exact * 100:.2f}%"
    )

    print(
        f"±1 Accuracy: "
        f"{plus_minus_1 * 100:.2f}%"
    )

    print(
        f"±2 Accuracy: "
        f"{plus_minus_2 * 100:.2f}%"
    )

    race_results.append(
        {
            "TargetSeason": target_year,
            "TrainEndYear": target_year - 1,
            "Records": len(test),
            "RawMAE": raw_mae,
            "RankMAE": rank_mae,
            "ExactAccuracy": exact,
            "Within1": plus_minus_1,
            "Within2": plus_minus_2
        }
    )


# ============================================================
# 10. RESULTS DATAFRAMES
# ============================================================

qualifying_summary = pd.DataFrame(
    qualifying_results
)

race_summary = pd.DataFrame(
    race_results
)


# ============================================================
# 11. SAVE RESULTS
# ============================================================

qualifying_file = os.path.join(
    OUTPUT_DIR,
    "walk_forward_qualifying_summary.csv"
)

race_file = os.path.join(
    OUTPUT_DIR,
    "walk_forward_race_summary.csv"
)

qualifying_summary.to_csv(
    qualifying_file,
    index=False
)

race_summary.to_csv(
    race_file,
    index=False
)


# ============================================================
# 12. OVERALL SUMMARY
# ============================================================

print("\n" + "=" * 75)
print("WALK-FORWARD FINAL SUMMARY")
print("=" * 75)

if len(qualifying_summary) > 0:

    print("\nQUALIFYING")

    print(
        qualifying_summary.to_string(
            index=False
        )
    )

    print(
        "\nOverall Qualifying RAW MAE: "
        f"{qualifying_summary['RawMAE'].mean():.4f}"
    )

    print(
        "Overall Qualifying RANK MAE: "
        f"{qualifying_summary['RankMAE'].mean():.4f}"
    )


if len(race_summary) > 0:

    print("\nRACE")

    print(
        race_summary.to_string(
            index=False
        )
    )

    print(
        "\nOverall Race RAW MAE: "
        f"{race_summary['RawMAE'].mean():.4f}"
    )

    print(
        "Overall Race RANK MAE: "
        f"{race_summary['RankMAE'].mean():.4f}"
    )

    print(
        "Overall Exact Accuracy: "
        f"{race_summary['ExactAccuracy'].mean() * 100:.2f}%"
    )

    print(
        "Overall ±1 Accuracy: "
        f"{race_summary['Within1'].mean() * 100:.2f}%"
    )

    print(
        "Overall ±2 Accuracy: "
        f"{race_summary['Within2'].mean() * 100:.2f}%"
    )


print("\n" + "=" * 75)
print("DOSYALAR")
print("=" * 75)

print(
    f"Qualifying: {qualifying_file}"
)

print(
    f"Race      : {race_file}"
)

print("\n" + "=" * 75)
print("WALK-FORWARD BACKTEST TAMAMLANDI ✓")
print("=" * 75)