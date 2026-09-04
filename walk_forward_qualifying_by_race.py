import os
import warnings
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.metrics import mean_absolute_error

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

print("=" * 80)
print("F1 PREDICTION SYSTEM")
print("2026 QUALIFYING RACE-BY-RACE WALK-FORWARD BACKTEST")
print("=" * 80)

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


# ============================================================
# 4. PREPROCESSOR
# ============================================================

def build_preprocessor():

    numeric_features = [
        col
        for col in QUALIFYING_FEATURES
        if col not in CATEGORICAL_FEATURES
    ]

    categorical_features = [
        col
        for col in QUALIFYING_FEATURES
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

def build_model():

    preprocessor = build_preprocessor()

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
# 6. QUALIFYING PREDICTION
# ============================================================

def predict_qualifying(train_df, test_df):

    model = build_model()

    model.fit(
        train_df[QUALIFYING_FEATURES],
        train_df["QualifyingPosition"]
    )

    raw_predictions = model.predict(
        test_df[QUALIFYING_FEATURES]
    )

    result = test_df[
        [
            "Season",
            "Round",
            "RaceName",
            "DriverID",
            "DriverCode",
            "GivenName",
            "FamilyName",
            "ConstructorName",
            "QualifyingPosition"
        ]
    ].copy()

    result["RawPrediction"] = raw_predictions

    # --------------------------------------------------------
    # Race içindeki tahminleri sıralama
    # --------------------------------------------------------

    result["PredictedPosition"] = (
        result
        .groupby(
            ["Season", "Round"]
        )["RawPrediction"]
        .rank(
            method="first",
            ascending=True
        )
        .astype(int)
    )

    result["AbsoluteError"] = (
        result["PredictedPosition"]
        - result["QualifyingPosition"]
    ).abs()

    return result


# ============================================================
# 7. 2026 RACE-BY-RACE WALK-FORWARD
# ============================================================

print("\n" + "=" * 80)
print("2026 QUALIFYING RACE-BY-RACE TEST")
print("=" * 80)

all_results = []
summary = []


races_2026 = (
    df[df["Season"] == 2026]
    [["Round", "RaceName"]]
    .drop_duplicates()
    .sort_values("Round")
)

print(
    f"\n2026 test yarış sayısı: "
    f"{len(races_2026)}"
)


for _, race_info in races_2026.iterrows():

    round_no = int(race_info["Round"])
    race_name = race_info["RaceName"]

    print("\n" + "-" * 80)
    print(
        f"2026 R{round_no} - {race_name}"
    )
    print("-" * 80)

    # --------------------------------------------------------
    # TRAIN:
    #
    # 2018-2025 +
    # daha önce tamamlanan 2026 qualifying sonuçları
    #
    # Mevcut yarışın qualifying sonucu eğitimde YOK.
    # --------------------------------------------------------

    train_df = df[
        (
            (df["Season"] < 2026)
            |
            (
                (df["Season"] == 2026)
                &
                (df["Round"] < round_no)
            )
        )
        &
        df["QualifyingPosition"].notna()
    ].copy()

    # --------------------------------------------------------
    # CURRENT QUALIFYING
    # --------------------------------------------------------

    test_df = df[
        (df["Season"] == 2026)
        &
        (df["Round"] == round_no)
        &
        df["QualifyingPosition"].notna()
    ].copy()

    if len(test_df) == 0:

        print(
            "Bu qualifying için test verisi yok, atlanıyor."
        )

        continue

    print(
        f"Train records: {len(train_df)}"
    )

    print(
        f"Current qualifying records: {len(test_df)}"
    )

    print(
        f"Training data up to: "
        f"{train_df['Season'].max()} R"
        f"{train_df[train_df['Season'] == train_df['Season'].max()]['Round'].max()}"
    )

    # --------------------------------------------------------
    # PREDICT
    # --------------------------------------------------------

    result = predict_qualifying(
        train_df,
        test_df
    )

    all_results.append(result)

    # --------------------------------------------------------
    # METRICS
    # --------------------------------------------------------

    raw_mae = mean_absolute_error(
        result["QualifyingPosition"],
        result["RawPrediction"]
    )

    rank_mae = mean_absolute_error(
        result["QualifyingPosition"],
        result["PredictedPosition"]
    )

    exact_accuracy = np.mean(
        result["PredictedPosition"]
        == result["QualifyingPosition"]
    )

    within_1 = np.mean(
        result["AbsoluteError"] <= 1
    )

    within_2 = np.mean(
        result["AbsoluteError"] <= 2
    )

    print(
        f"Raw MAE       : {raw_mae:.4f}"
    )

    print(
        f"Rank MAE      : {rank_mae:.4f}"
    )

    print(
        f"Exact Accuracy: {exact_accuracy * 100:.2f}%"
    )

    print(
        f"±1 Accuracy   : {within_1 * 100:.2f}%"
    )

    print(
        f"±2 Accuracy   : {within_2 * 100:.2f}%"
    )

    summary.append(
        {
            "Season": 2026,
            "Round": round_no,
            "RaceName": race_name,
            "Records": len(result),
            "RawMAE": raw_mae,
            "RankMAE": rank_mae,
            "ExactAccuracy": exact_accuracy,
            "Within1": within_1,
            "Within2": within_2
        }
    )


# ============================================================
# 8. COMBINE
# ============================================================

if len(all_results) == 0:

    raise RuntimeError(
        "Hiçbir qualifying sonucu oluşturulamadı."
    )


all_results_df = pd.concat(
    all_results,
    ignore_index=True
)

summary_df = pd.DataFrame(summary)


# ============================================================
# 9. OVERALL METRICS
# ============================================================

overall_raw_mae = mean_absolute_error(
    all_results_df["QualifyingPosition"],
    all_results_df["RawPrediction"]
)

overall_rank_mae = mean_absolute_error(
    all_results_df["QualifyingPosition"],
    all_results_df["PredictedPosition"]
)

overall_exact = np.mean(
    all_results_df["PredictedPosition"]
    == all_results_df["QualifyingPosition"]
)

overall_within1 = np.mean(
    all_results_df["AbsoluteError"] <= 1
)

overall_within2 = np.mean(
    all_results_df["AbsoluteError"] <= 2
)


# ============================================================
# 10. SAVE
# ============================================================

details_file = os.path.join(
    OUTPUT_DIR,
    "walk_forward_2026_qualifying_by_race.csv"
)

summary_file = os.path.join(
    OUTPUT_DIR,
    "walk_forward_2026_qualifying_summary.csv"
)

all_results_df.to_csv(
    details_file,
    index=False
)

summary_df.to_csv(
    summary_file,
    index=False
)


# ============================================================
# 11. FINAL REPORT
# ============================================================

print("\n\n" + "=" * 80)
print("2026 QUALIFYING RACE-BY-RACE WALK-FORWARD FINAL REPORT")
print("=" * 80)

print("\nQUALIFYING RACE-BY-RACE RESULTS")

print(
    summary_df[
        [
            "Round",
            "RaceName",
            "Records",
            "RawMAE",
            "RankMAE",
            "ExactAccuracy",
            "Within1",
            "Within2"
        ]
    ].to_string(index=False)
)

print("\n" + "-" * 80)

print(
    f"Overall Raw MAE       : "
    f"{overall_raw_mae:.4f}"
)

print(
    f"Overall Rank MAE      : "
    f"{overall_rank_mae:.4f}"
)

print(
    f"Overall Exact Accuracy: "
    f"{overall_exact * 100:.2f}%"
)

print(
    f"Overall ±1 Accuracy   : "
    f"{overall_within1 * 100:.2f}%"
)

print(
    f"Overall ±2 Accuracy   : "
    f"{overall_within2 * 100:.2f}%"
)


# ============================================================
# 12. BEST / WORST
# ============================================================

best_race = summary_df.loc[
    summary_df["RankMAE"].idxmin()
]

worst_race = summary_df.loc[
    summary_df["RankMAE"].idxmax()
]

print("\n" + "-" * 80)

print(
    f"En iyi qualifying: "
    f"R{int(best_race['Round'])} "
    f"{best_race['RaceName']} "
    f"→ Rank MAE {best_race['RankMAE']:.4f}"
)

print(
    f"En kötü qualifying: "
    f"R{int(worst_race['Round'])} "
    f"{worst_race['RaceName']} "
    f"→ Rank MAE {worst_race['RankMAE']:.4f}"
)


# ============================================================
# 13. DRIVER ERRORS
# ============================================================

driver_errors = (
    all_results_df
    .groupby("DriverCode")["AbsoluteError"]
    .agg(
        AverageError="mean",
        MedianError="median",
        MaxError="max",
        Races="count"
    )
    .sort_values(
        "AverageError",
        ascending=False
    )
)

print("\n" + "-" * 80)
print("EN YÜKSEK ORTALAMA QUALIFYING HATASI")

print(
    driver_errors
    .head(10)
    .to_string()
)


# ============================================================
# 14. LARGEST ERRORS
# ============================================================

largest_errors = (
    all_results_df
    .sort_values(
        "AbsoluteError",
        ascending=False
    )
    [
        [
            "Round",
            "RaceName",
            "DriverCode",
            "ConstructorName",
            "RawPrediction",
            "PredictedPosition",
            "QualifyingPosition",
            "AbsoluteError"
        ]
    ]
    .head(20)
)

print("\n" + "-" * 80)
print("EN BÜYÜK 20 QUALIFYING TAHMİN HATASI")

print(
    largest_errors.to_string(
        index=False
    )
)


# ============================================================
# 15. FILES
# ============================================================

print("\n" + "=" * 80)
print("DOSYALAR")
print("=" * 80)

print(
    f"Detaylı sonuçlar:\n{details_file}"
)

print(
    f"\nQualifying özeti:\n{summary_file}"
)

print("\n" + "=" * 80)
print("QUALIFYING RACE-BY-RACE WALK-FORWARD TAMAMLANDI ✓")
print("=" * 80)