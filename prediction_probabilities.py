import os
import warnings
import joblib
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")


# ============================================================
# F1 PREDICTION SYSTEM
# PREDICTION + PROBABILITY ENGINE
# ============================================================


# ============================================================
# 1. AYARLAR
# ============================================================

DATA_DIR = r"C:\Users\berfi\F1_Prediction_System\data"
MODEL_DIR = r"C:\Users\berfi\F1_Prediction_System\models"
OUTPUT_DIR = r"C:\Users\berfi\F1_Prediction_System\outputs"

os.makedirs(OUTPUT_DIR, exist_ok=True)


FEATURE_FILE = os.path.join(
    DATA_DIR,
    "feature_dataset.csv"
)

QUAL_MODEL_FILE = os.path.join(
    MODEL_DIR,
    "qualifying_model.pkl"
)

RACE_MODEL_FILE = os.path.join(
    MODEL_DIR,
    "race_model.pkl"
)


# ============================================================
# 2. BAŞLANGIÇ
# ============================================================

print("=" * 70)
print("F1 PREDICTION + PROBABILITY ENGINE")
print("=" * 70)


# ============================================================
# 3. VERİYİ OKU
# ============================================================

print("\nFeature dataset okunuyor...")

df = pd.read_csv(
    FEATURE_FILE
)

df["Season"] = pd.to_numeric(
    df["Season"],
    errors="coerce"
)

df["Round"] = pd.to_numeric(
    df["Round"],
    errors="coerce"
)

print(
    f"Dataset: "
    f"{df.shape[0]} satır x {df.shape[1]} sütun"
)


# ============================================================
# 4. FEATURE LİSTESİ
# ============================================================

feature_columns = [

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


categorical_features = [
    "DriverID",
    "ConstructorID",
    "CircuitID"
]


# ============================================================
# 5. MODEL FEATURE'LARI
# ============================================================

qualifying_features = (
    feature_columns +
    categorical_features
)


race_features = (
    feature_columns +
    categorical_features +
    ["QualifyingPosition"]
)


# ============================================================
# 6. MODELLERİ YÜKLE
# ============================================================

print("\nModeller yükleniyor...")


qualifying_model = joblib.load(
    QUAL_MODEL_FILE
)


race_model = joblib.load(
    RACE_MODEL_FILE
)


print("Qualifying modeli: OK")
print("Race modeli      : OK")


# ============================================================
# 7. 2026 TEST VERİSİ
# ============================================================

test_df = df[
    df["Season"] == 2026
].copy()


print("\n" + "=" * 70)
print("2026 TEST VERİSİ")
print("=" * 70)


print(
    f"2026 kayıt sayısı: "
    f"{len(test_df)}"
)


# ============================================================
# 8. QUALIFYING TAHMİNLERİ
# ============================================================

print("\nQualifying tahminleri oluşturuluyor...")


qualifying_test_df = test_df[
    test_df["QualifyingPosition"].notna()
].copy()


qualifying_predictions = (
    qualifying_model.predict(
        qualifying_test_df[
            qualifying_features
        ]
    )
)


qualifying_test_df[
    "PredictedQualifyingPosition"
] = qualifying_predictions


# Tahmini pozisyonu mantıklı aralıkta tut
qualifying_test_df[
    "PredictedQualifyingPosition"
] = (
    qualifying_test_df[
        "PredictedQualifyingPosition"
    ]
    .clip(
        lower=1,
        upper=22
    )
)


# ============================================================
# 9. QUALIFYING POZİSYON OLASILIKLARI
# ============================================================

print("Qualifying position probabilities oluşturuluyor...")


def calculate_position_probabilities(
    model,
    X,
    min_position=1,
    max_position=22
):

    """
    RandomForestRegressor içindeki
    decision tree tahminlerini kullanarak
    pozisyon dağılımı oluşturur.
    """

    preprocessor = model.named_steps[
        "preprocessor"
    ]

    rf_model = model.named_steps[
        "model"
    ]

    X_transformed = (
        preprocessor.transform(X)
    )

    tree_predictions = np.column_stack(
        [
            estimator.predict(X_transformed)
            for estimator in rf_model.estimators_
        ]
    )

    probability_matrix = []

    for row in tree_predictions:

        rounded_predictions = np.rint(
            row
        ).astype(int)

        probabilities = []

        for position in range(
            min_position,
            max_position + 1
        ):

            probability = (
                np.mean(
                    rounded_predictions
                    == position
                )
            )

            probabilities.append(
                probability
            )

        probability_matrix.append(
            probabilities
        )

    return np.array(
        probability_matrix
    )


qual_probabilities = (
    calculate_position_probabilities(
        qualifying_model,
        qualifying_test_df[
            qualifying_features
        ]
    )
)


# ============================================================
# 10. QUALIFYING SONUÇLARI
# ============================================================

qualifying_test_df[
    "WinProbability"
] = (
    qual_probabilities[:, 0]
)


qualifying_test_df[
    "PodiumProbability"
] = (
    qual_probabilities[:, :3]
    .sum(axis=1)
)


qualifying_test_df[
    "Top5Probability"
] = (
    qual_probabilities[:, :5]
    .sum(axis=1)
)


qualifying_test_df[
    "Top10Probability"
] = (
    qual_probabilities[:, :10]
    .sum(axis=1)
)


# ============================================================
# 11. RACE TAHMİNLERİ
# ============================================================

print("\nRace tahminleri oluşturuluyor...")


race_test_df = test_df[
    test_df["FinishPosition"].notna()
].copy()


race_predictions = (
    race_model.predict(
        race_test_df[
            race_features
        ]
    )
)


race_test_df[
    "PredictedRacePosition"
] = race_predictions


race_test_df[
    "PredictedRacePosition"
] = (
    race_test_df[
        "PredictedRacePosition"
    ]
    .clip(
        lower=1,
        upper=22
    )
)


# ============================================================
# 12. RACE POZİSYON OLASILIKLARI
# ============================================================

print("Race position probabilities oluşturuluyor...")


race_probabilities = (
    calculate_position_probabilities(
        race_model,
        race_test_df[
            race_features
        ]
    )
)


# ============================================================
# 13. RACE SONUÇLARI
# ============================================================

race_test_df[
    "WinProbability"
] = (
    race_probabilities[:, 0]
)


race_test_df[
    "PodiumProbability"
] = (
    race_probabilities[:, :3]
    .sum(axis=1)
)


race_test_df[
    "Top5Probability"
] = (
    race_probabilities[:, :5]
    .sum(axis=1)
)


race_test_df[
    "Top10Probability"
] = (
    race_probabilities[:, :10]
    .sum(axis=1)
)


# ============================================================
# 14. YÜZDE FORMATINA ÇEVİR
# ============================================================

probability_columns = [
    "WinProbability",
    "PodiumProbability",
    "Top5Probability",
    "Top10Probability"
]


for column in probability_columns:

    qualifying_test_df[
        column + "_Percent"
    ] = (
        qualifying_test_df[column] * 100
    )

    race_test_df[
        column + "_Percent"
    ] = (
        race_test_df[column] * 100
    )


# ============================================================
# 15. QUALIFYING RAPORU
# ============================================================

qualifying_report_columns = [

    "Season",
    "Round",
    "DriverRef",
    "QualifyingPosition",
    "PredictedQualifyingPosition",

    "WinProbability_Percent",
    "PodiumProbability_Percent",
    "Top5Probability_Percent",
    "Top10Probability_Percent"
]


qualifying_report = (
    qualifying_test_df[
        qualifying_report_columns
    ]
    .copy()
)


qualifying_report = (
    qualifying_report
    .sort_values(
        [
            "Season",
            "Round",
            "PredictedQualifyingPosition"
        ]
    )
)


# ============================================================
# 16. RACE RAPORU
# ============================================================

race_report_columns = [

    "Season",
    "Round",
    "DriverRef",

    "QualifyingPosition",

    "FinishPosition",
    "PredictedRacePosition",

    "WinProbability_Percent",
    "PodiumProbability_Percent",
    "Top5Probability_Percent",
    "Top10Probability_Percent"
]


race_report = (
    race_test_df[
        race_report_columns
    ]
    .copy()
)


race_report = (
    race_report
    .sort_values(
        [
            "Season",
            "Round",
            "PredictedRacePosition"
        ]
    )
)


# ============================================================
# 17. YUVARLAMA
# ============================================================

qualifying_report[
    "PredictedQualifyingPosition"
] = qualifying_report[
    "PredictedQualifyingPosition"
].round(2)


race_report[
    "PredictedRacePosition"
] = race_report[
    "PredictedRacePosition"
].round(2)


for column in [
    "WinProbability_Percent",
    "PodiumProbability_Percent",
    "Top5Probability_Percent",
    "Top10Probability_Percent"
]:

    qualifying_report[column] = (
        qualifying_report[column]
        .round(2)
    )

    race_report[column] = (
        race_report[column]
        .round(2)
    )


# ============================================================
# 18. CSV KAYDET
# ============================================================

qualifying_output = os.path.join(
    OUTPUT_DIR,
    "qualifying_probability_results_2026.csv"
)


race_output = os.path.join(
    OUTPUT_DIR,
    "race_probability_results_2026.csv"
)


qualifying_report.to_csv(
    qualifying_output,
    index=False,
    encoding="utf-8-sig"
)


race_report.to_csv(
    race_output,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 19. QUALIFYING ÖRNEĞİ
# ============================================================

print("\n" + "=" * 70)
print("QUALIFYING PROBABILITY SONUÇLARI")
print("=" * 70)


print(
    qualifying_report
    .head(25)
    .to_string(index=False)
)


# ============================================================
# 20. RACE ÖRNEĞİ
# ============================================================

print("\n" + "=" * 70)
print("RACE PROBABILITY SONUÇLARI")
print("=" * 70)


print(
    race_report
    .head(25)
    .to_string(index=False)
)


# ============================================================
# 21. DOSYA SONUCU
# ============================================================

print("\n" + "=" * 70)
print("PROBABILITY ENGINE TAMAMLANDI ✓")
print("=" * 70)


print(
    f"\nQualifying sonuçları:"
    f"\n{qualifying_output}"
)


print(
    f"\nRace sonuçları:"
    f"\n{race_output}"
)