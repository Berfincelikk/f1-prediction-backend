# ============================================================
# F1 PREDICTION SYSTEM - WALK-FORWARD BACKTEST V4
# ============================================================
#
# Gerçek gelecek tahmin senaryosu:
#
# 2024 tahmini:
#   Eğitim -> 2018-2023
#
# 2025 tahmini:
#   Eğitim -> 2018-2024
#
# 2026 tahmini:
#   Eğitim -> 2018-2025
#
# Her yarıştan sonra gerçek sonuç eğitim havuzuna eklenir.
#
# Qualifying ve Race ayrı değerlendirilir.
#
# Metrikler:
#   - Raw MAE
#   - Rank MAE
#   - Exact Accuracy
#   - +/-1 Accuracy
#   - +/-2 Accuracy
#   - +/-3 Accuracy
#
# ============================================================

import os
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

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "outputs"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 2. FEATURES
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

print("=" * 75)
print("F1 WALK-FORWARD BACKTEST V4")
print("=" * 75)

print("\nFeature dataset yükleniyor...")

if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(
        f"Dataset bulunamadı:\n{DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print(f"Toplam kayıt: {len(df)}")
print(f"Toplam sütun: {len(df.columns)}")


# ============================================================
# 4. CHECKS
# ============================================================

required_columns = [
    "Season",
    "Round",
    "RaceName",
    "DriverRef",
    "FinishPosition",
    "QualifyingPosition"
]

for col in required_columns + FEATURES:
    if col not in df.columns:
        raise ValueError(
            f"Gerekli sütun bulunamadı: {col}"
        )

print("Gerekli sütun kontrolü: OK")


# ============================================================
# 5. SORT
# ============================================================

df = df.sort_values(
    [
        "Season",
        "Round",
        "DriverRef"
    ]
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
# 7. HELPER FUNCTIONS
# ============================================================

def prepare_X(data, medians):
    """
    Feature matrix hazırlar.

    Median değerler sadece o andaki training
    datasından hesaplanır.
    """

    X = data[FEATURES].copy()

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    X = X.fillna(medians)

    return X


def calculate_metrics(y_true, predictions):
    """
    Pozisyon tahmin metrikleri.
    """

    y_true = np.asarray(y_true)
    predictions = np.asarray(predictions)

    # Raw continuous MAE
    raw_mae = mean_absolute_error(
        y_true,
        predictions
    )

    raw_rmse = np.sqrt(
        mean_squared_error(
            y_true,
            predictions
        )
    )

    # Tahmini pozisyona yuvarla
    rounded_predictions = np.rint(
        predictions
    ).astype(int)

    # Pozisyon sınırlarını koru
    rounded_predictions = np.clip(
        rounded_predictions,
        1,
        22
    )

    # Rank MAE
    rank_mae = mean_absolute_error(
        y_true,
        rounded_predictions
    )

    absolute_error = np.abs(
        y_true - rounded_predictions
    )

    exact_accuracy = np.mean(
        absolute_error == 0
    )

    plus_minus_1 = np.mean(
        absolute_error <= 1
    )

    plus_minus_2 = np.mean(
        absolute_error <= 2
    )

    plus_minus_3 = np.mean(
        absolute_error <= 3
    )

    return {
        "raw_mae": raw_mae,
        "raw_rmse": raw_rmse,
        "rank_mae": rank_mae,
        "exact_accuracy": exact_accuracy,
        "plus_minus_1": plus_minus_1,
        "plus_minus_2": plus_minus_2,
        "plus_minus_3": plus_minus_3
    }


def train_model(train_data, target):
    """
    Belirli target için Random Forest modeli eğitir.
    """

    train_data = train_data[
        train_data[target].notna()
    ].copy()

    X_train = train_data[FEATURES].copy()
    y_train = train_data[target].copy()

    # Median yalnızca training verisinden
    medians = X_train.median()

    X_train = X_train.fillna(medians)

    model = RandomForestRegressor(
        n_estimators=700,
        criterion="absolute_error",
        max_features=0.8,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train
    )

    return model, medians


# ============================================================
# 8. BACKTEST SETTINGS
# ============================================================

BACKTEST_YEARS = [
    2024,
    2025,
    2026
]

print("\nBacktest yılları:")
print(BACKTEST_YEARS)


# ============================================================
# 9. RESULT STORAGE
# ============================================================

qualifying_results = []
race_results = []

qualifying_predictions_all = []
race_predictions_all = []


# ============================================================
# 10. WALK-FORWARD LOOP
# ============================================================

for backtest_year in BACKTEST_YEARS:

    print("\n")
    print("=" * 75)
    print(f"WALK-FORWARD YEAR: {backtest_year}")
    print("=" * 75)

    # --------------------------------------------------------
    # Training:
    # Sadece geçmiş sezonlar
    # --------------------------------------------------------

    historical_data = df[
        df["Season"] < backtest_year
    ].copy()

    year_data = df[
        df["Season"] == backtest_year
    ].copy()

    print(
        f"Geçmiş eğitim kayıtları: "
        f"{len(historical_data)}"
    )

    print(
        f"{backtest_year} test kayıtları: "
        f"{len(year_data)}"
    )

    # --------------------------------------------------------
    # Yarışları kronolojik sırada al
    # --------------------------------------------------------

    race_keys = (
        year_data[
            ["Season", "Round", "RaceName"]
        ]
        .drop_duplicates()
        .sort_values(
            ["Season", "Round"]
        )
    )

    year_qual_preds = []
    year_race_preds = []

    # ========================================================
    # RACE-BY-RACE
    # ========================================================

    for _, race_info in race_keys.iterrows():

        season = int(
            race_info["Season"]
        )

        round_no = int(
            race_info["Round"]
        )

        race_name = race_info[
            "RaceName"
        ]

        print(
            f"\n{season} R{round_no} - "
            f"{race_name}"
        )

        # ----------------------------------------------------
        # Current race
        # ----------------------------------------------------

        current_race = year_data[
            (year_data["Season"] == season) &
            (year_data["Round"] == round_no)
        ].copy()

        # ====================================================
        # QUALIFYING
        # ====================================================

        qual_test = current_race[
            current_race[
                "QualifyingPosition"
            ].notna()
        ].copy()

        if len(qual_test) > 0:

            print(
                f"  Qualifying test: "
                f"{len(qual_test)} driver"
            )

            # ------------------------------------------------
            # Model yalnızca geçmiş yarışlarla eğitiliyor
            # ------------------------------------------------

            qual_model, qual_medians = train_model(
                historical_data,
                "QualifyingPosition"
            )

            X_qual_test = prepare_X(
                qual_test,
                qual_medians
            )

            qual_pred = qual_model.predict(
                X_qual_test
            )

            qual_metrics = calculate_metrics(
                qual_test[
                    "QualifyingPosition"
                ],
                qual_pred
            )

            print(
                f"  Qualifying Raw MAE : "
                f"{qual_metrics['raw_mae']:.4f}"
            )

            print(
                f"  Qualifying Rank MAE: "
                f"{qual_metrics['rank_mae']:.4f}"
            )

            print(
                f"  Exact              : "
                f"{qual_metrics['exact_accuracy']:.2%}"
            )

            print(
                f"  +/-1               : "
                f"{qual_metrics['plus_minus_1']:.2%}"
            )

            print(
                f"  +/-2               : "
                f"{qual_metrics['plus_minus_2']:.2%}"
            )

            # ------------------------------------------------
            # Save race-level metrics
            # ------------------------------------------------

            qualifying_results.append({
                "Season": season,
                "Round": round_no,
                "RaceName": race_name,
                "Drivers": len(qual_test),

                "Raw_MAE":
                    qual_metrics["raw_mae"],

                "Raw_RMSE":
                    qual_metrics["raw_rmse"],

                "Rank_MAE":
                    qual_metrics["rank_mae"],

                "Exact_Accuracy":
                    qual_metrics["exact_accuracy"],

                "PlusMinus1":
                    qual_metrics["plus_minus_1"],

                "PlusMinus2":
                    qual_metrics["plus_minus_2"],

                "PlusMinus3":
                    qual_metrics["plus_minus_3"]
            })

            # ------------------------------------------------
            # Save driver predictions
            # ------------------------------------------------

            for i, (_, row) in enumerate(
                qual_test.iterrows()
            ):

                actual = float(
                    row["QualifyingPosition"]
                )

                predicted = float(
                    qual_pred[i]
                )

                rounded = int(
                    np.clip(
                        np.rint(predicted),
                        1,
                        22
                    )
                )

                qualifying_predictions_all.append({
                    "Season": season,
                    "Round": round_no,
                    "RaceName": race_name,
                    "DriverRef": row["DriverRef"],

                    "ActualPosition": actual,

                    "PredictedPosition": predicted,

                    "PredictedRank": rounded,

                    "AbsoluteError": abs(
                        actual - rounded
                    )
                })

        # ====================================================
        # RACE
        # ====================================================

        race_test = current_race[
            current_race[
                "FinishPosition"
            ].notna()
        ].copy()

        if len(race_test) > 0:

            print(
                f"  Race test       : "
                f"{len(race_test)} driver"
            )

            # ------------------------------------------------
            # Race model
            # ------------------------------------------------

            race_model, race_medians = train_model(
                historical_data,
                "FinishPosition"
            )

            X_race_test = prepare_X(
                race_test,
                race_medians
            )

            race_pred = race_model.predict(
                X_race_test
            )

            race_metrics_current = calculate_metrics(
                race_test[
                    "FinishPosition"
                ],
                race_pred
            )

            print(
                f"  Race Raw MAE      : "
                f"{race_metrics_current['raw_mae']:.4f}"
            )

            print(
                f"  Race Rank MAE     : "
                f"{race_metrics_current['rank_mae']:.4f}"
            )

            print(
                f"  Exact             : "
                f"{race_metrics_current['exact_accuracy']:.2%}"
            )

            print(
                f"  +/-1              : "
                f"{race_metrics_current['plus_minus_1']:.2%}"
            )

            print(
                f"  +/-2              : "
                f"{race_metrics_current['plus_minus_2']:.2%}"
            )

            # ------------------------------------------------
            # Save race-level metrics
            # ------------------------------------------------

            race_results.append({
                "Season": season,
                "Round": round_no,
                "RaceName": race_name,
                "Drivers": len(race_test),

                "Raw_MAE":
                    race_metrics_current["raw_mae"],

                "Raw_RMSE":
                    race_metrics_current["raw_rmse"],

                "Rank_MAE":
                    race_metrics_current["rank_mae"],

                "Exact_Accuracy":
                    race_metrics_current["exact_accuracy"],

                "PlusMinus1":
                    race_metrics_current["plus_minus_1"],

                "PlusMinus2":
                    race_metrics_current["plus_minus_2"],

                "PlusMinus3":
                    race_metrics_current["plus_minus_3"]
            })

            # ------------------------------------------------
            # Save driver predictions
            # ------------------------------------------------

            for i, (_, row) in enumerate(
                race_test.iterrows()
            ):

                actual = float(
                    row["FinishPosition"]
                )

                predicted = float(
                    race_pred[i]
                )

                rounded = int(
                    np.clip(
                        np.rint(predicted),
                        1,
                        22
                    )
                )

                race_predictions_all.append({
                    "Season": season,
                    "Round": round_no,
                    "RaceName": race_name,
                    "DriverRef": row["DriverRef"],

                    "ActualPosition": actual,

                    "PredictedPosition": predicted,

                    "PredictedRank": rounded,

                    "AbsoluteError": abs(
                        actual - rounded
                    )
                })

        # ====================================================
        # IMPORTANT:
        # Current race result AFTER prediction is added to
        # historical training data.
        #
        # This is what makes this a true walk-forward test.
        # ====================================================

        historical_data = pd.concat(
            [
                historical_data,
                current_race
            ],
            ignore_index=True
        )

        historical_data = historical_data.sort_values(
            [
                "Season",
                "Round",
                "DriverRef"
            ]
        ).reset_index(drop=True)


# ============================================================
# 11. CONVERT RESULTS TO DATAFRAME
# ============================================================

qualifying_results_df = pd.DataFrame(
    qualifying_results
)

race_results_df = pd.DataFrame(
    race_results
)

qualifying_predictions_df = pd.DataFrame(
    qualifying_predictions_all
)

race_predictions_df = pd.DataFrame(
    race_predictions_all
)


# ============================================================
# 12. OVERALL METRICS
# ============================================================

print("\n")
print("=" * 75)
print("OVERALL WALK-FORWARD RESULTS")
print("=" * 75)


def print_overall_metrics(
    results_df,
    name
):

    if len(results_df) == 0:
        return

    y_actual = results_df[
        "Drivers"
    ].values

    # --------------------------------------------------------
    # Race-level weighted average
    # --------------------------------------------------------

    total_drivers = results_df[
        "Drivers"
    ].sum()

    raw_mae = (
        results_df["Raw_MAE"] *
        results_df["Drivers"]
    ).sum() / total_drivers

    raw_rmse = (
        results_df["Raw_RMSE"] *
        results_df["Drivers"]
    ).sum() / total_drivers

    rank_mae = (
        results_df["Rank_MAE"] *
        results_df["Drivers"]
    ).sum() / total_drivers

    exact = (
        results_df["Exact_Accuracy"] *
        results_df["Drivers"]
    ).sum() / total_drivers

    pm1 = (
        results_df["PlusMinus1"] *
        results_df["Drivers"]
    ).sum() / total_drivers

    pm2 = (
        results_df["PlusMinus2"] *
        results_df["Drivers"]
    ).sum() / total_drivers

    pm3 = (
        results_df["PlusMinus3"] *
        results_df["Drivers"]
    ).sum() / total_drivers

    print(f"\n{name}")
    print("-" * 55)

    print(
        f"Raw MAE        : {raw_mae:.4f}"
    )

    print(
        f"Raw RMSE       : {raw_rmse:.4f}"
    )

    print(
        f"Rank MAE       : {rank_mae:.4f}"
    )

    print(
        f"Exact Accuracy : {exact:.2%}"
    )

    print(
        f"+/-1 Accuracy  : {pm1:.2%}"
    )

    print(
        f"+/-2 Accuracy  : {pm2:.2%}"
    )

    print(
        f"+/-3 Accuracy  : {pm3:.2%}"
    )

    return {
        "Raw_MAE": raw_mae,
        "Raw_RMSE": raw_rmse,
        "Rank_MAE": rank_mae,
        "Exact_Accuracy": exact,
        "PlusMinus1": pm1,
        "PlusMinus2": pm2,
        "PlusMinus3": pm3
    }


qual_overall = print_overall_metrics(
    qualifying_results_df,
    "QUALIFYING"
)

race_overall = print_overall_metrics(
    race_results_df,
    "RACE"
)


# ============================================================
# 13. YEARLY SUMMARY
# ============================================================

print("\n")
print("=" * 75)
print("YEARLY SUMMARY")
print("=" * 75)


def yearly_summary(results_df):

    if len(results_df) == 0:
        return pd.DataFrame()

    rows = []

    for year, group in results_df.groupby(
        "Season"
    ):

        total_drivers = group[
            "Drivers"
        ].sum()

        rows.append({
            "Season": int(year),

            "Raw_MAE":
                (
                    group["Raw_MAE"] *
                    group["Drivers"]
                ).sum() /
                total_drivers,

            "Rank_MAE":
                (
                    group["Rank_MAE"] *
                    group["Drivers"]
                ).sum() /
                total_drivers,

            "Exact_Accuracy":
                (
                    group["Exact_Accuracy"] *
                    group["Drivers"]
                ).sum() /
                total_drivers,

            "PlusMinus1":
                (
                    group["PlusMinus1"] *
                    group["Drivers"]
                ).sum() /
                total_drivers,

            "PlusMinus2":
                (
                    group["PlusMinus2"] *
                    group["Drivers"]
                ).sum() /
                total_drivers
        })

    return pd.DataFrame(rows)


qual_yearly = yearly_summary(
    qualifying_results_df
)

race_yearly = yearly_summary(
    race_results_df
)


print("\nQUALIFYING YEARLY")
print("-" * 75)

if len(qual_yearly) > 0:
    print(
        qual_yearly.to_string(
            index=False,
            formatters={
                "Raw_MAE": "{:.4f}".format,
                "Rank_MAE": "{:.4f}".format,
                "Exact_Accuracy": "{:.2%}".format,
                "PlusMinus1": "{:.2%}".format,
                "PlusMinus2": "{:.2%}".format
            }
        )
    )


print("\nRACE YEARLY")
print("-" * 75)

if len(race_yearly) > 0:
    print(
        race_yearly.to_string(
            index=False,
            formatters={
                "Raw_MAE": "{:.4f}".format,
                "Rank_MAE": "{:.4f}".format,
                "Exact_Accuracy": "{:.2%}".format,
                "PlusMinus1": "{:.2%}".format,
                "PlusMinus2": "{:.2%}".format
            }
        )
    )


# ============================================================
# 14. WORST RACES
# ============================================================

print("\n")
print("=" * 75)
print("WORST RACES")
print("=" * 75)


if len(qualifying_results_df) > 0:

    print("\nQualifying - En yüksek Rank MAE")

    print(
        qualifying_results_df
        .sort_values(
            "Rank_MAE",
            ascending=False
        )
        .head(10)[
            [
                "Season",
                "Round",
                "RaceName",
                "Rank_MAE",
                "Exact_Accuracy",
                "PlusMinus1",
                "PlusMinus2"
            ]
        ]
        .to_string(index=False)
    )


if len(race_results_df) > 0:

    print("\nRace - En yüksek Rank MAE")

    print(
        race_results_df
        .sort_values(
            "Rank_MAE",
            ascending=False
        )
        .head(10)[
            [
                "Season",
                "Round",
                "RaceName",
                "Rank_MAE",
                "Exact_Accuracy",
                "PlusMinus1",
                "PlusMinus2"
            ]
        ]
        .to_string(index=False)
    )


# ============================================================
# 15. BIGGEST DRIVER ERRORS
# ============================================================

print("\n")
print("=" * 75)
print("EN BÜYÜK DRIVER HATALARI")
print("=" * 75)


if len(race_predictions_df) > 0:

    print("\nRace")

    print(
        race_predictions_df
        .sort_values(
            "AbsoluteError",
            ascending=False
        )
        .head(20)
        .to_string(index=False)
    )


if len(qualifying_predictions_df) > 0:

    print("\nQualifying")

    print(
        qualifying_predictions_df
        .sort_values(
            "AbsoluteError",
            ascending=False
        )
        .head(20)
        .to_string(index=False)
    )


# ============================================================
# 16. SAVE RESULTS
# ============================================================

qual_results_path = os.path.join(
    OUTPUT_DIR,
    "walk_forward_v4_qualifying_by_race.csv"
)

race_results_path = os.path.join(
    OUTPUT_DIR,
    "walk_forward_v4_race_by_race.csv"
)

qual_predictions_path = os.path.join(
    OUTPUT_DIR,
    "walk_forward_v4_qualifying_predictions.csv"
)

race_predictions_path = os.path.join(
    OUTPUT_DIR,
    "walk_forward_v4_race_predictions.csv"
)

qual_yearly_path = os.path.join(
    OUTPUT_DIR,
    "walk_forward_v4_qualifying_summary.csv"
)

race_yearly_path = os.path.join(
    OUTPUT_DIR,
    "walk_forward_v4_race_summary.csv"
)


qualifying_results_df.to_csv(
    qual_results_path,
    index=False
)

race_results_df.to_csv(
    race_results_path,
    index=False
)

qualifying_predictions_df.to_csv(
    qual_predictions_path,
    index=False
)

race_predictions_df.to_csv(
    race_predictions_path,
    index=False
)

qual_yearly.to_csv(
    qual_yearly_path,
    index=False
)

race_yearly.to_csv(
    race_yearly_path,
    index=False
)


# ============================================================
# 17. FINAL OUTPUT
# ============================================================

print("\n")
print("=" * 75)
print("DOSYALAR KAYDEDİLDİ")
print("=" * 75)

print(
    f"Qualifying race results:\n"
    f"{qual_results_path}"
)

print(
    f"\nRace race results:\n"
    f"{race_results_path}"
)

print(
    f"\nQualifying predictions:\n"
    f"{qual_predictions_path}"
)

print(
    f"\nRace predictions:\n"
    f"{race_predictions_path}"
)

print(
    f"\nQualifying yearly summary:\n"
    f"{qual_yearly_path}"
)

print(
    f"\nRace yearly summary:\n"
    f"{race_yearly_path}"
)


# ============================================================
# 18. FINAL COMPARISON WITH V3
# ============================================================

print("\n")
print("=" * 75)
print("V3 vs V4 KARŞILAŞTIRMA")
print("=" * 75)

print(
    "\nÖnceki V3 Walk-Forward:"
)

print(
    "Qualifying Rank MAE : 2.3065"
)

print(
    "Race Rank MAE       : 3.7424"
)

if qual_overall is not None:

    print(
        "\nV4 Qualifying Rank MAE: "
        f"{qual_overall['Rank_MAE']:.4f}"
    )

    if qual_overall["Rank_MAE"] < 2.3065:
        print(
            "→ Qualifying V4 İYİLEŞTİ ✓"
        )
    else:
        print(
            "→ Qualifying V4 henüz iyileşmedi"
        )


if race_overall is not None:

    print(
        "\nV4 Race Rank MAE: "
        f"{race_overall['Rank_MAE']:.4f}"
    )

    if race_overall["Rank_MAE"] < 3.7424:
        print(
            "→ Race V4 İYİLEŞTİ ✓"
        )
    else:
        print(
            "→ Race V4 henüz iyileşmedi"
        )


print("\n")
print("=" * 75)
print("V4 WALK-FORWARD BACKTEST TAMAMLANDI ✓")
print("=" * 75)