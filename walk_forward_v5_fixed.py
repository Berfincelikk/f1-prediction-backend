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
# WALK-FORWARD BACKTEST V5
# ============================================================
#
# Amaç:
# Gerçek yarış/qualifying zaman akışını taklit ederek
# V5 modelinin daha önce görmediği yarışlardaki performansını
# ölçmek.
#
# QUALIFYING:
#   Geçmiş yarışlar -> model eğitimi
#   Yeni qualifying -> tahmin
#
# RACE:
#   Geçmiş yarışlar -> model eğitimi
#   Yeni yarışın gerçek qualifying/grid bilgisi
#   -> race tahmini
#
# Zaman sızıntısı yok:
# Her yarış için yalnızca o yarıştan ÖNCEKİ yarışlar
# eğitim verisi olarak kullanılır.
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


# Walk-forward sonuç dosyaları

QUALIFYING_RESULTS_FILE = os.path.join(
    OUTPUT_DIR,
    "walk_forward_qualifying_v5.csv"
)

RACE_RESULTS_FILE = os.path.join(
    OUTPUT_DIR,
    "walk_forward_race_v5.csv"
)

QUALIFYING_RACE_SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "walk_forward_qualifying_race_summary_v5.csv"
)

METRICS_FILE = os.path.join(
    OUTPUT_DIR,
    "walk_forward_metrics_v5.json"
)

QUALIFYING_ERRORS_FILE = os.path.join(
    OUTPUT_DIR,
    "walk_forward_qualifying_errors_v5.csv"
)

RACE_ERRORS_FILE = os.path.join(
    OUTPUT_DIR,
    "walk_forward_race_errors_v5.csv"
)


# ============================================================
# 2. FEATURE LİSTELERİ
# ============================================================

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


RACE_FEATURES = QUALIFYING_FEATURES + [

    "current_qualifying_position",
    "current_grid_position",
    "qualifying_grid_gap",
    "qualifying_grid_gap_abs",
    "qualifying_grid_same"
]


# ============================================================
# 3. MODEL AYARLARI
# ============================================================

MODEL_PARAMETERS = {

    "n_estimators": 700,

    "criterion": "absolute_error",

    "max_features": 0.8,

    "min_samples_leaf": 2,

    "random_state": 42,

    "n_jobs": -1
}


# ============================================================
# 4. BAŞLANGIÇ
# ============================================================

print("=" * 80)
print("F1 WALK-FORWARD BACKTEST V5")
print("=" * 80)

print("\nQualifying feature sayısı:", len(QUALIFYING_FEATURES))
print("Race feature sayısı      :", len(RACE_FEATURES))

print("\nRace modelindeki V5 feature'ları:")

for feature in RACE_FEATURES[-5:]:
    print("  +", feature)


# ============================================================
# 5. DATASET YÜKLE
# ============================================================

print("\n" + "=" * 80)
print("DATASET YÜKLENİYOR")
print("=" * 80)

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
# 6. GEREKLİ SÜTUN KONTROLÜ
# ============================================================

required_columns = [

    "Season",
    "Round",
    "RaceID",
    "DriverID",
    "DriverRef",

    "QualifyingPosition",
    "FinishPosition",

    "current_qualifying_position",
    "current_grid_position",
    "qualifying_grid_gap",
    "qualifying_grid_gap_abs",
    "qualifying_grid_same"
]

required_columns += QUALIFYING_FEATURES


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
# 7. NUMERIC DÖNÜŞÜMLER
# ============================================================

numeric_columns = list(
    set(
        QUALIFYING_FEATURES
        + RACE_FEATURES
        + [
            "Season",
            "Round",
            "RaceID",
            "DriverID",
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

else:

    df = df.sort_values(
        [
            "Season",
            "Round",
            "RaceID",
            "DriverID"
        ]
    ).reset_index(drop=True)


# ============================================================
# 9. MEDIAN IMPUTATION
# ============================================================

def apply_train_medians(
    train_data,
    test_data,
    feature_columns
):
    """
    Median yalnızca geçmiş training verisinden hesaplanır.
    Test yarışının bilgisi median hesaplamasında kullanılmaz.
    """

    train_data = train_data.copy()
    test_data = test_data.copy()

    medians = {}

    for feature in feature_columns:

        median_value = (
            train_data[feature]
            .median()
        )

        if pd.isna(median_value):

            median_value = 0.0

        medians[feature] = float(
            median_value
        )

        train_data[feature] = (
            train_data[feature]
            .fillna(median_value)
        )

        test_data[feature] = (
            test_data[feature]
            .fillna(median_value)
        )

    return (
        train_data,
        test_data,
        medians
    )


# ============================================================
# 10. MODEL OLUŞTURMA
# ============================================================

def create_model():

    return RandomForestRegressor(
        **MODEL_PARAMETERS
    )


# ============================================================
# 11. METRİK FONKSİYONLARI
# ============================================================

def calculate_metrics(
    actual,
    predicted
):
    """
    Genel pozisyon tahmin metriklerini hesaplar.

    MAE / RMSE sürekli model tahmini üzerinden hesaplanır.
    Exact, tahmin en yakın tam pozisyona yuvarlandıktan sonra hesaplanır.
    ±1 / ±2 / ±3 sürekli tahminin mutlak hatası üzerinden hesaplanır.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    valid_mask = np.isfinite(actual) & np.isfinite(predicted)

    actual = actual[valid_mask]
    predicted = predicted[valid_mask]

    if len(actual) == 0:
        return {
            "mae": None,
            "rmse": None,
            "exact": None,
            "within_1": None,
            "within_2": None,
            "within_3": None
        }

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    absolute_error = np.abs(actual - predicted)

    rounded_predicted = np.clip(
        np.rint(predicted),
        1,
        22
    )

    exact = np.mean(
        rounded_predicted == actual
    )

    within_1 = np.mean(absolute_error <= 1)
    within_2 = np.mean(absolute_error <= 2)
    within_3 = np.mean(absolute_error <= 3)

    return {
        "mae": float(mae),
        "rmse": float(rmse),
        "exact": float(exact),
        "within_1": float(within_1),
        "within_2": float(within_2),
        "within_3": float(within_3)
    }


# ============================================================
# 12. RANK METRİĞİ
# ============================================================

def calculate_rank_mae(
    actual,
    predicted
):
    """
    Aynı yarış içindeki tahminlerin sıralamasını karşılaştırır.

    Örneğin:
    Gerçek:
    1, 2, 3, 4

    Tahmin:
    1.2, 2.8, 3.1, 5.0

    Önce gerçek ve tahmin değerlerini sıralamaya çevirir.
    Daha sonra iki sıralama arasındaki ortalama farkı hesaplar.

    NOT:
    Bu fonksiyon TEK BİR YARIŞ için kullanılmalıdır.
    """

    actual = np.asarray(
        actual,
        dtype=float
    )

    predicted = np.asarray(
        predicted,
        dtype=float
    )

    # Gerçek sıralama
    actual_order = np.argsort(
        np.argsort(actual)
    ) + 1

    # Tahmin sıralaması
    predicted_order = np.argsort(
        np.argsort(predicted)
    ) + 1

    # Ortalama sıralama hatası
    rank_mae = np.mean(
        np.abs(
            actual_order - predicted_order
        )
    )

    return float(rank_mae)



def calculate_overall_rank_mae(results_df):
    """
    Birden fazla yarış içeren sonuçlarda Rank MAE'yi doğru hesaplar.

    Her RaceID için Rank MAE ayrı hesaplanır.
    Daha sonra yarış bazlı Rank MAE değerlerinin ortalaması alınır.
    """

    if results_df is None or len(results_df) == 0:
        return None

    rank_values = []

    for _, race_group in results_df.groupby(
        "RaceID",
        sort=False
    ):
        if len(race_group) < 2:
            continue

        rank_values.append(
            calculate_rank_mae(
                race_group["ActualPosition"].values,
                race_group["PredictedPosition"].values
            )
        )

    if not rank_values:
        return None

    return float(np.mean(rank_values))

# ============================================================
# 13. YARIŞ LİSTESİ
# ============================================================

race_keys = (
    df[
        [
            "Season",
            "Round",
            "RaceID"
        ]
    ]
    .drop_duplicates()
    .sort_values(
        [
            "Season",
            "Round"
        ]
    )
    .reset_index(drop=True)
)


print("\n" + "=" * 80)
print("YARIŞ SAYISI")
print("=" * 80)

print(
    "Toplam yarış:",
    len(race_keys)
)


# ============================================================
# 14. TEST BAŞLANGICI
# ============================================================

# 2024'ten itibaren walk-forward test ediyoruz.
#
# Her yeni yarışta:
#
# Önceki tüm yarışlar -> TRAIN
# Şu anki yarış       -> TEST
#
# Böylece gelecek bilgi kullanılmıyor.

TEST_START_SEASON = 2024


test_races = race_keys[
    race_keys["Season"] >= TEST_START_SEASON
].copy()


print(
    f"\nWalk-forward test başlangıcı: "
    f"{TEST_START_SEASON}"
)

print(
    f"Test edilecek yarış sayısı: "
    f"{len(test_races)}"
)


# ============================================================
# 15. SONUÇ LİSTELERİ
# ============================================================

qualifying_results = []

race_results = []

race_summary = []


# ============================================================
# 16. YARIŞ YARIŞ WALK-FORWARD
# ============================================================

print("\n" + "=" * 80)
print("WALK-FORWARD BAŞLIYOR")
print("=" * 80)


for race_number, (_, race_info) in enumerate(
    test_races.iterrows(),
    start=1
):

    season = int(
        race_info["Season"]
    )

    round_number = int(
        race_info["Round"]
    )

    race_id = int(
        race_info["RaceID"]
    )


    print(
        f"\n[{race_number}/{len(test_races)}] "
        f"{season} R{round_number}"
    )


    # ========================================================
    # CURRENT RACE
    # ========================================================

    current_race = df[
        df["RaceID"] == race_id
    ].copy()


    if len(current_race) == 0:

        print(
            "  Yarış verisi bulunamadı. Atlanıyor."
        )

        continue


    # ========================================================
    # PREVIOUS DATA
    # ========================================================

    previous_races = df[
        (
            (df["Season"] < season)
            |
            (
                (df["Season"] == season)
                &
                (df["Round"] < round_number)
            )
        )
    ].copy()


    if len(previous_races) == 0:

        print(
            "  Geçmiş training verisi yok. Atlanıyor."
        )

        continue


    print(
        f"  Training satırı: "
        f"{len(previous_races)}"
    )

    print(
        f"  Current race satırı: "
        f"{len(current_race)}"
    )


    # ========================================================
    # ========================================================
    # QUALIFYING MODEL
    # ========================================================
    # ========================================================

    q_train = previous_races[
        previous_races[
            "QualifyingPosition"
        ].notna()
    ].copy()


    q_test = current_race[
        current_race[
            "QualifyingPosition"
        ].notna()
    ].copy()


    if (
        len(q_train) == 0
        or len(q_test) == 0
    ):

        print(
            "  Qualifying için yeterli veri yok."
        )

    else:

        # ----------------------------------------------------
        # TRAIN MEDIANS
        # ----------------------------------------------------

        (
            q_train,
            q_test,
            _
        ) = apply_train_medians(
            q_train,
            q_test,
            QUALIFYING_FEATURES
        )


        X_train_q = q_train[
            QUALIFYING_FEATURES
        ]

        y_train_q = q_train[
            "QualifyingPosition"
        ]


        X_test_q = q_test[
            QUALIFYING_FEATURES
        ]

        y_test_q = q_test[
            "QualifyingPosition"
        ]


        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        q_model = create_model()

        q_model.fit(
            X_train_q,
            y_train_q
        )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        q_predictions = (
            q_model.predict(
                X_test_q
            )
        )


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        q_test = q_test.copy()

        q_test[
            "PredictedQualifyingPosition"
        ] = q_predictions


        q_test[
            "QualifyingAbsoluteError"
        ] = np.abs(
            q_test[
                "QualifyingPosition"
            ]
            -
            q_test[
                "PredictedQualifyingPosition"
            ]
        )


        for _, row in q_test.iterrows():

            qualifying_results.append({

                "Season": season,

                "Round": round_number,

                "RaceID": race_id,

                "DriverID": int(
                    row["DriverID"]
                ),

                "DriverRef": row[
                    "DriverRef"
                ],

                "ActualPosition": float(
                    row[
                        "QualifyingPosition"
                    ]
                ),

                "PredictedPosition": float(
                    row[
                        "PredictedQualifyingPosition"
                    ]
                ),

                "AbsoluteError": float(
                    row[
                        "QualifyingAbsoluteError"
                    ]
                )
            })


        q_metrics = calculate_metrics(
            q_test[
                "QualifyingPosition"
            ],
            q_test[
                "PredictedQualifyingPosition"
            ]
        )


        q_rank_mae = calculate_rank_mae(
            q_test["QualifyingPosition"].values,
            q_test["PredictedQualifyingPosition"].values
        )


        print(
            f"  Qualifying | "
            f"MAE={q_metrics['mae']:.4f} | "
            f"Rank MAE={q_rank_mae:.4f}"
        )


    # ========================================================
    # ========================================================
    # RACE MODEL
    # ========================================================
    # ========================================================

    # V5 Race modeli current qualifying/grid kullanıyor.
    #
    # Bu nedenle current race'in qualifying sonucu
    # mevcut olmalı.
    #
    # Training tarafında da current qualifying'i bulunan
    # geçmiş yarışlar kullanılıyor.

    r_train = previous_races[
        (
            previous_races[
                "FinishPosition"
            ].notna()
        )
        &
        (
            previous_races[
                "current_qualifying_position"
            ].notna()
        )
    ].copy()


    r_test = current_race[
        (
            current_race[
                "FinishPosition"
            ].notna()
        )
        &
        (
            current_race[
                "current_qualifying_position"
            ].notna()
        )
    ].copy()


    if (
        len(r_train) == 0
        or len(r_test) == 0
    ):

        print(
            "  Race için yeterli veri yok."
        )

    else:

        # ----------------------------------------------------
        # TRAIN MEDIANS
        # ----------------------------------------------------

        (
            r_train,
            r_test,
            _
        ) = apply_train_medians(
            r_train,
            r_test,
            RACE_FEATURES
        )


        X_train_r = r_train[
            RACE_FEATURES
        ]

        y_train_r = r_train[
            "FinishPosition"
        ]


        X_test_r = r_test[
            RACE_FEATURES
        ]

        y_test_r = r_test[
            "FinishPosition"
        ]


        # ----------------------------------------------------
        # MODEL
        # ----------------------------------------------------

        r_model = create_model()

        r_model.fit(
            X_train_r,
            y_train_r
        )


        # ----------------------------------------------------
        # PREDICTION
        # ----------------------------------------------------

        r_predictions = (
            r_model.predict(
                X_test_r
            )
        )


        # ----------------------------------------------------
        # RESULT
        # ----------------------------------------------------

        r_test = r_test.copy()

        r_test[
            "PredictedRacePosition"
        ] = r_predictions


        r_test[
            "RaceAbsoluteError"
        ] = np.abs(
            r_test[
                "FinishPosition"
            ]
            -
            r_test[
                "PredictedRacePosition"
            ]
        )


        for _, row in r_test.iterrows():

            race_results.append({

                "Season": season,

                "Round": round_number,

                "RaceID": race_id,

                "DriverID": int(
                    row["DriverID"]
                ),

                "DriverRef": row[
                    "DriverRef"
                ],

                "CurrentQualifyingPosition": float(
                    row[
                        "current_qualifying_position"
                    ]
                ),

                "CurrentGridPosition": float(
                    row[
                        "current_grid_position"
                    ]
                ),

                "ActualPosition": float(
                    row[
                        "FinishPosition"
                    ]
                ),

                "PredictedPosition": float(
                    row[
                        "PredictedRacePosition"
                    ]
                ),

                "AbsoluteError": float(
                    row[
                        "RaceAbsoluteError"
                    ]
                )
            })


        r_metrics = calculate_metrics(
            r_test[
                "FinishPosition"
            ],
            r_test[
                "PredictedRacePosition"
            ]
        )


        r_rank_mae = calculate_rank_mae(
            r_test["FinishPosition"].values,
            r_test["PredictedRacePosition"].values
        )


        print(
            f"  Race       | "
            f"MAE={r_metrics['mae']:.4f} | "
            f"Rank MAE={r_rank_mae:.4f}"
        )


    # ========================================================
    # RACE SUMMARY
    # ========================================================

    summary_row = {

        "Season": season,

        "Round": round_number,

        "RaceID": race_id
    }


    if (
        len(q_train) > 0
        and len(q_test) > 0
    ):

        summary_row[
            "QualifyingMAE"
        ] = q_metrics["mae"]

        summary_row[
            "QualifyingRMSE"
        ] = q_metrics["rmse"]

        summary_row[
            "QualifyingRankMAE"
        ] = q_rank_mae

        summary_row[
            "QualifyingExact"
        ] = q_metrics["exact"]

        summary_row[
            "QualifyingWithin1"
        ] = q_metrics["within_1"]

        summary_row[
            "QualifyingWithin2"
        ] = q_metrics["within_2"]

        summary_row[
            "QualifyingWithin3"
        ] = q_metrics["within_3"]

    else:

        summary_row[
            "QualifyingMAE"
        ] = np.nan

        summary_row[
            "QualifyingRMSE"
        ] = np.nan

        summary_row[
            "QualifyingRankMAE"
        ] = np.nan

        summary_row[
            "QualifyingExact"
        ] = np.nan

        summary_row[
            "QualifyingWithin1"
        ] = np.nan

        summary_row[
            "QualifyingWithin2"
        ] = np.nan

        summary_row[
            "QualifyingWithin3"
        ] = np.nan


    if (
        len(r_train) > 0
        and len(r_test) > 0
    ):

        summary_row[
            "RaceMAE"
        ] = r_metrics["mae"]

        summary_row[
            "RaceRMSE"
        ] = r_metrics["rmse"]

        summary_row[
            "RaceRankMAE"
        ] = r_rank_mae

        summary_row[
            "RaceExact"
        ] = r_metrics["exact"]

        summary_row[
            "RaceWithin1"
        ] = r_metrics["within_1"]

        summary_row[
            "RaceWithin2"
        ] = r_metrics["within_2"]

        summary_row[
            "RaceWithin3"
        ] = r_metrics["within_3"]

    else:

        summary_row[
            "RaceMAE"
        ] = np.nan

        summary_row[
            "RaceRMSE"
        ] = np.nan

        summary_row[
            "RaceRankMAE"
        ] = np.nan

        summary_row[
            "RaceExact"
        ] = np.nan

        summary_row[
            "RaceWithin1"
        ] = np.nan

        summary_row[
            "RaceWithin2"
        ] = np.nan

        summary_row[
            "RaceWithin3"
        ] = np.nan


    race_summary.append(
        summary_row
    )


# ============================================================
# 17. DATAFRAME'LER
# ============================================================

qualifying_results_df = pd.DataFrame(
    qualifying_results
)

race_results_df = pd.DataFrame(
    race_results
)

race_summary_df = pd.DataFrame(
    race_summary
)


# ============================================================
# 18. CSV KAYITLARI
# ============================================================

qualifying_results_df.to_csv(
    QUALIFYING_RESULTS_FILE,
    index=False,
    encoding="utf-8-sig"
)

race_results_df.to_csv(
    RACE_RESULTS_FILE,
    index=False,
    encoding="utf-8-sig"
)

race_summary_df.to_csv(
    QUALIFYING_RACE_SUMMARY_FILE,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 19. GENEL QUALIFYING METRİKLERİ
# ============================================================

if len(qualifying_results_df) > 0:

    qualifying_metrics = calculate_metrics(
        qualifying_results_df["ActualPosition"],
        qualifying_results_df["PredictedPosition"]
    )

    qualifying_rank_mae = calculate_overall_rank_mae(
        qualifying_results_df
    )

else:

    qualifying_metrics = {
        "mae": None,
        "rmse": None,
        "exact": None,
        "within_1": None,
        "within_2": None,
        "within_3": None
    }

    qualifying_rank_mae = None


# ============================================================
# 20. GENEL RACE METRİKLERİ
# ============================================================

if len(race_results_df) > 0:

    race_metrics = calculate_metrics(
        race_results_df["ActualPosition"],
        race_results_df["PredictedPosition"]
    )

    race_rank_mae = calculate_overall_rank_mae(
        race_results_df
    )

else:

    race_metrics = {
        "mae": None,
        "rmse": None,
        "exact": None,
        "within_1": None,
        "within_2": None,
        "within_3": None
    }

    race_rank_mae = None


# ============================================================
# 21. SEZON BAZLI SONUÇLAR
# ============================================================

season_results = []


for season in sorted(
    set(
        race_summary_df[
            "Season"
        ].dropna().astype(int)
    )
):

    season_q = qualifying_results_df[
        qualifying_results_df[
            "Season"
        ] == season
    ]

    season_r = race_results_df[
        race_results_df[
            "Season"
        ] == season
    ]


    row = {
        "Season": season
    }


    # --------------------------------------------------------
    # Qualifying
    # --------------------------------------------------------

    if len(season_q) > 0:

        q_metrics = calculate_metrics(
            season_q["ActualPosition"],
            season_q["PredictedPosition"]
        )

        q_rank = calculate_overall_rank_mae(
            season_q
        )

        row[
            "QualifyingMAE"
        ] = q_metrics["mae"]

        row[
            "QualifyingRMSE"
        ] = q_metrics["rmse"]

        row[
            "QualifyingRankMAE"
        ] = q_rank

        row[
            "QualifyingExact"
        ] = q_metrics["exact"]

        row[
            "QualifyingWithin1"
        ] = q_metrics["within_1"]

        row[
            "QualifyingWithin2"
        ] = q_metrics["within_2"]

        row[
            "QualifyingWithin3"
        ] = q_metrics["within_3"]

    else:

        row[
            "QualifyingMAE"
        ] = None

        row[
            "QualifyingRMSE"
        ] = None

        row[
            "QualifyingRankMAE"
        ] = None

        row[
            "QualifyingExact"
        ] = None

        row[
            "QualifyingWithin1"
        ] = None

        row[
            "QualifyingWithin2"
        ] = None

        row[
            "QualifyingWithin3"
        ] = None


    # --------------------------------------------------------
    # Race
    # --------------------------------------------------------

    if len(season_r) > 0:

        r_metrics = calculate_metrics(
            season_r["ActualPosition"],
            season_r["PredictedPosition"]
        )

        r_rank = calculate_overall_rank_mae(
            season_r
        )

        row[
            "RaceMAE"
        ] = r_metrics["mae"]

        row[
            "RaceRMSE"
        ] = r_metrics["rmse"]

        row[
            "RaceRankMAE"
        ] = r_rank

        row[
            "RaceExact"
        ] = r_metrics["exact"]

        row[
            "RaceWithin1"
        ] = r_metrics["within_1"]

        row[
            "RaceWithin2"
        ] = r_metrics["within_2"]

        row[
            "RaceWithin3"
        ] = r_metrics["within_3"]

    else:

        row[
            "RaceMAE"
        ] = None

        row[
            "RaceRMSE"
        ] = None

        row[
            "RaceRankMAE"
        ] = None

        row[
            "RaceExact"
        ] = None

        row[
            "RaceWithin1"
        ] = None

        row[
            "RaceWithin2"
        ] = None

        row[
            "RaceWithin3"
        ] = None


    season_results.append(
        row
    )


season_results_df = pd.DataFrame(
    season_results
)


season_summary_file = os.path.join(
    OUTPUT_DIR,
    "walk_forward_season_summary_v5.csv"
)


season_results_df.to_csv(
    season_summary_file,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 22. EN BÜYÜK QUALIFYING HATALARI
# ============================================================

if len(qualifying_results_df) > 0:

    qualifying_errors_df = (
        qualifying_results_df
        .sort_values(
            "AbsoluteError",
            ascending=False
        )
        .head(50)
        .copy()
    )

    qualifying_errors_df.to_csv(
        QUALIFYING_ERRORS_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 23. EN BÜYÜK RACE HATALARI
# ============================================================

if len(race_results_df) > 0:

    race_errors_df = (
        race_results_df
        .sort_values(
            "AbsoluteError",
            ascending=False
        )
        .head(50)
        .copy()
    )

    race_errors_df.to_csv(
        RACE_ERRORS_FILE,
        index=False,
        encoding="utf-8-sig"
    )


# ============================================================
# 24. METRİKLERİ JSON'A KAYDET
# ============================================================

metrics_output = {

    "version": "V5",

    "backtest_type": "walk_forward",

    "test_start_season": TEST_START_SEASON,

    "total_test_races": int(
        len(test_races)
    ),

    "qualifying_records": int(
        len(qualifying_results_df)
    ),

    "race_records": int(
        len(race_results_df)
    ),

    "qualifying": {

        "mae": qualifying_metrics["mae"],

        "rmse": qualifying_metrics["rmse"],

        "rank_mae": qualifying_rank_mae,

        "exact": qualifying_metrics["exact"],

        "within_1": qualifying_metrics["within_1"],

        "within_2": qualifying_metrics["within_2"],

        "within_3": qualifying_metrics["within_3"]
    },

    "race": {

        "mae": race_metrics["mae"],

        "rmse": race_metrics["rmse"],

        "rank_mae": race_rank_mae,

        "exact": race_metrics["exact"],

        "within_1": race_metrics["within_1"],

        "within_2": race_metrics["within_2"],

        "within_3": race_metrics["within_3"]
    },

    "features": {

        "qualifying_count": len(
            QUALIFYING_FEATURES
        ),

        "race_count": len(
            RACE_FEATURES
        ),

        "race_v5_features": [
            "current_qualifying_position",
            "current_grid_position",
            "qualifying_grid_gap",
            "qualifying_grid_gap_abs",
            "qualifying_grid_same"
        ]
    },

    "model_parameters": MODEL_PARAMETERS
}


with open(
    METRICS_FILE,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        metrics_output,
        f,
        indent=4,
        ensure_ascii=False
    )


# ============================================================
# 25. SONUÇLARI YAZDIR
# ============================================================

print("\n")
print("=" * 80)
print("WALK-FORWARD V5 TAMAMLANDI ✓")
print("=" * 80)


print("\n" + "=" * 80)
print("QUALIFYING GENEL SONUÇ")
print("=" * 80)

print(
    f"MAE       : "
    f"{qualifying_metrics['mae']:.4f}"
)

print(
    f"RMSE      : "
    f"{qualifying_metrics['rmse']:.4f}"
)

print(
    f"Rank MAE  : "
    f"{qualifying_rank_mae:.4f}"
)

print(
    f"Exact     : "
    f"{qualifying_metrics['exact'] * 100:.2f}%"
)

print(
    f"±1        : "
    f"{qualifying_metrics['within_1'] * 100:.2f}%"
)

print(
    f"±2        : "
    f"{qualifying_metrics['within_2'] * 100:.2f}%"
)

print(
    f"±3        : "
    f"{qualifying_metrics['within_3'] * 100:.2f}%"
)


print("\n" + "=" * 80)
print("RACE GENEL SONUÇ")
print("=" * 80)

print(
    f"MAE       : "
    f"{race_metrics['mae']:.4f}"
)

print(
    f"RMSE      : "
    f"{race_metrics['rmse']:.4f}"
)

print(
    f"Rank MAE  : "
    f"{race_rank_mae:.4f}"
)

print(
    f"Exact     : "
    f"{race_metrics['exact'] * 100:.2f}%"
)

print(
    f"±1        : "
    f"{race_metrics['within_1'] * 100:.2f}%"
)

print(
    f"±2        : "
    f"{race_metrics['within_2'] * 100:.2f}%"
)

print(
    f"±3        : "
    f"{race_metrics['within_3'] * 100:.2f}%"
)


print("\n" + "=" * 80)
print("BACKTEST NOTLARI")
print("=" * 80)

print(
    "Qualifying: Her yarış için yalnızca önceki yarışlarla eğitim yapıldı."
)

print(
    "Race: Gerçek qualifying/grid bilgisi mevcut olan yarışlarda "
    "post-qualifying tahmin yapıldı."
)

print(
    "Rank MAE: Her yarış ayrı sıralandı ve yarış bazlı değerlerin "
    "ortalaması alındı."
)

print(
    "Exact: Sürekli tahmin en yakın tam pozisyona yuvarlanarak hesaplandı."
)

print("\n" + "=" * 80)
print("SEZON BAZLI SONUÇLAR")
print("=" * 80)

print(
    season_results_df.to_string(
        index=False
    )
)


print("\n" + "=" * 80)
print("EN BÜYÜK QUALIFYING HATALARI")
print("=" * 80)

if len(qualifying_results_df) > 0:

    print(
        qualifying_results_df
        .sort_values(
            "AbsoluteError",
            ascending=False
        )
        .head(10)
        .to_string(
            index=False
        )
    )


print("\n" + "=" * 80)
print("EN BÜYÜK RACE HATALARI")
print("=" * 80)

if len(race_results_df) > 0:

    print(
        race_results_df
        .sort_values(
            "AbsoluteError",
            ascending=False
        )
        .head(10)
        .to_string(
            index=False
        )
    )


print("\n" + "=" * 80)
print("DOSYALAR")
print("=" * 80)

print(
    "\nQualifying sonuçları:"
)

print(
    QUALIFYING_RESULTS_FILE
)

print(
    "\nRace sonuçları:"
)

print(
    RACE_RESULTS_FILE
)

print(
    "\nRace summary:"
)

print(
    QUALIFYING_RACE_SUMMARY_FILE
)

print(
    "\nSeason summary:"
)

print(
    season_summary_file
)

print(
    "\nMetrics:"
)

print(
    METRICS_FILE
)

print(
    "\nQualifying errors:"
)

print(
    QUALIFYING_ERRORS_FILE
)

print(
    "\nRace errors:"
)

print(
    RACE_ERRORS_FILE
)

print("\n" + "=" * 80)
print("TÜM İŞLEMLER TAMAMLANDI ✓")
print("=" * 80)
