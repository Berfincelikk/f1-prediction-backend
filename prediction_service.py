import os
import json
import warnings
from datetime import datetime, date

import joblib
import numpy as np
import pandas as pd
import pyodbc
import requests

warnings.filterwarnings("ignore")


# ============================================================
# F1 PREDICTION SERVICE V5
#
# SQL Server
#     ↓
# V5 feature dataset / current history
#     ↓
# Qualifying V5 model
#     ↓
# Predicted qualifying
#     ↓
# Race V5 model
#     ↓
# Probability estimates
#     ↓
# FastAPI JSON
# ============================================================


# ============================================================
# 1. PATH / DATABASE SETTINGS
# ============================================================

SERVER = r".\SQLEXPRESS03"
DATABASE = "F1PredictionDB"

CONNECTION_STRING = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    "Trusted_Connection=yes;"
)

PROJECT_DIR = r"C:\Users\berfi\F1_Prediction_System"
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_DIR = os.path.join(PROJECT_DIR, "models")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "outputs")

BACKEND_DIR = os.path.dirname(os.path.abspath(__file__))
PREDICTIONS_DIR = os.path.join(
    BACKEND_DIR,
    "predictions"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PREDICTIONS_DIR, exist_ok=True)


FEATURE_DATASET_FILE = os.path.join(
    DATA_DIR,
    "feature_dataset_v5.csv"
)

QUALIFYING_MODEL_FILE = os.path.join(
    MODEL_DIR,
    "qualifying_model_v5.joblib"
)

RACE_MODEL_FILE = os.path.join(
    MODEL_DIR,
    "race_position_model_v5.joblib"
)

# Eski/eşleşen V5 eğitim yapısında imputer ayrı kaydedildiyse
# bu dosyalar da kullanılabilir. Pipeline model kullanıyorsa
# bunlara ihtiyaç yoktur.
QUALIFYING_IMPUTER_FILE = os.path.join(
    MODEL_DIR,
    "qualifying_imputer_v5.joblib"
)

RACE_IMPUTER_FILE = os.path.join(
    MODEL_DIR,
    "race_imputer_v5.joblib"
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
# 3. HELPERS
# ============================================================

def safe_float(value):
    if pd.isna(value):
        return None
    return float(value)


def safe_int(value):
    if pd.isna(value):
        return None
    return int(round(float(value)))


def api_get(url, retries=3):
    headers = {
        "User-Agent": "F1-Prediction-System/2.0"
    }

    for attempt in range(retries):

        try:
            response = requests.get(
                url,
                headers=headers,
                timeout=20
            )

            if response.status_code == 200:
                return response.json()

            if response.status_code == 429:
                import time
                time.sleep(2 ** attempt)

        except requests.RequestException:
            import time
            time.sleep(2)

    raise RuntimeError(
        f"API isteği başarısız: {url}"
    )


# ============================================================
# 4. SQL'DEN HAM VERİ
# ============================================================

def load_sql_data():
    print("\n" + "=" * 80)
    print("SQL SERVER'DAN VERİLER ÇEKİLİYOR")
    print("=" * 80)

    query = """
    SELECT
        r.RaceID,
        r.Season,
        r.Round,
        r.RaceName,
        r.RaceDate,

        ci.CircuitID,
        ci.CircuitRef,
        ci.CircuitName,
        ci.Location,
        ci.Country,

        d.DriverID,
        d.DriverRef,
        d.DriverCode,
        d.DriverNumber,
        d.GivenName,
        d.FamilyName,

        c.ConstructorID,
        c.ConstructorRef,
        c.ConstructorName,

        q.QualifyingPosition,
        q.Q1Time,
        q.Q2Time,
        q.Q3Time,

        rr.FinishPosition,
        rr.PositionText,
        rr.GridPosition,
        rr.Points,
        rr.Laps,
        rr.RaceTime,
        rr.Status,
        rr.FastestLapRank,
        rr.FastestLapTime,
        rr.FastestLapSpeed

    FROM RaceResults rr

    INNER JOIN Races r
        ON rr.RaceID = r.RaceID

    INNER JOIN Drivers d
        ON rr.DriverID = d.DriverID

    INNER JOIN Constructors c
        ON rr.ConstructorID = c.ConstructorID

    INNER JOIN Circuits ci
        ON r.CircuitID = ci.CircuitID

    LEFT JOIN QualifyingResults q
        ON q.RaceID = rr.RaceID
        AND q.DriverID = rr.DriverID

    ORDER BY
        r.RaceDate,
        r.RaceID,
        rr.DriverID
    """

    conn = pyodbc.connect(
        CONNECTION_STRING,
        timeout=15
    )

    df = pd.read_sql(
        query,
        conn
    )

    conn.close()

    print(
        f"SQL'den alınan kayıt: {len(df)}"
    )

    return df


# ============================================================
# 5. FEATURE DATASET'İ YÜKLE
#
# ÖNEMLİ:
# feature_dataset_v5.csv, V5 eğitiminde kullanılan feature
# değerlerinin birebir kaynağıdır.
#
# Böylece servis yeniden feature üretirken V5 ile küçük
# tanım farkları oluşturmaz.
# ============================================================

def load_v5_feature_dataset():
    print("\nV5 feature dataset yükleniyor...")

    if not os.path.exists(FEATURE_DATASET_FILE):
        raise FileNotFoundError(
            "V5 feature dataset bulunamadı:\n"
            f"{FEATURE_DATASET_FILE}"
        )

    df = pd.read_csv(
        FEATURE_DATASET_FILE
    )

    print(
        f"V5 dataset: "
        f"{df.shape[0]} satır x {df.shape[1]} sütun"
    )

    missing = [
        col
        for col in QUALIFYING_FEATURES
        if col not in df.columns
    ]

    if missing:
        raise RuntimeError(
            "V5 feature dataset'te eksik feature'lar:\n"
            + "\n".join(missing)
        )

    return df


# ============================================================
# 6. GELECEK YARIŞI BUL
# ============================================================

def get_2026_schedule():
    data = api_get(
        "https://api.jolpi.ca/ergast/f1/2026.json"
    )

    return (
        data
        .get("MRData", {})
        .get("RaceTable", {})
        .get("Races", [])
    )


def get_next_race():
    print("\n" + "=" * 80)
    print("GELECEK YARIŞ BULUNUYOR")
    print("=" * 80)

    races = get_2026_schedule()
    today = date.today()

    upcoming = []

    for race in races:
        race_date = race.get("date")
        if not race_date:
            continue

        parsed = datetime.strptime(
            race_date,
            "%Y-%m-%d"
        ).date()

        if parsed >= today:
            upcoming.append(race)

    if not upcoming:
        raise RuntimeError("Gelecek yarış bulunamadı.")

    upcoming.sort(key=lambda x: x["date"])
    race = upcoming[0]

    print(f"Round   : {race['round']}")
    print(f"Race    : {race['raceName']}")
    print(f"Date    : {race['date']}")
    print(f"Circuit : {race['Circuit']['circuitName']}")
    print(f"CircuitRef: {race['Circuit']['circuitId']}")

    return race


def get_race_by_round(round_number):
    """2026 takviminden istenen round'u döndürür."""
    round_number = int(round_number)

    races = get_2026_schedule()

    for race in races:
        if int(race.get("round", -1)) == round_number:
            return race

    raise RuntimeError(
        f"2026 Round {round_number} takvimde bulunamadı."
    )


def get_upcoming_races():
    """Bugünden sonraki 2026 yarışlarını döndürür."""
    races = get_2026_schedule()
    today = date.today()

    upcoming = []

    for race in races:
        race_date = race.get("date")
        if not race_date:
            continue

        parsed = datetime.strptime(
            race_date,
            "%Y-%m-%d"
        ).date()

        if parsed >= today:
            upcoming.append(race)

    upcoming.sort(key=lambda x: x["date"])
    return upcoming


# ============================================================
# 7. GELECEK YARIŞ FEATURE'LARINI HAZIRLA
#
# Ana V5 geçmiş feature'ları doğrudan V5 dataset'teki
# son tamamlanan yarış satırından alıyoruz.
#
# Yalnızca gelecekteki yarışın circuit bilgisine bağlı olan:
#   - driver_circuit_prev_avg
#   - driver_circuit_race_count
#   - driver_circuit_prev_qualifying_avg
#   - driver_circuit_qualifying_count
#
# yeniden hesaplanıyor.
#
# Böylece eğitimdeki V5 feature tanımları ile servis girdileri
# mümkün olduğunca birebir korunuyor.
# ============================================================

def build_future_features(
    feature_df,
    raw_df,
    race_info
):

    print("\n" + "=" * 80)
    print("GELECEK YARIŞ V5 FEATURE'LARI HAZIRLANIYOR")
    print("=" * 80)

    season = int(
        race_info["season"]
    )

    round_number = int(
        race_info["round"]
    )

    circuit_ref = (
        race_info["Circuit"]["circuitId"]
    )

    # --------------------------------------------------------
    # V5 dataset'teki son tamamlanan yarış
    # --------------------------------------------------------

    historical = feature_df[
        (
            feature_df["Season"] < season
        )
        |
        (
            (
                feature_df["Season"] == season
            )
            &
            (
                feature_df["Round"] < round_number
            )
        )
    ].copy()

    if historical.empty:
        raise RuntimeError(
            "Gelecek yarıştan önce kullanılabilecek "
            "V5 geçmiş verisi bulunamadı."
        )

    latest_round = (
        historical
        .sort_values(
            [
                "Season",
                "Round"
            ]
        )
        .iloc[-1]
    )

    latest_season = int(
        latest_round["Season"]
    )

    latest_round_number = int(
        latest_round["Round"]
    )

    latest_rows = historical[
        (
            historical["Season"]
            ==
            latest_season
        )
        &
        (
            historical["Round"]
            ==
            latest_round_number
        )
    ].copy()

    # --------------------------------------------------------
    # 2026 mevcut pilotlarını al
    # --------------------------------------------------------

    current_2026 = historical[
        historical["Season"] == season
    ].copy()

    if current_2026.empty:
        raise RuntimeError(
            "2026 pilot geçmişi bulunamadı."
        )

    current_2026 = (
        current_2026
        .sort_values(
            [
                "Round",
                "DriverID"
            ]
        )
        .groupby(
            "DriverID",
            as_index=False
        )
        .tail(1)
    )

    # Son tamamlanan yarışta bulunan pilotlarla eşleştir.
    latest_driver_rows = (
        latest_rows
        .sort_values("DriverID")
        .drop_duplicates(
            "DriverID",
            keep="last"
        )
    )

    driver_ids = (
        current_2026["DriverID"]
        .tolist()
    )

    future_rows = []

    # --------------------------------------------------------
    # Hedef pist geçmişi
    # --------------------------------------------------------

    circuit_history = raw_df[
        raw_df["CircuitRef"].astype(str).str.lower()
        ==
        str(circuit_ref).lower()
    ].copy()

    if circuit_history.empty:
        print(
            f"UYARI: {circuit_ref} için geçmiş veri yok. "
            "Circuit özellikleri fallback ile doldurulacak."
        )

    # Sadece gelecek yarıştan önceki yarışlar.
    circuit_history = circuit_history[
        (
            circuit_history["Season"] < season
        )
        |
        (
            (
                circuit_history["Season"] == season
            )
            &
            (
                circuit_history["Round"] < round_number
            )
        )
    ].copy()

    # --------------------------------------------------------
    # Her mevcut pilot için V5 satırı
    # --------------------------------------------------------

    for driver_id in driver_ids:

        current_match = current_2026[
            current_2026["DriverID"] == driver_id
        ]

        latest_match = latest_driver_rows[
            latest_driver_rows["DriverID"] == driver_id
        ]

        if latest_match.empty:
            continue

        base = latest_match.iloc[0].copy()

        # ----------------------------------------------------
        # Ana V5 feature'ları aynen koru.
        # ----------------------------------------------------

        row = {}

        for column in [
            "DriverID",
            "DriverRef",
            "DriverCode",
            "GivenName",
            "FamilyName",
            "ConstructorName"
        ]:

            if column in base.index:
                row[column] = base[column]
            elif column in current_match.columns:
                row[column] = (
                    current_match.iloc[-1][column]
                )

        for feature in QUALIFYING_FEATURES:

            row[feature] = base.get(
                feature,
                np.nan
            )

        # ----------------------------------------------------
        # Monza driver history
        # ----------------------------------------------------

        driver_circuit = circuit_history[
            circuit_history["DriverID"]
            ==
            driver_id
        ].copy()

        driver_circuit = (
            driver_circuit
            .sort_values(
                [
                    "Season",
                    "Round"
                ]
            )
        )

        # Race finish geçmişi
        finish_values = pd.to_numeric(
            driver_circuit[
                "FinishPosition"
            ],
            errors="coerce"
        ).dropna()

        qualifying_values = pd.to_numeric(
            driver_circuit[
                "QualifyingPosition"
            ],
            errors="coerce"
        ).dropna()

        row[
            "driver_circuit_prev_avg"
        ] = (
            finish_values.mean()
            if len(finish_values) > 0
            else np.nan
        )

        row[
            "driver_circuit_race_count"
        ] = len(finish_values)

        row[
            "driver_circuit_prev_qualifying_avg"
        ] = (
            qualifying_values.mean()
            if len(qualifying_values) > 0
            else np.nan
        )

        row[
            "driver_circuit_qualifying_count"
        ] = len(qualifying_values)

        # Race V5 feature'ları qualifying'den sonra doldurulacak.
        row[
            "current_qualifying_position"
        ] = np.nan

        row[
            "current_grid_position"
        ] = np.nan

        row[
            "qualifying_grid_gap"
        ] = np.nan

        row[
            "qualifying_grid_gap_abs"
        ] = np.nan

        row[
            "qualifying_grid_same"
        ] = np.nan

        future_rows.append(row)

    future_df = pd.DataFrame(
        future_rows
    )

    if len(future_df) != 22:
        raise RuntimeError(
            "Gelecek yarış için 22 pilot üretilemedi. "
            f"Bulunan: {len(future_df)}"
        )

    # DriverID sıralaması ile düzenle.
    future_df = (
        future_df
        .sort_values("DriverID")
        .reset_index(drop=True)
    )

    print(
        f"Future feature dataset: "
        f"{future_df.shape}"
    )

    return future_df


# ============================================================
# 8. MODELİN İÇİNDEKİ RF'İ BUL
# ============================================================

def get_rf_and_transformer(model):
    """
    Model:
      - Pipeline(SimpleImputer -> RandomForest)
    veya:
      - doğrudan RandomForest
    olabilir.
    """

    if hasattr(model, "named_steps"):

        rf_model = None
        transformer = None

        for step_name, step in model.named_steps.items():

            if "imputer" in step_name.lower():
                transformer = step

            if hasattr(step, "estimators_"):
                rf_model = step

        if rf_model is None:
            raise RuntimeError(
                "Pipeline içinde Random Forest bulunamadı."
            )

        return rf_model, transformer

    if hasattr(model, "estimators_"):
        return model, None

    raise RuntimeError(
        "Model Random Forest veya Random Forest Pipeline değil."
    )


# ============================================================
# 9. MODEL TAHMİNİ
# ============================================================

def model_predict(
    model,
    X,
    external_imputer=None
):

    # Pipeline
    if hasattr(model, "named_steps"):
        return model.predict(X)

    # Raw RF + ayrı imputer
    if external_imputer is not None:
        X_transformed = external_imputer.transform(X)
    else:
        X_transformed = X

    return model.predict(
        X_transformed
    )


# ============================================================
# 10. P1-P22 OLASILIKLARI
# ============================================================

def calculate_position_probabilities(
    model,
    X,
    external_imputer=None
):

    rf_model, pipeline_imputer = (
        get_rf_and_transformer(model)
    )

    if pipeline_imputer is not None:
        X_transformed = (
            pipeline_imputer.transform(X)
        )

    elif external_imputer is not None:
        X_transformed = (
            external_imputer.transform(X)
        )

    else:
        X_transformed = X

    tree_predictions = np.column_stack(
        [
            estimator.predict(
                X_transformed
            )
            for estimator in rf_model.estimators_
        ]
    )

    probability_matrix = []
    expected_positions = []

    for row in tree_predictions:

        rounded = np.rint(
            row
        ).astype(int)

        rounded = np.clip(
            rounded,
            1,
            22
        )

        probabilities = np.array(
            [
                np.mean(
                    rounded == position
                )
                for position in range(1, 23)
            ]
        )

        total = probabilities.sum()

        if total > 0:
            probabilities = (
                probabilities / total
            )

        probability_matrix.append(
            probabilities
        )

        expected_positions.append(
            np.sum(
                probabilities
                *
                np.arange(1, 23)
            )
        )

    probability_matrix = np.array(
        probability_matrix
    )

    expected_positions = np.array(
        expected_positions
    )

    if not np.allclose(
        probability_matrix.sum(axis=1),
        1.0,
        atol=1e-9
    ):
        raise RuntimeError(
            "P1-P22 olasılıklarının toplamı 100% değil."
        )

    return (
        probability_matrix,
        expected_positions
    )


# ============================================================
# 11. QUALIFYING TAHMİNİ
# ============================================================

def predict_qualifying(
    future_df,
    model,
    external_imputer=None
):

    print("\n" + "=" * 80)
    print("QUALIFYING TAHMİNİ")
    print("=" * 80)

    X = future_df[
        QUALIFYING_FEATURES
    ].copy()

    predictions = model_predict(
        model,
        X,
        external_imputer
    )

    predictions = np.clip(
        predictions,
        1,
        22
    )

    probabilities, expected_positions = (
        calculate_position_probabilities(
            model,
            X,
            external_imputer
        )
    )

    result = future_df[
        [
            "DriverID",
            "DriverRef",
            "DriverCode",
            "GivenName",
            "FamilyName",
            "ConstructorName"
        ]
    ].copy()

    result[
        "PredictedQualifyingRaw"
    ] = predictions

    # Sürekli tahmini benzersiz 1-22 sırasına çevir.
    order = np.argsort(
        predictions
    )

    final_positions = np.empty(
        len(predictions),
        dtype=int
    )

    final_positions[order] = (
        np.arange(1, 23)
    )

    result[
        "PredictedQualifyingPosition"
    ] = final_positions

    result[
        "QExpectedPosition"
    ] = expected_positions

    result[
        "QPoleProbability"
    ] = probabilities[:, 0]

    result[
        "QTop3Probability"
    ] = probabilities[:, :3].sum(
        axis=1
    )

    result[
        "QTop5Probability"
    ] = probabilities[:, :5].sum(
        axis=1
    )

    result[
        "QTop10Probability"
    ] = probabilities[:, :10].sum(
        axis=1
    )

    result = result.sort_values(
        "PredictedQualifyingPosition"
    ).reset_index(
        drop=True
    )

    print(
        result[
            [
                "DriverCode",
                "PredictedQualifyingPosition",
                "QExpectedPosition",
                "QPoleProbability",
                "QTop3Probability",
                "QTop5Probability",
                "QTop10Probability"
            ]
        ].to_string(
            index=False
        )
    )

    return result


# ============================================================
# 12. RACE TAHMİNİ
# ============================================================

def predict_race(
    future_df,
    qualifying_result,
    model,
    external_imputer=None
):

    print("\n" + "=" * 80)
    print("RACE TAHMİNİ")
    print("=" * 80)

    race_df = future_df.copy()

    qualifying_map = (
        qualifying_result
        .set_index("DriverID")
        [
            "PredictedQualifyingPosition"
        ]
        .to_dict()
    )

    # Pre-qualifying senaryo:
    # race modeline qualifying modelinin tahmini verilir.
    race_df[
        "current_qualifying_position"
    ] = race_df[
        "DriverID"
    ].map(
        qualifying_map
    )

    # Grid = predicted qualifying
    # Penalty = 0 varsayımı
    race_df[
        "current_grid_position"
    ] = race_df[
        "current_qualifying_position"
    ]

    race_df[
        "qualifying_grid_gap"
    ] = 0

    race_df[
        "qualifying_grid_gap_abs"
    ] = 0

    race_df[
        "qualifying_grid_same"
    ] = 1

    X = race_df[
        RACE_FEATURES
    ].copy()

    predictions = model_predict(
        model,
        X,
        external_imputer
    )

    predictions = np.clip(
        predictions,
        1,
        22
    )

    probabilities, expected_positions = (
        calculate_position_probabilities(
            model,
            X,
            external_imputer
        )
    )

    result = race_df[
        [
            "DriverID",
            "DriverRef",
            "DriverCode",
            "GivenName",
            "FamilyName",
            "ConstructorName"
        ]
    ].copy()

    result[
        "PredictedRaceRaw"
    ] = predictions

    # Benzersiz yarış sıralaması.
    order = np.argsort(
        predictions
    )

    final_positions = np.empty(
        len(predictions),
        dtype=int
    )

    final_positions[order] = (
        np.arange(1, 23)
    )

    result[
        "PredictedRacePosition"
    ] = final_positions

    result[
        "RaceExpectedPosition"
    ] = expected_positions

    result[
        "RaceWinProbability"
    ] = probabilities[:, 0]

    result[
        "RacePodiumProbability"
    ] = probabilities[:, :3].sum(
        axis=1
    )

    result[
        "RaceTop5Probability"
    ] = probabilities[:, :5].sum(
        axis=1
    )

    result[
        "RaceTop10Probability"
    ] = probabilities[:, :10].sum(
        axis=1
    )

    result = result.sort_values(
        "PredictedRacePosition"
    ).reset_index(
        drop=True
    )

    print(
        result[
            [
                "DriverCode",
                "PredictedRacePosition",
                "RaceExpectedPosition",
                "RaceWinProbability",
                "RacePodiumProbability",
                "RaceTop5Probability",
                "RaceTop10Probability"
            ]
        ].to_string(
            index=False
        )
    )

    return result


# ============================================================
# 13. JSON
# ============================================================

def build_json(
    race_info,
    qualifying_result,
    race_result
):

    qualifying_json = []

    for _, row in qualifying_result.iterrows():

        qualifying_json.append({

            "driverId":
                str(row["DriverRef"]),

            "constructorId":
                str(row["ConstructorName"]),

            "driverCode":
                str(row["DriverCode"]),

            "driverName":
                f"{row['GivenName']} "
                f"{row['FamilyName']}",

            "predicted_qualifying":
                safe_int(
                    row[
                        "PredictedQualifyingPosition"
                    ]
                ),

            "expected_position":
                round(
                    safe_float(
                        row[
                            "QExpectedPosition"
                        ]
                    ),
                    2
                ),

            "pole_probability":
                round(
                    safe_float(
                        row[
                            "QPoleProbability"
                        ]
                    ) * 100,
                    1
                ),

            "top3_probability":
                round(
                    safe_float(
                        row[
                            "QTop3Probability"
                        ]
                    ) * 100,
                    1
                ),

            "top5_probability":
                round(
                    safe_float(
                        row[
                            "QTop5Probability"
                        ]
                    ) * 100,
                    1
                ),

            "top10_probability":
                round(
                    safe_float(
                        row[
                            "QTop10Probability"
                        ]
                    ) * 100,
                    1
                )
        })

    race_json = []

    for _, row in race_result.iterrows():

        race_json.append({

            "driverId":
                str(row["DriverRef"]),

            "constructorId":
                str(row["ConstructorName"]),

            "driverCode":
                str(row["DriverCode"]),

            "driverName":
                f"{row['GivenName']} "
                f"{row['FamilyName']}",

            "predicted_position":
                safe_int(
                    row[
                        "PredictedRacePosition"
                    ]
                ),

            "expected_position":
                round(
                    safe_float(
                        row[
                            "RaceExpectedPosition"
                        ]
                    ),
                    2
                ),

            "win_probability":
                round(
                    safe_float(
                        row[
                            "RaceWinProbability"
                        ]
                    ) * 100,
                    1
                ),

            "podium_probability":
                round(
                    safe_float(
                        row[
                            "RacePodiumProbability"
                        ]
                    ) * 100,
                    1
                ),

            "top5_probability":
                round(
                    safe_float(
                        row[
                            "RaceTop5Probability"
                        ]
                    ) * 100,
                    1
                ),

            "top10_probability":
                round(
                    safe_float(
                        row[
                            "RaceTop10Probability"
                        ]
                    ) * 100,
                    1
                )
        })

    return {

        "season":
            int(race_info["season"]),

        "round":
            int(race_info["round"]),

        "race":
            race_info["raceName"],

        "circuit":
            race_info[
                "Circuit"
            ]["circuitName"],

        "prediction_status":
            "pre_qualifying",

        "qualifying": {

            "type":
                "qualifying",

            "predictions":
                qualifying_json
        },

        "race": {

            "type":
                "race",

            "prediction_basis":
                "predicted_qualifying",

            "grid_assumption":
                "predicted qualifying position; no grid penalty",

            "predictions":
                race_json
        }
    }


# ============================================================
# 14. DOSYALARI KAYDET
# ============================================================

def save_outputs(
    race_info,
    qualifying_result,
    race_result
):

    round_number = int(
        race_info["round"]
    )

    q_path = os.path.join(
        OUTPUT_DIR,
        f"r{round_number}_qualifying_prediction_v5.csv"
    )

    r_path = os.path.join(
        OUTPUT_DIR,
        f"r{round_number}_race_prediction_v5.csv"
    )

    qualifying_result.to_csv(
        q_path,
        index=False,
        encoding="utf-8-sig"
    )

    race_result.to_csv(
        r_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(
        f"\nQualifying CSV:\n{q_path}"
    )

    print(
        f"\nRace CSV:\n{r_path}"
    )


def save_json(
    race_info,
    data
):

    round_number = int(
        race_info["round"]
    )

    path = os.path.join(
        PREDICTIONS_DIR,
        f"2026_R{round_number}.json"
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            ensure_ascii=False
        )

    print(
        f"\nAPI JSON:\n{path}"
    )

    return path


# ============================================================
# 15. ANA PIPELINE
# ============================================================

def predict_selected_round(round_number, save_files=True):
    """
    Seçilen 2026 round için pre-qualifying tahmini üretir.

    - Hedef yarıştan önceki veriler kullanılır.
    - Qualifying modeli önce çalışır.
    - Tahmin edilen qualifying/grid race modeline aktarılır.
    - Grid cezası olmadığı varsayılır.
    """
    round_number = int(round_number)

    print("\n" + "=" * 80)
    print(f"F1 PREDICTION SYSTEM V5 - 2026 R{round_number}")
    print("=" * 80)

    required_files = [
        FEATURE_DATASET_FILE,
        QUALIFYING_MODEL_FILE,
        RACE_MODEL_FILE
    ]

    for path in required_files:
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"\nGerekli dosya bulunamadı:\n{path}"
            )

    qualifying_model = joblib.load(QUALIFYING_MODEL_FILE)
    race_model = joblib.load(RACE_MODEL_FILE)

    qualifying_imputer = None
    race_imputer = None

    if not hasattr(qualifying_model, "named_steps"):
        if os.path.exists(QUALIFYING_IMPUTER_FILE):
            qualifying_imputer = joblib.load(QUALIFYING_IMPUTER_FILE)

    if not hasattr(race_model, "named_steps"):
        if os.path.exists(RACE_IMPUTER_FILE):
            race_imputer = joblib.load(RACE_IMPUTER_FILE)

    raw_df = load_sql_data()
    feature_df = load_v5_feature_dataset()
    race_info = get_race_by_round(round_number)

    race_date = datetime.strptime(
        race_info["date"],
        "%Y-%m-%d"
    ).date()

    if race_date < date.today():
        print(
            f"UYARI: R{round_number} geçmiş bir yarış. "
            "Bu servis yalnızca tahmin üretir; gerçekleşmiş sonucu kullanmaz."
        )

    future_df = build_future_features(
        feature_df,
        raw_df,
        race_info
    )

    qualifying_result = predict_qualifying(
        future_df,
        qualifying_model,
        qualifying_imputer
    )

    race_result = predict_race(
        future_df,
        qualifying_result,
        race_model,
        race_imputer
    )

    api_data = build_json(
        race_info,
        qualifying_result,
        race_result
    )

    if save_files:
        save_outputs(
            race_info,
            qualifying_result,
            race_result
        )

        json_path = save_json(
            race_info,
            api_data
        )
        print(f"\nJSON hazır:\n{json_path}")

    print("\n" + "=" * 80)
    print(f"R{round_number} PIPELINE TAMAMLANDI ✓")
    print("=" * 80)

    return api_data


def predict_all_upcoming_rounds():
    """
    2026 sezonunda bugünden itibaren seçilebilir tüm yarışlar için
    qualifying + race tahmini üretir ve her yarış için ayrı JSON/CSV
    dosyaları oluşturur.

    Örn:
        2026_R13.json
        2026_R14.json
        ...
    """
    races = get_upcoming_races()

    if not races:
        raise RuntimeError("Bugünden sonra tahmin üretilebilecek yarış bulunamadı.")

    print("\n" + "=" * 80)
    print("2026 GELECEK YARIŞLARININ TAMAMI İÇİN TAHMİN ÜRETİLİYOR")
    print("=" * 80)

    results = []

    for race in races:
        round_number = int(race["round"])

        print("\n" + "-" * 80)
        print(
            f"R{round_number} | {race['raceName']} | "
            f"{race['date']} | {race['Circuit']['circuitName']}"
        )
        print("-" * 80)

        try:
            data = predict_selected_round(
                round_number,
                save_files=True
            )
            results.append({
                "round": round_number,
                "race": race["raceName"],
                "date": race["date"],
                "status": "OK"
            })
        except Exception as exc:
            print(f"R{round_number} HATA: {exc}")
            results.append({
                "round": round_number,
                "race": race["raceName"],
                "date": race["date"],
                "status": f"HATA: {exc}"
            })

    summary = pd.DataFrame(results)

    print("\n" + "=" * 80)
    print("TOPLU TAHMİN ÖZETİ")
    print("=" * 80)
    print(summary.to_string(index=False))

    summary_path = os.path.join(
        OUTPUT_DIR,
        "2026_upcoming_predictions_summary.csv"
    )
    summary.to_csv(
        summary_path,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"\nToplu özet CSV: {summary_path}")

    failed = summary[
        summary["status"] != "OK"
    ]

    if not failed.empty:
        print("\nDİKKAT: Bazı yarışlar üretilemedi.")
        print(failed.to_string(index=False))
    else:
        print(
            f"\nTÜM {len(summary)} GELECEK YARIŞ İÇİN "
            "QUALIFYING + RACE TAHMİNLERİ HAZIR ✓"
        )

    return results


def main():
    """
    Komut satırı kullanımı:

        python prediction_service.py
            -> sıradaki yarışı üretir

        python prediction_service.py 14
            -> R14 tahminini üretir

        python prediction_service.py all
            -> bugünden sonraki tüm 2026 yarışlarını üretir
    """
    import sys

    if len(sys.argv) > 1:
        argument = str(sys.argv[1]).strip().lower()

        if argument == "all":
            return predict_all_upcoming_rounds()

        try:
            round_number = int(argument)
        except ValueError:
            raise ValueError(
                "Geçersiz argüman. Kullanım: "
                "python prediction_service.py [round|all]"
            )

        return predict_selected_round(
            round_number,
            save_files=True
        )

    race = get_next_race()

    return predict_selected_round(
        int(race["round"]),
        save_files=True
    )


if __name__ == "__main__":
    main()
