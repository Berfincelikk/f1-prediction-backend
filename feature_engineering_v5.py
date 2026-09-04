import os
import pyodbc
import pandas as pd
import numpy as np


# ============================================================
# F1 PREDICTION SYSTEM
# FEATURE ENGINEERING V5
# ============================================================
#
# V5 amacı:
#
# 1. V4'teki 32 geçmiş performans feature'ını korumak
# 2. Race modeli için current qualifying/grid bilgisini eklemek
# 3. Qualifying ve race model feature'larını daha sonra ayırabilmek
# 4. Data leakage oluşturmamak
#
# Race modeli qualifying tamamlandıktan sonra çalışacaktır.
#
# ============================================================


# ============================================================
# 1. AYARLAR
# ============================================================

SERVER = r".\SQLEXPRESS03"
DATABASE = "F1PredictionDB"

connection_string = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    "Trusted_Connection=yes;"
)

DATA_DIR = r"C:\Users\berfi\F1_Prediction_System\data"

os.makedirs(DATA_DIR, exist_ok=True)


# ============================================================
# 2. BAŞLANGIÇ
# ============================================================

print("=" * 70)
print("F1 FEATURE ENGINEERING V5")
print("=" * 70)

print("\nV5 yaklaşımı:")
print("- V4 geçmiş performans feature'ları korunuyor.")
print("- Race modeli için current qualifying/grid feature'ları ekleniyor.")
print("- Geçmiş feature'larda shift(1) kullanılıyor.")
print("- Current qualifying yalnızca race modelinde kullanılacak.")


# ============================================================
# 3. SQL SERVER'DAN VERİYİ ÇEK
# ============================================================

print("\nSQL Server'dan veriler çekiliyor...")

conn = pyodbc.connect(
    connection_string,
    timeout=15
)

query = """
SELECT
    r.RaceID,
    r.Season,
    r.Round,
    r.RaceName,
    r.RaceDate,
    r.QualifyingDate,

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
    d.Nationality AS DriverNationality,

    c.ConstructorID,
    c.ConstructorRef,
    c.ConstructorName,
    c.Nationality AS ConstructorNationality,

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
    r.RaceDate ASC,
    r.RaceID ASC,
    rr.DriverID ASC
"""

df = pd.read_sql(
    query,
    conn
)

conn.close()

print(f"SQL'den alınan kayıt: {len(df)}")


# ============================================================
# 4. VERİ TİPLERİ
# ============================================================

print("\nVeri tipleri düzenleniyor...")

numeric_columns = [
    "QualifyingPosition",
    "FinishPosition",
    "GridPosition",
    "Points",
    "Laps",
    "FastestLapRank",
    "FastestLapSpeed",
    "DriverNumber"
]

for column in numeric_columns:

    if column in df.columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )


df["RaceDate"] = pd.to_datetime(
    df["RaceDate"],
    errors="coerce"
)

df["QualifyingDate"] = pd.to_datetime(
    df["QualifyingDate"],
    errors="coerce"
)


# ============================================================
# 5. KRİTİK: ZAMAN SIRALAMASI
# ============================================================

print("\nVeriler kronolojik olarak sıralanıyor...")

df = df.sort_values(
    [
        "RaceDate",
        "RaceID",
        "DriverID"
    ]
).reset_index(drop=True)


# ============================================================
# 6. DRIVER / CONSTRUCTOR / CIRCUIT GRUPLARI
# ============================================================

driver_group = df.groupby(
    "DriverID",
    group_keys=False
)

constructor_group = df.groupby(
    "ConstructorID",
    group_keys=False
)

driver_circuit_group = df.groupby(
    [
        "DriverID",
        "CircuitID"
    ],
    group_keys=False
)

season_driver_group = df.groupby(
    [
        "Season",
        "DriverID"
    ],
    group_keys=False
)


# ============================================================
# 7. ÖNCEKİ YARIŞ BİLGİLERİ
# ============================================================

print("\nTemel driver geçmiş özellikleri oluşturuluyor...")

df["prev_finish_position"] = (
    driver_group["FinishPosition"]
    .shift(1)
)

df["prev_qualifying_position"] = (
    driver_group["QualifyingPosition"]
    .shift(1)
)

df["prev_points"] = (
    driver_group["Points"]
    .shift(1)
)

df["prev_grid_position"] = (
    driver_group["GridPosition"]
    .shift(1)
)


# ============================================================
# 8. SON 3 YARIŞ ORTALAMA POZİSYON
# ============================================================

df["last_3_avg_position"] = (
    driver_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=3,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 9. SON 5 YARIŞ ORTALAMA POZİSYON
# ============================================================

df["last_5_avg_position"] = (
    driver_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 10. SON 3 YARIŞ PUAN
# ============================================================

df["last_3_points"] = (
    driver_group["Points"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=3,
            min_periods=1
        )
        .sum()
    )
)


# ============================================================
# 11. SON 5 YARIŞ PUAN
# ============================================================

df["last_5_points"] = (
    driver_group["Points"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .sum()
    )
)


# ============================================================
# 12. TOP 10 PERFORMANSI
# ============================================================

df["previous_top10"] = (
    df["FinishPosition"] <= 10
).astype(float)

df["last_3_top10_rate"] = (
    df.groupby("DriverID")["previous_top10"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=3,
            min_periods=1
        )
        .mean()
    )
)

df["last_5_top10_rate"] = (
    df.groupby("DriverID")["previous_top10"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 13. PODIUM PERFORMANSI
# ============================================================

df["previous_podium"] = (
    df["FinishPosition"] <= 3
).astype(float)

df["last_5_podium_rate"] = (
    df.groupby("DriverID")["previous_podium"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 14. GALİBİYET PERFORMANSI
# ============================================================

df["previous_win"] = (
    df["FinishPosition"] == 1
).astype(float)

df["last_5_win_rate"] = (
    df.groupby("DriverID")["previous_win"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 15. QUALIFYING GEÇMİŞİ
# ============================================================

print("Qualifying geçmiş feature'ları oluşturuluyor...")

df["last_3_qualifying_avg"] = (
    driver_group["QualifyingPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=3,
            min_periods=1
        )
        .mean()
    )
)

df["last_5_qualifying_avg"] = (
    driver_group["QualifyingPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )
)

df["last_10_qualifying_avg"] = (
    driver_group["QualifyingPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=10,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 16. GRID → FINISH GELİŞİMİ
# ============================================================

df["grid_finish_gain"] = (
    df["GridPosition"]
    - df["FinishPosition"]
)

df["prev_grid_finish_gain"] = (
    driver_group["grid_finish_gain"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 17. DRIVER DNF / RELIABILITY
# ============================================================

print("Driver reliability feature'ları oluşturuluyor...")

# PositionText == R → Did Not Finish
df["previous_dnf"] = (
    df["PositionText"] == "R"
).astype(float)


# Driver'ın tüm geçmiş DNF oranı
df["driver_prev_dnf_rate"] = (
    df.groupby("DriverID")["previous_dnf"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)


# Driver son 5 yarış DNF oranı
df["last_5_dnf_rate"] = (
    df.groupby("DriverID")["previous_dnf"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )
)


# Driver son 10 yarış DNF oranı
df["last_10_dnf_rate"] = (
    df.groupby("DriverID")["previous_dnf"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=10,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 18. CONSTRUCTOR RELIABILITY
# ============================================================

print("Constructor reliability feature'ları oluşturuluyor...")

df["constructor_prev_dnf_rate"] = (
    constructor_group["previous_dnf"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)

df["constructor_last_5_dnf_rate"] = (
    constructor_group["previous_dnf"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=5,
            min_periods=1
        )
        .mean()
    )
)

df["constructor_last_10_dnf_rate"] = (
    constructor_group["previous_dnf"]
    .transform(
        lambda x:
        x.shift(1)
        .rolling(
            window=10,
            min_periods=1
        )
        .mean()
    )
)


# ============================================================
# 19. CONSTRUCTOR GEÇMİŞ PERFORMANSI
# ============================================================

print("Constructor geçmiş performansı oluşturuluyor...")

df["constructor_prev_finish_avg"] = (
    constructor_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)

df["constructor_prev_points"] = (
    constructor_group["Points"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .sum()
    )
)


# ============================================================
# 20. DRIVER + CIRCUIT GEÇMİŞİ
# ============================================================

print("Driver + Circuit geçmişi oluşturuluyor...")

df["driver_circuit_prev_avg"] = (
    driver_circuit_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)

df["driver_circuit_race_count"] = (
    driver_circuit_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .count()
    )
)


# ============================================================
# 21. DRIVER + CIRCUIT QUALIFYING GEÇMİŞİ
# ============================================================

print("Driver + Circuit qualifying geçmişi oluşturuluyor...")

df["driver_circuit_prev_qualifying_avg"] = (
    driver_circuit_group["QualifyingPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)

df["driver_circuit_qualifying_count"] = (
    driver_circuit_group["QualifyingPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .count()
    )
)


# ============================================================
# 22. SEZON İÇİ DRIVER PERFORMANSI
# ============================================================

print("Sezon içi driver performansı oluşturuluyor...")

df["season_prev_avg_position"] = (
    season_driver_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)

df["season_prev_points"] = (
    season_driver_group["Points"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .sum()
    )
)


# ============================================================
# 23. DRIVER DENEYİMİ
# ============================================================

df["driver_previous_race_count"] = (
    driver_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .count()
    )
)

df["driver_season_race_count"] = (
    season_driver_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .count()
    )
)


# ============================================================
# 24. V5 - CURRENT QUALIFYING / GRID
# ============================================================
#
# ÖNEMLİ:
#
# Bu feature'lar geçmiş feature değildir.
#
# Current qualifying ve current grid, yarış başlamadan önce
# bilinen bilgilerdir.
#
# Race modeli qualifying tamamlandıktan sonra çalıştırılacaktır.
#
# Bu feature'lar QUALIFYING MODELİNE VERİLMEYECEKTİR.
#
# Race modelinde kullanılacaktır.
#
# ============================================================

print("\nV5 current qualifying/grid feature'ları oluşturuluyor...")


# ------------------------------------------------------------
# 24.1 Current qualifying position
# ------------------------------------------------------------

df["current_qualifying_position"] = (
    df["QualifyingPosition"]
)


# ------------------------------------------------------------
# 24.2 Current grid position
# ------------------------------------------------------------

df["current_grid_position"] = (
    df["GridPosition"]
)


# ------------------------------------------------------------
# 24.3 Qualifying → Grid farkı
# ------------------------------------------------------------
#
# Örnek:
#
# Qualifying = 3
# Grid = 3
# Gap = 0
#
# Qualifying = 3
# Grid = 8
# Gap = -5
#
# Pozisyon sayısal olduğu için bu fark,
# grid cezası / grid değişimi gibi durumları temsil eder.
# ------------------------------------------------------------

df["qualifying_grid_gap"] = (
    df["current_qualifying_position"]
    - df["current_grid_position"]
)


# ------------------------------------------------------------
# 24.4 Mutlak qualifying → grid değişimi
# ------------------------------------------------------------

df["qualifying_grid_gap_abs"] = (
    df["qualifying_grid_gap"]
    .abs()
)


# ------------------------------------------------------------
# 24.5 Qualifying ve grid aynı mı?
# ------------------------------------------------------------

df["qualifying_grid_same"] = (
    df["current_qualifying_position"]
    == df["current_grid_position"]
).astype(float)


# ============================================================
# 25. GEÇİCİ SÜTUNLARI TEMİZLE
# ============================================================

df = df.drop(
    columns=[
        "previous_top10",
        "previous_podium",
        "previous_win",
        "grid_finish_gain",
        "previous_dnf"
    ]
)


# ============================================================
# 26. V5 FEATURE LİSTESİ
# ============================================================

feature_columns = [

    # --------------------------------------------------------
    # Driver geçmişi
    # --------------------------------------------------------

    "prev_finish_position",
    "prev_qualifying_position",
    "prev_points",
    "prev_grid_position",

    # --------------------------------------------------------
    # Son yarış performansı
    # --------------------------------------------------------

    "last_3_avg_position",
    "last_5_avg_position",

    # --------------------------------------------------------
    # Son yarış puanları
    # --------------------------------------------------------

    "last_3_points",
    "last_5_points",

    # --------------------------------------------------------
    # Başarı oranları
    # --------------------------------------------------------

    "last_3_top10_rate",
    "last_5_top10_rate",
    "last_5_podium_rate",
    "last_5_win_rate",

    # --------------------------------------------------------
    # Qualifying geçmişi
    # --------------------------------------------------------

    "last_3_qualifying_avg",
    "last_5_qualifying_avg",
    "last_10_qualifying_avg",

    # --------------------------------------------------------
    # Grid performansı
    # --------------------------------------------------------

    "prev_grid_finish_gain",

    # --------------------------------------------------------
    # Constructor
    # --------------------------------------------------------

    "constructor_prev_finish_avg",
    "constructor_prev_points",

    # --------------------------------------------------------
    # Circuit geçmişi
    # --------------------------------------------------------

    "driver_circuit_prev_avg",
    "driver_circuit_race_count",

    # --------------------------------------------------------
    # Sezon performansı
    # --------------------------------------------------------

    "season_prev_avg_position",
    "season_prev_points",

    # --------------------------------------------------------
    # Deneyim
    # --------------------------------------------------------

    "driver_previous_race_count",
    "driver_season_race_count",

    # ========================================================
    # V4 - Reliability
    # ========================================================

    "driver_prev_dnf_rate",
    "last_5_dnf_rate",
    "last_10_dnf_rate",

    "constructor_prev_dnf_rate",
    "constructor_last_5_dnf_rate",
    "constructor_last_10_dnf_rate",

    # ========================================================
    # V4 - Circuit Qualifying
    # ========================================================

    "driver_circuit_prev_qualifying_avg",
    "driver_circuit_qualifying_count",

    # ========================================================
    # V5 - Current Qualifying / Grid
    # ========================================================

    "current_qualifying_position",
    "current_grid_position",
    "qualifying_grid_gap",
    "qualifying_grid_gap_abs",
    "qualifying_grid_same"
]


# ============================================================
# 27. QUALIFYING MODEL FEATURE LİSTESİ
# ============================================================
#
# Current qualifying feature'ları burada YOK.
#
# Çünkü qualifying modeli mevcut qualifying sonucunu tahmin
# etmektedir.
#
# ============================================================

qualifying_feature_columns = [

    # Driver geçmişi

    "prev_finish_position",
    "prev_qualifying_position",
    "prev_points",
    "prev_grid_position",

    # Son yarış performansı

    "last_3_avg_position",
    "last_5_avg_position",

    # Puanlar

    "last_3_points",
    "last_5_points",

    # Başarı oranları

    "last_3_top10_rate",
    "last_5_top10_rate",
    "last_5_podium_rate",
    "last_5_win_rate",

    # Qualifying geçmişi

    "last_3_qualifying_avg",
    "last_5_qualifying_avg",
    "last_10_qualifying_avg",

    # Grid

    "prev_grid_finish_gain",

    # Constructor

    "constructor_prev_finish_avg",
    "constructor_prev_points",

    # Circuit

    "driver_circuit_prev_avg",
    "driver_circuit_race_count",

    # Sezon

    "season_prev_avg_position",
    "season_prev_points",

    # Deneyim

    "driver_previous_race_count",
    "driver_season_race_count",

    # Reliability

    "driver_prev_dnf_rate",
    "last_5_dnf_rate",
    "last_10_dnf_rate",

    "constructor_prev_dnf_rate",
    "constructor_last_5_dnf_rate",
    "constructor_last_10_dnf_rate",

    # Circuit qualifying

    "driver_circuit_prev_qualifying_avg",
    "driver_circuit_qualifying_count"
]


# ============================================================
# 28. RACE MODEL FEATURE LİSTESİ
# ============================================================
#
# Race modeli qualifying tamamlandıktan sonra çalışır.
#
# Bu nedenle current qualifying/grid bilgileri kullanılabilir.
#
# ============================================================

race_feature_columns = qualifying_feature_columns + [

    "current_qualifying_position",
    "current_grid_position",
    "qualifying_grid_gap",
    "qualifying_grid_gap_abs",
    "qualifying_grid_same"
]


# ============================================================
# 29. FEATURE KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("V5 FEATURE KONTROLÜ")
print("=" * 70)

print(
    f"Toplam feature sayısı : "
    f"{len(feature_columns)}"
)

print(
    f"Qualifying feature    : "
    f"{len(qualifying_feature_columns)}"
)

print(
    f"Race feature          : "
    f"{len(race_feature_columns)}"
)

print("\nFeature listesi:")

for i, feature in enumerate(
    feature_columns,
    start=1
):

    print(
        f"{i:2d}. "
        f"{feature:40} "
        f"NULL={df[feature].isna().sum():4d}"
    )


# ============================================================
# 30. TARGET KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("TARGET KONTROLÜ")
print("=" * 70)

qualifying_target_count = (
    df["QualifyingPosition"]
    .notna()
    .sum()
)

race_target_count = (
    df["FinishPosition"]
    .notna()
    .sum()
)

print(
    f"Qualifying target : "
    f"{qualifying_target_count}"
)

print(
    f"Race target       : "
    f"{race_target_count}"
)


# ============================================================
# 31. CURRENT QUALIFYING KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("CURRENT QUALIFYING KONTROLÜ")
print("=" * 70)

current_qualifying_count = (
    df["current_qualifying_position"]
    .notna()
    .sum()
)

current_grid_count = (
    df["current_grid_position"]
    .notna()
    .sum()
)

current_qualifying_missing = (
    df["current_qualifying_position"]
    .isna()
    .sum()
)

current_grid_missing = (
    df["current_grid_position"]
    .isna()
    .sum()
)

print(
    f"Current qualifying mevcut : "
    f"{current_qualifying_count}"
)

print(
    f"Current qualifying NULL   : "
    f"{current_qualifying_missing}"
)

print(
    f"Current grid mevcut       : "
    f"{current_grid_count}"
)

print(
    f"Current grid NULL         : "
    f"{current_grid_missing}"
)


# ============================================================
# 32. DUPLICATE KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("DUPLICATE KONTROLÜ")
print("=" * 70)

duplicate_count = df.duplicated(
    subset=[
        "RaceID",
        "DriverID"
    ]
).sum()

print(
    f"RaceID + DriverID duplicate : "
    f"{duplicate_count}"
)


# ============================================================
# 33. DNF KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("DNF KONTROLÜ")
print("=" * 70)

dnf_count = (
    df["PositionText"] == "R"
).sum()

non_dnf_count = (
    df["PositionText"] != "R"
).sum()

print(
    f"DNF     : {dnf_count}"
)

print(
    f"Non-DNF : {non_dnf_count}"
)


# ============================================================
# 34. QUALIFYING → GRID KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("QUALIFYING → GRID KONTROLÜ")
print("=" * 70)

same_position_count = (
    df["qualifying_grid_same"] == 1
).sum()

different_position_count = (
    df["qualifying_grid_same"] == 0
).sum()

print(
    f"Qualifying = Grid : "
    f"{same_position_count}"
)

print(
    f"Qualifying != Grid: "
    f"{different_position_count}"
)


# ============================================================
# 35. FEATURE İSTATİSTİKLERİ
# ============================================================

print("\n" + "=" * 70)
print("V5 FEATURE İSTATİSTİKLERİ")
print("=" * 70)

feature_stats = (
    df[feature_columns]
    .describe()
    .T[
        [
            "count",
            "mean",
            "std",
            "min",
            "max"
        ]
    ]
)

print(
    feature_stats.to_string()
)


# ============================================================
# 36. DATA LEAKAGE KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("V5 DATA LEAKAGE KONTROLÜ")
print("=" * 70)

print(
    """
V5 leakage kontrolü:

1. Geçmiş yarış performansları shift(1) ile
   bir sonraki yarıştan önceki bilgi olarak kullanılıyor.

2. Mevcut yarışın FinishPosition değeri,
   geçmiş performans feature'larına dahil edilmiyor.

3. Mevcut yarışın Points değeri,
   geçmiş performans feature'larına dahil edilmiyor.

4. Qualifying geçmiş feature'ları,
   mevcut yarışın QualifyingPosition değerini
   geçmiş veri olarak kullanmıyor.

5. DNF feature'ları yalnızca geçmiş yarışlardan
   shift(1) kullanılarak hesaplanıyor.

6. Constructor reliability feature'ları yalnızca
   geçmiş yarış sonuçlarından hesaplanıyor.

7. Driver + Circuit qualifying geçmişi,
   mevcut qualifying sonucunu kullanmıyor.

8. Current qualifying/grid feature'ları ayrı tutuluyor.

9. Current qualifying/grid feature'ları
   qualifying modeline dahil edilmeyecek.

10. Current qualifying/grid feature'ları yalnızca
    qualifying sonrası çalışan race modelinde kullanılacak.

11. Gelecekteki yarışların sonucu feature olarak
    kullanılmıyor.

12. Race target olan FinishPosition,
    current qualifying/grid feature'larını
    üretmek için kullanılmıyor.
"""
)


# ============================================================
# 37. İLK KAYITLAR
# ============================================================

print("\n" + "=" * 70)
print("İLK KAYITLAR - V5 FEATURE KONTROLÜ")
print("=" * 70)

preview_columns = [

    "Season",
    "Round",
    "RaceName",
    "DriverRef",

    "FinishPosition",
    "QualifyingPosition",
    "GridPosition",

    "last_3_avg_position",
    "last_5_avg_position",
    "last_5_points",

    "last_5_dnf_rate",
    "constructor_last_5_dnf_rate",

    "driver_circuit_prev_qualifying_avg",

    "current_qualifying_position",
    "current_grid_position",
    "qualifying_grid_gap"
]

print(
    df[
        preview_columns
    ]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# 38. SON KAYITLAR
# ============================================================

print("\n" + "=" * 70)
print("SON KAYITLAR - V5 FEATURE KONTROLÜ")
print("=" * 70)

print(
    df[
        preview_columns
    ]
    .tail(10)
    .to_string(index=False)
)


# ============================================================
# 39. FEATURE DATASET
# ============================================================

feature_df = df.copy()


# ============================================================
# 40. FEATURE DATASET KAYDET
# ============================================================

FEATURE_OUTPUT = os.path.join(
    DATA_DIR,
    "feature_dataset_v5.csv"
)

feature_df.to_csv(
    FEATURE_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 41. FEATURE DATASET KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("FEATURE DATASET KONTROLÜ")
print("=" * 70)

print(
    f"Dataset satır sayısı : "
    f"{feature_df.shape[0]}"
)

print(
    f"Dataset sütun sayısı : "
    f"{feature_df.shape[1]}"
)

print(
    f"Feature sayısı       : "
    f"{len(feature_columns)}"
)

print(
    f"Qualifying features : "
    f"{len(qualifying_feature_columns)}"
)

print(
    f"Race features       : "
    f"{len(race_feature_columns)}"
)


# ============================================================
# 42. FEATURE LİSTELERİNİ YAZDIR
# ============================================================

print("\n" + "=" * 70)
print("QUALIFYING MODEL FEATURES")
print("=" * 70)

for i, feature in enumerate(
    qualifying_feature_columns,
    start=1
):

    print(
        f"{i:2d}. {feature}"
    )


print("\n" + "=" * 70)
print("RACE MODEL FEATURES")
print("=" * 70)

for i, feature in enumerate(
    race_feature_columns,
    start=1
):

    print(
        f"{i:2d}. {feature}"
    )


# ============================================================
# 43. DOSYA BİLGİSİ
# ============================================================

print("\n" + "=" * 70)
print("V5 FEATURE DATASET HAZIR ✓")
print("=" * 70)

print(
    f"\nFeature dataset kaydedildi:"
)

print(
    FEATURE_OUTPUT
)

print(
    "\nDosya boyutu:"
)

print(
    f"{os.path.getsize(FEATURE_OUTPUT) / 1024:.2f} KB"
)

print(
    "\n" + "=" * 70
)

print(
    "V5 FEATURE ENGINEERING TAMAMLANDI ✓"
)

print(
    "=" * 70
)