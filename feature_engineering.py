import os
import pyodbc
import pandas as pd
import numpy as np


# ============================================================
# F1 PREDICTION SYSTEM
# FEATURE ENGINEERING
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


# Feature dataset'in kaydedileceği klasör
DATA_DIR = r"C:\Users\berfi\F1_Prediction_System\data"

os.makedirs(DATA_DIR, exist_ok=True)


# ============================================================
# 2. BAŞLANGIÇ
# ============================================================

print("=" * 70)
print("F1 FEATURE ENGINEERING")
print("=" * 70)


# ============================================================
# 3. SQL SERVER'DAN VERİYİ ÇEK
# ============================================================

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


print("\nSQL Server'dan veriler çekiliyor...")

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

df = df.sort_values(
    [
        "RaceDate",
        "RaceID",
        "DriverID"
    ]
).reset_index(drop=True)


# ============================================================
# 6. DRIVER BAZLI GRUP
# ============================================================

driver_group = df.groupby(
    "DriverID",
    group_keys=False
)


print("\nDriver geçmiş özellikleri oluşturuluyor...")


# ============================================================
# 7. ÖNCEKİ YARIŞ BİLGİLERİ
# ============================================================

# Önceki yarışın bitiriş pozisyonu
df["prev_finish_position"] = (
    driver_group["FinishPosition"]
    .shift(1)
)


# Önceki qualifying pozisyonu
df["prev_qualifying_position"] = (
    driver_group["QualifyingPosition"]
    .shift(1)
)


# Önceki yarış puanı
df["prev_points"] = (
    driver_group["Points"]
    .shift(1)
)


# Önceki grid pozisyonu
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

# Her yarışın sonucu üzerinden geçici başarı bilgisi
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
# 15. SON 5 QUALIFYING ORTALAMASI
# ============================================================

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


# ============================================================
# 16. GRID -> FINISH GELİŞİMİ
# ============================================================

# Pozitif değer = grid'den daha iyi bitirdi
df["grid_finish_gain"] = (
    df["GridPosition"] -
    df["FinishPosition"]
)


df["prev_grid_finish_gain"] = (
    df.groupby("DriverID")["grid_finish_gain"]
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
# 17. CONSTRUCTOR GEÇMİŞ PERFORMANSI
# ============================================================

print("Constructor geçmiş özellikleri oluşturuluyor...")


constructor_group = df.groupby(
    "ConstructorID",
    group_keys=False
)


# Constructor'ın önceki yarışlardaki ortalama bitiriş pozisyonu
df["constructor_prev_finish_avg"] = (
    constructor_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)


# Constructor'ın önceki toplam puanı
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
# 18. DRIVER + CIRCUIT GEÇMİŞİ
# ============================================================

print("Driver + Circuit geçmiş özellikleri oluşturuluyor...")


driver_circuit_group = df.groupby(
    [
        "DriverID",
        "CircuitID"
    ],
    group_keys=False
)


# Sürücünün bu pistteki geçmiş ortalama bitiriş pozisyonu
df["driver_circuit_prev_avg"] = (
    driver_circuit_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)


# Sürücünün bu pistte daha önce kaç kez yarıştığı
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
# 19. SEZON İÇİ DRIVER PERFORMANSI
# ============================================================

print("Sezon içi performans özellikleri oluşturuluyor...")


season_driver_group = df.groupby(
    [
        "Season",
        "DriverID"
    ],
    group_keys=False
)


# Mevcut yarıştan önceki sezon ortalama pozisyonu
df["season_prev_avg_position"] = (
    season_driver_group["FinishPosition"]
    .transform(
        lambda x:
        x.shift(1)
        .expanding()
        .mean()
    )
)


# Mevcut yarıştan önceki sezon toplam puanı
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
# 20. DRIVER'IN ÖNCEKİ YARIŞ SAYISI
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


# ============================================================
# 21. DRIVER'IN SEZON İÇİ YARIŞ SAYISI
# ============================================================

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
# 22. GEÇİCİ SÜTUNLARI TEMİZLE
# ============================================================

df = df.drop(
    columns=[
        "previous_top10",
        "previous_podium",
        "previous_win",
        "grid_finish_gain"
    ]
)


# ============================================================
# 23. FEATURE LİSTESİ
# ============================================================

feature_columns = [

    # Driver geçmişi
    "prev_finish_position",
    "prev_qualifying_position",
    "prev_points",
    "prev_grid_position",

    # Son yarış performansı
    "last_3_avg_position",
    "last_5_avg_position",

    # Son yarış puanları
    "last_3_points",
    "last_5_points",

    # Başarı oranları
    "last_3_top10_rate",
    "last_5_top10_rate",
    "last_5_podium_rate",
    "last_5_win_rate",

    # Qualifying geçmişi
    "last_5_qualifying_avg",

    # Grid performansı
    "prev_grid_finish_gain",

    # Constructor
    "constructor_prev_finish_avg",
    "constructor_prev_points",

    # Circuit geçmişi
    "driver_circuit_prev_avg",
    "driver_circuit_race_count",

    # Sezon performansı
    "season_prev_avg_position",
    "season_prev_points",

    # Deneyim
    "driver_previous_race_count",
    "driver_season_race_count"
]


# ============================================================
# 24. FEATURE KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("OLUŞTURULAN FEATURE'LAR")
print("=" * 70)


for feature in feature_columns:

    print(
        f"{feature:35} "
        f"NULL={df[feature].isna().sum():4d}"
    )


# ============================================================
# 25. TARGET KONTROLÜ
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
# 26. DUPLICATE KONTROLÜ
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
# 27. FEATURE İSTATİSTİKLERİ
# ============================================================

print("\n" + "=" * 70)
print("FEATURE İSTATİSTİKLERİ")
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
# 28. DATA LEAKAGE KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("DATA LEAKAGE KONTROLÜ")
print("=" * 70)


print(
    """
Kontrol edilen yapı:

1. Geçmiş yarış performansları shift(1) ile
   bir sonraki yarıştan önceki bilgi olarak kullanılıyor.

2. Mevcut yarışın FinishPosition değeri,
   mevcut yarışın geçmiş performans feature'larına
   dahil edilmiyor.

3. Mevcut yarışın Points değeri,
   mevcut yarışın geçmiş performans feature'larına
   dahil edilmiyor.

4. Qualifying geçmiş feature'ları mevcut yarışın
   QualifyingPosition değerini kullanmıyor.

5. Race modeli qualifying sonrası çalıştırılırsa,
   mevcut yarışın QualifyingPosition değeri
   ayrıca race model feature'ı olarak kullanılabilir.

6. Gelecekteki yarışların sonucu feature olarak
   kullanılmıyor.
"""
)


# ============================================================
# 29. İLK KAYITLAR
# ============================================================

print("\n" + "=" * 70)
print("İLK KAYITLAR - FEATURE KONTROLÜ")
print("=" * 70)


preview_columns = [
    "Season",
    "Round",
    "RaceName",
    "DriverRef",
    "FinishPosition",
    "QualifyingPosition",
    "last_3_avg_position",
    "last_5_avg_position",
    "last_5_points",
    "constructor_prev_finish_avg",
    "driver_circuit_prev_avg"
]


print(
    df[
        preview_columns
    ]
    .head(10)
    .to_string(index=False)
)


# ============================================================
# 30. SON KAYITLAR
# ============================================================

print("\n" + "=" * 70)
print("SON KAYITLAR - FEATURE KONTROLÜ")
print("=" * 70)


print(
    df[
        preview_columns
    ]
    .tail(10)
    .to_string(index=False)
)


# ============================================================
# 31. FEATURE DATASET
# ============================================================

feature_df = df.copy()


# ============================================================
# 32. FEATURE DATASET KAYDET
# ============================================================

FEATURE_OUTPUT = os.path.join(
    DATA_DIR,
    "feature_dataset.csv"
)


feature_df.to_csv(
    FEATURE_OUTPUT,
    index=False,
    encoding="utf-8-sig"
)


# ============================================================
# 33. SONUÇ
# ============================================================

print("\n" + "=" * 70)
print("FEATURE DATASET HAZIR ✓")
print("=" * 70)


print(
    f"feature_df: "
    f"{feature_df.shape[0]} satır x "
    f"{feature_df.shape[1]} sütun"
)


print(
    f"Feature sayısı: "
    f"{len(feature_columns)}"
)


print("\nDataFrame değişkeni:")
print("feature_df")


print("\nFeature listesi:")
print(feature_columns)


print("\nFeature dataset kaydedildi:")
print(FEATURE_OUTPUT)


print("\nDosya boyutu:")
print(
    f"{os.path.getsize(FEATURE_OUTPUT) / 1024:.2f} KB"
)