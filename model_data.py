import pyodbc
import pandas as pd
import numpy as np


# ============================================================
# SQL SERVER AYARLARI
# ============================================================

SERVER = r".\SQLEXPRESS03"
DATABASE = "F1PredictionDB"

connection_string = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    "Trusted_Connection=yes;"
)


# ============================================================
# SQL SERVER'A BAĞLAN
# ============================================================

print("=" * 70)
print("F1 MODELLEME VERİSİ HAZIRLANIYOR")
print("=" * 70)

conn = pyodbc.connect(
    connection_string,
    timeout=15
)

print("\nSQL Server bağlantısı başarılı.")
print(f"Veritabanı: {DATABASE}")


# ============================================================
# RACE + QUALIFYING VERİSİNİ SQL'DEN ÇEK
# ============================================================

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
    r.Season ASC,
    r.Round ASC,
    rr.FinishPosition ASC;
"""


print("\nSQL'den veriler çekiliyor...")

df = pd.read_sql(
    query,
    conn
)

conn.close()

print("Veriler başarıyla çekildi.")


# ============================================================
# GENEL VERİ KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("VERİ SETİ BOYUTU")
print("=" * 70)

print(f"Satır sayısı : {len(df)}")
print(f"Sütun sayısı : {len(df.columns)}")


# ============================================================
# TEMEL KONTROLLER
# ============================================================

print("\n" + "=" * 70)
print("TEMEL KONTROLLER")
print("=" * 70)

print(
    f"\nBenzersiz RaceID       : "
    f"{df['RaceID'].nunique()}"
)

print(
    f"Benzersiz DriverID     : "
    f"{df['DriverID'].nunique()}"
)

print(
    f"Benzersiz ConstructorID: "
    f"{df['ConstructorID'].nunique()}"
)

print(
    f"Benzersiz CircuitID    : "
    f"{df['CircuitID'].nunique()}"
)


# ============================================================
# SEZON DAĞILIMI
# ============================================================

print("\n" + "=" * 70)
print("SEZONLARA GÖRE KAYIT SAYISI")
print("=" * 70)

season_counts = (
    df.groupby("Season")
      .size()
      .reset_index(name="RecordCount")
)

print(
    season_counts.to_string(index=False)
)


# ============================================================
# QUALIFYING EŞLEŞME KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("QUALIFYING EŞLEŞME")
print("=" * 70)

qualifying_matched = df["QualifyingPosition"].notna().sum()
qualifying_missing = df["QualifyingPosition"].isna().sum()

print(
    f"Qualifying bulunan : {qualifying_matched}"
)

print(
    f"Qualifying olmayan : {qualifying_missing}"
)


# ============================================================
# DUPLICATE KONTROLÜ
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
# POZİSYON VERİ TİPLERİ
# ============================================================

print("\n" + "=" * 70)
print("POZİSYON VERİ TİPLERİ")
print("=" * 70)

position_columns = [
    "QualifyingPosition",
    "FinishPosition",
    "GridPosition"
]

for column in position_columns:

    print(
        f"{column:22}: "
        f"{df[column].dtype}"
    )


# ============================================================
# MODELLEME İÇİN SAYISAL DÖNÜŞÜM
# ============================================================

for column in [
    "QualifyingPosition",
    "FinishPosition",
    "GridPosition",
    "Points",
    "Laps",
    "FastestLapRank",
    "FastestLapSpeed"
]:

    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )


# ============================================================
# TARİH DÖNÜŞÜMLERİ
# ============================================================

df["RaceDate"] = pd.to_datetime(
    df["RaceDate"],
    errors="coerce"
)

df["QualifyingDate"] = pd.to_datetime(
    df["QualifyingDate"],
    errors="coerce"
)


# ============================================================
# ZAMAN SIRALAMASI
# ============================================================

df = df.sort_values(
    [
        "Season",
        "Round",
        "DriverID"
    ]
).reset_index(drop=True)


# ============================================================
# KRİTİK: FUTURE LEAKAGE KONTROLÜ
# ============================================================

print("\n" + "=" * 70)
print("FUTURE LEAKAGE KONTROLÜ")
print("=" * 70)

print(
    """
Model feature'ları oluşturulurken:
- Gelecekteki FinishPosition kullanılmayacak.
- Gelecekteki QualifyingPosition kullanılmayacak.
- Her yarış için geçmiş yarışlardan bilgi üretilecek.
- Race modeli qualifying sonrası tahmin senaryosunda
  o yarışın QualifyingPosition bilgisini kullanabilecek.
"""
)


# ============================================================
# İLK / SON KAYITLAR
# ============================================================

print("\n" + "=" * 70)
print("İLK 5 KAYIT")
print("=" * 70)

print(
    df[
        [
            "Season",
            "Round",
            "RaceName",
            "DriverRef",
            "ConstructorName",
            "QualifyingPosition",
            "GridPosition",
            "FinishPosition"
        ]
    ]
    .head(5)
    .to_string(index=False)
)


print("\n" + "=" * 70)
print("SON 5 KAYIT")
print("=" * 70)

print(
    df[
        [
            "Season",
            "Round",
            "RaceName",
            "DriverRef",
            "ConstructorName",
            "QualifyingPosition",
            "GridPosition",
            "FinishPosition"
        ]
    ]
    .tail(5)
    .to_string(index=False)
)


# ============================================================
# HAZIR DATAFRAME
# ============================================================

model_df = df.copy()

print("\n" + "=" * 70)
print("MODELLEME VERİSİ HAZIR ✓")
print("=" * 70)

print(
    f"model_df: "
    f"{model_df.shape[0]} satır x "
    f"{model_df.shape[1]} sütun"
)

print("\nDataFrame değişkeni:")
print("model_df")