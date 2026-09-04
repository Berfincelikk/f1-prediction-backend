import sys
import time
from pathlib import Path

import pandas as pd
import pyodbc
import requests


# ============================================================
# F1 PREDICTION SYSTEM
# CSV -> SQL Server importer
# ============================================================

SERVER = r".\SQLEXPRESS03"
DATABASE = "F1PredictionDB"

# CSV dosyaları Downloads klasöründe varsayılıyor.
# Farklı bir klasöre indirdiysen bu iki yolu değiştir.
RACE_CSV = Path.home() / "Downloads" / "race_results_clean.csv"
QUALIFYING_CSV = Path.home() / "Downloads" / "qualifying_results_clean.csv"

API_BASE_URL = "https://api.jolpi.ca/ergast/f1"
HEADERS = {"User-Agent": "F1-Prediction-System/1.0"}


# ============================================================
# YARDIMCI FONKSİYONLAR
# ============================================================

def clean_value(value):
    if pd.isna(value):
        return None
    return value


def to_int(value):
    value = clean_value(value)
    return None if value is None else int(value)


def to_float(value):
    value = clean_value(value)
    return None if value is None else float(value)


def to_date(value):
    value = clean_value(value)
    return None if value is None else pd.to_datetime(value).date()


def api_get(endpoint, max_retries=6):
    url = f"{API_BASE_URL}/{endpoint.strip('/')}"

    for attempt in range(1, max_retries + 1):
        try:
            response = requests.get(
                url,
                headers=HEADERS,
                timeout=30
            )

            if response.status_code == 200:
                return response.json()

            if response.status_code == 429:
                wait_time = min(60, 2 ** attempt)
                print(
                    f"  API rate limit (429) -> "
                    f"{wait_time} sn bekleniyor..."
                )
                time.sleep(wait_time)
                continue

            raise RuntimeError(
                f"API hatası: HTTP {response.status_code} - {url}"
            )

        except requests.RequestException as exc:
            if attempt == max_retries:
                raise RuntimeError(
                    f"API bağlantı hatası: {url}\n{exc}"
                )

            wait_time = min(30, 2 ** attempt)
            print(
                f"  API bağlantı hatası -> "
                f"{wait_time} sn bekleniyor..."
            )
            time.sleep(wait_time)

    raise RuntimeError(f"API isteği başarısız: {url}")


def get_connection():
    connection_string = (
        "DRIVER={ODBC Driver 17 for SQL Server};"
        f"SERVER={SERVER};"
        f"DATABASE={DATABASE};"
        "Trusted_Connection=yes;"
    )
    return pyodbc.connect(connection_string, timeout=15)


# ============================================================
# BAŞLANGIÇ
# ============================================================

print("=" * 70)
print("F1 VERİLERİ SQL SERVER'A AKTARIM")
print("=" * 70)

print(f"\nRace CSV       : {RACE_CSV}")
print(f"Qualifying CSV : {QUALIFYING_CSV}")

if not RACE_CSV.exists():
    print("\nHATA: race_results_clean.csv bulunamadı.")
    print("RACE_CSV değişkenindeki yolu kontrol et.")
    sys.exit(1)

if not QUALIFYING_CSV.exists():
    print("\nHATA: qualifying_results_clean.csv bulunamadı.")
    print("QUALIFYING_CSV değişkenindeki yolu kontrol et.")
    sys.exit(1)


# ============================================================
# CSV'LERİ OKU
# ============================================================

race_df = pd.read_csv(RACE_CSV)
qualifying_df = pd.read_csv(QUALIFYING_CSV)

print("\nCSV'ler okundu.")
print(f"Race kayıtları       : {len(race_df)}")
print(f"Qualifying kayıtları : {len(qualifying_df)}")


# ============================================================
# VERİ TİPLERİ
# ============================================================

race_df["year"] = race_df["year"].astype(int)
race_df["round"] = race_df["round"].astype(int)
qualifying_df["year"] = qualifying_df["year"].astype(int)
qualifying_df["round"] = qualifying_df["round"].astype(int)

for col in [
    "driver_number",
    "finish_position",
    "grid_position",
    "points",
    "laps",
    "fastest_lap_rank",
    "fastest_lap_speed"
]:
    if col in race_df.columns:
        race_df[col] = pd.to_numeric(
            race_df[col],
            errors="coerce"
        )

qualifying_df["qualifying_position"] = pd.to_numeric(
    qualifying_df["qualifying_position"],
    errors="coerce"
)


# ============================================================
# SQL BAĞLANTISI
# ============================================================

try:
    conn = get_connection()
except Exception as exc:
    print("\nSQL SERVER BAĞLANTISI BAŞARISIZ.")
    print(exc)
    sys.exit(1)

cursor = conn.cursor()

print("\nSQL Server bağlantısı başarılı.")
print(f"Veritabanı: {DATABASE}")


# ============================================================
# YILLAR
# ============================================================

years = sorted(
    set(race_df["year"].tolist())
    | set(qualifying_df["year"].tolist())
)


# ============================================================
# API TAKVİMİ
# ============================================================

print("\n" + "=" * 70)
print("API TAKVİMLERİ OKUNUYOR")
print("=" * 70)

calendar_info = {}
api_circuits = {}

for year in years:
    print(f"  {year} takvimi...")

    data = api_get(str(year))
    races = data["MRData"]["RaceTable"]["Races"]

    for race in races:
        round_no = int(race["round"])
        circuit = race.get("Circuit", {})
        circuit_ref = circuit.get("circuitId")
        location = circuit.get("Location", {})

        calendar_info[(year, round_no)] = {
            "race_date": race.get("date"),
            "qualifying_date": (
                race.get("Qualifying", {}).get("date")
            ),
            "race_name": race.get("raceName"),
            "circuit_ref": circuit_ref
        }

        if circuit_ref:
            api_circuits[circuit_ref] = {
                "name": circuit.get("circuitName"),
                "location": location.get("locality"),
                "country": location.get("country"),
                "latitude": location.get("lat"),
                "longitude": location.get("long"),
                "altitude": circuit.get("altitude")
            }


# ============================================================
# 1. CIRCUITS
# ============================================================

print("\n" + "=" * 70)
print("1/6 - CIRCUITS")
print("=" * 70)

circuit_refs = pd.concat([
    race_df[["circuit_ref", "circuit_name"]].rename(
        columns={"circuit_name": "csv_circuit_name"}
    ),
    qualifying_df[["circuit_ref", "circuit_name"]].rename(
        columns={"circuit_name": "csv_circuit_name"}
    )
]).drop_duplicates(subset=["circuit_ref"])

for _, row in circuit_refs.iterrows():
    ref = row["circuit_ref"]

    cursor.execute(
        "SELECT CircuitID FROM Circuits WHERE CircuitRef = ?",
        ref
    )

    if cursor.fetchone():
        continue

    info = api_circuits.get(ref, {})

    cursor.execute(
        """
        INSERT INTO Circuits
        (
            CircuitRef,
            CircuitName,
            Location,
            Country,
            Latitude,
            Longitude,
            Altitude
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ref,
        info.get("name") or row["csv_circuit_name"],
        info.get("location"),
        info.get("country"),
        to_float(info.get("latitude")),
        to_float(info.get("longitude")),
        to_int(info.get("altitude"))
    )

conn.commit()

cursor.execute("SELECT COUNT(*) FROM Circuits")
print(f"Circuits toplamı: {cursor.fetchone()[0]}")


# ============================================================
# 2. CONSTRUCTORS
# ============================================================

print("\n" + "=" * 70)
print("2/6 - CONSTRUCTORS")
print("=" * 70)

constructors = pd.concat([
    race_df[
        [
            "constructor_id",
            "constructor_name",
            "constructor_nationality"
        ]
    ],
    qualifying_df[
        [
            "constructor_id",
            "constructor_name",
            "constructor_nationality"
        ]
    ]
]).drop_duplicates(subset=["constructor_id"])

for _, row in constructors.iterrows():
    ref = row["constructor_id"]

    cursor.execute(
        """
        SELECT ConstructorID
        FROM Constructors
        WHERE ConstructorRef = ?
        """,
        ref
    )

    if cursor.fetchone():
        continue

    cursor.execute(
        """
        INSERT INTO Constructors
        (
            ConstructorRef,
            ConstructorName,
            Nationality
        )
        VALUES (?, ?, ?)
        """,
        ref,
        row["constructor_name"],
        clean_value(row["constructor_nationality"])
    )

conn.commit()

cursor.execute("SELECT COUNT(*) FROM Constructors")
print(f"Constructors toplamı: {cursor.fetchone()[0]}")


# ============================================================
# 3. DRIVERS
# ============================================================

print("\n" + "=" * 70)
print("3/6 - DRIVERS")
print("=" * 70)

drivers = pd.concat([
    race_df[
        [
            "driver_id",
            "driver_code",
            "driver_number",
            "given_name",
            "family_name",
            "driver_nationality"
        ]
    ],
    qualifying_df[
        [
            "driver_id",
            "driver_code",
            "driver_number",
            "given_name",
            "family_name",
            "driver_nationality"
        ]
    ]
]).drop_duplicates(subset=["driver_id"])

for _, row in drivers.iterrows():
    ref = row["driver_id"]

    cursor.execute(
        "SELECT DriverID FROM Drivers WHERE DriverRef = ?",
        ref
    )

    if cursor.fetchone():
        continue

    cursor.execute(
        """
        INSERT INTO Drivers
        (
            DriverRef,
            DriverCode,
            DriverNumber,
            GivenName,
            FamilyName,
            DateOfBirth,
            Nationality
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        ref,
        clean_value(row["driver_code"]),
        to_int(row["driver_number"]),
        row["given_name"],
        row["family_name"],
        None,
        clean_value(row["driver_nationality"])
    )

conn.commit()

cursor.execute("SELECT COUNT(*) FROM Drivers")
print(f"Drivers toplamı: {cursor.fetchone()[0]}")


# ============================================================
# 4. RACES
# ============================================================

print("\n" + "=" * 70)
print("4/6 - RACES")
print("=" * 70)

race_keys = pd.concat([
    race_df[["year", "round", "race_name", "circuit_ref"]],
    qualifying_df[["year", "round", "race_name", "circuit_ref"]]
]).drop_duplicates(subset=["year", "round"])

for _, row in race_keys.iterrows():
    year = int(row["year"])
    round_no = int(row["round"])

    cursor.execute(
        """
        SELECT RaceID
        FROM Races
        WHERE Season = ? AND Round = ?
        """,
        year,
        round_no
    )

    if cursor.fetchone():
        continue

    info = calendar_info.get((year, round_no), {})

    if not info.get("race_date"):
        raise RuntimeError(
            f"{year} R{round_no} için RaceDate bulunamadı."
        )

    circuit_ref = info.get("circuit_ref") or row["circuit_ref"]

    cursor.execute(
        """
        SELECT CircuitID
        FROM Circuits
        WHERE CircuitRef = ?
        """,
        circuit_ref
    )

    circuit = cursor.fetchone()

    if not circuit:
        raise RuntimeError(
            f"Circuit bulunamadı: {circuit_ref}"
        )

    cursor.execute(
        """
        INSERT INTO Races
        (
            Season,
            Round,
            RaceName,
            RaceDate,
            QualifyingDate,
            CircuitID
        )
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        year,
        round_no,
        info.get("race_name") or row["race_name"],
        to_date(info["race_date"]),
        to_date(info.get("qualifying_date")),
        circuit[0]
    )

conn.commit()

cursor.execute("SELECT COUNT(*) FROM Races")
print(f"Races toplamı: {cursor.fetchone()[0]}")


# ============================================================
# ID HARİTALARI
# ============================================================

print("\nID eşleştirmeleri hazırlanıyor...")

cursor.execute("SELECT DriverID, DriverRef FROM Drivers")
driver_map = {
    ref: driver_id
    for driver_id, ref in cursor.fetchall()
}

cursor.execute(
    "SELECT ConstructorID, ConstructorRef FROM Constructors"
)
constructor_map = {
    ref: constructor_id
    for constructor_id, ref in cursor.fetchall()
}

cursor.execute("SELECT RaceID, Season, Round FROM Races")
race_map = {
    (season, round_no): race_id
    for race_id, season, round_no in cursor.fetchall()
}


# ============================================================
# 5. QUALIFYING RESULTS
# ============================================================

print("\n" + "=" * 70)
print("5/6 - QUALIFYING RESULTS")
print("=" * 70)

qualifying_inserted = 0
qualifying_skipped = 0

for _, row in qualifying_df.iterrows():
    year = int(row["year"])
    round_no = int(row["round"])

    race_id = race_map[(year, round_no)]
    driver_id = driver_map[row["driver_id"]]
    constructor_id = constructor_map[row["constructor_id"]]

    cursor.execute(
        """
        SELECT QualifyingResultID
        FROM QualifyingResults
        WHERE RaceID = ? AND DriverID = ?
        """,
        race_id,
        driver_id
    )

    if cursor.fetchone():
        qualifying_skipped += 1
        continue

    cursor.execute(
        """
        INSERT INTO QualifyingResults
        (
            RaceID,
            DriverID,
            ConstructorID,
            QualifyingPosition,
            Q1Time,
            Q2Time,
            Q3Time
        )
        VALUES (?, ?, ?, ?, ?, ?, ?)
        """,
        race_id,
        driver_id,
        constructor_id,
        to_int(row["qualifying_position"]),
        clean_value(row["q1_time"]),
        clean_value(row["q2_time"]),
        clean_value(row["q3_time"])
    )

    qualifying_inserted += 1

conn.commit()

cursor.execute("SELECT COUNT(*) FROM QualifyingResults")
qualifying_total = cursor.fetchone()[0]

print(f"Yeni eklenen : {qualifying_inserted}")
print(f"Atlanan      : {qualifying_skipped}")
print(f"Toplam       : {qualifying_total}")


# ============================================================
# 6. RACE RESULTS
# ============================================================

print("\n" + "=" * 70)
print("6/6 - RACE RESULTS")
print("=" * 70)

race_inserted = 0
race_skipped = 0

for _, row in race_df.iterrows():
    year = int(row["year"])
    round_no = int(row["round"])

    race_id = race_map[(year, round_no)]
    driver_id = driver_map[row["driver_id"]]
    constructor_id = constructor_map[row["constructor_id"]]

    cursor.execute(
        """
        SELECT RaceResultID
        FROM RaceResults
        WHERE RaceID = ? AND DriverID = ?
        """,
        race_id,
        driver_id
    )

    if cursor.fetchone():
        race_skipped += 1
        continue

    cursor.execute(
        """
        INSERT INTO RaceResults
        (
            RaceID,
            DriverID,
            ConstructorID,
            FinishPosition,
            PositionText,
            GridPosition,
            Points,
            Laps,
            RaceTime,
            Status,
            FastestLapRank,
            FastestLapTime,
            FastestLapSpeed
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        race_id,
        driver_id,
        constructor_id,
        to_int(row["finish_position"]),
        clean_value(row["position_text"]),
        to_int(row["grid_position"]),
        to_float(row["points"]),
        to_int(row["laps"]),
        clean_value(row["race_time"]),
        clean_value(row["status"]),
        to_int(row["fastest_lap_rank"]),
        clean_value(row["fastest_lap_time"]),
        to_float(row["fastest_lap_speed"])
    )

    race_inserted += 1

conn.commit()

cursor.execute("SELECT COUNT(*) FROM RaceResults")
race_total = cursor.fetchone()[0]

print(f"Yeni eklenen : {race_inserted}")
print(f"Atlanan      : {race_skipped}")
print(f"Toplam       : {race_total}")


# ============================================================
# SON KONTROLLER
# ============================================================

print("\n" + "=" * 70)
print("AKTARIM SONRASI KONTROL")
print("=" * 70)

checks = [
    ("Drivers", "SELECT COUNT(*) FROM Drivers"),
    ("Constructors", "SELECT COUNT(*) FROM Constructors"),
    ("Circuits", "SELECT COUNT(*) FROM Circuits"),
    ("Races", "SELECT COUNT(*) FROM Races"),
    ("QualifyingResults", "SELECT COUNT(*) FROM QualifyingResults"),
    ("RaceResults", "SELECT COUNT(*) FROM RaceResults"),
]

for table_name, query in checks:
    cursor.execute(query)
    print(f"{table_name:20}: {cursor.fetchone()[0]}")


cursor.execute("SELECT COUNT(*) FROM RaceResults")
db_race_count = cursor.fetchone()[0]

cursor.execute("SELECT COUNT(*) FROM QualifyingResults")
db_qualifying_count = cursor.fetchone()[0]

print("\n" + "=" * 70)

if (
    db_race_count == len(race_df)
    and db_qualifying_count == len(qualifying_df)
):
    print("AKTARIM BAŞARILI! ✓")
    print("CSV ve SQL kayıt sayıları eşleşiyor.")
else:
    print("DİKKAT: Kayıt sayıları eşleşmiyor.")
    print(f"CSV Race       : {len(race_df)}")
    print(f"SQL Race       : {db_race_count}")
    print(f"CSV Qualifying : {len(qualifying_df)}")
    print(f"SQL Qualifying : {db_qualifying_count}")

cursor.close()
conn.close()

print("=" * 70)
print("İŞLEM TAMAMLANDI")
print("=" * 70)
