import pyodbc
import pandas as pd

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

try:
    conn = pyodbc.connect(
        connection_string,
        timeout=15
    )

    print("=" * 70)
    print("SQL SERVER BAĞLANTISI BAŞARILI")
    print("=" * 70)
    print(f"Veritabanı: {DATABASE}")


    # ========================================================
    # 1. TABLO KAYIT SAYILARI
    # ========================================================

    print("\n" + "=" * 70)
    print("TABLO KAYIT SAYILARI")
    print("=" * 70)

    count_query = """
    SELECT
        'Drivers' AS TableName,
        COUNT(*) AS RecordCount
    FROM Drivers

    UNION ALL

    SELECT
        'Constructors',
        COUNT(*)
    FROM Constructors

    UNION ALL

    SELECT
        'Circuits',
        COUNT(*)
    FROM Circuits

    UNION ALL

    SELECT
        'Races',
        COUNT(*)
    FROM Races

    UNION ALL

    SELECT
        'QualifyingResults',
        COUNT(*)
    FROM QualifyingResults

    UNION ALL

    SELECT
        'RaceResults',
        COUNT(*)
    FROM RaceResults;
    """

    counts_df = pd.read_sql(
        count_query,
        conn
    )

    print(
        counts_df.to_string(index=False)
    )


    # ========================================================
    # 2. RACE + DRIVER + CONSTRUCTOR
    # ========================================================

    print("\n" + "=" * 70)
    print("RACE VERİSİ - SON 10 KAYIT")
    print("=" * 70)

    race_query = """
    SELECT TOP 10
        r.Season,
        r.Round,
        r.RaceName,
        d.GivenName,
        d.FamilyName,
        c.ConstructorName,
        rr.GridPosition,
        rr.FinishPosition,
        rr.Points,
        rr.Status
    FROM RaceResults rr

    INNER JOIN Races r
        ON rr.RaceID = r.RaceID

    INNER JOIN Drivers d
        ON rr.DriverID = d.DriverID

    INNER JOIN Constructors c
        ON rr.ConstructorID = c.ConstructorID

    ORDER BY
        r.Season DESC,
        r.Round DESC,
        rr.FinishPosition ASC;
    """

    race_df = pd.read_sql(
        race_query,
        conn
    )

    print(
        race_df.to_string(index=False)
    )


    # ========================================================
    # 3. QUALIFYING + RACE BİRLİKTE
    # ========================================================

    print("\n" + "=" * 70)
    print("QUALIFYING + RACE BİRLİKTE - SON 10 KAYIT")
    print("=" * 70)

    combined_query = """
    SELECT TOP 10
        r.Season,
        r.Round,
        r.RaceName,

        d.GivenName,
        d.FamilyName,

        c.ConstructorName,

        q.QualifyingPosition,
        rr.GridPosition,
        rr.FinishPosition,
        rr.Points

    FROM RaceResults rr

    INNER JOIN Races r
        ON rr.RaceID = r.RaceID

    INNER JOIN Drivers d
        ON rr.DriverID = d.DriverID

    INNER JOIN Constructors c
        ON rr.ConstructorID = c.ConstructorID

    LEFT JOIN QualifyingResults q
        ON q.RaceID = rr.RaceID
        AND q.DriverID = rr.DriverID

    ORDER BY
        r.Season DESC,
        r.Round DESC,
        rr.FinishPosition ASC;
    """

    combined_df = pd.read_sql(
        combined_query,
        conn
    )

    print(
        combined_df.to_string(index=False)
    )


    # ========================================================
    # 4. PYTHON DATAFRAME BOYUTLARI
    # ========================================================

    print("\n" + "=" * 70)
    print("DATAFRAME KONTROLÜ")
    print("=" * 70)

    print(
        f"Race DataFrame       : "
        f"{race_df.shape[0]} satır, "
        f"{race_df.shape[1]} sütun"
    )

    print(
        f"Combined DataFrame   : "
        f"{combined_df.shape[0]} satır, "
        f"{combined_df.shape[1]} sütun"
    )


    # ========================================================
    # 5. QUALIFYING EŞLEŞME KONTROLÜ
    # ========================================================

    print("\n" + "=" * 70)
    print("QUALIFYING EŞLEŞME KONTROLÜ")
    print("=" * 70)

    match_query = """
    SELECT
        COUNT(*) AS TotalRaceResults,

        SUM(
            CASE
                WHEN q.QualifyingResultID IS NOT NULL
                THEN 1
                ELSE 0
            END
        ) AS WithQualifying,

        SUM(
            CASE
                WHEN q.QualifyingResultID IS NULL
                THEN 1
                ELSE 0
            END
        ) AS WithoutQualifying

    FROM RaceResults rr

    INNER JOIN Races r
        ON rr.RaceID = r.RaceID

    LEFT JOIN QualifyingResults q
        ON q.RaceID = rr.RaceID
        AND q.DriverID = rr.DriverID;
    """

    match_df = pd.read_sql(
        match_query,
        conn
    )

    print(
        match_df.to_string(index=False)
    )


    # ========================================================
    # BAĞLANTIYI KAPAT
    # ========================================================

    conn.close()

    print("\n" + "=" * 70)
    print("SQL → PYTHON OKUMA TESTİ BAŞARILI ✓")
    print("=" * 70)


except Exception as e:

    print("\n" + "=" * 70)
    print("SQL → PYTHON OKUMA TESTİ BAŞARISIZ")
    print("=" * 70)

    print("\nHata:")
    print(e)