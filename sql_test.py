import pyodbc

SERVER = r".\SQLEXPRESS03"
DATABASE = "F1PredictionDB"

connection_string = (
    "DRIVER={ODBC Driver 17 for SQL Server};"
    f"SERVER={SERVER};"
    f"DATABASE={DATABASE};"
    "Trusted_Connection=yes;"
)

conn = pyodbc.connect(connection_string)
cursor = conn.cursor()

print("=" * 70)
print("F1PredictionDB TABLOLARI")
print("=" * 70)

cursor.execute("""
    SELECT TABLE_NAME
    FROM INFORMATION_SCHEMA.TABLES
    WHERE TABLE_TYPE = 'BASE TABLE'
    ORDER BY TABLE_NAME
""")

tables = cursor.fetchall()

for table in tables:
    print(f"\n[{table[0]}]")

    cursor.execute("""
        SELECT
            COLUMN_NAME,
            DATA_TYPE,
            IS_NULLABLE
        FROM INFORMATION_SCHEMA.COLUMNS
        WHERE TABLE_NAME = ?
        ORDER BY ORDINAL_POSITION
    """, table[0])

    columns = cursor.fetchall()

    for column in columns:
        print(
            f"  {column[0]:25} "
            f"{column[1]:15} "
            f"NULL={column[2]}"
        )

cursor.close()
conn.close()