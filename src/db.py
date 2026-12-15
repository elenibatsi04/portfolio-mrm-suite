from pathlib import Path
import duckdb

DB_PATH = Path("data/mrm.duckdb")
SCHEMA_PATH = Path("sql/schema.sql")

def get_connection() -> duckdb.DuckDBPyConnection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(DB_PATH))
    con.execute(SCHEMA_PATH.read_text())
    return con