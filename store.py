import datetime, os
import pandas as pd
from sqlalchemy import create_engine, text

# Set DATABASE_URL to a hosted Postgres database to keep reports on a cloud host.
engine = create_engine(os.getenv("DATABASE_URL", "sqlite:///reports.db"))
with engine.begin() as c:
    c.execute(text("""CREATE TABLE IF NOT EXISTS reports (day TEXT, lat REAL, lon REAL, disease TEXT,
                      UNIQUE (day, lat, lon, disease))"""))

def add(lat, lon, disease):
    """Save one report per place, disease and day. Return False if it already exists."""
    with engine.begin() as c:
        r = c.execute(text("INSERT INTO reports VALUES (:d, :a, :o, :n) ON CONFLICT DO NOTHING"),
                      {"d": datetime.date.today().isoformat(), "a": round(lat, 3), "o": round(lon, 3), "n": disease})
    return r.rowcount == 1

def all_reports():
    return pd.read_sql("SELECT * FROM reports", engine)
