import csv, datetime
from pathlib import Path
import joblib, pandas as pd, streamlit as st
from model import embed
from risk import forecast, level

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model.joblib"
REPORTS_PATH = BASE / "reports.csv"

@st.cache_resource
def load_clf():
    return joblib.load(MODEL_PATH)

st.title("KrishiRakshak")
lat = st.number_input("Latitude", -90.0, 90.0, 28.67)
lon = st.number_input("Longitude", -180.0, 180.0, 77.45)

if st.button("Check 3-day weather risk"):
    try:
        lv, n = level(forecast(lat, lon))
        {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.success}[lv](f"Fungal risk {lv}: {n} humid hours")
    except Exception:
        st.info("Weather service unavailable.")

if f := st.file_uploader("Leaf photo", ["jpg", "jpeg", "png"]):
    st.image(f, width=250)
    m = load_clf()
    p = m.predict_proba(embed([f]))[0]
    i = p.argmax()
    name = m.classes_[i].replace("___", ": ").replace("_", " ")
    st.subheader(f"{name} ({p[i]:.0%})")
    if p[i] < 0.7:
        st.warning("Low confidence: ask an agriculture expert.")
    elif "healthy" not in name.lower():
        st.error("Alert: possible disease. Isolate affected leaves and consult an expert.")
        if st.button("Report to hotspot map"):
            new = not REPORTS_PATH.exists()
            with open(REPORTS_PATH, "a", newline="") as out:
                w = csv.writer(out)
                if new: w.writerow(["time", "lat", "lon", "disease"])
                w.writerow([datetime.datetime.now().isoformat(timespec="seconds"), lat, lon, name])
            st.success("Reported to hotspot map.")

if REPORTS_PATH.exists():
    st.subheader("Reported hotspots")
    st.map(pd.read_csv(REPORTS_PATH))
