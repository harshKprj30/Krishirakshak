import streamlit as st
import store
from model import predict
from risk import forecast, level

st.set_page_config(page_title="KrishiRakshak", page_icon="🌿")
st.title("🌿 KrishiRakshak")
st.write("Upload a clear photo of one leaf to check for disease.")
with st.expander("Supported crops"):
    st.write("Apple, blueberry, cherry, corn, grape, orange, peach, bell pepper, "
             "potato, raspberry, soybean, squash, strawberry, tomato")
lat = st.number_input("Latitude", -90.0, 90.0, 28.67)
lon = st.number_input("Longitude", -180.0, 180.0, 77.45)

if st.button("Check 3-day weather risk"):
    try:
        lv, n = level(forecast(lat, lon))
        {"HIGH": st.error, "MEDIUM": st.warning, "LOW": st.success}[lv](f"Fungal risk {lv}: {n} humid hours")
    except Exception:
        st.info("Weather service unavailable.")

if f := st.file_uploader("Leaf photo", ["jpg", "jpeg", "png"]):
    try:
        label, conf = predict(f)
        st.image(f, width=250)
    except Exception:
        st.error("Couldn't read this image.")
    else:
        if label is None:
            st.warning("This doesn't look like a supported leaf. Upload a close, clear photo of one leaf.")
        else:
            name = label.replace("___", ": ").replace("_", " ")
            st.subheader(f"{name} ({conf:.0%})")
            if conf < 0.7:
                st.warning("Low confidence: ask an agriculture expert.")
            elif "healthy" not in name.lower():
                st.error("Alert: possible disease. Isolate affected leaves and consult an expert.")
                if st.button("Report to hotspot map"):
                    if store.add(lat, lon, name):
                        st.success("Reported to hotspot map.")
                    else:
                        st.info("Already reported today.")

reports = store.all_reports()
if not reports.empty:
    st.subheader("Reported hotspots")
    st.map(reports)
