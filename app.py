import streamlit as st
import pandas as pd
import numpy as np
import joblib
import pydeck as pdk

# --- CONFIG ---
st.set_page_config(layout="wide", page_title="Riau Fire Monitor", page_icon="🔥")


# --- LOAD MODEL ---
@st.cache_resource
def load_model():
    try:
        return joblib.load("models/model_riau_fire.pkl")
    except:
        return None


model = load_model()

# --- SIDEBAR (INPUT) ---
st.sidebar.title("🎛️ Panel Simulasi")
st.sidebar.info("Atur kondisi cuaca untuk memprediksi risiko kebakaran besok.")

# Input User
temp = st.sidebar.slider("🌡️ Suhu (°C)", 26, 40, 34)
humid = st.sidebar.slider("💧 Kelembapan (%)", 20, 95, 45)
precip = st.sidebar.selectbox(
    "🌧️ Curah Hujan",
    options=[0, 5, 10, 25],
    format_func=lambda x: "0mm (Kering)" if x == 0 else f"{x}mm",
)
soil = st.sidebar.slider("🌱 Kelembapan Tanah (0=Kering, 1=Basah)", 0.0, 1.0, 0.2)

# --- MAIN PAGE ---
st.title("🔥 Sistem Peringatan Dini Kebakaran Hutan Riau")
st.markdown(
    "Dashboard ini menggunakan **Artificial Intelligence** untuk memprediksi titik api berdasarkan data satelit dan cuaca."
)

if model is None:
    st.error(
        "⚠️ Model belum ditemukan! Jalankan `python train_model.py` terlebih dahulu."
    )
    st.stop()

# --- GENERATE GRID PETA (Titik Pemantauan) ---
# Kita buat 500 titik simulasi yang tersebar di koordinat Riau
np.random.seed(123)
lat_riau = np.random.uniform(-1.0, 2.2, 500)
lon_riau = np.random.uniform(100.0, 103.8, 500)

# Buat DataFrame untuk diprediksi
input_data = pd.DataFrame(
    {
        "latitude": lat_riau,
        "longitude": lon_riau,
        "temperature": temp
        + np.random.normal(0, 0.5, 500),  # Sedikit variasi per lokasi
        "humidity": humid + np.random.normal(0, 2, 500),
        "precipitation": precip,
        "soil_moisture": soil,
    }
)

# --- PREDIKSI AI ---
# 0 = Aman, 1 = Bahaya
predictions = model.predict(input_data)
probs = model.predict_proba(input_data)[:, 1]  # Ambil probabilitas kebakaran

# Gabungkan hasil
input_data["is_fire"] = predictions
input_data["risk_score"] = probs

# Pisahkan data untuk visualisasi
danger_points = input_data[input_data["is_fire"] == 1]
safe_points = input_data[input_data["is_fire"] == 0]

# --- METRICS ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Area Pantau", "500 Titik")
col2.metric("Suhu Rata-rata", f"{temp} °C")
col3.metric("Titik Waspada (High Risk)", f"{len(danger_points)}", delta_color="inverse")
col4.metric("Probabilitas Tertinggi", f"{probs.max()*100:.1f}%")

# --- VISUALISASI PETA (PYDECK) ---
view_state = pdk.ViewState(latitude=0.5, longitude=101.8, zoom=7, pitch=0)

# Layer Bahaya (Merah & Berdenyut)
layer_danger = pdk.Layer(
    "ScatterplotLayer",
    data=danger_points,
    get_position="[longitude, latitude]",
    get_color="[255, 0, 0, 200]",
    get_radius=5000,
    pickable=True,
    auto_highlight=True,
)

# Layer Aman (Hijau Transparan)
layer_safe = pdk.Layer(
    "ScatterplotLayer",
    data=safe_points,
    get_position="[longitude, latitude]",
    get_color="[0, 255, 0, 50]",
    get_radius=2000,
    pickable=True,
)

r = pdk.Deck(
    layers=[layer_safe, layer_danger],
    initial_view_state=view_state,
    tooltip={
        "text": "Koordinat: {latitude:.2f}, {longitude:.2f}\nRisiko: {risk_score}"
    },
)

st.pydeck_chart(r)

if len(danger_points) > 0:
    st.warning(
        f"⚠️ Terdeteksi {len(danger_points)} titik panas potensial dengan parameter cuaca ini!"
    )
else:
    st.success("✅ Tidak ada risiko kebakaran signifikan terdeteksi.")
