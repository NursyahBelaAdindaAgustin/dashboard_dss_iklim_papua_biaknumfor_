import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Judul Dashboard
st.title("🌦️ Prediksi Iklim di Wilayah Indonesia dengan Machine Learning")
st.write("Model otomatis menggunakan file internal tanpa perlu upload file.")

# ====================================
# 0. BACA DATA & HANDLE DUPLIKAT
# ====================================
# Langsung ambil file tanpa uploader
DATA_PATH = "Papua Biaknumfor.xlsx"

df = pd.read_excel(DATA_PATH, sheet_name='Data Harian - Table')

# jika ada kolom duplikat seperti kecepatan_angin
df = df.loc[:, ~df.columns.duplicated()]

# mapping kecepatan_angin → FF_X
if "kecepatan_angin" in df.columns:
    df = df.rename(columns={"kecepatan_angin": "FF_X"})

# tanggal & time features
df['Tanggal'] = pd.to_datetime(df['Tanggal'], dayfirst=True)
df['Tahun'] = df['Tanggal'].dt.year
df['Bulan'] = df['Tanggal'].dt.month

# ====================================
# 1. LIST VARIABEL YANG DIPAKAI
# ====================================
possible_vars = [
    "Tn", "Tx", "Tavg", "kelembaban",
    "curah_hujan", "matahari",
    "FF_X", "DDD_X"
]

available_vars = [v for v in possible_vars if v in df.columns]

# label akademis
akademis_label = {
    "Tn": "Suhu Minimum (°C)",
    "Tx": "Suhu Maksimum (°C)",
    "Tavg": "Rata-Rata Suhu (°C)",
    "kelembaban": "Kelembaban Udara (%)",
    "curah_hujan": "Curah Hujan (mm)",
    "matahari": "Durasi Matahari (jam)",
    "FF_X": "Kecepatan Angin (m/s)",
    "DDD_X": "Arah Angin (°)"
}

# ====================================
# 2. PILIH TARGET UNTUK DIPREDIKSI
# ====================================
st.subheader("🎯 Pilih Variabel yang Ingin Diprediksi")
target = st.selectbox("Target Prediksi:", available_vars)

# ====================================
# 3. PREPROCESSING
# ====================================
df_model = df[['Tahun', 'Bulan'] + available_vars].dropna()

X = df_model.drop(columns=[target])
y = df_model[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ====================================
# 4. TRAIN MODEL
# ====================================
model = RandomForestRegressor(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ====================================
# 5. EVALUASI
# ====================================
y_pred = model.predict(X_test)
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("📊 Evaluasi Model")
st.write(f"**MSE:** {mse:.4f}")
st.write(f"**R² Score:** {r2:.4f}")

# ====================================
# 6. VISUALISASI HASIL
# ====================================
st.subheader("📈 Perbandingan Nilai Asli vs Prediksi")

vis_df = pd.DataFrame({
    "Asli": y_test.values,
    "Prediksi": y_pred
})

fig = px.scatter(vis_df, x="Asli", y="Prediksi",
                 title="Asli vs Prediksi",
                 trendline="ols")
st.plotly_chart(fig)

# ====================================
# 7. PREDIKSI 10–50 TAHUN
# ====================================
st.subheader("🧭 Prediksi 10–50 Tahun ke Depan")

future_years = st.slider("Berapa tahun ke depan?", 10, 50, 20)

last_year = df['Tahun'].max()
future_data = []

for year in range(last_year + 1, last_year + future_years + 1):
    for month in range(1, 13):
        row = {"Tahun": year, "Bulan": month}
        for v in available_vars:
            if v != target:
                row[v] = df[v].mean()  # asumsi nilai rata-rata
        future_data.append(row)

future_df = pd.DataFrame(future_data)
future_df['Prediksi'] = model.predict(future_df[X.columns])

fig2 = px.line(future_df, x="Tahun", y="Prediksi",
               color="Bulan",
               title=f"Prediksi {akademis_label[target]} {future_years} Tahun Mendatang")
st.plotly_chart(fig2)

st.success("Model berhasil dijalankan tanpa upload file! 🎉")
