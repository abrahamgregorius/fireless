import pandas as pd
import numpy as np
import os

# 1. Buat struktur folder otomatis biar gak error
os.makedirs("data/processed", exist_ok=True)
os.makedirs("models", exist_ok=True)

print("📂 Folder 'data/processed' dan 'models' berhasil dibuat/dicek.")

# 2. Konfigurasi Data (Simulasi Riau)
np.random.seed(42)
n_samples = 2000  # Kita buat 2000 baris data

# Koordinat Riau (Sekitar Lat 0.5, Lon 101.5)
data = pd.DataFrame(
    {
        "latitude": np.random.uniform(-1.0, 2.2, n_samples),
        "longitude": np.random.uniform(100.0, 103.8, n_samples),
        "temperature": np.random.uniform(26, 38, n_samples),  # 26 - 38 Derajat
        "humidity": np.random.uniform(30, 95, n_samples),  # 30% - 95%
        "precipitation": np.random.choice(
            [0, 0, 5, 10, 25], n_samples
        ),  # Kebanyakan 0 (kering)
        "soil_moisture": np.random.uniform(
            0.1, 0.9, n_samples
        ),  # 0 (Kering) - 1 (Basah)
    }
)

# 3. Logika "Hukum Alam" Sederhana untuk Label Target
# Jika Panas > 33 DAN Lembab < 50 DAN Tidak Hujan = KEMUNGKINAN API TINGGI
conditions = (
    (data["temperature"] > 33)
    & (data["humidity"] < 55)
    & (data["precipitation"] == 0)
    & (data["soil_moisture"] < 0.4)
)

# Beri label 1 (Kebakaran) atau 0 (Aman)
# Kita tambah sedikit noise/randomness supaya AI belajar pola, bukan hapalan logika
data["is_fire"] = np.where(
    conditions,
    np.random.choice([0, 1], size=n_samples, p=[0.1, 0.9]),  # 90% chance fire
    np.random.choice([0, 1], size=n_samples, p=[0.95, 0.05]),
)  # 5% chance fire (anomaly)

# 4. Simpan ke CSV
output_path = "data/processed/data_riau_bersih.csv"
data.to_csv(output_path, index=False)

print(f"✅ Data CSV berhasil dibuat di: {output_path}")
print(data.head())
