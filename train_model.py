import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report

# 1. Load Data
try:
    df = pd.read_csv('data/processed/data_riau_bersih.csv')
    print("✅ Data ditemukan.")
except FileNotFoundError:
    print("❌ Error: Jalankan 'generate_data.py' dulu!")
    exit()

# 2. Pisahkan Fitur dan Target
X = df[['latitude', 'longitude', 'temperature', 'humidity', 'precipitation', 'soil_moisture']]
y = df['is_fire']

# 3. Split Data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 4. Training
print("⏳ Sedang melatih model Random Forest...")
model = RandomForestClassifier(n_estimators=100, class_weight='balanced', random_state=42)
model.fit(X_train, y_train)

# 5. Evaluasi Singkat
print("🎯 Akurasi Model:")
print(classification_report(y_test, model.predict(X_test)))

# 6. Simpan Model
model_path = 'models/model_riau_fire.pkl'
joblib.dump(model, model_path)
print(f"✅ Model berhasil disimpan di: {model_path}")