"""
AI-Powered Predictive Maintenance for IoT Devices
Backend: Flask + Scikit-learn (Random Forest)
Author: Razia
"""

from flask import Flask, jsonify, send_from_directory
from flask_cors import CORS
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
import random
import time
import os

app = Flask(__name__, static_folder='.')
CORS(app)

# ─────────────────────────────────────────────
# STEP 1: Generate Synthetic IoT Sensor Dataset
# ─────────────────────────────────────────────
def generate_dataset(n_samples=2000):
    np.random.seed(42)

    # Normal operating ranges
    temperature   = np.random.normal(65, 10, n_samples)     # °C
    vibration     = np.random.normal(0.5, 0.15, n_samples)  # mm/s
    pressure      = np.random.normal(100, 15, n_samples)    # PSI
    rpm           = np.random.normal(3000, 200, n_samples)  # rotations/min
    current       = np.random.normal(15, 3, n_samples)      # Amps
    humidity      = np.random.normal(50, 10, n_samples)     # %

    # Simulate failures: machines fail when sensors go out of range
    failure = (
        (temperature > 90) |
        (vibration > 0.85) |
        (pressure > 140) |
        (rpm < 2400) |
        (current > 22)
    ).astype(int)

    # Add some noise (real-world uncertainty)
    failure = np.where(np.random.random(n_samples) < 0.03, 1 - failure, failure)

    df = pd.DataFrame({
        'temperature': temperature,
        'vibration': vibration,
        'pressure': pressure,
        'rpm': rpm,
        'current': current,
        'humidity': humidity,
        'failure': failure
    })
    return df

# ─────────────────────────────────────────────
# STEP 2: Train the ML Model
# ─────────────────────────────────────────────
print("🔧 Generating IoT sensor dataset...")
df = generate_dataset()

features = ['temperature', 'vibration', 'pressure', 'rpm', 'current', 'humidity']
X = df[features]
y = df['failure']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

print("🤖 Training Random Forest model...")
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train_scaled, y_train)

y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"✅ Model trained! Accuracy: {accuracy:.2%}")

# ─────────────────────────────────────────────
# STEP 3: API Routes
# ─────────────────────────────────────────────

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/api/model-info')
def model_info():
    """Returns model accuracy and feature importances"""
    importances = model.feature_importances_
    feature_importance_dict = {
        feat: round(float(imp), 4)
        for feat, imp in zip(features, importances)
    }
    return jsonify({
        'accuracy': round(accuracy * 100, 2),
        'total_samples': len(df),
        'failure_rate': round(float(df['failure'].mean() * 100), 2),
        'feature_importance': feature_importance_dict,
        'model': 'Random Forest (100 trees)'
    })

@app.route('/api/live-data')
def live_data():
    """Simulates a live IoT sensor reading and predicts failure"""
    
    # Randomly simulate normal OR near-failure condition
    is_stressed = random.random() < 0.25  # 25% chance of stressed machine

    if is_stressed:
        temp       = round(random.uniform(82, 98), 2)
        vibration  = round(random.uniform(0.75, 1.1), 3)
        pressure   = round(random.uniform(130, 160), 2)
        rpm        = round(random.uniform(2200, 2600), 1)
        current    = round(random.uniform(20, 26), 2)
        humidity   = round(random.uniform(40, 80), 2)
    else:
        temp       = round(random.uniform(55, 78), 2)
        vibration  = round(random.uniform(0.3, 0.65), 3)
        pressure   = round(random.uniform(85, 120), 2)
        rpm        = round(random.uniform(2800, 3200), 1)
        current    = round(random.uniform(12, 19), 2)
        humidity   = round(random.uniform(40, 65), 2)

    sensor_data = np.array([[temp, vibration, pressure, rpm, current, humidity]])
    sensor_scaled = scaler.transform(sensor_data)

    prediction = int(model.predict(sensor_scaled)[0])
    probability = float(model.predict_proba(sensor_scaled)[0][1])

    # Determine health status
    if probability < 0.25:
        status = "HEALTHY"
        alert = None
    elif probability < 0.60:
        status = "WARNING"
        alert = "⚠️ Sensor readings approaching critical range. Schedule inspection."
    else:
        status = "CRITICAL"
        alert = "🚨 FAILURE PREDICTED! Immediate maintenance required."

    return jsonify({
        'timestamp': int(time.time() * 1000),
        'sensors': {
            'temperature': temp,
            'vibration': vibration,
            'pressure': pressure,
            'rpm': rpm,
            'current': current,
            'humidity': humidity
        },
        'prediction': prediction,
        'failure_probability': round(probability * 100, 2),
        'status': status,
        'alert': alert
    })

@app.route('/api/history')
def history():
    """Returns last 20 historical predictions (simulated)"""
    records = []
    for i in range(20):
        is_fail = random.random() < 0.2
        prob = round(random.uniform(0.65, 0.98), 2) if is_fail else round(random.uniform(0.02, 0.35), 2)
        records.append({
            'id': 20 - i,
            'time': f"{random.randint(1,12):02d}:{random.randint(0,59):02d}",
            'temperature': round(random.uniform(60, 95), 1),
            'vibration': round(random.uniform(0.3, 1.0), 3),
            'failure_probability': round(prob * 100, 1),
            'status': 'FAILURE' if is_fail else 'NORMAL'
        })
    return jsonify(records)

@app.route('/api/stats')
def stats():
    """Dashboard summary stats"""
    return jsonify({
        'machines_monitored': 12,
        'alerts_today': random.randint(2, 7),
        'uptime_percent': round(random.uniform(94, 99.5), 1),
        'predictions_made': random.randint(1400, 1600)
    })

# ─────────────────────────────────────────────
if __name__ == '__main__':
    print("\n🚀 Server running at: http://localhost:5000")
    print("📊 Open your browser → http://localhost:5000\n")
    app.run(debug=True, port=5000)
