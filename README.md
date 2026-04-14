# 🔧 AI-Powered Predictive Maintenance for IoT Devices

A full-stack AI system that simulates real-time IoT sensor data, predicts machine failures using a Random Forest ML model, and displays everything on a live dashboard.

## ⚡ Run in 3 Steps

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start the backend
python app.py

# 3. Open browser
# → http://localhost:5000
```

## 🛠️ Tech Stack

| Layer    | Technology                        |
|----------|-----------------------------------|
| Backend  | Python, Flask                     |
| ML Model | Scikit-learn (Random Forest)      |
| Data     | Synthetic IoT sensor data (NumPy) |
| Frontend | HTML, CSS, JavaScript, Chart.js   |

## 📡 Sensors Monitored
- Temperature (°C)
- Vibration (mm/s)
- Pressure (PSI)
- RPM
- Current (Amperes)
- Humidity (%)

## 🤖 How It Works
1. Synthetic sensor dataset is generated (2000 samples)
2. Random Forest model is trained to predict failure
3. Live sensor readings are simulated every refresh
4. Model predicts failure probability in real-time
5. Dashboard shows alerts, trends, and feature importance

## 📁 Files
```
predictive-maintenance/
├── app.py           ← Flask backend + ML model
├── index.html       ← Frontend dashboard
├── requirements.txt ← Python dependencies
└── README.md        ← This file
```

## 🎯 Project Purpose
Built as a portfolio project to showcase:
- Full-stack development (Python + HTML/JS)
- Machine Learning (classification, feature engineering)
- IoT simulation and real-time data visualization
- REST API design


