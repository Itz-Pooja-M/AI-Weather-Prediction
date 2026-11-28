AI-Based Weather Prediction System - Prototype
================================================

SETUP (Windows Git Bash)
1. Open this folder in VS Code.
2. Open Terminal > New Terminal. Git Bash is fine.
3. Run:
   python -m venv venv
   source venv/Scripts/activate
   python -m pip install -r requirements.txt
   python app.py
4. Open http://127.0.0.1:5000 in your browser.

If "python" is not recognised, try "py" in PowerShell or reinstall Python
with "Add python.exe to PATH" enabled, then restart VS Code.

FEATURES
- Live current weather and 7-day forecast via Open-Meteo.
- Prototype threshold alerts (not official warnings).
- CSV upload, statistics, correlations and simple outlier screening.
- Linear Regression, Decision Tree and Random Forest demonstration.
- Model metrics are hold-out metrics on the bundled SIMULATED teaching dataset.
  They are not real-world forecast accuracy claims.

CSV FORMAT
Required numeric columns: temperature, humidity, rainfall, wind_speed
Optional numeric column: pressure
A date column is optional.

IMPORTANT
- Internet is required for Open-Meteo and the Chart.js CDN.
- LSTM is intentionally not implemented in this rapid prototype.
- Weather forecasts from Open-Meteo and experimental ML outputs are separate.
- Do not use this prototype as an official source of severe-weather warnings.
