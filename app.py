from flask import Flask, render_template, request, jsonify
import requests
import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

app = Flask(__name__)
BASE = Path(__file__).resolve().parent
DATASET = BASE / "datasets" / "sample_weather.csv"

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/weather")
def weather():
    city = request.args.get("city", "").strip()
    if not city:
        return jsonify({"error": "Please enter a city name."}), 400
    try:
        geo = requests.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={"name": city, "count": 1, "language": "en", "format": "json"},
            timeout=12
        )
        geo.raise_for_status()
        places = geo.json().get("results", [])
        if not places:
            return jsonify({"error": f"No location found for '{city}'."}), 404
        place = places[0]
        lat, lon = place["latitude"], place["longitude"]
        forecast = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "current": "temperature_2m,relative_humidity_2m,apparent_temperature,"
                           "is_day,precipitation,rain,showers,weather_code,wind_speed_10m,"
                           "surface_pressure",
                "daily": "weather_code,temperature_2m_max,temperature_2m_min,"
                         "precipitation_probability_max,precipitation_sum,wind_speed_10m_max",
                "timezone": "auto", "forecast_days": 7
            },
            timeout=15
        )
        forecast.raise_for_status()
        data = forecast.json()
        current = data.get("current", {})
        daily = data.get("daily", {})
        alerts = []
        if current.get("temperature_2m", 0) >= 38:
            alerts.append({"level": "warning", "title": "High temperature", "message": "Current temperature is unusually high. Stay hydrated and check local advisories."})
        if current.get("wind_speed_10m", 0) >= 50:
            alerts.append({"level": "warning", "title": "Strong wind", "message": "Strong winds detected. Check official local weather advisories."})
        if max(daily.get("precipitation_probability_max", [0]) or [0]) >= 70:
            alerts.append({"level": "info", "title": "Rain likely", "message": "A high daily precipitation probability is forecast during the next seven days."})
        if not alerts:
            alerts.append({"level": "good", "title": "No threshold alert", "message": "No prototype alert thresholds were triggered. This is not an official safety assessment."})
        return jsonify({
            "location": {
                "name": place.get("name"), "admin": place.get("admin1", ""),
                "country": place.get("country", ""), "timezone": data.get("timezone", "")
            },
            "current": current, "daily": daily, "alerts": alerts,
            "source": "Open-Meteo live forecast API",
            "note": "Weather API forecast is separate from experimental machine-learning outputs."
        })
    except requests.RequestException as exc:
        return jsonify({"error": "Could not reach the weather service. Check your internet connection and try again."}), 502
    except (KeyError, ValueError, TypeError):
        return jsonify({"error": "The weather service returned an unexpected response. Please try another city."}), 502

def load_dataset():
    df = pd.read_csv(DATASET)
    return df

@app.route("/api/analysis", methods=["GET", "POST"])
def analysis():
    try:
        if request.method == "POST":
            if "file" not in request.files or request.files["file"].filename == "":
                return jsonify({"error": "Choose a CSV file first."}), 400
            df = pd.read_csv(request.files["file"])
            source = "User-uploaded CSV"
        else:
            df = load_dataset()
            source = "Bundled sample dataset (SIMULATED)"
        aliases = {
            "temperature": ["temperature", "temp", "temperature_c", "temp_c"],
            "humidity": ["humidity", "relative_humidity"],
            "rainfall": ["rainfall", "rain", "precipitation"],
            "wind_speed": ["wind_speed", "windspeed", "wind"],
            "pressure": ["pressure", "atmospheric_pressure", "surface_pressure"]
        }
        lower_map = {c.lower().strip(): c for c in df.columns}
        rename = {}
        for standard, choices in aliases.items():
            for choice in choices:
                if choice in lower_map:
                    rename[lower_map[choice]] = standard
                    break
        df = df.rename(columns=rename)
        required = ["temperature", "humidity", "rainfall", "wind_speed"]
        missing = [c for c in required if c not in df.columns]
        if missing:
            return jsonify({"error": "CSV is missing required columns: " + ", ".join(missing) +
                            ". Expected temperature, humidity, rainfall, wind_speed; pressure is optional."}), 400
        for col in required + (["pressure"] if "pressure" in df.columns else []):
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.dropna(subset=required)
        if len(df) < 3:
            return jsonify({"error": "Please provide at least 3 valid data rows."}), 400
        stats = {}
        for col in required + (["pressure"] if "pressure" in df.columns else []):
            stats[col] = {
                "mean": round(float(df[col].mean()), 2),
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2)
            }
        corr = df[[c for c in required + ["pressure"] if c in df.columns]].corr().round(2).fillna(0).to_dict()
        anomalies = []
        for col in ["temperature", "humidity", "rainfall", "wind_speed", "pressure"]:
            if col not in df.columns: 
                continue
            sd = df[col].std()
            if pd.notna(sd) and sd > 0:
                z = ((df[col] - df[col].mean()) / sd).abs()
                count = int((z > 2).sum())
                if count:
                    anomalies.append({"parameter": col.replace("_", " ").title(), "count": count})
        return jsonify({
            "source": source, "rows": int(len(df)), "stats": stats,
            "correlation": corr, "anomalies": anomalies,
            "columns": list(stats.keys()),
            "preview": df.head(8).round(2).to_dict(orient="records")
        })
    except Exception as exc:
        return jsonify({"error": f"Could not analyse this file: {str(exc)}"}), 400

@app.route("/api/models", methods=["GET"])
def models():
    try:
        df = load_dataset().dropna()
        features = ["humidity", "rainfall", "wind_speed", "pressure", "month"]
        X = df[features]
        temp_y = df["temperature"]
        rain_y = df["rainfall"]
        # Classification labels are derived from the sample dataset's weather fields.
        class_y = pd.cut(df["temperature"], bins=[-100, 18, 28, 100],
                         labels=["Cool", "Mild", "Warm"], include_lowest=True).astype(str)
        X_train, X_test, yt_train, yt_test = train_test_split(X, temp_y, test_size=0.25, random_state=42)
        lr = LinearRegression().fit(X_train, yt_train)
        temp_pred = lr.predict(X_test)
        Xc_train, Xc_test, yc_train, yc_test = train_test_split(X, class_y, test_size=0.25, random_state=42)
        tree = DecisionTreeClassifier(max_depth=5, random_state=42).fit(Xc_train, yc_train)
        class_pred = tree.predict(Xc_test)
        Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, rain_y, test_size=0.25, random_state=42)
        forest = RandomForestRegressor(n_estimators=100, random_state=42).fit(Xr_train, yr_train)
        rain_pred = np.maximum(0, forest.predict(Xr_test))
        rmse_temp = math.sqrt(mean_squared_error(yt_test, temp_pred))
        rmse_rain = math.sqrt(mean_squared_error(yr_test, rain_pred))
        # Demonstration input is the latest sample row; outputs are model estimates, not official forecasts.
        latest = X.iloc[[-1]]
        return jsonify({
            "training_source": "Bundled simulated teaching dataset",
            "rows": int(len(df)),
            "models": [
                {"name": "Linear Regression", "task": "Experimental temperature prediction",
                 "prediction": round(float(lr.predict(latest)[0]), 1) + " °C" if False else f'{lr.predict(latest)[0]:.1f} °C',
                 "metrics": {"MAE": round(float(mean_absolute_error(yt_test, temp_pred)), 2),
                             "RMSE": round(float(rmse_temp), 2), "R²": round(float(r2_score(yt_test, temp_pred)), 3)}},
                {"name": "Decision Tree", "task": "Weather-temperature class demonstration",
                 "prediction": str(tree.predict(latest)[0]),
                 "metrics": {"Accuracy": round(float(accuracy_score(yc_test, class_pred)), 3),
                             "Precision": round(float(precision_score(yc_test, class_pred, average="weighted", zero_division=0)), 3),
                             "Recall": round(float(recall_score(yc_test, class_pred, average="weighted", zero_division=0)), 3),
                             "F1-score": round(float(f1_score(yc_test, class_pred, average="weighted", zero_division=0)), 3)}},
                {"name": "Random Forest", "task": "Experimental rainfall prediction",
                 "prediction": f'{float(forest.predict(latest)[0]):.2f} mm',
                 "metrics": {"MAE": round(float(mean_absolute_error(yr_test, rain_pred)), 2),
                             "RMSE": round(float(rmse_rain), 2), "R²": round(float(r2_score(yr_test, rain_pred)), 3)}}
            ],
            "note": "Metrics are hold-out results on simulated teaching data, not evidence of real-world forecast accuracy."
        })
    except Exception as exc:
        return jsonify({"error": f"Model training failed: {str(exc)}"}), 500

if __name__ == "__main__":
    app.run(debug=True, port=5000)
