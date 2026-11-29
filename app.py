import logging
import math
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

from flask import Flask, jsonify, render_template, request

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("AtmosIQ")

BASE_DIR = Path(__file__).resolve().parent
DATASET_PATH = BASE_DIR / "datasets" / "sample_weather.csv"

HTTP_TIMEOUT = (5, 12)

weather_cache = {}
CACHE_SECONDS = 300


# ============================================================
# 2. COMMON HELPERS
# ============================================================

def json_error(message, status_code):
    return jsonify({"error": str(message)}), status_code


def safe_number(value, default=0.0):
    try:
        number = float(value)
        return number if math.isfinite(number) else default
    except (TypeError, ValueError):
        return default


def finite_metric(value, digits=2):
    number = safe_number(value)
    return round(number, digits)


def load_dataset():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            "datasets/sample_weather.csv was not found."
        )
    return pd.read_csv(DATASET_PATH)


def normalize_weather_columns(frame):
    aliases = {
        "temperature": [
            "temperature", "temp", "temperature_c", "temp_c"
        ],
        "humidity": [
            "humidity", "relative_humidity"
        ],
        "rainfall": [
            "rainfall", "rain", "precipitation"
        ],
        "wind_speed": [
            "wind_speed", "windspeed", "wind"
        ],
        "pressure": [
            "pressure", "atmospheric_pressure", "surface_pressure"
        ],
    }

    normalized = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in frame.columns
    }

    rename_map = {}

    for standard_name, choices in aliases.items():
        for choice in choices:
            if choice in normalized:
                original = normalized[choice]
                if original != standard_name:
                    rename_map[original] = standard_name
                break

    return frame.rename(columns=rename_map)


def weather_code_to_wmo(code):
    mapping = {
        1000: 0,
        1003: 2,
        1006: 3,
        1009: 3,
        1030: 45,
        1135: 45,
        1147: 45,
        1063: 51,
        1150: 51,
        1153: 51,
        1168: 51,
        1171: 51,
        1069: 66,
        1204: 66,
        1207: 66,
        1249: 66,
        1252: 66,
        1066: 71,
        1114: 71,
        1117: 71,
        1210: 71,
        1213: 71,
        1216: 71,
        1219: 71,
        1222: 71,
        1225: 71,
        1255: 71,
        1258: 71,
        1237: 77,
        1261: 77,
        1264: 77,
        1180: 61,
        1183: 61,
        1186: 61,
        1189: 61,
        1192: 61,
        1195: 61,
        1198: 61,
        1201: 61,
        1240: 61,
        1243: 61,
        1246: 61,
        1087: 95,
        1273: 95,
        1276: 95,
        1279: 95,
        1282: 95,
    }

    return mapping.get(int(code), 3)


# ============================================================
# 3. HOME PAGE
# ============================================================

@app.route("/")
def home():
    return render_template("index.html")


# ============================================================
# 4. HEALTH CHECK
# ============================================================

@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "service": "AtmosIQ",
        "status": "ok"
    }), 200


# ============================================================
# 5. LIVE WEATHER FORECAST - WEATHERAPI
# ============================================================

@app.route("/api/weather", methods=["GET"])
def weather():

    city = request.args.get("city", "", type=str).strip()

    if not city:
        return json_error("Please enter a city name.", 400)

    api_key = os.getenv("WEATHERAPI_KEY")

    if not api_key:
        logger.error("WEATHERAPI_KEY is not configured.")
        return json_error(
            "Weather API key is not configured in Render.",
            500
        )

    cache_key = city.casefold()
    cached = weather_cache.get(cache_key)

    if cached and time.monotonic() - cached["time"] < CACHE_SECONDS:
        return jsonify(cached["data"]), 200

    try:
        response = requests.get(
            "https://api.weatherapi.com/v1/forecast.json",
            params={
                "key": api_key,
                "q": f"{city}, India" if city.casefold() in {
    "delhi", "new delhi", "mumbai", "bengaluru",
    "bangalore", "chennai", "hyderabad", "kolkata",
    "pune", "jaipur", "lucknow", "ahmedabad"
} else city,
                "days": 3,
                "aqi": "no",
                "alerts": "no",
            },
            timeout=HTTP_TIMEOUT,
        )

        try:
            data = response.json()
        except ValueError:
            logger.error("WeatherAPI returned invalid JSON.")
            return json_error(
                "Invalid response from the weather provider.",
                502
            )

        if response.status_code == 429:
            logger.warning("WeatherAPI rate limit reached.")
            return json_error(
                "Weather provider rate limit reached. Please try later.",
                503
            )

        api_error = data.get("error")

        if api_error:
            error_code = api_error.get("code")
            error_message = api_error.get(
                "message", "Weather provider request failed."
            )

            logger.error(
                "WeatherAPI error code %s: %s",
                error_code,
                error_message
            )

            if error_code == 2006:
                return json_error(
                    "Weather API key is invalid. Check the Render environment variable.",
                    502
                )

            if error_code == 2007:
                return json_error(
                    "Weather API monthly request quota has been exceeded.",
                    503
                )

            if error_code == 1006:
                return json_error(
                    "City not found. Please check the spelling.",
                    404
                )

            return json_error(error_message, 502)

        if response.status_code >= 400:
            logger.error(
                "WeatherAPI HTTP status: %s",
                response.status_code
            )
            return json_error(
                "Weather provider is temporarily unavailable.",
                502
            )

        location = data["location"]
        current_data = data["current"]
        forecast_days = data["forecast"]["forecastday"]

        condition = current_data.get("condition", {})

        current = {
            "temperature_2m": safe_number(
                current_data.get("temp_c")
            ),
            "relative_humidity_2m": safe_number(
                current_data.get("humidity")
            ),
            "apparent_temperature": safe_number(
                current_data.get("feelslike_c")
            ),
            "is_day": current_data.get("is_day", 1),
            "precipitation": safe_number(
                current_data.get("precip_mm")
            ),
            "rain": safe_number(current_data.get("precip_mm")),
            "showers": 0,
            "weather_code": weather_code_to_wmo(
                condition.get("code", 1006)
            ),
            "wind_speed_10m": safe_number(
                current_data.get("wind_kph")
            ),
            "surface_pressure": safe_number(
                current_data.get("pressure_mb")
            ),
        }

        daily = {
            "time": [],
            "weather_code": [],
            "temperature_2m_max": [],
            "temperature_2m_min": [],
            "precipitation_probability_max": [],
            "precipitation_sum": [],
            "wind_speed_10m_max": [],
        }

        for item in forecast_days:
            day = item.get("day", {})
            day_condition = day.get("condition", {})

            daily["time"].append(item.get("date"))

            daily["weather_code"].append(
                weather_code_to_wmo(
                    day_condition.get("code", 1006)
                )
            )

            daily["temperature_2m_max"].append(
                safe_number(day.get("maxtemp_c"))
            )

            daily["temperature_2m_min"].append(
                safe_number(day.get("mintemp_c"))
            )

            daily["precipitation_probability_max"].append(
                safe_number(day.get("daily_chance_of_rain"))
            )

            daily["precipitation_sum"].append(
                safe_number(day.get("totalprecip_mm"))
            )

            daily["wind_speed_10m_max"].append(
                safe_number(day.get("maxwind_kph"))
            )

        alerts = []

        temperature = current["temperature_2m"]
        wind_speed = current["wind_speed_10m"]

        if temperature >= 38:
            alerts.append({
                "level": "warning",
                "title": "High temperature",
                "message": (
                    "Current temperature is unusually high. "
                    "Stay hydrated and check local advisories."
                )
            })

        if wind_speed >= 50:
            alerts.append({
                "level": "warning",
                "title": "Strong wind",
                "message": (
                    "Strong winds detected. "
                    "Check official local weather advisories."
                )
            })

        rain_probabilities = (
            daily["precipitation_probability_max"] or [0]
        )

        if max(rain_probabilities) >= 70:
            alerts.append({
                "level": "info",
                "title": "Rain likely",
                "message": (
                    "A high daily precipitation probability "
                    "is forecast during the next three days."
                )
            })

        if not alerts:
            alerts.append({
                "level": "good",
                "title": "No threshold alert",
                "message": (
                    "No prototype alert thresholds were triggered. "
                    "This is not an official safety assessment."
                )
            })

        result = {
            "location": {
                "name": location.get("name", city),
                "admin": location.get("region", ""),
                "country": location.get("country", ""),
                "timezone": location.get("tz_id", ""),
            },
            "current": current,
            "daily": daily,
            "alerts": alerts,
            "source": "WeatherAPI live forecast API",
            "note": (
                "Live weather data is provided by WeatherAPI. "
                "Machine-learning outputs are experimental."
            ),
        }

        weather_cache[cache_key] = {
            "time": time.monotonic(),
            "data": result,
        }

        return jsonify(result), 200

    except requests.Timeout:
        logger.warning("WeatherAPI request timed out for %s.", city)
        return json_error(
            "Weather service timed out. Please try again.",
            504
        )

    except requests.RequestException:
        logger.exception("WeatherAPI connection failed.")
        return json_error(
            "Could not connect to the weather service.",
            502
        )

    except (KeyError, TypeError, ValueError):
        logger.exception("Unexpected WeatherAPI response.")
        return json_error(
            "Unexpected weather data received.",
            502
        )

    except Exception:
        logger.exception("Unexpected weather endpoint error.")
        return json_error(
            "An unexpected error occurred while loading weather.",
            500
        )


# ============================================================
# 6. DATA ANALYSIS
# ============================================================

@app.route("/api/analysis", methods=["GET", "POST"])
def analysis():

    try:
        if request.method == "POST":

            uploaded_file = request.files.get("file")

            if uploaded_file is None or not uploaded_file.filename:
                return json_error("Choose a CSV file first.", 400)

            if not uploaded_file.filename.lower().endswith(".csv"):
                return json_error("Please upload a .csv file.", 400)

            frame = pd.read_csv(uploaded_file)
            source = "User-uploaded CSV"

        else:
            frame = load_dataset()
            source = "Bundled sample dataset (SIMULATED)"

        if frame.empty:
            return json_error(
                "The CSV file does not contain any data rows.",
                400
            )

        frame = normalize_weather_columns(frame)

        required = [
            "temperature",
            "humidity",
            "rainfall",
            "wind_speed",
        ]

        missing = [
            column for column in required
            if column not in frame.columns
        ]

        if missing:
            return json_error(
                "CSV is missing required columns: "
                + ", ".join(missing),
                400
            )

        numeric_columns = required.copy()

        if "pressure" in frame.columns:
            numeric_columns.append("pressure")

        for column in numeric_columns:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce"
            )

        frame = frame.replace(
            [np.inf, -np.inf],
            np.nan
        )

        frame = frame.dropna(subset=required)

        if len(frame) < 3:
            return json_error(
                "Please provide at least 3 valid data rows.",
                400
            )

        stats = {}

        for column in numeric_columns:
            values = frame[column].dropna()

            if not values.empty:
                stats[column] = {
                    "mean": finite_metric(values.mean()),
                    "min": finite_metric(values.min()),
                    "max": finite_metric(values.max()),
                }

        correlation = (
            frame[numeric_columns]
            .corr()
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .round(2)
            .to_dict()
        )

        anomalies = []

        for column in numeric_columns:
            values = frame[column].dropna()

            if len(values) < 2:
                continue

            deviation = values.std()

            if pd.notna(deviation) and deviation > 0:
                z_scores = (
                    (values - values.mean()) / deviation
                ).abs()

                count = int((z_scores > 2).sum())

                if count:
                    anomalies.append({
                        "parameter": column.replace(
                            "_", " "
                        ).title(),
                        "count": count,
                    })

        preview = (
            frame.head(8)
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )

        return jsonify({
            "source": source,
            "rows": int(len(frame)),
            "stats": stats,
            "correlation": correlation,
            "anomalies": anomalies,
            "columns": list(stats.keys()),
            "preview": preview.round(2).to_dict(
                orient="records"
            ),
        }), 200

    except FileNotFoundError as exc:
        logger.exception("Sample dataset missing.")
        return json_error(str(exc), 500)

    except pd.errors.EmptyDataError:
        return json_error("The uploaded CSV file is empty.", 400)

    except pd.errors.ParserError:
        return json_error(
            "The CSV file could not be read. Check its format.",
            400
        )

    except Exception:
        logger.exception("Data analysis failed.")
        return json_error(
            "Could not analyse this file. Check the CSV and try again.",
            400
        )


# ============================================================
# 7. MACHINE LEARNING MODELS
# ============================================================

@app.route("/api/models", methods=["GET"])
def models():

    try:
        frame = load_dataset()

        features = [
            "humidity",
            "rainfall",
            "wind_speed",
            "pressure",
            "month",
        ]

        target_columns = features + ["temperature"]

        missing = [
            column for column in target_columns
            if column not in frame.columns
        ]

        if missing:
            return json_error(
                "Sample dataset is missing columns: "
                + ", ".join(missing),
                500
            )

        for column in target_columns:
            frame[column] = pd.to_numeric(
                frame[column],
                errors="coerce"
            )

        frame = frame.replace(
            [np.inf, -np.inf],
            np.nan
        )

        frame = frame.dropna(subset=target_columns)

        if len(frame) < 12:
            return json_error(
                "At least 12 valid sample rows are needed.",
                500
            )

        X = frame[features]
        temperature_target = frame["temperature"]
        rainfall_target = frame["rainfall"]

        temperature_classes = np.select(
            [
                temperature_target < 18,
                temperature_target < 28,
            ],
            [
                "Cool",
                "Mild",
            ],
            default="Warm",
        )

        class_target = pd.Series(
            temperature_classes,
            index=frame.index
        )

        # Linear Regression

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            temperature_target,
            test_size=0.25,
            random_state=42,
        )

        linear_model = LinearRegression()
        linear_model.fit(X_train, y_train)

        temperature_predictions = linear_model.predict(X_test)

        # Decision Tree

        Xc_train, Xc_test, yc_train, yc_test = train_test_split(
            X,
            class_target,
            test_size=0.25,
            random_state=42,
        )

        tree_model = DecisionTreeClassifier(
            max_depth=5,
            random_state=42,
        )

        tree_model.fit(Xc_train, yc_train)
        class_predictions = tree_model.predict(Xc_test)

        # Random Forest

        Xr_train, Xr_test, yr_train, yr_test = train_test_split(
            X,
            rainfall_target,
            test_size=0.25,
            random_state=42,
        )

        forest_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1,
        )

        forest_model.fit(Xr_train, yr_train)

        rainfall_predictions = np.maximum(
            0,
            forest_model.predict(Xr_test)
        )

        # Evaluation metrics

        temperature_rmse = math.sqrt(
            mean_squared_error(
                y_test,
                temperature_predictions
            )
        )

        rainfall_rmse = math.sqrt(
            mean_squared_error(
                yr_test,
                rainfall_predictions
            )
        )

        temperature_r2 = (
            r2_score(y_test, temperature_predictions)
            if len(y_test) > 1 else 0
        )

        rainfall_r2 = (
            r2_score(yr_test, rainfall_predictions)
            if len(yr_test) > 1 else 0
        )

        latest_row = X.iloc[[-1]]

        predicted_temperature = float(
            linear_model.predict(latest_row)[0]
        )

        predicted_rainfall = max(
            0.0,
            float(forest_model.predict(latest_row)[0])
        )

        return jsonify({
            "training_source": (
                "Bundled simulated teaching dataset"
            ),
            "rows": int(len(frame)),
            "models": [
                {
                    "name": "Linear Regression",
                    "task": "Experimental temperature prediction",
                    "prediction": (
                        f"{predicted_temperature:.1f} °C"
                    ),
                    "metrics": {
                        "MAE": finite_metric(
                            mean_absolute_error(
                                y_test,
                                temperature_predictions
                            )
                        ),
                        "RMSE": finite_metric(temperature_rmse),
                        "R²": finite_metric(temperature_r2, 3),
                    },
                },
                {
                    "name": "Decision Tree",
                    "task": "Weather-temperature class demonstration",
                    "prediction": str(
                        tree_model.predict(latest_row)[0]
                    ),
                    "metrics": {
                        "Accuracy": finite_metric(
                            accuracy_score(
                                yc_test,
                                class_predictions
                            ),
                            3
                        ),
                        "Precision": finite_metric(
                            precision_score(
                                yc_test,
                                class_predictions,
                                average="weighted",
                                zero_division=0
                            ),
                            3
                        ),
                        "Recall": finite_metric(
                            recall_score(
                                yc_test,
                                class_predictions,
                                average="weighted",
                                zero_division=0
                            ),
                            3
                        ),
                        "F1-score": finite_metric(
                            f1_score(
                                yc_test,
                                class_predictions,
                                average="weighted",
                                zero_division=0
                            ),
                            3
                        ),
                    },
                },
                {
                    "name": "Random Forest",
                    "task": "Experimental rainfall prediction",
                    "prediction": (
                        f"{predicted_rainfall:.2f} mm"
                    ),
                    "metrics": {
                        "MAE": finite_metric(
                            mean_absolute_error(
                                yr_test,
                                rainfall_predictions
                            )
                        ),
                        "RMSE": finite_metric(rainfall_rmse),
                        "R²": finite_metric(rainfall_r2, 3),
                    },
                },
            ],
            "note": (
                "Metrics are hold-out results on simulated teaching "
                "data, not evidence of real-world forecast accuracy."
            ),
        }), 200

    except FileNotFoundError as exc:
        logger.exception("Sample dataset missing.")
        return json_error(str(exc), 500)

    except Exception:
        logger.exception("Model training failed.")
        return json_error(
            "Model training failed. Check the sample dataset.",
            500
        )


# ============================================================
# 8. API ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(error):
    if request.path.startswith("/api/"):
        return json_error("API endpoint not found.", 404)
    return error


@app.errorhandler(413)
def request_too_large(error):
    if request.path.startswith("/api/"):
        return json_error(
            "Uploaded file is too large. Maximum size is 10 MB.",
            413
        )
    return "File too large", 413


@app.errorhandler(500)
def internal_server_error(error):
    logger.exception("Unhandled Flask server error: %s", error)

    if request.path.startswith("/api/"):
        return json_error(
            "An internal server error occurred. Please try again.",
            500
        )

    return "Internal server error", 500


# ============================================================
# 9. LOCAL DEVELOPMENT
# ============================================================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )
