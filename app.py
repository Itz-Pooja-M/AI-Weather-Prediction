
import logging
import math
import os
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

# No automatic retries. This prevents long Retry-After sleeps
# that can cause Gunicorn worker timeouts on Render.
http = requests.Session()
http.headers.update({
    "User-Agent": "AtmosIQ-Weather-Prototype/1.0"
})

# Connection timeout: 4 seconds
# Response timeout: 8 seconds
HTTP_TIMEOUT = (4, 8)


# ============================================================
# 2. COMMON HELPER FUNCTIONS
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
    try:
        number = float(value)
        if math.isfinite(number):
            return round(number, digits)
    except (TypeError, ValueError):
        pass

    return 0.0


def load_dataset():
    if not DATASET_PATH.is_file():
        raise FileNotFoundError(
            "datasets/sample_weather.csv was not found."
        )

    return pd.read_csv(DATASET_PATH)


def normalize_weather_columns(frame):

    aliases = {
        "temperature": [
            "temperature", "temp",
            "temperature_c", "temp_c"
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
            "pressure",
            "atmospheric_pressure",
            "surface_pressure"
        ]
    }

    normalized = {
        str(column).strip().lower().replace(" ", "_"): column
        for column in frame.columns
    }

    rename_map = {}

    for standard_name, choices in aliases.items():
        for choice in choices:
            if choice in normalized:
                original_name = normalized[choice]

                if original_name != standard_name:
                    rename_map[original_name] = standard_name

                break

    return frame.rename(columns=rename_map)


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
        "status": "ok",
        "service": "AtmosIQ"
    }), 200


# ============================================================
# 5. LIVE WEATHER FORECAST
# ============================================================

@app.route("/api/weather", methods=["GET"])
def weather():

    city = request.args.get("city", "", type=str).strip()

    if not city:
        return json_error("Please enter a city name.", 400)

    try:

        # STEP 1: Find the city coordinates.

        geo_response = http.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": city,
                "count": 1,
                "language": "en",
                "format": "json"
            },
            timeout=HTTP_TIMEOUT
        )

        geo_response.raise_for_status()

        geo_data = geo_response.json()
        places = geo_data.get("results") or []

        if not places:
            return json_error(
                f"No location found for '{city}'.",
                404
            )

        place = places[0]

        latitude = place.get("latitude")
        longitude = place.get("longitude")

        if latitude is None or longitude is None:
            return json_error(
                "The location service returned incomplete information.",
                502
            )

        # STEP 2: Get current weather and seven-day forecast.

        forecast_response = http.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": latitude,
                "longitude": longitude,

                "current": (
                    "temperature_2m,"
                    "relative_humidity_2m,"
                    "apparent_temperature,"
                    "is_day,"
                    "precipitation,"
                    "rain,"
                    "showers,"
                    "weather_code,"
                    "wind_speed_10m,"
                    "surface_pressure"
                ),

                "daily": (
                    "weather_code,"
                    "temperature_2m_max,"
                    "temperature_2m_min,"
                    "precipitation_probability_max,"
                    "precipitation_sum,"
                    "wind_speed_10m_max"
                ),

                "timezone": "auto",
                "forecast_days": 7
            },
            timeout=HTTP_TIMEOUT
        )

        forecast_response.raise_for_status()

        data = forecast_response.json()

        current = data.get("current") or {}
        daily = data.get("daily") or {}

        if not current or not daily:
            return json_error(
                "The weather service returned incomplete forecast data.",
                502
            )

        # STEP 3: Generate prototype alerts.

        alerts = []

        temperature = safe_number(
            current.get("temperature_2m")
        )

        wind_speed = safe_number(
            current.get("wind_speed_10m")
        )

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
            daily.get("precipitation_probability_max") or [0]
        )

        valid_probabilities = [
            safe_number(value)
            for value in rain_probabilities
        ]

        if max(valid_probabilities or [0]) >= 70:
            alerts.append({
                "level": "info",
                "title": "Rain likely",
                "message": (
                    "A high daily precipitation probability "
                    "is forecast during the next seven days."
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

        # STEP 4: Return weather information to the frontend.

        return jsonify({

            "location": {
                "name": place.get("name", city),
                "admin": place.get("admin1", ""),
                "country": place.get("country", ""),
                "timezone": data.get("timezone", "")
            },

            "current": current,

            "daily": daily,

            "alerts": alerts,

            "source": "Open-Meteo live forecast API",

            "note": (
                "Weather API forecast is separate from "
                "experimental machine-learning outputs."
            )

        }), 200

    except requests.Timeout:

        logger.warning(
            "Open-Meteo request timed out for city: %s",
            city
        )

        return json_error(
            "The weather service took too long to respond. "
            "Please try again in a moment.",
            504
        )

    except requests.HTTPError as exc:

        upstream_status = (
            exc.response.status_code
            if exc.response is not None
            else None
        )

        logger.warning(
            "Open-Meteo returned HTTP %s for city %s",
            upstream_status,
            city
        )

        if upstream_status == 429:
            return json_error(
                "The weather service is temporarily receiving "
                "too many requests. Please try again shortly.",
                503
            )

        return json_error(
            "The weather provider is temporarily unavailable. "
            "Please try again later.",
            502
        )

    except requests.RequestException as exc:

        logger.warning(
            "Open-Meteo connection error for %s: %s",
            city,
            exc
        )

        return json_error(
            "Could not connect to the weather service. "
            "Please try again later.",
            502
        )

    except (ValueError, TypeError, KeyError) as exc:

        logger.exception(
            "Unexpected Open-Meteo response for city %s: %s",
            city,
            exc
        )

        return json_error(
            "The weather service returned an unexpected response.",
            502
        )

    except Exception:

        logger.exception("Unexpected error in /api/weather")

        return json_error(
            "An unexpected server error occurred while loading weather.",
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
                return json_error(
                    "Choose a CSV file first.",
                    400
                )

            if not uploaded_file.filename.lower().endswith(".csv"):
                return json_error(
                    "Please upload a .csv file.",
                    400
                )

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

        required_columns = [
            "temperature",
            "humidity",
            "rainfall",
            "wind_speed"
        ]

        missing_columns = [
            column
            for column in required_columns
            if column not in frame.columns
        ]

        if missing_columns:
            return json_error(
                "CSV is missing required columns: "
                + ", ".join(missing_columns)
                + ". Expected temperature, humidity, rainfall, "
                  "wind_speed; pressure is optional.",
                400
            )

        numeric_columns = required_columns.copy()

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

        frame = frame.dropna(
            subset=required_columns
        )

        if len(frame) < 3:
            return json_error(
                "Please provide at least 3 valid data rows.",
                400
            )

        # Statistical calculations.

        stats = {}

        for column in numeric_columns:

            valid_values = frame[column].dropna()

            if valid_values.empty:
                continue

            stats[column] = {
                "mean": finite_metric(valid_values.mean()),
                "min": finite_metric(valid_values.min()),
                "max": finite_metric(valid_values.max())
            }

        # Correlation analysis.

        correlation_columns = [
            column
            for column in numeric_columns
            if column in frame.columns
        ]

        correlation = (
            frame[correlation_columns]
            .corr()
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
            .round(2)
            .to_dict()
        )

        # Anomaly detection.

        anomalies = []

        for column in numeric_columns:

            values = frame[column].dropna()

            if len(values) < 2:
                continue

            standard_deviation = values.std()

            if (
                pd.notna(standard_deviation)
                and standard_deviation > 0
            ):

                z_scores = (
                    (values - values.mean())
                    / standard_deviation
                ).abs()

                anomaly_count = int(
                    (z_scores > 2).sum()
                )

                if anomaly_count:

                    anomalies.append({
                        "parameter": (
                            column.replace("_", " ").title()
                        ),
                        "count": anomaly_count
                    })

        preview = frame.head(8).copy()

        preview = (
            preview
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
            )

        }), 200

    except FileNotFoundError as exc:

        logger.exception("Bundled dataset was not found")

        return json_error(str(exc), 500)

    except pd.errors.EmptyDataError:

        return json_error(
            "The uploaded CSV file is empty.",
            400
        )

    except pd.errors.ParserError:

        return json_error(
            "The CSV file could not be read. "
            "Please check its format.",
            400
        )

    except Exception as exc:

        logger.exception(
            "Data analysis failed: %s",
            exc
        )

        return json_error(
            "Could not analyse this file. "
            "Please check the CSV and try again.",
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
            "month"
        ]

        target_columns = features + ["temperature"]

        missing = [
            column
            for column in target_columns
            if column not in frame.columns
        ]

        if missing:
            return json_error(
                "The bundled sample dataset is missing columns: "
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

        frame = frame.dropna(
            subset=target_columns
        )

        if len(frame) < 12:
            return json_error(
                "At least 12 valid sample rows are needed "
                "to train the models.",
                500
            )

        X = frame[features]

        temperature_target = frame["temperature"]

        rainfall_target = frame["rainfall"]

        # Create weather-temperature categories.

        temperature_classes = np.select(
            [
                temperature_target < 18,
                temperature_target < 28
            ],
            [
                "Cool",
                "Mild"
            ],
            default="Warm"
        )

        class_target = pd.Series(
            temperature_classes,
            index=frame.index
        )

        # MODEL 1: Linear Regression

        X_train, X_test, temp_train, temp_test = train_test_split(
            X,
            temperature_target,
            test_size=0.25,
            random_state=42
        )

        linear_model = LinearRegression()

        linear_model.fit(
            X_train,
            temp_train
        )

        temperature_predictions = linear_model.predict(
            X_test
        )

        # MODEL 2: Decision Tree Classifier

        Xc_train, Xc_test, class_train, class_test = train_test_split(
            X,
            class_target,
            test_size=0.25,
            random_state=42
        )

        tree_model = DecisionTreeClassifier(
            max_depth=5,
            random_state=42
        )

        tree_model.fit(
            Xc_train,
            class_train
        )

        class_predictions = tree_model.predict(
            Xc_test
        )

        # MODEL 3: Random Forest Regressor

        Xr_train, Xr_test, rain_train, rain_test = train_test_split(
            X,
            rainfall_target,
            test_size=0.25,
            random_state=42
        )

        forest_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=1
        )

        forest_model.fit(
            Xr_train,
            rain_train
        )

        rainfall_predictions = np.maximum(
            0,
            forest_model.predict(Xr_test)
        )

        # Calculate evaluation metrics.

        temperature_rmse = math.sqrt(
            mean_squared_error(
                temp_test,
                temperature_predictions
            )
        )

        rainfall_rmse = math.sqrt(
            mean_squared_error(
                rain_test,
                rainfall_predictions
            )
        )

        temperature_r2 = (
            r2_score(temp_test, temperature_predictions)
            if len(temp_test) > 1
            else 0
        )

        rainfall_r2 = (
            r2_score(rain_test, rainfall_predictions)
            if len(rain_test) > 1
            else 0
        )

        # Use the latest available sample row for demonstration.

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

                    "task": (
                        "Experimental temperature prediction"
                    ),

                    "prediction": (
                        f"{predicted_temperature:.1f} °C"
                    ),

                    "metrics": {

                        "MAE": finite_metric(
                            mean_absolute_error(
                                temp_test,
                                temperature_predictions
                            )
                        ),

                        "RMSE": finite_metric(
                            temperature_rmse
                        ),

                        "R²": finite_metric(
                            temperature_r2,
                            3
                        )
                    }
                },

                {
                    "name": "Decision Tree",

                    "task": (
                        "Weather-temperature class demonstration"
                    ),

                    "prediction": str(
                        tree_model.predict(latest_row)[0]
                    ),

                    "metrics": {

                        "Accuracy": finite_metric(
                            accuracy_score(
                                class_test,
                                class_predictions
                            ),
                            3
                        ),

                        "Precision": finite_metric(
                            precision_score(
                                class_test,
                                class_predictions,
                                average="weighted",
                                zero_division=0
                            ),
                            3
                        ),

                        "Recall": finite_metric(
                            recall_score(
                                class_test,
                                class_predictions,
                                average="weighted",
                                zero_division=0
                            ),
                            3
                        ),

                        "F1-score": finite_metric(
                            f1_score(
                                class_test,
                                class_predictions,
                                average="weighted",
                                zero_division=0
                            ),
                            3
                        )
                    }
                },

                {
                    "name": "Random Forest",

                    "task": (
                        "Experimental rainfall prediction"
                    ),

                    "prediction": (
                        f"{predicted_rainfall:.2f} mm"
                    ),

                    "metrics": {

                        "MAE": finite_metric(
                            mean_absolute_error(
                                rain_test,
                                rainfall_predictions
                            )
                        ),

                        "RMSE": finite_metric(
                            rainfall_rmse
                        ),

                        "R²": finite_metric(
                            rainfall_r2,
                            3
                        )
                    }
                }

            ],

            "note": (
                "Metrics are hold-out results on simulated "
                "teaching data, not evidence of real-world "
                "forecast accuracy."
            )

        }), 200

    except FileNotFoundError as exc:

        logger.exception("Bundled dataset was not found")

        return json_error(str(exc), 500)

    except Exception:

        logger.exception("Model training failed")

        return json_error(
            "Model training failed. Check the bundled sample "
            "dataset and try again.",
            500
        )


# ============================================================
# 8. API ERROR HANDLERS
# ============================================================

@app.errorhandler(404)
def not_found(error):

    if request.path.startswith("/api/"):
        return json_error(
            "API endpoint not found.",
            404
        )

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

    logger.exception(
        "Unhandled Flask server error: %s",
        error
    )

    if request.path.startswith("/api/"):
        return json_error(
            "An internal server error occurred. "
            "Please try again later.",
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
