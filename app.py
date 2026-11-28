
import math
import logging
from pathlib import Path

import requests
import pandas as pd
import numpy as np

from flask import Flask, render_template, request, jsonify
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# --------------------------------------------------
# APP CONFIGURATION
# --------------------------------------------------

app = Flask(__name__)

BASE = Path(__file__).resolve().parent
DATASET = BASE / "datasets" / "sample_weather.csv"

logging.basicConfig(level=logging.INFO)


# --------------------------------------------------
# HTTP SESSION WITH AUTOMATIC RETRIES
# --------------------------------------------------

session = requests.Session()

retry_strategy = Retry(
    total=3,
    connect=3,
    read=3,
    backoff_factor=1,
    status_forcelist=[429, 500, 502, 503, 504],
    allowed_methods=["GET"]
)

adapter = HTTPAdapter(max_retries=retry_strategy)

session.mount("https://", adapter)
session.mount("http://", adapter)


# --------------------------------------------------
# HOME PAGE
# --------------------------------------------------

@app.route("/")
def home():
    return render_template("index.html")


# --------------------------------------------------
# WEATHER API
# --------------------------------------------------

@app.route("/api/weather")
def weather():

    city = request.args.get("city", "").strip()

    if not city:
        return jsonify({
            "error": "Please enter a city name."
        }), 400

    try:

        # STEP 1: FIND CITY COORDINATES

        geo_response = session.get(
            "https://geocoding-api.open-meteo.com/v1/search",
            params={
                "name": city,
                "count": 1,
                "language": "en",
                "format": "json",
                "countryCode": "IN"
            },
            timeout=(10, 25)
        )

        geo_response.raise_for_status()

        places = geo_response.json().get("results", [])

        if not places:
            return jsonify({
                "error": f"No location found for '{city}'."
            }), 404

        place = places[0]

        latitude = place["latitude"]
        longitude = place["longitude"]


        # STEP 2: GET WEATHER FORECAST

        forecast_response = session.get(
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
            timeout=(10, 30)
        )

        forecast_response.raise_for_status()

        data = forecast_response.json()

        current = data.get("current", {})
        daily = data.get("daily", {})


        # STEP 3: GENERATE WEATHER ALERTS

        alerts = []

        temperature = current.get("temperature_2m") or 0
        wind_speed = current.get("wind_speed_10m") or 0

        rain_probabilities = [
            value for value in
            (daily.get("precipitation_probability_max") or [])
            if value is not None
        ]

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

        if rain_probabilities and max(rain_probabilities) >= 70:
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


        # STEP 4: SEND WEATHER DATA TO FRONTEND

        return jsonify({

            "location": {
                "name": place.get("name", ""),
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

        })

    except requests.RequestException:

        app.logger.exception(
            "Open-Meteo API connection failed"
        )

        return jsonify({
            "error": (
                "Could not reach the weather service. "
                "Please try again."
            )
        }), 502

    except (KeyError, ValueError, TypeError):

        app.logger.exception(
            "Unexpected weather API response"
        )

        return jsonify({
            "error": (
                "The weather service returned an unexpected "
                "response. Please try another city."
            )
        }), 502


# --------------------------------------------------
# LOAD SAMPLE DATASET
# --------------------------------------------------

def load_dataset():

    if not DATASET.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATASET}"
        )

    return pd.read_csv(DATASET)


# --------------------------------------------------
# DATASET COLUMN NORMALIZATION
# --------------------------------------------------

def normalize_dataset(df):

    aliases = {

        "temperature": [
            "temperature",
            "temp",
            "temperature_c",
            "temp_c"
        ],

        "humidity": [
            "humidity",
            "relative_humidity"
        ],

        "rainfall": [
            "rainfall",
            "rain",
            "precipitation"
        ],

        "wind_speed": [
            "wind_speed",
            "windspeed",
            "wind"
        ],

        "pressure": [
            "pressure",
            "atmospheric_pressure",
            "surface_pressure"
        ],

        "month": [
            "month"
        ]
    }

    lower_map = {
        str(column).lower().strip(): column
        for column in df.columns
    }

    rename = {}

    for standard, choices in aliases.items():

        for choice in choices:

            if choice in lower_map:

                rename[lower_map[choice]] = standard
                break

    return df.rename(columns=rename)


# --------------------------------------------------
# CSV DATA ANALYSIS API
# --------------------------------------------------

@app.route("/api/analysis", methods=["GET", "POST"])
def analysis():

    try:

        if request.method == "POST":

            if (
                "file" not in request.files
                or request.files["file"].filename == ""
            ):

                return jsonify({
                    "error": "Choose a CSV file first."
                }), 400

            df = pd.read_csv(request.files["file"])

            source = "User-uploaded CSV"

        else:

            df = load_dataset()

            source = "Bundled sample dataset (SIMULATED)"


        df = normalize_dataset(df)

        required = [
            "temperature",
            "humidity",
            "rainfall",
            "wind_speed"
        ]

        missing = [
            column for column in required
            if column not in df.columns
        ]

        if missing:

            return jsonify({
                "error": (
                    "CSV is missing required columns: "
                    + ", ".join(missing)
                    + ". Expected temperature, humidity, "
                    "rainfall, wind_speed; pressure is optional."
                )
            }), 400


        numeric_columns = required.copy()

        if "pressure" in df.columns:
            numeric_columns.append("pressure")

        for column in numeric_columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        df = df.dropna(subset=required)

        if len(df) < 3:

            return jsonify({
                "error": "Please provide at least 3 valid data rows."
            }), 400


        # STATISTICS

        stats = {}

        for column in numeric_columns:

            stats[column] = {

                "mean": round(
                    float(df[column].mean()), 2
                ),

                "min": round(
                    float(df[column].min()), 2
                ),

                "max": round(
                    float(df[column].max()), 2
                )

            }


        # CORRELATION

        correlation_columns = [
            column for column in numeric_columns
            if column in df.columns
        ]

        correlation = (
            df[correlation_columns]
            .corr()
            .round(2)
            .fillna(0)
            .to_dict()
        )


        # ANOMALY DETECTION

        anomalies = []

        for column in numeric_columns:

            standard_deviation = df[column].std()

            if (
                pd.notna(standard_deviation)
                and standard_deviation > 0
            ):

                z_scores = (
                    (df[column] - df[column].mean())
                    / standard_deviation
                ).abs()

                count = int(
                    (z_scores > 2).sum()
                )

                if count:

                    anomalies.append({

                        "parameter": column.replace(
                            "_", " "
                        ).title(),

                        "count": count

                    })


        return jsonify({

            "source": source,

            "rows": int(len(df)),

            "stats": stats,

            "correlation": correlation,

            "anomalies": anomalies,

            "columns": list(stats.keys()),

            "preview": (
                df.head(8)
                .round(2)
                .to_dict(orient="records")
            )

        })


    except Exception:

        app.logger.exception(
            "CSV analysis failed"
        )

        return jsonify({
            "error": (
                "Could not analyse this file. "
                "Check the CSV format and column names."
            )
        }), 400


# --------------------------------------------------
# MACHINE LEARNING API
# --------------------------------------------------

@app.route("/api/models", methods=["GET"])
def models():

    try:

        df = normalize_dataset(load_dataset())

        required = [
            "temperature",
            "humidity",
            "rainfall",
            "wind_speed",
            "month"
        ]

        missing = [
            column for column in required
            if column not in df.columns
        ]

        if missing:

            return jsonify({
                "error": (
                    "Machine learning dataset is missing columns: "
                    + ", ".join(missing)
                )
            }), 400


        # PRESSURE IS OPTIONAL FOR ANALYSIS.
        # USE A DEFAULT VALUE IF THE DATASET DOES NOT CONTAIN IT.

        if "pressure" not in df.columns:
            df["pressure"] = 1013.25


        features = [
            "humidity",
            "rainfall",
            "wind_speed",
            "pressure",
            "month"
        ]

        model_columns = features + [
            "temperature"
        ]

        for column in model_columns:

            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

        df = df.dropna(subset=model_columns)

        if len(df) < 8:

            return jsonify({
                "error": (
                    "At least 8 valid dataset rows are required "
                    "for the demonstration models."
                )
            }), 400


        X = df[features]

        temperature_target = df["temperature"]

        rainfall_target = df["rainfall"]

        temperature_class = pd.cut(
            temperature_target,
            bins=[-100, 18, 28, 100],
            labels=["Cool", "Mild", "Warm"],
            include_lowest=True
        ).astype(str)


        # TRAIN AND TEST DATA

        (
            X_train,
            X_test,
            temp_train,
            temp_test
        ) = train_test_split(
            X,
            temperature_target,
            test_size=0.25,
            random_state=42
        )


        # MODEL 1: LINEAR REGRESSION

        linear_model = LinearRegression()

        linear_model.fit(
            X_train,
            temp_train
        )

        temperature_predictions = (
            linear_model.predict(X_test)
        )

        linear_prediction = float(
            linear_model.predict(X.iloc[[-1]])[0]
        )

        linear_metrics = {

            "MAE": round(
                float(mean_absolute_error(
                    temp_test,
                    temperature_predictions
                )), 2
            ),

            "RMSE": round(
                math.sqrt(mean_squared_error(
                    temp_test,
                    temperature_predictions
                )), 2
            ),

            "R²": round(
                float(r2_score(
                    temp_test,
                    temperature_predictions
                )), 2
            )

        }


        # MODEL 2: DECISION TREE CLASSIFIER

        (
            Xc_train,
            Xc_test,
            class_train,
            class_test
        ) = train_test_split(
            X,
            temperature_class,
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

        class_prediction = str(
            tree_model.predict(X.iloc[[-1]])[0]
        )

        tree_metrics = {

            "Accuracy": round(
                float(accuracy_score(
                    class_test,
                    class_predictions
                )), 2
            ),

            "Precision": round(
                float(precision_score(
                    class_test,
                    class_predictions,
                    average="weighted",
                    zero_division=0
                )), 2
            ),

            "Recall": round(
                float(recall_score(
                    class_test,
                    class_predictions,
                    average="weighted",
                    zero_division=0
                )), 2
            ),

            "F1-score": round(
                float(f1_score(
                    class_test,
                    class_predictions,
                    average="weighted",
                    zero_division=0
                )), 2
            )

        }


        # MODEL 3: RANDOM FOREST REGRESSOR

        (
            Xr_train,
            Xr_test,
            rain_train,
            rain_test
        ) = train_test_split(
            X,
            rainfall_target,
            test_size=0.25,
            random_state=42
        )

        forest_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        forest_model.fit(
            Xr_train,
            rain_train
        )

        rainfall_predictions = np.maximum(
            0,
            forest_model.predict(Xr_test)
        )

        rainfall_prediction = float(
            max(
                0,
                forest_model.predict(X.iloc[[-1]])[0]
            )
        )

        forest_metrics = {

            "MAE": round(
                float(mean_absolute_error(
                    rain_test,
                    rainfall_predictions
                )), 2
            ),

            "RMSE": round(
                math.sqrt(mean_squared_error(
                    rain_test,
                    rainfall_predictions
                )), 2
            ),

            "R²": round(
                float(r2_score(
                    rain_test,
                    rainfall_predictions
                )), 2
            )

        }


        # SEND MODEL RESULTS TO FRONTEND

        return jsonify({

            "training_source": (
                "Bundled sample dataset (SIMULATED)"
            ),

            "rows": int(len(df)),

            "models": [

                {
                    "name": "Linear Regression",
                    "task": "Temperature Prediction",
                    "prediction": round(
                        linear_prediction, 2
                    ),
                    "metrics": linear_metrics
                },

                {
                    "name": "Decision Tree Classifier",
                    "task": "Temperature Classification",
                    "prediction": class_prediction,
                    "metrics": tree_metrics
                },

                {
                    "name": "Random Forest Regressor",
                    "task": "Rainfall Prediction",
                    "prediction": round(
                        rainfall_prediction, 2
                    ),
                    "metrics": forest_metrics
                }

            ],

            "note": (
                "These are experimental educational models "
                "trained on the bundled sample dataset. "
                "Their predictions are not official weather forecasts."
            )

        })


    except Exception:

        app.logger.exception(
            "Machine learning model training failed"
        )

        return jsonify({
            "error": (
                "Model training failed. "
                "Check the dataset and Render logs."
            )
        }), 500


# --------------------------------------------------
# RUN APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=False
    )
