import os
import pandas as pd
from flask import Flask, render_template, request, redirect
from sklearn.linear_model import LinearRegression
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from model_utils import (
    train_model,
    get_polynomial_model,
    get_elasticnet_model,
    predict_next_month
)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["STATIC_FOLDER"] = "static"

# Ensure upload folder exists and is clean on startup
if os.path.exists(app.config["UPLOAD_FOLDER"]):
    for f in os.listdir(app.config["UPLOAD_FOLDER"]):
        os.remove(os.path.join(app.config["UPLOAD_FOLDER"], f))
else:
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

# Ensure static folder exists and is clean on startup
if os.path.exists(app.config["STATIC_FOLDER"]):
    for f in os.listdir(app.config["STATIC_FOLDER"]):
        os.remove(os.path.join(app.config["STATIC_FOLDER"], f))
else:
    os.makedirs(app.config["STATIC_FOLDER"], exist_ok=True)

@app.route("/")
def upload_page():
    return render_template("upload.html")


@app.route("/process", methods=["GET", "POST"])
def process_csv():

    # If user presses Enter in URL bar → redirect home
    if request.method == "GET":
        return redirect("/")

    # Validate file
    if "csv_file" not in request.files:
        return "No file uploaded"

    file = request.files["csv_file"]
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(filepath)

    # Load CSV
    df = pd.read_csv(filepath)

    # Delete uploaded file immediately (keeps server clean)
    os.remove(filepath)

    # Make sure date column is datetime
    df["date"] = pd.to_datetime(df["date"])

    # Prepare models
    models = [
        ("Linear Regression", LinearRegression()),
        ("Polynomial Regression (deg=2)", get_polynomial_model(2)),
        ("ElasticNet", get_elasticnet_model())
    ]

    results = []

    # Train each model (train_model should handle dropna after feature engineering)
    for name, model in models:
        trained_model, mae, mse, rmse, r2 = train_model(model, df)

        results.append({
            "name": name,
            "model": trained_model,
            "mae": mae,
            "mse": mse,
            "rmse": rmse,
            "r2": r2
        })

    # Select best model
    best = max(results, key=lambda x: x["r2"])
    best_model = best["model"]

    # Predict next month
    next_month_prediction = predict_next_month(best_model, df)
    next_date_prediction = df["date"].max() + pd.DateOffset(months=1)


    # ---------- Generate Scatterplot + Best Fit Line + Prediction ----------
    plt.figure(figsize=(10, 5))

    # Scatter of actual data
    plt.scatter(df["date"], df["usage_gb"], color="blue", label="Actual Data")

    # Sort by date
    df_sorted = df.sort_values("date").copy()

    # Drop NaNs for model features
    feature_cols = [
        "day", "month", "year", "day_of_week", "day_number",
        "lag_1", "lag_7", "rolling_7", "rolling_30"
    ]
    df_sorted = df_sorted.dropna(subset=feature_cols).reset_index(drop=True)

    # Predict using the BEST model
    X_full = df_sorted[feature_cols]
    y_pred = best_model.predict(X_full)

    # Plot the best-fit line (smooth, sorted, no jagged connections)
    plt.plot(
        df_sorted["date"],
        y_pred,
        color="red",
        linewidth=2.5,
        label=f"Best Fit Line ({best['name']})"
    )

    # Predicted next month point
    next_date = df["date"].max() + pd.DateOffset(months=1)
    next_pred = next_month_prediction

    plt.scatter([next_date], [next_pred], color="green", s=120,
                label="Next Month Prediction")

    plt.xlabel("Date")
    plt.ylabel("Usage (GB)")
    plt.title("Actual Data with Best Fit Line and Next Month Prediction")
    plt.legend()

    # Save plot
    plot_path = os.path.join("static", "forecast_plot.png")
    os.makedirs("static", exist_ok=True)
    plt.savefig(plot_path, bbox_inches="tight")
    plt.close()

    # Render results page
    return render_template(
        "results.html",
        results=results,
        best=best,
        next_month_prediction=next_month_prediction,
        next_date_prediction=next_date_prediction,
        plot_path="forecast_plot.png"
    )


if __name__ == "__main__":
    app.run(debug=True)