
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import json
import time

from pathlib import Path
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from xgboost import XGBRegressor

BASE_DIR = Path(__file__).resolve().parent

# Load machine learning dataset
df = pd.read_csv(
    BASE_DIR / "data" / "ml_dataset.csv",
    parse_dates=["timestamp"]
)

df = df.set_index("timestamp").sort_index()

TARGET = "renewable_generation"

# Chronological split: 70%, 15%, 15%
train_end = df.index[int(len(df) * 0.70)]
test_start = df.index[int(len(df) * 0.85)]

gap = pd.Timedelta(hours=24)

train = df[df.index < train_end - gap]

validation = df[
    (df.index >= train_end) &
    (df.index < test_start - gap)
]

test = df[df.index >= test_start]

X_train = train.drop(columns=[TARGET])
y_train = train[TARGET]

X_val = validation.drop(columns=[TARGET])
y_val = validation[TARGET]

X_test = test.drop(columns=[TARGET])
y_test = test[TARGET]

print("Training samples:", len(train))
print("Validation samples:", len(validation))
print("Testing samples:", len(test))

# Define models
models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=15,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}

def evaluate(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }

results = []

# Persistence baseline
baseline_val = X_val["lag_24"].values

results.append({
    "Model": "Persistence Baseline",
    **evaluate(y_val, baseline_val)
})

# Train and validate models
for name, model in models.items():

    print(f"\nTraining {name}...")

    start = time.time()

    model.fit(X_train, y_train)

    predictions = np.maximum(
        model.predict(X_val), 0
    )

    metrics = evaluate(y_val, predictions)

    results.append({
        "Model": name,
        **metrics
    })

    print(metrics)

    print(
        "Training time:",
        round(time.time() - start, 2),
        "seconds"
    )

# Select best method using validation RMSE
validation_results = pd.DataFrame(results)

validation_results = validation_results.sort_values(
    "RMSE"
)

best_name = validation_results.iloc[0]["Model"]

print("\nVALIDATION RESULTS")
print(validation_results.to_string(index=False))

print("\nBest forecasting method:", best_name)

validation_results.to_csv(
    BASE_DIR / "reports" / "validation_results.csv",
    index=False
)

# Refit using all available pre-test history
final_train = df[df.index < test_start - gap]

X_final = final_train.drop(columns=[TARGET])
y_final = final_train[TARGET]

test_results = []

test_predictions = pd.DataFrame(
    {"Actual": y_test},
    index=y_test.index
)

# Evaluate baseline on test set
baseline_test = X_test["lag_24"].values

test_predictions["Persistence Baseline"] = baseline_test

test_results.append({
    "Model": "Persistence Baseline",
    **evaluate(y_test, baseline_test)
})

# Refit and test all machine learning models
for name, model in models.items():

    print(f"\nFinal training: {name}")

    model.fit(X_final, y_final)

    predictions = np.maximum(
        model.predict(X_test), 0
    )

    test_predictions[name] = predictions

    test_results.append({
        "Model": name,
        **evaluate(y_test, predictions)
    })

    filename = name.lower().replace(" ", "_")

    joblib.dump(
        model,
        BASE_DIR / "models" / f"{filename}.pkl"
    )

# Save test results
test_results = pd.DataFrame(test_results)

test_results.to_csv(
    BASE_DIR / "reports" / "model_results.csv",
    index=False
)

test_predictions.to_csv(
    BASE_DIR / "reports" / "test_predictions.csv"
)

# Save selected model
if best_name != "Persistence Baseline":

    joblib.dump(
        models[best_name],
        BASE_DIR / "models" / "best_model.pkl"
    )

# Save project metadata
metadata = {
    "best_model": best_name,
    "forecast_horizon": 24,
    "features": X_train.columns.tolist(),
    "target": TARGET,
    "training_samples": len(final_train),
    "validation_samples": len(validation),
    "testing_samples": len(test),
    "test_start": str(test_start)
}

with open(
    BASE_DIR / "models" / "metadata.json",
    "w"
) as file:

    json.dump(metadata, file, indent=4)

# Model comparison chart
plt.figure(figsize=(11, 6))

plt.bar(
    test_results["Model"],
    test_results["RMSE"],
    color=["#64748B", "#2563EB", "#F59E0B", "#059669"]
)

plt.title("Forecasting Model Performance")
plt.ylabel("Test RMSE (MW)")
plt.xticks(rotation=15)
plt.tight_layout()

plt.savefig(
    BASE_DIR / "images" / "07_model_comparison.png",
    dpi=300
)

plt.close()

# Actual vs predicted chart
sample = test_predictions.iloc[:168]

plt.figure(figsize=(15, 6))

plt.plot(
    sample.index,
    sample["Actual"],
    label="Actual generation",
    color="#2563EB",
    linewidth=2
)

plt.plot(
    sample.index,
    sample[best_name],
    label=f"Predicted - {best_name}",
    color="#F59E0B",
    linestyle="--"
)

plt.title("24-Hour Ahead Forecasts: Test Period Sample")
plt.ylabel("Renewable generation (MW)")
plt.xlabel("Date")
plt.legend()
plt.tight_layout()

plt.savefig(
    BASE_DIR / "images" / "08_actual_vs_predicted.png",
    dpi=300
)

plt.close()

print("\nFINAL TEST RESULTS")
print(test_results.to_string(index=False))

print("\nSelected model:", best_name)

print("\nMachine learning completed successfully!")
print("Models, predictions and evaluation reports saved.")
