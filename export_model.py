"""
Export the trained model from Emergency_Response_Time_Prediction.ipynb.

The notebook trains the final model (Section 11) but never saves it.
This script repeats the notebook's exact steps on the prepared dataset
(data/processed/accidents_clean.csv) and saves the fitted Pipeline so the
Streamlit app can load it.

Linear Regression has no randomness, so fitting it on the same training rows
gives the same coefficients as the notebook. The script prints the test MAE
so you can confirm it matches the notebook (Linear Regression: 3.00,
Baseline: 6.21).

The notebook itself is NOT modified.

Usage:
    python export_model.py                       # uses data/accidents_clean.csv
    python export_model.py path/to/accidents_clean.csv
"""

import json
import sys
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

APP_DIR = Path(__file__).resolve().parent
DEFAULT_DATA = APP_DIR / "data" / "accidents_clean.csv"
MODEL_DIR = APP_DIR / "model"

# Notebook results used to verify that the exported model is the same one.
NOTEBOOK_TEST_MAE = 3.00
NOTEBOOK_BASELINE_MAE = 6.21

# --- Section 7: features and target (copied from the notebook) -------------
features = [
    "Hour",
    "Area_Type",
    "Road_Type",
    "Weather",
    "Visibility_m",
    "Congestion_Index",
    "Dispatch_Priority",
]
target = "Actual_Response_Time_min"

# --- Section 8: preprocessing (copied from the notebook) --------------------
num_cols = ["Hour", "Visibility_m", "Congestion_Index"]
cat_cols = ["Area_Type", "Road_Type", "Weather", "Dispatch_Priority"]


def main() -> None:
    data_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DATA
    if not data_path.exists():
        sys.exit(
            f"Dataset not found: {data_path}\n"
            "Download data/processed/accidents_clean.csv from the shared "
            "Big-Data-Project Google Drive folder and place it in "
            f"{DEFAULT_DATA.parent}"
        )

    # --- Section 4: load the prepared dataset (same read options) ----------
    model_df = pd.read_csv(data_path, keep_default_na=False, na_values=[""])
    model_df["Timestamp"] = pd.to_datetime(model_df["Timestamp"])

    print("Dataset shape:", model_df.shape, "(notebook: (8213, 29))")
    if not model_df["Timestamp"].is_monotonic_increasing:
        sys.exit("Records are not sorted chronologically; is this the right file?")

    # --- Section 5: chronological train/test split -------------------------
    train_df, test_df = train_test_split(model_df, test_size=0.2, shuffle=False)

    X_train = train_df[features].copy()
    y_train = train_df[target].copy()
    X_test = test_df[features].copy()
    y_test = test_df[target].copy()
    print("Training rows:", len(X_train), "| Test rows:", len(X_test))

    preprocess = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols),
    ])

    # --- Section 11: final model trained on the full training set ----------
    final_model = Pipeline([
        ("preprocess", preprocess),
        ("model", LinearRegression()),
    ])
    final_model.fit(X_train, y_train)

    final_baseline = DummyRegressor(strategy="median")
    final_baseline.fit(X_train, y_train)

    model_test_mae = mean_absolute_error(y_test, final_model.predict(X_test))
    baseline_test_mae = mean_absolute_error(y_test, final_baseline.predict(X_test))

    print(f"Baseline Test MAE:          {baseline_test_mae:.2f}  (notebook: {NOTEBOOK_BASELINE_MAE:.2f})")
    print(f"Linear Regression Test MAE: {model_test_mae:.2f}  (notebook: {NOTEBOOK_TEST_MAE:.2f})")

    if round(model_test_mae, 2) != NOTEBOOK_TEST_MAE:
        print(
            "\nWARNING: the test MAE does not match the notebook. "
            "Check that you are using the same accidents_clean.csv file."
        )

    # --- Save the fitted pipeline and the information the app needs --------
    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(final_model, MODEL_DIR / "response_time_model.joblib")

    encoder = final_model.named_steps["preprocess"].named_transformers_["cat"]
    categories = {
        col: [str(c) for c in cats]
        for col, cats in zip(cat_cols, encoder.categories_)
    }
    numeric_ranges = {
        col: {
            "min": float(X_train[col].min()),
            "max": float(X_train[col].max()),
            "median": float(X_train[col].median()),
        }
        for col in num_cols
    }

    info = {
        "model": "Linear Regression (scikit-learn Pipeline)",
        "features": features,
        "numeric_features": num_cols,
        "categorical_features": cat_cols,
        "categories": categories,
        "numeric_ranges": numeric_ranges,
        "target": target,
        "target_train": {
            "min": float(y_train.min()),
            "median": float(y_train.median()),
            "max": float(y_train.max()),
        },
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "test_mae": round(float(model_test_mae), 2),
        "baseline_test_mae": round(float(baseline_test_mae), 2),
        "sklearn_version": sklearn.__version__,
    }
    with open(MODEL_DIR / "model_info.json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)

    print(f"\nSaved model to {MODEL_DIR / 'response_time_model.joblib'}")
    print(f"Saved model info to {MODEL_DIR / 'model_info.json'}")


if __name__ == "__main__":
    main()
