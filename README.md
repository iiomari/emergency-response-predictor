# Emergency Response Time Predictor

An interactive Streamlit demo for the **Emergency Response Time Prediction**
project. It lets you enter incident conditions and shows the response time
predicted by the project's trained model.

This is an extra demonstration. It does not replace or change the original
notebook (`Emergency_Response_Time_Prediction (1).ipynb`).

## Which model is used

The final model from **Section 11** of the notebook:

```
Pipeline(
    ColumnTransformer(
        SimpleImputer(strategy="median")   -> Hour, Visibility_m, Congestion_Index
        OneHotEncoder(handle_unknown="ignore") -> Area_Type, Road_Type, Weather, Dispatch_Priority
    ),
    LinearRegression()
)
```

It is trained on the earliest 80% of accidents (6,570 records, chronological
split) and has a test MAE of 3.00 minutes (baseline 6.21).

The notebook never saved this model, so `export_model.py` repeats the exact
notebook steps and saves it. Linear Regression has no randomness, so the
result is the same model; the script prints the test MAE so you can check
that it matches the notebook (3.00).

## Files

| File | Purpose |
|---|---|
| `export_model.py` | Rebuilds the notebook's final pipeline and saves it to `model/` |
| `app.py` | The Streamlit web app |
| `requirements.txt` | Python packages needed |
| `data/accidents_clean.csv` | You add this (see step 1) |
| `model/` | Created by `export_model.py` |

## How to run

1. **Get the prepared dataset.** From the shared Google Drive folder, download
   `Big-Data-Project/data/processed/accidents_clean.csv` and put it in
   `emergency_app/data/`.

2. **Install the packages** (once):

   ```
   pip install -r requirements.txt
   ```

3. **Export the model** (once):

   ```
   python export_model.py
   ```

   Expected output ends with:

   ```
   Baseline Test MAE:          6.21  (notebook: 6.21)
   Linear Regression Test MAE: 3.00  (notebook: 3.00)
   ```

4. **Start the app:**

   ```
   streamlit run app.py
   ```

   The browser opens at `http://localhost:8501`.

Run steps 3 and 4 in the same Python environment: a saved scikit-learn model
should be loaded with the same scikit-learn version that saved it.

## Deploy online (Streamlit Community Cloud)

1. Export the model locally (steps 1–3 above). The `model/` folder must be
   committed; `data/` is ignored by `.gitignore` and is not needed online.
2. Push this `emergency_app` folder to its own GitHub repository.
3. Go to <https://share.streamlit.io>, sign in with GitHub, click
   **Create app**, choose the repository, branch `main`, main file `app.py`,
   and pick a custom subdomain (e.g. `emergency-response-predictor`).
4. Under **Advanced settings**, choose Python 3.11 so the saved model loads
   with the same scikit-learn version (1.8.0, pinned in `requirements.txt`).

The app will be available at `https://<your-subdomain>.streamlit.app`.

## Input fields

| Field | Model column | Input |
|---|---|---|
| Hour of Day | `Hour` | 0–23 |
| Area Type | `Area_Type` | Rural / Suburban / Urban |
| Road Type | `Road_Type` | categories from the training data |
| Weather | `Weather` | clear / fog / rain / snow (lowercased, as in notebook Section 3.2) |
| Visibility (meters) | `Visibility_m` | ≥ 0, or "unknown" → filled with the training median |
| Congestion Index | `Congestion_Index` | 0–100 |
| Dispatch Priority | `Dispatch_Priority` | High / Medium / Standard |

Dropdown options are read from the fitted OneHotEncoder, so they always match
the categories the model was trained on.

## Disclaimer

This application is an academic demonstration based on synthetic data.
Predictions are experimental and must not be used for real-world emergency
response decisions.
