import os
import glob
import joblib
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

# =============================
# PATH CONFIG
# =============================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["OUTPUT_FOLDER"] = OUTPUT_FOLDER


# =============================
# LOAD MODEL
# =============================

def load_artifacts():
    model_files = glob.glob(os.path.join(MODEL_DIR, "sla_binary_stable_model_*.pkl"))
    if not model_files:
        raise ValueError("No trained model found.")

    latest_model = max(model_files, key=os.path.getctime)

    model = joblib.load(latest_model)
    label_encoders = joblib.load(os.path.join(MODEL_DIR, "label_encoders.pkl"))
    threshold = joblib.load(os.path.join(MODEL_DIR, "failure_threshold.pkl"))

    return model, label_encoders, threshold


# =============================
# FILE LOADER
# =============================

def load_file(file_path):
    ext = file_path.split(".")[-1].lower()
    if ext in ["csv", "tsv", "txt"]:
        return pd.read_csv(file_path, sep=None, engine="python")
    elif ext in ["xlsx", "xls"]:
        return pd.read_excel(file_path)
    else:
        raise ValueError("Unsupported file format.")


# =============================
# PREPROCESS
# =============================

def preprocess(df, label_encoders, model):

    df = df.copy()

    df = df.fillna("Unknown")

    for col, le in label_encoders.items():
        if col in df.columns:
            df[col] = df[col].astype(str).apply(
                lambda x: le.transform([x])[0] if x in le.classes_ else 0
            )

    drop_cols = [
        "commit_status",
        "target",
        "target_binary",
        "IST_svc_commit_tmstp",
        "time_diff_hours",
        "last_scan"
    ]

    X = df.drop(columns=drop_cols, errors="ignore")

    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    X = X.fillna(0)

    if hasattr(model, "feature_names_in_"):
        expected_cols = list(model.feature_names_in_)
        for col in expected_cols:
            if col not in X.columns:
                X[col] = 0
        X = X[expected_cols]

    return X.astype(float)


# =============================
# TIME BUCKET CREATION
# =============================

def create_time_bucket(val):

    try:
        val = str(val)

        if "0" in val or "1-4" in val:
            return "0-4 hrs"
        elif "4-8" in val:
            return "4-8 hrs"
        elif "12-24" in val or "8-24" in val:
            return "8-24 hrs"
        else:
            return "24+ hrs"

    except:
        return "Unknown"


# =============================
# RISK CATEGORY
# =============================

def categorize_risk(p):
    if p >= 70:
        return "High Risk"
    elif p >= 40:
        return "Medium Risk"
    else:
        return "Low Risk"


# =============================
# PREDICTION PIPELINE
# =============================

def run_prediction(file_path):

    df = load_file(file_path)
    model, label_encoders, threshold = load_artifacts()
    X = preprocess(df, label_encoders, model)

    probs = model.predict_proba(X)[:, 1]
    df["Failure_Risk_%"] = (probs * 100).round(2)
    df["Risk_Category"] = df["Failure_Risk_%"].apply(categorize_risk)

    # =============================
    # TIME BUCKET LOGIC (NEW)
    # =============================

    if "Time_Remaining_Commit" in df.columns:
        df["Time_Bucket"] = df["Time_Remaining_Commit"].apply(create_time_bucket)
    else:
        df["Time_Bucket"] = "Unknown"

    time_risk_data = {}

    bucket_df = (
        df.groupby(["Time_Bucket", "Risk_Category"])
        .size()
        .unstack(fill_value=0)
    )

    time_risk_data = {
        bucket: {
            "High Risk": int(row.get("High Risk", 0)),
            "Medium Risk": int(row.get("Medium Risk", 0)),
            "Low Risk": int(row.get("Low Risk", 0)),
        }
        for bucket, row in bucket_df.iterrows()
    }

    # =============================
    # KPI
    # =============================

    total = len(df)
    high = int((df["Risk_Category"] == "High Risk").sum())
    medium = int((df["Risk_Category"] == "Medium Risk").sum())
    low = int((df["Risk_Category"] == "Low Risk").sum())
    high_pct = round((high / total) * 100, 2)
    avg_risk = round(df["Failure_Risk_%"].mean(), 2)

    risk_split = {
        "High Risk": high,
        "Medium Risk": medium,
        "Low Risk": low
    }

    # =============================
    # CITY RANKING
    # =============================

    city_ranking = {}

    possible_city_cols = ["city_cd", "City name", "city_name", "City"]

    city_col = None
    for col in possible_city_cols:
        if col in df.columns:
            city_col = col
            break

    if city_col:
        city_df = (
            df.groupby(city_col)["Failure_Risk_%"]
            .mean()
            .round(2)
            .sort_values(ascending=False)
            .head(5)
        )

        city_ranking = {str(k): float(v) for k, v in city_df.items()}

    output_filename = "processed_output.csv"
    df.to_csv(os.path.join(OUTPUT_FOLDER, output_filename), index=False)

    return (
        df.head(50),
        total,
        high,
        medium,
        low,
        high_pct,
        avg_risk,
        risk_split,
        time_risk_data,
        city_ranking,
        output_filename
    )


# =============================
# ROUTES
# =============================

@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        file = request.files.get("file")
        if not file:
            return render_template("index.html")

        filename = secure_filename(file.filename)
        path = os.path.join(UPLOAD_FOLDER, filename)
        file.save(path)

        (
            preview,
            total,
            high,
            medium,
            low,
            high_pct,
            avg_risk,
            risk_split,
            time_risk_data,
            city_ranking,
            output_filename
        ) = run_prediction(path)

        return render_template(
            "index.html",
            preview_table=preview.to_html(classes="table", index=False),
            total=total,
            high=high,
            medium=medium,
            low=low,
            high_pct=high_pct,
            avg_risk=avg_risk,
            risk_split=risk_split,
            time_risk_data=time_risk_data,
            city_ranking=city_ranking,
            download_file=output_filename
        )

    return render_template("index.html")


@app.route("/download/<filename>")
def download_file(filename):
    return send_from_directory(OUTPUT_FOLDER, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(debug=True)