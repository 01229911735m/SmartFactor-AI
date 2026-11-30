import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify

app = Flask(__name__)

# تحميل الموديل مرة واحدة وقت تشغيل الـ API
artifact = joblib.load("failure_model.joblib")
model = artifact["model"]
preprocessor = artifact["preprocessor"]
lower = artifact["lower"]
upper = artifact["upper"]
numerical_cols = artifact["numerical_cols"]

REQUIRED = ["Type", "Air temperature [K]", "Process temperature [K]",
            "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]


def add_features(d):
    d = d.copy()
    d["Power"] = d["Torque [Nm]"] * d["Rotational speed [rpm]"] * 2 * np.pi / 60
    d["TempDiff"] = d["Process temperature [K]"] - d["Air temperature [K]"]
    d["WearTorque"] = d["Tool wear [min]"] * d["Torque [Nm]"]
    return d


@app.route("/")
def home():
    return jsonify({"message": "Machine Failure Prediction API is running"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if data is None:
        return jsonify({"error": "Send a JSON body"}), 400

    missing = [c for c in REQUIRED if c not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400
    if data["Type"] not in ("L", "M", "H"):
        return jsonify({"error": "Type must be L, M or H"}), 400

    try:
        row = pd.DataFrame([{c: data[c] for c in REQUIRED}])
        for c in REQUIRED[1:]:
            row[c] = pd.to_numeric(row[c])
    except (ValueError, TypeError):
        return jsonify({"error": "Numeric fields must be numbers"}), 400

    row = add_features(row)                                              # 1) الأعمدة الجديدة
    row[numerical_cols] = row[numerical_cols].clip(lower, upper, axis=1) # 2) نفس حدود الـ outliers
    X = preprocessor.transform(row)                                      # 3) نفس الـ encoding والـ scaling
    prob = float(model.predict_proba(X)[0, 1])                           # 4) احتمال العطل

    return jsonify({
        "failure": bool(prob >= 0.5),
        "probability": round(prob, 4),
        "message": "Failure likely" if prob >= 0.5 else "No failure expected",
    })


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
