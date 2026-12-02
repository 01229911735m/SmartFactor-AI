import joblib
import numpy as np
import pandas as pd
import streamlit as st
from pathlib import Path
st.set_page_config(page_title="Machine Failure Prediction", page_icon="🛠️")


@st.cache_resource
def load_artifact():
    model_path = Path(__file__).parent / "failure_model.joblib"
    return joblib.load(model_path)


def add_features(d):
    d = d.copy()
    d["Power"] = d["Torque [Nm]"] * d["Rotational speed [rpm]"] * 2 * np.pi / 60
    d["TempDiff"] = d["Process temperature [K]"] - d["Air temperature [K]"]
    d["WearTorque"] = d["Tool wear [min]"] * d["Torque [Nm]"]
    return d


def predict_failure(row, art):
    row = add_features(row)                                                   # 1) الأعمدة الجديدة
    cols = art["numerical_cols"]
    row[cols] = row[cols].clip(art["lower"], art["upper"], axis=1)            # 2) نفس حدود الـ outliers
    X = art["preprocessor"].transform(row)                                    # 3) Encoding + Scaling
    return float(art["model"].predict_proba(X)[0, 1])                         # 4) احتمال العطل


art = load_artifact()

st.title("🛠️ Machine Failure Prediction")
st.write("ادخلي قراءات الماكينة وهيتوقع الموديل لو فيه احتمال عطل.")

col1, col2 = st.columns(2)
with col1:
    machine_type = st.selectbox("Type (جودة المنتج)", ["L", "M", "H"])
    air_temp = st.number_input("Air temperature [K]", 295.0, 305.0, 300.0, 0.1)
    process_temp = st.number_input("Process temperature [K]", 305.0, 314.0, 310.0, 0.1)
with col2:
    rpm = st.number_input("Rotational speed [rpm]", 1000, 3000, 1500, 10)
    torque = st.number_input("Torque [Nm]", 3.0, 80.0, 40.0, 0.5)
    wear = st.number_input("Tool wear [min]", 0, 260, 100, 1)

if st.button("Predict", type="primary"):
    row = pd.DataFrame([{
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }])
    prob = predict_failure(row, art)

    st.progress(min(max(prob, 0.0), 1.0))
    st.metric("Failure probability", f"{prob * 100:.1f}%")
    if prob >= 0.5:
        st.error("⚠️ متوقع حدوث عطل في الماكينة")
    else:
        st.success("✅ الماكينة سليمة (مفيش عطل متوقع)")


st.caption("⚠️ This model is a decision-support tool: it detects about 82% of failures, so it does not replace regular inspection.")
