import requests
import streamlit as st

API_URL = "http://127.0.0.1:5000/predict"     # عنوان الـ API (لازم يكون شغّال)

st.set_page_config(page_title="Machine Failure Prediction", page_icon="🛠️")
st.title("🛠️ Machine Failure Prediction")
st.write("الواجهة دي بتبعت القراءات للـ API، والـ API هو اللي بيشغّل الموديل.")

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
    payload = {
        "Type": machine_type,
        "Air temperature [K]": air_temp,
        "Process temperature [K]": process_temp,
        "Rotational speed [rpm]": rpm,
        "Torque [Nm]": torque,
        "Tool wear [min]": wear,
    }
    try:
        resp = requests.post(API_URL, json=payload, timeout=10)
        data = resp.json()
    except requests.exceptions.RequestException:
        st.error("مش قادرة أوصل للـ API. اتأكدي إن `python api.py` شغّال في Terminal تاني.")
        st.stop()

    if resp.status_code != 200:
        st.error(f"الـ API رجّع خطأ: {data.get('error')}")
        st.stop()

    prob = data["probability"]
    st.progress(min(max(prob, 0.0), 1.0))
    st.metric("Failure probability", f"{prob * 100:.1f}%")
    if data["failure"]:
        st.error("⚠️ متوقع حدوث عطل في الماكينة")
    else:
        st.success("✅ الماكينة سليمة (مفيش عطل متوقع)")
st.caption("⚠️ This model is a decision-support tool: it detects about 82% of failures, so it does not replace regular inspection.")