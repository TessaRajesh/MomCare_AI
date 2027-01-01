import datetime
import sqlite3
import urllib.parse
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import shap
import streamlit as st

st.set_page_config(page_title="MomCare AI — Maternal Triage", page_icon="🩺", layout="wide")

DB_PATH = "momcare.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS visits (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            patient_id TEXT,
            patient_name TEXT,
            ward TEXT,
            visit_date TEXT,
            age INTEGER,
            sys_bp REAL,
            dia_bp REAL,
            bs_mmol REAL,
            body_temp REAL,
            heart_rate REAL,
            final_risk TEXT,
            escalation_note TEXT
        )
    """)
    c.execute("SELECT COUNT(*) FROM visits WHERE patient_id = 'RCH-101'")
    if c.fetchone()[0] == 0:
        c.execute("""
            INSERT INTO visits (patient_id, patient_name, ward, visit_date, age, sys_bp, dia_bp, bs_mmol, body_temp, heart_rate, final_risk, escalation_note)
            VALUES ('RCH-101', 'Anjali K', 'Ward 4 - Chemperi PHC', '2026-12-15', 27, 108, 70, 6.4, 98.4, 76, 'Low Risk', 'Baseline normal checkup')
        """)
    conn.commit()
    conn.close()

def get_last_visit(patient_id):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT * FROM visits WHERE patient_id = ? ORDER BY id DESC LIMIT 1",
        conn,
        params=(patient_id.strip().upper(),),
    )
    conn.close()
    return df.iloc[0] if not df.empty else None

def get_patient_history(patient_id):
    conn = sqlite3.connect(DB_PATH)
    df = pd.read_sql_query(
        "SELECT visit_date, sys_bp, dia_bp, bs_mmol, heart_rate, final_risk, escalation_note FROM visits WHERE patient_id = ? ORDER BY id ASC",
        conn,
        params=(patient_id.strip().upper(),),
    )
    conn.close()
    return df

def save_visit(record):
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("""
        INSERT INTO visits (patient_id, patient_name, ward, visit_date, age, sys_bp, dia_bp, bs_mmol, body_temp, heart_rate, final_risk, escalation_note)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """, record)
    conn.commit()
    conn.close()

init_db()

@st.cache_resource
def load_bundle():
    from sklearn.ensemble import RandomForestClassifier
    df = pd.read_csv("Maternal Health Risk Data Set.csv")
    df.columns = [c.strip() for c in df.columns]
    label_map = {"low risk": 0, "mid risk": 1, "high risk": 2}
    df["RiskCode"] = df["RiskLevel"].str.lower().str.strip().map(label_map)
    features = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
    rf_model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight={0: 1.0, 1: 1.2, 2: 2.5},
        random_state=42,
    )
    rf_model.fit(df[features], df["RiskCode"])
    explainer = shap.TreeExplainer(rf_model)
    bundle = {
        "model": rf_model,
        "features": features,
        "high_risk_threshold": 0.35,
    }
    return bundle, explainer


bundle, explainer = load_bundle()
model = bundle["model"]
features = bundle["features"]
HIGH_RISK_THRESHOLD = bundle["high_risk_threshold"]

PHC_DIRECTORY = {
    "Ward 4 - Chemperi PHC": ("Dr. Priya Menon (Chemperi PHC)", "919876543210"),
    "Ward 7 - Taliparamba Taluk": ("Dr. Rajesh Nair (Taliparamba)", "919876543211"),
    "Ward 2 - Naduvil Sub-Centre": ("Dr. Meera S (Naduvil PHC)", "919876543212"),
}

PLAIN_ENGLISH_LABELS = {
    "SystolicBP": "Elevated Upper Blood Pressure (Systolic BP)",
    "DiastolicBP": "Elevated Lower Blood Pressure (Diastolic BP)",
    "BS": "Elevated Blood Sugar Level",
    "Age": "Maternal Age Risk Factor",
    "BodyTemp": "Abnormal Body Temperature / Fever",
    "HeartRate": "Elevated Maternal Pulse / Heart Rate",
}

st.title("🩺 MomCare AI — Maternal Health Risk Triage & Longitudinal Monitor")
st.caption("Aligned with UN SDG 3.1 | Explainable ML + Visit-to-Visit Delta-Risk + PHC WhatsApp Triage")

col1, col2 = st.columns([1.1, 1])

with col1:
    st.subheader("1. Patient & Vital Entry")
    c1, c2 = st.columns(2)
    patient_id = c1.text_input("RCH / Patient ID", value="RCH-101").strip().upper()
    patient_name = c2.text_input("Mother's Name", value="Anjali K")
    ward = st.selectbox("Assigned PHC / Ward", list(PHC_DIRECTORY.keys()))

    v1, v2 = st.columns(2)
    age = v1.number_input("Age (Years)", min_value=15, max_value=55, value=27)
    heart_rate = v2.number_input("Heart Rate (bpm)", min_value=45, max_value=180, value=92)

    v3, v4 = st.columns(2)
    sys_bp = v3.number_input("Systolic BP (mmHg)", min_value=60, max_value=240, value=134)
    dia_bp = v4.number_input("Diastolic BP (mmHg)", min_value=40, max_value=150, value=86)

    v5, v6, v7 = st.columns([1.2, 1, 1.2])
    sugar_input = v5.number_input("Blood Sugar", min_value=1.0, max_value=600.0, value=138.0)
    sugar_unit = v6.selectbox("Unit", ["mg/dL (Indian Lab)", "mmol/L (Dataset)"])
    body_temp = v7.number_input("Body Temp (°F)", min_value=94.0, max_value=106.0, value=98.6, step=0.1)

    red_flag_symptoms = st.checkbox("⚠️ Manual Override: Patient reports severe headache, blurred vision, or swelling")
    submit_btn = st.button("🔍 Analyze Maternal Risk & Check Trend", type="primary", use_container_width=True)

with col2:
    st.subheader("2. AI Triage & Delta-Risk Assessment")
    if submit_btn:
        bs_mmol = round(sugar_input / 18.0, 2) if "mg/dL" in sugar_unit else round(sugar_input, 2)
        if "mg/dL" in sugar_unit:
            st.info(f"🔄 Converted Blood Sugar: **{sugar_input} mg/dL** → **{bs_mmol} mmol/L**")

        input_df = pd.DataFrame([[age, sys_bp, dia_bp, bs_mmol, body_temp, heart_rate]], columns=features)

        probs = model.predict_proba(input_df)[0]
        ml_class = 2 if probs[2] >= HIGH_RISK_THRESHOLD else int(np.argmax(probs[:2]))

        risk_names = {0: "Low Risk", 1: "Mid Risk", 2: "High Risk"}
        ml_risk_label = risk_names[ml_class]

        last_visit = get_last_visit(patient_id)
        delta_alerts = []
        if last_visit is not None:
            bp_jump = sys_bp - float(last_visit["sys_bp"])
            sugar_jump = bs_mmol - float(last_visit["bs_mmol"])
            if bp_jump >= 20:
                delta_alerts.append(f"Systolic BP jumped **+{bp_jump:.0f} mmHg** since {last_visit['visit_date']} ({last_visit['sys_bp']:.0f} → {sys_bp:.0f})")
            if sugar_jump >= 2.0:
                delta_alerts.append(f"Blood Sugar jumped **+{sugar_jump:.1f} mmol/L** since {last_visit['visit_date']}")

        final_risk = ml_risk_label
        escalation_note = "Routine monitoring"
        if red_flag_symptoms:
            final_risk = "High Risk"
            escalation_note = "Manual red-flag symptoms reported"
        elif delta_alerts and ml_class < 2:
            final_risk = "High Risk (Rapid Escalation Watch)"
            escalation_note = "; ".join([a.replace("**", "") for a in delta_alerts])
        elif ml_class == 2:
            escalation_note = f"High-Risk ML probability ({probs[2]*100:.1f}% >= 35% safety threshold)"

        if "High Risk" in final_risk:
            st.error(f"🚨 **TRIAGE STATUS: {final_risk.upper()}**")
        elif final_risk == "Mid Risk":
            st.warning(f"⚠️ **TRIAGE STATUS: {final_risk.upper()}**")
        else:
            st.success(f"✅ **TRIAGE STATUS: {final_risk.upper()}**")

        if delta_alerts:
            for alert in delta_alerts:
                st.warning(f"📈 **Delta-Risk Velocity Alert:** {alert}")

        shap_vals = explainer.shap_values(input_df)
        if isinstance(shap_vals, list):
            high_risk_shap = shap_vals[2][0]
        else:
            high_risk_shap = shap_vals[0, :, 2] if shap_vals.ndim == 3 else shap_vals[0]

        shap_pairs = sorted(zip(features, high_risk_shap), key=lambda x: x[1], reverse=True)
        top_drivers = [PLAIN_ENGLISH_LABELS[f] for f, val in shap_pairs if val > 0][:2]
        driver_text = ", ".join(top_drivers) if top_drivers else "Vitals within baseline range"
        st.markdown(f"**🧠 Primary Risk Drivers (SHAP):** {driver_text}")

        today_str = datetime.date.today().isoformat()
        save_visit((patient_id, patient_name, ward, today_str, age, sys_bp, dia_bp, bs_mmol, body_temp, heart_rate, final_risk, escalation_note))
        st.caption(f"💾 Checkup saved to SQLite longitudinal ledger for **{patient_id}**.")

        if "High Risk" in final_risk:
            doc_name, doc_phone = PHC_DIRECTORY[ward]
            wa_message = (
                f"🚨 URGENT MATERNAL TRIAGE ALERT\n"
                f"Patient: {patient_name} ({patient_id})\n"
                f"Ward: {ward}\n"
                f"Status: {final_risk}\n"
                f"Vitals: BP {sys_bp}/{dia_bp} mmHg | Sugar {bs_mmol} mmol/L ({sugar_input} {sugar_unit.split()[0]}) | Temp {body_temp}°F | Pulse {heart_rate} bpm\n"
                f"Key Trigger: {driver_text}\n"
                f"Trend Note: {escalation_note}\n"
                f"Action: Immediate PHC doctor review requested."
            )
            wa_url = f"https:{chr(47)}{chr(47)}wa.me{chr(47)}{doc_phone}?text={urllib.parse.quote(wa_message)}"
            st.link_button(f"📲 Send Urgent Alert to {doc_name} on WhatsApp", wa_url, type="primary", use_container_width=True)

st.divider()
st.subheader("3. Longitudinal Visit History & All Ward Records (SQLite Ledger)")

hist_df = get_patient_history(patient_id)
if not hist_df.empty:
    st.markdown(f"**Selected Patient Trend ({patient_id} — {patient_name}):**")
    if len(hist_df) >= 2:
        fig = px.line(hist_df, x="visit_date", y=["sys_bp", "dia_bp", "heart_rate"], markers=True)
        st.plotly_chart(fig, use_container_width=True)

conn = sqlite3.connect(DB_PATH)
all_df = pd.read_sql_query("SELECT patient_id, patient_name, ward, visit_date, sys_bp, dia_bp, bs_mmol, final_risk, escalation_note FROM visits ORDER BY id DESC", conn)
conn.close()
st.markdown("**All Registered Checkups Across Ward:**")
st.dataframe(all_df, use_container_width=True)
