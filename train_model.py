import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

df = pd.read_csv("Maternal Health Risk Data Set.csv")
df.columns = [c.strip() for c in df.columns]

label_map = {"low risk": 0, "mid risk": 1, "high risk": 2}
df["RiskCode"] = df["RiskLevel"].str.lower().str.strip().map(label_map)

features = ["Age", "SystolicBP", "DiastolicBP", "BS", "BodyTemp", "HeartRate"]
X = df[features]
y = df["RiskCode"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=10,
    class_weight={0: 1.0, 1: 1.2, 2: 2.5},
    random_state=42,
)
rf_model.fit(X_train, y_train)

xgb_model = XGBClassifier(
    n_estimators=150,
    max_depth=5,
    learning_rate=0.08,
    eval_metric="mlogloss",
    random_state=42,
)
xgb_model.fit(X_train, y_train)

rf_probs = rf_model.predict_proba(X_test)
rf_default_preds = rf_model.predict(X_test)

rf_tuned_preds = [
    2 if p[2] >= 0.35 else int(np.argmax(p[:2]))
    for p in rf_probs
]

print("=== Default Random Forest Report ===")
print(classification_report(y_test, rf_default_preds, target_names=["Low", "Mid", "High"]))

print("=== Cost-Sensitive Tuned Random Forest (Threshold = 0.35) ===")
print(classification_report(y_test, rf_tuned_preds, target_names=["Low", "Mid", "High"]))

bundle = {
    "model": rf_model,
    "xgb_model": xgb_model,
    "features": features,
    "high_risk_threshold": 0.35,
}
joblib.dump(bundle, "momcare_model.pkl")
print("Saved trained model to momcare_model.pkl successfully!")
