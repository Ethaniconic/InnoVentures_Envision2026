import json
import joblib
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_sample_weight
from config import CLASS_NAMES, TARGET_COL
from data_prep import add_xgb_features, load_continuous_data, split_chronological
from models import build_xgb_model
import numpy as np

# 1. Load & split
df = load_continuous_data()
df, xgb_cols = add_xgb_features(df)
train_df, val_df, test_df = split_chronological(df)

X_train, y_train = train_df[xgb_cols], train_df[TARGET_COL]
X_val, y_val = val_df[xgb_cols], val_df[TARGET_COL]
X_test, y_test = test_df[xgb_cols], test_df[TARGET_COL]

# 2. Train with balanced class weights + early stopping
w_train = np.sqrt(compute_sample_weight("balanced", y_train))
w_val = np.sqrt(compute_sample_weight("balanced", y_val))

model = build_xgb_model()
model.fit(
    X_train, y_train,
    sample_weight=w_train,
    eval_set=[(X_val, y_val)],
    sample_weight_eval_set=[w_val],
    verbose=50,
)

# 3. Evaluate on held-out 2024-2025 test set
preds = model.predict(X_test)
print("\n=== XGBoost Test Results (2024-2025) ===")
print(classification_report(y_test, preds, target_names=CLASS_NAMES))
print(f"Macro F1: {f1_score(y_test, preds, average='macro'):.4f}")

# 4. Save artifacts
joblib.dump(model, "../models/xgb_model.joblib")
with open("../models/xgb_meta.json", "w") as f:
    json.dump({"features": xgb_cols, "medians": X_train.median().to_dict()}, f, indent=2)
print("Saved xgb_model.joblib and xgb_meta.json")