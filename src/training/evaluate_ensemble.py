import json
import joblib
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch
from sklearn.metrics import (
    average_precision_score, brier_score_loss, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, f1_score
)
from config import CLASS_NAMES, SEQ_LEN, TARGET_COL
from data_prep import add_xgb_features, load_continuous_data, split_chronological
from dataset import build_dataloaders
from models import BiGRUAttention

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_gru_probs(model, loader):
    model.eval()
    probs = []
    with torch.no_grad():
        for xb, _ in loader:
            probs.append(torch.softmax(model(xb.to(DEVICE)), dim=1).cpu().numpy())
    return np.vstack(probs)


def apply_thresholds(probs, t_storm, t_elev):
    preds = np.zeros(len(probs), dtype=int)
    preds[(probs[:, 1] + probs[:, 2]) >= t_elev] = 1
    preds[probs[:, 2] >= t_storm] = 2
    return preds


def print_metrics(name, y_true, probs, preds=None):
    if preds is None:
        preds = probs.argmax(axis=1)
    y_storm = (y_true == 2).astype(int)
    print(
        f"{name:<28} | Macro F1: {f1_score(y_true, preds, average='macro'):.4f} "
        f"| Storm F1: {f1_score(y_true, preds, average=None)[2]:.4f} "
        f"| PR-AUC: {average_precision_score(y_storm, probs[:, 2]):.4f} "
        f"| Brier: {brier_score_loss(y_storm, probs[:, 2]):.4f}"
    )


df = load_continuous_data()
df, xgb_cols = add_xgb_features(df)
train_df, val_df, test_df = split_chronological(df)
_, val_loader, test_loader, _ = build_dataloaders(train_df, val_df, test_df)

val_aligned = val_df.iloc[SEQ_LEN - 1 :].reset_index(drop=True)
test_aligned = test_df.iloc[SEQ_LEN - 1 :].reset_index(drop=True)
y_val, y_test = val_aligned[TARGET_COL].values, test_aligned[TARGET_COL].values

xgb = joblib.load("../models/xgb_model.joblib")
gru = BiGRUAttention().to(DEVICE)
gru.load_state_dict(torch.load("../models/bigru_model.pt", map_location=DEVICE))

xgb_val_p, gru_val_p = xgb.predict_proba(val_aligned[xgb_cols]), get_gru_probs(gru, val_loader)
xgb_test_p, gru_test_p = xgb.predict_proba(test_aligned[xgb_cols]), get_gru_probs(gru, test_loader)

# 1. Find optimal blend weight on validation set
best_w, best_val = 0.5, 0.0
for w in np.linspace(0.1, 0.9, 17):
    p = w * gru_val_p + (1 - w) * xgb_val_p
    score = average_precision_score((y_val == 2).astype(int), p[:, 2])
    if score > best_val:
        best_val, best_w = score, float(round(w, 2))

ens_val_p = best_w * gru_val_p + (1 - best_w) * xgb_val_p
ens_test_p = best_w * gru_test_p + (1 - best_w) * xgb_test_p

# 2. Tune storm & elevated thresholds on validation set (zero test leakage)
best_t_storm, best_t_elev, best_combo = 0.5, 0.5, 0.0
for ts in np.linspace(0.35, 0.70, 15):
    for te in np.linspace(0.40, 0.75, 15):
        preds = apply_thresholds(ens_val_p, ts, te)
        mf1 = f1_score(y_val, preds, average="macro")
        sf1 = f1_score(y_val, preds, average=None)[2]
        if 0.5 * mf1 + 0.5 * sf1 > best_combo:
            best_combo, best_t_storm, best_t_elev = 0.5 * mf1 + 0.5 * sf1, float(round(ts, 3)), float(round(te, 3))

ens_test_preds = apply_thresholds(ens_test_p, best_t_storm, best_t_elev)

print(f"\nVal-Tuned -> Bi-GRU: {best_w:.2f} | XGB: {1-best_w:.2f} | t_storm: {best_t_storm} | t_elev: {best_t_elev}")
print("-" * 98)
print_metrics("XGBoost (Physics+24h)", y_test, xgb_test_p)
print_metrics("Conv-BiGRU + Attention", y_test, gru_test_p)
print_metrics("Hybrid Ensemble (Argmax)", y_test, ens_test_p)
print_metrics("Hybrid Ensemble (Tuned)", y_test, ens_test_p, ens_test_preds)
print("-" * 98)
print(classification_report(y_test, ens_test_preds, target_names=CLASS_NAMES))

with open("../visualizations/ensemble_config.json", "w") as f:
    json.dump({
        "bigru_weight": best_w, "xgb_weight": round(1 - best_w, 2),
        "t_storm": best_t_storm, "t_elev": best_t_elev
    }, f, indent=2)

# Save updated Confusion Matrix & SHAP plot
cm = confusion_matrix(y_test, ens_test_preds, normalize="true")
ConfusionMatrixDisplay(cm, display_labels=["Quiet", "Elevated", "Storm"]).plot(cmap="Blues", values_format=".2f")
plt.title("Tuned Hybrid Ensemble Confusion Matrix (2024–2025)")
plt.tight_layout()
plt.savefig("../visualizations/ensemble_cm.png", dpi=150)
plt.close()

sample_X = test_aligned[xgb_cols].sample(1500, random_state=42)
shap_vals = shap.TreeExplainer(xgb).shap_values(sample_X)
storm_shap = shap_vals[:, :, 2] if isinstance(shap_vals, np.ndarray) else shap_vals[2]
plt.figure(figsize=(8, 5))
shap.summary_plot(storm_shap, sample_X, plot_type="bar", max_display=10, show=False)
plt.title("Top 10 Physical Drivers of Geomagnetic Storm Alerts (SHAP)")
plt.tight_layout()
plt.savefig("../visualizations/shap_storm_drivers.png", dpi=150)
plt.close()