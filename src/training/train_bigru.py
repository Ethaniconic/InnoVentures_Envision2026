import joblib
import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score
from sklearn.utils.class_weight import compute_class_weight
from config import CLASS_NAMES, EPOCHS, LR, TARGET_COL
from data_prep import load_continuous_data, split_chronological
from dataset import build_dataloaders
from models import BiGRUAttention, FocalLoss

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Training on:", DEVICE)

df = load_continuous_data()
train_df, val_df, test_df = split_chronological(df)
train_loader, val_loader, test_loader, scaler = build_dataloaders(train_df, val_df, test_df)

model = BiGRUAttention().to(DEVICE)
cw = np.sqrt(compute_class_weight("balanced", classes=np.array([0, 1, 2]), y=train_df[TARGET_COL].values))
criterion = FocalLoss(weight=torch.tensor(cw, dtype=torch.float32, device=DEVICE), gamma=1.5)
optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)


def evaluate(loader):
    model.eval()
    preds, trues = [], []
    with torch.no_grad():
        for xb, yb in loader:
            preds.extend(model(xb.to(DEVICE)).argmax(dim=1).cpu().numpy())
            trues.extend(yb.numpy())
    return np.array(trues), np.array(preds)


best_score = 0.0
for epoch in range(1, EPOCHS + 1):
    model.train()
    total_loss = 0.0
    for xb, yb in train_loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    scheduler.step()

    y_val_true, y_val_pred = evaluate(val_loader)
    macro_f1 = f1_score(y_val_true, y_val_pred, average="macro")
    storm_f1 = f1_score(y_val_true, y_val_pred, average=None)[2]
    combo = 0.5 * macro_f1 + 0.5 * storm_f1
    print(f"Epoch {epoch:02d}/{EPOCHS} | Loss: {total_loss/len(train_loader):.4f} | Val Macro F1: {macro_f1:.4f} | Val Storm F1: {storm_f1:.4f}")

    if combo > best_score:
        best_score = combo
        torch.save(model.state_dict(), "../models/bigru_model.pt")

model.load_state_dict(torch.load("../models/bigru_model.pt", map_location=DEVICE))
y_test_true, y_test_pred = evaluate(test_loader)
print("\n=== Conv-BiGRU + Attention Test Results (2024-2025) ===")
print(classification_report(y_test_true, y_test_pred, target_names=CLASS_NAMES))
print(f"Macro F1: {f1_score(y_test_true, y_test_pred, average='macro'):.4f}")

joblib.dump(scaler, "../models/bigru_scaler.joblib")