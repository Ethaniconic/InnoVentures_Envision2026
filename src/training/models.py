import torch
import torch.nn as nn
import torch.nn.functional as F
from xgboost import XGBClassifier
from config import HIDDEN_DIM
from data_prep import GRU_COLS


def build_xgb_model():
    return XGBClassifier(
        n_estimators=600,
        max_depth=6,
        min_child_weight=5,
        learning_rate=0.03,
        subsample=0.8,
        colsample_bytree=0.75,
        reg_lambda=2.0,
        objective="multi:softprob",
        num_class=3,
        eval_metric="mlogloss",
        early_stopping_rounds=30,
        random_state=42,
        n_jobs=-1,
    )


class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=1.5):
        super().__init__()
        self.weight = weight
        self.gamma = gamma

    def forward(self, logits, targets):
        ce = F.cross_entropy(logits, targets, weight=self.weight, reduction="none")
        pt = torch.exp(-F.cross_entropy(logits, targets, reduction="none"))
        return (((1 - pt) ** self.gamma) * ce).mean()


class BiGRUAttention(nn.Module):
    def __init__(self, input_dim=len(GRU_COLS), hidden_dim=HIDDEN_DIM, num_classes=3, dropout=0.25):
        super().__init__()
        # Local 1D-Conv catches sharp CME shock fronts across 3-hour windows
        self.conv = nn.Sequential(
            nn.Conv1d(input_dim, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        self.gru = nn.GRU(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout,
        )
        self.attn = nn.Linear(hidden_dim * 2, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x, return_weights=False):
        # x: [B, 24, 10]
        c = self.conv(x.transpose(1, 2)).transpose(1, 2)  # [B, 24, 64]
        out, _ = self.gru(c)                              # [B, 24, 128]
        weights = torch.softmax(self.attn(out), dim=1)    # [B, 24, 1]
        context = (out * weights).sum(dim=1)              # [B, 128]
        logits = self.fc(self.dropout(context))           # [B, 3]
        if return_weights:
            return logits, weights.squeeze(-1)
        return logits