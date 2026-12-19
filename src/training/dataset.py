import torch
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset
from config import BATCH_SIZE, SEQ_LEN, TARGET_COL
from data_prep import GRU_COLS


class StormSequenceDataset(Dataset):
    def __init__(self, X, y, seq_len=SEQ_LEN):
        self.X = torch.tensor(X, dtype=torch.float32)  # [N, 10]
        self.y = torch.tensor(y, dtype=torch.long)     # [N]
        self.seq_len = seq_len

    def __len__(self):
        return len(self.X) - self.seq_len + 1

    def __getitem__(self, idx):
        return self.X[idx : idx + self.seq_len], self.y[idx + self.seq_len - 1]


def build_dataloaders(train_df, val_df, test_df):
    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df[GRU_COLS])
    X_val = scaler.transform(val_df[GRU_COLS])
    X_test = scaler.transform(test_df[GRU_COLS])

    train_loader = DataLoader(StormSequenceDataset(X_train, train_df[TARGET_COL].values), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(StormSequenceDataset(X_val, val_df[TARGET_COL].values), batch_size=256, shuffle=False)
    test_loader = DataLoader(StormSequenceDataset(X_test, test_df[TARGET_COL].values), batch_size=256, shuffle=False)
    return train_loader, val_loader, test_loader, scaler