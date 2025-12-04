# New to pytorch, just simple MLP for classification on molecular fingerprints

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class MLPConfig:
    # Configuration for MLP training.
    hidden_dim: int = 256
    batch_size: int = 64
    lr: float = 1e-3
    epochs: int = 20
    dropout: float = 0.3


class EGFRDataset(Dataset):
    # Dataset wrapper for numpy arrays to PyTorch tensors.

    def __init__(self, X: np.ndarray, y: np.ndarray):
        self.X = torch.from_numpy(X).float()
        self.y = torch.from_numpy(y).long()

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class EGFRMLP(nn.Module):
    # Feed-forward MLP for molecular fingerprint classification.

    def __init__(self, input_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_mlp(input_dim: int, num_classes: int, cfg: MLPConfig) -> EGFRMLP:
    # Build MLP model from configuration.
    return EGFRMLP(
        input_dim=input_dim, hidden_dim=cfg.hidden_dim, num_classes=num_classes, dropout=cfg.dropout
    )


def make_dataloaders(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray, batch_size: int
) -> Tuple[DataLoader, DataLoader]:
    # Create training and validation DataLoaders.
    train_ds = EGFRDataset(X_train, y_train)
    val_ds = EGFRDataset(X_val, y_val)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module, train_loader: DataLoader, optimizer: torch.optim.Optimizer,
    criterion: nn.Module, device: torch.device
) -> float:
    # Train for one epoch and return average loss.
    model.train()
    total_loss = 0.0
    total_samples = 0

    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)

        optimizer.zero_grad()
        logits = model(xb)
        loss = criterion(logits, yb)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * xb.size(0)
        total_samples += xb.size(0)

    return total_loss / total_samples


def evaluate(model: nn.Module, val_loader: DataLoader, device: torch.device) -> float:
    # Evaluate model on validation set and return accuracy.
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            preds = logits.argmax(dim=1)
            correct += (preds == yb).sum().item()
            total += yb.size(0)

    return correct / total


def train_mlp_classifier(
    X_train: np.ndarray, y_train: np.ndarray, X_val: np.ndarray, y_val: np.ndarray,
    cfg: Optional[MLPConfig] = None
) -> EGFRMLP:
    # Train MLP classifier on EGFR data. Returns trained EGFRMLP model.
    cfg = cfg or MLPConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[PyTorch] Using device: {device}")

    # Create dataloaders
    train_loader, val_loader = make_dataloaders(
        X_train, y_train, X_val, y_val, cfg.batch_size
    )

    # Build model
    num_classes = len(np.unique(y_train))
    input_dim = X_train.shape[1]
    model = build_mlp(input_dim, num_classes, cfg).to(device)

    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    # Training loop
    for epoch in range(cfg.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        val_acc = evaluate(model, val_loader, device)
        print(f"Epoch {epoch+1}/{cfg.epochs} | Loss: {train_loss:.4f} | Val Acc: {val_acc:.4f}")

    return model