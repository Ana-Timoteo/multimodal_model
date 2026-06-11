"""
train_cnn.py — CNN 2D para detecção de Vespa velutina
Mel-spectrograms (Varma et al. 2021) | 3 classes

Arquitectura: 4 blocos ConvBnRelu+MaxPool → AdaptiveAvgPool(1) →
              Linear(256,128) → ReLU → Dropout(0.4) → Linear(128, 3)
Treino: Adam + CosineAnnealingLR, 30 épocas, batch 32
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report
from torch.utils.data import DataLoader, Dataset

# ── Configuração ──────────────────────────────────────────────────────────────
N_CLASSES = 3
CLASS_NAMES = ["V. velutina", "A. mellifera", "Fundo"]

EPOCHS = 30
BATCH = 32
LR = 1e-3

BASE = Path(__file__).resolve().parent.parent
FEAT_DIR = BASE / "data" / "features"
MODELS_DIR = BASE / "models"
MODELS_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Dataset ───────────────────────────────────────────────────────────────────

class MelDataset(Dataset):
    def __init__(self, specs: np.ndarray, labels: np.ndarray):
        # specs: (N, H, W)  →  tensor (N, 1, H, W)
        self.x = torch.from_numpy(specs).unsqueeze(1)
        self.y = torch.from_numpy(labels).long()

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx):
        return self.x[idx], self.y[idx]


# ── Modelo ────────────────────────────────────────────────────────────────────

class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class VespaCNN(nn.Module):
    def __init__(self, n_classes: int = N_CLASSES):
        super().__init__()
        self.encoder = nn.Sequential(
            _ConvBlock(1, 32),
            _ConvBlock(32, 64),
            _ConvBlock(64, 128),
            _ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(128, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.encoder(x)
        x = self.pool(x).view(x.size(0), -1)
        return self.head(x)


# ── I/O ───────────────────────────────────────────────────────────────────────

def _load(split: str) -> tuple:
    feat_dir = FEAT_DIR / split
    specs_path = feat_dir / "melspecs.npy"
    labels_path = feat_dir / "mel_labels.npy"
    if not specs_path.exists():
        raise FileNotFoundError(
            f"Não encontrado: {specs_path}\nCorre features.py primeiro."
        )
    return np.load(specs_path), np.load(labels_path)


# ── Avaliação ─────────────────────────────────────────────────────────────────

@torch.no_grad()
def _evaluate(model: nn.Module, loader: DataLoader) -> tuple:
    model.eval()
    preds, trues = [], []
    correct = total = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEVICE), yb.to(DEVICE)
        out = model(xb)
        pred = out.argmax(dim=1)
        correct += (pred == yb).sum().item()
        total += len(yb)
        preds.extend(pred.cpu().numpy())
        trues.extend(yb.cpu().numpy())
    return correct / total, np.array(preds), np.array(trues)


# ── Pipeline principal ────────────────────────────────────────────────────────

if __name__ == "__main__":
    print(f"Device: {DEVICE}")

    X_train, y_train = _load("train")
    X_test, y_test = _load("test")
    print(f"Treino : {X_train.shape}  | classes: {np.bincount(y_train)}")
    print(f"Teste  : {X_test.shape}   | classes: {np.bincount(y_test)}")

    # Normalização: média e std fitadas APENAS no treino
    mean = X_train.mean()
    std = X_train.std() + 1e-8
    X_train = ((X_train - mean) / std).astype(np.float32)
    X_test = ((X_test - mean) / std).astype(np.float32)

    train_loader = DataLoader(
        MelDataset(X_train, y_train), batch_size=BATCH, shuffle=True, num_workers=0
    )
    test_loader = DataLoader(
        MelDataset(X_test, y_test), batch_size=BATCH, shuffle=False, num_workers=0
    )

    model = VespaCNN(N_CLASSES).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    criterion = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    best_path = MODELS_DIR / "cnn_vespa.pt"

    print(f"\n{'Época':>6} {'loss':>8} {'train_acc':>10} {'val_acc':>10}")
    print("-" * 40)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = n_correct = n_total = 0

        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            out = model(xb)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            n_correct += (out.argmax(1) == yb).sum().item()
            n_total += len(yb)

        scheduler.step()
        train_acc = n_correct / n_total
        val_acc, _, _ = _evaluate(model, test_loader)

        marker = " << best" if val_acc > best_val_acc else ""
        print(f"{epoch:6d} {total_loss/n_total:8.4f} {train_acc:10.3f} {val_acc:10.3f}{marker}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), best_path)

    # Avaliação final com o melhor modelo
    model.load_state_dict(torch.load(best_path, map_location=DEVICE))
    _, y_pred, y_true = _evaluate(model, test_loader)

    print(f"\nMelhor val_acc: {best_val_acc:.3f}")
    print("\n── Classification Report (teste) ──────────────────────────────")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3))
    print(f"Modelo guardado em: {best_path}")
