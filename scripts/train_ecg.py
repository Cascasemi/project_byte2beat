"""
Train a 1-D CNN on the ECG timeseries dataset.

Usage:
  python scripts/train_ecg.py --epochs 20 --out out/ecg_cnn.pth
"""
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader, random_split

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from src.features import load_ecg_timeseries
from src.models import SimpleCNN1D

ECG_PATH = os.path.join(ROOT, "Datasets", "ECG Timeseries", "ecg_timeseries.csv")


def make_binary(y: np.ndarray) -> np.ndarray:
    """Collapse multi-class ECG labels to binary (0 = Normal, 1 = Abnormal)."""
    # Class 0 is Normal in the standard Kaggle ECG dataset; 1–4 are abnormal
    return (y != 0).astype(int)


def main(args):
    print(f"📂  Loading ECG timeseries from: {ECG_PATH}")
    X, y_raw = load_ecg_timeseries(ECG_PATH)
    y = make_binary(y_raw)
    print(f"✅  Loaded: X={X.shape}, classes={dict(zip(*np.unique(y, return_counts=True)))}")

    signal_len = X.shape[1]
    n_classes  = 2

    # Tensors
    X_t = torch.tensor(X).unsqueeze(1)            # (N, 1, L)
    y_t = torch.tensor(y, dtype=torch.long)

    dataset = TensorDataset(X_t, y_t)
    n_train = int(0.8 * len(dataset))
    n_val   = len(dataset) - n_train
    train_ds, val_ds = random_split(dataset, [n_train, n_val],
                                    generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"⚙️   Device: {device}")

    model = SimpleCNN1D(input_len=signal_len, n_classes=n_classes,
                        use_residual=args.residual).to(device)

    # Class-weighted loss to handle imbalance
    pos_weight = (y == 0).sum() / max((y == 1).sum(), 1)
    weight = torch.tensor([1.0, float(pos_weight)]).to(device)
    criterion = nn.CrossEntropyLoss(weight=weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=3)

    best_val_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        # ─── Train ───
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        # ─── Validate ───
        model.eval()
        correct = total = 0
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                out = model(xb)
                val_loss += criterion(out, yb).item()
                preds = out.argmax(dim=1)
                correct += (preds == yb).sum().item()
                total   += len(yb)

        val_acc = correct / total
        scheduler.step(val_loss)

        print(f"Epoch {epoch:3d}/{args.epochs}  "
              f"train_loss={train_loss/len(train_loader):.4f}  "
              f"val_loss={val_loss/len(val_loader):.4f}  "
              f"val_acc={val_acc:.4f}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            checkpoint = {
                "state_dict": model.state_dict(),
                "input_len": signal_len,
                "n_classes": n_classes,
                "val_acc": val_acc,
            }
            os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
            torch.save(checkpoint, args.out)

    print(f"\n✅  Best val accuracy: {best_val_acc:.4f}")
    print(f"💾  Model saved to: {args.out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs",     type=int,   default=20)
    parser.add_argument("--batch_size", type=int,   default=64)
    parser.add_argument("--lr",         type=float, default=1e-3)
    parser.add_argument("--residual",   action="store_true")
    parser.add_argument("--out", default="out/ecg_cnn.pth")
    main(parser.parse_args())
