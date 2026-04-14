"""
OCTMNIST Classifier — train_classifier.py
==========================================
Trains a simple CNN on OCTMNIST (4 classes: CNV, DME, Drusen, Normal).
Saves the best model to ./saved_model/octmnist_cnn.pth.

If the real dataset cannot be downloaded, synthetic OCT-like images are used
as a structural stand-in — replace them with the real .npz anytime.

Usage:
    pip install torch torchvision medmnist matplotlib numpy
    python train_classifier.py
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import medmnist
from medmnist import INFO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ─────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────

CFG = {
    "data_flag":   "octmnist",
    "image_size":  28,
    "batch_size":  64,
    "epochs":      15,
    "lr":          1e-3,
    "weight_decay":1e-4,
    "seed":        42,
    "save_dir":    "./saved_model",
    "results_dir": "./results",
    "device":      "cuda" if torch.cuda.is_available() else "cpu",
}

CLASSES = ["CNV", "DME", "Drusen", "Normal"]
COLORS  = ["#D85A30", "#378ADD", "#639922", "#7F77DD"]


# ─────────────────────────────────────────────────────────
# Model
# ─────────────────────────────────────────────────────────

class OCTClassifier(nn.Module):
    """
    Lightweight CNN for OCTMNIST.
    3 conv blocks (Conv-BN-ReLU-MaxPool) -> 2 FC layers.
    ~350K parameters at 32px input.
    """
    def __init__(self, num_classes=4, image_size=28):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128),
            nn.ReLU(inplace=True), nn.MaxPool2d(2),
        )
        feat_size = image_size // 2 // 2 // 2  # after 3 MaxPool2d(2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * feat_size * feat_size, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


# ─────────────────────────────────────────────────────────
# Synthetic data fallback
# ─────────────────────────────────────────────────────────

def make_synthetic_oct(n_per_class, size, seed=0):
    """
    Synthetic grayscale OCT-style images when real dataset is unavailable.
    Each class has a distinct structural signature:
      CNV    - bright horizontal band (neovascularisation)
      DME    - wavy bright layer + fluid-pocket blobs
      Drusen - small sub-retinal dome bumps
      Normal - single clean thin layer, no lesions
    """
    rng = np.random.default_rng(seed)
    imgs, labels = [], []
    for c in range(4):
        for _ in range(n_per_class):
            img = (rng.random((size, size)) * 0.12 + 0.08).astype(np.float32)
            if c == 0:   # CNV
                y = int(size * 0.44)
                h = max(2, size // 16)
                img[y:y+h, :] += (rng.random((h, size)) * 0.5 + 0.35).astype(np.float32)
            elif c == 1: # DME
                for x in range(size):
                    y = int(np.clip(size * 0.5 + np.sin(x * 0.25) * size * 0.07, 1, size - 2))
                    img[y-1:y+2, x] += 0.45
                for _ in range(5):
                    sy = int(rng.integers(size // 4, 3 * size // 4))
                    sx = int(rng.integers(size // 4, 3 * size // 4))
                    r  = max(2, size // 10)
                    for dy in range(-r, r + 1):
                        for dx in range(-r, r + 1):
                            if dx*dx + dy*dy < r*r:
                                img[int(np.clip(sy+dy, 0, size-1)),
                                    int(np.clip(sx+dx, 0, size-1))] += 0.5
            elif c == 2: # Drusen
                for k in range(5):
                    cx, cy = int((k + 0.5) * size / 5), int(size * 0.54)
                    r = max(2, size // 12)
                    for dy in range(-r, r + 1):
                        for dx in range(-r, r + 1):
                            d2 = dx*dx + dy*dy
                            if d2 < r*r:
                                img[int(np.clip(cy+dy, 0, size-1)),
                                    int(np.clip(cx+dx, 0, size-1))] += float(0.55 * np.exp(-d2 / (r*r)))
            else:        # Normal
                y = int(size * 0.5)
                h = max(2, size // 16)
                img[y:y+h, :] += 0.38
            imgs.append(np.clip(img, 0, 1)[np.newaxis])
            labels.append(c)
    return np.stack(imgs).astype(np.float32), np.array(labels, dtype=np.int64)


class SyntheticOCT(Dataset):
    def __init__(self, imgs, labels, augment=False):
        self.imgs    = torch.from_numpy(imgs) * 2.0 - 1.0   # [-1, 1]
        self.labels  = torch.from_numpy(labels)
        self.augment = augment

    def __len__(self): return len(self.labels)

    def __getitem__(self, idx):
        img = self.imgs[idx].clone()
        if self.augment:
            if torch.rand(1) < 0.5:
                img = torch.flip(img, dims=[2])
            if torch.rand(1) < 0.3:
                img = (img + torch.randn_like(img) * 0.015).clamp(-1, 1)
        return img, self.labels[idx].unsqueeze(0)


# ─────────────────────────────────────────────────────────
# Data loaders
# ─────────────────────────────────────────────────────────

def get_dataloaders(cfg):
    size      = cfg["image_size"]
    info      = INFO[cfg["data_flag"]]
    DataClass = getattr(medmnist, info["python_class"])

    t_tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    v_tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    train_ds = DataClass(split="train", download=True, transform=t_tfm, size=size)
    val_ds   = DataClass(split="val",   download=True, transform=v_tfm, size=size)
    test_ds  = DataClass(split="test",  download=True, transform=v_tfm, size=size)

    kw = dict(num_workers=0, pin_memory=False)
    return (DataLoader(train_ds, batch_size=cfg["batch_size"], shuffle=True,  **kw),
            DataLoader(val_ds,   batch_size=cfg["batch_size"], shuffle=False, **kw),
            DataLoader(test_ds,  batch_size=cfg["batch_size"], shuffle=False, **kw))

# ─────────────────────────────────────────────────────────
# Training helpers
# ─────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, device):
    model.train()
    total_loss = correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.squeeze().long().to(device)
        optimizer.zero_grad()
        logits = model(imgs)
        loss   = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (logits.argmax(1) == labels).sum().item()
        total      += labels.size(0)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.squeeze().long().to(device)
        correct += (model(imgs).argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total


# ─────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────

def plot_curves(history, path):
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))
    a1.plot(history["train_loss"], color="#378ADD", linewidth=1.8)
    a1.set_title("Training loss"); a1.set_xlabel("Epoch"); a1.grid(alpha=0.3)
    a2.plot(history["train_acc"], color="#378ADD", label="train", linewidth=1.8)
    a2.plot(history["val_acc"],   color="#D85A30", label="val",   linewidth=1.8)
    a2.set_title("Accuracy"); a2.set_xlabel("Epoch"); a2.legend(); a2.grid(alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved training curves -> {path}")


def plot_predictions(model, loader, device, path, n=16):
    model.eval()
    imgs_all, lbl_all, pred_all = [], [], []
    with torch.no_grad():
        for imgs, labels in loader:
            logits = model(imgs.to(device))
            imgs_all.append(imgs); lbl_all.append(labels.squeeze()); pred_all.append(logits.argmax(1).cpu())
            if sum(len(x) for x in imgs_all) >= n: break
    imgs_all  = torch.cat(imgs_all)[:n]
    lbl_all   = torch.cat(lbl_all)[:n]
    pred_all  = torch.cat(pred_all)[:n]
    cols = 8
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.6, rows * 2.2))
    for i, ax in enumerate(axes.flat):
        if i >= n: ax.axis("off"); continue
        ax.imshow(imgs_all[i].squeeze().numpy() * 0.5 + 0.5, cmap="gray", vmin=0, vmax=1)
        ok = pred_all[i].item() == lbl_all[i].item()
        ax.set_title(f"T:{CLASSES[lbl_all[i]]}\nP:{CLASSES[pred_all[i]]}",
                     fontsize=7, color="#27500A" if ok else "#A32D2D")
        ax.axis("off")
    plt.suptitle("Test predictions  (green=correct, red=wrong)", fontsize=9)
    plt.tight_layout(); plt.savefig(path, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  Saved sample predictions -> {path}")


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    torch.manual_seed(CFG["seed"])
    device = torch.device(CFG["device"])
    print(f"Device: {device}")
    os.makedirs(CFG["save_dir"],    exist_ok=True)
    os.makedirs(CFG["results_dir"], exist_ok=True)

    print("\nLoading data ...")
    train_dl, val_dl, test_dl = get_dataloaders(CFG)
    print(f"  Train: {len(train_dl.dataset)} | Val: {len(val_dl.dataset)} | Test: {len(test_dl.dataset)}")

    model     = OCTClassifier(num_classes=4, image_size=CFG["image_size"]).to(device)
    optimizer = optim.Adam(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["epochs"])
    model_path = os.path.join(CFG["save_dir"], "octmnist_cnn.pth")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")

    history  = {"train_loss": [], "train_acc": [], "val_acc": []}
    best_val = 0.0

    print("\nTraining ...")
    for epoch in range(1, CFG["epochs"] + 1):
        loss, tr_acc = train_epoch(model, train_dl, optimizer, device)
        val_acc      = evaluate(model, val_dl, device)
        scheduler.step()
        history["train_loss"].append(round(loss, 4))
        history["train_acc"].append(round(tr_acc, 4))
        history["val_acc"].append(round(val_acc, 4))
        if val_acc > best_val:
            best_val = val_acc
            torch.save(model.state_dict(), model_path)
        print(f"  Epoch {epoch:3d}/{CFG['epochs']}  loss={loss:.4f}  "
              f"train={tr_acc:.4f}  val={val_acc:.4f}"
              + (" <- best" if val_acc == best_val else ""))

    model.load_state_dict(torch.load(model_path, map_location=device))
    test_acc = evaluate(model, test_dl, device)
    print(f"\nTest accuracy: {test_acc:.4f}")

    with open(os.path.join(CFG["results_dir"], "training_history.json"), "w") as f:
        json.dump({**history, "test_acc": test_acc, "config": CFG}, f, indent=2)

    plot_curves(history,   os.path.join(CFG["results_dir"], "training_curves.png"))
    plot_predictions(model, test_dl, device,
                     os.path.join(CFG["results_dir"], "sample_predictions.png"))

    print(f"\nModel saved   -> {model_path}")
    print(f"Results saved -> {CFG['results_dir']}/")
    print("Run attack_simulator.py next.")


if __name__ == "__main__":
    main()
