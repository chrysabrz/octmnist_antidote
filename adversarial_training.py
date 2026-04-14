"""
adversarial_training.py  —  OCTMNIST Adversarial Defense
=========================================================
Trains a hardened version of OCTClassifier using FGSM adversarial training
(Goodfellow et al., 2014):  each mini-batch is augmented with FGSM examples
at a fixed epsilon.  The model learns to classify both clean and perturbed
images correctly, improving robustness.

After training, evaluates BOTH the standard and hardened models under
FGSM, PGD and CW-L2 attacks and produces a comparison report + plots.

Usage:
    python train_classifier.py          # must have run this first
    python adversarial_training.py

Outputs:
    saved_model/octmnist_cnn_adv.pth          hardened model weights
    results/adv_training_curves.png           loss + accuracy during hardened training
    results/defense_comparison.png            before vs after robustness curves
    results/defense_per_class.png             per-class accuracy: clean vs adv-trained
    results/defense_report.json               all numbers
"""

import os, json, copy
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader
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
    "data_flag":    "octmnist",
    "image_size":   28,
    "batch_size":   64,
    "adv_epochs":   15,          # same number of epochs as standard training
    "lr":           1e-3,
    "weight_decay": 1e-4,
    "seed":         42,
    # Adversarial training epsilon — match attack evaluation epsilon
    "train_eps":    0.05,
    # Mix ratio: fraction of each batch replaced with adversarial examples
    "adv_ratio":    0.5,
    "save_dir":     "./saved_model",
    "results_dir":  "./results_adversarial_defense",
    "device":       "cuda" if torch.cuda.is_available() else "cpu",
}

CLASSES      = ["CNV", "DME", "Drusen", "Normal"]
CLASS_COLORS = ["#D85A30", "#378ADD", "#4a7c59", "#7F77DD"]

EVAL_EPSILONS = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.20]
DEMO_EPS      = 0.05


# ─────────────────────────────────────────────────────────
# Model  (identical to train_classifier.py)
# ─────────────────────────────────────────────────────────

class OCTClassifier(nn.Module):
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
        feat_size = image_size // 8
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * feat_size * feat_size, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )
    def forward(self, x): return self.classifier(self.features(x))


# ─────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────

def get_dataloaders(cfg):
    size      = cfg["image_size"]
    info      = INFO[cfg["data_flag"]]
    DataClass = getattr(medmnist, info["python_class"])
    t_tfm = transforms.Compose([
        transforms.Resize((size, size)), transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),   transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    v_tfm = transforms.Compose([
        transforms.Resize((size, size)), transforms.ToTensor(),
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
# Attacks
# ─────────────────────────────────────────────────────────

def fgsm(model, imgs, labels, epsilon):
    """Single-step gradient sign attack."""
    x = imgs.clone().detach().requires_grad_(True)
    F.cross_entropy(model(x), labels).backward()
    return (imgs + epsilon * x.grad.sign()).clamp(-1, 1).detach()


def pgd(model, imgs, labels, epsilon, alpha=None, steps=40):
    """Iterative PGD attack with L-inf projection."""
    if alpha is None:
        alpha = epsilon / 10
    adv = (imgs.clone().detach() +
           torch.empty_like(imgs).uniform_(-epsilon, epsilon)).clamp(-1, 1)
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        F.cross_entropy(model(adv), labels).backward()
        with torch.no_grad():
            adv = imgs + (adv + alpha * adv.grad.sign() - imgs).clamp(-epsilon, epsilon)
            adv = adv.clamp(-1, 1)
    return adv.detach()


def cw_l2(model, imgs, labels, c=1.0, steps=100, lr=0.01):
    """Carlini-Wagner L2 attack."""
    delta = torch.zeros_like(imgs, requires_grad=True)
    opt   = torch.optim.Adam([delta], lr=lr)
    best_adv  = imgs.clone()
    best_dist = torch.full((imgs.size(0),), float("inf"), device=imgs.device)
    for _ in range(steps):
        adv    = (imgs + delta).clamp(-1, 1)
        logits = model(adv)
        l2_d   = delta.view(delta.size(0), -1).norm(dim=1)
        oh     = F.one_hot(labels, num_classes=logits.size(1)).float()
        real   = (logits * oh).sum(1)
        other  = (logits * (1 - oh) - 1e4 * oh).max(1).values
        loss   = (l2_d + c * F.relu(real - other)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            fooled   = (logits.argmax(1) != labels)
            improved = fooled & (l2_d < best_dist)
            best_adv[improved]  = adv[improved].detach()
            best_dist[improved] = l2_d[improved].detach()
    return best_adv.detach()


# ─────────────────────────────────────────────────────────
# Adversarial training
# ─────────────────────────────────────────────────────────

def adv_train_epoch(model, loader, optimizer, device, epsilon, adv_ratio):
    """
    Each batch: keep (1-adv_ratio) clean images, replace adv_ratio fraction
    with FGSM adversarial examples.  Train on the mixed batch.
    Using FGSM for training is fast and provides generalisation to stronger
    attacks (PGD) — a well-established property of adversarial training.
    """
    model.train()
    total_loss = correct_clean = correct_adv = total = 0

    for imgs, labels in loader:
        imgs   = imgs.to(device)
        labels = labels.squeeze().long().to(device)

        # Split batch
        n_adv   = int(len(imgs) * adv_ratio)
        n_clean = len(imgs) - n_adv

        clean_imgs  = imgs[:n_clean]
        clean_lbls  = labels[:n_clean]
        adv_imgs_in = imgs[n_clean:]
        adv_lbls    = labels[n_clean:]

        # Generate adversarial examples for the adv portion
        adv_imgs = fgsm(model, adv_imgs_in, adv_lbls, epsilon)

        # Combine and forward
        mixed_imgs = torch.cat([clean_imgs, adv_imgs], dim=0)
        mixed_lbls = torch.cat([clean_lbls, adv_lbls], dim=0)

        optimizer.zero_grad()
        logits = model(mixed_imgs)
        loss   = F.cross_entropy(logits, mixed_lbls)
        loss.backward()
        optimizer.step()

        total_loss    += loss.item()
        preds          = logits.argmax(1)
        correct_clean += (preds[:n_clean] == clean_lbls).sum().item()
        correct_adv   += (preds[n_clean:] == adv_lbls).sum().item()
        total         += len(labels)

    n = len(loader)
    return total_loss / n, correct_clean / max(total * (1-adv_ratio), 1), correct_adv / max(total * adv_ratio, 1)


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
# Robustness evaluation helpers
# ─────────────────────────────────────────────────────────

def eval_under_attack(model, loader, attack_fn, device, n_batches=5):
    """Return accuracy under a given attack across n_batches."""
    model.eval()
    correct = total = 0
    for i, (imgs, labels) in enumerate(loader):
        if i >= n_batches: break
        imgs   = imgs.to(device)
        labels = labels.squeeze().long().to(device)
        adv    = attack_fn(model, imgs, labels)
        with torch.no_grad():
            correct += (model(adv).argmax(1) == labels).sum().item()
            total   += labels.size(0)
    return correct / max(total, 1)


def sweep_robustness(model, loader, attack_name, epsilons, device, n_batches=4):
    """Attack success rate at each epsilon."""
    rates = []
    for eps in epsilons:
        if attack_name == "fgsm":
            fn = lambda m, x, y: fgsm(m, x, y, eps)
        else:
            fn = lambda m, x, y: pgd(m, x, y, eps)
        adv_acc = eval_under_attack(model, loader, fn, device, n_batches)
        clean_acc_val = eval_under_attack(model, loader, lambda m,x,y: x.to(device), device, n_batches)
        # success rate = fraction of correctly-classified clean images that get fooled
        rates.append(max(0.0, (clean_acc_val - adv_acc) / max(clean_acc_val, 1e-6)))
    return rates


def per_class_eval(model, loader, attack_fn, device, n_batches=5):
    """Per-class accuracy under a given attack."""
    model.eval()
    clean_c = [0]*4; adv_c = [0]*4; total_c = [0]*4
    for i, (imgs, labels) in enumerate(loader):
        if i >= n_batches: break
        imgs   = imgs.to(device)
        labels = labels.squeeze().long().to(device)
        adv    = attack_fn(model, imgs, labels)
        with torch.no_grad():
            clean_preds = model(imgs).argmax(1)
            adv_preds   = model(adv).argmax(1)
        for c in range(4):
            m = (labels == c)
            total_c[c]  += m.sum().item()
            clean_c[c]  += (clean_preds[m] == labels[m]).sum().item()
            adv_c[c]    += (adv_preds[m]   == labels[m]).sum().item()
    ca = [clean_c[c]/max(total_c[c],1) for c in range(4)]
    aa = [adv_c[c] /max(total_c[c],1) for c in range(4)]
    return ca, aa


# ─────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────

def plot_adv_training_curves(history, path):
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].plot(history["loss"],       color="#378ADD", lw=1.8)
    axes[0].set_title("Training loss (adversarial)"); axes[0].set_xlabel("Epoch"); axes[0].grid(alpha=0.3)

    axes[1].plot(history["acc_clean"],  color="#4a7c59", lw=1.8, label="clean")
    axes[1].plot(history["acc_adv"],    color="#D85A30", lw=1.8, label="adversarial (FGSM)")
    axes[1].set_title("Train accuracy on mixed batch"); axes[1].set_xlabel("Epoch")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    axes[2].plot(history["val_clean"],  color="#378ADD", lw=1.8, label="clean val")
    axes[2].plot(history["val_adv"],    color="#D85A30", lw=1.8, label="adv val (FGSM)")
    axes[2].set_title("Validation accuracy"); axes[2].set_xlabel("Epoch")
    axes[2].legend(); axes[2].grid(alpha=0.3)

    plt.suptitle(f"Adversarial training  (ε={CFG['train_eps']}, mix={CFG['adv_ratio']*100:.0f}%)", fontsize=11)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved adv training curves -> {path}")


def plot_defense_comparison(std_rates, adv_rates, epsilons, attack_name, path):
    """Robustness curve: standard vs adversarially trained model."""
    fig, ax = plt.subplots(figsize=(8, 5))
    eps_px = [e * 255 for e in epsilons]
    label  = "FGSM" if attack_name == "fgsm" else "PGD (40 steps)"

    ax.plot(eps_px, [r*100 for r in std_rates], color="#D85A30", ls="-",
            marker="o", ms=5, lw=1.8, label=f"Standard model — {label}")
    ax.plot(eps_px, [r*100 for r in adv_rates], color="#4a7c59", ls="-",
            marker="s", ms=5, lw=1.8, label=f"Adversarially trained — {label}")

    ax.axhline(50, color="#888", ls="--", lw=0.8, alpha=0.5, label="50% threshold")
    ax.fill_between(eps_px,
                    [r*100 for r in std_rates],
                    [r*100 for r in adv_rates],
                    alpha=0.12, color="#4a7c59", label="Robustness gain")

    ax.set_xlabel("Epsilon (0–255 pixel scale)", fontsize=11)
    ax.set_ylabel("Attack success rate (%)", fontsize=11)
    ax.set_title(f"Defense comparison — {label} attack on OCTMNIST", fontsize=12)
    ax.set_ylim(0, 105); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved defense comparison -> {path}")


def plot_defense_per_class(std_clean, std_adv, adv_clean, adv_adv, path):
    """4-group bar chart comparing per-class accuracy across both models."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
    x, w = np.arange(4), 0.35

    for ax, clean, adv_acc, title in [
        (axes[0], std_clean, std_adv,  "Standard model"),
        (axes[1], adv_clean, adv_adv,  "Adversarially trained model"),
    ]:
        ax.bar(x - w/2, [v*100 for v in clean],   w, color=CLASS_COLORS,
               alpha=0.35, label="Clean",       edgecolor="none")
        ax.bar(x + w/2, [v*100 for v in adv_acc], w, color=CLASS_COLORS,
               alpha=1.0,  label="Under PGD",   edgecolor="none")
        for i, (ca, aa) in enumerate(zip(clean, adv_acc)):
            drop = (ca - aa) * 100
            ax.annotate(f"-{drop:.0f}%", xy=(i + w/2, aa*100 + 1.5),
                        ha="center", fontsize=8, color="#501313")
        ax.set_xticks(x); ax.set_xticklabels(CLASSES, fontsize=10)
        ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 115)
        ax.set_title(title, fontsize=11); ax.legend(fontsize=9); ax.grid(axis="y", alpha=0.3)

    plt.suptitle(f"Per-class robustness under PGD (ε={DEMO_EPS})", fontsize=12)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved per-class comparison -> {path}")


def plot_summary_comparison(rows, path):
    """Summary table: standard vs hardened model across all attacks."""
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.axis("off")
    cols = ["Model", "Attack", "ε", "Clean acc", "Adv acc", "Success rate", "Avg |δ|"]
    tbl  = ax.table(cellText=rows, colLabels=cols, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 2.0)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#E6F1FB")
        tbl[0, j].set_text_props(fontweight="bold", color="#0C447C")
    # Highlight adv-trained rows
    for row in range(1, len(rows)+1):
        if "Hardened" in rows[row-1][0]:
            for j in range(len(cols)):
                tbl[row, j].set_facecolor("#EAF3DE")
    plt.title("Attack comparison — standard vs adversarially trained model", fontsize=11, pad=16)
    plt.tight_layout(); plt.savefig(path, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  Saved summary comparison -> {path}")


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    torch.manual_seed(CFG["seed"])
    device = torch.device(CFG["device"])
    print(f"Device: {device}")
    os.makedirs(CFG["save_dir"],    exist_ok=True)
    os.makedirs(CFG["results_dir"], exist_ok=True)

    # ── Load data ─────────────────────────────────────────
    print("\nLoading data ...")
    train_dl, val_dl, test_dl = get_dataloaders(CFG)
    print(f"  Train: {len(train_dl.dataset)} | Val: {len(val_dl.dataset)} | Test: {len(test_dl.dataset)}")

    # ── Load standard model (already trained) ─────────────
    std_path = os.path.join(CFG["save_dir"], "octmnist_cnn.pth")
    if not os.path.exists(std_path):
        raise FileNotFoundError(f"Standard model not found at {std_path}. Run train_classifier.py first.")

    std_model = OCTClassifier(num_classes=4, image_size=CFG["image_size"]).to(device)
    std_model.load_state_dict(torch.load(std_path, map_location=device))
    std_model.eval()
    print(f"  Loaded standard model from {std_path}")

    std_test_acc = evaluate(std_model, test_dl, device)
    print(f"  Standard model test accuracy: {std_test_acc:.4f}")

    # ── Train hardened model from scratch ─────────────────
    print(f"\nAdversarial training  (ε={CFG['train_eps']}, "
          f"adv_ratio={CFG['adv_ratio']}, epochs={CFG['adv_epochs']}) ...")

    adv_model  = OCTClassifier(num_classes=4, image_size=CFG["image_size"]).to(device)
    optimizer  = optim.Adam(adv_model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    scheduler  = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=CFG["adv_epochs"])
    adv_path   = os.path.join(CFG["save_dir"], "octmnist_cnn_adv.pth")

    history  = {"loss":[], "acc_clean":[], "acc_adv":[], "val_clean":[], "val_adv":[]}
    best_val = 0.0

    for epoch in range(1, CFG["adv_epochs"] + 1):
        loss, acc_c, acc_a = adv_train_epoch(
            adv_model, train_dl, optimizer, device,
            CFG["train_eps"], CFG["adv_ratio"])
        scheduler.step()

        val_clean = evaluate(adv_model, val_dl, device)
        val_adv_fn = lambda m, x, y: fgsm(m, x, y, CFG["train_eps"])
        val_adv   = eval_under_attack(adv_model, val_dl, val_adv_fn, device, n_batches=3)

        history["loss"].append(round(loss,4))
        history["acc_clean"].append(round(acc_c,4))
        history["acc_adv"].append(round(acc_a,4))
        history["val_clean"].append(round(val_clean,4))
        history["val_adv"].append(round(val_adv,4))

        if val_clean > best_val:
            best_val = val_clean
            torch.save(adv_model.state_dict(), adv_path)

        print(f"  Epoch {epoch:3d}/{CFG['adv_epochs']}  loss={loss:.4f}  "
              f"clean={acc_c:.4f}  adv={acc_a:.4f}  "
              f"val_clean={val_clean:.4f}  val_adv={val_adv:.4f}"
              + (" <- best" if val_clean == best_val else ""))

    adv_model.load_state_dict(torch.load(adv_path, map_location=device))
    adv_test_acc = evaluate(adv_model, test_dl, device)
    print(f"\n  Hardened model test accuracy (clean): {adv_test_acc:.4f}")
    print(f"  Standard model test accuracy (clean): {std_test_acc:.4f}")

    # ── Robustness evaluation ──────────────────────────────
    print("\nEvaluating robustness (FGSM sweep) ...")
    std_fgsm_rates = sweep_robustness(std_model, test_dl, "fgsm", EVAL_EPSILONS, device)
    adv_fgsm_rates = sweep_robustness(adv_model, test_dl, "fgsm", EVAL_EPSILONS, device)

    print("Evaluating robustness (PGD sweep) ...")
    std_pgd_rates  = sweep_robustness(std_model, test_dl, "pgd",  EVAL_EPSILONS, device)
    adv_pgd_rates  = sweep_robustness(adv_model, test_dl, "pgd",  EVAL_EPSILONS, device)

    # ── Per-class evaluation under PGD ────────────────────
    print("Per-class evaluation under PGD ...")
    pgd_fn = lambda m, x, y: pgd(m, x, y, DEMO_EPS)
    std_clean_cls, std_adv_cls = per_class_eval(std_model, test_dl, pgd_fn, device)
    adv_clean_cls, adv_adv_cls = per_class_eval(adv_model, test_dl, pgd_fn, device)

    # ── Attack summary rows ────────────────────────────────
    print("CW evaluation ...")
    cw_fn = lambda m, x, y: cw_l2(m, x, y)

    def quick_attack_stats(model, loader, attack_fn, n_batches=3):
        model.eval()
        correct = fooled = total = 0
        total_pert = 0.0
        for i, (imgs, labels) in enumerate(loader):
            if i >= n_batches: break
            imgs   = imgs.to(device)
            labels = labels.squeeze().long().to(device)
            adv    = attack_fn(model, imgs, labels)
            with torch.no_grad():
                cp = model(imgs).argmax(1)
                ap = model(adv).argmax(1)
                correct += (cp == labels).sum().item()
                fooled  += ((cp == labels) & (ap != labels)).sum().item()
                total   += labels.size(0)
                total_pert += (adv - imgs).abs().mean().item()
        acc  = 1 - correct / max(total, 1)
        sr   = fooled / max(correct, 1)
        pert = total_pert / n_batches
        return acc, sr, pert

    summary_rows = []
    for model_name, model in [("Standard", std_model), ("Hardened", adv_model)]:
        for atk_name, fn, eps_str in [
            ("FGSM",         lambda m,x,y: fgsm(m,x,y,DEMO_EPS), f"{DEMO_EPS:.3f}"),
            ("PGD (40 steps)",lambda m,x,y: pgd(m,x,y,DEMO_EPS),  f"{DEMO_EPS:.3f}"),
            ("CW-L2",         lambda m,x,y: cw_l2(m,x,y),          "c=1.0"),
        ]:
            adv_acc, sr, pert = quick_attack_stats(model, test_dl, fn)
            clean_a = std_test_acc if model_name == "Standard" else adv_test_acc
            summary_rows.append([model_name, atk_name, eps_str,
                                  f"{clean_a:.1%}", f"{1-adv_acc:.1%}",
                                  f"{sr:.1%}", f"{pert:.4f}"])

    # ── Plots ──────────────────────────────────────────────
    plot_adv_training_curves(history,
        os.path.join(CFG["results_dir"], "adv_training_curves.png"))

    plot_defense_comparison(std_fgsm_rates, adv_fgsm_rates, EVAL_EPSILONS, "fgsm",
        os.path.join(CFG["results_dir"], "defense_comparison_fgsm.png"))

    plot_defense_comparison(std_pgd_rates, adv_pgd_rates, EVAL_EPSILONS, "pgd",
        os.path.join(CFG["results_dir"], "defense_comparison_pgd.png"))

    plot_defense_per_class(std_clean_cls, std_adv_cls, adv_clean_cls, adv_adv_cls,
        os.path.join(CFG["results_dir"], "defense_per_class.png"))

    plot_summary_comparison(summary_rows,
        os.path.join(CFG["results_dir"], "defense_summary_table.png"))

    # ── Save JSON report ───────────────────────────────────
    report = {
        "standard_model":  {"test_acc": round(std_test_acc, 4)},
        "hardened_model":  {"test_acc": round(adv_test_acc, 4)},
        "adv_training_config": {
            "epsilon": CFG["train_eps"],
            "adv_ratio": CFG["adv_ratio"],
            "epochs": CFG["adv_epochs"],
        },
        "fgsm_sweep": {
            "standard": list(zip(EVAL_EPSILONS, [round(r,4) for r in std_fgsm_rates])),
            "hardened": list(zip(EVAL_EPSILONS, [round(r,4) for r in adv_fgsm_rates])),
        },
        "pgd_sweep": {
            "standard": list(zip(EVAL_EPSILONS, [round(r,4) for r in std_pgd_rates])),
            "hardened": list(zip(EVAL_EPSILONS, [round(r,4) for r in adv_pgd_rates])),
        },
        "per_class_pgd": {
            "standard_clean": [round(v,4) for v in std_clean_cls],
            "standard_adv":   [round(v,4) for v in std_adv_cls],
            "hardened_clean": [round(v,4) for v in adv_clean_cls],
            "hardened_adv":   [round(v,4) for v in adv_adv_cls],
        },
        "classes": CLASSES,
    }

    rp = os.path.join(CFG["results_dir"], "defense_report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nDefense report saved -> {rp}")
    print("\nOutputs:")
    for fn in ["adv_training_curves.png", "defense_comparison_fgsm.png",
               "defense_comparison_pgd.png", "defense_per_class.png",
               "defense_summary_table.png"]:
        print(f"  results/{fn}")

    print(f"\nStandard model clean test acc : {std_test_acc:.4f}")
    print(f"Hardened model clean test acc : {adv_test_acc:.4f}")
    print("(Small clean accuracy drop is expected — the robustness/accuracy tradeoff)")


if __name__ == "__main__":
    main()
