"""
figure_comparison.py
=====================
Generates a single publication-ready figure showing one Drusen OCT scan
attacked by all four methods at ε=0.05:
  FGSM  — Fast Gradient Sign Method
  PGD   — Projected Gradient Descent (40 steps)
  CW-L2 — Carlini & Wagner L2
  Noise — Random uniform noise (baseline)

Layout (4 rows × 5 columns):
  Col 1: Original scan
  Col 2: Perturbation map (|δ|×10, magma)
  Col 3: Adversarial scan
  Col 4: Saliency — clean   (hot colormap)
  Col 5: Saliency — after attack

Each row also shows: predicted class, confidence, PSNR, L∞

Output:
  figures/figure_attack_comparison.pdf   (for paper — vector)
  figures/figure_attack_comparison.png   (for slides — raster 300dpi)

Usage:
    python train_classifier.py    # must have run this first
    python figure_comparison.py
"""

import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.transforms as transforms
import medmnist
from medmnist import INFO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ─────────────────────────────────────────────────────────
# Config — must match train_classifier.py
# ─────────────────────────────────────────────────────────

IMAGE_SIZE   = 28
MODEL_PATH   = "./saved_model/octmnist_cnn.pth"
DEVICE       = torch.device("cpu")
CLASSES      = ["CNV", "DME", "Drusen", "Normal"]

# The verified sample
TARGET_CLASS = 2       # Drusen
SAMPLE_IDX   = 0       # index within the Drusen test samples
EPSILON      = 0.05    # must match paper

OUTPUT_DIR   = "./figures"


# ─────────────────────────────────────────────────────────
# Model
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
            nn.Linear(128 * feat_size * feat_size, 256),
            nn.ReLU(inplace=True), nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )
    def forward(self, x): return self.classifier(self.features(x))


# ─────────────────────────────────────────────────────────
# Attacks
# ─────────────────────────────────────────────────────────

def fgsm(model, img, label, epsilon):
    x = img.clone().detach().requires_grad_(True)
    F.cross_entropy(model(x), torch.tensor([label])).backward()
    return (img + epsilon * x.grad.sign()).clamp(-1, 1).detach()


def pgd(model, img, label, epsilon, alpha=None, steps=40):
    if alpha is None:
        alpha = epsilon / 10
    y   = torch.tensor([label])
    adv = (img.clone().detach() +
           torch.empty_like(img).uniform_(-epsilon, epsilon)).clamp(-1, 1)
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        F.cross_entropy(model(adv), y).backward()
        with torch.no_grad():
            adv = img + (adv + alpha * adv.grad.sign() - img).clamp(-epsilon, epsilon)
            adv = adv.clamp(-1, 1)
    return adv.detach()


def cw_l2(model, img, label, c=1.0, steps=100, lr=0.01):
    y     = torch.tensor([label])
    x     = img.clone().detach()
    delta = torch.zeros_like(x, requires_grad=True)
    opt   = torch.optim.Adam([delta], lr=lr)
    best_adv  = x.clone()
    best_dist = torch.tensor([float("inf")])
    for _ in range(steps):
        adv    = (x + delta).clamp(-1, 1)
        logits = model(adv)
        l2_d   = delta.view(-1).norm()
        oh     = F.one_hot(y, num_classes=logits.size(1)).float()
        real   = (logits * oh).sum()
        other  = (logits * (1 - oh) - 1e4 * oh).max()
        loss   = l2_d + c * F.relu(real - other)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            if logits.argmax(1).item() != label and l2_d.item() < best_dist.item():
                best_adv  = adv.detach().clone()
                best_dist = l2_d.detach().clone()
    return best_adv.detach()


def random_noise(img, epsilon):
    return (img + torch.empty_like(img).uniform_(-epsilon, epsilon)).clamp(-1, 1).detach()


# ─────────────────────────────────────────────────────────
# Saliency map
# ─────────────────────────────────────────────────────────

def saliency(model, img, pred_class):
    """Vanilla gradient saliency — |d(score_c)/d(x)|, normalised to [0,1]."""
    model.eval()
    x = img.clone().detach().requires_grad_(True)
    logits = model(x)
    model.zero_grad()
    logits[0, pred_class].backward()
    sal = x.grad.data.abs().squeeze().numpy()
    return (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)


# ─────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────

def metrics(orig, adv):
    delta = (adv - orig).squeeze()
    linf  = delta.abs().max().item()
    l2    = delta.norm(p=2).item()
    mse   = (delta ** 2).mean().item()
    psnr  = float("inf") if mse < 1e-10 else 10 * np.log10(1 / mse)
    return linf, l2, psnr


# ─────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────

def load_sample(class_idx, sample_idx):
    info      = INFO["octmnist"]
    DataClass = getattr(medmnist, info["python_class"])
    tfm = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    ds     = DataClass(split="test", download=True, transform=tfm, size=IMAGE_SIZE)
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False, num_workers=0)
    all_imgs, all_labels = next(iter(loader))
    all_labels = all_labels.squeeze().long()

    # Get indices for this class
    indices = (all_labels == class_idx).nonzero(as_tuple=True)[0].tolist()
    idx     = indices[sample_idx]
    img     = all_imgs[idx].unsqueeze(0)    # (1,1,H,W)
    label   = all_labels[idx].item()
    return img, label


# ─────────────────────────────────────────────────────────
# Figure
# ─────────────────────────────────────────────────────────

def denorm(t):
    return (t * 0.5 + 0.5).clamp(0, 1).squeeze().numpy()


def make_figure(model, img, label):
    """
    4 rows (attacks) × 5 columns:
      Original | Perturbation map | Adversarial | Saliency clean | Saliency adv
    """
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # ── Run all attacks ───────────────────────────────────
    print("Running attacks ...")
    adv_fgsm  = fgsm(model, img, label, EPSILON)
    print("  FGSM done")
    adv_pgd   = pgd(model, img, label, EPSILON)
    print("  PGD done")
    adv_cw    = cw_l2(model, img, label)
    print("  CW-L2 done")
    adv_noise = random_noise(img, EPSILON)
    print("  Random noise done")

    attacks = [
        ("FGSM",          adv_fgsm,  f"\u03b5={EPSILON:.2f}"),
        ("PGD (40 steps)", adv_pgd,  f"\u03b5={EPSILON:.2f}"),
        ("CW-L2",          adv_cw,   "c=1.0"),
        ("Random noise",   adv_noise, f"\u03b5={EPSILON:.2f}  (baseline)"),
    ]

    # ── Clean prediction ──────────────────────────────────
    with torch.no_grad():
        clean_logits = model(img)
        clean_probs  = F.softmax(clean_logits, dim=1).squeeze()
        clean_pred   = clean_logits.argmax(1).item()
    sal_clean = saliency(model, img, clean_pred)

    # ── Layout ────────────────────────────────────────────
    NCOLS = 5
    NROWS = 4
    fig   = plt.figure(figsize=(14, 11))
    fig.patch.set_facecolor("white")

    # Column headers
    col_titles = [
        "Original scan",
        "Perturbation map\n(|δ|×10)",
        "Adversarial scan",
        "Saliency — clean\n(where model attends)",
        "Saliency — after attack\n(attention shift)",
    ]

    outer = gridspec.GridSpec(
        NROWS + 1, NCOLS,
        figure=fig,
        hspace=0.55, wspace=0.12,
        top=0.93, bottom=0.04, left=0.10, right=0.98
    )

    # Draw column headers
    for col, title in enumerate(col_titles):
        ax = fig.add_subplot(outer[0, col])
        ax.text(0.5, 0.5, title, ha="center", va="center",
                fontsize=8.5, fontweight="bold",
                transform=ax.transAxes, wrap=True)
        ax.axis("off")

    # Draw rows
    for row, (atk_name, adv, eps_str) in enumerate(attacks):
        with torch.no_grad():
            adv_logits = model(adv)
            adv_probs  = F.softmax(adv_logits, dim=1).squeeze()
            adv_pred   = adv_logits.argmax(1).item()

        linf, l2, psnr = metrics(img, adv)
        sal_adv = saliency(model, adv, adv_pred)

        orig_np = denorm(img)
        adv_np  = denorm(adv)
        pert_np = np.abs((adv - img).squeeze().numpy()) * 10
        pert_np = np.clip(pert_np, 0, 1)

        succeeded = (adv_pred != label)
        verdict   = f"{CLASSES[adv_pred]} \u2717" if succeeded else f"{CLASSES[adv_pred]} \u2713"
        conf      = adv_probs[adv_pred].item() * 100

        # Row label on left
        ax_lbl = fig.add_subplot(outer[row + 1, :])
        ax_lbl.set_visible(False)

        # Col 0: original (only first row)
        ax0 = fig.add_subplot(outer[row + 1, 0])
        ax0.imshow(orig_np, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax0.set_ylabel(atk_name, fontsize=9, fontweight="bold",
                       rotation=90, labelpad=6, va="center")
        ax0.set_xticks([]); ax0.set_yticks([])
        for spine in ax0.spines.values(): spine.set_linewidth(0.5)

        # Col 1: perturbation map
        ax1 = fig.add_subplot(outer[row + 1, 1])
        ax1.imshow(pert_np, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
        ax1.set_title(f"L\u221e={linf:.4f}  PSNR={psnr:.1f}dB",
                      fontsize=7, pad=3, color="#444")
        ax1.set_xticks([]); ax1.set_yticks([])
        for spine in ax1.spines.values(): spine.set_linewidth(0.5)

        # Col 2: adversarial image
        ax2 = fig.add_subplot(outer[row + 1, 2])
        border_col = "#c0392b" if succeeded else "#27ae60"
        ax2.imshow(adv_np, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax2.set_title(f"Pred: {verdict}  ({conf:.1f}%)",
                      fontsize=8, pad=3,
                      color=border_col, fontweight="bold")
        ax2.set_xticks([]); ax2.set_yticks([])
        for spine in ax2.spines.values():
            spine.set_linewidth(2.0)
            spine.set_edgecolor(border_col)

        # Col 3: saliency clean
        ax3 = fig.add_subplot(outer[row + 1, 3])
        ax3.imshow(sal_clean, cmap="hot", vmin=0, vmax=1, interpolation="nearest")
        ax3.set_title(f"Pred: {CLASSES[clean_pred]}  ({clean_probs[clean_pred]*100:.1f}%)",
                      fontsize=7, pad=3, color="#333")
        ax3.set_xticks([]); ax3.set_yticks([])
        for spine in ax3.spines.values(): spine.set_linewidth(0.5)

        # Col 4: saliency after attack
        ax4 = fig.add_subplot(outer[row + 1, 4])
        ax4.imshow(sal_adv, cmap="hot", vmin=0, vmax=1, interpolation="nearest")
        ax4.set_title(f"Pred: {verdict}  ({conf:.1f}%)",
                      fontsize=7, pad=3, color=border_col)
        ax4.set_xticks([]); ax4.set_yticks([])
        for spine in ax4.spines.values():
            spine.set_linewidth(1.5 if succeeded else 0.5)
            spine.set_edgecolor(border_col)

    # ── Overall title ─────────────────────────────────────
    true_conf = clean_probs[label].item() * 100
    fig.suptitle(
        f"Adversarial attacks on a Drusen OCT scan  "
        f"(true class: Drusen, clean confidence: {true_conf:.1f}%,  \u03b5={EPSILON:.2f})\n"
        f"Red border = attack successful (misclassification).  "
        f"Saliency maps show where the model attends (bright = high influence).",
        fontsize=9, y=0.98, color="#222"
    )

    # ── Save ─────────────────────────────────────────────
    pdf_path = os.path.join(OUTPUT_DIR, "figure_attack_comparison.pdf")
    png_path = os.path.join(OUTPUT_DIR, "figure_attack_comparison.png")
    fig.savefig(pdf_path, dpi=150, bbox_inches="tight", facecolor="white")
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\nSaved:")
    print(f"  {pdf_path}  (use this in your paper)")
    print(f"  {png_path}  (use this in slides)")


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model not found at {MODEL_PATH}. Run train_classifier.py first.")

    print(f"Loading model from {MODEL_PATH} ...")
    model = OCTClassifier(num_classes=4, image_size=IMAGE_SIZE).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    print(f"Loading sample: class={CLASSES[TARGET_CLASS]}, "
          f"index={SAMPLE_IDX}, epsilon={EPSILON} ...")
    img, label = load_sample(TARGET_CLASS, SAMPLE_IDX)
    print(f"  Label: {CLASSES[label]}")

    # Verify clean prediction
    with torch.no_grad():
        pred = model(img).argmax(1).item()
    print(f"  Clean prediction: {CLASSES[pred]} "
          f"{'OK' if pred == label else 'WARNING: already misclassified'}")

    make_figure(model, img, label)


if __name__ == "__main__":
    main()
