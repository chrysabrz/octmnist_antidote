"""
OCTMNIST Adversarial Attack Simulator — attack_simulator.py
=============================================================
Loads the trained OCTClassifier and runs three attacks:
  FGSM         — Fast Gradient Sign Method (Goodfellow et al. 2014)
  PGD          — Projected Gradient Descent (Madry et al. 2018)
  CW-L2        — Carlini & Wagner L2 (Carlini & Wagner 2017)
  Random noise — Unstructured baseline (no gradient, uniform noise)

Outputs:
  results/fgsm_panel.png          - image grid + confidence bars
  results/pgd_panel.png
  results/cw_panel.png
  results/noise_panel.png         - random noise baseline panel
  results/robustness_curve.png    - attack success vs epsilon (4 curves)
  results/per_class_robustness.png
  results/summary_table.png
  results/attack_report.json

Usage:
    python train_classifier.py    # train model first
    python attack_simulator.py    # then run attacks
"""

import os, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as transforms
import medmnist
from medmnist import INFO
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap

# ─────────────────────────────────────────────────────────
# Config  (image_size must match train_classifier.py)
# ─────────────────────────────────────────────────────────

CFG = {
    "data_flag":  "octmnist",
    "image_size": 28,
    "batch_size": 64,
    "save_dir":   "./saved_model",
    "results_dir":"./results",
    "device":     "cuda" if torch.cuda.is_available() else "cpu",
}

CLASSES      = ["CNV", "DME", "Drusen", "Normal"]
CLASS_COLORS = ["#D85A30", "#378ADD", "#639922", "#7F77DD"]
PERT_CMAP    = LinearSegmentedColormap.from_list("pert", ["#185FA5", "#ffffff", "#A32D2D"])

DEMO_EPS      = 0.05
EPSILON_SWEEP = [0.0, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.16, 0.20]


# ─────────────────────────────────────────────────────────
# Model  (must match train_classifier.py exactly)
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
        feat_size = image_size // 2 // 2 // 2  # after 3 MaxPool2d(2)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * feat_size * feat_size, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )
    def forward(self, x): return self.classifier(self.features(x))


# ─────────────────────────────────────────────────────────
# Synthetic data fallback (same generator as train_classifier.py)
# ─────────────────────────────────────────────────────────

def make_synthetic_oct(n_per_class, size, seed=0):
    rng = np.random.default_rng(seed)
    imgs, labels = [], []
    for c in range(4):
        for _ in range(n_per_class):
            img = (rng.random((size, size)) * 0.12 + 0.08).astype(np.float32)
            if c == 0:
                y = int(size * 0.44); h = max(2, size // 16)
                img[y:y+h, :] += (rng.random((h, size)) * 0.5 + 0.35).astype(np.float32)
            elif c == 1:
                for x in range(size):
                    y = int(np.clip(size * 0.5 + np.sin(x * 0.25) * size * 0.07, 1, size - 2))
                    img[y-1:y+2, x] += 0.45
                for _ in range(5):
                    sy = int(rng.integers(size//4, 3*size//4))
                    sx = int(rng.integers(size//4, 3*size//4))
                    r  = max(2, size // 10)
                    for dy in range(-r, r+1):
                        for dx in range(-r, r+1):
                            if dx*dx + dy*dy < r*r:
                                img[int(np.clip(sy+dy, 0, size-1)),
                                    int(np.clip(sx+dx, 0, size-1))] += 0.5
            elif c == 2:
                for k in range(5):
                    cx, cy = int((k+0.5)*size/5), int(size*0.54)
                    r = max(2, size//12)
                    for dy in range(-r, r+1):
                        for dx in range(-r, r+1):
                            d2 = dx*dx+dy*dy
                            if d2 < r*r:
                                img[int(np.clip(cy+dy, 0, size-1)),
                                    int(np.clip(cx+dx, 0, size-1))] += float(0.55*np.exp(-d2/(r*r)))
            else:
                y = int(size*0.5); h = max(2, size//16)
                img[y:y+h, :] += 0.38
            imgs.append(np.clip(img, 0, 1)[np.newaxis])
            labels.append(c)
    return np.stack(imgs).astype(np.float32), np.array(labels, dtype=np.int64)


class SyntheticOCT(Dataset):
    def __init__(self, imgs, labels):
        self.imgs   = torch.from_numpy(imgs) * 2.0 - 1.0
        self.labels = torch.from_numpy(labels)
    def __len__(self): return len(self.labels)
    def __getitem__(self, idx): return self.imgs[idx], self.labels[idx].unsqueeze(0)


def get_test_loader(cfg):
    size      = cfg["image_size"]
    info      = INFO[cfg["data_flag"]]
    DataClass = getattr(medmnist, info["python_class"])
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    ds = DataClass(split="test", download=True, transform=tfm, size=size)
    return DataLoader(ds, batch_size=cfg["batch_size"], shuffle=False, num_workers=0)

# ─────────────────────────────────────────────────────────
# Attacks
# ─────────────────────────────────────────────────────────

def fgsm(model, imgs, labels, epsilon, device):
    """
    Fast Gradient Sign Method.
    x_adv = x + epsilon * sign( grad_x L(f(x), y) )
    Single step — fast but weaker than iterative methods.
    """
    x = imgs.clone().detach().to(device).requires_grad_(True)
    y = labels.to(device)
    F.cross_entropy(model(x), y).backward()
    return (x.detach() + epsilon * x.grad.sign()).clamp(-1, 1).detach()


def pgd(model, imgs, labels, epsilon, alpha=None, steps=40, device="cpu"):
    """
    Projected Gradient Descent.
    Iterative FGSM with random start and L-inf projection at each step.
    Stronger than FGSM — industry standard for adversarial robustness evaluation.
    """
    if alpha is None:
        alpha = epsilon / 10
    y   = labels.to(device)
    adv = (imgs.clone().detach().to(device) +
           torch.empty_like(imgs).uniform_(-epsilon, epsilon).to(device)).clamp(-1, 1)
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        F.cross_entropy(model(adv), y).backward()
        with torch.no_grad():
            adv = adv + alpha * adv.grad.sign()
            adv = imgs.to(device) + (adv - imgs.to(device)).clamp(-epsilon, epsilon)
            adv = adv.clamp(-1, 1)
    return adv.detach()


def cw_l2(model, imgs, labels, c=1.0, steps=100, lr=0.01, device="cpu"):
    """
    Carlini & Wagner L2 attack (untargeted).
    Minimises:  ||delta||_2  +  c * hinge_loss(f(x+delta), y)
    Finds minimal perturbation that causes misclassification — harder to detect.
    """
    y    = labels.to(device)
    x    = imgs.to(device)
    delta = torch.zeros_like(x, requires_grad=True)
    opt  = torch.optim.Adam([delta], lr=lr)
    best_adv  = x.clone()
    best_dist = torch.full((x.size(0),), float("inf"), device=device)

    for _ in range(steps):
        adv    = (x + delta).clamp(-1, 1)
        logits = model(adv)
        l2_d   = delta.view(delta.size(0), -1).norm(dim=1)
        oh     = F.one_hot(y, num_classes=logits.size(1)).float()
        real   = (logits * oh).sum(1)
        other  = (logits * (1 - oh) - 1e4 * oh).max(1).values
        loss   = (l2_d + c * F.relu(real - other)).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            fooled   = (logits.argmax(1) != y)
            improved = fooled & (l2_d < best_dist)
            best_adv[improved]  = adv[improved].detach()
            best_dist[improved] = l2_d[improved].detach()
    return best_adv.detach()




def random_noise(model, imgs, labels, epsilon, device="cpu"):
    """
    Random uniform noise baseline — not a real adversarial attack.
    Adds noise sampled uniformly from [-epsilon, +epsilon] to every pixel.
    No gradient information used whatsoever.
    Purpose: baseline to show that structured adversarial attacks are
    fundamentally more dangerous than unstructured noise at the same budget.
    Expected result: much lower success rate than FGSM/PGD at same epsilon.
    """
    noise = torch.empty_like(imgs).uniform_(-epsilon, epsilon)
    return (imgs.to(device) + noise.to(device)).clamp(-1, 1).detach()

# ─────────────────────────────────────────────────────────
# Batch runner
# ─────────────────────────────────────────────────────────

def run_attack(model, imgs, labels, attack, epsilon, device):
    """Return (adv, clean_preds, adv_preds, probs_clean, probs_adv)."""
    model.eval()
    imgs   = imgs.to(device)
    labels = labels.squeeze().long()
    with torch.no_grad():
        pc = F.softmax(model(imgs), dim=1).cpu()
        cp = pc.argmax(1)
    adv = {"fgsm":  lambda: fgsm(model, imgs, labels, epsilon, device),
           "pgd":   lambda: pgd(model, imgs, labels, epsilon, device=device),
           "cw":    lambda: cw_l2(model, imgs, labels, device=device),
           "noise": lambda: random_noise(model, imgs, labels, epsilon, device)}[attack]()
    with torch.no_grad():
        pa = F.softmax(model(adv), dim=1).cpu()
        ap = pa.argmax(1)
    return adv.cpu(), cp, ap, pc, pa


@torch.no_grad()
def clean_accuracy(model, loader, device):
    model.eval()
    correct = total = 0
    for imgs, labels in loader:
        imgs, labels = imgs.to(device), labels.squeeze().long().to(device)
        correct += (model(imgs).argmax(1) == labels).sum().item()
        total   += labels.size(0)
    return correct / total


def sweep_success(model, loader, attack, epsilons, device, n_batches=3):
    rates = []
    for eps in epsilons:
        fooled = correct_clean = 0
        for i, (imgs, labels) in enumerate(loader):
            if i >= n_batches: break
            labels = labels.squeeze().long()
            _, cp, ap, _, _ = run_attack(model, imgs, labels, attack, eps, device)
            mask = (cp == labels)
            fooled        += (ap[mask] != labels[mask]).sum().item()
            correct_clean += mask.sum().item()
        rates.append(fooled / max(correct_clean, 1))
    return rates


def per_class_drop(model, loader, attack, epsilon, device, n_batches=3):
    clean_c = [0]*4; adv_c = [0]*4; total_c = [0]*4
    for i, (imgs, labels) in enumerate(loader):
        if i >= n_batches: break
        labels = labels.squeeze().long()
        _, cp, ap, _, _ = run_attack(model, imgs, labels, attack, epsilon, device)
        for c in range(4):
            m = (labels == c)
            total_c[c]  += m.sum().item()
            clean_c[c]  += (cp[m] == labels[m]).sum().item()
            adv_c[c]    += (ap[m] == labels[m]).sum().item()
    ca = [clean_c[c]/max(total_c[c],1) for c in range(4)]
    aa = [adv_c[c] /max(total_c[c],1) for c in range(4)]
    return ca, aa


# ─────────────────────────────────────────────────────────
# Visualisation
# ─────────────────────────────────────────────────────────

def denorm(t): return (t * 0.5 + 0.5).clamp(0, 1)


def plot_panel(imgs, labels, adv, cp, ap, pc, pa, attack, epsilon, path, n=6):
    """
    For n samples: original | perturbation map | adversarial image
    with grouped confidence bars below each triplet.
    """
    n = min(n, len(labels))
    fig = plt.figure(figsize=(15, 4.2 * ((n+1)//2)))
    outer = gridspec.GridSpec((n+1)//2, 2, hspace=0.7, wspace=0.35)

    for idx in range(n):
        inner = gridspec.GridSpecFromSubplotSpec(
            2, 3, subplot_spec=outer[idx//2, idx%2], hspace=0.1, wspace=0.35)

        orig  = denorm(imgs[idx]).squeeze().numpy()
        advi  = denorm(adv[idx]).squeeze().numpy()
        pert  = (adv[idx] - imgs[idx]).squeeze().numpy()
        tl    = labels[idx].item()
        pl    = ap[idx].item()

        for col, (im, title) in enumerate([
            (orig,           f"Original [{CLASSES[tl]}]"),
            (np.abs(pert)*5, f"Perturbation (|δ|×5)"),
            (advi,           f"Adversarial → [{CLASSES[pl]}]"),
        ]):
            ax = fig.add_subplot(inner[0, col])
            kw = dict(vmin=0, vmax=1)
            ax.imshow(im, cmap=PERT_CMAP if col==1 else "gray", **kw)
            colour = ("black" if col < 2 else
                      "#27500A" if pl == tl else "#A32D2D")
            ax.set_title(title, fontsize=7.5, color=colour)
            ax.axis("off")

        ax_b = fig.add_subplot(inner[1, :])
        x, w = np.arange(4), 0.35
        ax_b.bar(x-w/2, pc[idx].numpy(), w,
                 color=["#B5D4F4" if i!=tl else "#378ADD" for i in range(4)],
                 label="Clean", edgecolor="none")
        ax_b.bar(x+w/2, pa[idx].numpy(), w,
                 color=["#F5C4B3" if i!=pl else "#D85A30" for i in range(4)],
                 label="Adversarial", edgecolor="none")
        ax_b.set_xticks(x); ax_b.set_xticklabels(CLASSES, fontsize=7)
        ax_b.set_ylim(0, 1.15); ax_b.tick_params(labelsize=7)
        ax_b.axvline(tl, color="#555", lw=0.8, ls="--", alpha=0.5)
        if idx == 0: ax_b.legend(fontsize=7, loc="upper right")

    tag = {"fgsm":"FGSM","pgd":"PGD (40 steps)","cw":"CW-L2","noise":"Random noise (baseline)"}[attack]
    eps_str = ("c=1.0, 100 steps" if attack == "cw"
               else f"ε={epsilon:.3f} (unstructured)" if attack == "noise"
               else f"ε={epsilon:.3f}")
    fig.suptitle(f"{tag} attack  ({eps_str})  —  "
                 "blue=clean confidence, red=adversarial confidence",
                 fontsize=9, y=1.01)
    plt.savefig(path, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  Saved panel -> {path}")


def plot_robustness_curve(sweep, epsilons, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    styles = {"fgsm":  ("#378ADD", "-",  "o", "FGSM"),
              "pgd":   ("#D85A30", "-",  "s", "PGD (40 steps)"),
              "noise": ("#888888", "--", "^", "Random noise (baseline)")}
    for name, rates in sweep.items():
        c, ls, mk, lbl = styles[name]
        ax.plot([e*255 for e in epsilons], [r*100 for r in rates],
                color=c, ls=ls, marker=mk, ms=5, lw=1.8, label=lbl)
    ax.axhline(50, color="#888", ls="--", lw=0.8, alpha=0.5, label="50% threshold")
    ax.set_xlabel("Epsilon (0–255 pixel scale)"); ax.set_ylabel("Attack success rate (%)")
    ax.set_title("Robustness curve — OCTMNIST classifier"); ax.set_ylim(0, 105)
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved robustness curve -> {path}")


def plot_per_class(clean_acc, adv_acc, attack, epsilon, path):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    x, w = np.arange(4), 0.35
    ax.bar(x-w/2, [v*100 for v in clean_acc], w, color=CLASS_COLORS,
           alpha=0.35, label="Clean accuracy", edgecolor="none")
    ax.bar(x+w/2, [v*100 for v in adv_acc],   w, color=CLASS_COLORS,
           alpha=1.0, label="Adversarial accuracy", edgecolor="none")
    for i, (ca, aa) in enumerate(zip(clean_acc, adv_acc)):
        drop = (ca - aa) * 100
        ax.annotate(f"-{drop:.0f}%", xy=(i+w/2, aa*100+1.5),
                    ha="center", fontsize=8, color="#A32D2D")
    ax.set_xticks(x); ax.set_xticklabels(CLASSES, fontsize=10)
    ax.set_ylabel("Accuracy (%)"); ax.set_ylim(0, 115)
    tag = {"fgsm":"FGSM","pgd":"PGD","cw":"CW-L2"}[attack]
    eps_str = f"ε={epsilon:.3f}" if attack != "cw" else "c=1.0"
    ax.set_title(f"Per-class accuracy drop — {tag} ({eps_str})")
    ax.legend(); ax.grid(axis="y", alpha=0.3)
    plt.tight_layout(); plt.savefig(path, dpi=120); plt.close()
    print(f"  Saved per-class robustness -> {path}")


def plot_summary_table(rows, path):
    fig, ax = plt.subplots(figsize=(9, 2.5))
    ax.axis("off")
    cols = ["Attack", "Epsilon", "Clean acc", "Adv acc", "Success rate", "Avg |δ|"]
    data = [[r["attack"], r["eps"], f"{r['clean']:.1%}", f"{r['adv']:.1%}",
             f"{r['sr']:.1%}", f"{r['pert']:.4f}"] for r in rows]
    tbl = ax.table(cellText=data, colLabels=cols, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.9)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#E6F1FB")
        tbl[0, j].set_text_props(fontweight="bold", color="#0C447C")
    plt.title("Attack summary — OCTMNIST", fontsize=11, pad=14)
    plt.tight_layout(); plt.savefig(path, dpi=120, bbox_inches="tight"); plt.close()
    print(f"  Saved summary table -> {path}")


# ─────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────

def main():
    device = torch.device(CFG["device"])
    print(f"Device: {device}")
    os.makedirs(CFG["results_dir"], exist_ok=True)

    model_path = os.path.join(CFG["save_dir"], "octmnist_cnn.pth")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}. Run train_classifier.py first.")

    model = OCTClassifier(num_classes=4, image_size=CFG["image_size"]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"Loaded model from {model_path}")

    loader  = get_test_loader(CFG)
    c_acc   = clean_accuracy(model, loader, device)
    print(f"Clean test accuracy: {c_acc:.4f}")

    batch_imgs, batch_labels = next(iter(loader))
    batch_labels = batch_labels.squeeze().long()

    summary = []

    # ── FGSM ──────────────────────────────────────────────
    print("\nFGSM ...")
    adv, cp, ap, pc, pa = run_attack(model, batch_imgs, batch_labels, "fgsm", DEMO_EPS, device)
    plot_panel(batch_imgs, batch_labels, adv, cp, ap, pc, pa, "fgsm", DEMO_EPS,
               os.path.join(CFG["results_dir"], "fgsm_panel.png"))
    sr = ((cp == batch_labels) & (ap != batch_labels)).float().sum().item() / \
         max((cp == batch_labels).sum().item(), 1)
    summary.append({"attack":"FGSM", "eps":f"{DEMO_EPS:.3f}", "clean":c_acc,
                    "adv":(ap==batch_labels).float().mean().item(),
                    "sr":sr, "pert":(adv-batch_imgs).abs().mean().item()})

    # ── PGD ───────────────────────────────────────────────
    print("PGD (40 steps) ...")
    adv2, cp2, ap2, pc2, pa2 = run_attack(model, batch_imgs, batch_labels, "pgd", DEMO_EPS, device)
    plot_panel(batch_imgs, batch_labels, adv2, cp2, ap2, pc2, pa2, "pgd", DEMO_EPS,
               os.path.join(CFG["results_dir"], "pgd_panel.png"))
    sr2 = ((cp2==batch_labels) & (ap2!=batch_labels)).float().sum().item() / \
          max((cp2==batch_labels).sum().item(), 1)
    summary.append({"attack":"PGD (40 steps)", "eps":f"{DEMO_EPS:.3f}", "clean":c_acc,
                    "adv":(ap2==batch_labels).float().mean().item(),
                    "sr":sr2, "pert":(adv2-batch_imgs).abs().mean().item()})

    # ── CW-L2 ─────────────────────────────────────────────
    print("CW-L2 (100 steps, first 32 samples) ...")
    b_imgs32, b_lbl32 = batch_imgs[:32], batch_labels[:32]
    adv3, cp3, ap3, pc3, pa3 = run_attack(model, b_imgs32, b_lbl32, "cw", 0.0, device)
    plot_panel(b_imgs32, b_lbl32, adv3, cp3, ap3, pc3, pa3, "cw", 0.0,
               os.path.join(CFG["results_dir"], "cw_panel.png"))
    sr3 = ((cp3==b_lbl32) & (ap3!=b_lbl32)).float().sum().item() / \
          max((cp3==b_lbl32).sum().item(), 1)
    summary.append({"attack":"CW-L2", "eps":"c=1.0", "clean":c_acc,
                    "adv":(ap3==b_lbl32).float().mean().item(),
                    "sr":sr3, "pert":(adv3-b_imgs32).abs().mean().item()})

    # ── Random noise baseline ────────────────────────────
    print("\nRandom noise baseline ...")
    adv_n, cp_n, ap_n, pc_n, pa_n = run_attack(model, batch_imgs, batch_labels, "noise", DEMO_EPS, device)
    plot_panel(batch_imgs, batch_labels, adv_n, cp_n, ap_n, pc_n, pa_n, "noise", DEMO_EPS,
               os.path.join(CFG["results_dir"], "noise_panel.png"))
    sr_n = ((cp_n==batch_labels) & (ap_n!=batch_labels)).float().sum().item() / \
           max((cp_n==batch_labels).sum().item(), 1)
    summary.append({"attack":"Random noise", "eps":f"{DEMO_EPS:.3f}", "clean":c_acc,
                    "adv":(ap_n==batch_labels).float().mean().item(),
                    "sr":sr_n, "pert":(adv_n-batch_imgs).abs().mean().item()})

    # ── Robustness sweep ──────────────────────────────────
    print("\nEpsilon sweep (FGSM + PGD + noise) ...")
    sweep = {}
    for atk in ["fgsm", "pgd", "noise"]:
        print(f"  {atk.upper()} ...")
        sweep[atk] = sweep_success(model, loader, atk, EPSILON_SWEEP, device, n_batches=3)
    plot_robustness_curve(sweep, EPSILON_SWEEP,
                          os.path.join(CFG["results_dir"], "robustness_curve.png"))

    # ── Per-class robustness ──────────────────────────────
    print("\nPer-class robustness (PGD) ...")
    ca_cls, aa_cls = per_class_drop(model, loader, "pgd", DEMO_EPS, device, n_batches=3)
    plot_per_class(ca_cls, aa_cls, "pgd", DEMO_EPS,
                   os.path.join(CFG["results_dir"], "per_class_robustness.png"))

    # ── Summary ───────────────────────────────────────────
    plot_summary_table(summary, os.path.join(CFG["results_dir"], "summary_table.png"))

    report = {
        "clean_accuracy": round(c_acc, 4),
        "attacks": [{**r, "clean":round(r["clean"],4),
                        "adv":round(r["adv"],4), "sr":round(r["sr"],4),
                        "pert":round(r["pert"],4)} for r in summary],
        "epsilon_sweep": {atk: list(zip(EPSILON_SWEEP, [round(v,4) for v in rates]))
                          for atk, rates in sweep.items()},
        "per_class_clean_pgd": [round(v,4) for v in ca_cls],
        "per_class_adv_pgd":   [round(v,4) for v in aa_cls],
    }
    rp = os.path.join(CFG["results_dir"], "attack_report.json")
    with open(rp, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nReport saved -> {rp}")
    print("\nOutputs in ./results/:")
    for f in ["fgsm_panel.png","pgd_panel.png","cw_panel.png","noise_panel.png",
              "robustness_curve.png","per_class_robustness.png","summary_table.png"]:
        print(f"  {f}")


if __name__ == "__main__":
    main()
