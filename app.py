"""
app.py  —  OCTMNIST Adversarial Attack Simulator
=================================================
A self-contained Flask web app.  The UI lets you:
  • Pick a true class and a sample index from the test set
  • Choose FGSM, PGD, CW-L2, or random noise
  • Set epsilon and (for PGD) steps
  • See the original scan, perturbed scan, perturbation map
    and confidence bars — all computed by the real PyTorch model

Run:
    python app.py
Then open http://localhost:5000
"""

import io, base64, os, json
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
from matplotlib.colors import LinearSegmentedColormap
from flask import Flask, request, jsonify, render_template_string

# ──────────────────────────────────────────────────────────
# Config
# ──────────────────────────────────────────────────────────

IMAGE_SIZE  = 28
MODEL_PATH  = "./saved_model/octmnist_cnn.pth"
DEVICE      = torch.device("cpu")
CLASSES     = ["CNV", "DME", "Drusen", "Normal"]
CLASS_COLORS = ["#D85A30", "#378ADD", "#4a7c59", "#7F77DD"]
PERT_CMAP   = LinearSegmentedColormap.from_list("pert", ["#185FA5","#f5f5f0","#A32D2D"])

# ──────────────────────────────────────────────────────────
# Model  (identical to train_classifier.py)
# ──────────────────────────────────────────────────────────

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
        feat_size = image_size // 2 // 2 // 2
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * feat_size * feat_size, 256), nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes),
        )
    def forward(self, x): return self.classifier(self.features(x))

# ──────────────────────────────────────────────────────────
# Synthetic data fallback (same as train_classifier.py)
# ──────────────────────────────────────────────────────────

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
                    y = int(np.clip(size*0.5 + np.sin(x*0.25)*size*0.07, 1, size-2))
                    img[y-1:y+2, x] += 0.45
                for _ in range(5):
                    sy = int(rng.integers(size//4, 3*size//4))
                    sx = int(rng.integers(size//4, 3*size//4))
                    r  = max(2, size//10)
                    for dy in range(-r, r+1):
                        for dx in range(-r, r+1):
                            if dx*dx+dy*dy < r*r:
                                img[int(np.clip(sy+dy,0,size-1)),
                                    int(np.clip(sx+dx,0,size-1))] += 0.5
            elif c == 2:
                for k in range(5):
                    cx, cy = int((k+0.5)*size/5), int(size*0.54)
                    r = max(2, size//12)
                    for dy in range(-r, r+1):
                        for dx in range(-r, r+1):
                            d2 = dx*dx+dy*dy
                            if d2 < r*r:
                                img[int(np.clip(cy+dy,0,size-1)),
                                    int(np.clip(cx+dx,0,size-1))] += float(0.55*np.exp(-d2/(r*r)))
            else:
                y = int(size*0.5); h = max(2, size//16)
                img[y:y+h, :] += 0.38
            imgs.append(np.clip(img,0,1)[np.newaxis])
            labels.append(c)
    return np.stack(imgs).astype(np.float32), np.array(labels, dtype=np.int64)

class SyntheticOCT(Dataset):
    def __init__(self, imgs, labels):
        self.imgs   = torch.from_numpy(imgs)*2.0 - 1.0
        self.labels = torch.from_numpy(labels)
    def __len__(self): return len(self.labels)
    def __getitem__(self, i): return self.imgs[i], self.labels[i].unsqueeze(0)

# ──────────────────────────────────────────────────────────
# Load dataset + model once at startup
# ──────────────────────────────────────────────────────────

def load_test_data():
    size = IMAGE_SIZE
    info      = INFO["octmnist"]
    DataClass = getattr(medmnist, info["python_class"])
    tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    ds = DataClass(split="test", download=True, transform=tfm, size=size)
    print(f"[data] Loaded real OCTMNIST test set: {len(ds)} samples.")
    loader = DataLoader(ds, batch_size=len(ds), shuffle=False, num_workers=0)
    all_imgs, all_labels = next(iter(loader))
    all_labels = all_labels.squeeze().long()
    return all_imgs, all_labels
def load_model():
    m = OCTClassifier(num_classes=4, image_size=IMAGE_SIZE).to(DEVICE)
    if os.path.exists(MODEL_PATH):
        m.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
        print(f"[model] Loaded from {MODEL_PATH}")
    else:
        print(f"[model] WARNING: {MODEL_PATH} not found — model is untrained!")
    m.eval()
    return m

print("Loading data and model ...")
ALL_IMGS, ALL_LABELS = load_test_data()
MODEL = load_model()
print(f"Ready.  Test set size: {len(ALL_IMGS)}")

# ──────────────────────────────────────────────────────────
# Attacks
# ──────────────────────────────────────────────────────────

def fgsm_attack(model, img, label, epsilon):
    """img: (1,1,H,W)  label: scalar int"""
    x = img.clone().detach().requires_grad_(True)
    y = torch.tensor([label])
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    adv = (img + epsilon * x.grad.sign()).clamp(-1, 1)
    return adv.detach()

def pgd_attack(model, img, label, epsilon, alpha=None, steps=20):
    if alpha is None:
        alpha = epsilon / 8
    y   = torch.tensor([label])
    adv = (img.clone().detach() +
           torch.empty_like(img).uniform_(-epsilon, epsilon)).clamp(-1, 1)
    for _ in range(steps):
        adv = adv.detach().requires_grad_(True)
        loss = F.cross_entropy(model(adv), y)
        loss.backward()
        with torch.no_grad():
            adv = adv + alpha * adv.grad.sign()
            delta = (adv - img).clamp(-epsilon, epsilon)
            adv   = (img + delta).clamp(-1, 1)
    return adv.detach()


def cw_l2_attack(model, img, label, c=1.0, steps=20, lr=0.01):
    """
    Carlini & Wagner L2 attack — 20 steps for interactive speed.
    Minimises ||delta||_2 + c * hinge_loss(f(x+delta), y).
    Finds the minimum L2-norm perturbation causing misclassification.
    Note: 20 steps is reduced from the 100 used in batch evaluation
    for interactive responsiveness. Still demonstrates the concept clearly.
    """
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


def random_noise_attack(model, img, label, epsilon):
    """
    Random uniform noise baseline — not a real adversarial attack.
    Adds noise sampled uniformly from [-epsilon, +epsilon] to every pixel.
    No gradient used. Demonstrates that structured attacks are far more
    dangerous than unstructured noise at the same perturbation budget.
    """
    noise = torch.empty_like(img).uniform_(-epsilon, epsilon)
    return (img + noise).clamp(-1, 1).detach()


# ──────────────────────────────────────────────────────────
# Image → base64 PNG helpers
# ──────────────────────────────────────────────────────────

def tensor_to_b64(t, cmap="gray", vmin=0, vmax=1, scale=1):
    """Render a 2D numpy array as a base64 PNG at 2× scale for crispness."""
    arr = t.squeeze().numpy()
    if scale != 1:
        arr = np.kron(arr, np.ones((scale, scale)))
    fig, ax = plt.subplots(figsize=(2.2, 2.2), dpi=80)
    ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
    ax.axis("off")
    fig.subplots_adjust(0,0,1,1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

def diff_to_b64(orig_display, adv_display):
    """|perturbed − original| bright on black, fixed ×8 amplification."""
    gray = orig_display.detach().squeeze().numpy()
    adv  = adv_display.detach().squeeze().numpy()
    diff = np.abs(adv - gray)

    # Scale relative to max slider epsilon (0.1 = full brightness)
    amplified = np.clip(diff / 0.05, 0, 1)

    fig, ax = plt.subplots(figsize=(2.2, 2.2), dpi=80)
    ax.imshow(amplified, cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()




def saliency_to_b64(model, img, pred_class):
    """
    Vanilla gradient saliency map (Simonyan et al., 2014).
    Computes |d(score_c)/d(x)| — how much each pixel contributes
    to the model's confidence in class c.
    Bright = high influence on the prediction.
    This is the standard visualization used in adversarial medical imaging papers
    to show where the model is attending before vs after an attack.
    """
    model.eval()
    x = img.clone().detach().requires_grad_(True)
    logits = model(x)
    score = logits[0, pred_class]
    model.zero_grad()
    score.backward()
    # Take absolute gradient, max over channels (1 channel here), normalise
    sal = x.grad.data.abs().squeeze().numpy()
    sal = (sal - sal.min()) / (sal.max() - sal.min() + 1e-8)
    fig, ax = plt.subplots(figsize=(2.2, 2.2), dpi=80)
    ax.imshow(sal, cmap="hot", vmin=0, vmax=1, interpolation="nearest")
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight", pad_inches=0)
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()

# ──────────────────────────────────────────────────────────
# Flask app
# ──────────────────────────────────────────────────────────

app = Flask(__name__)

HTML = r"""
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OCTMNIST Adversarial Attack Simulator</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  body {
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
    font-size: 14px;
    background: #f5f5f0;
    color: #1a1a1a;
    min-height: 100vh;
  }

  .page { max-width: 820px; margin: 0 auto; padding: 2rem 1.25rem 4rem; }

  h1   { font-size: 20px; font-weight: 600; margin-bottom: 4px; }
  .sub { font-size: 13px; color: #666; margin-bottom: 1.75rem; line-height: 1.5; }

  /* ── Controls ─────────────────────────────────────── */
  .controls {
    background: #fff;
    border: 1px solid #e2e2dc;
    border-radius: 10px;
    padding: 1.25rem 1.5rem;
    margin-bottom: 1.5rem;
  }
  .ctrl-row {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 14px;
  }
  .ctrl-row:last-child { margin-bottom: 0; }
  .ctrl-label {
    font-size: 13px;
    color: #555;
    width: 110px;
    flex-shrink: 0;
  }
  select {
    flex: 1;
    height: 36px;
    padding: 0 10px;
    border: 1px solid #d0d0ca;
    border-radius: 7px;
    background: #fafaf8;
    color: #1a1a1a;
    font-size: 13px;
    cursor: pointer;
    appearance: none;
    background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='12' height='7'%3E%3Cpath d='M0 0l6 7 6-7z' fill='%23666'/%3E%3C/svg%3E");
    background-repeat: no-repeat;
    background-position: right 10px center;
  }
  input[type=range] {
    flex: 1;
    accent-color: #4a7c59;
    height: 4px;
    cursor: pointer;
  }
  .ctrl-val {
    font-size: 13px;
    font-weight: 500;
    min-width: 48px;
    text-align: right;
    color: #1a1a1a;
  }
  .ctrl-row.disabled { opacity: 0.38; pointer-events: none; }

  /* ── Run button ───────────────────────────────────── */
  .run-btn {
    display: block;
    width: 100%;
    margin-top: 1.25rem;
    margin-bottom: 1.5rem;
    padding: 12px;
    background: #1a3a6b;
    color: #fff;
    border: none;
    border-radius: 8px;
    font-size: 14px;
    font-weight: 500;
    cursor: pointer;
    transition: background 0.15s, opacity 0.15s;
  }
  .run-btn:hover  { background: #142e55; }
  .run-btn:active { transform: scale(0.99); }
  .run-btn:disabled { opacity: 0.5; cursor: not-allowed; }

  /* ── Image grid ───────────────────────────────────── */
  .grid-2 {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-bottom: 14px;
    clear: both;
  }
  .panel {
    background: #fff;
    border: 2px solid #c5c5bc;
    border-radius: 10px;
    padding: 1rem;
    min-height: 210px;
    min-width: 0;
    overflow: hidden;
  }
  .panel-label {
    font-size: 10px;
    font-weight: 600;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    color: #888;
    margin-bottom: 8px;
  }
  .panel img {
    width: 100%;
    max-width: 100%;
    height: auto;
    border-radius: 6px;
    display: block;
    image-rendering: pixelated;
  }
  .panel-empty {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 160px;
    color: #bbb;
    font-size: 12px;
  }

  /* ── Confidence bars ──────────────────────────────── */
  .conf-panel {
    background: #fff;
    border: 1px solid #e2e2dc;
    border-radius: 10px;
    padding: 1rem 1.25rem;
    margin-bottom: 14px;
  }
  .conf-title {
    font-size: 15px;
    font-weight: 500;
    margin-bottom: 14px;
  }
  .bar-row { margin-bottom: 10px; }
  .bar-header {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    margin-bottom: 4px;
  }
  .bar-name { color: #444; }
  .bar-pct  { font-weight: 500; }
  .bar-track {
    height: 8px;
    background: #eeede8;
    border-radius: 4px;
    overflow: hidden;
    position: relative;
  }
  .bar-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.45s ease;
  }
  .bar-fill.clean { background: #c0d8b0; }
  .bar-fill.adv   { background: #e08060; }
  .bar-fill.top   { background: #4a7c59; }
  .bar-fill.top-adv { background: #c0392b; }

  /* ── Verdict ──────────────────────────────────────── */
  .verdict {
    padding: 9px 14px;
    border-radius: 8px;
    font-size: 13px;
    margin-top: 10px;
    font-weight: 500;
  }
  .verdict.ok     { background:#eaf3de; color:#27500a; border:1px solid #c0dd97; }
  .verdict.fooled { background:#fcebeb; color:#501313; border:1px solid #f09595; }
  .verdict.warn   { background:#faeeda; color:#412402; border:1px solid #fac775; }

  /* ── Metrics pills ────────────────────────────────── */
  .metrics {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin-bottom: 1.5rem;
  }
  .metric {
    background: #fff;
    border: 1px solid #e2e2dc;
    border-radius: 8px;
    padding: 10px 12px;
    text-align: center;
  }
  .metric .mv {
    font-size: 18px;
    font-weight: 600;
    color: #1a1a1a;
    display: block;
    margin-bottom: 2px;
  }
  .metric .mk {
    font-size: 11px;
    color: #888;
    text-transform: uppercase;
    letter-spacing: 0.06em;
  }

  /* ── Spinner ──────────────────────────────────────── */
  .spinner {
    display: none;
    width: 18px; height: 18px;
    border: 2px solid #fff;
    border-top-color: transparent;
    border-radius: 50%;
    animation: spin 0.7s linear infinite;
    margin: 0 auto;
  }
  @keyframes spin { to { transform: rotate(360deg); } }

  /* ── Dataset badge ────────────────────────────────── */
  .badge {
    display: inline-block;
    font-size: 11px;
    padding: 2px 9px;
    border-radius: 20px;
    margin-left: 8px;
    vertical-align: middle;
    font-weight: 500;
  }
  .badge.real { background:#eaf3de; color:#27500a; }
  .badge.synth { background:#faeeda; color:#412402; }

  @media (max-width: 540px) {
    .grid-2 { grid-template-columns: 1fr; }
    .metrics { grid-template-columns: 1fr 1fr; }
  }
</style>
</head>
<body>
<div class="page">

  <h1>Adversarial attack simulator — OCTMNIST
    <span class="badge {{ 'real' if real_data else 'synth' }}">
      {{ 'real data' if real_data else 'synthetic data' }}
    </span>
  </h1>
  <p class="sub">
    Pick a sample, choose an attack (FGSM, PGD, CW-L2, or random noise), and
    tweak epsilon to see what breaks the model. Saliency maps show where it's
    looking before and after.
    <br>Clean accuracy: <strong>{{ clean_acc }}</strong> &nbsp;|&nbsp;
    {{ n_samples }} test images
  </p>

  <!-- Controls -->
  <div class="controls">
    <div class="ctrl-row">
      <span class="ctrl-label">True class</span>
      <select id="classSelect">
        <option value="0">CNV (choroidal neovascularisation)</option>
        <option value="1">DME (diabetic macular edema)</option>
        <option value="2" selected>Drusen</option>
        <option value="3">Normal</option>
      </select>
    </div>
    <div class="ctrl-row">
      <span class="ctrl-label">Sample index</span>
      <input type="range" min="0" max="49" value="0" step="1" id="sampleSlider">
      <span class="ctrl-val" id="sampleVal">0</span>
    </div>
    <div class="ctrl-row">
      <span class="ctrl-label">Attack type</span>
      <select id="attackSelect">
        <option value="fgsm">FGSM (fast gradient sign method)</option>
        <option value="pgd">PGD (projected gradient descent)</option>
        <option value="cw">CW-L2 (Carlini &amp; Wagner, 20 steps)</option>
        <option value="noise">Random noise (baseline)</option>
      </select>
    </div>
    <div class="ctrl-row">
      <span class="ctrl-label">Epsilon (ε)</span>
      <input type="range" min="0" max="100" value="0" step="1" id="epsSlider">
      <span class="ctrl-val" id="epsVal">0.000</span>
    </div>
    <div class="ctrl-row" id="stepsRow">
      <span class="ctrl-label">PGD steps</span>
      <input type="range" min="1" max="50" value="20" step="1" id="stepsSlider">
      <span class="ctrl-val" id="stepsVal">20</span>
    </div>

    <button class="run-btn" id="runBtn" onclick="runAttack()">
      <span id="btnText">Run attack</span>
      <div class="spinner" id="spinner"></div>
    </button>
  </div>

  <!-- Images: 2×2 grid -->
  <div class="grid-2">
    <div class="panel">
      <div class="panel-label">Original scan</div>
      <div id="origWrap"><span class="panel-empty">press Run attack</span></div>
    </div>
    <div class="panel">
      <div class="panel-label">Perturbed scan</div>
      <div id="pertWrap"><span class="panel-empty">—</span></div>
    </div>
  </div>
  <div class="grid-2">
    <div class="panel">
      <div class="panel-label">Saliency — clean <span style="font-size:10px;color:#888">(where model attends)</span></div>
      <div id="salCleanWrap"><span class="panel-empty">—</span></div>
    </div>
    <div class="panel">
      <div class="panel-label">Saliency — after attack <span style="font-size:10px;color:#888">(attention shift)</span></div>
      <div id="salAdvWrap"><span class="panel-empty">—</span></div>
    </div>
  </div>
  <div class="grid-2">
    <div class="panel">
      <div class="panel-label">Perturbation map (|δ|×5)</div>
      <div id="diffWrap"><span class="panel-empty">—</span></div>
    </div>
    <div class="panel conf-panel" style="border:none;padding:0;">
      <div class="conf-panel" style="height:100%">
        <div class="conf-title">Model confidence</div>
        <div id="barsContainer">
          <div style="color:#bbb;font-size:12px">Run an attack to see confidence.</div>
        </div>
        <div id="verdict"></div>
      </div>
    </div>
  </div>

  <!-- Metrics -->
  <div class="metrics">
    <div class="metric"><span class="mv" id="mPSNR">—</span><span class="mk">PSNR (dB)</span></div>
    <div class="metric"><span class="mv" id="mL2">—</span><span class="mk">L2 perturbation</span></div>
    <div class="metric"><span class="mv" id="mLinf">—</span><span class="mk">L∞ perturbation</span></div>
  </div>

</div><!-- /page -->

<script>
  const epsSlider   = document.getElementById("epsSlider");
  const stepsSlider = document.getElementById("stepsSlider");
  const sampleSlider= document.getElementById("sampleSlider");
  const attackSel   = document.getElementById("attackSelect");
  const classSel    = document.getElementById("classSelect");
  const stepsRow    = document.getElementById("stepsRow");
  const N_SAMPLES   = {{ n_samples }};
  // Per-class sample counts (served from server)
  const CLASS_COUNTS = {{ class_counts | tojson }};

  epsSlider.addEventListener("input",    () => document.getElementById("epsVal").textContent    = (epsSlider.value/1000).toFixed(3));
  stepsSlider.addEventListener("input",  () => document.getElementById("stepsVal").textContent  = stepsSlider.value);
  sampleSlider.addEventListener("input", () => document.getElementById("sampleVal").textContent = sampleSlider.value);

  attackSel.addEventListener("change", () => {
    stepsRow.classList.toggle("disabled", attackSel.value !== "pgd");
  });
  classSel.addEventListener("change", () => {
    const c = parseInt(classSel.value);
    const maxIdx = Math.max(0, CLASS_COUNTS[c] - 1);
    sampleSlider.max = maxIdx;
    if (parseInt(sampleSlider.value) > maxIdx) sampleSlider.value = 0;
    document.getElementById("sampleVal").textContent = sampleSlider.value;
  });
  // Trigger initial PGD disabled state
  stepsRow.classList.add("disabled");

  function setLoading(on) {
    document.getElementById("btnText").style.display = on ? "none" : "inline";
    document.getElementById("spinner").style.display = on ? "block" : "none";
    document.getElementById("runBtn").disabled = on;
  }

  function setImg(wrapId, b64) {
    const w = document.getElementById(wrapId);
    const img = w.querySelector("img");
    if (img) { img.src = b64; }
    else { w.innerHTML = `<img src="${b64}" alt="" style="width:100%;display:block">`; }
  }

  function renderBars(clean_probs, adv_probs, true_class, adv_pred) {
    const names = ["CNV","DME","Drusen","Normal"];
    const colors_clean = ["#c8a8d8","#a8c8e8","#c0d8b0","#c8b8e8"];
    const colors_adv   = ["#D85A30","#378ADD","#4a7c59","#7F77DD"];
    let html = "";
    for (let i = 0; i < 4; i++) {
      const cp = (clean_probs[i]*100).toFixed(1);
      const ap = (adv_probs[i]*100).toFixed(1);
      const isTrue = i === true_class;
      const isAdvPred = i === adv_pred;
      html += `
        <div class="bar-row">
          <div class="bar-header">
            <span class="bar-name">${names[i]}${isTrue ? " ✓" : ""}${isAdvPred && !isTrue ? " ← predicted" : ""}</span>
            <span class="bar-pct" style="color:${isAdvPred && !isTrue ? '#c0392b' : isTrue && isAdvPred ? '#27500a' : '#444'}">
              ${ap}%
            </span>
          </div>
          <div class="bar-track">
            <div class="bar-fill ${isTrue ? 'top' : 'clean'}" style="width:${cp}%;opacity:0.4;position:absolute"></div>
            <div class="bar-fill ${isAdvPred ? (isTrue ? 'top' : 'top-adv') : 'adv'}" style="width:${ap}%"></div>
          </div>
        </div>`;
    }
    document.getElementById("barsContainer").innerHTML = html;
  }

  async function runAttack() {
    setLoading(true);
    const payload = {
      class_idx:   parseInt(classSel.value),
      sample_idx:  parseInt(sampleSlider.value),
      attack:      attackSel.value,
      epsilon:     parseInt(epsSlider.value) / 1000,
      steps:       parseInt(stepsSlider.value),
    };

    try {
      const r = await fetch("/attack", {
        method: "POST",
        headers: {"Content-Type":"application/json"},
        body: JSON.stringify(payload),
      });
      const d = await r.json();
      if (d.error) { alert("Server error: " + d.error); setLoading(false); return; }

      setImg("origWrap",    d.orig_img);
      setImg("pertWrap",    d.adv_img);
      setImg("diffWrap",    d.diff_img);
      setImg("salCleanWrap", d.sal_clean);
      setImg("salAdvWrap",   d.sal_adv);

      renderBars(d.clean_probs, d.adv_probs, d.true_class, d.adv_pred);

      // Verdict
      const v = document.getElementById("verdict");
      const eps = payload.epsilon;
      const atk = payload.attack;
      if (eps === 0 && atk !== "cw") {
        v.className = "verdict ok";
        v.textContent = `No attack (ε=0) — model predicts: ${["CNV","DME","Drusen","Normal"][d.clean_pred]}`;
      } else if (d.adv_pred !== d.true_class) {
        v.className = "verdict fooled";
        v.textContent = `Attack successful — model predicted ${["CNV","DME","Drusen","Normal"][d.adv_pred]} instead of ${["CNV","DME","Drusen","Normal"][d.true_class]}`;
      } else {
        v.className = "verdict warn";
        v.textContent = `Attack not yet successful — model still predicts ${["CNV","DME","Drusen","Normal"][d.adv_pred]}`;
      }

      // Metrics
      document.getElementById("mPSNR").textContent = d.psnr >= 999 ? "∞" : d.psnr.toFixed(1);
      document.getElementById("mL2").textContent   = d.l2.toFixed(4);
      document.getElementById("mLinf").textContent = d.linf.toFixed(4);

    } catch(e) {
      alert("Request failed: " + e);
    }
    setLoading(false);
  }
</script>
</body>
</html>
"""

# ──────────────────────────────────────────────────────────
# Pre-compute class index map and clean accuracy
# ──────────────────────────────────────────────────────────

def compute_clean_accuracy():
    with torch.no_grad():
        logits = MODEL(ALL_IMGS)
        preds  = logits.argmax(1)
        acc    = (preds == ALL_LABELS).float().mean().item()
    return f"{acc:.1%}"

# Map class_idx -> list of indices in ALL_IMGS
CLASS_INDEX_MAP = {c: (ALL_LABELS == c).nonzero(as_tuple=True)[0].tolist() for c in range(4)}
CLASS_COUNTS    = {c: len(v) for c, v in CLASS_INDEX_MAP.items()}
CLEAN_ACC       = compute_clean_accuracy()


IS_REAL_DATA = True

# ──────────────────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template_string(
        HTML,
        clean_acc   = CLEAN_ACC,
        n_samples   = len(ALL_IMGS),
        class_counts= CLASS_COUNTS,
        real_data   = IS_REAL_DATA,
    )


@app.route("/attack", methods=["POST"])
def attack():
    try:
        data       = request.get_json()
        class_idx  = int(data["class_idx"])
        sample_idx = int(data["sample_idx"])
        attack     = data["attack"]
        epsilon    = float(data["epsilon"])
        steps      = int(data.get("steps", 20))

        # Get the right image for this class
        indices = CLASS_INDEX_MAP.get(class_idx, [])
        if not indices:
            return jsonify(error=f"No samples for class {class_idx}")
        idx = indices[min(sample_idx, len(indices)-1)]

        img   = ALL_IMGS[idx].unsqueeze(0)    # (1,1,H,W)
        label = ALL_LABELS[idx].item()

        # Clean forward pass
        with torch.no_grad():
            clean_logits = MODEL(img)
            clean_probs  = F.softmax(clean_logits, dim=1).squeeze().tolist()
            clean_pred   = int(clean_logits.argmax(1).item())

        # Attack
        if epsilon == 0 and attack not in ("cw",):
            adv = img.clone()
        elif attack == "fgsm":
            adv = fgsm_attack(MODEL, img, label, epsilon)
        elif attack == "pgd":
            adv = pgd_attack(MODEL, img, label, epsilon, steps=steps)
        elif attack == "cw":
            adv = cw_l2_attack(MODEL, img, label)
        elif attack == "noise":
            adv = random_noise_attack(MODEL, img, label, epsilon)
        else:
            adv = img.clone()

        # Adversarial forward pass
        with torch.no_grad():
            adv_logits = MODEL(adv)
            adv_probs  = F.softmax(adv_logits, dim=1).squeeze().tolist()
            adv_pred   = int(adv_logits.argmax(1).item())

        # Perturbation metrics
        delta = (adv - img).detach().squeeze()
        l2    = float(delta.norm(p=2).item())
        linf  = float(delta.abs().max().item())
        mse   = float((delta**2).mean().item())
        psnr  = 999.0 if mse < 1e-10 else float(10 * np.log10(1 / mse))

        # Denorm for display: [-1,1] -> [0,1]
        orig_display = (img.squeeze() * 0.5 + 0.5).clamp(0,1)
        adv_display  = (adv.squeeze() * 0.5 + 0.5).clamp(0,1)

        # Saliency maps: where the model attends before and after the attack
        sal_clean = saliency_to_b64(MODEL, img, clean_pred)
        adv_4d    = adv if adv.dim() == 4 else adv.unsqueeze(0)
        sal_adv   = saliency_to_b64(MODEL, adv_4d, adv_pred)

        return jsonify(
            orig_img    = tensor_to_b64(orig_display),
            adv_img     = tensor_to_b64(adv_display),
            diff_img    = diff_to_b64(orig_display, adv_display),
            sal_clean   = sal_clean,
            sal_adv     = sal_adv,
            clean_probs = clean_probs,
            adv_probs   = adv_probs,
            clean_pred  = clean_pred,
            adv_pred    = adv_pred,
            true_class  = label,
            l2          = round(l2, 5),
            linf        = round(linf, 5),
            psnr        = round(psnr, 2),
        )

    except Exception as e:
        import traceback
        return jsonify(error=str(e), trace=traceback.format_exc())


# ──────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "="*55)
    print("  OCTMNIST Adversarial Attack Simulator")
    print(f"  Clean test accuracy : {CLEAN_ACC}")
    print(f"  Test samples        : {len(ALL_IMGS)}")
    print(f"  Dataset             : {'real OCTMNIST' if IS_REAL_DATA else 'synthetic fallback'}")
    print(f"  Model               : {'loaded' if os.path.exists(MODEL_PATH) else 'UNTRAINED'}")
    print("="*55)
    print("  Open http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False)
