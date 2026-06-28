"""
train_student.py — Step 3: Train the float student detector.

The model mirrors reference/detector.cpp EXACTLY (same op graph, no BatchNorm), so the
float checkpoint can be post-training-quantized to the project's int8 convention without a
BN-folding step. See the architecture table in the plan / DEVLOG.

  384×128×1
    DW 3×3 s2 p1 (c=1)  + ReLU  → 192×64×1
    PW 1→8              + ReLU  → 192×64×8
    DW 3×3 s2 p1 (c=8)  + ReLU  →  96×32×8
    PW 8→16             + ReLU  →  96×32×16
    DW 3×3 s2 p1 (c=16) + ReLU  →  48×16×16
    PW 16→32            + ReLU  →  48×16×32
    PW 32→1  (no relu)          →  48×16×1   (heatmap logits)

Input normalization: float (gray-128)/128 ∈ [-1,1). This fixes the input quant scale
s_in = 1/128 so the deployed int8 input is literally (gray-128), matching m4_demo.py.

Target: 16×48 Gaussian heatmap. Loss: CenterNet penalty-reduced focal loss on sigmoid(logits).

Output:
  <dataset>/student_float.pt    best-val checkpoint (state_dict + meta)
  <dataset>/train_curve.png     loss + PCK curves

Usage:
  python host/train_student.py --dataset data/dataset --epochs 60 --batch 64

Dependencies: pip install torch opencv-python numpy matplotlib
"""

import argparse
import glob
import os

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

STRIDE = 8
HM_W, HM_H = 48, 16


# ─────────────────────────────────────────────────────────────────────────────
# Model — mirrors detector.cpp exactly (no BatchNorm)
# ─────────────────────────────────────────────────────────────────────────────

class StudentNet(nn.Module):
    """
    arch='v1': mirrors current detector.cpp exactly (L1 = DW 1->1 + PW 1->8).
    arch='v2': L1 is a standard conv 1->8 (MobileNet-style first layer). The rest is
               identical. v2 fixes the v1 single-feature bottleneck and requires a small
               ESP-side change (one conv2d_int8 call replaces l1_dw+l1_pw).
    """
    def __init__(self, arch="v1"):
        super().__init__()
        self.arch = arch
        if arch == "v1":
            self.l1_dw = nn.Conv2d(1, 1, 3, stride=2, padding=1, groups=1)
            self.l1_pw = nn.Conv2d(1, 8, 1)
        else:  # v2
            self.l1 = nn.Conv2d(1, 8, 3, stride=2, padding=1)
        self.l2_dw = nn.Conv2d(8,  8,  3, stride=2, padding=1, groups=8)
        self.l2_pw = nn.Conv2d(8,  16, 1)
        self.l3_dw = nn.Conv2d(16, 16, 3, stride=2, padding=1, groups=16)
        self.l3_pw = nn.Conv2d(16, 32, 1)
        self.head  = nn.Conv2d(32, 1,  1)

    def forward(self, x):
        if self.arch == "v1":
            x = F.relu(self.l1_dw(x))
            x = F.relu(self.l1_pw(x))
        else:
            x = F.relu(self.l1(x))
        x = F.relu(self.l2_dw(x))
        x = F.relu(self.l2_pw(x))
        x = F.relu(self.l3_dw(x))
        x = F.relu(self.l3_pw(x))
        x = self.head(x)            # logits, no activation
        return x                    # [N, 1, 16, 48]


# ─────────────────────────────────────────────────────────────────────────────
# Dataset
# ─────────────────────────────────────────────────────────────────────────────

class HeatmapDataset(Dataset):
    def __init__(self, split_dir, augment=False):
        self.img_paths = sorted(glob.glob(os.path.join(split_dir, "images", "*.png")))
        self.hm_dir    = os.path.join(split_dir, "heatmaps")
        self.augment   = augment
        if not self.img_paths:
            raise RuntimeError(f"No images in {split_dir}/images")

    def __len__(self):
        return len(self.img_paths)

    def __getitem__(self, i):
        ip   = self.img_paths[i]
        stem = os.path.splitext(os.path.basename(ip))[0]
        gray = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
        hm   = np.load(os.path.join(self.hm_dir, stem + ".npy")).astype(np.float32)

        if self.augment:
            # brightness / contrast jitter
            if np.random.rand() < 0.5:
                a = np.random.uniform(0.8, 1.2)     # contrast
                b = np.random.uniform(-20, 20)      # brightness
                gray = np.clip(gray.astype(np.float32) * a + b, 0, 255).astype(np.uint8)
            # horizontal flip (image + heatmap together)
            if np.random.rand() < 0.5:
                gray = gray[:, ::-1].copy()
                hm   = hm[:, ::-1].copy()

        x = (gray.astype(np.float32) - 128.0) / 128.0          # [-1, 1)
        x = torch.from_numpy(x)[None]                          # [1, 128, 384]
        y = torch.from_numpy(hm)[None]                         # [1, 16, 48]
        return x, y


# ─────────────────────────────────────────────────────────────────────────────
# CenterNet penalty-reduced focal loss
# ─────────────────────────────────────────────────────────────────────────────

def focal_loss(logits, target, alpha=2.0, beta=4.0, eps=1e-6):
    """
    CenterNet penalty-reduced focal loss.
    logits: [N,1,H,W] raw; target: [N,1,H,W] Gaussian heatmap in [0,1].
    Peaks (target==1) use the positive branch; everything else is penalty-weighted
    by (1-target)^beta so near-peak cells are penalized less.
    """
    p = torch.sigmoid(logits).clamp(eps, 1 - eps)
    pos_mask = target.eq(1.0).float()
    neg_mask = 1.0 - pos_mask

    pos_loss = -((1 - p) ** alpha) * torch.log(p) * pos_mask
    neg_loss = -((1 - target) ** beta) * (p ** alpha) * torch.log(1 - p) * neg_mask

    n_pos = pos_mask.sum().clamp(min=1.0)
    return (pos_loss.sum() + neg_loss.sum()) / n_pos


def weighted_mse(logits, target, pos_weight=20.0):
    """
    Dense regression on sigmoid(logits) toward the Gaussian heatmap.
    Every cell in the bump supplies a gradient (not just the peak), which a tiny model
    learns far more reliably than sparse focal loss. pos_weight upweights bump cells so
    the mostly-zero background doesn't dominate.
    """
    p = torch.sigmoid(logits)
    w = 1.0 + pos_weight * target
    return (w * (p - target) ** 2).mean()


def make_loss(name):
    if name == "focal":
        return focal_loss
    if name == "wmse":
        return weighted_mse
    raise ValueError(f"unknown loss {name}")


# ─────────────────────────────────────────────────────────────────────────────
# Metrics — PCK (peak localization)
# ─────────────────────────────────────────────────────────────────────────────

def peak_xy(hm):
    """Argmax over a [H,W] heatmap → (gx, gy)."""
    idx = int(np.argmax(hm))
    return idx % HM_W, idx // HM_W


@torch.no_grad()
def evaluate(model, loader, device, radius=2.0):
    """
    Returns (pck, mean_err) over positive samples:
      pck      = fraction whose predicted peak is within `radius` cells of GT peak
      mean_err = mean L2 cell distance of predicted vs GT peak
    Negative samples (all-zero target) are skipped for localization metrics.
    """
    model.eval()
    hits = total = 0
    errs = []
    pred_peak_vals = []   # collapse diagnostic: how confident are predicted peaks?
    for x, y in loader:
        x = x.to(device)
        pred = torch.sigmoid(model(x)).cpu().numpy()[:, 0]   # [N,H,W]
        tgt  = y.numpy()[:, 0]
        for pr, tg in zip(pred, tgt):
            pred_peak_vals.append(float(pr.max()))
            if tg.max() < 0.99:        # negative sample, no GT peak
                continue
            total += 1
            gx, gy = peak_xy(pr)
            # Multi-target images have several GT peaks (cells==1.0). Score the predicted
            # peak against the NEAREST GT peak — landing on any real creature counts.
            ys, xs = np.where(tg >= 0.99)
            d = float(np.min(np.hypot(xs - gx, ys - gy)))
            errs.append(d)
            if d <= radius:
                hits += 1
    mean_peak = float(np.mean(pred_peak_vals)) if pred_peak_vals else 0.0
    if total == 0:
        return 0.0, 0.0, mean_peak
    return hits / total, float(np.mean(errs)), mean_peak


# ─────────────────────────────────────────────────────────────────────────────
# Train
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/dataset")
    ap.add_argument("--epochs",  type=int,   default=60)
    ap.add_argument("--batch",   type=int,   default=64)
    ap.add_argument("--lr",      type=float, default=1e-3)
    ap.add_argument("--radius",  type=float, default=2.0, help="PCK acceptance radius (cells)")
    ap.add_argument("--loss",    choices=["focal", "wmse"], default="wmse")
    ap.add_argument("--arch",    choices=["v1", "v2"], default="v1")
    ap.add_argument("--overfit", type=int, default=0,
                    help="If >0, train+eval on this many train samples (capacity sanity check)")
    ap.add_argument("--device",  default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed",    type=int,   default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = args.device
    print(f"Device: {device}")

    train_ds = HeatmapDataset(os.path.join(args.dataset, "train"), augment=True)
    val_ds   = HeatmapDataset(os.path.join(args.dataset, "val"),   augment=False)

    if args.overfit > 0:
        # Capacity sanity check: can the model memorize a few positive samples?
        from torch.utils.data import Subset
        train_ds.augment = False
        pos_idx = [i for i, p in enumerate(train_ds.img_paths)
                   if np.load(os.path.join(train_ds.hm_dir,
                       os.path.splitext(os.path.basename(p))[0] + ".npy")).max() > 0][:args.overfit]
        train_ds = Subset(train_ds, pos_idx)
        val_ds   = train_ds   # eval on the same overfit set
        print(f"OVERFIT MODE: {len(pos_idx)} positive samples (train==val)")

    train_ld = DataLoader(train_ds, batch_size=args.batch, shuffle=True,  num_workers=0)
    val_ld   = DataLoader(val_ds,   batch_size=args.batch, shuffle=False, num_workers=0)
    loss_fn  = make_loss(args.loss)
    print(f"Train: {len(train_ds)}   Val: {len(val_ds)}   loss={args.loss}")

    model = StudentNet(arch=args.arch).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model arch={args.arch}  params: {n_params}")

    opt   = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    hist = {"loss": [], "pck": [], "err": []}
    best_pck, best_state = -1.0, None

    for epoch in range(args.epochs):
        model.train()
        ep_loss = 0.0
        for x, y in train_ld:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            ep_loss += loss.item() * x.size(0)
        sched.step()
        ep_loss /= len(train_ds)

        pck, err, mpeak = evaluate(model, val_ld, device, args.radius)
        hist["loss"].append(ep_loss); hist["pck"].append(pck); hist["err"].append(err)
        print(f"epoch {epoch+1:3d}/{args.epochs}  loss={ep_loss:.4f}  "
              f"val_PCK@{args.radius:.0f}={pck:.3f}  mean_err={err:.2f}  pred_peak={mpeak:.3f}")

        if pck > best_pck:
            best_pck = pck
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    # Save best checkpoint
    ckpt_path = os.path.join(args.dataset, "student_float.pt")
    torch.save({
        "state_dict": best_state,
        "arch": args.arch,
        "best_val_pck": best_pck,
        "radius": args.radius,
    }, ckpt_path)
    print(f"\nBest val PCK@{args.radius:.0f}: {best_pck:.3f}")
    print(f"Saved → {ckpt_path}")

    # Plot curves
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax1 = plt.subplots(figsize=(8, 4))
        ax1.plot(hist["loss"], "b-", label="train loss")
        ax1.set_xlabel("epoch"); ax1.set_ylabel("focal loss", color="b")
        ax2 = ax1.twinx()
        ax2.plot(hist["pck"], "g-", label="val PCK")
        ax2.set_ylabel("val PCK", color="g"); ax2.set_ylim(0, 1)
        fig.tight_layout()
        curve_path = os.path.join(args.dataset, "train_curve.png")
        fig.savefig(curve_path, dpi=110)
        print(f"Curve → {curve_path}")
    except ImportError:
        print("(matplotlib not installed — skipped curve plot)")


if __name__ == "__main__":
    main()
