"""
make_dataset.py — Step 2: ROI crop + grayscale + 48×16 Gaussian heatmap labels.

Reads frames + labels produced by capture_frames.py / label_frames.py:
    <labels>/frames/<id>.png   (or .jpg)   1280×720 BGR
    <labels>/labels/<id>.json              full-frame YOLO detections (multi-class)

Produces training pairs:
    <out>/[train|val]/images/<id>.png       384×128 uint8 grayscale
    <out>/[train|val]/heatmaps/<id>.npy     (16, 48) float32 in [0, 1]
    <out>/meta.json                         per-sample metadata

Two modes (--mode):
  tile  (default) — full-frame sliding window. Slides a 384×128 window over the whole
                    1280×720 frame at configurable strides, producing many ROIs per frame
                    (translation augmentation). Each window's labels are transformed into
                    that window's coordinate space.
  fixed           — single 384×128 crop at (--roi-x, --roi-y). One ROI per frame.

Labelling rule (both modes):
  - Only detections of class --cls (the target) are used; all other classes are ignored,
    so a tile containing only non-target objects becomes a NEGATIVE (all-zero heatmap).
  - A detection is kept only if its CENTER falls inside the ROI; edge-clipped targets whose
    center is outside are dropped (matches what the ESP sees at demo time).
  - Each kept detection splats a Gaussian peak at (cx_roi/8, cy_roi/8); multiple targets use
    element-wise max (CenterNet convention).

Splitting:
  - Frame-level train/val split (--split): all tiles from one source frame go to the same
    split, so correlated crops never leak across train/val.

Negative balancing (tile mode):
  - --neg-ratio keeps all positive tiles + a random sample of negative (empty) tiles so the
    set isn't dominated by sky/ground. Subsampling is done per split.

Usage:
  python host/make_dataset.py --labels data --cls 2 --mode tile --split 0.85

Dependencies: pip install opencv-python numpy
"""

import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

ROI_W, ROI_H = 384, 128   # student model input size
HM_W,  HM_H  = 48,  16    # heatmap grid  (ROI / stride 8)
STRIDE        = 8
FRAME_W, FRAME_H = 1280, 720


def draw_gaussian(hm: np.ndarray, cx_hm: float, cy_hm: float, sigma: float) -> None:
    """
    Splat a 2D Gaussian peak into heatmap `hm` at fractional grid position (cx_hm, cy_hm).
    Uses element-wise max so multiple overlapping targets don't sum above 1.0.
    """
    H, W = hm.shape
    xs = np.arange(W, dtype=np.float32)
    ys = np.arange(H, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    g = np.exp(-((xx - cx_hm) ** 2 + (yy - cy_hm) ** 2) / (2.0 * sigma ** 2))
    np.maximum(hm, g, out=hm)


def tile_offsets(frame_w: int, frame_h: int, stride_x: int, stride_y: int):
    """
    Top-left (x, y) positions for a 384×128 window sliding over the frame.
    The last position on each axis is clamped so the window stays in-frame, guaranteeing
    the right/bottom edges are covered.
    """
    def axis(extent, win, stride):
        if extent <= win:
            return [0]
        pos = list(range(0, extent - win + 1, stride))
        if pos[-1] != extent - win:
            pos.append(extent - win)   # clamp last window to the edge
        return pos
    xs = axis(frame_w, ROI_W, stride_x)
    ys = axis(frame_h, ROI_H, stride_y)
    return [(x, y) for y in ys for x in xs]


def process_roi(bgr, detections, roi_x, roi_y, cls, min_conf, sigma):
    """
    Crop one ROI, build its grayscale image and heatmap from the target-class detections.
    Returns (gray uint8 [ROI_H,ROI_W], heatmap float32 [HM_H,HM_W], kept_dets list).
    """
    rx2, ry2 = roi_x + ROI_W, roi_y + ROI_H
    fh, fw = bgr.shape[:2]

    # Crop (clamp to frame, zero-pad if the window pokes past the edge)
    x1, y1 = max(0, roi_x), max(0, roi_y)
    x2, y2 = min(fw, rx2),  min(fh, ry2)
    crop = bgr[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    if gray.shape != (ROI_H, ROI_W):
        canvas = np.zeros((ROI_H, ROI_W), dtype=np.uint8)
        canvas[:gray.shape[0], :gray.shape[1]] = gray
        gray = canvas

    hm   = np.zeros((HM_H, HM_W), dtype=np.float32)
    kept = []
    for det in detections:
        if cls is not None and det.get("cls") != cls:
            continue
        if det["conf"] < min_conf:
            continue
        cx_f, cy_f = det["cx"], det["cy"]
        if not (roi_x <= cx_f < rx2 and roi_y <= cy_f < ry2):
            continue
        cx_roi = cx_f - roi_x
        cy_roi = cy_f - roi_y
        # Center the Gaussian on the nearest integer heatmap cell (CenterNet convention):
        # the peak cell becomes exactly 1.0, giving the focal loss a positive target.
        # Localization is cell-resolution (ESP recovers cx = gx*8 + 4), so the sub-cell
        # remainder is not used by the model.
        gx = min(max(int(round(cx_roi / STRIDE)), 0), HM_W - 1)
        gy = min(max(int(round(cy_roi / STRIDE)), 0), HM_H - 1)
        draw_gaussian(hm, gx, gy, sigma)
        kept.append({
            "cls":    det.get("cls"),
            "cx_roi": round(cx_roi, 2), "cy_roi": round(cy_roi, 2),
            "gx":     gx, "gy": gy,
            "w_roi":  round(det["w"], 2), "h_roi": round(det["h"], 2),
            "conf":   round(det["conf"], 4),
        })
    return gray, hm, kept


def find_frame_path(frames_dir: str, stem: str):
    """Frames may be .png (capture_frames.py) or .jpg (label_frames.py)."""
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(frames_dir, stem + ext)
        if os.path.exists(p):
            return p
    return None


def parse_args():
    ap = argparse.ArgumentParser(description="ROI crop + heatmap generation")
    ap.add_argument("--labels",   default="data",         help="Input dir (frames/ + labels/)")
    ap.add_argument("--out",      default="data/dataset", help="Output dataset dir")
    ap.add_argument("--mode",     choices=["tile", "fixed"], default="tile",
                    help="tile = full-frame sliding window (augmentation); fixed = single ROI")
    ap.add_argument("--cls",      type=int, default=2,
                    help="Target YOLO class id to label (default 2)")
    ap.add_argument("--min-conf", type=float, default=0.30, help="Drop detections below this conf")
    ap.add_argument("--sigma",    type=float, default=2.0,  help="Gaussian sigma (heatmap cells)")
    # tile mode
    ap.add_argument("--tile-stride-x", type=int, default=224, help="Horizontal slide stride (px)")
    ap.add_argument("--tile-stride-y", type=int, default=96,  help="Vertical slide stride (px)")
    ap.add_argument("--neg-ratio",     type=float, default=1.0,
                    help="Keep this many negative tiles per positive tile (per split)")
    # fixed mode
    ap.add_argument("--roi-x", type=int, default=448, help="[fixed] ROI left edge (px)")
    ap.add_argument("--roi-y", type=int, default=296, help="[fixed] ROI top edge (px)")
    # split
    ap.add_argument("--split", type=float, default=0.85, help="train fraction (frame-level)")
    ap.add_argument("--seed",  type=int,   default=42,   help="Random seed")
    # data cleaning
    ap.add_argument("--exclude", default=None,
                    help="Text file of frame numbers (one per line) to drop entirely "
                         "(e.g. data/bad_data.txt — mislabeled frames)")
    return ap.parse_args()


def load_exclude(path):
    """Read a list of frame numbers and return the set of zero-padded stems to skip."""
    if not path or not os.path.exists(path):
        return set()
    stems = set()
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            try:
                stems.add(f"{int(line):06d}")
            except ValueError:
                stems.add(line)   # already a stem
    return stems


def main():
    args = parse_args()
    rng = random.Random(args.seed)

    frames_dir = os.path.join(args.labels, "frames")
    labels_dir = os.path.join(args.labels, "labels")
    lfiles = sorted(f for f in os.listdir(labels_dir) if f.endswith(".json"))
    if not lfiles:
        print(f"ERROR: no .json files in {labels_dir}")
        sys.exit(1)

    excluded = load_exclude(args.exclude)
    if excluded:
        before = len(lfiles)
        lfiles = [f for f in lfiles if f[:-5] not in excluded]
        print(f"Excluded  : {before - len(lfiles)} mislabeled frames "
              f"(from {args.exclude}) → {len(lfiles)} frames remain")

    if args.cls is None:
        print("WARNING: --cls not set — all classes will be labelled into heatmaps.")
    print(f"Mode      : {args.mode}   target cls={args.cls}   min_conf={args.min_conf}")
    if args.mode == "tile":
        offs = tile_offsets(FRAME_W, FRAME_H, args.tile_stride_x, args.tile_stride_y)
        print(f"Tiling    : stride=({args.tile_stride_x},{args.tile_stride_y}) "
              f"→ {len(offs)} tiles/frame   neg_ratio={args.neg_ratio}")
    else:
        offs = [(args.roi_x, args.roi_y)]
        print(f"Fixed ROI : top-left=({args.roi_x},{args.roi_y})")
    print(f"Sigma     : {args.sigma} cells (~{args.sigma*STRIDE:.0f} px)   split={args.split}")

    # ── Frame-level train/val assignment ──────────────────────────────────────
    stems = [lf[:-5] for lf in lfiles]
    shuffled = stems[:]
    rng.shuffle(shuffled)
    n_train = int(len(shuffled) * args.split)
    frame_split = {s: ("train" if i < n_train else "val") for i, s in enumerate(shuffled)}

    # ── Generate all ROI records ──────────────────────────────────────────────
    # records: list of dict(stem, split, gray, hm, meta)
    records = []
    for stem in stems:
        fp = find_frame_path(frames_dir, stem)
        if fp is None:
            continue
        bgr = cv2.imread(fp)
        if bgr is None:
            continue
        if (bgr.shape[1], bgr.shape[0]) != (FRAME_W, FRAME_H):
            bgr = cv2.resize(bgr, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)
        with open(os.path.join(labels_dir, stem + ".json")) as f:
            dets = json.load(f)["detections"]

        for (rx, ry) in offs:
            gray, hm, kept = process_roi(bgr, dets, rx, ry, args.cls, args.min_conf, args.sigma)
            sample_id = f"{stem}_x{rx}_y{ry}" if args.mode == "tile" else stem
            records.append({
                "stem": sample_id, "source_frame": stem, "split": frame_split[stem],
                "gray": gray, "hm": hm,
                "meta": {
                    "stem": sample_id, "source_frame": stem, "split": frame_split[stem],
                    "roi_xy": [rx, ry], "detections": kept, "has_target": len(kept) > 0,
                },
            })

    if not records:
        print("No samples produced — check frame paths / class id.")
        sys.exit(1)

    # ── Negative balancing (per split) ────────────────────────────────────────
    kept_records = []
    for split in ("train", "val"):
        pos = [r for r in records if r["split"] == split and r["meta"]["has_target"]]
        neg = [r for r in records if r["split"] == split and not r["meta"]["has_target"]]
        if args.mode == "tile" and args.neg_ratio >= 0:
            keep_neg = min(len(neg), int(round(len(pos) * args.neg_ratio)))
            rng.shuffle(neg)
            neg = neg[:keep_neg]
        kept_records.extend(pos + neg)
        print(f"  [{split}] {len(pos)} positive + {len(neg)} negative kept")

    # ── Write to disk ─────────────────────────────────────────────────────────
    for split in ("train", "val"):
        os.makedirs(os.path.join(args.out, split, "images"),   exist_ok=True)
        os.makedirs(os.path.join(args.out, split, "heatmaps"), exist_ok=True)

    meta_all = []
    for r in kept_records:
        split = r["split"]
        img_p = os.path.join(args.out, split, "images",   r["stem"] + ".png")
        hm_p  = os.path.join(args.out, split, "heatmaps", r["stem"] + ".npy")
        cv2.imwrite(img_p, r["gray"])
        np.save(hm_p, r["hm"])
        meta_all.append(r["meta"])

    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta_all, f, indent=2)

    total = len(meta_all)
    pos   = sum(1 for m in meta_all if m["has_target"])
    tr    = sum(1 for m in meta_all if m["split"] == "train")
    print(f"\nDataset: {total} samples  ({pos} positive, {total-pos} negative)")
    print(f"  train: {tr}   val: {total-tr}")
    print(f"  → {args.out}/  (train/ val/ subdirs, meta.json)")


if __name__ == "__main__":
    main()
