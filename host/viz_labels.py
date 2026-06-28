"""
viz_labels.py — Step 3: Visual sanity check for labels and heatmaps.

For each selected sample, saves a three-panel composite image:

  [Panel A — full frame]
    Original 1280×720 frame scaled to ~640px wide.
    Cyan rectangle = ROI boundary.
    Red boxes = all YOLO detections (including those outside ROI).
    Red confidence score above each box.

  [Panel B — ROI crop]
    384×128 grayscale ROI, upscaled 3× for visibility.
    Green boxes = detections whose center fell inside the ROI (kept).
    Green cross = detection center in ROI space.

  [Panel C — heatmap overlay]
    Same ROI upscaled 3×, blended with the 48×16 heatmap (HOT colormap).
    Hot-yellow peak = where the student model should focus.
    Faint gray grid = stride-8 heatmap cell boundaries.

Output: <dataset>/viz/viz_000001.jpg  (one file per visualized sample)

Usage:
  python host/viz_labels.py --labels data --dataset data/dataset [options]

  --n INT           max samples to visualize          (default: 30)
  --seed INT        random seed for sampling           (default: 42)
  --positive-only   only show frames with detections  (default: show all)
  --show            interactive display (any key=next, q=quit)
  --out-dir DIR     override viz output dir (default: <dataset>/viz)

Dependencies: pip install opencv-python numpy
"""

import argparse
import json
import os
import random
import sys

import cv2
import numpy as np

ROI_W, ROI_H = 384, 128
HM_W,  HM_H  = 48,  16
STRIDE        = 8
SCALE         = 3    # upscale factor for ROI panels


def draw_grid(img: np.ndarray, cell_w: int, cell_h: int, color=(60, 60, 60)):
    """Draw faint grid lines every cell_w × cell_h pixels."""
    h, w = img.shape[:2]
    for x in range(0, w, cell_w):
        cv2.line(img, (x, 0), (x, h - 1), color, 1)
    for y in range(0, h, cell_h):
        cv2.line(img, (0, y), (w - 1, y), color, 1)


def make_panel_full(bgr: np.ndarray, roi_x: int, roi_y: int,
                    orig_dets: list, target_h: int) -> np.ndarray:
    """Panel A: full frame scaled to ~640px wide with ROI box and all YOLO dets."""
    scale = 640.0 / bgr.shape[1]
    disp  = cv2.resize(bgr, None, fx=scale, fy=scale)

    # ROI boundary (cyan)
    cv2.rectangle(disp,
                  (int(roi_x * scale), int(roi_y * scale)),
                  (int((roi_x + ROI_W) * scale), int((roi_y + ROI_H) * scale)),
                  (0, 255, 255), 2)
    cv2.putText(disp, "ROI", (int(roi_x * scale) + 4, int(roi_y * scale) + 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

    # YOLO detections (red = rejected/other-class, green = kept in ROI)
    kept_roi_ids = {id(d) for d in orig_dets}   # placeholder; we use cls+conf label instead
    for det in orig_dets:
        cx, cy, w, h = det["cx"], det["cy"], det["w"], det["h"]
        x1 = int((cx - w / 2) * scale);  y1 = int((cy - h / 2) * scale)
        x2 = int((cx + w / 2) * scale);  y2 = int((cy + h / 2) * scale)
        cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 60, 230), 1)
        # Show "cls_id:conf" so you can identify which class id is the target
        cls_id = det.get("cls", "?")
        cv2.putText(disp, f"c{cls_id}:{det['conf']:.2f}",
                    (x1, max(0, y1 - 3)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (80, 180, 255), 1)

    return _pad_height(disp, target_h)


def make_panel_roi(gray: np.ndarray, kept_dets: list, target_h: int) -> np.ndarray:
    """Panel B: ROI upscaled with kept detection boxes in green."""
    disp = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    disp = cv2.resize(disp, (ROI_W * SCALE, ROI_H * SCALE),
                      interpolation=cv2.INTER_NEAREST)
    draw_grid(disp, STRIDE * SCALE, STRIDE * SCALE)   # stride-8 grid

    for det in kept_dets:
        cx_r, cy_r = det["cx_roi"], det["cy_roi"]
        w_r, h_r   = det.get("w_roi", 0.0), det.get("h_roi", 0.0)
        x1 = int((cx_r - w_r / 2) * SCALE);  y1 = int((cy_r - h_r / 2) * SCALE)
        x2 = int((cx_r + w_r / 2) * SCALE);  y2 = int((cy_r + h_r / 2) * SCALE)
        cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 220, 0), 1)
        # Detection center
        cx_px, cy_px = int(cx_r * SCALE), int(cy_r * SCALE)
        cv2.drawMarker(disp, (cx_px, cy_px), (0, 220, 0), cv2.MARKER_CROSS, 14, 1)
        cv2.putText(disp, f"({cx_r:.0f},{cy_r:.0f})",
                    (cx_px + 4, cy_px - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 100), 1)

    cv2.putText(disp, "ROI (kept dets, green)", (4, 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (180, 180, 180), 1)
    return _pad_height(disp, target_h)


def make_panel_heatmap(gray: np.ndarray, hm: np.ndarray,
                       kept_dets: list, target_h: int) -> np.ndarray:
    """Panel C: heatmap (HOT colormap) blended with ROI."""
    # Upscale heatmap to ROI display size
    hm_big   = cv2.resize(hm, (ROI_W * SCALE, ROI_H * SCALE),
                           interpolation=cv2.INTER_NEAREST)
    hm_color = cv2.applyColorMap((hm_big * 255).astype(np.uint8), cv2.COLORMAP_HOT)

    roi_bgr = cv2.cvtColor(
        cv2.resize(gray, (ROI_W * SCALE, ROI_H * SCALE),
                   interpolation=cv2.INTER_NEAREST),
        cv2.COLOR_GRAY2BGR
    )
    overlay = cv2.addWeighted(roi_bgr, 0.45, hm_color, 0.55, 0)
    draw_grid(overlay, STRIDE * SCALE, STRIDE * SCALE)  # stride grid

    # Draw heatmap peak
    if hm.max() > 0:
        peak_idx = int(hm.argmax())
        peak_gy, peak_gx = divmod(peak_idx, HM_W)
        px = int((peak_gx + 0.5) * STRIDE * SCALE)
        py = int((peak_gy + 0.5) * STRIDE * SCALE)
        cv2.drawMarker(overlay, (px, py), (0, 255, 255), cv2.MARKER_DIAMOND, 18, 2)
        cv2.putText(overlay, f"peak ({peak_gx},{peak_gy})", (px + 4, py - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)

    # Peak confidence value
    cv2.putText(overlay, f"heatmap (peak={hm.max():.3f})", (4, 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (200, 200, 200), 1)
    return _pad_height(overlay, target_h)


def _pad_height(img: np.ndarray, target_h: int) -> np.ndarray:
    h = img.shape[0]
    if h >= target_h:
        return img
    pad = np.full((target_h - h, img.shape[1], 3), 25, dtype=np.uint8)
    return np.vstack([img, pad])


def make_composite(bgr_full, gray_roi, heatmap, meta, orig_label) -> np.ndarray:
    roi_x, roi_y = meta["roi_xy"]
    kept_dets    = meta.get("detections", [])
    orig_dets    = orig_label.get("detections", [])

    panel_h = max(int(bgr_full.shape[0] * 640.0 / bgr_full.shape[1]),
                  ROI_H * SCALE)

    pA = make_panel_full   (bgr_full, roi_x, roi_y, orig_dets, panel_h)
    pB = make_panel_roi    (gray_roi,          kept_dets,       panel_h)
    pC = make_panel_heatmap(gray_roi, heatmap, kept_dets,       panel_h)

    sep = np.full((panel_h, 3, 3), 70, dtype=np.uint8)
    out = np.hstack([pA, sep, pB, sep, pC])

    # Header bar
    n_det   = len(kept_dets)
    peak_v  = float(heatmap.max())
    label   = (f"  {meta['stem']}   |   "
               f"{n_det} det(s) in ROI   |   "
               f"heatmap peak={peak_v:.3f}   |   "
               f"ROI top-left=({roi_x},{roi_y})")
    cv2.putText(out, label, (6, 16),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
    return out


def parse_args():
    ap = argparse.ArgumentParser(description="Visualize dataset labels and heatmaps")
    ap.add_argument("--labels",        default="data",          help="frames/ + labels/ parent dir")
    ap.add_argument("--dataset",       default="data/dataset",  help="Dataset dir (meta.json)")
    ap.add_argument("--n",             type=int, default=30,    help="Max samples to render")
    ap.add_argument("--seed",          type=int, default=42)
    ap.add_argument("--positive-only", action="store_true",     help="Only show positive samples")
    ap.add_argument("--show",          action="store_true",     help="Interactive display")
    ap.add_argument("--out-dir",       default=None,            help="Override viz output dir")
    return ap.parse_args()


def main():
    args = parse_args()

    meta_path = os.path.join(args.dataset, "meta.json")
    if not os.path.exists(meta_path):
        print(f"ERROR: {meta_path} not found — run make_dataset.py first.")
        sys.exit(1)

    with open(meta_path) as f:
        meta_all = json.load(f)

    if args.positive_only:
        meta_all = [m for m in meta_all if m.get("has_target")]

    rng     = random.Random(args.seed)
    samples = rng.sample(meta_all, min(args.n, len(meta_all)))

    viz_dir = args.out_dir or os.path.join(args.dataset, "viz")
    os.makedirs(viz_dir, exist_ok=True)

    # Figure out where images/ heatmaps/ live (with or without train/val subdir)
    def find_file(base, sub, category, stem, ext):
        for s in [sub, "train", "val", ""]:
            p = (os.path.join(base, s, category, stem + ext) if s
                 else os.path.join(base, category, stem + ext))
            if os.path.exists(p):
                return p
        return None

    def find_frame(stem):
        for ext in (".png", ".jpg", ".jpeg"):
            p = os.path.join(args.labels, "frames", stem + ext)
            if os.path.exists(p):
                return p
        return None

    for i, meta in enumerate(samples):
        stem = meta["stem"]
        sub  = meta.get("split", "")
        # Tiled samples carry a separate source_frame; fall back to stem for fixed mode.
        src  = meta.get("source_frame", stem)

        fp = find_frame(src)
        lp = os.path.join(args.labels, "labels", src + ".json")
        ip = find_file(args.dataset, sub, "images",   stem, ".png")
        hp = find_file(args.dataset, sub, "heatmaps", stem, ".npy")

        if not all([fp, lp, ip, hp]) or not os.path.exists(fp) or not os.path.exists(lp):
            print(f"  SKIP {stem}: missing files")
            continue

        bgr_full = cv2.imread(fp)
        with open(lp) as f:
            orig_label = json.load(f)
        gray_roi = cv2.imread(ip, cv2.IMREAD_GRAYSCALE)
        heatmap  = np.load(hp)

        viz = make_composite(bgr_full, gray_roi, heatmap, meta, orig_label)

        out_path = os.path.join(viz_dir, f"viz_{stem}.jpg")
        cv2.imwrite(out_path, viz, [cv2.IMWRITE_JPEG_QUALITY, 92])
        tag = "+" if meta.get("has_target") else "-"
        print(f"[{i+1:3d}/{len(samples)}] {tag} {stem}  "
              f"dets={len(meta.get('detections',[]))}  → {out_path}")

        if args.show:
            cv2.imshow("Dataset viz  [any key=next, q=quit]", viz)
            if cv2.waitKey(0) == ord("q"):
                break

    if args.show:
        cv2.destroyAllWindows()
    print(f"\nVisualization saved to: {viz_dir}/")
    print("Tips:")
    print("  If heatmap peaks look wrong → adjust --roi-x/--roi-y in make_dataset.py")
    print("  If too few positives → lower --min-conf or widen ROI")


if __name__ == "__main__":
    main()
