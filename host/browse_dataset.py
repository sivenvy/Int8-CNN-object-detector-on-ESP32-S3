"""
browse_dataset.py — Interactive labelImg-style browser for the tiled dataset.

Lets you flip through every (image, heatmap) pair produced by make_dataset.py and verify
the labels are correct BEFORE training. Shows, side by side:

  [Left ] ROI grayscale (×3) with green target boxes + center marks + stride-8 grid.
  [Right] same ROI blended with the 48×16 heatmap (HOT colormap) + predicted-cell peak.

Press 'o' to pop the SOURCE full frame in a second window, with the ROI rectangle and the
target boxes drawn — confirms the crop position and coordinate transform.

Controls:
  →  / n / SPACE   next sample
  ←  / p           previous sample
  f                cycle filter: all → positive-only → negative-only
  o                toggle source full-frame context window
  g                jump to index (type number in the terminal)
  s                save current composite to <dataset>/viz/
  q / ESC          quit

Usage:
  python host/browse_dataset.py --labels data --dataset data/dataset

Dependencies: pip install opencv-python numpy
"""

import argparse
import json
import os
import sys

import cv2
import numpy as np

ROI_W, ROI_H = 384, 128
HM_W,  HM_H  = 48,  16
STRIDE        = 8
SCALE         = 3          # ROI upscale for display
WIN           = "browse_dataset"
CTX_WIN       = "source frame (o=toggle)"


# ── path resolution ───────────────────────────────────────────────────────────

def find_in_split(dataset, split, category, stem, ext):
    for s in [split, "train", "val", ""]:
        p = (os.path.join(dataset, s, category, stem + ext) if s
             else os.path.join(dataset, category, stem + ext))
        if os.path.exists(p):
            return p
    return None


def find_frame(labels_dir, stem):
    for ext in (".png", ".jpg", ".jpeg"):
        p = os.path.join(labels_dir, "frames", stem + ext)
        if os.path.exists(p):
            return p
    return None


# ── drawing ───────────────────────────────────────────────────────────────────

def draw_grid(img, cell, color=(55, 55, 55)):
    h, w = img.shape[:2]
    for x in range(0, w, cell):
        cv2.line(img, (x, 0), (x, h - 1), color, 1)
    for y in range(0, h, cell):
        cv2.line(img, (0, y), (w - 1, y), color, 1)


def panel_roi(gray, dets):
    disp = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    disp = cv2.resize(disp, (ROI_W * SCALE, ROI_H * SCALE), interpolation=cv2.INTER_NEAREST)
    draw_grid(disp, STRIDE * SCALE)
    for d in dets:
        cx, cy = d["cx_roi"], d["cy_roi"]
        w, h   = d.get("w_roi", 0), d.get("h_roi", 0)
        x1, y1 = int((cx - w / 2) * SCALE), int((cy - h / 2) * SCALE)
        x2, y2 = int((cx + w / 2) * SCALE), int((cy + h / 2) * SCALE)
        cv2.rectangle(disp, (x1, y1), (x2, y2), (0, 220, 0), 1)
        cpx, cpy = int(cx * SCALE), int(cy * SCALE)
        cv2.drawMarker(disp, (cpx, cpy), (0, 220, 0), cv2.MARKER_CROSS, 14, 1)
        cv2.putText(disp, f"({cx:.0f},{cy:.0f})", (cpx + 4, cpy - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 255, 120), 1)
    cv2.putText(disp, "ROI + target boxes", (4, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    return disp


def panel_heatmap(gray, hm):
    hm_big   = cv2.resize(hm, (ROI_W * SCALE, ROI_H * SCALE), interpolation=cv2.INTER_NEAREST)
    hm_color = cv2.applyColorMap((np.clip(hm_big, 0, 1) * 255).astype(np.uint8), cv2.COLORMAP_HOT)
    roi_bgr  = cv2.cvtColor(cv2.resize(gray, (ROI_W * SCALE, ROI_H * SCALE),
                                       interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
    overlay  = cv2.addWeighted(roi_bgr, 0.45, hm_color, 0.55, 0)
    draw_grid(overlay, STRIDE * SCALE)
    if hm.max() > 0:
        gy, gx = divmod(int(hm.argmax()), HM_W)
        px, py = int((gx + 0.5) * STRIDE * SCALE), int((gy + 0.5) * STRIDE * SCALE)
        cv2.drawMarker(overlay, (px, py), (0, 255, 255), cv2.MARKER_DIAMOND, 16, 2)
    cv2.putText(overlay, f"heatmap (peak={hm.max():.3f})", (4, 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    return overlay


def composite(gray, hm, meta, idx, total, flt):
    left  = panel_roi(gray, meta.get("detections", []))
    right = panel_heatmap(gray, hm)
    sep   = np.full((left.shape[0], 4, 3), 70, dtype=np.uint8)
    body  = np.hstack([left, sep, right])

    bar = np.full((30, body.shape[1], 3), 30, dtype=np.uint8)
    tag = "POS" if meta.get("has_target") else "NEG"
    txt = (f" [{idx+1}/{total}] {meta['stem']}  ({tag}, {len(meta.get('detections',[]))} det)"
           f"  split={meta.get('split','?')}  filter={flt}")
    cv2.putText(bar, txt, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (230, 230, 230), 1)
    return np.vstack([bar, body])


def show_context(labels_dir, meta):
    src = meta.get("source_frame", meta["stem"])
    fp  = find_frame(labels_dir, src)
    if fp is None:
        return
    bgr = cv2.imread(fp)
    if bgr is None:
        return
    rx, ry = meta.get("roi_xy", [0, 0])
    scale  = 900.0 / bgr.shape[1]
    disp   = cv2.resize(bgr, None, fx=scale, fy=scale)
    cv2.rectangle(disp, (int(rx * scale), int(ry * scale)),
                  (int((rx + ROI_W) * scale), int((ry + ROI_H) * scale)), (0, 255, 255), 2)
    for d in meta.get("detections", []):
        # detection center back to full-frame coords
        fx, fy = rx + d["cx_roi"], ry + d["cy_roi"]
        cv2.circle(disp, (int(fx * scale), int(fy * scale)), 5, (0, 220, 0), 2)
    cv2.putText(disp, f"{src}  ROI top-left=({rx},{ry})", (6, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    cv2.imshow(CTX_WIN, disp)


# ── main loop ─────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels",  default="data",         help="frames/ + labels/ parent")
    ap.add_argument("--dataset", default="data/dataset", help="dataset dir (meta.json)")
    ap.add_argument("--start",   type=int, default=0,    help="start index")
    args = ap.parse_args()

    meta_path = os.path.join(args.dataset, "meta.json")
    if not os.path.exists(meta_path):
        print(f"ERROR: {meta_path} not found — run make_dataset.py first.")
        sys.exit(1)
    with open(meta_path) as f:
        all_meta = json.load(f)
    print(f"Loaded {len(all_meta)} samples from {meta_path}")
    print("Controls: n/→ next  p/← prev  f filter  o context  g goto  s save  q quit")

    filters = ["all", "positive", "negative"]
    fi = 0

    def view():
        if filters[fi] == "positive":
            return [m for m in all_meta if m.get("has_target")]
        if filters[fi] == "negative":
            return [m for m in all_meta if not m.get("has_target")]
        return all_meta

    cur = view()
    idx = max(0, min(args.start, len(cur) - 1))
    ctx_on = False

    while True:
        meta = cur[idx]
        gray = cv2.imread(find_in_split(args.dataset, meta.get("split", ""), "images",
                                        meta["stem"], ".png"), cv2.IMREAD_GRAYSCALE)
        hm   = np.load(find_in_split(args.dataset, meta.get("split", ""), "heatmaps",
                                     meta["stem"], ".npy"))
        canvas = composite(gray, hm, meta, idx, len(cur), filters[fi])
        cv2.imshow(WIN, canvas)
        if ctx_on:
            show_context(args.labels, meta)

        k = cv2.waitKey(0) & 0xFF
        if k in (ord('q'), 27):
            break
        elif k in (ord('n'), ord(' '), 83, 84):       # n, space, →, ↓
            idx = (idx + 1) % len(cur)
        elif k in (ord('p'), 81, 82):                 # p, ←, ↑
            idx = (idx - 1) % len(cur)
        elif k == ord('f'):
            fi = (fi + 1) % len(filters)
            cur = view()
            idx = min(idx, len(cur) - 1) if cur else 0
            if not cur:
                print(f"(no samples in filter '{filters[fi]}')"); fi = 0; cur = view()
        elif k == ord('o'):
            ctx_on = not ctx_on
            if not ctx_on:
                cv2.destroyWindow(CTX_WIN)
        elif k == ord('g'):
            try:
                n = int(input(f"goto index (0-{len(cur)-1}): "))
                idx = max(0, min(n, len(cur) - 1))
            except (ValueError, EOFError):
                print("  invalid")
        elif k == ord('s'):
            outd = os.path.join(args.dataset, "viz")
            os.makedirs(outd, exist_ok=True)
            outp = os.path.join(outd, f"browse_{meta['stem']}.jpg")
            cv2.imwrite(outp, canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
            print(f"  saved {outp}")

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
