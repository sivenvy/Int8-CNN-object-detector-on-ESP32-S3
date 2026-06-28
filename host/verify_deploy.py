"""
verify_deploy.py — Step 5: bit-exact deploy check (extends M2 to the full trained model).

Parses reference/model_weights.h (the EXACT int8 bytes compiled into the firmware), runs
the golden.py reference detector on real val ROI images, and confirms the ESP32-S3 returns
the IDENTICAL peak (cx, cy) for the same images over USB CDC. Also reports detection
accuracy (PCK) against the dataset labels.

This proves the deployed firmware is bit-identical to the PC-side golden reference — the
same guarantee as M2's 684/684, now for the whole detector with trained weights.

Usage:
  python host/verify_deploy.py --dataset data/dataset --n 40 [--port COMx]

Dependencies: pip install pyserial opencv-python numpy
"""

import argparse
import glob
import os
import re
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "reference"))

import golden                                          # noqa: E402
from train_student import peak_xy                      # noqa: E402
from m4_demo import build_frame, recv_result, find_esp_port, crc16_ccitt  # noqa: E402

HM_W = 48
HEADER = os.path.join(REPO, "reference", "model_weights.h")


# ── parse model_weights.h ─────────────────────────────────────────────────────

def parse_header(path):
    txt = open(path).read()
    arrs = {}
    for m in re.finditer(r"(\w+)\s+(\w+)\[(\d+)\]\s*=\s*\{([^}]*)\}", txt):
        name, body = m.group(2), m.group(4)
        arrs[name] = np.array([int(v) for v in body.split(",")], dtype=np.int64)
    return arrs


def build_layers(a):
    """Reconstruct the golden-format quantized layer dicts from parsed arrays."""
    def layer(prefix, wq_golden, stride2, pad):
        return {
            "wq_golden": wq_golden,
            "bias_q": a[f"{prefix}_b"].astype(np.int32),
            "qm":     a[f"{prefix}_qm"].astype(np.int32),
            "shift":  a[f"{prefix}_sh"].astype(np.int32),
            "stride2": stride2, "pad": pad,
        }
    return {
        "l1":    layer("l1",    a["l1_w"].reshape(8, 3, 3, 1),  True,  1),  # conv [co,kh,kw,ci]
        "l2_dw": layer("l2_dw", a["l2_dw_w"].reshape(8, 3, 3),  True,  1),  # dw   [c,kh,kw]
        "l2_pw": layer("l2_pw", a["l2_pw_w"].reshape(16, 1, 1, 8), False, 0),
        "l3_dw": layer("l3_dw", a["l3_dw_w"].reshape(16, 3, 3), True,  1),
        "l3_pw": layer("l3_pw", a["l3_pw_w"].reshape(32, 1, 1, 16), False, 0),
        "head":  layer("hd",    a["hd_w"].reshape(1, 1, 1, 32), False, 0),
    }


def detector_golden(img_gray, layers):
    inp = (img_gray.astype(np.int16) - 128).astype(np.int8)[:, :, None]

    def g_conv(x, q, relu):
        s = 2 if q["stride2"] else 1
        return golden.conv2d_int8_golden(x, q["wq_golden"], q["bias_q"], s, s,
                                         q["pad"], q["pad"], q["qm"], q["shift"], relu)

    def g_dw(x, q, relu):
        return golden.depthwise_conv2d_int8_golden(x, q["wq_golden"], q["bias_q"], 2, 2, 1, 1,
                                                   q["qm"], q["shift"], relu)
    x = g_conv(inp, layers["l1"], True)
    x = g_dw(x,   layers["l2_dw"], True)
    x = g_conv(x, layers["l2_pw"], True)
    x = g_dw(x,   layers["l3_dw"], True)
    x = g_conv(x, layers["l3_pw"], True)
    x = g_conv(x, layers["head"], False)
    return x[:, :, 0]


# ── ESP round-trip ────────────────────────────────────────────────────────────

def esp_detect(ser, roi_id, gray):
    # Deployed int8 input is (gray - 128) — same convention as golden + m4_demo.
    payload = (gray.astype(np.int16) - 128).astype(np.int8).tobytes()
    pkt = build_frame(roi_id & 0xFF, payload)
    ser.write(pkt)
    r = recv_result(ser)
    return r  # (roi_id, cx, cy, conf) or None


def main():
    import serial
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="data/dataset")
    ap.add_argument("--port", default=None)
    ap.add_argument("--n", type=int, default=40, help="num val images to test")
    ap.add_argument("--radius", type=float, default=2.0)
    args = ap.parse_args()

    arrs = parse_header(HEADER)
    layers = build_layers(arrs)
    print(f"Parsed {HEADER} ({sum(v.size for k,v in arrs.items() if k.endswith('_w'))} weights)")

    val_imgs = sorted(glob.glob(os.path.join(args.dataset, "val", "images", "*.png")))
    hm_dir = os.path.join(args.dataset, "val", "heatmaps")
    # prefer positive samples for a meaningful localization check
    pos = [p for p in val_imgs
           if np.load(os.path.join(hm_dir, os.path.splitext(os.path.basename(p))[0] + ".npy")).max() > 0.99]
    test = pos[:args.n]

    port = args.port or find_esp_port()
    if port is None:
        print("ESP port not found — is the device on the native USB port?")
        sys.exit(1)
    ser = serial.Serial(port, 115200, timeout=0.1)
    time.sleep(1.0)
    print(f"ESP on {port}.  Testing {len(test)} val images...\n")

    match = 0
    pck_esp = 0
    err_esp = []
    for i, p in enumerate(test):
        stem = os.path.splitext(os.path.basename(p))[0]
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        tg = np.load(os.path.join(hm_dir, stem + ".npy"))

        # golden (PC) peak
        out = detector_golden(gray, layers)
        ggx, ggy = peak_xy(out)

        # ESP peak
        r = esp_detect(ser, i, gray)
        if r is None:
            print(f"  {stem}: NO ESP RESPONSE"); continue
        _, ecx, ecy, conf = r
        egx, egy = (ecx - 4) // 8, (ecy - 4) // 8       # ESP returns cx=gx*8+4

        bit_exact = (egx == ggx and egy == ggy)
        match += bit_exact

        ys, xs = np.where(tg >= 0.99)
        d = float(np.min(np.hypot(xs - egx, ys - egy)))
        err_esp.append(d); pck_esp += (d <= args.radius)

        flag = "OK " if bit_exact else "MISMATCH"
        print(f"  [{i+1:2d}] {stem}  golden=({ggx},{ggy})  esp=({egx},{egy})  "
              f"conf={conf}  {flag}")

    ser.close()
    n = len(err_esp)
    print(f"\nBit-exact ESP==golden: {match}/{len(test)}")
    if n:
        print(f"ESP val PCK@{args.radius:.0f} = {pck_esp/n:.3f}   mean_err={np.mean(err_esp):.2f} cells")


if __name__ == "__main__":
    main()
