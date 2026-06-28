"""
export_weights.py — Step 4: PTQ calibrate → int8 → reference/model_weights.h + verify.

Post-training-quantizes the float checkpoint (student_float.pt, arch v2) to the project's
symmetric int8 convention and writes reference/model_weights.h in the exact gen_weights.py
format. Then verifies the int8 model by running the bit-exact golden reference
(reference/golden.py) on the val set and comparing PCK to the float model.

Quantization convention (matches quant.h):
  activations : int8 symmetric per-tensor   (zero_point = 0,  s = absmax/127)
  weights     : int8 symmetric per-output-channel
  acc         : int32
  requant M[oc] = s_in * s_w[oc] / s_out  →  (qm in Q0.31, shift) via frexp
  bias_q[oc]  = round(bias_f[oc] / (s_in * s_w[oc]))  → int32

Input scale is FIXED at s_in = 1/128: the float input is (gray-128)/128, so the deployed
int8 input is exactly (gray-128) — consistent with m4_demo.py and the firmware.

Usage:
  python host/export_weights.py --dataset data/dataset --verify

Dependencies: pip install torch opencv-python numpy
"""

import argparse
import glob
import math
import os
import sys

import cv2
import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)                          # train_student.StudentNet
sys.path.insert(0, os.path.join(REPO, "reference"))  # golden

from train_student import StudentNet, peak_xy      # noqa: E402
import golden                                        # noqa: E402

HM_W, HM_H = 48, 16
S_IN = 1.0 / 128.0          # fixed input scale (float input = (gray-128)/128)


# ─────────────────────────────────────────────────────────────────────────────
# Quantization helpers
# ─────────────────────────────────────────────────────────────────────────────

def quantize_multiplier(M):
    """
    Decompose a positive real M into (qm, shift) with M = (qm / 2^31) * 2^shift,
    qm in [2^30, 2^31) (i.e. [0x40000000, 0x7FFFFFFF]). Matches quant.h:
    shift < 0 → right-shift after SRDMH (the common case for int8 output).
    """
    if M <= 0:
        return 0, 0
    mant, exp = math.frexp(M)           # M = mant * 2^exp,  mant in [0.5, 1)
    qm = int(round(mant * (1 << 31)))
    shift = exp
    if qm == (1 << 31):                 # rounded up to 2^31 → renormalize
        qm //= 2
        shift += 1
    assert 0x40000000 <= qm <= 0x7FFFFFFF, f"qm out of range: {qm:#x}"
    return qm, shift


def per_channel_weight_quant(W):
    """
    W: float tensor [c_out, ...]. Symmetric per-output-channel int8.
    Returns (wq int8 ndarray same shape, s_w float ndarray [c_out]).
    """
    W = W.detach().cpu().numpy().astype(np.float64)
    c_out = W.shape[0]
    flat = W.reshape(c_out, -1)
    absmax = np.max(np.abs(flat), axis=1)
    s_w = np.where(absmax > 0, absmax / 127.0, 1.0)         # avoid /0 on dead channels
    wq = np.round(flat / s_w[:, None]).clip(-127, 127).astype(np.int8)
    return wq.reshape(W.shape), s_w


def quant_layer(W, b, s_in, s_out):
    """
    Quantize one conv layer. Returns dict with wq (int8, torch layout), bias_q (int32),
    qm (int32 [c_out]), shift (int [c_out]), s_w (float [c_out]).
    """
    wq, s_w = per_channel_weight_quant(W)
    b = b.detach().cpu().numpy().astype(np.float64)
    bias_scale = s_in * s_w                                  # acc scale per channel
    bias_q = np.round(b / bias_scale).astype(np.int64)
    bias_q = np.clip(bias_q, -(1 << 31), (1 << 31) - 1).astype(np.int32)
    M = (s_in * s_w) / s_out
    qm, sh = np.zeros_like(s_w, dtype=np.int64), np.zeros_like(s_w, dtype=np.int64)
    for i, m in enumerate(M):
        qm[i], sh[i] = quantize_multiplier(float(m))
    return {"wq": wq, "bias_q": bias_q, "qm": qm.astype(np.int64),
            "shift": sh.astype(np.int64), "s_w": s_w}


# ─────────────────────────────────────────────────────────────────────────────
# Calibration — collect per-layer post-activation abs-max
# ─────────────────────────────────────────────────────────────────────────────

def forward_capture(model, x):
    """Run v2 forward, returning post-activation tensors for each stage."""
    acts = {}
    a = F.relu(model.l1(x));    acts["l1"]    = a
    a = F.relu(model.l2_dw(a)); acts["l2_dw"] = a
    a = F.relu(model.l2_pw(a)); acts["l2_pw"] = a
    a = F.relu(model.l3_dw(a)); acts["l3_dw"] = a
    a = F.relu(model.l3_pw(a)); acts["l3_pw"] = a
    a = model.head(a);          acts["head"]  = a
    return acts


@torch.no_grad()
def calibrate(model, img_paths, device, percentile=None):
    """Return {layer: activation_scale} using abs-max (or percentile) over calibration imgs."""
    keys = ["l1", "l2_dw", "l2_pw", "l3_pw", "l3_dw", "head"]
    absvals = {k: [] for k in keys}
    for p in img_paths:
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        x = torch.from_numpy((gray.astype(np.float32) - 128.0) / 128.0)[None, None].to(device)
        acts = forward_capture(model, x)
        for k in keys:
            v = acts[k].abs().cpu().numpy().ravel()
            absvals[k].append(np.percentile(v, percentile) if percentile else v.max())
    scales = {"input": S_IN}
    for k in keys:
        amax = float(np.max(absvals[k]))
        scales[k] = max(amax, 1e-8) / 127.0
    return scales


# ─────────────────────────────────────────────────────────────────────────────
# C header emission (gen_weights.py format)
# ─────────────────────────────────────────────────────────────────────────────

def c_arr(name, arr, ctype):
    flat = np.asarray(arr).ravel().tolist()
    return f"static const {ctype} {name}[{len(flat)}] = {{{', '.join(str(int(v)) for v in flat)}}};\n"


def emit_header(path, layers, scales, ckpt_info):
    L = []
    L.append("// AUTO-GENERATED by host/export_weights.py — DO NOT EDIT BY HAND\n")
    L.append(f"// Source checkpoint: {ckpt_info}\n")
    L.append("// int8 symmetric (act per-tensor, weights per-channel); see quant.h\n")
    L.append("// Per-tensor activation scales:\n")
    for k in ["input", "l1", "l2_dw", "l2_pw", "l3_dw", "l3_pw", "head"]:
        L.append(f"//   {k:7s} s={scales[k]:.6g}\n")
    L.append("#pragma once\n#include <stdint.h>\n\n")

    def block(prefix, q):
        L.append(c_arr(f"{prefix}_w",  q["wq_export"], "int8_t"))
        L.append(c_arr(f"{prefix}_b",  q["bias_q"],    "int32_t"))
        L.append(c_arr(f"{prefix}_qm", q["qm"],        "int32_t"))
        L.append(c_arr(f"{prefix}_sh", q["shift"],     "int"))
        L.append("\n")

    L.append("// ── layer 1: Conv(1→8,3×3,s2,p1)  384×128→192×64×8 ──────────────\n")
    block("l1", layers["l1"])
    L.append("// ── layer 2: DW(c=8) + PW(8→16) ─────────────────────────────────\n")
    block("l2_dw", layers["l2_dw"]); block("l2_pw", layers["l2_pw"])
    L.append("// ── layer 3: DW(c=16) + PW(16→32) ───────────────────────────────\n")
    block("l3_dw", layers["l3_dw"]); block("l3_pw", layers["l3_pw"])
    L.append("// ── head: PW(32→1), no relu ─────────────────────────────────────\n")
    block("hd", layers["head"])

    with open(path, "w") as f:
        f.writelines(L)


# ─────────────────────────────────────────────────────────────────────────────
# Verify via golden.py int8 reference
# ─────────────────────────────────────────────────────────────────────────────

def detector_golden(img_gray, layers):
    """Full int8 forward using golden.py ops. img_gray uint8 → returns 16×48 head out int8."""
    inp = (img_gray.astype(np.int16) - 128).astype(np.int8)[:, :, None]   # [H,W,1]

    def g_conv(inp, q, relu):
        return golden.conv2d_int8_golden(
            inp, q["wq_golden"], q["bias_q"], 2 if q["stride2"] else 1,
            2 if q["stride2"] else 1, q["pad"], q["pad"],
            q["qm"].astype(np.int32), q["shift"].astype(np.int32), relu)

    def g_dw(inp, q, relu):
        return golden.depthwise_conv2d_int8_golden(
            inp, q["wq_golden"], q["bias_q"], 2, 2, 1, 1,
            q["qm"].astype(np.int32), q["shift"].astype(np.int32), relu)

    x = g_conv(inp, layers["l1"], True)         # 192×64×8
    x = g_dw(x,   layers["l2_dw"], True)        # 96×32×8
    x = g_conv(x, layers["l2_pw"], True)        # 96×32×16
    x = g_dw(x,   layers["l3_dw"], True)        # 48×16×16
    x = g_conv(x, layers["l3_pw"], True)        # 48×16×32
    x = g_conv(x, layers["head"], False)        # 48×16×1
    return x[:, :, 0]


def eval_golden(layers, val_dir, radius=2.0, limit=None):
    img_paths = sorted(glob.glob(os.path.join(val_dir, "images", "*.png")))
    hm_dir = os.path.join(val_dir, "heatmaps")
    if limit:
        img_paths = img_paths[:limit]
    hits = total = 0
    errs = []
    for p in img_paths:
        stem = os.path.splitext(os.path.basename(p))[0]
        tg = np.load(os.path.join(hm_dir, stem + ".npy"))
        if tg.max() < 0.99:
            continue
        gray = cv2.imread(p, cv2.IMREAD_GRAYSCALE)
        out = detector_golden(gray, layers)
        gx, gy = peak_xy(out)
        ys, xs = np.where(tg >= 0.99)
        d = float(np.min(np.hypot(xs - gx, ys - gy)))
        errs.append(d); total += 1
        if d <= radius:
            hits += 1
    return (hits / total if total else 0.0), (float(np.mean(errs)) if errs else 0.0), total


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset",   default="data/dataset")
    ap.add_argument("--ckpt",      default=None, help="default <dataset>/student_float.pt")
    ap.add_argument("--out",       default=os.path.join(REPO, "reference", "model_weights.h"))
    ap.add_argument("--calib-n",   type=int, default=300, help="num calibration images")
    ap.add_argument("--percentile", type=float, default=None, help="e.g. 99.9 (default: abs-max)")
    ap.add_argument("--verify",    action="store_true")
    ap.add_argument("--verify-limit", type=int, default=None, help="cap val images in verify")
    ap.add_argument("--radius",    type=float, default=2.0)
    ap.add_argument("--device",    default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt_path = args.ckpt or os.path.join(args.dataset, "student_float.pt")
    ckpt = torch.load(ckpt_path, map_location=args.device)
    if ckpt.get("arch") != "v2":
        print(f"WARNING: checkpoint arch is {ckpt.get('arch')}, expected v2")
    model = StudentNet(arch="v2").to(args.device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    print(f"Loaded {ckpt_path}  (float val PCK={ckpt.get('best_val_pck'):.3f})")

    # ── Calibrate activation scales ───────────────────────────────────────────
    calib_imgs = sorted(glob.glob(os.path.join(args.dataset, "train", "images", "*.png")))[:args.calib_n]
    scales = calibrate(model, calib_imgs, args.device, args.percentile)
    print("Activation scales:")
    for k in ["input", "l1", "l2_dw", "l2_pw", "l3_dw", "l3_pw", "head"]:
        print(f"  {k:7s} {scales[k]:.6g}")

    # ── Quantize each layer ───────────────────────────────────────────────────
    # (module, s_in_key, s_out_key, kind, stride2, pad)
    spec = {
        "l1":    (model.l1,    "input", "l1",    "conv", True,  1),
        "l2_dw": (model.l2_dw, "l1",    "l2_dw", "dw",   True,  1),
        "l2_pw": (model.l2_pw, "l2_dw", "l2_pw", "pw",   False, 0),
        "l3_dw": (model.l3_dw, "l2_pw", "l3_dw", "dw",   True,  1),
        "l3_pw": (model.l3_pw, "l3_dw", "l3_pw", "pw",   False, 0),
        "head":  (model.head,  "l3_pw", "head",  "pw",   False, 0),
    }
    layers = {}
    for name, (mod, si, so, kind, stride2, pad) in spec.items():
        q = quant_layer(mod.weight, mod.bias, scales[si], scales[so])
        q["stride2"], q["pad"], q["kind"] = stride2, pad, kind
        wq = q["wq"]                                   # torch layout [c_out, c_in, kH, kW]
        if kind == "dw":
            # C export [c][kh][kw]; golden expects [c, kH, kW]
            q["wq_export"] = wq.reshape(wq.shape[0], -1)          # [c, 9]
            q["wq_golden"] = wq.reshape(wq.shape[0], wq.shape[2], wq.shape[3])  # [c,3,3]
        else:
            # standard/pointwise conv: C export [c_out][kh][kw][c_in]; golden [c_out,kH,kW,c_in]
            g = np.transpose(wq, (0, 2, 3, 1))                    # [c_out,kH,kW,c_in]
            q["wq_export"] = g
            q["wq_golden"] = g
        layers[name] = q

    emit_header(args.out, layers, scales, os.path.basename(ckpt_path))
    n_w = sum(layers[k]["wq_export"].size for k in layers)
    print(f"\nWrote {args.out}  ({n_w} int8 weights)")

    # ── Verify ────────────────────────────────────────────────────────────────
    if args.verify:
        print("\nVerifying int8 model via golden.py reference...")
        pck, err, n = eval_golden(layers, os.path.join(args.dataset, "val"),
                                  args.radius, args.verify_limit)
        fpck = ckpt.get("best_val_pck", 0.0)
        print(f"  int8  val PCK@{args.radius:.0f} = {pck:.3f}   mean_err={err:.2f} cells  (n={n})")
        print(f"  float val PCK@{args.radius:.0f} = {fpck:.3f}")
        print(f"  Δ = {pck - fpck:+.3f}")


if __name__ == "__main__":
    main()
