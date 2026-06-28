"""golden.py — Numpy integer-arithmetic golden reference for int8 conv.

Mirrors quant.h / conv_int8.cpp bit-exactly using only integer operations.
No floating-point is used in the core arithmetic (matching what the MCU does).

Usage:
    python golden.py            -> self-check + generate tests/golden_data.h
    python golden.py --check    -> self-check only (no file output)
"""

import argparse
import os
import struct
import sys
from typing import List, Tuple

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────
# Requantization primitives — must match quant.h bit-exactly
# ─────────────────────────────────────────────────────────────────────────────

INT32_MIN = -(1 << 31)
INT32_MAX = (1 << 31) - 1


def saturating_rounding_doubling_high_mul(a: int, b: int) -> int:
    """(a * b) >> 31, rounded half-away-from-zero, saturating at INT32_MAX."""
    a = int(np.int32(a))
    b = int(np.int32(b))
    if a == b == INT32_MIN:
        return INT32_MAX  # saturation: check before arithmetic overflows int32
    ab = a * b  # Python int: arbitrary precision, no overflow
    nudge = (1 << 30) if ab >= 0 else (1 - (1 << 30))
    result = (ab + nudge) >> 31
    # mask to signed int32 range (result fits after >>31 for non-overflow inputs)
    result = result & 0xFFFFFFFF
    if result >= (1 << 31):
        result -= (1 << 32)
    return result


def rounding_divide_by_pot(x: int, exponent: int) -> int:
    """Right-shift x by exponent bits, round half-away-from-zero."""
    x = int(np.int32(x))
    if exponent == 0:
        return x
    mask      = (1 << exponent) - 1
    remainder = x & mask
    threshold = (mask >> 1) + (1 if x < 0 else 0)
    result    = (x >> exponent) + (1 if remainder > threshold else 0)
    return int(np.int32(result))


def multiply_by_quantized_multiplier(x: int, quantized_multiplier: int, shift: int) -> int:
    """Scale int32 x by Q0.31 multiplier with shift. Matches MultiplyByQuantizedMultiplier."""
    left_shift  = shift  if shift > 0 else 0
    right_shift = -shift if shift < 0 else 0
    scaled = int(np.int32(x)) * (1 << left_shift)
    scaled = int(np.int32(scaled))  # saturate to int32 range
    return rounding_divide_by_pot(
        saturating_rounding_doubling_high_mul(scaled, quantized_multiplier),
        right_shift)


def saturate_int8(x: int) -> int:
    return max(-128, min(127, x))


def requant_int8(acc: int, quantized_multiplier: int, shift: int, relu: bool) -> int:
    r = multiply_by_quantized_multiplier(acc, quantized_multiplier, shift)
    if relu and r < 0:
        r = 0
    return saturate_int8(r)


# ─────────────────────────────────────────────────────────────────────────────
# Conv golden functions
# ─────────────────────────────────────────────────────────────────────────────

def conv2d_int8_golden(
        inp:   np.ndarray,   # [H, W, C_in]  int8
        wts:   np.ndarray,   # [C_out, kH, kW, C_in]  int8
        bias:  np.ndarray,   # [C_out]  int32
        stride_h: int, stride_w: int,
        pad_h:    int, pad_w:    int,
        qm:    np.ndarray,   # [C_out]  int32  quantized_multiplier
        shift: np.ndarray,   # [C_out]  int
        relu:  bool
) -> np.ndarray:
    in_h, in_w, c_in = inp.shape
    c_out, kh, kw, _ = wts.shape
    out_h = (in_h + 2*pad_h - kh) // stride_h + 1
    out_w = (in_w + 2*pad_w - kw) // stride_w + 1
    out = np.zeros((out_h, out_w, c_out), dtype=np.int8)
    for oh in range(out_h):
        for ow in range(out_w):
            for oc in range(c_out):
                acc = int(bias[oc])
                for fh in range(kh):
                    for fw in range(kw):
                        ih = oh * stride_h - pad_h + fh
                        iw = ow * stride_w - pad_w + fw
                        if ih < 0 or ih >= in_h or iw < 0 or iw >= in_w:
                            continue
                        for ic in range(c_in):
                            acc += int(inp[ih, iw, ic]) * int(wts[oc, fh, fw, ic])
                out[oh, ow, oc] = requant_int8(acc, int(qm[oc]), int(shift[oc]), relu)
    return out


def depthwise_conv2d_int8_golden(
        inp:   np.ndarray,   # [H, W, C]  int8
        wts:   np.ndarray,   # [C, kH, kW]  int8
        bias:  np.ndarray,   # [C]  int32
        stride_h: int, stride_w: int,
        pad_h:    int, pad_w:    int,
        qm:    np.ndarray,   # [C]  int32
        shift: np.ndarray,   # [C]  int
        relu:  bool
) -> np.ndarray:
    in_h, in_w, c = inp.shape
    _, kh, kw = wts.shape
    out_h = (in_h + 2*pad_h - kh) // stride_h + 1
    out_w = (in_w + 2*pad_w - kw) // stride_w + 1
    out = np.zeros((out_h, out_w, c), dtype=np.int8)
    for oh in range(out_h):
        for ow in range(out_w):
            for oc in range(c):
                acc = int(bias[oc])
                for fh in range(kh):
                    for fw in range(kw):
                        ih = oh * stride_h - pad_h + fh
                        iw = ow * stride_w - pad_w + fw
                        if ih < 0 or ih >= in_h or iw < 0 or iw >= in_w:
                            continue
                        acc += int(inp[ih, iw, oc]) * int(wts[oc, fh, fw])
                out[oh, ow, oc] = requant_int8(acc, int(qm[oc]), int(shift[oc]), relu)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Self-check: verify Python primitives against known-good scalar cases
# ─────────────────────────────────────────────────────────────────────────────

def _self_check_primitives():
    # SRDMH: 0 * anything == 0
    assert saturating_rounding_doubling_high_mul(0, 0x7FFFFFFF) == 0
    # SRDMH: 0x40000000 * 2 in Q0.31 → 0x40000000 (1.0 * 0.5 = 0.5 in Q0.31)
    assert saturating_rounding_doubling_high_mul(0x40000000, 0x40000000) == 0x20000000
    # SRDMH: saturation case
    assert saturating_rounding_doubling_high_mul(INT32_MIN, INT32_MIN) == INT32_MAX
    # RDPOT rounding: 5 >> 1 = 3 (round 2.5 up)
    assert rounding_divide_by_pot(5, 1) == 3
    # RDPOT rounding: -5 >> 1 = -3 (round -2.5 away from zero)
    assert rounding_divide_by_pot(-5, 1) == -3
    # RDPOT: exact
    assert rounding_divide_by_pot(4, 1) == 2
    # MQM: effective scale = 0x40000000/2^31 * 2^1 = 0.5 * 2 = 1.0 → output == input
    # shift=1, qm=0x40000000: left_shift=1, right_shift=0
    # SRDMH(x*2, 0x40000000) = SRDMH(2x, 0x40000000) = round(2x * 0x40000000 / 2^31)
    #   = round(2x * 0.5) = x  (for small x)
    assert multiply_by_quantized_multiplier(7, 0x40000000, 1) == 7
    # saturate_int8 clamp
    assert saturate_int8(200)  ==  127
    assert saturate_int8(-200) == -128
    assert saturate_int8(0)    ==    0
    print("  [primitives] OK")


def _self_check_conv():
    rng = np.random.default_rng(42)
    # tiny 4x4x2 input, 3x3x2→2 conv, no padding
    inp  = rng.integers(-8, 8, (4, 4, 2), dtype=np.int8)
    wts  = rng.integers(-4, 4, (2, 3, 3, 2), dtype=np.int8)
    bias = np.zeros(2, dtype=np.int32)
    # effective scale ≈ 1/32: qm=0x40000000 (0.5 in Q0.31), shift=-4 → scale=0.5*2^-4=1/32
    qm   = np.full(2, 0x40000000, dtype=np.int32)
    sh   = np.full(2, -4, dtype=np.int32)
    out  = conv2d_int8_golden(inp, wts, bias, 1, 1, 0, 0, qm, sh, relu=True)
    assert out.shape == (2, 2, 2), f"shape mismatch: {out.shape}"
    assert out.dtype == np.int8
    # outputs should be in valid int8 range (relu ensures >= 0)
    assert (out >= 0).all(), "relu violated"
    print(f"  [conv2d]     OK  out[0,0]={out[0,0].tolist()}")


def _self_check_dw():
    rng = np.random.default_rng(7)
    # 6x6x4 input, 3x3 dw, stride=2 → 2x2x4 output
    inp  = rng.integers(-10, 10, (6, 6, 4), dtype=np.int8)
    wts  = rng.integers(-4,  4,  (4, 3, 3), dtype=np.int8)
    bias = np.zeros(4, dtype=np.int32)
    qm   = np.full(4, 0x60000000, dtype=np.int32)
    sh   = np.full(4, -5, dtype=np.int32)
    out  = depthwise_conv2d_int8_golden(inp, wts, bias, 2, 2, 0, 0, qm, sh, relu=False)
    assert out.shape == (2, 2, 4), f"shape mismatch: {out.shape}"
    print(f"  [depthwise]  OK  out[0,0]={out[0,0].tolist()}")


# ─────────────────────────────────────────────────────────────────────────────
# C header generator
# ─────────────────────────────────────────────────────────────────────────────

def _c_array(name: str, arr: np.ndarray, ctype: str) -> str:
    flat = arr.flatten().tolist()
    vals = ", ".join(str(v) for v in flat)
    size = len(flat)
    return f"static const {ctype} {name}[{size}] = {{{vals}}};\n"


def _c_int_array(name: str, arr, ctype: str) -> str:
    flat = [int(v) for v in np.asarray(arr).flatten()]
    vals = ", ".join(str(v) for v in flat)
    return f"static const {ctype} {name}[{len(flat)}] = {{{vals}}};\n"


def generate_header(out_path: str):
    """Generate tests/golden_data.h with embedded test vectors."""
    lines = [
        "// AUTO-GENERATED by reference/golden.py — DO NOT EDIT BY HAND\n",
        "// Re-generate: python reference/golden.py\n",
        "#pragma once\n",
        "#include <stdint.h>\n\n",
    ]

    rng = np.random.default_rng(42)

    # ── Test case 1: conv2d 4x4x2 → 2x2x2, 3x3 kernel, stride=1, pad=0 ─────
    inp1  = rng.integers(-8,  8, (4, 4, 2), dtype=np.int8)
    wts1  = rng.integers(-4,  4, (2, 3, 3, 2), dtype=np.int8)
    bias1 = np.zeros(2, dtype=np.int32)
    qm1   = np.array([0x40000000, 0x60000000], dtype=np.int32)
    sh1   = np.array([-4, -5], dtype=np.int32)
    out1  = conv2d_int8_golden(inp1, wts1, bias1, 1, 1, 0, 0, qm1, sh1, relu=True)

    lines += [
        "// ── TC1: conv2d 4x4x2 → 2x2x2, 3x3 kernel, stride=1, pad=0, relu=1 ─\n",
        _c_array("tc1_input",  inp1,  "int8_t"),
        _c_array("tc1_weights", wts1, "int8_t"),
        _c_int_array("tc1_bias", bias1, "int32_t"),
        _c_int_array("tc1_qm",   qm1,  "int32_t"),
        _c_int_array("tc1_shift", sh1,  "int"),
        _c_array("tc1_expected", out1, "int8_t"),
        "static const int tc1_in_h=4, tc1_in_w=4, tc1_c_in=2;\n",
        "static const int tc1_c_out=2, tc1_kh=3, tc1_kw=3;\n",
        "static const int tc1_stride_h=1, tc1_stride_w=1;\n",
        "static const int tc1_pad_h=0,    tc1_pad_w=0;\n",
        "static const int tc1_out_h=2,    tc1_out_w=2;\n",
        "static const bool tc1_relu=true;\n\n",
    ]

    # ── Test case 2: conv2d 6x6x1 → 6x6x4, 3x3 kernel, stride=1, pad=1 ─────
    inp2  = rng.integers(-20, 20, (6, 6, 1), dtype=np.int8)
    wts2  = rng.integers(-4,   4, (4, 3, 3, 1), dtype=np.int8)
    bias2 = rng.integers(-50,  50, 4, dtype=np.int32)
    qm2   = np.array([0x50000000]*4, dtype=np.int32)
    sh2   = np.array([-5]*4, dtype=np.int32)
    out2  = conv2d_int8_golden(inp2, wts2, bias2, 1, 1, 1, 1, qm2, sh2, relu=False)

    lines += [
        "// ── TC2: conv2d 6x6x1 → 6x6x4, 3x3 kernel, stride=1, pad=1, relu=0 ─\n",
        _c_array("tc2_input",   inp2,  "int8_t"),
        _c_array("tc2_weights", wts2,  "int8_t"),
        _c_int_array("tc2_bias", bias2, "int32_t"),
        _c_int_array("tc2_qm",   qm2,  "int32_t"),
        _c_int_array("tc2_shift", sh2,  "int"),
        _c_array("tc2_expected", out2,  "int8_t"),
        "static const int tc2_in_h=6, tc2_in_w=6, tc2_c_in=1;\n",
        "static const int tc2_c_out=4, tc2_kh=3, tc2_kw=3;\n",
        "static const int tc2_stride_h=1, tc2_stride_w=1;\n",
        "static const int tc2_pad_h=1,    tc2_pad_w=1;\n",
        "static const int tc2_out_h=6,    tc2_out_w=6;\n",
        "static const bool tc2_relu=false;\n\n",
    ]

    # ── Test case 3: depthwise 6x6x4, 3x3 dw, stride=2, pad=0 → 2x2x4 ──────
    inp3  = rng.integers(-10, 10, (6, 6, 4), dtype=np.int8)
    wts3  = rng.integers(-4,   4, (4, 3, 3), dtype=np.int8)
    bias3 = np.zeros(4, dtype=np.int32)
    qm3   = np.array([0x60000000]*4, dtype=np.int32)
    sh3   = np.array([-5]*4, dtype=np.int32)
    out3  = depthwise_conv2d_int8_golden(inp3, wts3, bias3, 2, 2, 0, 0, qm3, sh3, relu=True)

    lines += [
        "// ── TC3: depthwise 6x6x4 → 2x2x4, 3x3, stride=2, pad=0, relu=1 ────\n",
        _c_array("tc3_input",   inp3,  "int8_t"),
        _c_array("tc3_weights", wts3,  "int8_t"),
        _c_int_array("tc3_bias", bias3, "int32_t"),
        _c_int_array("tc3_qm",   qm3,  "int32_t"),
        _c_int_array("tc3_shift", sh3,  "int"),
        _c_array("tc3_expected", out3,  "int8_t"),
        "static const int tc3_in_h=6, tc3_in_w=6, tc3_c=4;\n",
        "static const int tc3_kh=3, tc3_kw=3;\n",
        "static const int tc3_stride_h=2, tc3_stride_w=2;\n",
        "static const int tc3_pad_h=0,    tc3_pad_w=0;\n",
        "static const int tc3_out_h=2,    tc3_out_w=2;\n",
        "static const bool tc3_relu=true;\n\n",
    ]

    # ── Test case 4: pointwise 1×1 conv, 8x8x8→8x8x8 ──────────────────────
    inp4  = rng.integers(-50, 50, (8, 8, 8), dtype=np.int8)
    wts4  = rng.integers(-2,   2, (8, 1, 1, 8), dtype=np.int8)
    bias4 = rng.integers(-20,  20, 8, dtype=np.int32)
    qm4   = np.array([0x40000000]*8, dtype=np.int32)
    sh4   = np.array([-3]*8, dtype=np.int32)
    out4  = conv2d_int8_golden(inp4, wts4, bias4, 1, 1, 0, 0, qm4, sh4, relu=False)

    lines += [
        "// ── TC4: pointwise 1x1 conv 8x8x8→8x8x8, relu=0 ──────────────────\n",
        _c_array("tc4_input",   inp4,  "int8_t"),
        _c_array("tc4_weights", wts4,  "int8_t"),
        _c_int_array("tc4_bias", bias4, "int32_t"),
        _c_int_array("tc4_qm",   qm4,  "int32_t"),
        _c_int_array("tc4_shift", sh4,  "int"),
        _c_array("tc4_expected", out4,  "int8_t"),
        "static const int tc4_in_h=8, tc4_in_w=8, tc4_c_in=8;\n",
        "static const int tc4_c_out=8, tc4_kh=1, tc4_kw=1;\n",
        "static const int tc4_stride_h=1, tc4_stride_w=1;\n",
        "static const int tc4_pad_h=0,    tc4_pad_w=0;\n",
        "static const int tc4_out_h=8,    tc4_out_w=8;\n",
        "static const bool tc4_relu=false;\n",
    ]

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        f.writelines(lines)
    print(f"  [header]     written → {out_path}")
    print(f"               TC1 conv2d 4x4x2  out={out1.flatten()[:4].tolist()}...")
    print(f"               TC2 conv2d 6x6x1  out={out2.flatten()[:4].tolist()}...")
    print(f"               TC3 depthwise 6x6 out={out3.flatten()[:4].tolist()}...")
    print(f"               TC4 pointwise 8x8 out={out4.flatten()[:4].tolist()}...")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="self-check only, no file output")
    args = parser.parse_args()

    print("Self-check...")
    _self_check_primitives()
    _self_check_conv()
    _self_check_dw()
    print("All checks passed.")

    if not args.check:
        here = os.path.dirname(os.path.abspath(__file__))
        generate_header(os.path.join(here, "tests", "golden_data.h"))
