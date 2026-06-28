# Embedded int8 CNN Object Detector on ESP32-S3

A from-scratch **int8 convolutional object detector that runs entirely on an ESP32-S3
microcontroller**, paired with a **bit-accurate C++/Python reference** that provably matches the
on-device kernels, and a **HW/SW co-designed** host↔MCU split where the MCU is the *sole*
inference engine.

This is a focused systems project around the skills an ML-accelerator firmware/kernel role
cares about: **integer kernel design, bit-exact golden models, quantization, and reasoning
about a real memory/throughput hierarchy** — demonstrated end to end on constrained hardware
(240 MHz, no FPU-SIMD, ~few-KB activation budget on the hot path).

![detection demo](docs/detection_demo.png)

*Left: the 384×128 grayscale ROI the MCU receives. Right: the int8 CNN's output heatmap and
peak — computed on the ESP32-S3, bit-identical to the PC reference.*

---

## Why this is interesting

- **A golden model that matches silicon bit-for-bit.** The quantization math (gemmlowp-style
  `SaturatingRoundingDoublingHighMul` + `RoundingDivideByPOT`) is implemented three ways —
  NumPy (`reference/golden.py`), portable C++ (`reference/conv_int8.cpp`), and a SIMD-oriented
  C++ kernel (`reference/conv_int8_opt.cpp`) — and they emit **identical bits**. Verified
  **684/684 on-device**, then extended to the **entire trained network: every ESP32-S3 output
  is bit-identical to the PC reference**.

- **The HW/SW partition *is* the design.** USB-CDC RX tops out at ~0.37 MB/s, so the host must
  pre-crop to a 384×128 ROI before streaming; PSRAM holds large activations while the hot path
  stays in fast internal SRAM; the Xtensa LX7's int8 SIMD datapath dictates quantized inference.
  Each constraint *drove* where logic lives — the host does **zero** inference.

- **End-to-end, not a notebook.** Dataset build → PyTorch training → post-training int8
  quantization → generated C weight header → firmware → on-device bit-exact verification, all
  reproducible from this repo.

---

## System architecture

```
┌──────────── Host (thin client, ZERO inference) ───────────┐     USB-CDC      ┌──────────────┐
│  prepare a 384×128 grayscale ROI                          │ ── ROI ───────▶ │  ESP32-S3    │
│  stream it with a CRC-framed packet (+ ROI_ID)            │                 │  N16R8       │
│  receive (cx, cy, conf), visualize                        │ ◀── result ──── │  int8 CNN    │
└────────────────────────────────────────────────────────────┘                 └──────────────┘
   The ROI is the only thing crossing the wire; the (cx,cy,conf)
   answer is the only detection signal. A ROI_ID echoed in the reply
   keeps host-side back-projection correct despite round-trip latency.
```

**Detector:** 384×128×1 grayscale → 16×48 single-class heatmap, anchor-free (CenterNet-style
peak = object center). MobileNet-style depthwise-separable blocks, ~1k int8 weights.

| Block | Op | In → Out (H×W×C) |
|---|---|---|
| L1 | Conv 3×3 s2 (1→8) | 128×384×1 → 64×192×8 |
| L2 | DW 3×3 s2 + PW (8→16) | 64×192×8 → 32×96×16 |
| L3 | DW 3×3 s2 + PW (16→32) | 32×96×16 → 16×48×32 |
| head | PW (32→1), no ReLU | 16×48×32 → **16×48×1** |

---

## Results

| | Metric |
|---|---|
| On-device kernel correctness | **684/684** bit-exact (NumPy golden ↔ C++ ↔ ESP32-S3) |
| SIMD loop-opt vs naïve (cyc/MAC) | **1.6–2.2×** (documented path to ~10× via `EE.VMULAS.S8.QACC`) |
| Trained detector (float) | val PCK@2 **0.85**, mean error ~14 px |
| Post-training int8 (golden) | val PCK@2 **0.78** (−0.07; no QAT needed) |
| **Deployed on ESP32-S3** | **30/30 bit-exact vs reference**, PCK **0.80**, 176 ms/frame |
| USB-CDC throughput | RX 0.37 MB/s · TX 0.75 MB/s (drove the ROI-size decision) |

---

## Repo layout

```
reference/      Portable, bit-accurate int8 conv + quantization (the "golden model")
  quant.h          gemmlowp requantization primitives (SRDMH / RDPOT / MultiplyByQuantizedMul)
  conv_int8.*      Reference conv2d + depthwise (matches golden.py exactly)
  conv_int8_opt.*  SIMD-oriented kernels (GEMM-style loop reorder + ×16 unroll, -O3)
  detector.*       The network's forward pass as it runs on the MCU
  golden.py        NumPy integer reference + on-device test-vector generator
  gen_weights.py   Generates a placeholder model_weights.h (layout/shape reference)

firmware/       PlatformIO project (ESP32-S3-DevKitC-1, TinyUSB CDC)
  src/main_test.cpp  On-device bit-exact kernel verification (expects PASS 684/684)
  src/main_bench.cpp Cycles/MAC benchmark: naïve vs optimized kernels
  src/main_m4.cpp    ROI-in → detect → (cx,cy,conf)-out over a CRC-framed USB protocol
  platformio.ini     envs: esp32s3_test · esp32s3_bench · esp32s3_m4

host/           Host-side tooling (PC)
  m4_demo.py        Synthetic-ROI demo: stream frames to the MCU, read back detections
  make_dataset.py   ROI tiling + Gaussian-heatmap label generation
  train_student.py  PyTorch float training (mirrors detector.cpp exactly, no BatchNorm)
  export_weights.py Post-training int8 quantization → model_weights.h, verified via golden.py
  verify_deploy.py  Parse the flashed weight header → diff golden vs ESP (bit-exact check)
  usb_throughput.py / serial_read.py   link bring-up + benchmarking utilities
```

---

## Quick start

**0 — Generate placeholder weights** (the firmware includes `model_weights.h`; trained weights
are not in the repo):
```bash
python reference/gen_weights.py            # writes reference/model_weights.h
```

**1 — Verify the kernels on-device** (the core bit-exact guarantee):
```bash
cd firmware && pio run -e esp32s3_test -t upload && pio device monitor   # expect PASS 684/684
```

**2 — Run the detector firmware + a synthetic-ROI round-trip:**
```bash
cd firmware && pio run -e esp32s3_m4 -t upload
python host/m4_demo.py                     # stream ROIs, read back (cx,cy,conf)
```

**3 — Full train → quantize → deploy pipeline** (bring your own labeled dataset):
```bash
python host/make_dataset.py                # ROI/heatmap pairs
python host/train_student.py --arch v2     # → student_float.pt
python host/export_weights.py --verify     # PTQ → reference/model_weights.h (int8 PCK reported)
cd firmware && pio run -e esp32s3_m4 -t upload
python host/verify_deploy.py               # expect bit-exact ESP == golden
```

---

## Engineering notes

- **First-layer bottleneck, found by measurement.** A depthwise conv on a single grayscale
  channel feeds the whole network just one spatial feature and caps accuracy at PCK 0.55; a
  standard conv first layer (as in MobileNet) reaches 0.85. The change was one `conv2d_int8`
  call, already covered by the existing bit-exact tests.
- **A geometry bug only the golden model could catch.** The firmware passed layer dims as (W,H)
  instead of (H,W); it was invisible under random weights (all-zero heatmap → argmax at a
  corner) and surfaced the instant the trained output was diffed against the reference.
- **Fixed-point end to end.** No float at inference: the input scale is pinned so the deployed
  int8 input is exactly `pixel − 128`, and requant multipliers are per-output-channel Q0.31
  `(multiplier, shift)` pairs.

---

## Notes

Inference, kernels, quantization, firmware, and verification are all included. The example
detection task uses a custom dataset auto-labeled offline with a YOLOv8 model; the dataset,
trained weights, and the application-integration layer are **not** included in this repo —
`reference/gen_weights.py` produces a shape-correct placeholder so everything builds and the
on-device kernel verification runs as-is.

This project is a deliberately small, fully-owned slice of the accelerator-firmware problem:
a correct integer kernel, a reference that predicts the hardware bit-for-bit, an optimized
inner loop, and a memory/throughput-driven system partition.
