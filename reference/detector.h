#pragma once
#include <stdint.h>

// v1 detector forward pass result.
// cx in [0, 383], cy in [0, 127] (input pixel space, 384×128).
// Grid stride = 8; heatmap is 48×16; peak grid (gx,gy) maps to cx=gx*8+4, cy=gy*8+4.
struct DetResult {
    int16_t cx;    // column (0–383)
    int16_t cy;    // row    (0–127)
    int8_t  conf;  // raw heatmap peak value; higher = stronger activation
};

// Run v1 detector on a 384×128×1 int8 input (row-major HWC, values in [-128,127]).
// Uses pre-generated weights from model_weights.h (random seed=42).
// The forward pass is the sole inference path — the PC sends pixels,
// the ESP returns coordinates. No inference code runs on the PC side.
DetResult detector_run(const int8_t* input_49152);
